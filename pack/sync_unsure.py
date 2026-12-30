"""
Discover public vendor runner releases and prepare reviewable PR updates.

Reads declarative vendor endpoints from ``pack/unsure_sources.yaml``, parses
untrusted HTML/Markdown/JSON responses safely without code execution, verifies
``hggc/vllm`` companion metadata against ``pkg.flytiger-eco.com``, validates
anonymous OCI reachability, ``linux/amd64`` platform, and immutable digests via
``crane``, deduplicates against repository support records and catalog, and
surgically updates ``pack/matrix.yaml`` and ``docs/support-records.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import importlib.util
import io
import ipaddress
import json
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import zipfile
import zlib
from dataclasses import dataclass, field
from email.parser import HeaderParser
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import yaml
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import (
    InvalidSdistFilename,
    InvalidWheelFilename,
    canonicalize_name,
    parse_sdist_filename,
    parse_wheel_filename,
)
from packaging.version import InvalidVersion, Version
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence


def _load_promote_support() -> Any:
    module_path = Path(__file__).resolve().parent / "promote_support.py"
    spec = importlib.util.spec_from_file_location("pack_promote_support", module_path)
    if spec is None or spec.loader is None:
        msg = f"unable to load {module_path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROMOTE_SUPPORT = _load_promote_support()

PRIMARY_BACKENDS = frozenset({"cuda", "rocm", "cann"})
EXTERNAL_VENDOR_BACKENDS = (
    frozenset(PROMOTE_SUPPORT.BACKENDS.values()) - PRIMARY_BACKENDS
)
ALLOWED_SERVICES = frozenset({"vllm", "sglang"})
ALLOWED_PLATFORMS = frozenset({"linux/amd64"})
REDIRECT_HTTP_STATUSES = frozenset({301, 302, 303, 307, 308})
USER_AGENT = "gpustack-runner-sync-unsure/1"
STREAM_CHUNK_SIZE = 65536
MAX_TAR_MEMBERS = 1024
MAX_ZIP_SDIST_MEMBERS = 512

SOURCE_ID_RE = re.compile(r"\A[a-z][a-z0-9_]*\Z")
GITHUB_OUTPUT_KEY_RE = re.compile(r"\A[a-z][a-z0-9_]*\Z")
CONTENT_LENGTH_RE = re.compile(r"\A[0-9]+\Z")
DIGEST_RE = re.compile(r"\Asha256:[0-9a-f]{64}\Z")
SHA256_HEX_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
MATRIX_ARG_RE = re.compile(r"\A[A-Z][A-Z0-9_]*=[A-Za-z0-9_./:+@,=-]*\Z")
IMAGE_REF_RE = re.compile(
    r"\A[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?"
    r"(?::[0-9]{1,5})?"
    r"(?:/[a-zA-Z0-9._-]+)*"
    r"(?::[a-zA-Z0-9._-]+)?"
    r"(?:@sha256:[0-9a-f]{64})?\Z",
)
PLATFORM_RE = re.compile(r"\Alinux/(amd64|arm64)(/v[1-9][0-9]*)?\Z")
PLATFORM_ALIASES = {
    "linux/amd64/v1": "linux/amd64",
    "linux/arm64/v8": "linux/arm64",
}

DTK_MAINLINE_RE = re.compile(
    r"\Aharbor\.sourcefind\.cn:5443/hcu/admin/base/(?P<svc>vllm|sglang):"
    r"v?(?P<engine>[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:rc[0-9]+|\.post[0-9]+)?)"
    r"-ubuntu[0-9]+\.[0-9]+"
    r"-dtk(?P<dtk>[0-9]+(?:\.[0-9]+)*)"
    r"-py(?P<python>[0-9]+\.[0-9]+)\Z",
)
MUSA_SGLANG_MAINLINE_RE = re.compile(
    r"\Aregistry\.mthreads\.com/mcconline/(?:inference/)?sglang:"
    r"v(?P<engine>[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:\.post[0-9]+)?)"
    r"-amd64-(?P<gpu_tag>[a-z0-9]+)"
    r"-musa(?P<musa>[0-9]+\.[0-9]+(?:\.[0-9]+)?)\Z",
)
HGGC_STD_TAG_RE = re.compile(
    r"/(?P<svc>vllm|sglang):v?(?P<engine>[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:\.post[0-9]+)?)"
    r"(?:-ppu(?P<sdk>[0-9]+(?:\.[0-9]+)+))?(?:-(?P<date>[0-9]{8,}))?(?:-vanilla)?\Z",
)
HGGC_LEGACY_TAG_RE = re.compile(
    r"/inference-xpu-pytorch-opt:v?(?P<engine>[0-9]+\.[0-9]+(?:\.[0-9]+)?)_[A-Za-z0-9_.-]+\Z",
)
PPU_LOCAL_SDK_RE = re.compile(r"(?:^|\.)ppu(?P<sdk>[0-9]+(?:\.[0-9]+)+)(?:\.|$)")
MUSA_REL_TAG_RE = re.compile(
    r"\Av?(?P<engine>[0-9]+\.[0-9]+\.[0-9]+(?:\.post[0-9]+)?)\Z",
)
MUSA_STACK_RE = re.compile(r"\+musa(?P<musa>[0-9]+\.[0-9]+(?:\.[0-9]+)?)\b")
ANY_REGISTRY_TOKEN_RE = re.compile(
    r"(?:accr-registry|egslingjun-registry)\.[A-Za-z0-9.-]+/[A-Za-z0-9._/-]+:[A-Za-z0-9._-]+",
)


class SyncUnsureError(RuntimeError):
    """Base error for Auto Sync Unsure failures."""


class ConfigError(SyncUnsureError):
    """Raised when unsure_sources.yaml fails strict schema or policy validation."""


class SecurityError(SyncUnsureError):
    """Raised when an untrusted URL, redirect, or payload violates security policy."""


class SSRFError(SecurityError):
    """Raised when a URL resolves to a blocked non-public or non-loopback address."""


class ResponseTooLargeError(SecurityError):
    """Raised when an HTTP response exceeds the configured size limit."""


class ArchiveVerificationError(SecurityError):
    """Raised when a Python distribution archive fails digest or safety checks."""


class HttpStatusError(SyncUnsureError):
    """Raised when an HTTP fetch returns an unexpected non-2xx/3xx status."""

    def __init__(self, *, url: str, status: int, reason: str) -> None:
        super().__init__(f"HTTP {status} ({reason}) fetching {url}")
        self.url = url
        self.status = status
        self.reason = reason


class MutationValidationError(SyncUnsureError):
    """Raised when mutated pack/matrix.yaml or docs/support-records.md fails validation."""


@dataclass(frozen=True)
class UrlPolicy:
    """Immutable URL and SSRF policy (production CLI uses HTTPS-only defaults)."""

    allow_loopback_http: bool = False
    max_redirects: int = 5


DEFAULT_URL_POLICY = UrlPolicy()


def _has_control_or_whitespace(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in value)


def validate_fetch_url(url: str, url_policy: UrlPolicy) -> urllib.parse.SplitResult:
    """Validate URL scheme, host, port, and forbid embedded credentials."""
    if not isinstance(url, str) or not url or _has_control_or_whitespace(url):
        msg = f"invalid fetch URL: {url!r}"
        raise SecurityError(msg)
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError as exc:
        msg = f"malformed fetch URL: {exc}"
        raise SecurityError(msg) from exc

    if parsed.username is not None or parsed.password is not None:
        msg = "URL userinfo credentials are forbidden"
        raise SecurityError(msg)

    scheme = parsed.scheme.lower()
    if scheme == "http":
        if not url_policy.allow_loopback_http:
            msg = f"cleartext HTTP URL disallowed: {url}"
            raise SecurityError(msg)
    elif scheme != "https":
        msg = f"disallowed URL scheme {parsed.scheme!r}"
        raise SecurityError(msg)

    if not parsed.hostname:
        msg = f"URL missing hostname: {url}"
        raise SecurityError(msg)
    try:
        _ = parsed.port
    except ValueError as exc:
        msg = f"URL has invalid port: {exc}"
        raise SecurityError(msg) from exc
    return parsed


def _is_public_global_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_public_global_ip(ip.ipv4_mapped)
        if ip.sixtofour is not None and not _is_public_global_ip(ip.sixtofour):
            return False
        if ip.teredo is not None:
            srv, cli = ip.teredo
            if not _is_public_global_ip(srv) or not _is_public_global_ip(cli):
                return False
    return bool(
        ip.is_global
        and not (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ),
    )


def check_resolved_ip(
    raw_addr: str,
    *,
    scheme: str,
    url_policy: UrlPolicy,
    host: str,
) -> None:
    """Validate a single resolved IP address against the configured UrlPolicy."""
    try:
        ip = ipaddress.ip_address(raw_addr)
    except ValueError:
        base_addr = raw_addr.split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(base_addr)
        except ValueError as exc:
            msg = f"unparseable resolved address for {host}: {raw_addr!r}"
            raise SSRFError(msg) from exc

    unwrapped = (
        ip.ipv4_mapped
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None
        else ip
    )

    if scheme == "http":
        if url_policy.allow_loopback_http and unwrapped.is_loopback:
            return
        msg = f"blocked non-loopback HTTP target {raw_addr} for {host}"
        raise SSRFError(msg)

    if url_policy.allow_loopback_http and unwrapped.is_loopback:
        return
    if not _is_public_global_ip(ip):
        msg = f"blocked non-public address {raw_addr} for {host}"
        raise SSRFError(msg)


def _connect_validated_socket(
    host: str,
    port: int,
    timeout: float | None,
    source_address: tuple[str, int] | None,
    *,
    scheme: str,
    url_policy: UrlPolicy,
) -> socket.socket:
    """Resolve DNS once, validate every IP, and connect directly by sockaddr."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not infos:
        msg = f"no addresses resolved for {host}:{port}"
        raise OSError(msg)

    for _, _, _, _, sockaddr in infos:
        check_resolved_ip(
            str(sockaddr[0]),
            scheme=scheme,
            url_policy=url_policy,
            host=host,
        )

    last_exc: OSError | None = None
    for family, socktype, proto, _, sockaddr in infos:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(family, socktype, proto)
            if timeout is not None:
                sock.settimeout(timeout)
            if source_address is not None:
                sock.bind(source_address)
            sock.connect(sockaddr)
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError as exc:
            last_exc = exc
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.close()
        else:
            return sock

    if last_exc is not None:
        raise last_exc
    msg = f"failed to connect to {host}:{port}"
    raise OSError(msg)


class SafeHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection enforcing loopback-only IP validation against SSRF/rebinding."""

    def __init__(
        self,
        host: str,
        port: int | None = None,
        *,
        url_policy: UrlPolicy = DEFAULT_URL_POLICY,
        timeout: float | None = None,
        source_address: tuple[str, int] | None = None,
    ) -> None:
        super().__init__(
            host,
            port=port,
            timeout=timeout,
            source_address=source_address,
        )
        self.url_policy = url_policy

    def connect(self) -> None:
        sys.audit("http.client.connect", self, self.host, self.port)
        if self._tunnel_host:
            msg = "HTTP proxy tunneling is forbidden"
            raise SSRFError(msg)
        self.sock = _connect_validated_socket(
            self.host,
            self.port,
            self.timeout,
            self.source_address,
            scheme="http",
            url_policy=self.url_policy,
        )


class SafeHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection validating every resolved IP before TLS wrap with host SNI."""

    def __init__(
        self,
        host: str,
        port: int | None = None,
        *,
        url_policy: UrlPolicy = DEFAULT_URL_POLICY,
        timeout: float | None = None,
        source_address: tuple[str, int] | None = None,
        context: ssl.SSLContext | None = None,
    ) -> None:
        tls_ctx = context if context is not None else ssl.create_default_context()
        super().__init__(
            host,
            port=port,
            timeout=timeout,
            source_address=source_address,
            context=tls_ctx,
        )
        self.url_policy = url_policy

    def connect(self) -> None:
        sys.audit("http.client.connect", self, self.host, self.port)
        if self._tunnel_host:
            msg = "HTTPS proxy tunneling is forbidden"
            raise SSRFError(msg)
        raw_sock = _connect_validated_socket(
            self.host,
            self.port,
            self.timeout,
            self.source_address,
            scheme="https",
            url_policy=self.url_policy,
        )
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)
        except Exception:
            with contextlib.suppress(OSError):
                raw_sock.close()
            raise


@dataclass(frozen=True)
class FetchResult:
    """Bounded HTTP response payload."""

    url: str
    status: int
    data: bytes


DEFAULT_GITHUB_TOKEN_ORIGINS: frozenset[tuple[str, str, int]] = frozenset(
    {("https", "api.github.com", 443)},
)


def _origin_key(parsed: urllib.parse.SplitResult) -> tuple[str, str, int]:
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    return (scheme, host, port)


class HttpFetcher:
    """HTTPS-only, SSRF-safe, size-capped, and token-isolated HTTP fetcher."""

    def __init__(
        self,
        *,
        url_policy: UrlPolicy = DEFAULT_URL_POLICY,
        github_token: str | None = None,
        github_token_origins: frozenset[tuple[str, str, int]] | None = None,
    ) -> None:
        self.url_policy = url_policy
        self.github_token = (github_token or "").strip() or None
        self.github_token_origins = (
            DEFAULT_GITHUB_TOKEN_ORIGINS
            if github_token_origins is None
            else github_token_origins
        )

    def _open_hop(
        self,
        parsed: urllib.parse.SplitResult,
        *,
        timeout: float,
        send_token: bool,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        scheme, host, port = _origin_key(parsed)
        target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        conn: http.client.HTTPConnection
        if scheme == "https":
            conn = SafeHTTPSConnection(
                host,
                port=port,
                url_policy=self.url_policy,
                timeout=timeout,
            )
        else:
            conn = SafeHTTPConnection(
                host,
                port=port,
                url_policy=self.url_policy,
                timeout=timeout,
            )
        headers: dict[str, str] = {
            "Accept-Encoding": "identity",
            "Connection": "close",
            "User-Agent": USER_AGENT,
        }
        if send_token and self.github_token is not None:
            headers["Authorization"] = f"Bearer {self.github_token}"
            headers["Accept"] = "application/vnd.github+json"
        try:
            conn.request("GET", target, headers=headers)
            resp = conn.getresponse()
        except Exception:
            with contextlib.suppress(OSError):
                conn.close()
            raise
        return conn, resp

    def fetch_bytes(
        self,
        url: str,
        *,
        max_bytes: int,
        timeout: float,
    ) -> FetchResult:
        """Fetch raw response bytes under strict SSRF, redirect, and size bounds."""
        initial_parsed = validate_fetch_url(url, self.url_policy)
        initial_origin = _origin_key(initial_parsed)
        allow_token = (
            self.github_token is not None
            and initial_origin in self.github_token_origins
        )

        current_url = url
        for hop in range(self.url_policy.max_redirects + 1):
            parsed = validate_fetch_url(current_url, self.url_policy)
            hop_origin = _origin_key(parsed)
            send_token = allow_token and hop_origin == initial_origin

            conn, resp = self._open_hop(parsed, timeout=timeout, send_token=send_token)
            if resp.status in REDIRECT_HTTP_STATUSES:
                location = resp.getheader("Location")
                with contextlib.suppress(OSError):
                    resp.close()
                    conn.close()
                if not location:
                    msg = f"redirect status {resp.status} missing Location for {current_url}"
                    raise SecurityError(msg)
                if hop >= self.url_policy.max_redirects:
                    msg = (
                        f"exceeded maximum redirects ({self.url_policy.max_redirects})"
                    )
                    raise SecurityError(msg)
                next_url = urllib.parse.urljoin(current_url, location)
                next_parsed = validate_fetch_url(next_url, self.url_policy)
                if _origin_key(next_parsed) != initial_origin:
                    allow_token = False
                current_url = next_url
                continue

            try:
                if resp.status >= 400:
                    raise HttpStatusError(
                        url=current_url,
                        status=resp.status,
                        reason=resp.reason or "",
                    )
                raw_len = resp.getheader("Content-Length")
                if raw_len is not None:
                    stripped_len = raw_len.strip()
                    if not CONTENT_LENGTH_RE.fullmatch(stripped_len):
                        msg = f"invalid Content-Length header {raw_len!r} from {current_url}"
                        raise SecurityError(msg)
                    if int(stripped_len) > max_bytes:
                        msg = f"response Content-Length {stripped_len} exceeds limit {max_bytes}"
                        raise ResponseTooLargeError(msg)

                buf = bytearray()
                while True:
                    chunk = resp.read(STREAM_CHUNK_SIZE)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        msg = f"response body exceeded {max_bytes} bytes from {current_url}"
                        raise ResponseTooLargeError(msg)
                return FetchResult(url=current_url, status=resp.status, data=bytes(buf))
            finally:
                with contextlib.suppress(OSError):
                    resp.close()
                    conn.close()

        msg = "redirect resolution terminated unexpectedly"
        raise SecurityError(msg)

    def fetch_text(self, url: str, *, max_bytes: int, timeout: float) -> str:
        """Fetch UTF-8 text safely with explicit decoding."""
        res = self.fetch_bytes(url, max_bytes=max_bytes, timeout=timeout)
        return res.data.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Configuration schema validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DefaultsConfig:
    """Global safety and execution defaults from pack/unsure_sources.yaml."""

    platform: str
    allow_prereleases: bool
    allow_model_specific_tags: bool
    http_timeout_seconds: int
    max_doc_bytes: int
    max_archive_bytes: int
    max_metadata_bytes: int
    crane_timeout_seconds: int


@dataclass(frozen=True)
class FollowLinksConfig:
    """Bounded child-page link following configuration."""

    url_regex: re.Pattern[str]
    title_regex: re.Pattern[str]
    max_child_pages: int


@dataclass(frozen=True)
class SourceConfig:
    """Single declarative vendor source declaration."""

    id: str
    backend: str
    display_name: str
    adapter: str
    services: tuple[str, ...]
    urls: tuple[str, ...]
    reference_url: str | None
    follow_links: FollowLinksConfig | None
    allowed_image_regexes: tuple[re.Pattern[str], ...]
    runtime_resolution: dict[str, Any]
    service_policies: dict[str, Any]
    allowed_cpu_platforms: tuple[str, ...]
    rejected_cpu_platforms: tuple[str, ...]


@dataclass(frozen=True)
class SourcesConfig:
    """Validated top-level pack/unsure_sources.yaml schema."""

    schema_version: int
    defaults: DefaultsConfig
    sources: tuple[SourceConfig, ...]


def _check_yaml_duplicates(node: Node, seen: set[int]) -> None:
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, MappingNode):
        keys: set[str] = set()
        for key, value in node.value:
            if isinstance(key, ScalarNode):
                if key.value in keys:
                    msg = (
                        f"duplicate YAML key {key.value!r} at line "
                        f"{key.start_mark.line + 1}"
                    )
                    raise ConfigError(msg)
                keys.add(key.value)
            _check_yaml_duplicates(key, seen)
            _check_yaml_duplicates(value, seen)
    elif isinstance(node, SequenceNode):
        for value in node.value:
            _check_yaml_duplicates(value, seen)


def _require_cfg(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _compile_anchored_regex(pattern: Any, label: str) -> re.Pattern[str]:
    _require_cfg(
        isinstance(pattern, str) and bool(pattern),
        f"{label} must be a non-empty string",
    )
    _require_cfg(
        pattern.startswith(r"\A") and pattern.endswith(r"\Z"),
        f"{label} must be anchored with \\A and \\Z: {pattern!r}",
    )
    try:
        return re.compile(pattern)
    except re.error as exc:
        msg = f"{label} invalid regex {pattern!r}: {exc}"
        raise ConfigError(msg) from exc


def _validate_cfg_url(url: Any, label: str, url_policy: UrlPolicy) -> str:
    _require_cfg(
        isinstance(url, str) and bool(url),
        f"{label} must be a non-empty URL string",
    )
    try:
        parsed = validate_fetch_url(url, url_policy)
    except SecurityError as exc:
        msg = f"{label} rejected: {exc}"
        raise ConfigError(msg) from exc
    if parsed.scheme.lower() == "http":
        host = (parsed.hostname or "").lower()
        if host not in {"127.0.0.1", "localhost", "::1"}:
            msg = f"{label} non-loopback HTTP URL disallowed: {url}"
            raise ConfigError(msg)
    return url


def _require_pos_int(val: Any, label: str) -> int:
    _require_cfg(
        isinstance(val, int) and not isinstance(val, bool) and val > 0,
        f"{label} must be a positive integer",
    )
    return val


def _validate_defaults(raw_defaults: Any) -> DefaultsConfig:
    _require_cfg(isinstance(raw_defaults, dict), "defaults must be a mapping")
    required_keys = {
        "platform",
        "allow_prereleases",
        "allow_model_specific_tags",
        "http_timeout_seconds",
        "max_doc_bytes",
        "max_archive_bytes",
        "max_metadata_bytes",
        "crane_timeout_seconds",
    }
    _require_cfg(
        set(raw_defaults) == required_keys,
        f"defaults must contain exact keys {sorted(required_keys)}",
    )
    platform = raw_defaults["platform"]
    _require_cfg(
        platform in ALLOWED_PLATFORMS,
        f"unsupported defaults.platform: {platform!r}",
    )
    for bool_key in ("allow_prereleases", "allow_model_specific_tags"):
        _require_cfg(
            isinstance(raw_defaults[bool_key], bool),
            f"defaults.{bool_key} must be a boolean",
        )
    return DefaultsConfig(
        platform=str(platform),
        allow_prereleases=raw_defaults["allow_prereleases"],
        allow_model_specific_tags=raw_defaults["allow_model_specific_tags"],
        http_timeout_seconds=_require_pos_int(
            raw_defaults["http_timeout_seconds"],
            "defaults.http_timeout_seconds",
        ),
        max_doc_bytes=_require_pos_int(
            raw_defaults["max_doc_bytes"],
            "defaults.max_doc_bytes",
        ),
        max_archive_bytes=_require_pos_int(
            raw_defaults["max_archive_bytes"],
            "defaults.max_archive_bytes",
        ),
        max_metadata_bytes=_require_pos_int(
            raw_defaults["max_metadata_bytes"],
            "defaults.max_metadata_bytes",
        ),
        crane_timeout_seconds=_require_pos_int(
            raw_defaults["crane_timeout_seconds"],
            "defaults.crane_timeout_seconds",
        ),
    )


def _validate_service_policies(
    raw_policies: Any,
    services: Sequence[str],
    source_id: str,
    url_policy: UrlPolicy,
) -> dict[str, Any]:
    if raw_policies is None:
        return {}
    _require_cfg(
        isinstance(raw_policies, dict),
        f"{source_id}.service_policies must be a mapping",
    )
    for svc, policy in raw_policies.items():
        _require_cfg(
            svc in services,
            f"{source_id}.service_policies unexpected service {svc!r}",
        )
        _require_cfg(
            isinstance(policy, dict),
            f"{source_id}.service_policies.{svc} must be a mapping",
        )
        ov = policy.get("overlay_verifier")
        if ov is None:
            continue
        _require_cfg(
            isinstance(ov, dict),
            f"{source_id}.{svc}.overlay_verifier must be a mapping",
        )
        for url_key in ("simple_index_url", "generic_base_url", "pypi_index_url"):
            if ov.get(url_key) is not None:
                _validate_cfg_url(
                    ov[url_key],
                    f"{source_id}.{svc}.overlay_verifier.{url_key}",
                    url_policy,
                )
    return dict(raw_policies)


def load_sources_config(
    path: Path,
    *,
    url_policy: UrlPolicy = DEFAULT_URL_POLICY,
) -> SourcesConfig:
    """Load and strictly validate pack/unsure_sources.yaml."""
    if not path.is_file():
        msg = f"missing sources catalog: {path}"
        raise ConfigError(msg)
    text = path.read_text(encoding="utf-8")
    try:
        root_node = yaml.compose(text, Loader=yaml.SafeLoader)
        if root_node is not None:
            _check_yaml_duplicates(root_node, set())
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        msg = f"invalid YAML in {path}: {exc}"
        raise ConfigError(msg) from exc

    _require_cfg(
        isinstance(raw, dict) and set(raw) == {"schema_version", "defaults", "sources"},
        f"{path} must contain exact top-level keys schema_version, defaults, sources",
    )
    schema_ver = raw["schema_version"]
    _require_cfg(
        isinstance(schema_ver, int)
        and not isinstance(schema_ver, bool)
        and schema_ver == 1,
        f"{path} schema_version must equal 1",
    )
    defaults = _validate_defaults(raw["defaults"])
    raw_sources = raw["sources"]
    _require_cfg(
        isinstance(raw_sources, list) and bool(raw_sources),
        f"{path} sources must be a non-empty list",
    )

    seen_ids: set[str] = set()
    claimed_pairs: set[tuple[str, str]] = set()
    sources: list[SourceConfig] = []

    for idx, item in enumerate(raw_sources):
        _require_cfg(isinstance(item, dict), f"sources[{idx}] must be a mapping")
        src_id = item.get("id")
        _require_cfg(
            isinstance(src_id, str) and bool(SOURCE_ID_RE.fullmatch(src_id)),
            f"sources[{idx}].id invalid: {src_id!r}",
        )
        _require_cfg(src_id not in seen_ids, f"duplicate source id: {src_id!r}")
        seen_ids.add(src_id)

        backend = item.get("backend")
        _require_cfg(
            isinstance(backend, str) and backend in EXTERNAL_VENDOR_BACKENDS,
            f"{src_id}.backend {backend!r} forbidden (primary backends cuda/rocm/cann disallowed)",
        )
        display_name = item.get("display_name")
        _require_cfg(
            isinstance(display_name, str) and bool(display_name.strip()),
            f"{src_id}.display_name must be non-empty",
        )
        adapter = item.get("adapter")
        _require_cfg(
            isinstance(adapter, str) and adapter in ADAPTER_REGISTRY,
            f"{src_id}.adapter unknown: {adapter!r}",
        )
        raw_services = item.get("services")
        _require_cfg(
            isinstance(raw_services, list)
            and bool(raw_services)
            and all(isinstance(s, str) and s in ALLOWED_SERVICES for s in raw_services)
            and len(set(raw_services)) == len(raw_services),
            f"{src_id}.services invalid: {raw_services!r}",
        )
        for svc in raw_services:
            pair = (backend, svc)
            _require_cfg(
                pair not in claimed_pairs,
                f"duplicate source claim for ({backend}, {svc})",
            )
            claimed_pairs.add(pair)

        raw_urls = item.get("urls")
        _require_cfg(
            isinstance(raw_urls, list) and bool(raw_urls),
            f"{src_id}.urls must be a non-empty list",
        )
        urls = tuple(
            _validate_cfg_url(u, f"{src_id}.urls[{u_i}]", url_policy)
            for u_i, u in enumerate(raw_urls)
        )
        ref_url = item.get("reference_url")
        if ref_url is not None:
            ref_url = _validate_cfg_url(ref_url, f"{src_id}.reference_url", url_policy)

        follow_cfg: FollowLinksConfig | None = None
        if "follow_links" in item and item["follow_links"] is not None:
            fl = item["follow_links"]
            _require_cfg(
                isinstance(fl, dict),
                f"{src_id}.follow_links must be a mapping",
            )
            url_re = _compile_anchored_regex(
                fl.get("url_regex"),
                f"{src_id}.follow_links.url_regex",
            )
            raw_title_re = fl.get("title_regex")
            _require_cfg(
                isinstance(raw_title_re, str) and bool(raw_title_re),
                f"{src_id}.follow_links.title_regex must be non-empty",
            )
            try:
                title_re = re.compile(raw_title_re)
            except re.error as exc:
                msg = f"{src_id}.follow_links.title_regex invalid: {exc}"
                raise ConfigError(msg) from exc
            max_pages = _require_pos_int(
                fl.get("max_child_pages"),
                f"{src_id}.follow_links.max_child_pages",
            )
            follow_cfg = FollowLinksConfig(
                url_regex=url_re,
                title_regex=title_re,
                max_child_pages=max_pages,
            )

        raw_img_res = item.get("allowed_image_regexes")
        _require_cfg(
            isinstance(raw_img_res, list) and bool(raw_img_res),
            f"{src_id}.allowed_image_regexes must be non-empty",
        )
        img_res = tuple(
            _compile_anchored_regex(pat, f"{src_id}.allowed_image_regexes[{r_i}]")
            for r_i, pat in enumerate(raw_img_res)
        )

        rt_res = item.get("runtime_resolution") or {}
        _require_cfg(
            isinstance(rt_res, dict),
            f"{src_id}.runtime_resolution must be a mapping",
        )
        svc_policies = _validate_service_policies(
            item.get("service_policies"),
            raw_services,
            src_id,
            url_policy,
        )
        allowed_cpu = tuple(str(x) for x in (item.get("allowed_cpu_platforms") or ()))
        rejected_cpu = tuple(str(x) for x in (item.get("rejected_cpu_platforms") or ()))

        sources.append(
            SourceConfig(
                id=src_id,
                backend=backend,
                display_name=display_name.strip(),
                adapter=adapter,
                services=tuple(raw_services),
                urls=urls,
                reference_url=ref_url,
                follow_links=follow_cfg,
                allowed_image_regexes=img_res,
                runtime_resolution=dict(rt_res),
                service_policies=svc_policies,
                allowed_cpu_platforms=allowed_cpu,
                rejected_cpu_platforms=rejected_cpu,
            ),
        )

    return SourcesConfig(
        schema_version=schema_ver,
        defaults=defaults,
        sources=tuple(sources),
    )


# ---------------------------------------------------------------------------
# HTML5 implicit-closure table and link parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HtmlLink:
    """Extracted hyperlink element."""

    href: str
    text: str
    title: str
    requires_python: str | None


@dataclass(frozen=True)
class HtmlTable:
    """Extracted HTML table with cell-level code spans and section context."""

    heading_path: tuple[str, ...]
    rows: list[list[str]]
    code_spans_by_cell: list[list[list[str]]]


@dataclass(frozen=True)
class HtmlDocument:
    """Parsed read-only representation of an untrusted HTML page."""

    title: str
    links: list[HtmlLink]
    tables: list[HtmlTable]
    code_blocks: list[str]


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _parse_span_attr(attrs: dict[str, str | None], name: str) -> int:
    raw = attrs.get(name)
    if raw is None:
        return 1
    try:
        val = int(raw.strip())
    except ValueError:
        return 1
    return max(1, min(16, val))


@dataclass
class _TableBuffer:
    heading_path: tuple[str, ...]
    rows: list[list[str]] = field(default_factory=list)
    code_spans_by_cell: list[list[list[str]]] = field(default_factory=list)
    pending_rowspans: dict[int, tuple[int, str, list[str]]] = field(
        default_factory=dict,
    )
    current_row: list[tuple[str, list[str]]] | None = None
    current_col: int = 0
    cell_chunks: list[str] | None = None
    cell_codes: list[str] = field(default_factory=list)
    cell_colspan: int = 1
    cell_rowspan: int = 1

    def _fill_rowspans(self) -> None:
        if self.current_row is None:
            return
        while self.current_col in self.pending_rowspans:
            rem, text, codes = self.pending_rowspans.pop(self.current_col)
            self.current_row.append((text, list(codes)))
            if rem > 1:
                self.pending_rowspans[self.current_col] = (rem - 1, text, codes)
            self.current_col += 1

    def flush_cell(self) -> None:
        if self.cell_chunks is None or self.current_row is None:
            return
        text = _normalize_ws("".join(self.cell_chunks))
        codes = [_normalize_ws(c) for c in self.cell_codes if _normalize_ws(c)]
        self._fill_rowspans()
        for offset in range(self.cell_colspan):
            col = self.current_col + offset
            slot_codes = list(codes) if offset == 0 else []
            self.current_row.append((text, slot_codes))
            if self.cell_rowspan > 1:
                self.pending_rowspans[col] = (self.cell_rowspan - 1, text, slot_codes)
        self.current_col += self.cell_colspan
        self.cell_chunks = None
        self.cell_codes = []
        self.cell_colspan = 1
        self.cell_rowspan = 1

    def flush_row(self) -> None:
        self.flush_cell()
        if self.current_row is None:
            return
        self._fill_rowspans()
        if any(text for text, _ in self.current_row):
            self.rows.append([text for text, _ in self.current_row])
            self.code_spans_by_cell.append([codes for _, codes in self.current_row])
        self.current_row = None
        self.current_col = 0

    def start_row(self) -> None:
        self.flush_row()
        self.current_row = []
        self.current_col = 0

    def start_cell(self, colspan: int, rowspan: int) -> None:
        if self.current_row is None:
            self.current_row = []
            self.current_col = 0
        self.flush_cell()
        self.cell_chunks = []
        self.cell_codes = []
        self.cell_colspan = colspan
        self.cell_rowspan = rowspan


class _Html5DocumentParser(HTMLParser):
    """HTMLParser supporting HTML5 omitted table closing tags and colspan/rowspan."""

    _IGNORED_TAGS = frozenset({"script", "style", "noscript", "svg"})
    _BLOCK_SEP_TAGS = frozenset({"br", "p", "div", "li"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignore_depth = 0
        self._in_title = False
        self._title_chunks: list[str] = []
        self._headings_by_level: dict[int, str] = {}
        self._active_heading_level: int | None = None
        self._active_heading_chunks: list[str] = []

        self._in_link = False
        self._link_attrs: dict[str, str | None] = {}
        self._link_chunks: list[str] = []

        self._code_depth = 0
        self._code_chunks: list[str] = []

        self.links: list[HtmlLink] = []
        self.tables: list[HtmlTable] = []
        self.code_blocks: list[str] = []
        self._table_stack: list[_TableBuffer] = []

    def _current_heading_path(self) -> tuple[str, ...]:
        return tuple(
            self._headings_by_level[lvl]
            for lvl in sorted(self._headings_by_level)
            if self._headings_by_level[lvl]
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l in self._IGNORED_TAGS:
            self._ignore_depth += 1
            return
        if self._ignore_depth > 0:
            return

        attr_map = {k.lower(): v for k, v in attrs}
        if tag_l == "title":
            self._in_title = True
            return
        if tag_l in {"h1", "h2", "h3", "h4"}:
            self._active_heading_level = int(tag_l[1])
            self._active_heading_chunks = []
            return
        if tag_l == "a" and "href" in attr_map:
            self._in_link = True
            self._link_attrs = attr_map
            self._link_chunks = []
        elif tag_l in {"code", "pre"}:
            self._code_depth += 1
            if self._code_depth == 1:
                self._code_chunks = []

        if tag_l == "table":
            self._table_stack.append(
                _TableBuffer(heading_path=self._current_heading_path()),
            )
            return

        if self._table_stack:
            tbl = self._table_stack[-1]
            if tag_l in {"thead", "tbody", "tfoot"}:
                tbl.flush_row()
            elif tag_l == "tr":
                tbl.start_row()
            elif tag_l in {"td", "th"}:
                tbl.start_cell(
                    _parse_span_attr(attr_map, "colspan"),
                    _parse_span_attr(attr_map, "rowspan"),
                )
            elif tag_l in self._BLOCK_SEP_TAGS and tbl.cell_chunks is not None:
                tbl.cell_chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in self._IGNORED_TAGS:
            if self._ignore_depth > 0:
                self._ignore_depth -= 1
            return
        if self._ignore_depth > 0:
            return

        if tag_l == "title":
            self._in_title = False
            return
        if tag_l in {"h1", "h2", "h3", "h4"} and self._active_heading_level is not None:
            level = self._active_heading_level
            text = _normalize_ws("".join(self._active_heading_chunks))
            if text:
                self._headings_by_level[level] = text
                for lower_lvl in list(self._headings_by_level):
                    if lower_lvl > level:
                        del self._headings_by_level[lower_lvl]
            self._active_heading_level = None
            self._active_heading_chunks = []
            return
        if tag_l == "a" and self._in_link:
            href = (self._link_attrs.get("href") or "").strip()
            if href:
                self.links.append(
                    HtmlLink(
                        href=href,
                        text=_normalize_ws("".join(self._link_chunks)),
                        title=_normalize_ws(self._link_attrs.get("title") or ""),
                        requires_python=self._link_attrs.get("data-requires-python"),
                    ),
                )
            self._in_link = False
            self._link_attrs = {}
            self._link_chunks = []
        elif tag_l in {"code", "pre"} and self._code_depth > 0:
            self._code_depth -= 1
            if self._code_depth == 0:
                code_text = _normalize_ws("".join(self._code_chunks))
                if code_text:
                    self.code_blocks.append(code_text)
                    if (
                        self._table_stack
                        and self._table_stack[-1].cell_chunks is not None
                    ):
                        self._table_stack[-1].cell_codes.append(code_text)
                self._code_chunks = []

        if not self._table_stack:
            return
        tbl = self._table_stack[-1]
        if tag_l in {"td", "th"}:
            tbl.flush_cell()
        elif tag_l in {"tr", "thead", "tbody", "tfoot"}:
            tbl.flush_row()
        elif tag_l == "table":
            tbl.flush_row()
            finished = self._table_stack.pop()
            if finished.rows:
                self.tables.append(
                    HtmlTable(
                        heading_path=finished.heading_path,
                        rows=finished.rows,
                        code_spans_by_cell=finished.code_spans_by_cell,
                    ),
                )

    def handle_data(self, data: str) -> None:
        if self._ignore_depth > 0:
            return
        if self._in_title:
            self._title_chunks.append(data)
        if self._active_heading_level is not None:
            self._active_heading_chunks.append(data)
        if self._in_link:
            self._link_chunks.append(data)
        if self._code_depth > 0:
            self._code_chunks.append(data)
        if self._table_stack and self._table_stack[-1].cell_chunks is not None:
            self._table_stack[-1].cell_chunks.append(data)

    def close(self) -> None:
        super().close()
        while self._table_stack:
            tbl = self._table_stack.pop()
            tbl.flush_row()
            if tbl.rows:
                self.tables.append(
                    HtmlTable(
                        heading_path=tbl.heading_path,
                        rows=tbl.rows,
                        code_spans_by_cell=tbl.code_spans_by_cell,
                    ),
                )


def parse_html_document(html_text: str) -> HtmlDocument:
    """Parse untrusted HTML into headings, links, tables, and code blocks."""
    parser = _Html5DocumentParser()
    parser.feed(html_text)
    parser.close()
    return HtmlDocument(
        title=_normalize_ws("".join(parser._title_chunks)),  # noqa: SLF001
        links=parser.links,
        tables=parser.tables,
        code_blocks=parser.code_blocks,
    )


def parse_html_tables(html_text: str) -> list[HtmlTable]:
    """Extract HTML tables, handling HTML5 omitted closing tags and spans."""
    return parse_html_document(html_text).tables


# ---------------------------------------------------------------------------
# Read-only in-memory distribution archive inspection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DistributionMetadata:
    """Parsed Core Metadata from a wheel METADATA or sdist PKG-INFO."""

    name: str
    version: str
    requires_python: str | None
    requires_dist: tuple[str, ...]
    dynamic: tuple[str, ...]


def _read_zip_member_bytes(
    raw_bytes: bytes,
    *,
    archive_label: str,
    member_label: str,
    matcher: Callable[[PurePosixPath], bool],
    max_metadata_bytes: int,
    max_members: int | None = None,
    reject_empty: bool = False,
    reject_any_symlink: bool = False,
) -> bytes:
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            infos = zf.infolist()
            if max_members is not None and len(infos) > max_members:
                msg = (
                    f"{archive_label} archive exceeds member limit "
                    f"({len(infos)} > {max_members})"
                )
                raise ArchiveVerificationError(msg)
            matches: list[zipfile.ZipInfo] = []
            for info in infos:
                posix = PurePosixPath(info.filename)
                if (
                    info.filename.startswith("/")
                    or "\\" in info.filename
                    or ".." in posix.parts
                ):
                    msg = f"unsafe {archive_label} entry path: {info.filename!r}"
                    raise ArchiveVerificationError(msg)
                unix_mode = (info.external_attr >> 16) & 0o170000
                if reject_any_symlink and unix_mode == 0o120000:
                    msg = (
                        f"symlink entry forbidden in {archive_label}: {info.filename!r}"
                    )
                    raise ArchiveVerificationError(msg)
                if matcher(posix):
                    if unix_mode == 0o120000 or info.is_dir():
                        msg = (
                            f"non-regular or symlink {member_label} entry forbidden: "
                            f"{info.filename!r}"
                        )
                        raise ArchiveVerificationError(msg)
                    matches.append(info)
            if len(matches) != 1:
                msg = (
                    f"expected exactly 1 {member_label} in {archive_label}, "
                    f"found {len(matches)}"
                )
                raise ArchiveVerificationError(msg)
            target = matches[0]
            if (reject_empty and target.file_size <= 0) or (
                target.file_size > max_metadata_bytes
            ):
                msg = (
                    f"{archive_label} {member_label} size {target.file_size} "
                    f"exceeds cap {max_metadata_bytes}"
                )
                raise ArchiveVerificationError(msg)
            with zf.open(target) as handle:
                data = handle.read(max_metadata_bytes + 1)
            if len(data) > max_metadata_bytes:
                msg = (
                    f"{archive_label} {member_label} decompressed bytes exceed cap "
                    f"{max_metadata_bytes}"
                )
                raise ArchiveVerificationError(msg)
            return data
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
        msg = f"invalid {archive_label} zip archive: {exc}"
        raise ArchiveVerificationError(msg) from exc


def _read_wheel_metadata_bytes(raw_bytes: bytes, *, max_metadata_bytes: int) -> bytes:
    return _read_zip_member_bytes(
        raw_bytes,
        archive_label="wheel",
        member_label="dist-info/METADATA",
        matcher=lambda posix: (
            len(posix.parts) == 2
            and posix.parts[0].endswith(".dist-info")
            and posix.parts[1] == "METADATA"
        ),
        max_metadata_bytes=max_metadata_bytes,
    )


def _read_zip_sdist_pkg_info_bytes(
    raw_bytes: bytes,
    *,
    max_metadata_bytes: int,
) -> bytes:
    return _read_zip_member_bytes(
        raw_bytes,
        archive_label="zip sdist",
        member_label="top-level PKG-INFO",
        matcher=lambda posix: (
            len(posix.parts) == 2
            and bool(posix.parts[0])
            and posix.parts[0] != "."
            and posix.parts[1] == "PKG-INFO"
        ),
        max_metadata_bytes=max_metadata_bytes,
        max_members=MAX_ZIP_SDIST_MEMBERS,
        reject_empty=True,
        reject_any_symlink=True,
    )


def _read_sdist_pkg_info_bytes(raw_bytes: bytes, *, max_metadata_bytes: int) -> bytes:
    try:
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tf:
            members = tf.getmembers()
            if len(members) > MAX_TAR_MEMBERS:
                msg = f"tar archive exceeds member limit ({len(members)} > {MAX_TAR_MEMBERS})"
                raise ArchiveVerificationError(msg)
            matches: list[tarfile.TarInfo] = []
            for member in members:
                posix = PurePosixPath(member.name)
                if member.name.startswith("/") or ".." in posix.parts:
                    msg = f"unsafe tar entry path: {member.name!r}"
                    raise ArchiveVerificationError(msg)
                if len(posix.parts) == 2 and posix.parts[1] == "PKG-INFO":
                    if not member.isfile():
                        msg = (
                            f"non-regular PKG-INFO tar entry forbidden: {member.name!r}"
                        )
                        raise ArchiveVerificationError(msg)
                    matches.append(member)
            if len(matches) != 1:
                msg = f"expected exactly 1 top-level PKG-INFO in sdist, found {len(matches)}"
                raise ArchiveVerificationError(msg)
            target = matches[0]
            if target.size <= 0 or target.size > max_metadata_bytes:
                msg = f"sdist PKG-INFO size {target.size} outside (0, {max_metadata_bytes}]"
                raise ArchiveVerificationError(msg)
            extracted = tf.extractfile(target)
            if extracted is None:
                msg = f"unable to read tar member {target.name!r}"
                raise ArchiveVerificationError(msg)
            data = extracted.read(max_metadata_bytes + 1)
            if len(data) > max_metadata_bytes:
                msg = f"sdist PKG-INFO exceeded cap {max_metadata_bytes}"
                raise ArchiveVerificationError(msg)
            return data
    except tarfile.TarError as exc:
        msg = f"invalid tar.gz sdist archive: {exc}"
        raise ArchiveVerificationError(msg) from exc


def inspect_distribution_metadata(
    raw_bytes: bytes,
    *,
    filename: str,
    expected_sha256: str | None = None,
    max_metadata_bytes: int = 1048576,
) -> DistributionMetadata:
    """Safely inspect wheel METADATA or sdist PKG-INFO in memory without code execution."""
    if expected_sha256 is not None:
        if not SHA256_HEX_RE.fullmatch(expected_sha256):
            msg = f"malformed expected sha256 digest: {expected_sha256!r}"
            raise ArchiveVerificationError(msg)
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha.lower() != expected_sha256.lower():
            msg = (
                f"archive sha256 mismatch: expected {expected_sha256}, got {actual_sha}"
            )
            raise ArchiveVerificationError(msg)

    if filename.endswith(".whl"):
        meta_bytes = _read_wheel_metadata_bytes(
            raw_bytes,
            max_metadata_bytes=max_metadata_bytes,
        )
    elif filename.endswith((".tar.gz", ".tgz")):
        meta_bytes = _read_sdist_pkg_info_bytes(
            raw_bytes,
            max_metadata_bytes=max_metadata_bytes,
        )
    elif filename.endswith(".zip"):
        meta_bytes = _read_zip_sdist_pkg_info_bytes(
            raw_bytes,
            max_metadata_bytes=max_metadata_bytes,
        )
    else:
        msg = f"unsupported archive extension: {filename!r}"
        raise ArchiveVerificationError(msg)

    try:
        text = meta_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        msg = f"invalid UTF-8 in package metadata: {exc}"
        raise ArchiveVerificationError(msg) from exc

    parsed = HeaderParser().parsestr(text)
    name = (parsed.get("Name") or "").strip()
    ver = (parsed.get("Version") or "").strip()
    if not name or not ver:
        msg = f"package metadata missing Name or Version in {filename!r}"
        raise ArchiveVerificationError(msg)
    req_py_raw = parsed.get("Requires-Python")
    req_py = (
        req_py_raw.strip()
        if isinstance(req_py_raw, str) and req_py_raw.strip()
        else None
    )
    req_dist = tuple(
        v.strip() for v in parsed.get_all("Requires-Dist", []) if v.strip()
    )
    dynamic = tuple(v.strip() for v in parsed.get_all("Dynamic", []) if v.strip())
    return DistributionMetadata(
        name=name,
        version=ver,
        requires_python=req_py,
        requires_dist=req_dist,
        dynamic=dynamic,
    )


# ---------------------------------------------------------------------------
# Normalization & candidate validation
# ---------------------------------------------------------------------------


def normalize_dtk_version(raw: str) -> str:
    """Normalize DTK runtime tokens (26.04, dtk2610, dtk26041-72cu-0915) to dotted form."""
    if not isinstance(raw, str):
        msg = f"DTK version must be a string: {raw!r}"
        raise SyncUnsureError(msg)
    token = raw.strip().lower()
    token = token.removeprefix("dtk")
    token = token.split("-", 1)[0]
    if re.fullmatch(r"[0-9]{2}\.[0-9]{2}(?:\.[0-9]+)?", token):
        return token
    m4 = re.fullmatch(r"([0-9]{2})([0-9]{2})", token)
    if m4:
        return f"{m4.group(1)}.{m4.group(2)}"
    m5 = re.fullmatch(r"([0-9]{2})([0-9]{2})([0-9])", token)
    if m5:
        return f"{m5.group(1)}.{m5.group(2)}.{m5.group(3)}"
    msg = f"unrecognized DTK runtime version format: {raw!r}"
    raise SyncUnsureError(msg)


def _strip_digest_from_ref(ref: str) -> str:
    return ref.split("@", 1)[0]


def validate_candidate_ref(
    image_ref: str,
    allowed_patterns: Sequence[re.Pattern[str]],
) -> tuple[bool, str | None, str | None]:
    """Validate candidate OCI ref against injection, -vanilla, and vendor allowlists."""
    if (
        not isinstance(image_ref, str)
        or not image_ref
        or len(image_ref) > 512
        or image_ref != image_ref.strip()
        or image_ref.startswith("-")
        or "://" in image_ref
        or _has_control_or_whitespace(image_ref)
        or not IMAGE_REF_RE.fullmatch(image_ref)
        or ":" not in image_ref.rsplit("/", 1)[-1]
    ):
        return (
            False,
            "flag_injection_or_invalid_ref",
            f"invalid or unsafe candidate image reference: {image_ref!r}",
        )

    last_part = image_ref.rsplit("/", 1)[-1]
    tag = last_part.split(":", 1)[1].split("@", 1)[0]
    if tag.endswith("-vanilla") or "-vanilla-" in tag:
        return (
            False,
            "vanilla_tag_forbidden",
            f"candidate image uses retired -vanilla tag: {image_ref}",
        )

    if not any(pat.fullmatch(image_ref) for pat in allowed_patterns):
        return (
            False,
            "disallowed_registry_or_repo",
            f"candidate image outside source allowed_image_regexes: {image_ref}",
        )
    return True, None, None


# ---------------------------------------------------------------------------
# Pluggable Source Adapters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawCandidate:
    """Candidate discovered from a public vendor source prior to crane verification."""

    source_id: str
    backend: str
    service: str
    image_ref: str
    engine_version: str
    runtime_hint: str | None
    ppu_sdk_hint: str | None
    python_hint: str | None
    provenance_url: str
    priority: int = 0
    date_hint: int = 0
    unparsed: bool = False


@dataclass
class AdapterOutput:
    """Result returned by a vendor source adapter."""

    candidates: list[RawCandidate] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class SourceAdapter:
    """Base interface for public vendor release adapters."""

    def extract(
        self,
        source: SourceConfig,
        defaults: DefaultsConfig,
        fetcher: HttpFetcher,
    ) -> AdapterOutput:
        raise NotImplementedError


ADAPTER_REGISTRY: dict[str, type[SourceAdapter]] = {}


def register_adapter(adapter_id: str):
    """Register a concrete SourceAdapter implementation under adapter_id."""

    def decorator(cls: type[SourceAdapter]) -> type[SourceAdapter]:
        ADAPTER_REGISTRY[adapter_id] = cls
        return cls

    return decorator


def _extract_image_tokens_from_cell(
    cell_text: str,
    cell_codes: Sequence[str],
) -> list[str]:
    tokens: list[str] = []
    sources = list(cell_codes) if cell_codes else [cell_text]
    for raw in sources:
        cleaned = raw.strip()
        if cleaned.startswith("docker pull "):
            cleaned = cleaned[len("docker pull ") :].strip()
        for part in cleaned.split():
            if part in {"docker", "pull"}:
                continue
            tokens.append(part.strip("`'\""))
    return tokens


def _parse_hggc_ref_metadata(
    token: str,
    *,
    core_versions: dict[str, str],
    page_title: str,
) -> tuple[str, str, str | None, int] | None:
    std_match = HGGC_STD_TAG_RE.search(token)
    if std_match:
        svc = std_match.group("svc")
        eng = std_match.group("engine")
        sdk = std_match.group("sdk")
        date_raw = std_match.group("date")
        date_int = int(date_raw) if date_raw and date_raw.isdigit() else 0
        return svc, eng, sdk, date_int

    legacy_match = HGGC_LEGACY_TAG_RE.search(token)
    if legacy_match:
        eng = legacy_match.group("engine")
        svc: str | None = None
        for candidate_svc in ("vllm", "sglang"):
            comp_ver = core_versions.get(candidate_svc, "")
            if comp_ver and comp_ver.startswith(eng):
                svc = candidate_svc
                break
        if svc is None:
            lower_title = page_title.lower()
            if "sglang" in lower_title:
                svc = "sglang"
            elif "vllm" in lower_title:
                svc = "vllm"
        if svc is not None:
            raw_sdk = core_versions.get("ppu sdk")
            if raw_sdk is not None:
                try:
                    Version(raw_sdk)
                except InvalidVersion:
                    raw_sdk = None
            return svc, eng, raw_sdk, 0
    return None


@register_adapter("hggc_aliyun_ppu")
class HggcAliyunPpuAdapter(SourceAdapter):
    """Discover T-Head PPU (HGGC) vLLM/SGLang releases from Alibaba Cloud Help Center."""

    def extract(
        self,
        source: SourceConfig,
        defaults: DefaultsConfig,
        fetcher: HttpFetcher,
    ) -> AdapterOutput:
        queue: list[tuple[str, bool]] = [(url, True) for url in source.urls]
        visited: set[str] = set()
        child_count = 0
        output = AdapterOutput()

        while queue:
            page_url, is_seed = queue.pop(0)
            if page_url in visited:
                continue
            visited.add(page_url)

            try:
                html = fetcher.fetch_text(
                    page_url,
                    max_bytes=defaults.max_doc_bytes,
                    timeout=float(defaults.http_timeout_seconds),
                )
            except HttpStatusError as exc:
                if is_seed or exc.status >= 500:
                    raise
                output.notes.append(
                    f"Skipped unreachable child page {page_url}: HTTP {exc.status}",
                )
                continue

            doc = parse_html_document(html)

            if source.follow_links is not None:
                for link in doc.links:
                    resolved = urllib.parse.urljoin(page_url, link.href).split("#", 1)[
                        0
                    ]
                    if resolved in visited or any(u == resolved for u, _ in queue):
                        continue
                    if not source.follow_links.url_regex.fullmatch(resolved):
                        continue
                    label = f"{link.text} {link.title}".strip()
                    if not source.follow_links.title_regex.search(label):
                        continue
                    if child_count >= source.follow_links.max_child_pages:
                        break
                    child_count += 1
                    queue.append((resolved, False))

            core_versions = self._extract_core_versions(doc.tables)
            found_parsed_on_table = False

            for tbl in doc.tables:
                if not tbl.rows:
                    continue
                headers = [h.lower() for h in tbl.rows[0]]
                addr_col = self._find_col(headers, ("image address", "镜像地址"))
                type_col = self._find_col(headers, ("image type", "镜像类型"))
                if addr_col is None:
                    continue
                for r_idx in range(1, len(tbl.rows)):
                    row = tbl.rows[r_idx]
                    if addr_col >= len(row):
                        continue
                    if (
                        type_col is not None
                        and type_col < len(row)
                        and "scheduler" in row[type_col].lower()
                    ):
                        continue
                    cell_codes = (
                        tbl.code_spans_by_cell[r_idx][addr_col]
                        if r_idx < len(tbl.code_spans_by_cell)
                        and addr_col < len(tbl.code_spans_by_cell[r_idx])
                        else []
                    )
                    for token in _extract_image_tokens_from_cell(
                        row[addr_col],
                        cell_codes,
                    ):
                        if (
                            "/" not in token
                            and ":" not in token
                            and not token.startswith("-")
                        ):
                            continue
                        parsed = _parse_hggc_ref_metadata(
                            token,
                            core_versions=core_versions,
                            page_title=doc.title,
                        )
                        if parsed is not None:
                            svc, eng, sdk, date_int = parsed
                            unparsed = False
                            found_parsed_on_table = True
                        else:
                            svc = (
                                "sglang"
                                if "sglang" in (token + doc.title).lower()
                                else "vllm"
                            )
                            eng, sdk, date_int = "", None, 0
                            unparsed = True
                        if svc not in source.services:
                            continue
                        output.candidates.append(
                            RawCandidate(
                                source_id=source.id,
                                backend=source.backend,
                                service=svc,
                                image_ref=token,
                                engine_version=eng,
                                runtime_hint=None,
                                ppu_sdk_hint=sdk,
                                python_hint=None,
                                provenance_url=page_url,
                                priority=0 if unparsed else 2,
                                date_hint=date_int,
                                unparsed=unparsed,
                            ),
                        )

            if not found_parsed_on_table:
                for block in doc.code_blocks:
                    for token in ANY_REGISTRY_TOKEN_RE.findall(block):
                        parsed = _parse_hggc_ref_metadata(
                            token,
                            core_versions=core_versions,
                            page_title=doc.title,
                        )
                        if parsed is None:
                            continue
                        svc, eng, sdk, date_int = parsed
                        if svc not in source.services:
                            continue
                        output.candidates.append(
                            RawCandidate(
                                source_id=source.id,
                                backend=source.backend,
                                service=svc,
                                image_ref=token,
                                engine_version=eng,
                                runtime_hint=None,
                                ppu_sdk_hint=sdk,
                                python_hint=None,
                                provenance_url=page_url,
                                priority=1,
                                date_hint=date_int,
                            ),
                        )

        return output

    @staticmethod
    def _find_col(headers: Sequence[str], keywords: tuple[str, ...]) -> int | None:
        for idx, h in enumerate(headers):
            if any(kw in h for kw in keywords):
                return idx
        return None

    @staticmethod
    def _extract_core_versions(tables: Sequence[HtmlTable]) -> dict[str, str]:
        versions: dict[str, str] = {}
        for tbl in tables:
            if len(tbl.rows) < 2:
                continue
            headers = [h.lower() for h in tbl.rows[0]]
            comp_col = HggcAliyunPpuAdapter._find_col(headers, ("component", "组件"))
            ver_col = HggcAliyunPpuAdapter._find_col(headers, ("version", "版本"))
            if comp_col is None or ver_col is None:
                continue
            for row in tbl.rows[1:]:
                if comp_col < len(row) and ver_col < len(row):
                    comp_name = row[comp_col].strip().lower()
                    comp_ver = row[ver_col].strip()
                    if comp_name == "ppu sdk":
                        try:
                            Version(comp_ver)
                        except InvalidVersion:
                            continue
                    versions[comp_name] = comp_ver
        return versions


@register_adapter("dtk_cookbook_markdown")
class DtkCookbookMarkdownAdapter(SourceAdapter):
    """Discover Hygon DTK vLLM/SGLang images from HYGON-AI/inference-cookbook-das."""

    @staticmethod
    def _split_md_row(line: str) -> list[str]:
        return [cell.strip() for cell in line.strip().strip("|").split("|")]

    def extract(
        self,
        source: SourceConfig,
        defaults: DefaultsConfig,
        fetcher: HttpFetcher,
    ) -> AdapterOutput:
        output = AdapterOutput()
        for url in source.urls:
            text = fetcher.fetch_text(
                url,
                max_bytes=defaults.max_doc_bytes,
                timeout=float(defaults.http_timeout_seconds),
            )
            lines = text.splitlines()
            idx = 0
            while idx < len(lines) - 1:
                line = lines[idx].strip()
                sep = lines[idx + 1].strip()
                if not (
                    line.startswith("|") and line.endswith("|") and sep.startswith("|")
                ):
                    idx += 1
                    continue
                headers = [h.lower() for h in self._split_md_row(line)]
                fw_col = next(
                    (
                        i
                        for i, h in enumerate(headers)
                        if "框架" in h or "framework" in h
                    ),
                    None,
                )
                img_col = next(
                    (i for i, h in enumerate(headers) if "镜像" in h or "image" in h),
                    None,
                )
                if fw_col is None or img_col is None:
                    idx += 1
                    continue
                idx += 2
                while idx < len(lines):
                    row_line = lines[idx].strip()
                    if not (row_line.startswith("|") and row_line.endswith("|")):
                        break
                    cells = self._split_md_row(row_line)
                    idx += 1
                    if max(fw_col, img_col) >= len(cells):
                        continue
                    framework = cells[fw_col].strip().lower()
                    if framework not in source.services:
                        continue
                    raw_img = cells[img_col].strip().strip("`").strip()
                    if raw_img.startswith("docker pull "):
                        raw_img = raw_img[len("docker pull ") :].strip()
                    if not raw_img:
                        continue

                    m = DTK_MAINLINE_RE.fullmatch(raw_img)
                    if m:
                        svc = m.group("svc")
                        if svc != framework:
                            continue
                        eng = m.group("engine")
                        try:
                            parsed_eng = Version(eng)
                        except InvalidVersion:
                            continue
                        if parsed_eng.is_prerelease and not defaults.allow_prereleases:
                            continue
                        dtk_norm = normalize_dtk_version(m.group("dtk"))
                        output.candidates.append(
                            RawCandidate(
                                source_id=source.id,
                                backend=source.backend,
                                service=svc,
                                image_ref=raw_img,
                                engine_version=str(parsed_eng),
                                runtime_hint=dtk_norm,
                                ppu_sdk_hint=None,
                                python_hint=m.group("python"),
                                provenance_url=source.reference_url or url,
                                priority=1,
                            ),
                        )
                        continue

                    if raw_img.startswith(
                        "harbor.sourcefind.cn:5443/hcu/admin/base/",
                    ) and any(
                        tok in raw_img
                        for tok in ("/custom:", "-hotfix", "-sf_", "-scalex")
                    ):
                        output.notes.append(f"Skipped DTK side variant: {raw_img}")
                        continue
                    # Forward unparsed / non-allowlisted / -vanilla / flag refs to security gate.
                    output.candidates.append(
                        RawCandidate(
                            source_id=source.id,
                            backend=source.backend,
                            service=framework,
                            image_ref=raw_img,
                            engine_version="",
                            runtime_hint=None,
                            ppu_sdk_hint=None,
                            python_hint=None,
                            provenance_url=source.reference_url or url,
                            priority=0,
                            unparsed=True,
                        ),
                    )
        return output


@register_adapter("musa_github_releases")
class MusaGithubReleasesAdapter(SourceAdapter):
    """Discover Moore Threads MUSA vLLM releases from GitHub Releases API."""

    def extract(
        self,
        source: SourceConfig,
        defaults: DefaultsConfig,
        fetcher: HttpFetcher,
    ) -> AdapterOutput:
        output = AdapterOutput()
        for url in source.urls:
            raw_text = fetcher.fetch_text(
                url,
                max_bytes=defaults.max_doc_bytes,
                timeout=float(defaults.http_timeout_seconds),
            )
            try:
                releases = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                msg = f"invalid GitHub Releases JSON from {url}: {exc}"
                raise SyncUnsureError(msg) from exc
            if not isinstance(releases, list):
                msg = f"expected JSON array from GitHub Releases API: {url}"
                raise SyncUnsureError(msg)

            for rel in releases:
                if not isinstance(rel, dict):
                    continue
                if rel.get("draft"):
                    continue
                if rel.get("prerelease") and not defaults.allow_prereleases:
                    continue
                tag_name = str(rel.get("tag_name") or "").strip()
                tag_match = MUSA_REL_TAG_RE.fullmatch(tag_name)
                if not tag_match:
                    continue
                engine = tag_match.group("engine")
                try:
                    eng_ver = Version(engine)
                except InvalidVersion:
                    continue
                if eng_ver.is_prerelease and not defaults.allow_prereleases:
                    continue

                body = str(rel.get("body") or "")
                expected_tag = f"v{engine}"
                refs = [
                    token.rstrip(".,);")
                    for token in re.findall(
                        r"registry\.mthreads\.com/[^\s`\"'<>]+",
                        body,
                    )
                ]
                matched_refs = [
                    ref
                    for ref in refs
                    if ":" in ref
                    and ref.rsplit(":", 1)[1]
                    in {expected_tag, f"{expected_tag}-vanilla"}
                ]
                if not matched_refs:
                    continue

                musa_hint = self._extract_musa_version(body)
                py_hint = self._extract_python_version(body)
                prov = str(rel.get("html_url") or source.reference_url or url)
                for ref in matched_refs:
                    output.candidates.append(
                        RawCandidate(
                            source_id=source.id,
                            backend=source.backend,
                            service="vllm",
                            image_ref=ref,
                            engine_version=str(eng_ver),
                            runtime_hint=musa_hint,
                            ppu_sdk_hint=None,
                            python_hint=py_hint,
                            provenance_url=prov,
                            priority=1,
                        ),
                    )
        return output

    @staticmethod
    def _extract_musa_version(body: str) -> str | None:
        stack_candidates: list[str] = []
        for line in body.splitlines():
            lower = line.lower()
            if "torch_musa" in lower or "pytorch" in lower or "musa" in lower:
                for m in MUSA_STACK_RE.finditer(line):
                    stack_candidates.append(m.group("musa"))
        if not stack_candidates:
            m = MUSA_STACK_RE.search(body)
            return m.group("musa") if m else None
        # Prefer the most specific / highest version when consistent.
        return sorted(
            stack_candidates,
            key=lambda v: (_safe_version(v), len(v.split("."))),
            reverse=True,
        )[0]

    @staticmethod
    def _extract_python_version(body: str) -> str | None:
        for line in body.splitlines():
            if "|" in line and "python" in line.lower():
                m = re.search(r"\b(3\.[0-9]+)(?:\.[0-9]+)?\b", line)
                if m:
                    return m.group(1)
        return None


@register_adapter("musa_sglang_docs")
class MusaSglangDocsAdapter(SourceAdapter):
    """Discover Moore Threads MUSA SGLang releases filtered strictly to Intel/AMD."""

    def extract(
        self,
        source: SourceConfig,
        defaults: DefaultsConfig,
        fetcher: HttpFetcher,
    ) -> AdapterOutput:
        output = AdapterOutput()
        allowed_cpus = {c.lower() for c in source.allowed_cpu_platforms}
        rejected_cpus = {c.lower() for c in source.rejected_cpu_platforms}

        for url in source.urls:
            html = fetcher.fetch_text(
                url,
                max_bytes=defaults.max_doc_bytes,
                timeout=float(defaults.http_timeout_seconds),
            )
            doc = parse_html_document(html)
            for tbl in doc.tables:
                if len(tbl.rows) < 2:
                    continue
                headers = [h.lower() for h in tbl.rows[0]]
                cpu_col = next((i for i, h in enumerate(headers) if "cpu" in h), None)
                img_col = next(
                    (i for i, h in enumerate(headers) if "镜像" in h or "image" in h),
                    None,
                )
                if cpu_col is None or img_col is None:
                    continue

                for r_idx in range(1, len(tbl.rows)):
                    row = tbl.rows[r_idx]
                    if max(cpu_col, img_col) >= len(row):
                        continue
                    cpu_val = row[cpu_col].strip()
                    if allowed_cpus and cpu_val.lower() not in allowed_cpus:
                        if cpu_val.lower() in rejected_cpus:
                            output.notes.append(
                                f"Rejected CPU platform {cpu_val!r} row",
                            )
                        continue

                    cell_codes = (
                        tbl.code_spans_by_cell[r_idx][img_col]
                        if r_idx < len(tbl.code_spans_by_cell)
                        and img_col < len(tbl.code_spans_by_cell[r_idx])
                        else []
                    )
                    for token in _extract_image_tokens_from_cell(
                        row[img_col],
                        cell_codes,
                    ):
                        if (
                            "/" not in token
                            and ":" not in token
                            and not token.startswith("-")
                        ):
                            continue
                        m = MUSA_SGLANG_MAINLINE_RE.fullmatch(token)
                        if m:
                            output.candidates.append(
                                RawCandidate(
                                    source_id=source.id,
                                    backend=source.backend,
                                    service="sglang",
                                    image_ref=token,
                                    engine_version=m.group("engine"),
                                    runtime_hint=m.group("musa"),
                                    ppu_sdk_hint=None,
                                    python_hint=None,
                                    provenance_url=url,
                                    priority=1,
                                ),
                            )
                            continue
                        if token.startswith("registry.mthreads.com/"):
                            tag_part = token.rsplit(":", 1)[-1]
                            if (
                                not tag_part.endswith("-vanilla")
                                and not defaults.allow_model_specific_tags
                            ):
                                output.notes.append(
                                    f"Skipped model-specific MUSA side tag: {token}",
                                )
                                continue
                        output.candidates.append(
                            RawCandidate(
                                source_id=source.id,
                                backend=source.backend,
                                service="sglang",
                                image_ref=token,
                                engine_version="",
                                runtime_hint=None,
                                ppu_sdk_hint=None,
                                python_hint=None,
                                provenance_url=url,
                                priority=0,
                                unparsed=True,
                            ),
                        )
        return output


# ---------------------------------------------------------------------------
# Anonymous Crane verification gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CraneResult:
    """Verified anonymous OCI manifest and config inspection result."""

    image_ref: str
    pinned_image_ref: str
    digest: str
    platform: str
    os: str
    architecture: str
    env_map: dict[str, str]
    labels_map: dict[str, str]
    layer_count: int
    foreign_layer_count: int
    url_layer_count: int
    compressed_size_bytes: int = 0
    layer_sizes: tuple[int, ...] = ()
    entrypoint: tuple[str, ...] = ()
    cmd: tuple[str, ...] = ()
    working_dir: str = ""
    history_commands: tuple[str, ...] = ()


AUDIT_SECRET_ENV_KEY_RE = re.compile(
    r"(?:TOKEN|SECRET|PASS(?:WORD)?|API_?KEY|PRIVATE_?KEY|AUTH|CREDENTIAL|COOKIE|SESSION)",
    re.IGNORECASE,
)
AUDIT_SAFE_ENV_PREFIXES: tuple[str, ...] = (
    "DTK_",
    "MUSA_",
    "PPU_",
    "HGGC_",
    "CUDA_",
    "PYTHON",
    "VLLM_",
    "SGLANG_",
    "TORCH_",
    "ROCM_",
    "HIP_",
    "PIP_",
    "RAY_",
    "NCCL_",
    "SAFETENSORS_",
    "HF_",
    "CONDA_",
    "VIRTUAL_ENV",
)
AUDIT_SAFE_ENV_EXACT: frozenset[str] = frozenset({"PATH", "LD_LIBRARY_PATH"})
AUDIT_URL_CREDENTIALS_RE = re.compile(r"(https?://)([^/\s@:]+:[^/\s@]+)@")
AUDIT_URL_QUERY_SECRET_RE = re.compile(
    r"([?&](?:token|key|secret|password|sig|signature|auth|access_token|api_key)=)[^&\s'\"]+",
    re.IGNORECASE,
)
AUDIT_INLINE_SECRET_RE = re.compile(
    r"((?:--(?:token|password|api-key|secret|auth)[=\s]+)|(?:\b[A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|API_KEY|PRIVATE_KEY)=))[^\s'\";]+",
    re.IGNORECASE,
)
AUDIT_BEARER_RE = re.compile(
    r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}",
    re.IGNORECASE,
)
AUDIT_KNOWN_TOKEN_RE = re.compile(
    r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat|glpat|sk)-[A-Za-z0-9_-]{8,}\b",
)
AUDIT_BUNDLED_PKG_HINT_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"(?P<pkg>vllm[-_]omni|vllm[-_]hcu|vllm[-_]musa|vllm|sglang|cache[-_]dit|"
    r"lmcache|nixl(?:[-_]cu(?:12|13))?|mooncake[-_]transfer[-_]engine|"
    r"fastsafetensors|flash[-_]attn|flash[-_]mla|torch|triton|numpy|"
    r"opencv[-_]python(?:[-_]headless)?|transformers|diffusers|ray)"
    r"(?:==|-)v?(?P<ver>[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:(?:a|b|rc|\.post|\.dev)[0-9]+)?(?:\+[A-Za-z0-9._]+)?)",
    re.IGNORECASE,
)
MAX_AUDIT_HISTORY_TAIL = 16
MAX_AUDIT_TEXT_CHARS = 200
MAX_AUDIT_PKG_HINTS = 32
AUDIT_LARGE_IMAGE_GIB = 10.0
AUDIT_LARGE_LAYER_COUNT = 25
AUDIT_SQUASH_MIN_LAYERS = 20
AUDIT_SQUASH_MAX_GIB = 15.0
AUDIT_SQUASH_LEAN_MAX_LAYERS = 10


def _sanitize_audit_text(text: str, *, max_chars: int = MAX_AUDIT_TEXT_CHARS) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    collapsed = AUDIT_URL_CREDENTIALS_RE.sub(r"\1<redacted>@", collapsed)
    collapsed = AUDIT_URL_QUERY_SECRET_RE.sub(r"\1<redacted>", collapsed)
    collapsed = AUDIT_INLINE_SECRET_RE.sub(r"\1<redacted>", collapsed)
    collapsed = AUDIT_BEARER_RE.sub(r"\1 <redacted>", collapsed)
    collapsed = AUDIT_KNOWN_TOKEN_RE.sub("<redacted>", collapsed)
    if len(collapsed) > max_chars:
        return collapsed[: max_chars - 3] + "..."
    return collapsed


def build_layer_audit(crane_res: CraneResult) -> dict[str, Any]:
    """Derive bounded, secret-scrubbed OCI layer/config audit metadata for recipe review."""
    compressed_bytes = max(0, int(crane_res.compressed_size_bytes))
    compressed_gib = round(compressed_bytes / (1024**3), 2)
    largest_layers_mib = [
        round(size / (1024**2), 1)
        for size in sorted(crane_res.layer_sizes, reverse=True)[:3]
    ]

    entrypoint = [_sanitize_audit_text(tok) for tok in crane_res.entrypoint]
    cmd = [_sanitize_audit_text(tok) for tok in crane_res.cmd]
    working_dir = _sanitize_audit_text(crane_res.working_dir)

    relevant_env: dict[str, str] = {}
    for key in sorted(crane_res.env_map):
        if AUDIT_SECRET_ENV_KEY_RE.search(key):
            continue
        if key in AUDIT_SAFE_ENV_EXACT or key.startswith(AUDIT_SAFE_ENV_PREFIXES):
            relevant_env[key] = _sanitize_audit_text(crane_res.env_map[key])

    sanitized_history = [
        _sanitize_audit_text(entry)
        for entry in crane_res.history_commands
        if entry.strip()
    ]
    history_tail = sanitized_history[-MAX_AUDIT_HISTORY_TAIL:]

    history_blob = "\n".join(sanitized_history)
    env_label_blob = "\n".join(
        [
            crane_res.image_ref,
            *(f"{k}={v}" for k, v in relevant_env.items()),
            *(
                f"{k}={_sanitize_audit_text(v)}"
                for k, v in sorted(crane_res.labels_map.items())
                if not AUDIT_SECRET_ENV_KEY_RE.search(k)
            ),
        ],
    )
    combined_blob = f"{env_label_blob}\n{history_blob}"

    has_tini = any("tini" in tok.lower() for tok in (*entrypoint, *cmd)) or bool(
        re.search(r"\btini\b", history_blob, re.IGNORECASE),
    )
    has_vllm_omni = bool(re.search(r"\bvllm[-_]omni\b", combined_blob, re.IGNORECASE))
    has_lmcache = bool(re.search(r"\blmcache\b", combined_blob, re.IGNORECASE))
    has_nixl = bool(
        re.search(r"\bnixl(?:[-_]cu(?:12|13)|[-_]ep)?\b", combined_blob, re.IGNORECASE),
    )
    has_cache_dit = bool(re.search(r"\bcache[-_]dit\b", combined_blob, re.IGNORECASE))
    has_pip_conf_mention = bool(
        re.search(r"pip\.conf", history_blob, re.IGNORECASE),
    ) or any(
        k in crane_res.env_map
        for k in ("PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_CONFIG_FILE")
    )
    vllm_use_v1_env = crane_res.env_map.get("VLLM_USE_V1")
    virtual_env = crane_res.env_map.get("VIRTUAL_ENV", "").strip()
    path_entries = [
        p.rstrip("/") for p in crane_res.env_map.get("PATH", "").split(":") if p
    ]
    venv_not_on_path = bool(
        virtual_env and f"{virtual_env.rstrip('/')}/bin" not in path_entries,
    )

    pkg_hints: set[str] = set()
    for match in AUDIT_BUNDLED_PKG_HINT_RE.finditer(combined_blob):
        pkg = match.group("pkg").lower().replace("_", "-")
        ver = match.group("ver")
        pkg_hints.add(f"{pkg}=={ver}")
    bundled_package_hints = sorted(pkg_hints)[:MAX_AUDIT_PKG_HINTS]

    warnings: list[str] = []
    if entrypoint and not any("tini" in tok.lower() for tok in entrypoint):
        warnings.append(f"custom_base_entrypoint:{' '.join(entrypoint[:4])}")
    if not has_tini:
        warnings.append("base_missing_tini")
    if (
        compressed_gib >= AUDIT_LARGE_IMAGE_GIB
        or crane_res.layer_count >= AUDIT_LARGE_LAYER_COUNT
    ):
        warnings.append(
            f"large_base_image:{crane_res.layer_count}_layers_{compressed_gib}GiB",
        )
    if crane_res.foreign_layer_count > 0 or crane_res.url_layer_count > 0:
        warnings.append(
            f"foreign_or_url_layers:{crane_res.foreign_layer_count}_foreign_{crane_res.url_layer_count}_url",
        )
    if has_vllm_omni:
        warnings.append("base_mentions_vllm_omni")
    if has_lmcache:
        warnings.append("base_mentions_lmcache")
    if has_nixl:
        warnings.append("base_mentions_nixl")
    if has_cache_dit:
        warnings.append("base_mentions_cache_dit")
    if has_pip_conf_mention:
        warnings.append("base_mentions_pip_conf_or_index")
    if re.search(r"/vllm[-_]omni:", crane_res.image_ref, re.IGNORECASE):
        warnings.append("plugin_named_base_tag_verify_inner_vllm_version")
    if vllm_use_v1_env is not None:
        warnings.append(
            f"base_sets_VLLM_USE_V1={_sanitize_audit_text(vllm_use_v1_env)}",
        )
    if venv_not_on_path:
        warnings.append(f"venv_not_on_path:{_sanitize_audit_text(virtual_env)}")

    has_foreign_or_url = (
        crane_res.foreign_layer_count > 0 or crane_res.url_layer_count > 0
    )
    if compressed_gib >= AUDIT_SQUASH_MAX_GIB:
        squash_recommendation = "no_squash"
        squash_reason = (
            f"compressed base size {compressed_gib} GiB >= {AUDIT_SQUASH_MAX_GIB} GiB; "
            "set PACK_SQUASH=false while keeping PACK_PRESERVE_BASE_LAYERS=true so all "
            "base and foreign layers are still uploaded"
        )
        warnings.append(f"recommend_no_squash_oversized:{compressed_gib}GiB")
    elif (
        crane_res.layer_count <= AUDIT_SQUASH_LEAN_MAX_LAYERS and not has_foreign_or_url
    ):
        squash_recommendation = "no_squash"
        squash_reason = (
            f"lean base image ({crane_res.layer_count} layers <= "
            f"{AUDIT_SQUASH_LEAN_MAX_LAYERS}, 0 foreign/url layers); set PACK_SQUASH=false "
            "while keeping PACK_PRESERVE_BASE_LAYERS=true so all base layers are uploaded"
        )
        warnings.append(
            f"recommend_no_squash_lean_base:{crane_res.layer_count}_layers",
        )
    elif crane_res.layer_count >= AUDIT_SQUASH_MIN_LAYERS or has_foreign_or_url:
        squash_recommendation = "squash"
        squash_reason = (
            f"fragmented or foreign-layer base ({crane_res.layer_count} layers, "
            f"{crane_res.foreign_layer_count} foreign, {crane_res.url_layer_count} url, "
            f"{compressed_gib} GiB < {AUDIT_SQUASH_MAX_GIB} GiB); keep default PACK_SQUASH=true"
        )
    else:
        squash_recommendation = "squash"
        squash_reason = (
            f"moderate base ({crane_res.layer_count} layers, {compressed_gib} GiB); "
            "default PACK_SQUASH=true is acceptable unless setcap/xattr/hardlinks or "
            "shared-base layer reuse warrants PACK_SQUASH=false"
        )

    return {
        "layer_count": crane_res.layer_count,
        "compressed_size_bytes": compressed_bytes,
        "compressed_size_gib": compressed_gib,
        "largest_layers_mib": largest_layers_mib,
        "entrypoint": entrypoint,
        "cmd": cmd,
        "working_dir": working_dir,
        "relevant_env": relevant_env,
        "detected_base_signals": {
            "has_tini": has_tini,
            "has_vllm_omni": has_vllm_omni,
            "has_lmcache": has_lmcache,
            "has_nixl": has_nixl,
            "has_cache_dit": has_cache_dit,
            "has_pip_conf_mention": has_pip_conf_mention,
            "vllm_use_v1_env": vllm_use_v1_env,
            "venv_not_on_path": venv_not_on_path,
        },
        "bundled_package_hints": bundled_package_hints,
        "squash_recommendation": squash_recommendation,
        "squash_reason": squash_reason,
        "audit_warnings": warnings,
        "history_tail": history_tail,
    }


def _canonicalize_platform(os_name: str, arch: str, variant: str = "") -> str:
    raw = f"{os_name}/{arch}/{variant}" if variant else f"{os_name}/{arch}"
    return PLATFORM_ALIASES.get(raw, raw)


def _run_subprocess(
    command: list[str],
    *,
    timeout: float,
    env: dict[str, str],
) -> tuple[int, str, str]:
    proc = subprocess.Popen(  # noqa: S603 - Fixed resolved crane binary with validated args.
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        env=env,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=1)
        return 124, "", f"command timed out after {timeout}s"
    return proc.returncode, stdout, stderr


@contextlib.contextmanager
def _anonymous_docker_config() -> Iterator[dict[str, str]]:
    with tempfile.TemporaryDirectory(prefix="sync-unsure-dcfg-") as tmp_dir:
        cfg_dir = Path(tmp_dir)
        cfg_file = cfg_dir / "config.json"
        cfg_file.write_text('{"auths":{}}\n', encoding="utf-8")
        cfg_file.chmod(0o600)
        env = dict(os.environ)
        env["DOCKER_CONFIG"] = str(cfg_dir)
        env.pop("DOCKER_AUTH_CONFIG", None)
        yield env


class CraneVerifier:
    """Deterministic anonymous OCI verification gate backed by crane."""

    def __init__(self, *, crane_bin: str = "crane", timeout: float = 60.0) -> None:
        self.crane_bin = crane_bin
        self.timeout = timeout

    @staticmethod
    def _classify_failure(stderr: str) -> tuple[str, str, str]:
        sanitized = re.sub(r"sha256:[0-9a-f]{16,}|[0-9a-f]{16,}", "<hex>", stderr)
        lower = sanitized.lower()
        if (
            re.search(r"\b(unauthorized|denied)\b", lower)
            or "authentication required" in lower
            or re.search(r"\b(401|403)\b", sanitized)
        ):
            return (
                "blocked",
                "registry_auth_required",
                stderr.strip() or "authentication required",
            )
        if (
            re.search(r"\b(manifest_unknown|name_unknown)\b", lower)
            or "manifest unknown" in lower
            or re.search(r"\b404\b", sanitized)
        ):
            return (
                "blocked",
                "image_not_found",
                stderr.strip() or "image manifest not found",
            )
        return "error", "registry_unreachable", stderr.strip() or "crane command failed"

    def verify(
        self,
        image_ref: str,
        *,
        platform: str = "linux/amd64",
    ) -> tuple[str, str | None, str | None, CraneResult | None]:
        """Verify anonymous pullability, platform match, digest, and layers."""
        resolved = shutil.which(self.crane_bin)
        if resolved is None:
            return (
                "error",
                "crane_missing",
                f"crane binary not found: {self.crane_bin}",
                None,
            )

        with _anonymous_docker_config() as env:
            rc, out, err = _run_subprocess(
                [resolved, "manifest", image_ref],
                timeout=self.timeout,
                env=env,
            )
            if rc != 0:
                st, code, msg = self._classify_failure(err)
                return st, code, msg, None
            try:
                manifest = json.loads(out)
            except json.JSONDecodeError as exc:
                return (
                    "error",
                    "malformed_manifest",
                    f"invalid manifest JSON: {exc}",
                    None,
                )

            config_ref = image_ref
            if isinstance(manifest, dict) and isinstance(
                manifest.get("manifests"),
                list,
            ):
                child_digest = self._select_platform_child(
                    manifest["manifests"],
                    platform,
                )
                if child_digest is None:
                    return (
                        "blocked",
                        "unsupported_architecture",
                        f"manifest list has no child matching {platform}",
                        None,
                    )
                repo = image_ref.split("@", 1)[0].rsplit(":", 1)[0]
                child_ref = f"{repo}@{child_digest}"
                rc_child, out_child, err_child = _run_subprocess(
                    [resolved, "manifest", child_ref],
                    timeout=self.timeout,
                    env=env,
                )
                if rc_child != 0:
                    st, code, msg = self._classify_failure(err_child)
                    return st, code, msg, None
                try:
                    manifest = json.loads(out_child)
                except json.JSONDecodeError as exc:
                    return (
                        "error",
                        "malformed_manifest",
                        f"invalid child manifest: {exc}",
                        None,
                    )
                config_ref = child_ref

            layers = manifest.get("layers") if isinstance(manifest, dict) else None
            if not isinstance(layers, list):
                return (
                    "error",
                    "malformed_manifest",
                    "manifest missing layers array",
                    None,
                )

            layer_count = len(layers)
            layer_sizes = tuple(
                int(layer["size"])
                for layer in layers
                if isinstance(layer, dict)
                and isinstance(layer.get("size"), int)
                and not isinstance(layer.get("size"), bool)
                and layer["size"] >= 0
            )
            compressed_size_bytes = sum(layer_sizes)
            foreign_count = sum(
                1
                for layer in layers
                if isinstance(layer, dict)
                and any(
                    tok in str(layer.get("mediaType") or "")
                    for tok in (".foreign.", ".nondistributable.")
                )
            )
            url_count = sum(
                1
                for layer in layers
                if isinstance(layer, dict) and bool(layer.get("urls"))
            )

            rc_dig, out_dig, err_dig = _run_subprocess(
                [resolved, "digest", image_ref],
                timeout=self.timeout,
                env=env,
            )
            if rc_dig != 0:
                st, code, msg = self._classify_failure(err_dig)
                return st, code, msg, None
            digest = out_dig.strip()
            if not DIGEST_RE.fullmatch(digest):
                return (
                    "error",
                    "malformed_digest",
                    f"unexpected digest: {digest!r}",
                    None,
                )

            rc_cfg, out_cfg, err_cfg = _run_subprocess(
                [resolved, "config", "--platform", platform, config_ref],
                timeout=self.timeout,
                env=env,
            )
            if rc_cfg != 0:
                st, code, msg = self._classify_failure(err_cfg)
                return st, code, msg, None
            try:
                cfg_obj = json.loads(out_cfg)
            except json.JSONDecodeError as exc:
                return "error", "malformed_config", f"invalid config JSON: {exc}", None

            os_name = str(cfg_obj.get("os") or "")
            arch = str(cfg_obj.get("architecture") or "")
            variant = str(cfg_obj.get("variant") or "")
            actual_plat = _canonicalize_platform(os_name, arch, variant)
            if actual_plat != platform:
                return (
                    "blocked",
                    "unsupported_architecture",
                    f"image platform {actual_plat!r} != {platform!r}",
                    None,
                )

            cfg_inner = cfg_obj.get("config") or {}
            env_map: dict[str, str] = {}
            for item in cfg_inner.get("Env") or []:
                if isinstance(item, str) and "=" in item:
                    k, v = item.split("=", 1)
                    env_map[k] = v
            labels_map = {
                str(k): str(v) for k, v in (cfg_inner.get("Labels") or {}).items()
            }
            entrypoint = tuple(
                item
                for item in (cfg_inner.get("Entrypoint") or [])
                if isinstance(item, str)
            )
            cmd = tuple(
                item for item in (cfg_inner.get("Cmd") or []) if isinstance(item, str)
            )
            working_dir = str(cfg_inner.get("WorkingDir") or "")
            history_commands = tuple(
                str(entry.get("created_by") or "")
                for entry in (cfg_obj.get("history") or [])
                if isinstance(entry, dict)
                and str(entry.get("created_by") or "").strip()
            )

            pinned = f"{_strip_digest_from_ref(image_ref)}@{digest}"
            return (
                "ok",
                None,
                None,
                CraneResult(
                    image_ref=image_ref,
                    pinned_image_ref=pinned,
                    digest=digest,
                    platform=actual_plat,
                    os=os_name,
                    architecture=arch,
                    env_map=env_map,
                    labels_map=labels_map,
                    layer_count=layer_count,
                    foreign_layer_count=foreign_count,
                    url_layer_count=url_count,
                    compressed_size_bytes=compressed_size_bytes,
                    layer_sizes=layer_sizes,
                    entrypoint=entrypoint,
                    cmd=cmd,
                    working_dir=working_dir,
                    history_commands=history_commands,
                ),
            )

    @staticmethod
    def _select_platform_child(
        manifests: list[Any],
        target_platform: str,
    ) -> str | None:
        for entry in manifests:
            if not isinstance(entry, dict):
                continue
            annotations = entry.get("annotations") or {}
            if annotations.get("vnd.docker.reference.type") == "attestation-manifest":
                continue
            plat = entry.get("platform")
            if not isinstance(plat, dict):
                continue
            actual = _canonicalize_platform(
                str(plat.get("os") or ""),
                str(plat.get("architecture") or ""),
                str(plat.get("variant") or ""),
            )
            if actual == target_platform and isinstance(entry.get("digest"), str):
                return entry["digest"]
        return None


# ---------------------------------------------------------------------------
# Runtime, PPU SDK & Python resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedRuntime:
    """Resolved backend runtime version and Python major.minor."""

    runtime_major_minor: str
    original_backend_version: str
    ppu_sdk: str | None
    python_mm: str | None
    cuda_mm: str | None


def _to_major_minor(ver_str: str) -> str | None:
    cleaned = ver_str.strip().lstrip("v").removeprefix("cuda-")
    # Preserve zero-padded minor tokens such as DTK "26.04" before PEP 440 fallback.
    m = re.match(r"\A([0-9]+)\.([0-9]+)", cleaned)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    try:
        v = Version(cleaned)
    except InvalidVersion:
        return None
    return f"{v.major}.{v.minor}"


def _extract_python_mm(
    candidate: RawCandidate,
    crane_res: CraneResult,
) -> str | None:
    raw = crane_res.env_map.get("PYTHON_VERSION", "").strip()
    if raw:
        mm = _to_major_minor(raw)
        if mm:
            return mm
    lbl = crane_res.labels_map.get("com.mthreads.python.version", "").strip()
    if lbl:
        m_py = re.fullmatch(r"py([0-9])([0-9]+)", lbl.lower())
        if m_py:
            return f"{m_py.group(1)}.{m_py.group(2)}"
        mm = _to_major_minor(lbl)
        if mm:
            return mm
    if candidate.python_hint:
        return _to_major_minor(candidate.python_hint)
    return None


def resolve_runtime_and_python(
    source: SourceConfig,
    candidate: RawCandidate,
    crane_res: CraneResult,
) -> tuple[str, str | None, str | None, ResolvedRuntime | None]:
    """Deterministically resolve runtime version, PPU SDK, and Python version."""
    python_mm = _extract_python_mm(candidate, crane_res)
    backend = source.backend

    if backend == "hggc":
        ppu_sdk: str | None = None
        for key in source.runtime_resolution.get("ppu_sdk_env_keys", ()):
            val = crane_res.env_map.get(key, "").strip()
            if val:
                ppu_sdk = val
                break
        if ppu_sdk is None:
            ppu_sdk = candidate.ppu_sdk_hint

        hggc_explicit: str | None = None
        cuda_mm: str | None = None
        for key in source.runtime_resolution.get("env_keys", ()):
            val = crane_res.env_map.get(key, "").strip()
            if not val:
                continue
            mm = _to_major_minor(val)
            if mm:
                if "CUDA" in key:
                    cuda_mm = mm
                hggc_explicit = mm
                break

        sdk_map = {
            str(k): str(v)
            for k, v in (
                source.runtime_resolution.get("sdk_to_hggc_version") or {}
            ).items()
        }
        mapped_ver: str | None = None
        if ppu_sdk:
            sdk_mm = _to_major_minor(ppu_sdk)
            if sdk_mm and sdk_mm in sdk_map:
                mapped_ver = sdk_map[sdk_mm]

        if mapped_ver is not None:
            if hggc_explicit is not None and hggc_explicit != mapped_ver:
                return (
                    "blocked",
                    "unknown_hggc_runtime_mapping",
                    f"HGGC runtime mismatch: env={hggc_explicit} vs mapped={mapped_ver} for PPU SDK {ppu_sdk}",
                    None,
                )
            resolved_hggc = mapped_ver
        elif hggc_explicit is not None:
            resolved_hggc = hggc_explicit
        else:
            return (
                "blocked",
                "unknown_hggc_runtime_mapping",
                f"unmapped PPU SDK {ppu_sdk!r} without explicit HGGC_VERSION / CUDA_SDK_VER",
                None,
            )

        return (
            "ok",
            None,
            None,
            ResolvedRuntime(
                runtime_major_minor=resolved_hggc,
                original_backend_version=resolved_hggc,
                ppu_sdk=ppu_sdk,
                python_mm=python_mm,
                cuda_mm=cuda_mm or resolved_hggc,
            ),
        )

    if backend == "dtk":
        candidates: list[str] = []
        if candidate.runtime_hint:
            candidates.append(normalize_dtk_version(candidate.runtime_hint))
        env_dtk = crane_res.env_map.get("DTK_VERSION", "").strip()
        if env_dtk:
            candidates.append(normalize_dtk_version(env_dtk))
        if not candidates:
            return (
                "blocked",
                "missing_dtk_runtime_version",
                "unable to resolve DTK version",
                None,
            )
        mms = {_to_major_minor(c) for c in candidates}
        if len(mms) > 1 or None in mms:
            return (
                "blocked",
                "dtk_runtime_conflict",
                f"conflicting DTK runtime versions: {candidates}",
                None,
            )
        best = max(candidates, key=lambda v: (len(v.split(".")), Version(v)))
        rt_mm = next(iter(mms))
        if rt_mm is None:
            return (
                "blocked",
                "missing_dtk_runtime_version",
                "unable to resolve DTK major.minor version",
                None,
            )
        return (
            "ok",
            None,
            None,
            ResolvedRuntime(
                runtime_major_minor=rt_mm,
                original_backend_version=best,
                ppu_sdk=None,
                python_mm=python_mm,
                cuda_mm=None,
            ),
        )

    if backend == "musa":
        raw_sources: list[str] = []
        for key in source.runtime_resolution.get("env_keys", ()):
            val = crane_res.env_map.get(key, "").strip()
            if val:
                raw_sources.append(val)
        for key in source.runtime_resolution.get("label_keys", ()):
            val = crane_res.labels_map.get(key, "").strip()
            if val:
                raw_sources.append(val)
        if candidate.runtime_hint:
            raw_sources.append(candidate.runtime_hint)

        parsed_versions: list[tuple[str, Version]] = []
        for raw_val in raw_sources:
            cleaned = raw_val.strip().lstrip("v")
            try:
                parsed_versions.append((cleaned, Version(cleaned)))
            except InvalidVersion:
                continue
        if not parsed_versions:
            return (
                "blocked",
                "missing_musa_runtime_version",
                "unable to resolve MUSA runtime version from OCI config or release body",
                None,
            )
        mms = {f"{v.major}.{v.minor}" for _, v in parsed_versions}
        if len(mms) > 1:
            return (
                "blocked",
                "musa_runtime_conflict",
                f"conflicting MUSA runtime versions across sources: {[s for s, _ in parsed_versions]}",
                None,
            )
        best_str, _best_ver = max(
            parsed_versions,
            key=lambda item: (len(item[0].split(".")), item[1]),
        )
        rt_mm = _to_major_minor(best_str)
        if rt_mm is None:
            return (
                "blocked",
                "missing_musa_runtime_version",
                "unable to parse MUSA major.minor version",
                None,
            )
        return (
            "ok",
            None,
            None,
            ResolvedRuntime(
                runtime_major_minor=rt_mm,
                original_backend_version=best_str,
                ppu_sdk=None,
                python_mm=python_mm,
                cuda_mm=None,
            ),
        )

    msg = f"unsupported backend runtime resolution: {backend}"
    raise SyncUnsureError(msg)


# ---------------------------------------------------------------------------
# Per-service Overlay Verifiers (FlyTiger PPU PyPI & DTK LMCache Gate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pep503Entry:
    """Single package distribution link from a PEP 503 simple index."""

    filename: str
    url: str
    sha256: str | None
    requires_python: str | None
    dist_name: str
    version: Version
    ppu_sdk: str | None


@dataclass(frozen=True)
class OverlayOutcome:
    """Per-(backend, service) overlay verification outcome."""

    status: str  # "ok" | "blocked" | "error"
    reason_code: str | None = None
    reason: str | None = None
    extra_build_args: dict[str, str] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


def _same_origin_prefix(url: str, base_url: str) -> bool:
    u = urllib.parse.urlsplit(url)
    b = urllib.parse.urlsplit(base_url)
    return _origin_key(u) == _origin_key(b) and u.path.startswith(b.path.rstrip("/"))


def _parse_pep503_entries(
    html_text: str,
    *,
    index_url: str,
    expected_project: str,
    origin_base: str,
) -> list[Pep503Entry]:
    doc = parse_html_document(html_text)
    entries: list[Pep503Entry] = []
    expected_canon = canonicalize_name(expected_project)

    for link in doc.links:
        href_clean, _, frag = link.href.partition("#")
        abs_url = urllib.parse.urljoin(index_url, href_clean)
        if not _same_origin_prefix(abs_url, origin_base):
            continue
        sha256: str | None = None
        if frag.startswith("sha256="):
            candidate_sha = frag.split("=", 1)[1].split("&", 1)[0].strip()
            if SHA256_HEX_RE.fullmatch(candidate_sha):
                sha256 = candidate_sha.lower()

        filename = href_clean.rsplit("/", 1)[-1] or link.text
        ver: Version | None = None
        dist_name: str | None = None
        if filename.endswith(".whl"):
            try:
                dist_name, ver, _, _ = parse_wheel_filename(filename)
            except InvalidWheelFilename:
                continue
        elif filename.endswith((".tar.gz", ".tgz", ".zip")):
            parse_name = (
                f"{filename[:-4]}.tar.gz" if filename.endswith(".tgz") else filename
            )
            try:
                dist_name, ver = parse_sdist_filename(parse_name)
            except InvalidSdistFilename:
                continue
        else:
            continue

        if canonicalize_name(dist_name) != expected_canon:
            continue

        ppu_sdk: str | None = None
        if ver.local:
            sdk_m = PPU_LOCAL_SDK_RE.search(ver.local)
            if sdk_m:
                ppu_sdk = sdk_m.group("sdk")

        entries.append(
            Pep503Entry(
                filename=filename,
                url=abs_url,
                sha256=sha256,
                requires_python=link.requires_python,
                dist_name=dist_name,
                version=ver,
                ppu_sdk=ppu_sdk,
            ),
        )
    return entries


def _parse_generic_releases(raw_json: Any) -> list[dict[str, Any]]:
    if isinstance(raw_json, list):
        return [item for item in raw_json if isinstance(item, dict)]
    if isinstance(raw_json, dict):
        for key in ("releases", "items", "wheels", "files"):
            val = raw_json.get(key)
            if isinstance(val, list):
                return [item for item in val if isinstance(item, dict)]
    return []


def _matching_generic_releases(
    entry: Pep503Entry,
    releases: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    full_ver = str(entry.version)
    pub_ver = entry.version.public
    for item in releases:
        item_ver = str(item.get("version") or "").strip()
        item_sub = str(item.get("sub_version") or "").strip()
        if item_ver and item_ver not in {pub_ver, full_ver}:
            continue
        if item_sub:
            if item_sub != full_ver:
                continue
        elif not item_ver:
            continue
        matched.append(item)
    return matched


def _is_sdk_compatible(
    entry_sdk: str | None,
    image_sdk: str,
    generic_releases: Sequence[dict[str, Any]],
) -> bool:
    if not entry_sdk:
        return False
    has_entry_rule = False
    for item in generic_releases:
        sdk_map = item.get("sdk")
        if not isinstance(sdk_map, dict):
            continue
        entry_rule = sdk_map.get(entry_sdk)
        if not isinstance(entry_rule, dict):
            continue
        has_entry_rule = True
        unsupported = {str(x) for x in (entry_rule.get("unsupported") or ())}
        supported = {str(x) for x in (entry_rule.get("supported") or ())}
        if image_sdk in unsupported:
            return False
        if image_sdk == entry_sdk or image_sdk in supported:
            return True
    if has_entry_rule:
        return False
    return entry_sdk == image_sdk


def _non_extra_requires_dist(meta: DistributionMetadata) -> list[str]:
    result: list[str] = []
    for raw_req in meta.requires_dist:
        try:
            req = Requirement(raw_req)
        except InvalidRequirement:
            result.append(raw_req)
            continue
        if (
            req.marker is not None
            and "extra" in str(req.marker)
            and not req.marker.evaluate({"extra": ""})
        ):
            continue
        result.append(raw_req)
    return result


class FlytigerPypiVerifier:
    """Two-tier read-only verifier for hggc/vllm vllm-omni and cache-dit on FlyTiger."""

    def __init__(self, defaults: DefaultsConfig, fetcher: HttpFetcher) -> None:
        self.defaults = defaults
        self.fetcher = fetcher

    def verify(
        self,
        *,
        policy: dict[str, Any],
        engine_version: str,
        runtime: ResolvedRuntime,
    ) -> OverlayOutcome:
        if not runtime.ppu_sdk:
            return OverlayOutcome(
                status="blocked",
                reason_code="missing_ppu_sdk_version",
                reason="hggc/vllm image lacks PPU_VERSION / ppu<sdk> tag for FlyTiger PyPI check",
            )

        simple_url = str(policy["simple_index_url"])
        generic_base = str(policy["generic_base_url"])
        origin_base = (
            f"{urllib.parse.urlsplit(simple_url).scheme}://"
            f"{urllib.parse.urlsplit(simple_url).netloc}"
        )
        omni_cfg = policy["packages"]["vllm_omni"]
        cd_cfg = policy["packages"]["cache_dit"]

        omni_index_url = urllib.parse.urljoin(simple_url, f"{omni_cfg['project']}/")
        cd_index_url = urllib.parse.urljoin(simple_url, f"{cd_cfg['project']}/")

        omni_html = self.fetcher.fetch_text(
            omni_index_url,
            max_bytes=self.defaults.max_doc_bytes,
            timeout=float(self.defaults.http_timeout_seconds),
        )
        cd_html = self.fetcher.fetch_text(
            cd_index_url,
            max_bytes=self.defaults.max_doc_bytes,
            timeout=float(self.defaults.http_timeout_seconds),
        )

        omni_entries = _parse_pep503_entries(
            omni_html,
            index_url=omni_index_url,
            expected_project=omni_cfg["project"],
            origin_base=origin_base,
        )
        cd_entries = _parse_pep503_entries(
            cd_html,
            index_url=cd_index_url,
            expected_project=cd_cfg["project"],
            origin_base=origin_base,
        )

        omni_generic = self._fetch_generic_index(generic_base, omni_cfg["dist_norm"])
        cd_generic = self._fetch_generic_index(generic_base, cd_cfg["dist_norm"])

        try:
            target_pub = Version(engine_version)
        except InvalidVersion as exc:
            return OverlayOutcome(
                status="blocked",
                reason_code="flytiger_archive_verification_failed",
                reason=f"invalid hggc/vllm engine version {engine_version!r}: {exc}",
            )
        omni_matches = [
            e
            for e in omni_entries
            if Version(e.version.public) == target_pub
            and _is_sdk_compatible(
                e.ppu_sdk,
                runtime.ppu_sdk,
                _matching_generic_releases(e, omni_generic),
            )
        ]
        if not omni_matches:
            avail = sorted({str(e.version) for e in omni_entries})
            return OverlayOutcome(
                status="blocked",
                reason_code="missing_aligned_vllm_omni",
                reason=(
                    f"no aligned vllm-omni for vLLM {engine_version} and PPU SDK {runtime.ppu_sdk}; "
                    f"available={avail}"
                ),
            )
        selected_omni = max(
            omni_matches,
            key=lambda e: (
                e.ppu_sdk == runtime.ppu_sdk,
                e.version,
                e.filename.endswith(".whl"),
            ),
        )

        cd_matches = [
            e
            for e in cd_entries
            if (
                e.ppu_sdk == selected_omni.ppu_sdk
                or _is_sdk_compatible(
                    e.ppu_sdk,
                    runtime.ppu_sdk,
                    _matching_generic_releases(e, cd_generic),
                )
            )
        ]
        if not cd_matches:
            return OverlayOutcome(
                status="blocked",
                reason_code="missing_aligned_cache_dit",
                reason=f"no aligned cache-dit for PPU SDK {selected_omni.ppu_sdk or runtime.ppu_sdk}",
            )
        selected_cd = max(
            cd_matches,
            key=lambda e: (
                e.ppu_sdk == selected_omni.ppu_sdk,
                e.ppu_sdk == runtime.ppu_sdk,
                e.version,
                e.filename.endswith(".whl"),
            ),
        )

        try:
            omni_meta = self._fetch_and_inspect(selected_omni)
            cd_meta = self._fetch_and_inspect(selected_cd)
        except ArchiveVerificationError as exc:
            return OverlayOutcome(
                status="blocked",
                reason_code="flytiger_archive_verification_failed",
                reason=str(exc),
            )

        for label, sel, meta in (
            ("vllm-omni", selected_omni, omni_meta),
            ("cache-dit", selected_cd, cd_meta),
        ):
            if canonicalize_name(meta.name) != canonicalize_name(sel.dist_name):
                return OverlayOutcome(
                    status="blocked",
                    reason_code="flytiger_archive_verification_failed",
                    reason=f"{label} metadata Name {meta.name!r} mismatches {sel.dist_name!r}",
                )
            try:
                meta_ver = Version(meta.version)
            except InvalidVersion as exc:
                return OverlayOutcome(
                    status="blocked",
                    reason_code="flytiger_archive_verification_failed",
                    reason=f"{label} metadata invalid Version {meta.version!r}: {exc}",
                )
            if meta_ver != sel.version:
                return OverlayOutcome(
                    status="blocked",
                    reason_code="flytiger_archive_verification_failed",
                    reason=f"{label} metadata Version {meta.version!r} mismatches {sel.version}",
                )
            if meta.requires_python and runtime.python_mm:
                try:
                    spec = SpecifierSet(meta.requires_python)
                except InvalidSpecifier:
                    spec = None
                if spec is not None and not spec.contains(
                    runtime.python_mm,
                    prereleases=True,
                ):
                    return OverlayOutcome(
                        status="blocked",
                        reason_code="incompatible_python_requirement",
                        reason=(
                            f"{label} requires Python {meta.requires_python}, "
                            f"container has {runtime.python_mm}"
                        ),
                    )

        req_prefix = str(omni_cfg.get("require_metadata_dist_prefix") or "cache-dit==")
        effective_meta = omni_meta
        non_extra = _non_extra_requires_dist(effective_meta)
        has_prefix = any(req.startswith(req_prefix) for req in non_extra)

        if not has_prefix:
            is_meta_sdist = selected_omni.filename.endswith(
                (".tar.gz", ".tgz", ".zip"),
            ) and "requires-dist" in [d.lower() for d in effective_meta.dynamic]
            if is_meta_sdist:
                try:
                    whl_meta = self._inspect_tier2_wheel(
                        generic_base=generic_base,
                        dist_norm=omni_cfg["dist_norm"],
                        selected_omni=selected_omni,
                        runtime=runtime,
                        releases=omni_generic,
                    )
                except ArchiveVerificationError as exc:
                    return OverlayOutcome(
                        status="blocked",
                        reason_code="flytiger_archive_verification_failed",
                        reason=str(exc),
                    )
                if whl_meta is None:
                    return OverlayOutcome(
                        status="blocked",
                        reason_code="incompatible_vllm_omni_wheel_metadata",
                        reason="missing matching Tier-2 prebuilt vllm_omni wheel in pypi_generic index.json",
                    )
                if whl_meta.requires_python and runtime.python_mm:
                    try:
                        if not SpecifierSet(whl_meta.requires_python).contains(
                            runtime.python_mm,
                            prereleases=True,
                        ):
                            return OverlayOutcome(
                                status="blocked",
                                reason_code="incompatible_python_requirement",
                                reason=(
                                    f"vllm-omni wheel requires Python {whl_meta.requires_python}, "
                                    f"container has {runtime.python_mm}"
                                ),
                            )
                    except InvalidSpecifier:
                        pass
                non_extra = _non_extra_requires_dist(whl_meta)
                has_prefix = any(req.startswith(req_prefix) for req in non_extra)

        if not has_prefix:
            return OverlayOutcome(
                status="blocked",
                reason_code="incompatible_vllm_omni_wheel_metadata",
                reason=f"vllm-omni METADATA lacks required {req_prefix!r} dependency",
            )

        return OverlayOutcome(
            status="ok",
            extra_build_args={
                str(omni_cfg["build_arg"]): str(selected_omni.version),
                str(cd_cfg["build_arg"]): str(selected_cd.version),
            },
            details={
                "vllm_omni_url": selected_omni.url,
                "cache_dit_url": selected_cd.url,
            },
        )

    def _fetch_generic_index(
        self,
        generic_base: str,
        dist_norm: str,
    ) -> list[dict[str, Any]]:
        index_url = urllib.parse.urljoin(generic_base, f"{dist_norm}/index.json")
        try:
            raw_text = self.fetcher.fetch_text(
                index_url,
                max_bytes=self.defaults.max_doc_bytes,
                timeout=float(self.defaults.http_timeout_seconds),
            )
        except HttpStatusError as exc:
            if exc.status == 404:
                return []
            raise
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            return []
        return _parse_generic_releases(parsed)

    def _fetch_and_inspect(self, entry: Pep503Entry) -> DistributionMetadata:
        res = self.fetcher.fetch_bytes(
            entry.url,
            max_bytes=self.defaults.max_archive_bytes,
            timeout=float(self.defaults.http_timeout_seconds),
        )
        return inspect_distribution_metadata(
            res.data,
            filename=entry.filename,
            expected_sha256=entry.sha256,
            max_metadata_bytes=self.defaults.max_metadata_bytes,
        )

    def _inspect_tier2_wheel(
        self,
        *,
        generic_base: str,
        dist_norm: str,
        selected_omni: Pep503Entry,
        runtime: ResolvedRuntime,
        releases: Sequence[dict[str, Any]],
    ) -> DistributionMetadata | None:
        cuda_tag = f"cu{runtime.cuda_mm.replace('.', '')}" if runtime.cuda_mm else None
        py_tag = (
            f"cp{runtime.python_mm.replace('.', '')}" if runtime.python_mm else None
        )
        pkg_base = urllib.parse.urljoin(generic_base, f"{dist_norm}/")

        for item in releases:
            if str(item.get("version") or "") != selected_omni.version.public:
                continue
            sub_ver = str(item.get("sub_version") or "")
            if (
                sub_ver
                and sub_ver != str(selected_omni.version)
                and selected_omni.ppu_sdk
                and f"ppu{selected_omni.ppu_sdk}" not in sub_ver
            ):
                continue
            if cuda_tag and item.get("cuda") and str(item["cuda"]) != cuda_tag:
                continue
            if py_tag and item.get("python") and str(item["python"]) != py_tag:
                continue
            if (
                runtime.ppu_sdk
                and isinstance(item.get("sdk"), dict)
                and not _is_sdk_compatible(
                    selected_omni.ppu_sdk,
                    runtime.ppu_sdk,
                    [item],
                )
            ):
                continue

            rel_url = str(item.get("url") or item.get("path") or "")
            if not rel_url and item.get("filename"):
                rel_url = f"{selected_omni.version}/{item['filename']}"
            if not rel_url:
                continue
            whl_url = urllib.parse.urljoin(pkg_base, rel_url)
            if not _same_origin_prefix(whl_url, generic_base):
                continue
            whl_name = str(item.get("filename") or whl_url.rsplit("/", 1)[-1])
            if not whl_name.endswith(".whl"):
                continue

            res = self.fetcher.fetch_bytes(
                whl_url,
                max_bytes=self.defaults.max_archive_bytes,
                timeout=float(self.defaults.http_timeout_seconds),
            )
            return inspect_distribution_metadata(
                res.data,
                filename=whl_name,
                expected_sha256=(
                    str(item["sha256"]).lower()
                    if isinstance(item.get("sha256"), str)
                    and SHA256_HEX_RE.fullmatch(item["sha256"])
                    else None
                ),
                max_metadata_bytes=self.defaults.max_metadata_bytes,
            )
        return None


def _is_wheel_compatible(
    filename: str,
    *,
    platform: str,
    python_mm: str | None,
) -> bool:
    try:
        _, _, _, tags = parse_wheel_filename(filename)
    except InvalidWheelFilename:
        return False

    def _platform_ok(tag_plat: str) -> bool:
        if tag_plat == "any":
            return True
        if platform == "linux/amd64":
            return tag_plat == "linux_x86_64" or (
                tag_plat.startswith(("manylinux", "musllinux"))
                and tag_plat.endswith("_x86_64")
            )
        return False

    def _python_ok(tag: Any) -> bool:
        if python_mm is None:
            return True
        major_s, minor_s = python_mm.split(".", 1)
        py_nodot = f"{major_s}{minor_s}"
        if tag.interpreter in {f"cp{py_nodot}", f"py{py_nodot}", f"py{major_s}"}:
            return True
        if tag.abi == "abi3" and tag.interpreter.startswith("cp"):
            suffix = tag.interpreter[2:]
            if suffix == major_s:
                return True
            if suffix.startswith(major_s) and suffix[len(major_s) :].isdigit():
                return int(suffix[len(major_s) :]) <= int(minor_s)
        return False

    return any(_platform_ok(t.platform) and _python_ok(t) for t in tags)


# ---------------------------------------------------------------------------
# Deduplication & Monotonic Floor Index
# ---------------------------------------------------------------------------


@dataclass
class SupportIndex:
    """Combined repository view over support-records, supported-runners, and catalog."""

    published_tuples: set[tuple[str, Version, str, str, Version]]
    published_orig_runtimes: dict[tuple[str, Version, str, str, Version], set[str]]
    prepared_tuples: set[tuple[str, Version, str, str, Version]]
    active_by_pair: dict[tuple[str, str], list[tuple[Version, Version]]]
    matrix_rules_by_pair: dict[tuple[str, str], dict[str, Any]]

    @classmethod
    def from_repo(cls, repo_root: Path) -> SupportIndex:
        support_path = repo_root / "docs" / "support-records.md"
        runners_path = repo_root / "docs" / "supported-runners.md"
        catalog_path = repo_root / "gpustack_runner" / "runner.py.json"
        matrix_path = repo_root / "pack" / "matrix.yaml"

        for req_path in (support_path, runners_path, catalog_path, matrix_path):
            if not req_path.is_file():
                msg = f"missing required repository file: {req_path}"
                raise ConfigError(msg)

        published_tuples: set[tuple[str, Version, str, str, Version]] = set()
        published_orig: dict[tuple[str, Version, str, str, Version], set[str]] = {}
        prepared_tuples: set[tuple[str, Version, str, str, Version]] = set()
        active_by_pair: dict[tuple[str, str], list[tuple[Version, Version]]] = {}

        explicit = PROMOTE_SUPPORT.parse_support(
            support_path.read_text(encoding="utf-8"),
            require_explicit=True,
        )
        for rec in explicit:
            rt_mm = PROMOTE_SUPPORT._runtime_version(str(rec["runtime"]))  # noqa: SLF001
            eng_v = Version(str(rec["engine_version"]))
            key = (
                str(rec["backend"]),
                rt_mm,
                str(rec["service"]),
                str(rec["variant"]),
                eng_v,
            )
            if rec["status"] == "published":
                published_tuples.add(key)
            elif rec["status"] == "prepared":
                prepared_tuples.add(key)
            active_by_pair.setdefault((key[0], key[2]), []).append((rt_mm, eng_v))

        historical = PROMOTE_SUPPORT.parse_support(
            runners_path.read_text(encoding="utf-8"),
        )
        for rec in historical:
            rt_raw = str(rec["runtime"])
            rt_mm = PROMOTE_SUPPORT._runtime_version(rt_raw)  # noqa: SLF001
            eng_v = Version(str(rec["engine_version"]))
            key = (
                str(rec["backend"]),
                rt_mm,
                str(rec["service"]),
                str(rec["variant"]),
                eng_v,
            )
            published_tuples.add(key)
            published_orig.setdefault(key, set()).add(rt_raw)
            active_by_pair.setdefault((key[0], key[2]), []).append((rt_mm, eng_v))

        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        if not isinstance(catalog, list):
            msg = f"{catalog_path} must contain a JSON array"
            raise ConfigError(msg)
        for entry in catalog:
            if not isinstance(entry, dict):
                continue
            backend = str(entry.get("backend") or "")
            rt_raw = str(entry.get("backend_version") or "")
            orig_rt = str(entry.get("original_backend_version") or rt_raw)
            svc = str(entry.get("service") or "")
            var = str(entry.get("backend_variant") or "")
            eng_raw = str(entry.get("service_version") or "")
            if not all((backend, rt_raw, svc, eng_raw)):
                continue
            try:
                rt_mm = PROMOTE_SUPPORT._runtime_version(rt_raw)  # noqa: SLF001
                eng_v = PROMOTE_SUPPORT.version(eng_raw)
            except (PROMOTE_SUPPORT.PromoteSupportError, InvalidVersion):
                continue
            key = (backend, rt_mm, svc, var.lower(), eng_v)
            published_tuples.add(key)
            if orig_rt:
                published_orig.setdefault(key, set()).add(orig_rt)
            if not entry.get("deprecated", False):
                active_by_pair.setdefault((backend, svc), []).append((rt_mm, eng_v))

        matrix_raw = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rules_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        for rule in (matrix_raw or {}).get("rules") or []:
            if not isinstance(rule, dict):
                continue
            backend = str(rule.get("backend") or "")
            for svc in rule.get("services") or []:
                rules_by_pair[(backend, str(svc))] = rule

        return cls(
            published_tuples=published_tuples,
            published_orig_runtimes=published_orig,
            prepared_tuples=prepared_tuples,
            active_by_pair=active_by_pair,
            matrix_rules_by_pair=rules_by_pair,
        )

    def check_floor(
        self,
        *,
        backend: str,
        service: str,
        engine_version: str,
        runtime_mm: str | None,
    ) -> tuple[bool, str | None, str | None]:
        """Reject candidates older than active floor on the same or older runtime line."""
        entries = self.active_by_pair.get((backend, service), [])
        if not entries:
            return True, None, None
        eng_v = Version(engine_version)
        if runtime_mm is not None:
            rt_v = Version(runtime_mm)
            same_rt_max = max(
                (e for r, e in entries if r == rt_v),
                default=None,
            )
            if same_rt_max is not None and eng_v < same_rt_max:
                return (
                    False,
                    "older_than_supported_floor",
                    f"{backend}/{service} {engine_version} < floor {same_rt_max} on runtime {runtime_mm}",
                )
            max_rt = max(r for r, _ in entries)
            if rt_v < max_rt:
                overall_max = max(e for _, e in entries)
                if eng_v < overall_max:
                    return (
                        False,
                        "older_than_supported_floor",
                        f"{backend}/{service} {engine_version} on runtime {runtime_mm} < floor",
                    )
        return True, None, None

    def check_dedup(
        self,
        *,
        backend: str,
        service: str,
        runtime_mm: str,
        original_backend_version: str,
        engine_version: str,
        expected_args: list[str],
    ) -> tuple[bool, str | None, str | None]:
        """Return (is_actionable, skip_reason_code, skip_reason)."""
        rt_v = Version(runtime_mm)
        eng_v = Version(engine_version)
        key = (backend, rt_v, service, "", eng_v)

        if key in self.published_tuples:
            known_origs = self.published_orig_runtimes.get(key, set())
            if known_origs and original_backend_version not in known_origs:
                return (
                    False,
                    "patch_runtime_tag_collision",
                    (
                        f"skipping patch runtime {original_backend_version}: "
                        f"{backend}{runtime_mm}-{service}{engine_version} is already "
                        f"published from {sorted(known_origs)}"
                    ),
                )
            return (
                False,
                "already_published",
                f"{backend}/{runtime_mm}/{service}/{engine_version} is already published",
            )

        ok_floor, floor_code, floor_msg = self.check_floor(
            backend=backend,
            service=service,
            engine_version=engine_version,
            runtime_mm=runtime_mm,
        )
        if not ok_floor:
            return False, floor_code, floor_msg

        if key in self.prepared_tuples:
            rule = self.matrix_rules_by_pair.get((backend, service))
            if rule is not None and list(rule.get("args") or []) == expected_args:
                return (
                    False,
                    "already_prepared",
                    f"{backend}/{runtime_mm}/{service}/{engine_version} is already prepared with identical args",
                )
        return True, None, None


# ---------------------------------------------------------------------------
# Surgical Repository Mutation (pack/matrix.yaml & docs/support-records.md)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedProposal:
    """Verified, ready-to-apply vendor release proposal."""

    backend: str
    service: str
    runtime_mm: str
    original_backend_version: str
    engine_version: str
    python_mm: str | None
    pinned_image_ref: str
    extra_build_args: dict[str, str]
    provenance_url: str
    crane: CraneResult


def build_rule_args(
    proposal: VerifiedProposal,
    existing_args: Sequence[str],
) -> list[str]:
    """Build canonical ordered matrix args while preserving PACK_* control args."""
    backend_upper = proposal.backend.upper()
    service_upper = proposal.service.upper()
    args: list[str] = [
        f"{backend_upper}_VERSION={proposal.original_backend_version}",
    ]
    if proposal.python_mm:
        args.append(f"PYTHON_VERSION={proposal.python_mm}")
    args.append(f"{service_upper}_VERSION={proposal.engine_version}")
    for key, val in proposal.extra_build_args.items():
        args.append(f"{key}={val}")
    args.append(f"{service_upper}_BASE_IMAGE={proposal.pinned_image_ref}")

    for existing in existing_args:
        if existing.startswith(("PACK_SQUASH=", "PACK_PRESERVE_BASE_LAYERS=")):
            args.append(existing)
    return args


def _render_yaml_rule(rule: dict[str, Any], indent: int = 2) -> list[str]:
    pad = " " * indent
    inner = " " * (indent + 2)
    item = " " * (indent + 4)
    lines = [f'{pad}- backend: "{rule["backend"]}"']
    if rule.get("flavor"):
        lines.append(f'{inner}flavor: "{rule["flavor"]}"')
    lines.append(f"{inner}services:")
    for svc in rule["services"]:
        lines.append(f'{item}- "{svc}"')
    if rule.get("platforms"):
        lines.append(f"{inner}platforms:")
        for plat in rule["platforms"]:
            lines.append(f'{item}- "{plat}"')
    if rule.get("args"):
        lines.append(f"{inner}args:")
        for arg in rule["args"]:
            lines.append(f'{item}- "{arg}"')
    return lines


def _extract_sibling_args(
    existing_args: Sequence[str],
    *,
    sibling_service: str,
    updated_service: str,
) -> list[str]:
    updated_prefix = f"{updated_service.upper()}_"
    sibling_prefix = f"{sibling_service.upper()}_"
    kept: list[str] = []
    for arg in existing_args:
        key = arg.split("=", 1)[0]
        if key.startswith(updated_prefix):
            continue
        if (
            key
            in {
                "VLLM_OMNI_VERSION",
                "VLLM_CACHE_DIT_VERSION",
            }
            and sibling_service != "vllm"
        ):
            continue
        if key.startswith((sibling_prefix, "PACK_")) or key.endswith("_VERSION"):
            kept.append(arg)
    return kept


def _splice_single_proposal(matrix_text: str, proposal: VerifiedProposal) -> str:
    root_node = yaml.compose(matrix_text, Loader=yaml.SafeLoader)
    if not isinstance(root_node, MappingNode):
        msg = "pack/matrix.yaml root must be a YAML mapping"
        raise MutationValidationError(msg)

    rules_seq: SequenceNode | None = None
    for key_node, val_node in root_node.value:
        if (
            isinstance(key_node, ScalarNode)
            and key_node.value == "rules"
            and isinstance(val_node, SequenceNode)
        ):
            rules_seq = val_node
            break
    if rules_seq is None or not rules_seq.value:
        msg = "pack/matrix.yaml missing non-empty rules list"
        raise MutationValidationError(msg)

    raw_data = yaml.safe_load(matrix_text)
    rules_data = raw_data["rules"]
    lines = matrix_text.splitlines()

    target_idx: int | None = None
    for idx, rule in enumerate(rules_data):
        if (
            isinstance(rule, dict)
            and rule.get("backend") == proposal.backend
            and proposal.service in (rule.get("services") or [])
        ):
            target_idx = idx
            break
    if target_idx is None:
        msg = f"pack/matrix.yaml has no rule for {proposal.backend}/{proposal.service}"
        raise MutationValidationError(msg)

    rule_nodes = rules_seq.value
    start_line = rule_nodes[target_idx].start_mark.line
    if target_idx + 1 < len(rule_nodes):
        end_line = rule_nodes[target_idx + 1].start_mark.line
        while end_line > start_line:
            prev = lines[end_line - 1].strip()
            if not prev or prev.startswith("#"):
                end_line -= 1
            else:
                break
    else:
        end_line = len(lines)
        while end_line > start_line and not lines[end_line - 1].strip():
            end_line -= 1

    indent = len(lines[start_line]) - len(lines[start_line].lstrip(" "))
    existing_rule = rules_data[target_idx]
    existing_services = list(existing_rule.get("services") or [])
    existing_platforms = list(existing_rule.get("platforms") or ["linux/amd64"])
    existing_args = list(existing_rule.get("args") or [])
    flavor = existing_rule.get("flavor")

    new_rule_lines: list[str] = []
    if len(existing_services) == 1:
        new_rule = {
            "backend": proposal.backend,
            "flavor": flavor,
            "services": [proposal.service],
            "platforms": existing_platforms,
            "args": build_rule_args(proposal, existing_args),
        }
        new_rule_lines.extend(_render_yaml_rule(new_rule, indent=indent))
    else:
        for svc in existing_services:
            if svc == proposal.service:
                svc_args = build_rule_args(proposal, existing_args)
            else:
                svc_args = _extract_sibling_args(
                    existing_args,
                    sibling_service=svc,
                    updated_service=proposal.service,
                )
            split_rule = {
                "backend": proposal.backend,
                "flavor": flavor,
                "services": [svc],
                "platforms": existing_platforms,
                "args": svc_args,
            }
            new_rule_lines.extend(_render_yaml_rule(split_rule, indent=indent))

    updated_lines = [*lines[:start_line], *new_rule_lines, *lines[end_line:]]
    return "\n".join(updated_lines) + "\n"


def _validate_mutated_matrix(matrix_text: str) -> None:
    try:
        root_node = yaml.compose(matrix_text, Loader=yaml.SafeLoader)
        if root_node is not None:
            _check_yaml_duplicates(root_node, set())
        parsed = yaml.safe_load(matrix_text)
    except (yaml.YAMLError, ConfigError) as exc:
        msg = f"mutated pack/matrix.yaml invalid YAML: {exc}"
        raise MutationValidationError(msg) from exc

    if not isinstance(parsed, dict) or set(parsed) != {"rules"}:
        msg = "mutated pack/matrix.yaml must contain only top-level 'rules'"
        raise MutationValidationError(msg)
    rules = parsed["rules"]
    if not isinstance(rules, list) or not rules:
        msg = "mutated pack/matrix.yaml rules must be non-empty"
        raise MutationValidationError(msg)

    allowed_keys = {"backend", "services", "flavor", "platforms", "args"}
    for idx, rule in enumerate(rules):
        if not isinstance(rule, dict) or not (
            {"backend", "services"} <= rule.keys() <= allowed_keys
        ):
            msg = f"mutated pack/matrix.yaml rule[{idx}] has invalid keys"
            raise MutationValidationError(msg)
        services = rule["services"]
        if (
            not isinstance(services, list)
            or not services
            or len(set(services)) != len(services)
        ):
            msg = f"mutated pack/matrix.yaml rule[{idx}] has invalid services"
            raise MutationValidationError(msg)
        seen_keys: set[str] = set()
        for arg in rule.get("args") or []:
            if not isinstance(arg, str) or not MATRIX_ARG_RE.fullmatch(arg):
                msg = f"mutated pack/matrix.yaml rule[{idx}] invalid arg: {arg!r}"
                raise MutationValidationError(msg)
            key = arg.split("=", 1)[0]
            if key in seen_keys:
                msg = f"mutated pack/matrix.yaml rule[{idx}] duplicate arg key: {key}"
                raise MutationValidationError(msg)
            seen_keys.add(key)
            if rule["backend"] in EXTERNAL_VENDOR_BACKENDS and "-vanilla" in arg:
                msg = f"mutated pack/matrix.yaml rule[{idx}] retains -vanilla reference: {arg}"
                raise MutationValidationError(msg)


def update_matrix_yaml(matrix_text: str, proposals: Sequence[VerifiedProposal]) -> str:
    """Surgically splice updated vendor rules in pack/matrix.yaml while preserving comments."""
    updated = matrix_text
    for proposal in proposals:
        updated = _splice_single_proposal(updated, proposal)
    _validate_mutated_matrix(updated)
    return updated


def _published_row_lines(text: str) -> list[str]:
    rows: list[str] = []
    inside = False
    for line in text.splitlines():
        s = line.strip()
        if s == PROMOTE_SUPPORT.START:
            inside = True
            continue
        if s == PROMOTE_SUPPORT.END:
            inside = False
            continue
        if inside and s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s[1:-1].split("|")]
            if len(cells) == len(PROMOTE_SUPPORT.COLUMNS) and cells[-1] == "published":
                rows.append(s)
    return rows


def _insert_support_row(support_text: str, proposal: VerifiedProposal) -> str:
    existing = PROMOTE_SUPPORT.parse_support(support_text, require_explicit=True)
    target_rt = PROMOTE_SUPPORT._runtime_version(proposal.runtime_mm)  # noqa: SLF001
    target_eng = Version(proposal.engine_version)

    for rec in existing:
        if rec["status"] == "historical":
            continue
        if (
            rec["backend"] == proposal.backend
            and PROMOTE_SUPPORT._runtime_version(str(rec["runtime"])) == target_rt  # noqa: SLF001
            and rec["service"] == proposal.service
            and rec["variant"] == ""
            and Version(str(rec["engine_version"])) == target_eng
            and rec["plugin_version"] is None
            and tuple(sorted(rec["platforms"])) == ("linux/amd64",)
        ):
            return support_text

    new_row = (
        f"| {proposal.backend} | {proposal.runtime_mm} | {proposal.service} "
        f"| - | {proposal.engine_version} | - | linux/amd64 | prepared |\n"
    )
    lines = support_text.splitlines(keepends=True)
    inside = False
    last_same_pair: int | None = None
    first_sglang: int | None = None
    last_backend: int | None = None
    end_marker_idx: int | None = None

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped == PROMOTE_SUPPORT.START:
            inside = True
            continue
        if stripped == PROMOTE_SUPPORT.END:
            end_marker_idx = idx
            inside = False
            break
        if inside and stripped.startswith("|") and stripped.endswith("|"):
            cells = PROMOTE_SUPPORT._cells(stripped)  # noqa: SLF001
            if cells[0] in PROMOTE_SUPPORT.BACKENDS.values():
                row_backend, row_svc = cells[0], cells[2]
                if row_backend == proposal.backend:
                    last_backend = idx
                    if row_svc == proposal.service:
                        last_same_pair = idx
                    if row_svc == "sglang" and first_sglang is None:
                        first_sglang = idx

    if last_same_pair is not None:
        insert_at = last_same_pair + 1
    elif proposal.service == "vllm" and first_sglang is not None:
        insert_at = first_sglang
    elif last_backend is not None:
        insert_at = last_backend + 1
    elif end_marker_idx is not None:
        insert_at = end_marker_idx
    else:
        msg = "missing end marker in docs/support-records.md"
        raise MutationValidationError(msg)

    lines.insert(insert_at, new_row)
    return "".join(lines)


def update_support_records_md(
    support_text: str,
    proposals: Sequence[VerifiedProposal],
) -> str:
    """Insert prepared vendor rows into docs/support-records.md while protecting published rows."""
    old_published = _published_row_lines(support_text)
    updated = support_text
    for proposal in proposals:
        updated = _insert_support_row(updated, proposal)

    try:
        parsed = PROMOTE_SUPPORT.parse_support(updated, require_explicit=True)
    except PROMOTE_SUPPORT.PromoteSupportError as exc:
        msg = f"mutated docs/support-records.md invalid: {exc}"
        raise MutationValidationError(msg) from exc

    for rec in parsed:
        if rec["status"] == "historical":
            continue
        if not re.fullmatch(r"[0-9]+\.[0-9]+", str(rec["runtime"])):
            msg = f"docs/support-records.md Runtime must be major.minor, got {rec['runtime']!r}"
            raise MutationValidationError(msg)

    if _published_row_lines(updated) != old_published:
        msg = (
            "mutated docs/support-records.md altered or removed existing published rows"
        )
        raise MutationValidationError(msg)
    return updated


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".tmp-{path.name[:16]}-",
        delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            handle.close()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)


def _write_github_output(path: Path, items: Sequence[tuple[str, str]]) -> None:
    lines: list[str] = []
    for key, val in items:
        if not GITHUB_OUTPUT_KEY_RE.fullmatch(key):
            msg = f"invalid github-output key: {key!r}"
            raise SyncUnsureError(msg)
        if any(ch in val for ch in ("\r", "\n", "\x00")):
            msg = f"unsafe character in github-output value for {key}"
            raise SyncUnsureError(msg)
        lines.append(f"{key}={val}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.writelines(lines)


# ---------------------------------------------------------------------------
# Orchestration & PR Body Generation
# ---------------------------------------------------------------------------


def _build_pr_title(backend: str, proposals: Sequence[VerifiedProposal]) -> str:
    if not proposals:
        scope = backend if backend != "all" else "unsure"
        return f"chore({scope}): no vendor runner updates"
    parts = [f"{p.service} {p.engine_version}" for p in proposals]
    scope = (
        backend
        if backend != "all"
        else "+".join(sorted({p.backend for p in proposals}))
    )
    return f"chore({scope}): prepare {' and '.join(parts)}"


def _render_pr_body(
    report: dict[str, Any],
    proposals: Sequence[VerifiedProposal],
) -> str:
    lines = [
        "## Auto Sync Unsure Discovery Report",
        "",
        f"- Backend scope: `{report['backend']}`",
        f"- Dry run: `{str(report['dry_run']).lower()}`",
        "",
        "### Proposed Updates",
        "",
    ]
    if proposals:
        lines.extend(
            [
                "| Backend | Runtime | Service | Engine | Base Image Digest | Layers (Foreign) | Source |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ],
        )
        for p in proposals:
            lines.append(
                f"| `{p.backend}` | `{p.runtime_mm}` (`{p.original_backend_version}`) | "
                f"`{p.service}` | `{p.engine_version}` | `{p.crane.digest}` | "
                f"{p.crane.layer_count} ({p.crane.foreign_layer_count}) | "
                f"{p.provenance_url} |",
            )
    else:
        lines.append("No new vendor runner updates proposed.")

    non_proposed = [item for item in report["items"] if item["status"] != "proposed"]
    if non_proposed:
        lines.extend(["", "### Blocked / Skipped / Errors", ""])
        for item in non_proposed:
            lines.append(
                f"- `{item['backend']}/{item['service']}` — **{item['status']}** "
                f"(`{item.get('reason_code')}`): {item.get('reason')}",
            )

    if report["security_rejections"]:
        lines.extend(["", "### Security / Allowlist Rejections", ""])
        for rej in report["security_rejections"]:
            lines.append(
                f"- `{rej['backend']}/{rej['service']}` `{rej['reason_code']}`: {rej['reason']}",
            )
    lines.append("")
    return "\n".join(lines)


def _safe_version(value: str | None) -> Version:
    """Parse a PEP 440 version for sort keys, returning Version('0') on invalid input."""
    if not value:
        return Version("0")
    try:
        return Version(value)
    except InvalidVersion:
        return Version("0")


def _process_pair(
    *,
    source: SourceConfig,
    service: str,
    defaults: DefaultsConfig,
    candidates: Sequence[RawCandidate],
    support_index: SupportIndex,
    crane: CraneVerifier,
    fetcher: HttpFetcher,
) -> tuple[dict[str, Any], VerifiedProposal | None]:
    parsed_candidates = [c for c in candidates if not c.unparsed]
    if not parsed_candidates:
        return (
            {
                "backend": source.backend,
                "service": service,
                "status": "blocked",
                "reason_code": "unparseable_vendor_source",
                "reason": f"no valid {source.backend}/{service} candidates extracted from vendor source",
            },
            None,
        )

    ordered = sorted(
        parsed_candidates,
        key=lambda c: (
            _safe_version(c.engine_version),
            _safe_version(c.runtime_hint),
            _safe_version(c.ppu_sdk_hint),
            c.date_hint,
            c.priority,
            c.image_ref,
        ),
        reverse=True,
    )
    top = ordered[0]

    ok_floor, floor_code, floor_msg = support_index.check_floor(
        backend=source.backend,
        service=service,
        engine_version=top.engine_version,
        runtime_mm=_to_major_minor(top.runtime_hint) if top.runtime_hint else None,
    )
    if not ok_floor:
        return (
            {
                "backend": source.backend,
                "service": service,
                "engine_version": top.engine_version,
                "image_ref": top.image_ref,
                "status": "skipped",
                "reason_code": floor_code,
                "reason": floor_msg,
            },
            None,
        )

    crane_status, crane_code, crane_reason, crane_res = crane.verify(
        top.image_ref,
        platform=defaults.platform,
    )
    if crane_status != "ok" or crane_res is None:
        return (
            {
                "backend": source.backend,
                "service": service,
                "engine_version": top.engine_version,
                "image_ref": top.image_ref,
                "status": crane_status,
                "reason_code": crane_code,
                "reason": crane_reason,
            },
            None,
        )

    rt_status, rt_code, rt_reason, runtime = resolve_runtime_and_python(
        source,
        top,
        crane_res,
    )
    if rt_status != "ok" or runtime is None:
        return (
            {
                "backend": source.backend,
                "service": service,
                "engine_version": top.engine_version,
                "image_ref": top.image_ref,
                "status": rt_status,
                "reason_code": rt_code,
                "reason": rt_reason,
            },
            None,
        )

    svc_policy = source.service_policies.get(service) or {}
    overlay_cfg = svc_policy.get("overlay_verifier")
    extra_build_args: dict[str, str] = {}
    overlay_details: dict[str, Any] = {}

    if isinstance(overlay_cfg, dict):
        # Check published/floor before executing heavy PyPI downloads if already published.
        temp_proposal = VerifiedProposal(
            backend=source.backend,
            service=service,
            runtime_mm=runtime.runtime_major_minor,
            original_backend_version=runtime.original_backend_version,
            engine_version=top.engine_version,
            python_mm=runtime.python_mm,
            pinned_image_ref=crane_res.pinned_image_ref,
            extra_build_args={},
            provenance_url=top.provenance_url,
            crane=crane_res,
        )
        existing_rule = (
            support_index.matrix_rules_by_pair.get((source.backend, service)) or {}
        )
        existing_args = list(existing_rule.get("args") or [])
        expected_no_overlay = build_rule_args(temp_proposal, existing_args)
        ok_pre, pre_code, pre_msg = support_index.check_dedup(
            backend=source.backend,
            service=service,
            runtime_mm=runtime.runtime_major_minor,
            original_backend_version=runtime.original_backend_version,
            engine_version=top.engine_version,
            expected_args=expected_no_overlay,
        )
        if not ok_pre and pre_code in {
            "already_published",
            "patch_runtime_tag_collision",
            "older_than_supported_floor",
        }:
            return (
                {
                    "backend": source.backend,
                    "service": service,
                    "runtime": runtime.runtime_major_minor,
                    "original_backend_version": runtime.original_backend_version,
                    "engine_version": top.engine_version,
                    "image_ref": crane_res.pinned_image_ref,
                    "status": "skipped",
                    "reason_code": pre_code,
                    "reason": pre_msg,
                },
                None,
            )

        ov_kind = overlay_cfg.get("kind")
        if ov_kind == "flytiger_pep503":
            ov_outcome = FlytigerPypiVerifier(defaults, fetcher).verify(
                policy=overlay_cfg,
                engine_version=top.engine_version,
                runtime=runtime,
            )
        else:
            ov_outcome = OverlayOutcome(
                status="error",
                reason_code="unknown_overlay_verifier",
                reason=f"unknown overlay_verifier kind: {ov_kind!r}",
            )

        if ov_outcome.status != "ok":
            return (
                {
                    "backend": source.backend,
                    "service": service,
                    "runtime": runtime.runtime_major_minor,
                    "original_backend_version": runtime.original_backend_version,
                    "engine_version": top.engine_version,
                    "image_ref": crane_res.pinned_image_ref,
                    "status": ov_outcome.status,
                    "reason_code": ov_outcome.reason_code,
                    "reason": ov_outcome.reason,
                },
                None,
            )
        extra_build_args = dict(ov_outcome.extra_build_args)
        overlay_details = dict(ov_outcome.details)

    proposal = VerifiedProposal(
        backend=source.backend,
        service=service,
        runtime_mm=runtime.runtime_major_minor,
        original_backend_version=runtime.original_backend_version,
        engine_version=top.engine_version,
        python_mm=runtime.python_mm,
        pinned_image_ref=crane_res.pinned_image_ref,
        extra_build_args=extra_build_args,
        provenance_url=top.provenance_url,
        crane=crane_res,
    )
    existing_rule = (
        support_index.matrix_rules_by_pair.get((source.backend, service)) or {}
    )
    expected_args = build_rule_args(proposal, list(existing_rule.get("args") or []))
    ok_dedup, skip_code, skip_msg = support_index.check_dedup(
        backend=source.backend,
        service=service,
        runtime_mm=runtime.runtime_major_minor,
        original_backend_version=runtime.original_backend_version,
        engine_version=top.engine_version,
        expected_args=expected_args,
    )
    if not ok_dedup:
        return (
            {
                "backend": source.backend,
                "service": service,
                "runtime": runtime.runtime_major_minor,
                "original_backend_version": runtime.original_backend_version,
                "engine_version": top.engine_version,
                "image_ref": crane_res.pinned_image_ref,
                "status": "skipped",
                "reason_code": skip_code,
                "reason": skip_msg,
            },
            None,
        )

    return (
        {
            "backend": source.backend,
            "service": service,
            "runtime": runtime.runtime_major_minor,
            "original_backend_version": runtime.original_backend_version,
            "python_version": runtime.python_mm,
            "engine_version": top.engine_version,
            "image_ref": crane_res.pinned_image_ref,
            "provenance_url": top.provenance_url,
            "extra_build_args": extra_build_args,
            "overlay": overlay_details,
            "crane": {
                "digest": crane_res.digest,
                "platform": crane_res.platform,
                "layer_count": crane_res.layer_count,
                "foreign_layer_count": crane_res.foreign_layer_count,
                "url_layer_count": crane_res.url_layer_count,
            },
            "status": "proposed",
        },
        proposal,
    )


def run_sync(
    *,
    sources_path: Path,
    repo_root: Path,
    backend: str = "all",
    dry_run: bool = False,
    crane_bin: str = "crane",
    url_policy: UrlPolicy = DEFAULT_URL_POLICY,
    fetcher: HttpFetcher | None = None,
    crane_verifier: CraneVerifier | None = None,
    github_token: str | None = None,
) -> tuple[int, dict[str, Any], str]:
    """Run vendor discovery, verification, deduplication, and optional repo update."""
    config = load_sources_config(sources_path, url_policy=url_policy)
    support_index = SupportIndex.from_repo(repo_root)

    if backend != "all" and backend not in EXTERNAL_VENDOR_BACKENDS:
        msg = f"unsupported --backend filter: {backend!r}"
        raise ConfigError(msg)

    active_sources = [src for src in config.sources if backend in ("all", src.backend)]
    active_fetcher = fetcher or HttpFetcher(
        url_policy=url_policy,
        github_token=github_token
        if github_token is not None
        else os.environ.get("GITHUB_TOKEN"),
    )
    active_crane = crane_verifier or CraneVerifier(
        crane_bin=crane_bin,
        timeout=float(config.defaults.crane_timeout_seconds),
    )

    items: list[dict[str, Any]] = []
    security_rejections: list[dict[str, str]] = []
    proposals: list[VerifiedProposal] = []

    for source in active_sources:
        adapter_cls = ADAPTER_REGISTRY[source.adapter]
        try:
            adapted = adapter_cls().extract(source, config.defaults, active_fetcher)
        except SyncUnsureError as exc:
            for svc in source.services:
                items.append(
                    {
                        "backend": source.backend,
                        "service": svc,
                        "status": "error",
                        "reason_code": "source_fetch_failed",
                        "reason": str(exc),
                    },
                )
            continue
        except (OSError, TimeoutError) as exc:
            for svc in source.services:
                items.append(
                    {
                        "backend": source.backend,
                        "service": svc,
                        "status": "error",
                        "reason_code": "source_network_error",
                        "reason": str(exc),
                    },
                )
            continue

        valid_by_service: dict[str, list[RawCandidate]] = {
            s: [] for s in source.services
        }
        rejected_by_service: dict[str, list[dict[str, str]]] = {
            s: [] for s in source.services
        }

        for cand in adapted.candidates:
            ok, rej_code, rej_msg = validate_candidate_ref(
                cand.image_ref,
                source.allowed_image_regexes,
            )
            if not ok:
                entry = {
                    "backend": cand.backend,
                    "service": cand.service,
                    "image_ref": cand.image_ref,
                    "reason_code": rej_code or "rejected",
                    "reason": rej_msg or "candidate rejected",
                }
                security_rejections.append(entry)
                rejected_by_service.setdefault(cand.service, []).append(entry)
                continue
            if cand.unparsed:
                continue
            valid_by_service.setdefault(cand.service, []).append(cand)

        for svc in source.services:
            cands = valid_by_service.get(svc, [])
            if not cands and rejected_by_service.get(svc):
                rej = rejected_by_service[svc][0]
                items.append(
                    {
                        "backend": source.backend,
                        "service": svc,
                        "status": "blocked",
                        "reason_code": rej["reason_code"],
                        "reason": rej["reason"],
                    },
                )
                continue
            try:
                item, proposal = _process_pair(
                    source=source,
                    service=svc,
                    defaults=config.defaults,
                    candidates=cands,
                    support_index=support_index,
                    crane=active_crane,
                    fetcher=active_fetcher,
                )
            except (SyncUnsureError, OSError, TimeoutError) as exc:
                items.append(
                    {
                        "backend": source.backend,
                        "service": svc,
                        "status": "error",
                        "reason_code": "verification_error",
                        "reason": str(exc),
                    },
                )
                continue
            items.append(item)
            if proposal is not None:
                proposals.append(proposal)

    matrix_path = repo_root / "pack" / "matrix.yaml"
    support_path = repo_root / "docs" / "support-records.md"
    orig_matrix = matrix_path.read_text(encoding="utf-8")
    orig_support = support_path.read_text(encoding="utf-8")

    new_matrix = (
        update_matrix_yaml(orig_matrix, proposals) if proposals else orig_matrix
    )
    new_support = (
        update_support_records_md(orig_support, proposals)
        if proposals
        else orig_support
    )
    changed = (new_matrix != orig_matrix) or (new_support != orig_support)

    if changed and not dry_run:
        if new_matrix != orig_matrix:
            _write_text_atomic(matrix_path, new_matrix)
        if new_support != orig_support:
            _write_text_atomic(support_path, new_support)

    proposed_count = sum(1 for item in items if item["status"] == "proposed")
    blocked_count = sum(1 for item in items if item["status"] == "blocked")
    error_count = sum(1 for item in items if item["status"] == "error")

    report: dict[str, Any] = {
        "backend": backend,
        "dry_run": dry_run,
        "changed": changed,
        "proposed_count": proposed_count,
        "blocked_count": blocked_count,
        "error_count": error_count,
        "pr_title": _build_pr_title(backend, proposals),
        "items": items,
        "security_rejections": security_rejections,
    }
    pr_body = _render_pr_body(report, proposals)
    return 0, report, pr_body


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=Path,
        default=Path("pack/unsure_sources.yaml"),
        help="Path to declarative vendor source catalog YAML.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(),
        help="Repository checkout root directory.",
    )
    parser.add_argument(
        "--backend",
        choices=("all", *sorted(EXTERNAL_VENDOR_BACKENDS)),
        default="all",
        help="Optional backend filter.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Probe sources and verify candidates without mutating repository files.",
    )
    parser.add_argument(
        "--crane-bin",
        default="crane",
        help="Path or name of crane executable.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write JSON summary report.",
    )
    parser.add_argument(
        "--pr-body-out",
        type=Path,
        default=None,
        help="Optional path to write PR Markdown body.",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="Optional GITHUB_OUTPUT file to append workflow outputs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Auto Sync Unsure."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        code, report, pr_body = run_sync(
            sources_path=args.sources,
            repo_root=args.repo_root.resolve(),
            backend=args.backend,
            dry_run=args.dry_run,
            crane_bin=args.crane_bin,
        )
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except MutationValidationError as exc:
        print(f"repository mutation validation failed: {exc}", file=sys.stderr)
        return 3
    except SyncUnsureError as exc:
        print(f"sync unsure failed: {exc}", file=sys.stderr)
        return 2

    report_json = json.dumps(report, indent=2, sort_keys=True) + "\n"
    sys.stdout.write(report_json)
    if args.summary_json is not None:
        _write_text_atomic(args.summary_json, report_json)
    if args.pr_body_out is not None:
        _write_text_atomic(args.pr_body_out, pr_body)
    if args.github_output is not None:
        _write_github_output(
            args.github_output,
            [
                ("changed", "true" if report["changed"] else "false"),
                ("proposed_count", str(report["proposed_count"])),
                ("blocked_count", str(report["blocked_count"])),
                ("error_count", str(report["error_count"])),
                ("pr_title", str(report["pr_title"])),
            ],
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
