"""
Materialize, squash, and verify vendor OCI base images and built runners.

CLI subcommands:
- ``materialize``: Pulls a public base image anonymously via ``crane pull``,
  fetches and SHA-256-verifies any missing foreign/non-distributable layer
  ``urls``, rewrites foreign mediaTypes to standard distributable OCI/Docker
  mediaTypes, strips ``urls``, and emits a single-manifest OCI layout for
  BuildKit ``oci-layout://`` build contexts.
- ``squash-oci``: Flattens an OCI layout directory or ``.tar`` archive into a
  single layer via Buildx ``FROM scratch`` + ``COPY --from``, preserves exact
  OCI runtime configuration JSON fields, pushes once via ``crane push``, and
  verifies the pushed manifest digest.
- ``verify-manifest``: Cryptographically verifies a digest-pinned remote
  manifest or manifest index via ``crane manifest`` and rejects any layer
  carrying ``.foreign.``, ``.nondistributable.``, or non-empty ``urls``.

Uses Python 3.10+ standard library modules exclusively.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import http.client
import ipaddress
import json
import math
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
import time
import urllib.parse
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

DIGEST_RE = re.compile(r"\Asha256:[0-9a-f]{64}\Z")
PLATFORM_RE = re.compile(r"\Alinux/(amd64|arm64)(/v[1-9][0-9]*)?\Z")
PLATFORM_ALIASES = {
    "linux/amd64/v1": "linux/amd64",
    "linux/arm64/v8": "linux/arm64",
}
IMAGE_REF_RE = re.compile(
    r"\A[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?"
    r"(?::[0-9]{1,5})?"
    r"(?:/[a-zA-Z0-9._-]+)*"
    r"(?::[a-zA-Z0-9._-]+)?"
    r"(?:@sha256:[0-9a-f]{64})?\Z",
)
CONTEXT_NAME_RE = re.compile(r"\A[a-zA-Z0-9][a-zA-Z0-9._:/@-]*\Z")
GITHUB_OUTPUT_KEY_RE = re.compile(r"\A[a-z][a-z0-9_]*\Z")
CONTENT_LENGTH_RE = re.compile(r"\A[0-9]+\Z")

INDEX_MEDIA_TYPES = frozenset(
    {
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
    },
)
MANIFEST_MEDIA_TYPES = frozenset(
    {
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    },
)
FOREIGN_LAYER_MEDIATYPE_MAP: dict[str, str] = {
    "application/vnd.docker.image.rootfs.foreign.diff.tar": (
        "application/vnd.docker.image.rootfs.diff.tar"
    ),
    "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip": (
        "application/vnd.docker.image.rootfs.diff.tar.gzip"
    ),
    "application/vnd.docker.image.rootfs.foreign.diff.tar.zstd": (
        "application/vnd.docker.image.rootfs.diff.tar.zstd"
    ),
    "application/vnd.oci.image.layer.nondistributable.v1.tar": (
        "application/vnd.oci.image.layer.v1.tar"
    ),
    "application/vnd.oci.image.layer.nondistributable.v1.tar+gzip": (
        "application/vnd.oci.image.layer.v1.tar+gzip"
    ),
    "application/vnd.oci.image.layer.nondistributable.v1.tar+zstd": (
        "application/vnd.oci.image.layer.v1.tar+zstd"
    ),
}

STRIPPED_LABEL_KEYS = frozenset(
    {
        "maintainer",
        "org.opencontainers.image.created",
        "org.opencontainers.image.url",
        "org.opencontainers.image.source",
        "org.opencontainers.image.revision",
        "org.opencontainers.image.ref.name",
        "org.opencontainers.image.base.digest",
        "org.opencontainers.image.base.name",
    },
)
STRIPPED_LABEL_PREFIXES = (
    "org.mobyproject.buildkit.",
    "com.docker.desktop.",
    "desktop.docker.io/",
)

STREAM_CHUNK_SIZE = 1024 * 1024
MAX_INDEX_DEPTH = 4
TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
AUTH_HTTP_STATUSES = frozenset({401, 403})
REDIRECT_HTTP_STATUSES = frozenset({301, 302, 303, 307, 308})
USER_AGENT = "gpustack-runner-vendor-image/1"


class ErrorCode(Enum):
    """Machine-readable error codes mapped to exit categories."""

    INVALID_CLI_ARGS = ("invalid_cli_args", "invalid_input", 2, False)
    INVALID_IMAGE_REF = ("invalid_image_ref", "invalid_input", 2, False)
    INVALID_PLATFORM = ("invalid_platform", "invalid_input", 2, False)
    MISSING_DIGEST_REF = ("missing_digest_ref", "invalid_input", 2, False)
    MISSING_SOURCE_PATH = ("missing_source_path", "invalid_input", 2, False)
    GITHUB_OUTPUT_INJECTION = ("github_output_injection", "invalid_input", 2, False)
    REGISTRY_AUTH_DENIED = ("registry_auth_denied", "auth_denied", 3, False)
    FOREIGN_URL_AUTH_DENIED = ("foreign_url_auth_denied", "auth_denied", 3, False)
    UPSTREAM_NOT_FOUND = ("upstream_not_found", "upstream_unavailable", 4, False)
    PLATFORM_NOT_FOUND = ("platform_not_found", "upstream_unavailable", 4, False)
    UPSTREAM_TRANSIENT_EXHAUSTED = (
        "upstream_transient_exhausted",
        "upstream_unavailable",
        4,
        True,
    )
    DISALLOWED_URL_SCHEME = ("disallowed_url_scheme", "integrity_violation", 5, False)
    SSRF_BLOCKED_ADDRESS = ("ssrf_blocked_address", "integrity_violation", 5, False)
    REDIRECT_LIMIT_OR_UNSAFE = (
        "redirect_limit_or_unsafe",
        "integrity_violation",
        5,
        False,
    )
    DIGEST_MISMATCH = ("digest_mismatch", "integrity_violation", 5, False)
    SIZE_MISMATCH = ("size_mismatch", "integrity_violation", 5, False)
    MALFORMED_OCI_LAYOUT = ("malformed_oci_layout", "integrity_violation", 5, False)
    UNMAPPED_FOREIGN_MEDIATYPE = (
        "unmapped_foreign_mediatype",
        "integrity_violation",
        5,
        False,
    )
    UNSAFE_ARCHIVE_ENTRY = ("unsafe_archive_entry", "integrity_violation", 5, False)
    MANIFEST_FOREIGN_MEDIATYPE = (
        "manifest_foreign_mediatype",
        "foreign_layer_violation",
        6,
        False,
    )
    MANIFEST_EXTERNAL_URLS = (
        "manifest_external_urls",
        "foreign_layer_violation",
        6,
        False,
    )
    MANIFEST_LAYER_COUNT_MISMATCH = (
        "manifest_layer_count_mismatch",
        "foreign_layer_violation",
        6,
        False,
    )
    BUILDX_FLATTEN_FAILED = ("buildx_flatten_failed", "build_or_push_failed", 7, False)
    PUSH_FAILED = ("push_failed", "build_or_push_failed", 7, False)
    PUSHED_DIGEST_MISMATCH = (
        "pushed_digest_mismatch",
        "build_or_push_failed",
        7,
        False,
    )

    @property
    def code(self) -> str:
        return self.value[0]

    @property
    def category(self) -> str:
        return self.value[1]

    @property
    def exit_code(self) -> int:
        return self.value[2]

    @property
    def retryable(self) -> bool:
        return self.value[3]


class VendorImageError(RuntimeError):
    """Structured domain failure carrying exact category, code, and exit code."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details if details is not None else {}
        self.retryable = code.retryable if retryable is None else retryable

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.code.category,
            "code": self.code.code,
            "details": self.details,
            "message": self.message,
            "retryable": self.retryable,
        }


@dataclass(frozen=True)
class UrlPolicy:
    """Immutable URL and SSRF policy (CLI always uses strict defaults)."""

    allow_loopback_http: bool = False
    max_redirects: int = 5
    max_blob_bytes: int = 64 * 1024**3


DEFAULT_URL_POLICY = UrlPolicy()


class _StructuredArgumentParser(argparse.ArgumentParser):
    """ArgumentParser converting CLI syntax failures into structured errors."""

    def error(self, message: str) -> NoReturn:
        raise VendorImageError(
            ErrorCode.INVALID_CLI_ARGS,
            message,
            details={"prog": self.prog},
        )


def _has_control_or_whitespace(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in value)


def validate_image_ref(ref: str) -> str:
    """Validate an OCI/Docker image reference and reject flag or URL injection."""
    if (
        not isinstance(ref, str)
        or not ref
        or len(ref) > 512
        or ref != ref.strip()
        or ref.startswith("-")
        or "://" in ref
        or _has_control_or_whitespace(ref)
        or not any(sep in ref for sep in ("/", ":", "@"))
        or not IMAGE_REF_RE.fullmatch(ref)
    ):
        raise VendorImageError(
            ErrorCode.INVALID_IMAGE_REF,
            f"invalid image reference: {ref!r}",
            details={"image": ref},
        )
    return ref


def validate_context_name(name: str) -> str:
    """Validate a Buildx --build-context key."""
    if (
        not isinstance(name, str)
        or not name
        or len(name) > 512
        or name != name.strip()
        or name.startswith("-")
        or "://" in name
        or "=" in name
        or _has_control_or_whitespace(name)
        or not CONTEXT_NAME_RE.fullmatch(name)
    ):
        raise VendorImageError(
            ErrorCode.INVALID_IMAGE_REF,
            f"invalid build context name: {name!r}",
            details={"context_name": name},
        )
    return name


def canonicalize_platform(platform: str) -> str:
    return PLATFORM_ALIASES.get(platform, platform)


def validate_platform(platform: str) -> str:
    """Validate and canonicalize a Linux platform string."""
    if not isinstance(platform, str) or not PLATFORM_RE.fullmatch(platform):
        raise VendorImageError(
            ErrorCode.INVALID_PLATFORM,
            f"unsupported platform: {platform!r}",
            details={"platform": platform},
        )
    return canonicalize_platform(platform)


def validate_digest(
    digest: object,
    *,
    code: ErrorCode = ErrorCode.MALFORMED_OCI_LAYOUT,
    context: str = "descriptor",
) -> str:
    if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
        raise VendorImageError(
            code,
            f"invalid sha256 digest in {context}: {digest!r}",
            details={"digest": digest},
        )
    return digest


def _validate_positive_finite(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise VendorImageError(
            ErrorCode.INVALID_CLI_ARGS,
            f"{name} must be finite and positive",
            details={"argument": name, "value": value},
        )
    return float(value)


def _validate_non_negative_finite(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise VendorImageError(
            ErrorCode.INVALID_CLI_ARGS,
            f"{name} must be finite and non-negative",
            details={"argument": name, "value": value},
        )
    return float(value)


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise VendorImageError(
            ErrorCode.INVALID_CLI_ARGS,
            f"{name} must be a non-negative integer",
            details={"argument": name, "value": value},
        )
    return value


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise VendorImageError(
            ErrorCode.INVALID_CLI_ARGS,
            f"{name} must be a positive integer",
            details={"argument": name, "value": value},
        )
    return value


def blob_path_for_digest(oci_dir: Path, digest: str) -> Path:
    """Resolve a blob path inside <oci_dir>/blobs/sha256 safely."""
    validated = validate_digest(digest, context="blob reference")
    hex_digest = validated.split(":", 1)[1]
    blobs_dir = (oci_dir / "blobs" / "sha256").resolve()
    target = (blobs_dir / hex_digest).resolve()
    if target.parent != blobs_dir:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"blob path escapes OCI blobs directory: {digest}",
            details={"digest": digest},
        )
    return target


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Atomically write raw bytes to path via a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".tmp-{path.name[:16]}-",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    """Atomically write deterministic sorted JSON to path."""
    encoded = (json.dumps(value, sort_keys=True) + "\n").encode("utf-8")
    write_bytes_atomic(path, encoded)


def write_github_output(path: Path, items: Sequence[tuple[str, str]]) -> None:
    """Validate and append scalar key=value lines to a GitHub output file."""
    lines: list[str] = []
    for key, value in items:
        if not isinstance(key, str) or not GITHUB_OUTPUT_KEY_RE.fullmatch(key):
            raise VendorImageError(
                ErrorCode.GITHUB_OUTPUT_INJECTION,
                f"invalid github-output key: {key!r}",
                details={"key": key},
            )
        if not isinstance(value, str) or any(
            ch in value for ch in ("\r", "\n", "\x00")
        ):
            raise VendorImageError(
                ErrorCode.GITHUB_OUTPUT_INJECTION,
                f"unsafe control character in github-output value for {key}",
                details={"key": key},
            )
        lines.append(f"{key}={value}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.writelines(lines)


@contextlib.contextmanager
def anonymous_docker_config() -> Iterator[dict[str, str]]:
    """Provide an isolated empty DOCKER_CONFIG environment with keychain fallback disabled."""
    with tempfile.TemporaryDirectory(prefix="vendor-dcfg-") as tmp_dir:
        cfg_dir = Path(tmp_dir)
        cfg_path = cfg_dir / "config.json"
        cfg_path.write_text('{"auths":{}}\n', encoding="utf-8")
        cfg_path.chmod(0o600)
        env = dict(os.environ)
        env["DOCKER_CONFIG"] = str(cfg_dir)
        env.pop("DOCKER_AUTH_CONFIG", None)
        yield env


def run_command(
    command: list[str],
    *,
    timeout: float,
    env: dict[str, str] | None = None,
    binary: bool = False,
) -> str | bytes:
    """Execute a subprocess in its own process group with hard timeout cleanup."""
    process = subprocess.Popen(  # noqa: S603 - Fixed program argument arrays only.
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=not binary,
        start_new_session=True,
        env=env,
    )
    try:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=1)
            raise
        if process.returncode:
            raise subprocess.CalledProcessError(
                process.returncode,
                command,
                stdout,
                stderr,
            )
        return stdout
    finally:
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                with contextlib.suppress(BrokenPipeError):
                    stream.close()


def _decode_output(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def classify_crane_error(
    stderr_text: str,
    *,
    timed_out: bool = False,
    default_code: ErrorCode = ErrorCode.UPSTREAM_NOT_FOUND,
) -> tuple[ErrorCode, bool]:
    """Classify crane CLI failures without false positives on hex digests."""
    if timed_out:
        return ErrorCode.UPSTREAM_TRANSIENT_EXHAUSTED, True
    sanitized = re.sub(r"sha256:[0-9a-f]{16,}|[0-9a-f]{16,}", "<hex>", stderr_text)
    lower = sanitized.lower()

    if "private or link-local address" in lower:
        return ErrorCode.SSRF_BLOCKED_ADDRESS, False

    if (
        re.search(r"\b(unauthorized|denied)\b", lower)
        or "authentication required" in lower
        or "no basic auth credentials" in lower
        or re.search(r"\b(401|403)\b", sanitized)
    ):
        return ErrorCode.REGISTRY_AUTH_DENIED, False

    if "no child with platform" in lower or "no matching manifest for" in lower:
        return ErrorCode.PLATFORM_NOT_FOUND, False

    if (
        re.search(r"\b(manifest_unknown|name_unknown|blob_unknown)\b", lower)
        or "manifest unknown" in lower
        or re.search(r"\b404\b", sanitized)
    ):
        return ErrorCode.UPSTREAM_NOT_FOUND, False

    if (
        re.search(r"\b(408|429|500|502|503|504)\b", sanitized)
        or any(
            token in lower
            for token in (
                "toomanyrequests",
                "i/o timeout",
                "tls handshake timeout",
                "connection reset",
                "connection refused",
                "broken pipe",
                "unexpected eof",
                "temporary failure",
                "dial tcp",
                "no such host",
                "network is unreachable",
                "context deadline exceeded",
                "server misbehaving",
                "stream error",
            )
        )
        or re.search(r"\beof\b", lower)
    ):
        return ErrorCode.UPSTREAM_TRANSIENT_EXHAUSTED, True

    return default_code, False


def validate_fetch_url(url: str, url_policy: UrlPolicy) -> urllib.parse.SplitResult:
    """Validate foreign-layer download URL scheme, host, port, and userinfo."""
    if not isinstance(url, str) or not url or _has_control_or_whitespace(url):
        raise VendorImageError(
            ErrorCode.DISALLOWED_URL_SCHEME,
            f"invalid fetch URL: {url!r}",
            details={"url": url},
        )
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError as exc:
        raise VendorImageError(
            ErrorCode.DISALLOWED_URL_SCHEME,
            f"malformed fetch URL: {exc}",
            details={"url": url},
        ) from exc

    if parsed.username is not None or parsed.password is not None:
        raise VendorImageError(
            ErrorCode.DISALLOWED_URL_SCHEME,
            "URL userinfo credentials are forbidden",
            details={"url": url},
        )

    scheme = parsed.scheme.lower()
    if scheme == "http":
        if not url_policy.allow_loopback_http:
            raise VendorImageError(
                ErrorCode.DISALLOWED_URL_SCHEME,
                f"cleartext HTTP URL disallowed: {url}",
                details={"url": url},
            )
    elif scheme != "https":
        raise VendorImageError(
            ErrorCode.DISALLOWED_URL_SCHEME,
            f"disallowed URL scheme {parsed.scheme!r}",
            details={"url": url, "scheme": parsed.scheme},
        )

    if not parsed.hostname:
        raise VendorImageError(
            ErrorCode.DISALLOWED_URL_SCHEME,
            f"URL missing hostname: {url}",
            details={"url": url},
        )
    try:
        _ = parsed.port
    except ValueError as exc:
        raise VendorImageError(
            ErrorCode.DISALLOWED_URL_SCHEME,
            f"URL has invalid port: {exc}",
            details={"url": url},
        ) from exc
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


def _check_resolved_ip(
    raw_addr: str,
    *,
    scheme: str,
    url_policy: UrlPolicy,
    host: str,
) -> None:
    try:
        ip = ipaddress.ip_address(raw_addr)
    except ValueError:
        base_addr = raw_addr.split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(base_addr)
        except ValueError as exc:
            raise VendorImageError(
                ErrorCode.SSRF_BLOCKED_ADDRESS,
                f"unparseable resolved address for {host}: {raw_addr!r}",
                details={"host": host, "address": raw_addr},
            ) from exc

    unwrapped = (
        ip.ipv4_mapped
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None
        else ip
    )

    if scheme == "http":
        if url_policy.allow_loopback_http and unwrapped.is_loopback:
            return
        raise VendorImageError(
            ErrorCode.SSRF_BLOCKED_ADDRESS,
            f"blocked non-loopback HTTP target {raw_addr} for {host}",
            details={"host": host, "address": raw_addr},
        )

    if url_policy.allow_loopback_http and unwrapped.is_loopback:
        return
    if not _is_public_global_ip(ip):
        raise VendorImageError(
            ErrorCode.SSRF_BLOCKED_ADDRESS,
            f"blocked non-public address {raw_addr} for {host}",
            details={"host": host, "address": raw_addr},
        )


def _connect_validated_socket(
    host: str,
    port: int,
    timeout: float | None,
    source_address: tuple[str, int] | None,
    *,
    scheme: str,
    url_policy: UrlPolicy,
) -> socket.socket:
    """Resolve DNS once, validate every returned IP, and connect directly by sockaddr."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not infos:
        msg = f"no addresses resolved for {host}:{port}"
        raise OSError(msg)

    for _, _, _, _, sockaddr in infos:
        _check_resolved_ip(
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
    """HTTPConnection enforcing single-resolution IP validation against SSRF/rebinding."""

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
            raise VendorImageError(
                ErrorCode.SSRF_BLOCKED_ADDRESS,
                "HTTP proxy tunneling is forbidden",
                details={"host": self.host},
            )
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
            raise VendorImageError(
                ErrorCode.SSRF_BLOCKED_ADDRESS,
                "HTTPS proxy tunneling is forbidden",
                details={"host": self.host},
            )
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


def _open_url_hop(
    parsed: urllib.parse.SplitResult,
    url_policy: UrlPolicy,
    http_timeout: float,
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    scheme = parsed.scheme.lower()
    host = parsed.hostname or ""
    port = parsed.port or (443 if scheme == "https" else 80)
    target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
    conn: http.client.HTTPConnection
    if scheme == "https":
        conn = SafeHTTPSConnection(
            host,
            port=port,
            url_policy=url_policy,
            timeout=http_timeout,
        )
    else:
        conn = SafeHTTPConnection(
            host,
            port=port,
            url_policy=url_policy,
            timeout=http_timeout,
        )
    try:
        conn.request(
            "GET",
            target,
            headers={
                "Accept-Encoding": "identity",
                "Connection": "close",
                "User-Agent": USER_AGENT,
            },
        )
        resp = conn.getresponse()
    except Exception:
        with contextlib.suppress(OSError):
            conn.close()
        raise
    return conn, resp


def _open_following_redirects(
    initial_url: str,
    url_policy: UrlPolicy,
    http_timeout: float,
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse, str]:
    current_url = initial_url
    for hop in range(url_policy.max_redirects + 1):
        parsed = validate_fetch_url(current_url, url_policy)
        current_scheme = parsed.scheme.lower()
        conn, resp = _open_url_hop(parsed, url_policy, http_timeout)
        if resp.status not in REDIRECT_HTTP_STATUSES:
            return conn, resp, current_url

        location = resp.getheader("Location")
        with contextlib.suppress(OSError):
            resp.close()
            conn.close()

        if not location:
            raise VendorImageError(
                ErrorCode.REDIRECT_LIMIT_OR_UNSAFE,
                f"redirect status {resp.status} missing Location header",
                details={"url": current_url, "status": resp.status},
            )
        if hop >= url_policy.max_redirects:
            raise VendorImageError(
                ErrorCode.REDIRECT_LIMIT_OR_UNSAFE,
                f"exceeded maximum redirect hops ({url_policy.max_redirects})",
                details={"url": current_url, "max_redirects": url_policy.max_redirects},
            )

        next_url = urllib.parse.urljoin(current_url, location)
        next_parsed = validate_fetch_url(next_url, url_policy)
        if current_scheme == "https" and next_parsed.scheme.lower() != "https":
            raise VendorImageError(
                ErrorCode.REDIRECT_LIMIT_OR_UNSAFE,
                f"blocked HTTPS-to-HTTP redirect downgrade to {next_url}",
                details={"from_url": current_url, "to_url": next_url},
            )
        current_url = next_url

    raise VendorImageError(
        ErrorCode.REDIRECT_LIMIT_OR_UNSAFE,
        "exceeded maximum redirect hops",
        details={"url": initial_url},
    )


def _validate_content_length_headers(
    resp: http.client.HTTPResponse,
    expected_size: int,
    url: str,
) -> None:
    cl_values = resp.headers.get_all("Content-Length")
    if not cl_values:
        return
    for raw_val in cl_values:
        stripped = raw_val.strip()
        if not CONTENT_LENGTH_RE.fullmatch(stripped) or int(stripped) != expected_size:
            raise VendorImageError(
                ErrorCode.SIZE_MISMATCH,
                f"Content-Length {raw_val!r} does not match expected size {expected_size}",
                details={
                    "url": url,
                    "content_length": raw_val,
                    "expected_size": expected_size,
                },
            )


def _stream_response_to_blob(
    resp: http.client.HTTPResponse,
    expected_digest: str,
    expected_size: int,
    dest_path: Path,
    url: str,
) -> None:
    _validate_content_length_headers(resp, expected_size, url)
    hex_digest = expected_digest.split(":", 1)[1]
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    bytes_read = 0

    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=dest_path.parent,
        prefix=f".tmp-{hex_digest[:12]}-",
        delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
        try:
            while True:
                to_read = min(STREAM_CHUNK_SIZE, (expected_size - bytes_read) + 1)
                chunk = resp.read(to_read)
                if not chunk:
                    break
                if bytes_read + len(chunk) > expected_size:
                    raise VendorImageError(
                        ErrorCode.SIZE_MISMATCH,
                        f"stream exceeded expected blob size ({expected_size} bytes)",
                        details={"url": url, "expected_size": expected_size},
                    )
                handle.write(chunk)
                hasher.update(chunk)
                bytes_read += len(chunk)

            if bytes_read != expected_size:
                raise VendorImageError(
                    ErrorCode.SIZE_MISMATCH,
                    f"stream ended at {bytes_read} bytes, expected {expected_size}",
                    details={
                        "url": url,
                        "actual_size": bytes_read,
                        "expected_size": expected_size,
                    },
                )

            actual_digest = "sha256:" + hasher.hexdigest()
            if actual_digest != expected_digest:
                raise VendorImageError(
                    ErrorCode.DIGEST_MISMATCH,
                    f"downloaded blob digest {actual_digest} != expected {expected_digest}",
                    details={
                        "url": url,
                        "actual_digest": actual_digest,
                        "expected_digest": expected_digest,
                    },
                )
            handle.flush()
            handle.close()
            tmp_path.replace(dest_path)
        finally:
            tmp_path.unlink(missing_ok=True)


def _fetch_single_url_attempt(
    url: str,
    expected_digest: str,
    expected_size: int,
    dest_path: Path,
    url_policy: UrlPolicy,
    http_timeout: float,
) -> tuple[bool, str | None]:
    """Return (True, None) on success or (False, failure_kind) when non-fatal for URL fallback."""
    conn: http.client.HTTPConnection | None = None
    resp: http.client.HTTPResponse | None = None
    try:
        conn, resp, final_url = _open_following_redirects(url, url_policy, http_timeout)
        if resp.status == 200:
            _stream_response_to_blob(
                resp,
                expected_digest,
                expected_size,
                dest_path,
                final_url,
            )
            return True, None
        if resp.status in AUTH_HTTP_STATUSES:
            raise VendorImageError(
                ErrorCode.FOREIGN_URL_AUTH_DENIED,
                f"foreign layer URL returned HTTP {resp.status}: {final_url}",
                details={"url": final_url, "status": resp.status},
            )
        if resp.status in TRANSIENT_HTTP_STATUSES:
            return False, f"transient_http_{resp.status}"
    except ssl.SSLCertVerificationError as exc:
        raise VendorImageError(
            ErrorCode.REDIRECT_LIMIT_OR_UNSAFE,
            f"TLS certificate verification failed for {url}: {exc}",
            details={"url": url},
        ) from exc
    except http.client.IncompleteRead as exc:
        raise VendorImageError(
            ErrorCode.SIZE_MISMATCH,
            f"incomplete HTTP body while streaming {url}: {exc}",
            details={"url": url, "expected_size": expected_size},
        ) from exc
    except (TimeoutError, OSError, http.client.HTTPException) as exc:
        return False, f"transient_io:{exc}"
    finally:
        if resp is not None:
            with contextlib.suppress(OSError):
                resp.close()
        if conn is not None:
            with contextlib.suppress(OSError):
                conn.close()
    return False, f"not_found_http_{resp.status}"


def download_foreign_blob(
    urls: Sequence[str],
    expected_digest: str,
    expected_size: int,
    dest_path: Path,
    *,
    url_policy: UrlPolicy = DEFAULT_URL_POLICY,
    retries: int = 3,
    retry_backoff: float = 2.0,
    http_timeout: float = 300.0,
) -> None:
    """Download and verify a foreign layer blob from ordered candidate URLs."""
    validate_digest(expected_digest, context="foreign layer")
    if (
        isinstance(expected_size, bool)
        or not isinstance(expected_size, int)
        or expected_size < 0
        or expected_size > url_policy.max_blob_bytes
    ):
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"invalid expected blob size: {expected_size!r}",
            details={"digest": expected_digest, "size": expected_size},
        )
    if not urls or any(not isinstance(u, str) for u in urls):
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"foreign layer {expected_digest} missing valid candidate URLs",
            details={"digest": expected_digest},
        )

    # Validate every candidate URL upfront before initiating any connection.
    for candidate in urls:
        validate_fetch_url(candidate, url_policy)

    saw_transient = False
    last_reason = "no URLs succeeded"
    for candidate in urls:
        for attempt in range(retries + 1):
            ok, reason = _fetch_single_url_attempt(
                candidate,
                expected_digest,
                expected_size,
                dest_path,
                url_policy,
                http_timeout,
            )
            if ok:
                return
            last_reason = reason or "unknown"
            if reason.startswith("transient_"):
                saw_transient = True
                if attempt < retries:
                    time.sleep(retry_backoff * (2**attempt))
                    continue
            break

    if saw_transient:
        raise VendorImageError(
            ErrorCode.UPSTREAM_TRANSIENT_EXHAUSTED,
            f"failed to download foreign layer {expected_digest}: {last_reason}",
            details={
                "digest": expected_digest,
                "urls": list(urls),
                "reason": last_reason,
            },
        )
    raise VendorImageError(
        ErrorCode.UPSTREAM_NOT_FOUND,
        f"foreign layer {expected_digest} unavailable: {last_reason}",
        details={"digest": expected_digest, "urls": list(urls), "reason": last_reason},
    )


def _read_and_verify_blob(
    oci_dir: Path,
    digest: object,
    expected_size: object,
    *,
    verify_hash: bool = True,
    context: str = "blob",
) -> bytes:
    validated = validate_digest(digest, context=context)
    if (
        isinstance(expected_size, bool)
        or not isinstance(expected_size, int)
        or expected_size < 0
    ):
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"invalid descriptor size for {validated}",
            details={"digest": validated, "size": expected_size},
        )
    path = blob_path_for_digest(oci_dir, validated)
    if path.is_symlink() or not path.is_file():
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"missing or non-regular blob for {validated}",
            details={"digest": validated, "path": str(path)},
        )
    raw = path.read_bytes()
    if len(raw) != expected_size:
        raise VendorImageError(
            ErrorCode.SIZE_MISMATCH,
            f"blob {validated} size {len(raw)} != expected {expected_size}",
            details={
                "digest": validated,
                "actual_size": len(raw),
                "expected_size": expected_size,
            },
        )
    if verify_hash:
        actual = "sha256:" + hashlib.sha256(raw).hexdigest()
        if actual != validated:
            raise VendorImageError(
                ErrorCode.DIGEST_MISMATCH,
                f"blob {validated} sha256 mismatch: got {actual}",
                details={"digest": validated, "actual_digest": actual},
            )
    return raw


def _verify_existing_layer_file(
    path: Path,
    expected_digest: str,
    expected_size: int,
    *,
    verify_hash: bool,
) -> None:
    if path.is_symlink() or not path.is_file():
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"layer blob {expected_digest} is not a regular file",
            details={"digest": expected_digest, "path": str(path)},
        )
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise VendorImageError(
            ErrorCode.SIZE_MISMATCH,
            f"layer blob {expected_digest} size {actual_size} != expected {expected_size}",
            details={
                "digest": expected_digest,
                "actual_size": actual_size,
                "expected_size": expected_size,
            },
        )
    if verify_hash:
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(STREAM_CHUNK_SIZE):
                hasher.update(chunk)
        actual_digest = "sha256:" + hasher.hexdigest()
        if actual_digest != expected_digest:
            raise VendorImageError(
                ErrorCode.DIGEST_MISMATCH,
                f"layer blob {expected_digest} sha256 mismatch: got {actual_digest}",
                details={"digest": expected_digest, "actual_digest": actual_digest},
            )


def _parse_json_bytes(raw: bytes, context: str) -> dict[str, Any]:
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"invalid JSON in {context}: {exc}",
        ) from exc
    if not isinstance(doc, dict):
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"{context} must be a JSON object",
        )
    return doc


def _normalize_platform_dict(plat: object) -> str | None:
    if plat is None:
        return None
    if not isinstance(plat, dict):
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            "platform metadata must be a JSON object",
        )
    os_name = plat.get("os")
    arch = plat.get("architecture")
    variant = plat.get("variant", "")
    if (
        not isinstance(os_name, str)
        or not os_name
        or not isinstance(arch, str)
        or not arch
        or not isinstance(variant, str)
    ):
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            "platform object missing valid os/architecture fields",
            details={"platform": plat},
        )
    raw = f"{os_name}/{arch}" + (f"/{variant}" if variant else "")
    return canonicalize_platform(raw)


def _is_attestation_descriptor(desc: dict[str, Any]) -> bool:
    annotations = desc.get("annotations")
    if (
        isinstance(annotations, dict)
        and annotations.get("vnd.docker.reference.type") == "attestation-manifest"
    ):
        return True
    plat = desc.get("platform")
    return isinstance(plat, dict) and plat.get("os") == "unknown"


@dataclass(frozen=True)
class _ResolvedManifest:
    descriptor: dict[str, Any]
    manifest_digest: str
    manifest: dict[str, Any]
    config_digest: str
    config: dict[str, Any]


def _walk_layout_manifests(
    oci_dir: Path,
    manifests_list: list[Any],
    target_platform: str,
    *,
    depth: int,
    ancestors: set[str],
    state: dict[str, Any],
) -> _ResolvedManifest | None:
    if depth > MAX_INDEX_DEPTH:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"OCI index nesting exceeded max depth {MAX_INDEX_DEPTH}",
        )
    for desc in manifests_list:
        if not isinstance(desc, dict):
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                "OCI index descriptor must be a JSON object",
            )
        if _is_attestation_descriptor(desc):
            continue

        digest = validate_digest(desc.get("digest"), context="index descriptor")
        media_type = desc.get("mediaType")
        if not isinstance(media_type, str) or not media_type:
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"index descriptor {digest} missing mediaType",
                details={"digest": digest},
            )
        desc_plat = _normalize_platform_dict(desc.get("platform"))
        if desc_plat is not None and desc_plat != target_platform:
            state["saw_other_platform"] = True
            continue

        if digest in ancestors:
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"cycle detected in OCI index at {digest}",
                details={"digest": digest},
            )

        raw_blob = _read_and_verify_blob(
            oci_dir,
            digest,
            desc.get("size"),
            context=f"descriptor {digest}",
        )
        doc = _parse_json_bytes(raw_blob, f"descriptor {digest}")
        if media_type in INDEX_MEDIA_TYPES:
            nested = doc.get("manifests")
            if not isinstance(nested, list) or not nested:
                raise VendorImageError(
                    ErrorCode.MALFORMED_OCI_LAYOUT,
                    f"nested index {digest} has invalid manifests list",
                )
            found = _walk_layout_manifests(
                oci_dir,
                nested,
                target_platform,
                depth=depth + 1,
                ancestors={*ancestors, digest},
                state=state,
            )
            if found is not None:
                return found
            continue

        if media_type not in MANIFEST_MEDIA_TYPES:
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"unsupported OCI descriptor mediaType {media_type!r}",
                details={"digest": digest, "media_type": media_type},
            )

        cfg_desc = doc.get("config")
        layers = doc.get("layers")
        if not isinstance(cfg_desc, dict) or not isinstance(layers, list) or not layers:
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"manifest {digest} missing valid config or non-empty layers",
                details={"digest": digest},
            )
        cfg_digest = validate_digest(cfg_desc.get("digest"), context="manifest config")
        cfg_raw = _read_and_verify_blob(
            oci_dir,
            cfg_digest,
            cfg_desc.get("size"),
            context=f"config {cfg_digest}",
        )
        cfg = _parse_json_bytes(cfg_raw, f"config {cfg_digest}")
        cfg_plat = _normalize_platform_dict(
            {
                "os": cfg.get("os"),
                "architecture": cfg.get("architecture"),
                "variant": cfg.get("variant", ""),
            },
        )
        if desc_plat is not None and desc_plat != cfg_plat:
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"descriptor platform {desc_plat} disagrees with config platform {cfg_plat}",
                details={"descriptor_platform": desc_plat, "config_platform": cfg_plat},
            )
        if cfg_plat != target_platform:
            state["saw_other_platform"] = True
            continue
        return _ResolvedManifest(
            descriptor=desc,
            manifest_digest=digest,
            manifest=doc,
            config_digest=cfg_digest,
            config=cfg,
        )
    return None


def resolve_layout_manifest(oci_dir: Path, target_platform: str) -> _ResolvedManifest:
    """Validate an OCI layout directory and resolve the single target-platform manifest."""
    layout_path = oci_dir / "oci-layout"
    index_path = oci_dir / "index.json"
    if not layout_path.is_file() or not index_path.is_file():
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"missing oci-layout or index.json in {oci_dir}",
            details={"oci_dir": str(oci_dir)},
        )
    layout_doc = _parse_json_bytes(layout_path.read_bytes(), "oci-layout")
    if layout_doc.get("imageLayoutVersion") != "1.0.0":
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"unsupported imageLayoutVersion: {layout_doc.get('imageLayoutVersion')!r}",
        )
    index_doc = _parse_json_bytes(index_path.read_bytes(), "index.json")
    manifests_list = index_doc.get("manifests")
    if (
        index_doc.get("schemaVersion") != 2
        or not isinstance(manifests_list, list)
        or not manifests_list
    ):
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            "index.json must have schemaVersion 2 and a non-empty manifests list",
        )
    state: dict[str, Any] = {"saw_other_platform": False}
    resolved = _walk_layout_manifests(
        oci_dir,
        manifests_list,
        target_platform,
        depth=0,
        ancestors=set(),
        state=state,
    )
    if resolved is None:
        if state["saw_other_platform"]:
            raise VendorImageError(
                ErrorCode.PLATFORM_NOT_FOUND,
                f"no manifest matching platform {target_platform} in OCI layout",
                details={"platform": target_platform},
            )
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"no usable image manifests found in {oci_dir}",
            details={"oci_dir": str(oci_dir)},
        )
    return resolved


def _rewrite_single_manifest_layout(
    oci_dir: Path,
    *,
    manifest: dict[str, Any],
    manifest_media_type: str,
    config: dict[str, Any],
    config_digest: str,
    keep_extra_hexes: set[str] | None = None,
) -> tuple[str, int]:
    manifest_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode(
        "utf-8",
    )
    manifest_digest = "sha256:" + hashlib.sha256(manifest_bytes).hexdigest()
    manifest_hex = manifest_digest.split(":", 1)[1]
    write_bytes_atomic(oci_dir / "blobs" / "sha256" / manifest_hex, manifest_bytes)
    write_bytes_atomic(oci_dir / "oci-layout", b'{"imageLayoutVersion":"1.0.0"}\n')

    plat_obj: dict[str, str] = {
        "architecture": str(config["architecture"]),
        "os": str(config["os"]),
    }
    if isinstance(config.get("variant"), str) and config["variant"]:
        plat_obj["variant"] = config["variant"]

    index_obj = {
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {
                "annotations": {"org.opencontainers.image.ref.name": "latest"},
                "digest": manifest_digest,
                "mediaType": manifest_media_type,
                "platform": plat_obj,
                "size": len(manifest_bytes),
            },
        ],
        "schemaVersion": 2,
    }
    write_json(oci_dir / "index.json", index_obj)

    keep_hexes = {
        manifest_hex,
        config_digest.split(":", 1)[1],
        *(str(layer["digest"]).split(":", 1)[1] for layer in manifest["layers"]),
    }
    if keep_extra_hexes:
        keep_hexes |= keep_extra_hexes

    blobs_dir = oci_dir / "blobs" / "sha256"
    if blobs_dir.is_dir():
        for entry in blobs_dir.iterdir():
            if entry.name not in keep_hexes and (entry.is_file() or entry.is_symlink()):
                entry.unlink(missing_ok=True)

    return manifest_digest, len(manifest_bytes)


def _run_crane_with_retries(
    cmd: list[str],
    *,
    action: str,
    timeout: float,
    retries: int,
    retry_backoff: float,
    anonymous: bool,
    binary: bool = False,
    before_attempt: Callable[[], None] | None = None,
    default_error_code: ErrorCode = ErrorCode.UPSTREAM_NOT_FOUND,
    force_non_auth_code: ErrorCode | None = None,
    details: dict[str, Any] | None = None,
) -> str | bytes:
    """Run a crane command with bounded exponential retries and error classification."""
    crane_bin = cmd[0]
    err_details = dict(details or {})
    for attempt in range(retries + 1):
        if before_attempt is not None:
            before_attempt()
        ctx_cm = (
            anonymous_docker_config() if anonymous else contextlib.nullcontext(None)
        )
        with ctx_cm as env:
            try:
                return run_command(cmd, timeout=timeout, env=env, binary=binary)
            except subprocess.TimeoutExpired as exc:
                code, retryable = classify_crane_error("", timed_out=True)
                if retryable and attempt < retries:
                    time.sleep(retry_backoff * (2**attempt))
                    continue
                raise VendorImageError(
                    force_non_auth_code or code,
                    f"{action} timed out after {timeout}s",
                    details=err_details,
                ) from exc
            except subprocess.CalledProcessError as exc:
                stderr_text = _decode_output(exc.stderr)
                code, retryable = classify_crane_error(
                    stderr_text,
                    default_code=default_error_code,
                )
                if code is ErrorCode.REGISTRY_AUTH_DENIED:
                    raise VendorImageError(
                        code,
                        f"{action} auth denied: {stderr_text.strip() or f'exit {exc.returncode}'}",
                        details={**err_details, "returncode": exc.returncode},
                    ) from exc
                if retryable and attempt < retries:
                    time.sleep(retry_backoff * (2**attempt))
                    continue
                final_code = (
                    force_non_auth_code if force_non_auth_code is not None else code
                )
                raise VendorImageError(
                    final_code,
                    f"{action} failed: {stderr_text.strip() or f'exit {exc.returncode}'}",
                    details={**err_details, "returncode": exc.returncode},
                ) from exc
            except OSError as exc:
                raise VendorImageError(
                    force_non_auth_code or default_error_code,
                    f"failed to invoke crane binary {crane_bin!r}: {exc}",
                    details={**err_details, "crane_bin": crane_bin},
                ) from exc
    raise VendorImageError(
        force_non_auth_code or ErrorCode.UPSTREAM_TRANSIENT_EXHAUSTED,
        f"{action} failed after {retries + 1} attempts",
        details=err_details,
    )


def _pull_with_crane(
    *,
    crane_bin: str,
    image: str,
    platform: str,
    oci_dir: Path,
    retries: int,
    retry_backoff: float,
    timeout: float,
) -> None:
    def _reset_dir() -> None:
        shutil.rmtree(oci_dir, ignore_errors=True)
        oci_dir.mkdir(parents=True, exist_ok=True)

    _run_crane_with_retries(
        [
            crane_bin,
            "pull",
            "--format=oci",
            "--allow-nondistributable-artifacts",
            "--platform",
            platform,
            image,
            str(oci_dir),
        ],
        action="crane pull",
        timeout=timeout,
        retries=retries,
        retry_backoff=retry_backoff,
        anonymous=True,
        before_attempt=_reset_dir,
        default_error_code=ErrorCode.UPSTREAM_NOT_FOUND,
        details={"image": image, "platform": platform},
    )


def materialize(
    *,
    image: str,
    platform: str,
    oci_dir: Path,
    context_name: str | None = None,
    crane_bin: str = "crane",
    retries: int = 3,
    retry_backoff: float = 2.0,
    timeout: float = 1800.0,
    http_timeout: float = 300.0,
    url_policy: UrlPolicy = DEFAULT_URL_POLICY,
) -> dict[str, Any]:
    """Pull an upstream image anonymously, materialize foreign layers, and output OCI layout."""
    validated_image = validate_image_ref(image)
    canonical_platform = validate_platform(platform)
    ctx_name = (
        validated_image if context_name is None else validate_context_name(context_name)
    )
    _validate_non_negative_int(retries, "retries")
    _validate_non_negative_finite(retry_backoff, "retry_backoff")
    _validate_positive_finite(timeout, "timeout")
    _validate_positive_finite(http_timeout, "http_timeout")

    if oci_dir.resolve() == Path("/") or (oci_dir.exists() and not oci_dir.is_dir()):
        raise VendorImageError(
            ErrorCode.INVALID_CLI_ARGS,
            f"invalid --oci-dir path: {oci_dir}",
            details={"oci_dir": str(oci_dir)},
        )

    _pull_with_crane(
        crane_bin=crane_bin,
        image=validated_image,
        platform=canonical_platform,
        oci_dir=oci_dir,
        retries=retries,
        retry_backoff=retry_backoff,
        timeout=timeout,
    )

    resolved = resolve_layout_manifest(oci_dir, canonical_platform)
    manifest = copy.deepcopy(resolved.manifest)
    layers = manifest["layers"]
    fetched_foreign_blobs = 0
    rewritten_layers = 0

    for layer in layers:
        if not isinstance(layer, dict):
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                "manifest layer entry must be a JSON object",
            )
        digest = validate_digest(layer.get("digest"), context="layer descriptor")
        size = layer.get("size")
        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
            or size > url_policy.max_blob_bytes
        ):
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"invalid layer size for {digest}: {size!r}",
                details={"digest": digest, "size": size},
            )
        orig_mt = layer.get("mediaType")
        if not isinstance(orig_mt, str) or not orig_mt:
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"layer {digest} missing mediaType",
                details={"digest": digest},
            )
        urls = layer.get("urls")
        if urls is not None and (
            not isinstance(urls, list) or any(not isinstance(u, str) for u in urls)
        ):
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"layer {digest} has malformed urls field",
                details={"digest": digest},
            )

        is_foreign = (
            ".foreign." in orig_mt.lower()
            or ".nondistributable." in orig_mt.lower()
            or bool(urls)
        )
        blob_path = blob_path_for_digest(oci_dir, digest)
        if blob_path.exists() or blob_path.is_symlink():
            _verify_existing_layer_file(
                blob_path,
                digest,
                size,
                verify_hash=is_foreign,
            )
        elif urls:
            download_foreign_blob(
                urls,
                digest,
                size,
                blob_path,
                url_policy=url_policy,
                retries=retries,
                retry_backoff=retry_backoff,
                http_timeout=http_timeout,
            )
            fetched_foreign_blobs += 1
        else:
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"missing blob {digest} with no candidate URLs",
                details={"digest": digest},
            )

        new_mt = FOREIGN_LAYER_MEDIATYPE_MAP.get(orig_mt, orig_mt)
        if ".foreign." in new_mt.lower() or ".nondistributable." in new_mt.lower():
            raise VendorImageError(
                ErrorCode.UNMAPPED_FOREIGN_MEDIATYPE,
                f"unmapped foreign/nondistributable layer mediaType: {new_mt}",
                details={"digest": digest, "media_type": new_mt},
            )
        had_urls = "urls" in layer
        layer.pop("urls", None)
        if new_mt != orig_mt:
            layer["mediaType"] = new_mt
        if new_mt != orig_mt or had_urls:
            rewritten_layers += 1

    manifest_mt = manifest.get("mediaType")
    if not isinstance(manifest_mt, str) or manifest_mt not in MANIFEST_MEDIA_TYPES:
        manifest_mt = str(resolved.descriptor["mediaType"])
        manifest["mediaType"] = manifest_mt

    manifest_digest, _ = _rewrite_single_manifest_layout(
        oci_dir,
        manifest=manifest,
        manifest_media_type=manifest_mt,
        config=resolved.config,
        config_digest=resolved.config_digest,
    )
    abs_oci_dir = str(oci_dir.resolve())
    return {
        "build_context": f"{ctx_name}=oci-layout://{abs_oci_dir}@{manifest_digest}",
        "command": "materialize",
        "context_name": ctx_name,
        "fetched_foreign_blobs": fetched_foreign_blobs,
        "image": validated_image,
        "layer_count": len(layers),
        "manifest_digest": manifest_digest,
        "oci_dir": abs_oci_dir,
        "platform": canonical_platform,
        "rewritten_layers": rewritten_layers,
        "schema_version": 1,
    }


def _safe_relative_tar_parts(raw_name: str, *, allow_root: bool = False) -> list[str]:
    if (
        not raw_name
        or "\x00" in raw_name
        or "\\" in raw_name
        or raw_name.startswith("/")
    ):
        raise VendorImageError(
            ErrorCode.UNSAFE_ARCHIVE_ENTRY,
            f"unsafe tar entry path: {raw_name!r}",
            details={"entry": raw_name},
        )
    parts = [p for p in raw_name.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise VendorImageError(
            ErrorCode.UNSAFE_ARCHIVE_ENTRY,
            f"tar entry contains path traversal: {raw_name!r}",
            details={"entry": raw_name},
        )
    if not parts and not allow_root:
        raise VendorImageError(
            ErrorCode.UNSAFE_ARCHIVE_ENTRY,
            f"empty tar entry path: {raw_name!r}",
            details={"entry": raw_name},
        )
    return parts


def _extract_tar_member(
    tf: tarfile.TarFile,
    member: tarfile.TarInfo,
    dest_root: Path,
    blobs_root: Path,
) -> None:
    if (
        member.issym()
        or member.isfifo()
        or member.ischr()
        or member.isblk()
        or member.isdev()
    ):
        raise VendorImageError(
            ErrorCode.UNSAFE_ARCHIVE_ENTRY,
            f"disallowed special tar entry {member.name!r}",
            details={"entry": member.name},
        )
    if not (member.isdir() or member.isreg() or member.islnk()):
        raise VendorImageError(
            ErrorCode.UNSAFE_ARCHIVE_ENTRY,
            f"unsupported tar entry type for {member.name!r}",
            details={"entry": member.name},
        )

    parts = _safe_relative_tar_parts(member.name, allow_root=member.isdir())
    if not parts:
        return
    target = dest_root.joinpath(*parts).resolve()
    try:
        target.relative_to(dest_root)
    except ValueError as exc:
        raise VendorImageError(
            ErrorCode.UNSAFE_ARCHIVE_ENTRY,
            f"tar entry escapes extraction directory: {member.name!r}",
            details={"entry": member.name},
        ) from exc

    if member.isdir():
        target.mkdir(parents=True, exist_ok=True)
        return

    if member.islnk():
        link_parts = _safe_relative_tar_parts(member.linkname, allow_root=False)
        link_target = dest_root.joinpath(*link_parts).resolve()
        try:
            link_target.relative_to(blobs_root)
        except ValueError as exc:
            raise VendorImageError(
                ErrorCode.UNSAFE_ARCHIVE_ENTRY,
                f"hardlink target outside blobs/sha256: {member.linkname!r}",
                details={"entry": member.name, "linkname": member.linkname},
            ) from exc
        if link_target == blobs_root or not link_target.is_file():
            raise VendorImageError(
                ErrorCode.UNSAFE_ARCHIVE_ENTRY,
                f"invalid hardlink target for {member.name!r}: {member.linkname!r}",
                details={"entry": member.name, "linkname": member.linkname},
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(link_target, target)
        return

    if member.size < 0:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"negative tar member size for {member.name!r}",
        )
    src_stream = tf.extractfile(member)
    if src_stream is None:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"unable to read tar member {member.name!r}",
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with src_stream, target.open("wb") as out_file:
        while chunk := src_stream.read(STREAM_CHUNK_SIZE):
            out_file.write(chunk)
            written += len(chunk)
    if written != member.size:
        raise VendorImageError(
            ErrorCode.SIZE_MISMATCH,
            f"tar member {member.name!r} truncated ({written} != {member.size})",
            details={"entry": member.name},
        )


def extract_oci_tar_safely(tar_path: Path, dest_dir: Path) -> None:
    """Safely extract an OCI archive on Python 3.10+ without tarfile.extractall."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    blobs_root = (dest_root / "blobs" / "sha256").resolve()

    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for member in tf.getmembers():
                _extract_tar_member(tf, member, dest_root, blobs_root)
    except VendorImageError:
        raise
    except (tarfile.TarError, OSError) as exc:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"failed to extract OCI archive {tar_path}: {exc}",
            details={"src_oci": str(tar_path)},
        ) from exc


def build_squashed_oci_config(
    src_config: dict[str, Any],
    flat_config: dict[str, Any],
) -> dict[str, Any]:
    """Preserve exact OCI runtime config fields onto the single-layer squashed rootfs."""
    flat_rootfs = flat_config.get("rootfs")
    if (
        not isinstance(flat_rootfs, dict)
        or not isinstance(flat_rootfs.get("diff_ids"), list)
        or len(flat_rootfs["diff_ids"]) != 1
    ):
        raise VendorImageError(
            ErrorCode.BUILDX_FLATTEN_FAILED,
            "flattened OCI config must contain exactly 1 rootfs diff_id",
        )
    diff_id = validate_digest(
        flat_rootfs["diff_ids"][0],
        code=ErrorCode.BUILDX_FLATTEN_FAILED,
        context="flattened diff_id",
    )

    src_rt = src_config.get("config")
    if src_rt is None:
        src_rt = {}
    if not isinstance(src_rt, dict):
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            "source OCI config.config must be an object",
        )

    rt: dict[str, Any] = {}
    if isinstance(src_rt.get("Env"), list) and src_rt["Env"]:
        if any(not isinstance(item, str) for item in src_rt["Env"]):
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                "source OCI config.Env must contain strings only",
            )
        rt["Env"] = list(src_rt["Env"])

    if isinstance(src_rt.get("Labels"), dict):
        filtered_labels = {
            k: v
            for k, v in src_rt["Labels"].items()
            if isinstance(k, str)
            and isinstance(v, str)
            and k not in STRIPPED_LABEL_KEYS
            and not k.startswith(STRIPPED_LABEL_PREFIXES)
        }
        if filtered_labels:
            rt["Labels"] = filtered_labels

    for scalar_key in ("User", "WorkingDir", "StopSignal"):
        val = src_rt.get(scalar_key)
        if isinstance(val, str) and val:
            rt[scalar_key] = val

    for map_key in ("ExposedPorts", "Volumes"):
        val = src_rt.get(map_key)
        if isinstance(val, dict) and val:
            rt[map_key] = {k: {} for k in val if isinstance(k, str)}

    for list_key in ("Entrypoint", "Cmd"):
        val = src_rt.get(list_key)
        if isinstance(val, list) and val:
            if any(not isinstance(item, str) for item in val):
                raise VendorImageError(
                    ErrorCode.MALFORMED_OCI_LAYOUT,
                    f"source OCI config.{list_key} must contain strings only",
                )
            rt[list_key] = list(val)

    healthcheck = src_rt.get("Healthcheck")
    if isinstance(healthcheck, dict) and healthcheck:
        rt["Healthcheck"] = copy.deepcopy(healthcheck)

    new_cfg: dict[str, Any] = {
        "architecture": src_config["architecture"],
        "os": src_config["os"],
        "config": rt,
        "rootfs": {"type": "layers", "diff_ids": [diff_id]},
    }
    if isinstance(src_config.get("variant"), str) and src_config["variant"]:
        new_cfg["variant"] = src_config["variant"]

    created = flat_config.get("created") or src_config.get("created")
    history_entry: dict[str, Any] = {
        "created_by": "gpustack-runner squash-oci",
        "comment": "squashed thin vendor image",
    }
    if isinstance(created, str) and created:
        new_cfg["created"] = created
        history_entry["created"] = created
    new_cfg["history"] = [history_entry]
    return new_cfg


def _run_buildx_flatten(
    *,
    docker_bin: str,
    platform: str,
    src_oci_dir: Path,
    src_manifest_digest: str,
    build_ctx_dir: Path,
    flat_oci_dir: Path,
    build_timeout: float,
) -> None:
    build_ctx_dir.mkdir(parents=True, exist_ok=True)
    dockerfile_path = build_ctx_dir / "Dockerfile"
    dockerfile_path.write_text(
        "# syntax=docker/dockerfile:1\nFROM scratch\nCOPY --from=src / /\n",
        encoding="utf-8",
    )
    cmd = [
        docker_bin,
        "buildx",
        "build",
        "--platform",
        platform,
        "--build-context",
        f"src=oci-layout://{src_oci_dir.resolve()}@{src_manifest_digest}",
        "--file",
        str(dockerfile_path),
        "--provenance=false",
        "--sbom=false",
        "--output",
        f"type=oci,tar=false,dest={flat_oci_dir}",
        str(build_ctx_dir),
    ]
    try:
        run_command(cmd, timeout=build_timeout)
    except subprocess.TimeoutExpired as exc:
        raise VendorImageError(
            ErrorCode.BUILDX_FLATTEN_FAILED,
            f"docker buildx flatten timed out after {build_timeout}s",
            details={"platform": platform},
        ) from exc
    except subprocess.CalledProcessError as exc:
        stderr_text = _decode_output(exc.stderr)
        raise VendorImageError(
            ErrorCode.BUILDX_FLATTEN_FAILED,
            f"docker buildx flatten failed: {stderr_text.strip() or f'exit {exc.returncode}'}",
            details={"platform": platform, "returncode": exc.returncode},
        ) from exc
    except OSError as exc:
        raise VendorImageError(
            ErrorCode.BUILDX_FLATTEN_FAILED,
            f"failed to invoke docker binary {docker_bin!r}: {exc}",
            details={"docker_bin": docker_bin},
        ) from exc


def _extract_repo_from_tag(tag: str) -> str:
    base = tag.rsplit("@", 1)[0]
    if ":" in base.rsplit("/", 1)[-1]:
        return base.rsplit(":", 1)[0]
    return base


def _push_oci_with_crane(
    *,
    crane_bin: str,
    flat_oci_dir: Path,
    dst_tag: str,
    refs_file: Path,
    retries: int,
    retry_backoff: float,
    push_timeout: float,
) -> str:
    raw_out = _run_crane_with_retries(
        [
            crane_bin,
            "push",
            "--image-refs",
            str(refs_file),
            str(flat_oci_dir),
            dst_tag,
        ],
        action="crane push",
        timeout=push_timeout,
        retries=retries,
        retry_backoff=retry_backoff,
        anonymous=False,
        before_attempt=lambda: refs_file.unlink(missing_ok=True),
        default_error_code=ErrorCode.PUSH_FAILED,
        force_non_auth_code=ErrorCode.PUSH_FAILED,
        details={"tag": dst_tag},
    )
    stdout_text = raw_out if isinstance(raw_out, str) else _decode_output(raw_out)

    ref_text = (
        refs_file.read_text(encoding="utf-8").strip() if refs_file.is_file() else ""
    )
    if not ref_text:
        ref_text = stdout_text.strip()
    match = re.search(r"@(sha256:[0-9a-f]{64})\b", ref_text)
    if not match:
        raise VendorImageError(
            ErrorCode.PUSH_FAILED,
            f"crane push did not emit a valid @sha256 digest: {ref_text!r}",
            details={"tag": dst_tag},
        )
    return match.group(1)


def squash_oci(
    *,
    src_oci: Path,
    platform: str,
    tag: str,
    work_dir: Path | None = None,
    docker_bin: str = "docker",
    crane_bin: str = "crane",
    retries: int = 3,
    retry_backoff: float = 2.0,
    build_timeout: float = 1800.0,
    push_timeout: float = 1800.0,
) -> dict[str, Any]:
    """Flatten an OCI layout or tar archive to 1 layer, preserve OCI config, and push."""
    canonical_platform = validate_platform(platform)
    validated_tag = validate_image_ref(tag)
    _validate_non_negative_int(retries, "retries")
    _validate_non_negative_finite(retry_backoff, "retry_backoff")
    _validate_positive_finite(build_timeout, "build_timeout")
    _validate_positive_finite(push_timeout, "push_timeout")

    if not src_oci.exists():
        raise VendorImageError(
            ErrorCode.MISSING_SOURCE_PATH,
            f"source OCI path does not exist: {src_oci}",
            details={"src_oci": str(src_oci)},
        )

    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
    parent_dir = str(work_dir) if work_dir is not None else None

    with tempfile.TemporaryDirectory(
        dir=parent_dir,
        prefix="vendor-squash-",
    ) as tmp_root:
        tmp_path = Path(tmp_root)
        if src_oci.is_dir():
            src_oci_dir = src_oci
        elif src_oci.is_file():
            src_oci_dir = tmp_path / "src-oci"
            extract_oci_tar_safely(src_oci, src_oci_dir)
        else:
            raise VendorImageError(
                ErrorCode.MISSING_SOURCE_PATH,
                f"source OCI path is neither a directory nor a file: {src_oci}",
                details={"src_oci": str(src_oci)},
            )

        src_resolved = resolve_layout_manifest(src_oci_dir, canonical_platform)
        source_layers = len(src_resolved.manifest["layers"])

        flat_oci_dir = tmp_path / "flat-oci"
        _run_buildx_flatten(
            docker_bin=docker_bin,
            platform=canonical_platform,
            src_oci_dir=src_oci_dir,
            src_manifest_digest=src_resolved.manifest_digest,
            build_ctx_dir=tmp_path / "build-ctx",
            flat_oci_dir=flat_oci_dir,
            build_timeout=build_timeout,
        )

        flat_resolved = resolve_layout_manifest(flat_oci_dir, canonical_platform)
        flat_manifest = copy.deepcopy(flat_resolved.manifest)
        flat_layers = flat_manifest["layers"]
        if len(flat_layers) != 1:
            raise VendorImageError(
                ErrorCode.BUILDX_FLATTEN_FAILED,
                f"expected exactly 1 flattened layer, got {len(flat_layers)}",
                details={"layer_count": len(flat_layers)},
            )
        flat_layer = flat_layers[0]
        layer_mt = str(flat_layer.get("mediaType", ""))
        if ".foreign." in layer_mt.lower() or ".nondistributable." in layer_mt.lower():
            raise VendorImageError(
                ErrorCode.MANIFEST_FOREIGN_MEDIATYPE,
                f"flattened layer retained foreign mediaType: {layer_mt}",
                details={"media_type": layer_mt},
            )
        if flat_layer.get("urls"):
            raise VendorImageError(
                ErrorCode.MANIFEST_EXTERNAL_URLS,
                "flattened layer retained external urls",
                details={"urls": flat_layer.get("urls")},
            )
        layer_digest = validate_digest(
            flat_layer.get("digest"),
            context="flattened layer",
        )

        new_config = build_squashed_oci_config(
            src_resolved.config,
            flat_resolved.config,
        )
        new_cfg_bytes = json.dumps(
            new_config,
            separators=(",", ":"),
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        new_cfg_digest = "sha256:" + hashlib.sha256(new_cfg_bytes).hexdigest()
        new_cfg_hex = new_cfg_digest.split(":", 1)[1]
        write_bytes_atomic(
            flat_oci_dir / "blobs" / "sha256" / new_cfg_hex,
            new_cfg_bytes,
        )

        flat_manifest["config"]["digest"] = new_cfg_digest
        flat_manifest["config"]["size"] = len(new_cfg_bytes)
        manifest_mt = flat_manifest.get("mediaType")
        if not isinstance(manifest_mt, str) or manifest_mt not in MANIFEST_MEDIA_TYPES:
            manifest_mt = str(flat_resolved.descriptor["mediaType"])
            flat_manifest["mediaType"] = manifest_mt

        new_manifest_digest, _ = _rewrite_single_manifest_layout(
            flat_oci_dir,
            manifest=flat_manifest,
            manifest_media_type=manifest_mt,
            config=new_config,
            config_digest=new_cfg_digest,
        )

        pushed_digest = _push_oci_with_crane(
            crane_bin=crane_bin,
            flat_oci_dir=flat_oci_dir,
            dst_tag=validated_tag,
            refs_file=tmp_path / "pushed-refs.txt",
            retries=retries,
            retry_backoff=retry_backoff,
            push_timeout=push_timeout,
        )
        if pushed_digest != new_manifest_digest:
            raise VendorImageError(
                ErrorCode.PUSHED_DIGEST_MISMATCH,
                f"pushed digest {pushed_digest} != local squashed manifest digest {new_manifest_digest}",
                details={
                    "pushed_digest": pushed_digest,
                    "expected_digest": new_manifest_digest,
                },
            )

    repo = _extract_repo_from_tag(validated_tag)
    return {
        "command": "squash-oci",
        "config_digest": new_cfg_digest,
        "digest": new_manifest_digest,
        "image_ref": f"{repo}@{new_manifest_digest}",
        "layer_digest": layer_digest,
        "platform": canonical_platform,
        "schema_version": 1,
        "source_layers": source_layers,
        "tag": validated_tag,
    }


def _fetch_remote_manifest_bytes(
    *,
    crane_bin: str,
    ref: str,
    timeout: float,
    retries: int,
    retry_backoff: float,
    anonymous: bool,
) -> bytes:
    raw = _run_crane_with_retries(
        [crane_bin, "manifest", ref],
        action="crane manifest",
        timeout=timeout,
        retries=retries,
        retry_backoff=retry_backoff,
        anonymous=anonymous,
        binary=True,
        default_error_code=ErrorCode.UPSTREAM_NOT_FOUND,
        details={"ref": ref},
    )
    if not isinstance(raw, bytes):
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            "crane manifest returned non-bytes payload",
            details={"ref": ref},
        )
    return raw


def _check_descriptor_foreign_and_urls(
    desc: dict[str, Any],
    *,
    manifest_digest: str,
    layer_index: int | None = None,
) -> None:
    digest = validate_digest(desc.get("digest"), context="manifest descriptor")
    size = desc.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"descriptor {digest} has invalid size {size!r}",
            details={"manifest_digest": manifest_digest, "digest": digest},
        )
    media_type = desc.get("mediaType")
    if not isinstance(media_type, str) or not media_type:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"descriptor {digest} missing mediaType",
            details={"manifest_digest": manifest_digest, "digest": digest},
        )
    if ".foreign." in media_type.lower() or ".nondistributable." in media_type.lower():
        details: dict[str, Any] = {
            "manifest_digest": manifest_digest,
            "layer_digest": digest,
            "media_type": media_type,
        }
        if layer_index is not None:
            details["layer_index"] = layer_index
        raise VendorImageError(
            ErrorCode.MANIFEST_FOREIGN_MEDIATYPE,
            f"remote manifest contains foreign/nondistributable mediaType {media_type}",
            details=details,
        )
    if "urls" in desc and desc["urls"] is not None:
        urls = desc["urls"]
        if not isinstance(urls, list) or any(not isinstance(u, str) for u in urls):
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"descriptor {digest} has malformed urls field",
                details={"manifest_digest": manifest_digest, "digest": digest},
            )
        if len(urls) > 0:
            url_details: dict[str, Any] = {
                "manifest_digest": manifest_digest,
                "layer_digest": digest,
                "media_type": media_type,
                "urls": list(urls),
            }
            if layer_index is not None:
                url_details["layer_index"] = layer_index
            raise VendorImageError(
                ErrorCode.MANIFEST_EXTERNAL_URLS,
                f"remote manifest layer {digest} carries external urls",
                details=url_details,
            )


def _walk_remote_manifest_tree(
    *,
    repository: str,
    current_digest: str,
    depth: int,
    ancestors: set[str],
    visited: set[str],
    checked: list[dict[str, Any]],
    expected_layers: int | None,
    crane_bin: str,
    timeout: float,
    retries: int,
    retry_backoff: float,
    anonymous: bool,
) -> None:
    if depth > MAX_INDEX_DEPTH:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"manifest index nesting exceeded max depth {MAX_INDEX_DEPTH}",
            details={"digest": current_digest},
        )
    if current_digest in ancestors:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"cycle detected in remote manifest index at {current_digest}",
            details={"digest": current_digest},
        )
    if current_digest in visited:
        return

    raw = _fetch_remote_manifest_bytes(
        crane_bin=crane_bin,
        ref=f"{repository}@{current_digest}",
        timeout=timeout,
        retries=retries,
        retry_backoff=retry_backoff,
        anonymous=anonymous,
    )
    actual_digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    if actual_digest != current_digest:
        raise VendorImageError(
            ErrorCode.DIGEST_MISMATCH,
            f"remote manifest digest {actual_digest} != requested {current_digest}",
            details={"expected_digest": current_digest, "actual_digest": actual_digest},
        )

    doc = _parse_json_bytes(raw, f"remote manifest {current_digest}")
    if doc.get("schemaVersion") != 2:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"remote manifest {current_digest} has unsupported schemaVersion {doc.get('schemaVersion')!r}",
            details={"digest": current_digest},
        )

    media_type = doc.get("mediaType")
    is_index = media_type in INDEX_MEDIA_TYPES or (
        media_type is None and "manifests" in doc and "layers" not in doc
    )
    is_manifest = media_type in MANIFEST_MEDIA_TYPES or (
        media_type is None and "layers" in doc and "manifests" not in doc
    )

    if is_index:
        manifests_list = doc.get("manifests")
        if not isinstance(manifests_list, list) or not manifests_list:
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"remote index {current_digest} missing non-empty manifests list",
                details={"digest": current_digest},
            )
        next_ancestors = {*ancestors, current_digest}
        for child in manifests_list:
            if not isinstance(child, dict):
                raise VendorImageError(
                    ErrorCode.MALFORMED_OCI_LAYOUT,
                    f"remote index {current_digest} contains non-object descriptor",
                )
            _check_descriptor_foreign_and_urls(child, manifest_digest=current_digest)
            _walk_remote_manifest_tree(
                repository=repository,
                current_digest=str(child["digest"]),
                depth=depth + 1,
                ancestors=next_ancestors,
                visited=visited,
                checked=checked,
                expected_layers=expected_layers,
                crane_bin=crane_bin,
                timeout=timeout,
                retries=retries,
                retry_backoff=retry_backoff,
                anonymous=anonymous,
            )
        visited.add(current_digest)
        return

    if not is_manifest:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"remote manifest {current_digest} has unsupported mediaType {media_type!r}",
            details={"digest": current_digest, "media_type": media_type},
        )

    cfg = doc.get("config")
    if not isinstance(cfg, dict):
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"remote manifest {current_digest} missing config descriptor",
            details={"digest": current_digest},
        )
    _check_descriptor_foreign_and_urls(cfg, manifest_digest=current_digest)

    layers = doc.get("layers")
    if not isinstance(layers, list) or not layers:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"remote manifest {current_digest} missing non-empty layers list",
            details={"digest": current_digest},
        )
    if expected_layers is not None and len(layers) != expected_layers:
        raise VendorImageError(
            ErrorCode.MANIFEST_LAYER_COUNT_MISMATCH,
            f"expected {expected_layers} layers in {current_digest}, found {len(layers)}",
            details={
                "manifest_digest": current_digest,
                "expected_layers": expected_layers,
                "actual_layers": len(layers),
            },
        )

    for idx, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise VendorImageError(
                ErrorCode.MALFORMED_OCI_LAYOUT,
                f"remote manifest {current_digest} layer {idx} must be a JSON object",
            )
        _check_descriptor_foreign_and_urls(
            layer,
            manifest_digest=current_digest,
            layer_index=idx,
        )

    visited.add(current_digest)
    checked.append(
        {
            "digest": current_digest,
            "layer_count": len(layers),
            "media_type": media_type or "unknown",
        },
    )


def verify_manifest(
    *,
    image: str,
    expected_layers: int | None = None,
    crane_bin: str = "crane",
    retries: int = 3,
    retry_backoff: float = 2.0,
    timeout: float = 120.0,
    anonymous: bool = False,
) -> dict[str, Any]:
    """Verify a digest-pinned remote manifest tree has zero foreign layers or external URLs."""
    validated_image = validate_image_ref(image)
    if "@" not in validated_image:
        raise VendorImageError(
            ErrorCode.MISSING_DIGEST_REF,
            f"verify-manifest requires an @sha256 digest suffix: {image}",
            details={"image": image},
        )
    repo_part, root_digest = validated_image.rsplit("@", 1)
    validate_digest(root_digest, code=ErrorCode.MISSING_DIGEST_REF, context="image ref")
    if expected_layers is not None:
        _validate_positive_int(expected_layers, "expected_layers")
    _validate_non_negative_int(retries, "retries")
    _validate_non_negative_finite(retry_backoff, "retry_backoff")
    _validate_positive_finite(timeout, "timeout")

    repository = _extract_repo_from_tag(repo_part)
    checked: list[dict[str, Any]] = []
    _walk_remote_manifest_tree(
        repository=repository,
        current_digest=root_digest,
        depth=0,
        ancestors=set(),
        visited=set(),
        checked=checked,
        expected_layers=expected_layers,
        crane_bin=crane_bin,
        timeout=timeout,
        retries=retries,
        retry_backoff=retry_backoff,
        anonymous=anonymous,
    )
    if not checked:
        raise VendorImageError(
            ErrorCode.MALFORMED_OCI_LAYOUT,
            f"no concrete image manifests inspected for {validated_image}",
            details={"image": validated_image},
        )
    return {
        "checked_manifests": checked,
        "command": "verify-manifest",
        "digest": root_digest,
        "image": validated_image,
        "schema_version": 1,
        "verified": True,
    }


def _build_parser() -> _StructuredArgumentParser:
    parser = _StructuredArgumentParser(
        prog="vendor_image.py",
        description=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    mat = sub.add_parser("materialize")
    mat.add_argument("--image", required=True)
    mat.add_argument("--platform", required=True)
    mat.add_argument("--oci-dir", type=Path, required=True)
    mat.add_argument("--context-name")
    mat.add_argument("--crane-bin", default="crane")
    mat.add_argument("--retries", type=int, default=3)
    mat.add_argument("--retry-backoff", type=float, default=2.0)
    mat.add_argument("--timeout", type=float, default=1800.0)
    mat.add_argument("--http-timeout", type=float, default=300.0)

    sq = sub.add_parser("squash-oci")
    sq.add_argument("--src-oci", type=Path, required=True)
    sq.add_argument("--platform", required=True)
    sq.add_argument("--tag", required=True)
    sq.add_argument("--work-dir", type=Path)
    sq.add_argument("--docker-bin", default="docker")
    sq.add_argument("--crane-bin", default="crane")
    sq.add_argument("--retries", type=int, default=3)
    sq.add_argument("--retry-backoff", type=float, default=2.0)
    sq.add_argument("--build-timeout", type=float, default=1800.0)
    sq.add_argument("--push-timeout", type=float, default=1800.0)

    vm = sub.add_parser("verify-manifest")
    vm.add_argument("--image", required=True)
    vm.add_argument("--expected-layers", type=int)
    vm.add_argument("--crane-bin", default="crane")
    vm.add_argument("--retries", type=int, default=3)
    vm.add_argument("--retry-backoff", type=float, default=2.0)
    vm.add_argument("--timeout", type=float, default=120.0)
    vm.add_argument("--anonymous", action="store_true")

    for subparser in (mat, sq, vm):
        subparser.add_argument("--output", type=Path)
        subparser.add_argument("--github-output", type=Path)

    return parser


def _dispatch(args: argparse.Namespace) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    if args.command == "materialize":
        result = materialize(
            image=args.image,
            platform=args.platform,
            oci_dir=args.oci_dir,
            context_name=args.context_name,
            crane_bin=args.crane_bin,
            retries=args.retries,
            retry_backoff=args.retry_backoff,
            timeout=args.timeout,
            http_timeout=args.http_timeout,
        )
        gh_items = [
            ("oci_dir", result["oci_dir"]),
            ("manifest_digest", result["manifest_digest"]),
            ("build_context", result["build_context"]),
        ]
        return result, gh_items

    if args.command == "squash-oci":
        result = squash_oci(
            src_oci=args.src_oci,
            platform=args.platform,
            tag=args.tag,
            work_dir=args.work_dir,
            docker_bin=args.docker_bin,
            crane_bin=args.crane_bin,
            retries=args.retries,
            retry_backoff=args.retry_backoff,
            build_timeout=args.build_timeout,
            push_timeout=args.push_timeout,
        )
        gh_items = [
            ("digest", result["digest"]),
            ("image_ref", result["image_ref"]),
            ("tag", result["tag"]),
        ]
        return result, gh_items

    result = verify_manifest(
        image=args.image,
        expected_layers=args.expected_layers,
        crane_bin=args.crane_bin,
        retries=args.retries,
        retry_backoff=args.retry_backoff,
        timeout=args.timeout,
        anonymous=args.anonymous,
    )
    gh_items = [
        ("verified", "true"),
        ("digest", result["digest"]),
    ]
    return result, gh_items


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        result, gh_items = _dispatch(args)
        if args.output is not None:
            write_json(args.output, result)
        if args.github_output is not None:
            write_github_output(args.github_output, gh_items)
    except VendorImageError as exc:
        print(f"[ERROR] {json.dumps(exc.to_dict(), sort_keys=True)}", file=sys.stderr)
        return exc.code.exit_code
    except OSError as exc:
        err = VendorImageError(
            ErrorCode.INVALID_CLI_ARGS,
            f"I/O failure while writing outputs: {exc}",
        )
        print(f"[ERROR] {json.dumps(err.to_dict(), sort_keys=True)}", file=sys.stderr)
        return err.code.exit_code

    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
