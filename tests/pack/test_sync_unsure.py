"""Offline unit, security, and integration tests for Auto Sync Unsure."""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import io
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tarfile
import threading
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from typing_extensions import Self

# Subprocess calls invoke sys.executable or fake test binaries with fixed arguments.
# ruff: noqa: S603

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNC_MODULE_PATH = REPO_ROOT / "pack" / "sync_unsure.py"
SOURCES_YAML_PATH = REPO_ROOT / "pack" / "unsure_sources.yaml"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "auto-sync-unsure.yml"
FIXTURES_DIR = REPO_ROOT / "tests" / "pack" / "fixtures" / "unsure"
VALIDATE_CANDIDATE_PATH = REPO_ROOT / ".auto-sync" / "checks" / "validate_candidate.py"
LINT_WORKFLOWS_PATH = REPO_ROOT / ".auto-sync" / "checks" / "lint_workflows.py"


def _load_sync_module():
    spec = importlib.util.spec_from_file_location("sync_unsure", SYNC_MODULE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["sync_unsure"] = module
    spec.loader.exec_module(module)
    return module


def _load_validate_candidate():
    spec = importlib.util.spec_from_file_location(
        "validate_candidate_for_unsure",
        VALIDATE_CANDIDATE_PATH,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_wheel_bytes(
    *,
    dist_name: str,
    version: str,
    requires_dist: list[str] | None = None,
    requires_python: str | None = ">=3.12",
    wheel_filename: str | None = None,
    metadata_padding_bytes: int = 0,
) -> bytes:
    dist_norm = dist_name.replace("-", "_")
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {dist_name}",
        f"Version: {version}",
    ]
    if requires_python:
        lines.append(f"Requires-Python: {requires_python}")
    for req in requires_dist or []:
        lines.append(f"Requires-Dist: {req}")
    if metadata_padding_bytes > 0:
        lines.append(f"Description: {'x' * metadata_padding_bytes}")
    meta_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    # wheel_filename is accepted for caller clarity when constructing fake fixtures.
    _ = wheel_filename
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{dist_norm}-{version}.dist-info/METADATA", meta_bytes)
        zf.writestr(f"{dist_norm}-{version}.dist-info/WHEEL", b"Wheel-Version: 1.0\n")
    return buf.getvalue()


def _make_sdist_bytes(
    *,
    dist_name: str,
    version: str,
    requires_dist: list[str] | None = None,
    requires_python: str | None = ">=3.12",
    dynamic_fields: list[str] | None = None,
    poison_setup_py: bool = False,
    pkg_info_path: str | None = None,
    symlink_pkg_info: bool = False,
    extra_dummy_entries: int = 0,
) -> bytes:
    dist_norm = dist_name.replace("-", "_")
    root_dir = f"{dist_norm}-{version}"
    lines = [
        "Metadata-Version: 2.2",
        f"Name: {dist_name}",
        f"Version: {version}",
    ]
    if requires_python:
        lines.append(f"Requires-Python: {requires_python}")
    for dyn in dynamic_fields or []:
        lines.append(f"Dynamic: {dyn}")
    for req in requires_dist or []:
        lines.append(f"Requires-Dist: {req}")
    pkg_info_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for idx in range(extra_dummy_entries):
            dummy = b"ok\n"
            info = tarfile.TarInfo(name=f"{root_dir}/src/mod_{idx}.py")
            info.size = len(dummy)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(dummy))

        if poison_setup_py:
            setup_bytes = b'raise SystemExit("UNTESTED CODE EXECUTION")\n'
            setup_info = tarfile.TarInfo(name=f"{root_dir}/setup.py")
            setup_info.size = len(setup_bytes)
            setup_info.mode = 0o644
            tf.addfile(setup_info, io.BytesIO(setup_bytes))

        target_name = pkg_info_path or f"{root_dir}/PKG-INFO"
        info = tarfile.TarInfo(name=target_name)
        if symlink_pkg_info:
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            info.size = 0
            tf.addfile(info)
        else:
            info.size = len(pkg_info_bytes)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(pkg_info_bytes))
    return buf.getvalue()


def _make_zip_sdist_bytes(
    *,
    dist_name: str,
    version: str,
    requires_dist: list[str] | None = None,
    requires_python: str | None = ">=3.12",
    dynamic_fields: list[str] | None = None,
    pkg_info_path: str | None = None,
    symlink_pkg_info: bool = False,
    extra_dummy_entries: int = 0,
    metadata_padding_bytes: int = 0,
) -> bytes:
    dist_norm = dist_name.replace("-", "_")
    root_dir = f"{dist_norm}-{version}"
    lines = [
        "Metadata-Version: 2.2",
        f"Name: {dist_name}",
        f"Version: {version}",
    ]
    if requires_python:
        lines.append(f"Requires-Python: {requires_python}")
    for dyn in dynamic_fields or []:
        lines.append(f"Dynamic: {dyn}")
    for req in requires_dist or []:
        lines.append(f"Requires-Dist: {req}")
    if metadata_padding_bytes > 0:
        lines.append(f"Description: {'x' * metadata_padding_bytes}")
    pkg_info_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx in range(extra_dummy_entries):
            zf.writestr(f"{root_dir}/src/mod_{idx}.py", b"ok\n")
        target_name = pkg_info_path or f"{root_dir}/PKG-INFO"
        if symlink_pkg_info:
            info = zipfile.ZipInfo(target_name)
            info.create_system = 3
            info.external_attr = (0o120777 << 16) | 0o10
            zf.writestr(info, b"/etc/passwd")
        else:
            zf.writestr(target_name, pkg_info_bytes)
    return buf.getvalue()


class _FakeCraneConfig:
    """In-memory mock image registry responses keyed by image reference."""

    def __init__(self, images: dict[str, dict[str, Any]]) -> None:
        self.images = images
        self.calls: list[list[str]] = []

    def write_executable(self, directory: Path) -> Path:
        state_file = directory / "crane_state.json"
        log_file = directory / "crane_calls.jsonl"
        state_file.write_text(json.dumps(self.images), encoding="utf-8")
        script = directory / "crane"
        script.write_text(
            f"""#!{sys.executable}
import json, os, pathlib, sys

state = json.loads(pathlib.Path({str(state_file)!r}).read_text(encoding="utf-8"))
log_path = pathlib.Path({str(log_file)!r})

dcfg = os.environ.get("DOCKER_CONFIG", "")
if not dcfg:
    sys.stderr.write("missing isolated DOCKER_CONFIG\\n")
    sys.exit(99)
cfg_file = pathlib.Path(dcfg) / "config.json"
if not cfg_file.is_file() or json.loads(cfg_file.read_text(encoding="utf-8")) != {{"auths": {{}}}}:
    sys.stderr.write("DOCKER_CONFIG/config.json is not empty auths\\n")
    sys.exit(99)
if "DOCKER_AUTH_CONFIG" in os.environ:
    sys.stderr.write("DOCKER_AUTH_CONFIG must be unset\\n")
    sys.exit(99)

with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")

args = sys.argv[1:]
subcmd = args[0]
platform_flag = None
ref = None
idx = 1
while idx < len(args):
    if args[idx] == "--platform":
        platform_flag = args[idx + 1]
        idx += 2
    else:
        ref = args[idx]
        idx += 1

entry = state.get(ref)
if entry is None and "@" in (ref or ""):
    repo, digest = ref.split("@", 1)
    for k, v in state.items():
        if k.split(":", 1)[0] == repo and (v.get("digest") == digest or digest in v.get("children", {{}})):
            entry = v
            if digest in v.get("children", {{}}):
                entry = v["children"][digest]
            break

if entry is None:
    sys.stderr.write(f"MANIFEST_UNKNOWN: {{ref}}\\n")
    sys.exit(1)

if entry.get("error_exit", 0) != 0:
    sys.stderr.write(entry.get("stderr", "error") + "\\n")
    sys.exit(entry["error_exit"])

if subcmd == "manifest":
    print(json.dumps(entry["manifest"]))
elif subcmd == "digest":
    print(entry["digest"])
elif subcmd == "config":
    print(json.dumps(entry["config"]))
else:
    sys.stderr.write(f"unknown subcommand: {{subcmd}}\\n")
    sys.exit(2)
""",
            encoding="utf-8",
        )
        script.chmod(0o755)
        self._log_file = log_file
        return script

    def recorded_calls(self) -> list[list[str]]:
        if not hasattr(self, "_log_file") or not self._log_file.exists():
            return []
        return [
            json.loads(line)
            for line in self._log_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


def _std_manifest(*, foreign: bool = False, extra_url: bool = False) -> dict[str, Any]:
    layer: dict[str, Any] = {
        "mediaType": (
            "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip"
            if foreign
            else "application/vnd.oci.image.layer.v1.tar+gzip"
        ),
        "digest": "sha256:" + ("1" * 64),
        "size": 1024,
    }
    if extra_url:
        layer["urls"] = ["https://vendor.example.com/layer.tar.gz"]
    return {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {
            "mediaType": "application/vnd.oci.image.config.v1+json",
            "digest": "sha256:" + ("2" * 64),
            "size": 512,
        },
        "layers": [
            layer,
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "digest": "sha256:" + ("3" * 64),
                "size": 2048,
            },
        ],
    }


def _std_config(
    *,
    env: list[str] | None = None,
    labels: dict[str, str] | None = None,
    os_name: str = "linux",
    arch: str = "amd64",
) -> dict[str, Any]:
    return {
        "os": os_name,
        "architecture": arch,
        "config": {
            "Env": env or [],
            "Labels": labels or {},
        },
    }


class _RouterServer:
    """In-memory HTTP/HTTPS server serving fixture routes, redirects, and byte caps."""

    def __init__(
        self,
        routes: dict[str, tuple[int, dict[str, str], bytes]],
        *,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self.routes = routes
        self.requests: list[tuple[str, dict[str, str]]] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:
                headers_lower = {k.lower(): v for k, v in self.headers.items()}
                outer.requests.append((self.path, headers_lower))
                entry = outer.routes.get(self.path)
                if entry is None:
                    body = b"not found"
                    self.send_response(404)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                status, resp_headers, body = entry
                self.send_response(status)
                for k, v in resp_headers.items():
                    self.send_header(k, v)
                if "Content-Length" not in resp_headers and status < 300:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                _ = (fmt, args)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        if ssl_context is not None:
            self._server.socket = ssl_context.wrap_socket(
                self._server.socket,
                server_side=True,
            )
        self.port = self._server.server_address[1]
        scheme = "https" if ssl_context is not None else "http"
        self.base_url = f"{scheme}://127.0.0.1:{self.port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _setup_repo_copy(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pack").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "gpustack_runner").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "README.md", repo / "README.md")
    shutil.copy2(REPO_ROOT / "pack" / "matrix.yaml", repo / "pack" / "matrix.yaml")
    shutil.copy2(
        REPO_ROOT / "pack" / "expand_matrix.sh",
        repo / "pack" / "expand_matrix.sh",
    )
    shutil.copy2(
        REPO_ROOT / "pack" / "resolve_dockerfile.sh",
        repo / "pack" / "resolve_dockerfile.sh",
    )
    shutil.copy2(
        REPO_ROOT / "pack" / "promote_support.py",
        repo / "pack" / "promote_support.py",
    )
    shutil.copy2(
        REPO_ROOT / "pack" / "dependencies.json",
        repo / "pack" / "dependencies.json",
    )
    shutil.copy2(
        REPO_ROOT / "docs" / "support-records.md",
        repo / "docs" / "support-records.md",
    )
    shutil.copy2(
        REPO_ROOT / "docs" / "supported-runners.md",
        repo / "docs" / "supported-runners.md",
    )
    shutil.copy2(
        REPO_ROOT / "gpustack_runner" / "runner.py.json",
        repo / "gpustack_runner" / "runner.py.json",
    )
    for backend_dir in ("cuda", "rocm", "cann", "corex", "dtk", "hggc", "maca", "musa"):
        src_dir = REPO_ROOT / "pack" / backend_dir
        if src_dir.is_dir():
            shutil.copytree(src_dir, repo / "pack" / backend_dir)
    return repo


# ---------------------------------------------------------------------------
# 1. Config & Security Boundary Tests
# ---------------------------------------------------------------------------


def test_default_sources_yaml_is_valid_and_file_contract() -> None:
    mod = _load_sync_module()
    assert not SYNC_MODULE_PATH.read_text(encoding="utf-8").startswith("#!")
    assert (SYNC_MODULE_PATH.stat().st_mode & 0o777) == 0o644

    cfg = mod.load_sources_config(SOURCES_YAML_PATH)
    assert cfg.schema_version == 1
    assert [s.id for s in cfg.sources] == [
        "hggc_aliyun_ppu",
        "dtk_hygon_cookbook",
        "musa_vllm_github",
        "musa_sglang_docs",
    ]
    assert all(s.backend in {"hggc", "dtk", "musa"} for s in cfg.sources)


@pytest.mark.parametrize(
    "mutator",
    [
        "duplicate_key",
        "primary_backend_cuda",
        "primary_backend_rocm",
        "primary_backend_cann",
        "cleartext_http_url",
        "unanchored_regex",
        "duplicate_backend_service",
    ],
)
def test_sources_yaml_validation_rejects_bad_configs(
    tmp_path: Path,
    mutator: str,
) -> None:
    mod = _load_sync_module()
    raw = yaml.safe_load(SOURCES_YAML_PATH.read_text(encoding="utf-8"))
    bad_path = tmp_path / "unsure_sources.yaml"

    if mutator == "duplicate_key":
        bad_path.write_text(
            SOURCES_YAML_PATH.read_text(encoding="utf-8") + "\nschema_version: 1\n",
            encoding="utf-8",
        )
    else:
        if mutator.startswith("primary_backend_"):
            raw["sources"][0]["backend"] = mutator.split("_")[-1]
        elif mutator == "cleartext_http_url":
            raw["sources"][0]["urls"][0] = "http://help.aliyun.com/en/3180274.html"
        elif mutator == "unanchored_regex":
            raw["sources"][0]["allowed_image_regexes"] = [r"accr-registry\.cn"]
        elif mutator == "duplicate_backend_service":
            raw["sources"][2]["services"] = ["vllm", "sglang"]
        bad_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(mod.ConfigError):
        mod.load_sources_config(bad_path)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080/test",
        "file:///etc/passwd",
        "https://user:pass@example.com/path",
        "ftp://example.com/file",
        "https:///missing-host",
        "https://example.com/with space",
    ],
)
def test_default_url_policy_rejects_unsafe_urls(url: str) -> None:
    mod = _load_sync_module()
    with pytest.raises(mod.SecurityError):
        mod.validate_fetch_url(url, mod.UrlPolicy())


@pytest.mark.parametrize(
    "addr,scheme,allow_loopback,allowed",
    [
        ("127.0.0.1", "https", False, False),
        ("10.0.0.1", "https", False, False),
        ("169.254.169.254", "https", False, False),
        ("::ffff:127.0.0.1", "https", False, False),
        ("::1", "https", True, True),
        ("127.0.0.1", "http", True, True),
        ("93.184.216.34", "http", True, False),
        ("93.184.216.34", "https", False, True),
    ],
)
def test_ssrf_resolved_ip_validation(
    addr: str,
    scheme: str,
    allow_loopback: bool,
    allowed: bool,
) -> None:
    mod = _load_sync_module()
    policy = mod.UrlPolicy(allow_loopback_http=allow_loopback)
    if allowed:
        mod.check_resolved_ip(addr, scheme=scheme, url_policy=policy, host="test.local")
    else:
        with pytest.raises(mod.SSRFError):
            mod.check_resolved_ip(
                addr,
                scheme=scheme,
                url_policy=policy,
                host="test.local",
            )


def test_http_fetcher_strips_github_token_on_cross_origin_redirect_and_caps_bytes() -> (
    None
):
    mod = _load_sync_module()
    target_server = _RouterServer(
        {
            "/target": (200, {"Content-Type": "application/json"}, b'{"ok": true}'),
            "/big": (200, {"Content-Type": "text/plain"}, b"A" * 2048),
        },
    )
    with target_server:
        api_server = _RouterServer(
            {
                "/releases": (
                    302,
                    {"Location": f"{target_server.base_url}/target"},
                    b"",
                ),
                "/other": (200, {}, b"hello"),
            },
        )
        with api_server:
            test_token = "fake-gh-test-val"  # noqa: S105
            fetcher = mod.HttpFetcher(
                url_policy=mod.UrlPolicy(allow_loopback_http=True),
                github_token=test_token,
                github_token_origins=frozenset(
                    {("http", "127.0.0.1", api_server.port)},
                ),
            )
            res = fetcher.fetch_bytes(
                f"{api_server.base_url}/releases",
                max_bytes=1024,
                timeout=5,
            )
            assert res.data == b'{"ok": true}'
            assert (
                api_server.requests[0][1].get("authorization") == f"Bearer {test_token}"
            )
            assert "authorization" not in target_server.requests[0][1]

            # A non-GitHub origin never receives GITHUB_TOKEN at all.
            fetcher.fetch_bytes(
                f"{target_server.base_url}/target",
                max_bytes=1024,
                timeout=5,
            )
            assert "authorization" not in target_server.requests[1][1]

            # Exceeding max_bytes fails closed.
            with pytest.raises(mod.ResponseTooLargeError):
                fetcher.fetch_bytes(
                    f"{target_server.base_url}/big",
                    max_bytes=1024,
                    timeout=5,
                )


def test_http_fetcher_never_sends_token_to_non_api_github_hosts_by_default() -> None:
    mod = _load_sync_module()
    with _RouterServer({"/page": (200, {}, b"ok")}) as srv:
        test_token = "fake-gh-test-val"  # noqa: S105
        fetcher = mod.HttpFetcher(
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
            github_token=test_token,
        )
        fetcher.fetch_bytes(f"{srv.base_url}/page", max_bytes=1024, timeout=5)
        assert "authorization" not in srv.requests[0][1]


@pytest.mark.parametrize(
    "bad_ref,expected_code",
    [
        ("--help", "flag_injection_or_invalid_ref"),
        ("-v", "flag_injection_or_invalid_ref"),
        (
            "accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/vllm:v0.35.0\nid",
            "flag_injection_or_invalid_ref",
        ),
        (
            "https://accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/vllm:v0.35.0",
            "flag_injection_or_invalid_ref",
        ),
        (
            "accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/vllm:v0.35.0-vanilla",
            "vanilla_tag_forbidden",
        ),
        ("evil.example.com/acc/vllm:v0.35.0", "disallowed_registry_or_repo"),
        (
            "egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun/scheduler:v0.1.0",
            "disallowed_registry_or_repo",
        ),
    ],
)
def test_pre_crane_allowlist_and_flag_injection_gate(
    bad_ref: str,
    expected_code: str,
) -> None:
    mod = _load_sync_module()
    cfg = mod.load_sources_config(SOURCES_YAML_PATH)
    hggc_src = next(s for s in cfg.sources if s.backend == "hggc")
    ok, code, _ = mod.validate_candidate_ref(bad_ref, hggc_src.allowed_image_regexes)
    assert not ok
    assert code == expected_code


# ---------------------------------------------------------------------------
# 2. Archive Safety & HTML5 Parser Tests
# ---------------------------------------------------------------------------


def test_inspect_distribution_metadata_safe_on_poisoned_sdist_and_wheel() -> None:
    mod = _load_sync_module()
    sdist = _make_sdist_bytes(
        dist_name="vllm-omni",
        version="0.33.0+v0.1.0.ppu2.2.1",
        requires_dist=["numpy", "packaging"],
        dynamic_fields=["requires-dist"],
        poison_setup_py=True,
    )
    meta = mod.inspect_distribution_metadata(
        sdist,
        filename="vllm_omni-0.33.0+v0.1.0.ppu2.2.1.tar.gz",
        expected_sha256=_sha256_hex(sdist),
    )
    assert meta.name == "vllm-omni"
    assert meta.version == "0.33.0+v0.1.0.ppu2.2.1"
    assert "requires-dist" in [d.lower() for d in meta.dynamic]

    whl = _make_wheel_bytes(
        dist_name="vllm-omni",
        version="0.33.0+cu130ubuntu2404oe",
        requires_dist=["cache-dit==1.5.0", "numpy>=1.26"],
    )
    whl_meta = mod.inspect_distribution_metadata(
        whl,
        filename="vllm_omni-0.33.0+cu130ubuntu2404oe-cp312-cp312-linux_x86_64.whl",
        expected_sha256=_sha256_hex(whl),
    )
    assert "cache-dit==1.5.0" in whl_meta.requires_dist


@pytest.mark.parametrize(
    "bad_kind",
    [
        "sha256_mismatch",
        "tar_traversal",
        "tar_symlink",
        "tar_member_bomb",
        "zip_oversized_metadata",
    ],
)
def test_inspect_distribution_metadata_rejects_malicious_archives(
    bad_kind: str,
) -> None:
    mod = _load_sync_module()
    if bad_kind == "sha256_mismatch":
        data = _make_wheel_bytes(dist_name="cache-dit", version="1.3.0")
        with pytest.raises(mod.ArchiveVerificationError, match="sha256"):
            mod.inspect_distribution_metadata(
                data,
                filename="cache_dit-1.3.0-cp312-cp312-linux_x86_64.whl",
                expected_sha256="0" * 64,
            )
    elif bad_kind == "tar_traversal":
        data = _make_sdist_bytes(
            dist_name="vllm-omni",
            version="0.33.0",
            pkg_info_path="../PKG-INFO",
        )
        with pytest.raises(mod.ArchiveVerificationError):
            mod.inspect_distribution_metadata(data, filename="vllm_omni-0.33.0.tar.gz")
    elif bad_kind == "tar_symlink":
        data = _make_sdist_bytes(
            dist_name="vllm-omni",
            version="0.33.0",
            symlink_pkg_info=True,
        )
        with pytest.raises(mod.ArchiveVerificationError):
            mod.inspect_distribution_metadata(data, filename="vllm_omni-0.33.0.tar.gz")
    elif bad_kind == "tar_member_bomb":
        data = _make_sdist_bytes(
            dist_name="vllm-omni",
            version="0.33.0",
            extra_dummy_entries=1100,
        )
        with pytest.raises(mod.ArchiveVerificationError):
            mod.inspect_distribution_metadata(data, filename="vllm_omni-0.33.0.tar.gz")
    elif bad_kind == "zip_oversized_metadata":
        data = _make_wheel_bytes(
            dist_name="vllm-omni",
            version="0.33.0",
            metadata_padding_bytes=2048,
        )
        with pytest.raises(mod.ArchiveVerificationError):
            mod.inspect_distribution_metadata(
                data,
                filename="vllm_omni-0.33.0-cp312-cp312-linux_x86_64.whl",
                max_metadata_bytes=1024,
            )


def test_html5_implicit_closure_and_rowspan_table_parser() -> None:
    mod = _load_sync_module()
    musa_html = (FIXTURES_DIR / "musa_sglang_releasenotes.html").read_text(
        encoding="utf-8",
    )
    tables = mod.parse_html_tables(musa_html)
    assert len(tables) == 2
    assert tables[0].rows[0] == ["适用模型", "CPU 平台", "镜像地址"]
    assert tables[0].rows[1][1] == "Intel/AMD"
    assert "v0.5.16-amd64-ph1-musa4.3.8" in tables[0].rows[1][2]
    assert tables[0].rows[2][1] == "Hygon"

    ppu_html = (FIXTURES_DIR / "aliyun_ppu_sglang_release.html").read_text(
        encoding="utf-8",
    )
    ppu_tables = mod.parse_html_tables(ppu_html)
    assert ppu_tables[0].rows[1][0] == "PPU"
    assert ppu_tables[0].rows[2][0] == "PPU"


# ---------------------------------------------------------------------------
# 3. DTK Normalization & All 4 Adapter Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("26.04", "26.04"),
        ("dtk26.04", "26.04"),
        ("2610", "26.10"),
        ("dtk2610", "26.10"),
        ("26041", "26.04.1"),
        ("dtk26041-72cu-0915", "26.04.1"),
        ("25.04.2", "25.04.2"),
    ],
)
def test_normalize_dtk_version(raw: str, expected: str) -> None:
    mod = _load_sync_module()
    assert mod.normalize_dtk_version(raw) == expected


@pytest.mark.parametrize("bad", ["", "dtk", "999", "2604123"])
def test_normalize_dtk_version_rejects_invalid(bad: str) -> None:
    mod = _load_sync_module()
    with pytest.raises(mod.SyncUnsureError):
        mod.normalize_dtk_version(bad)


def _rewrite_sources_to_server(
    tmp_path: Path,
    base_url: str,
    *,
    dtk_pypi_url: str | None = None,
) -> Path:
    raw = yaml.safe_load(SOURCES_YAML_PATH.read_text(encoding="utf-8"))
    for src in raw["sources"]:
        if src["id"] == "hggc_aliyun_ppu":
            src["urls"] = [f"{base_url}/en/document_detail/3180274.html"]
            src["follow_links"]["url_regex"] = (
                rf"\A{re.escape(base_url)}/(?:en|zh)/document_detail/[0-9]+\.html\Z"
            )
            ov = src["service_policies"]["vllm"]["overlay_verifier"]
            ov["simple_index_url"] = (
                f"{base_url}/artifactory/api/pypi/pypi_index/simple/"
            )
            ov["generic_base_url"] = f"{base_url}/artifactory/pypi_generic/"
        elif src["id"] == "dtk_hygon_cookbook":
            src["urls"] = [f"{base_url}/hygon/docker_images.md"]
            if dtk_pypi_url is not None:
                src["service_policies"]["vllm"]["overlay_verifier"][
                    "pypi_index_url"
                ] = dtk_pypi_url
        elif src["id"] == "musa_vllm_github":
            src["urls"] = [f"{base_url}/github/musa-vllm/releases"]
        elif src["id"] == "musa_sglang_docs":
            src["urls"] = [f"{base_url}/musa/sglang/releasenotes"]

    path = tmp_path / "unsure_sources.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _build_happy_routes(
    *,
    omni_direct_wheel: bool = False,
    omni_requires_python: str = ">=3.12",
    omni_requires_dist: list[str] | None = None,
    corrupt_omni_sha: bool = False,
    omit_cache_dit: bool = False,
    override_sdk_json: dict[str, Any] | None = None,
) -> dict[str, tuple[int, dict[str, str], bytes]]:
    omni_033_sdist = _make_sdist_bytes(
        dist_name="vllm-omni",
        version="0.33.0+v0.1.0.ppu2.2.1",
        requires_dist=["numpy"],
        dynamic_fields=["requires-dist"],
        poison_setup_py=True,
    )
    omni_035_sdist = _make_sdist_bytes(
        dist_name="vllm-omni",
        version="0.35.0+v0.1.0.ppu2.2.1",
        requires_dist=["numpy", "packaging"],
        dynamic_fields=["requires-dist"],
        poison_setup_py=True,
    )
    omni_035_whl = _make_wheel_bytes(
        dist_name="vllm-omni",
        version="0.35.0+cu130ubuntu2404oe",
        requires_python=omni_requires_python,
        requires_dist=(
            ["cache-dit==1.5.0", "numpy>=1.26"]
            if omni_requires_dist is None
            else omni_requires_dist
        ),
    )
    omni_035_pep503_whl = _make_wheel_bytes(
        dist_name="vllm-omni",
        version="0.35.0+v0.1.0.ppu2.2.1",
        requires_python=omni_requires_python,
        requires_dist=(
            ["cache-dit==1.5.0"] if omni_requires_dist is None else omni_requires_dist
        ),
    )
    cache_dit_whl = _make_wheel_bytes(
        dist_name="cache-dit",
        version="1.3.0+v0.1.0.ppu2.2.1",
        requires_python=">=3.12",
    )

    if omni_direct_wheel:
        omni_035_href = (
            "/artifactory/api/pypi/pypi_index/packages/"
            "vllm_omni-0.35.0+v0.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl"
        )
        omni_035_sha = (
            "f" * 64 if corrupt_omni_sha else _sha256_hex(omni_035_pep503_whl)
        )
        omni_simple_html = (
            "<html><body>"
            f'<a href="{omni_035_href}#sha256={omni_035_sha}">'
            "vllm_omni-0.35.0+v0.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl</a>"
            "</body></html>"
        ).encode()
    else:
        omni_simple_html = (
            (FIXTURES_DIR / "flytiger_simple_vllm_omni.html")
            .read_text(encoding="utf-8")
            .replace("__OMNI_033_SHA256__", _sha256_hex(omni_033_sdist))
            .replace(
                "__OMNI_035_SHA256__",
                "f" * 64 if corrupt_omni_sha else _sha256_hex(omni_035_sdist),
            )
            .encode("utf-8")
        )

    cache_dit_simple_html = (
        b"<html><body></body></html>"
        if omit_cache_dit
        else (FIXTURES_DIR / "flytiger_simple_cache_dit.html")
        .read_text(encoding="utf-8")
        .replace("__CACHEDIT_221_SHA256__", _sha256_hex(cache_dit_whl))
        .encode("utf-8")
    )

    generic_omni_json = (
        json.dumps(override_sdk_json).encode("utf-8")
        if override_sdk_json is not None
        else (FIXTURES_DIR / "flytiger_generic_vllm_omni_index.json").read_bytes()
    )

    return {
        "/en/document_detail/3180274.html": (
            200,
            {"Content-Type": "text/html"},
            (FIXTURES_DIR / "aliyun_ppu_index.html").read_bytes(),
        ),
        "/en/document_detail/3190697.html": (
            200,
            {"Content-Type": "text/html"},
            (FIXTURES_DIR / "aliyun_ppu_vllm_release.html").read_bytes(),
        ),
        "/en/document_detail/3189671.html": (
            200,
            {"Content-Type": "text/html"},
            (FIXTURES_DIR / "aliyun_ppu_sglang_release.html").read_bytes(),
        ),
        "/en/document_detail/3172891.html": (
            200,
            {"Content-Type": "text/html"},
            (FIXTURES_DIR / "aliyun_ppu_legacy_sglang_3172891.html").read_bytes(),
        ),
        "/en/document_detail/9999999.html": (
            200,
            {"Content-Type": "text/html"},
            b"<html><body>accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/vllm:v9.9.9</body></html>",
        ),
        "/artifactory/api/pypi/pypi_index/simple/vllm-omni/": (
            200,
            {"Content-Type": "text/html"},
            omni_simple_html,
        ),
        "/artifactory/api/pypi/pypi_index/simple/cache-dit/": (
            200,
            {"Content-Type": "text/html"},
            cache_dit_simple_html,
        ),
        "/artifactory/api/pypi/pypi_index/packages/vllm_omni-0.33.0+v0.1.0.ppu2.2.1.tar.gz": (
            200,
            {"Content-Type": "application/gzip"},
            omni_033_sdist,
        ),
        "/artifactory/api/pypi/pypi_index/packages/vllm_omni-0.35.0+v0.1.0.ppu2.2.1.tar.gz": (
            200,
            {"Content-Type": "application/gzip"},
            omni_035_sdist,
        ),
        "/artifactory/api/pypi/pypi_index/packages/vllm_omni-0.35.0+v0.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl": (
            200,
            {"Content-Type": "application/octet-stream"},
            omni_035_pep503_whl,
        ),
        "/artifactory/api/pypi/pypi_index/packages/cache_dit-1.3.0+v0.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl": (
            200,
            {"Content-Type": "application/octet-stream"},
            cache_dit_whl,
        ),
        "/artifactory/pypi_generic/vllm_omni/index.json": (
            200,
            {"Content-Type": "application/json"},
            generic_omni_json,
        ),
        "/artifactory/pypi_generic/cache_dit/index.json": (
            200,
            {"Content-Type": "application/json"},
            (FIXTURES_DIR / "flytiger_generic_cache_dit_index.json").read_bytes(),
        ),
        "/artifactory/pypi_generic/vllm_omni/0.35.0+v0.1.0.ppu2.2.1/vllm_omni-0.35.0+cu130ubuntu2404oe-cp312-cp312-linux_x86_64.whl": (
            200,
            {"Content-Type": "application/octet-stream"},
            omni_035_whl,
        ),
        "/hygon/docker_images.md": (
            200,
            {"Content-Type": "text/markdown"},
            (FIXTURES_DIR / "hygon_docker_images.md").read_bytes(),
        ),
        "/github/musa-vllm/releases": (
            200,
            {"Content-Type": "application/json"},
            (FIXTURES_DIR / "musa_vllm_releases.json").read_bytes(),
        ),
        "/musa/sglang/releasenotes": (
            200,
            {"Content-Type": "text/html"},
            (FIXTURES_DIR / "musa_sglang_releasenotes.html").read_bytes(),
        ),
    }


def _happy_crane_images() -> dict[str, dict[str, Any]]:
    return {
        "accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/vllm:v0.35.0-ppu2.2.1-20261228": {
            "digest": "sha256:" + ("a" * 64),
            "manifest": _std_manifest(foreign=False),
            "config": _std_config(
                env=[
                    "CUDA_SDK_VER=cuda-13.0",
                    "PYTHON_VERSION=3.12.3",
                    "PPU_VERSION=2.2.1",
                ],
            ),
        },
        "accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/sglang:v1.0.0-ppu2.2.2-20261220": {
            "digest": "sha256:" + ("b" * 64),
            "manifest": _std_manifest(foreign=True),
            "config": _std_config(
                env=[
                    "CUDA_SDK_VER=cuda-13.0",
                    "PYTHON_VERSION=3.12.3",
                    "PPU_VERSION=2.2.1",
                ],
            ),
        },
        "harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.28.1-ubuntu22.04-dtk2610-py3.12": {
            "digest": "sha256:" + ("c" * 64),
            "manifest": _std_manifest(foreign=False),
            "config": _std_config(env=["DTK_VERSION=dtk2610"]),
        },
        "harbor.sourcefind.cn:5443/hcu/admin/base/sglang:0.5.18-ubuntu22.04-dtk26041-py3.10": {
            "digest": "sha256:" + ("d" * 64),
            "manifest": _std_manifest(foreign=False),
            "config": _std_config(env=["DTK_VERSION=dtk26041-72cu-0915"]),
        },
        "registry.mthreads.com/mcconline/inference/vllm/vllm-openai:v0.28.0": {
            "digest": "sha256:" + ("e" * 64),
            "manifest": _std_manifest(foreign=False),
            "config": _std_config(
                labels={"com.mthreads.musa.runtime": "5.2"},
            ),
        },
        "registry.mthreads.com/mcconline/sglang:v0.5.16-amd64-ph1-musa4.3.8": {
            "digest": "sha256:" + ("f" * 64),
            "manifest": _std_manifest(foreign=False),
            "config": _std_config(env=["MUSA_VERSION=4.3.8", "PYTHON_VERSION=3.10.14"]),
        },
    }


@pytest.mark.parametrize("omni_direct_wheel", [False, True])
def test_end_to_end_discovery_and_mutation_with_real_validators(
    tmp_path: Path,
    omni_direct_wheel: bool,
) -> None:
    mod = _load_sync_module()
    vc = _load_validate_candidate()
    repo = _setup_repo_copy(tmp_path)
    orig_matrix_text = (repo / "pack" / "matrix.yaml").read_text(encoding="utf-8")
    orig_support_text = (repo / "docs" / "support-records.md").read_text(
        encoding="utf-8",
    )
    orig_runner_json = (repo / "gpustack_runner" / "runner.py.json").read_bytes()

    crane_mock = _FakeCraneConfig(_happy_crane_images())
    crane_bin = crane_mock.write_executable(tmp_path)

    routes = _build_happy_routes(omni_direct_wheel=omni_direct_wheel)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)

        # 1. Dry-run must leave repo files byte-for-byte untouched.
        exit_dry, report_dry, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="all",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
        assert exit_dry == 0
        assert report_dry["changed"] is True
        assert (repo / "pack" / "matrix.yaml").read_text(
            encoding="utf-8",
        ) == orig_matrix_text
        assert (repo / "docs" / "support-records.md").read_text(
            encoding="utf-8",
        ) == orig_support_text
        assert (
            repo / "gpustack_runner" / "runner.py.json"
        ).read_bytes() == orig_runner_json

        # 2. Non-dry-run mutates pack/matrix.yaml and docs/support-records.md safely.
        exit_code, report, pr_body = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="all",
            dry_run=False,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )

    assert exit_code == 0
    assert report["changed"] is True
    assert (
        repo / "gpustack_runner" / "runner.py.json"
    ).read_bytes() == orig_runner_json

    # Check outcomes for all 6 (backend, service) pairs.
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("hggc", "vllm")]["status"] == "proposed"
    assert outcomes[("hggc", "vllm")]["extra_build_args"] == {
        "VLLM_OMNI_VERSION": "0.35.0+v0.1.0.ppu2.2.1",
        "VLLM_CACHE_DIT_VERSION": "1.3.0+v0.1.0.ppu2.2.1",
    }
    assert outcomes[("hggc", "sglang")]["status"] == "proposed"
    assert outcomes[("hggc", "sglang")]["crane"]["foreign_layer_count"] == 1
    assert outcomes[("dtk", "vllm")]["status"] == "blocked"
    assert outcomes[("dtk", "vllm")]["reason_code"] == "unconfigured_dtk_pypi_index"
    assert outcomes[("dtk", "sglang")]["status"] == "proposed"
    assert outcomes[("dtk", "sglang")]["original_backend_version"] == "26.04.1"
    assert outcomes[("dtk", "sglang")]["runtime"] == "26.04"
    assert outcomes[("musa", "vllm")]["status"] == "proposed"
    assert outcomes[("musa", "vllm")]["original_backend_version"] == "5.2.0"
    assert outcomes[("musa", "vllm")]["runtime"] == "5.2"
    assert outcomes[("musa", "sglang")]["status"] == "proposed"
    assert outcomes[("musa", "sglang")]["engine_version"] == "0.5.16"
    assert "v0.5.22-dsv4" not in pr_body
    assert "v0.5.16-hygon-ph1" not in pr_body
    assert not any("/en/document_detail/9999999.html" in p for p, _ in srv.requests)

    # Mutated matrix.yaml preserves primary comments & passes validate_candidate + expand_matrix.
    new_matrix_text = (repo / "pack" / "matrix.yaml").read_text(encoding="utf-8")
    assert "# Ascend CANN" in new_matrix_text
    assert "## NVIDIA CUDA 13.2.1" in new_matrix_text
    assert "VLLM_OMNI_VERSION=0.35.0+v0.1.0.ppu2.2.1" in new_matrix_text
    assert "VLLM_CACHE_DIT_VERSION=1.3.0+v0.1.0.ppu2.2.1" in new_matrix_text
    assert "DTK_VERSION=26.04.1" in new_matrix_text
    assert "MUSA_VERSION=5.2.0" in new_matrix_text
    assert "SGLANG_VERSION=0.5.16" in new_matrix_text
    vc._validate_matrix(repo)  # noqa: SLF001

    # Verify expand_matrix.sh succeeds on mutated matrix for vllm & sglang.
    for svc in ("vllm", "sglang"):
        out_file = tmp_path / f"expand_{svc}.txt"
        exp = subprocess.run(
            ["bash", str(repo / "pack" / "expand_matrix.sh")],  # noqa: S607
            env={
                **os.environ,
                "INPUT_WORKSPACE": str(repo / "pack"),
                "INPUT_TARGET": svc,
                "INPUT_BACKEND": "all",
                "INPUT_FOR_RELEASE": "true",
                "INPUT_RUNNER_PROFILE": "normal",
                "INPUT_TEMPDIR": str(tmp_path),
                "GITHUB_OUTPUT": str(out_file),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert exp.returncode == 0, exp.stderr + exp.stdout

    # Mutated support-records.md keeps published rows intact and passes validate_candidate parser.
    new_support_text = (repo / "docs" / "support-records.md").read_text(
        encoding="utf-8",
    )
    old_published = [
        line
        for line in orig_support_text.splitlines()
        if line.endswith("| published |")
    ]
    new_published = [
        line for line in new_support_text.splitlines() if line.endswith("| published |")
    ]
    assert old_published == new_published
    assert (
        "| dtk | 26.04 | sglang | - | 0.5.18 | - | linux/amd64 | prepared |"
        in new_support_text
    )
    assert (
        "| musa | 5.2 | vllm | - | 0.28.0 | - | linux/amd64 | prepared |"
        in new_support_text
    )
    vc._parse_support_records(new_support_text)  # noqa: SLF001

    # 3. Idempotent re-run produces changed=False.
    with _RouterServer(routes) as srv2:
        sources_path2 = _rewrite_sources_to_server(tmp_path, srv2.base_url)
        exit_rerun, report_rerun, _ = mod.run_sync(
            sources_path=sources_path2,
            repo_root=repo,
            backend="all",
            dry_run=False,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_rerun == 0
    assert report_rerun["changed"] is False


def test_matrix_splicer_handles_legacy_combined_rule_split(tmp_path: Path) -> None:
    mod = _load_sync_module()
    vc = _load_validate_candidate()
    repo = _setup_repo_copy(tmp_path)
    legacy_matrix = (
        "# Header comment\n"
        "rules:\n"
        "  # Hygon DTK\n"
        '  - backend: "dtk"\n'
        "    services:\n"
        '      - "vllm"\n'
        '      - "sglang"\n'
        "    platforms:\n"
        '      - "linux/amd64"\n'
        "    args:\n"
        '      - "DTK_VERSION=26.04"\n'
        '      - "VLLM_VERSION=0.18.1"\n'
        '      - "VLLM_BASE_IMAGE=harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.18.1-ubuntu22.04-dtk26.04-py3.10"\n'
        '      - "SGLANG_VERSION=0.5.10rc0"\n'
        '      - "SGLANG_BASE_IMAGE=harbor.sourcefind.cn:5443/hcu/admin/base/sglang:0.5.10rc0-ubuntu22.04-dtk26.04-py3.10"\n'
        '      - "PACK_SQUASH=false"\n'
    )
    (repo / "pack" / "matrix.yaml").write_text(legacy_matrix, encoding="utf-8")

    crane_mock = _FakeCraneConfig(_happy_crane_images())
    crane_bin = crane_mock.write_executable(tmp_path)
    with _RouterServer(_build_happy_routes()) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="dtk",
            dry_run=False,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    assert report["changed"] is True
    updated = (repo / "pack" / "matrix.yaml").read_text(encoding="utf-8")
    assert "# Header comment" in updated
    assert "# Hygon DTK" in updated
    rules = yaml.safe_load(updated)["rules"]
    assert len(rules) == 2
    assert rules[0]["services"] == ["vllm"]
    assert "VLLM_VERSION=0.18.1" in rules[0]["args"]
    assert "PACK_SQUASH=false" in rules[0]["args"]
    assert rules[1]["services"] == ["sglang"]
    assert "SGLANG_VERSION=0.5.18" in rules[1]["args"]
    assert "PACK_SQUASH=false" in rules[1]["args"]
    vc._validate_matrix(repo)  # noqa: SLF001


# ---------------------------------------------------------------------------
# 4. FlyTiger PEP 503 Negative Cases & Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,expected_code",
    [
        ("missing_omni_for_vllm", "missing_aligned_vllm_omni"),
        ("sdk_unsupported", "missing_aligned_vllm_omni"),
        ("missing_cache_dit", "missing_aligned_cache_dit"),
        ("corrupt_sha256", "flytiger_archive_verification_failed"),
        ("python_incompatible", "incompatible_python_requirement"),
        ("missing_cache_dit_dep", "incompatible_vllm_omni_wheel_metadata"),
    ],
)
def test_flytiger_negative_cases_block_only_hggc_vllm(
    tmp_path: Path,
    case_name: str,
    expected_code: str,
) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)
    crane_images = _happy_crane_images()

    routes_kwargs: dict[str, Any] = {}
    if case_name == "missing_omni_for_vllm":
        # Only 0.33.0 in simple index, candidate is 0.35.0
        routes_kwargs["override_sdk_json"] = {"releases": []}
    elif case_name == "sdk_unsupported":
        crane_images[
            "accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/vllm:v0.35.0-ppu2.2.1-20261228"
        ]["config"] = _std_config(
            env=[
                "CUDA_SDK_VER=cuda-13.0",
                "PYTHON_VERSION=3.12.3",
                "PPU_VERSION=2.3.0",
            ],
        )
    elif case_name == "missing_cache_dit":
        routes_kwargs["omit_cache_dit"] = True
    elif case_name == "corrupt_sha256":
        routes_kwargs["corrupt_omni_sha"] = True
    elif case_name == "python_incompatible":
        routes_kwargs["omni_requires_python"] = ">=3.13"
    elif case_name == "missing_cache_dit_dep":
        routes_kwargs["omni_requires_dist"] = ["numpy>=1.26"]

    routes = _build_happy_routes(**routes_kwargs)
    if case_name == "missing_omni_for_vllm":
        sdist_033 = _make_sdist_bytes(
            dist_name="vllm-omni",
            version="0.33.0+v0.1.0.ppu2.2.1",
            requires_dist=["numpy"],
            dynamic_fields=["requires-dist"],
        )
        routes["/artifactory/api/pypi/pypi_index/simple/vllm-omni/"] = (
            200,
            {"Content-Type": "text/html"},
            (
                "<html><body>"
                f'<a href="/artifactory/api/pypi/pypi_index/packages/vllm_omni-0.33.0+v0.1.0.ppu2.2.1.tar.gz#sha256={_sha256_hex(sdist_033)}">'
                "vllm_omni-0.33.0+v0.1.0.ppu2.2.1.tar.gz</a>"
                "</body></html>"
            ).encode(),
        )

    crane_mock = _FakeCraneConfig(crane_images)
    crane_bin = crane_mock.write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("hggc", "vllm")]["status"] == "blocked"
    assert outcomes[("hggc", "vllm")]["reason_code"] == expected_code
    assert outcomes[("hggc", "sglang")]["status"] == "proposed"


# ---------------------------------------------------------------------------
# 5. Crane Gate, Runtime Resolution, Deduplication & Isolation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "failure_mode,expected_status,expected_code",
    [
        ("auth_401", "blocked", "registry_auth_required"),
        ("missing_404", "blocked", "image_not_found"),
        ("arm64_only", "blocked", "unsupported_architecture"),
        ("index_no_amd64", "blocked", "unsupported_architecture"),
        ("unknown_ppu_sdk", "blocked", "unknown_hggc_runtime_mapping"),
    ],
)
def test_crane_and_runtime_gates_fail_closed(
    tmp_path: Path,
    failure_mode: str,
    expected_status: str,
    expected_code: str,
) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)
    crane_images = _happy_crane_images()
    vllm_ref = (
        "accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/vllm:v0.35.0-ppu2.2.1-20261228"
    )
    if failure_mode == "auth_401":
        crane_images[vllm_ref]["error_exit"] = 1
        crane_images[vllm_ref]["stderr"] = "GET https://accr/v2/: UNAUTHORIZED (401)"
    elif failure_mode == "missing_404":
        crane_images.pop(vllm_ref)
    elif failure_mode == "arm64_only":
        crane_images[vllm_ref]["config"] = _std_config(
            env=["CUDA_SDK_VER=cuda-13.0", "PPU_VERSION=2.2.1"],
            arch="arm64",
        )
    elif failure_mode == "index_no_amd64":
        crane_images[vllm_ref]["manifest"] = {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": "sha256:" + ("9" * 64),
                    "size": 100,
                    "platform": {"os": "linux", "architecture": "arm64"},
                },
            ],
        }
    elif failure_mode == "unknown_ppu_sdk":
        crane_images[vllm_ref]["config"] = _std_config(
            env=["PYTHON_VERSION=3.12.3", "PPU_VERSION=9.9.0"],
        )

    crane_mock = _FakeCraneConfig(crane_images)
    crane_bin = crane_mock.write_executable(tmp_path)
    with _RouterServer(_build_happy_routes()) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("hggc", "vllm")]["status"] == expected_status
    assert outcomes[("hggc", "vllm")]["reason_code"] == expected_code
    assert outcomes[("hggc", "sglang")]["status"] == "proposed"


def test_pre_crane_rejections_via_adapter_never_call_crane(tmp_path: Path) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)
    routes = _build_happy_routes()
    routes["/en/document_detail/3180274.html"] = (
        200,
        {"Content-Type": "text/html"},
        (
            b"<html><body><table><tr><th>Image type</th><th>Image address</th></tr>"
            b"<tr><td>PPU</td><td><code>--help</code></td></tr>"
            b"<tr><td>PPU</td><td><code>evil.example.com/acc/vllm:v0.35.0</code></td></tr>"
            b"<tr><td>PPU</td><td><code>accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/sglang:v1.0.0-vanilla</code></td></tr>"
            b"</table></body></html>"
        ),
    )
    crane_mock = _FakeCraneConfig({})
    crane_bin = crane_mock.write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    assert crane_mock.recorded_calls() == []
    codes = {r["reason_code"] for r in report["security_rejections"]}
    assert codes == {
        "flag_injection_or_invalid_ref",
        "disallowed_registry_or_repo",
        "vanilla_tag_forbidden",
    }


def test_multiarch_index_selects_linux_amd64_child(tmp_path: Path) -> None:
    mod = _load_sync_module()
    child_digest = "sha256:" + ("7" * 64)
    ref = "accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/sglang:v1.0.0-ppu2.2.2-20261220"
    crane_images = {
        ref: {
            "digest": "sha256:" + ("8" * 64),
            "manifest": {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [
                    {
                        "mediaType": "application/vnd.oci.image.manifest.v1+json",
                        "digest": "sha256:" + ("6" * 64),
                        "size": 100,
                        "platform": {"os": "linux", "architecture": "arm64"},
                    },
                    {
                        "mediaType": "application/vnd.oci.image.manifest.v1+json",
                        "digest": child_digest,
                        "size": 100,
                        "platform": {"os": "linux", "architecture": "amd64"},
                    },
                ],
            },
            "children": {
                child_digest: {
                    "manifest": _std_manifest(foreign=False),
                    "config": _std_config(env=["CUDA_SDK_VER=cuda-13.0"]),
                },
            },
        },
    }
    crane_mock = _FakeCraneConfig(crane_images)
    crane_bin = crane_mock.write_executable(tmp_path)
    verifier = mod.CraneVerifier(crane_bin=str(crane_bin), timeout=10.0)
    status, code, reason, result = verifier.verify(ref, platform="linux/amd64")
    assert status == "ok", (code, reason)
    assert result is not None
    assert result.layer_count == 2
    assert result.foreign_layer_count == 0
    assert result.pinned_image_ref == f"{ref}@" + ("sha256:" + ("8" * 64))


def test_deduplication_and_patch_runtime_collision_and_downgrade(
    tmp_path: Path,
) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)
    # Isolate baseline support records and catalog from live repository version bumps.
    (repo / "docs" / "support-records.md").write_text(
        "<!-- runner-support-records:start -->\n"
        "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| hggc | 13.0 | vllm | - | 0.33.0 | - | linux/amd64 | published |\n"
        "| hggc | 13.0 | sglang | - | 0.5.23 | - | linux/amd64 | published |\n"
        "| musa | 4.3 | sglang | - | 0.5.7 | - | linux/amd64 | published |\n"
        "<!-- runner-support-records:end -->\n",
        encoding="utf-8",
    )
    (repo / "docs" / "supported-runners.md").write_text(
        "# Supported runners\n\n"
        "### T-Head HGGC\n\n"
        "| HGGC Version <br/> (Variant) | vLLM | SGLang |\n"
        "|---|---|---|\n"
        "| 13.0 | `0.33.0` | `0.5.23` |\n\n"
        "### MThreads MUSA\n\n"
        "| MUSA Version <br/> (Variant) | vLLM | SGLang |\n"
        "|---|---|---|\n"
        "| 4.3.2 | | `0.5.7` |\n",
        encoding="utf-8",
    )
    (repo / "gpustack_runner" / "runner.py.json").write_text(
        json.dumps(
            [
                {
                    "backend": "hggc",
                    "backend_version": "13.0",
                    "service": "vllm",
                    "service_version": "0.33.0",
                },
                {
                    "backend": "hggc",
                    "backend_version": "13.0",
                    "service": "sglang",
                    "service_version": "0.5.23",
                },
                {
                    "backend": "musa",
                    "backend_version": "4.3",
                    "service": "sglang",
                    "service_version": "0.5.7",
                },
            ],
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    crane_images = _happy_crane_images()

    # 1. hggc/vllm 0.33.0 is already published -> already_published
    # 2. musa/sglang 0.5.7 on 4.3.3 -> patch_runtime_tag_collision (4.3.2 published)
    # 3. hggc/sglang 0.5.15 on 13.0 -> older_than_supported_floor (0.5.23 published)
    crane_images[
        "accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/vllm:v0.33.0-ppu2.2.1-20261123"
    ] = {
        "digest": "sha256:" + ("1" * 64),
        "manifest": _std_manifest(),
        "config": _std_config(env=["CUDA_SDK_VER=cuda-13.0", "PPU_VERSION=2.2.1"]),
    }
    crane_images[
        "registry.mthreads.com/mcconline/sglang:v0.5.7-amd64-ph1-musa4.3.3"
    ] = {
        "digest": "sha256:" + ("2" * 64),
        "manifest": _std_manifest(),
        "config": _std_config(env=["MUSA_VERSION=4.3.3"]),
    }
    crane_images[
        "accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/sglang:v0.5.15-ppu2.2.1-20260901"
    ] = {
        "digest": "sha256:" + ("3" * 64),
        "manifest": _std_manifest(),
        "config": _std_config(env=["CUDA_SDK_VER=cuda-13.0", "PPU_VERSION=2.2.1"]),
    }

    routes = _build_happy_routes()
    routes["/en/document_detail/3180274.html"] = (
        200,
        {"Content-Type": "text/html"},
        (
            b"<html><body>"
            b'<a href="/en/document_detail/3190697.html">vLLM image</a>'
            b'<a href="/en/document_detail/3189671.html">SGLang image</a>'
            b"</body></html>"
        ),
    )
    routes["/en/document_detail/3190697.html"] = (
        200,
        {"Content-Type": "text/html"},
        (
            b"<html><body><table><tr><th>Image type</th><th>Image address</th></tr>"
            b"<tr><td>PPU</td><td><code>accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/vllm:v0.33.0-ppu2.2.1-20261123</code></td></tr>"
            b"</table></body></html>"
        ),
    )
    routes["/en/document_detail/3189671.html"] = (
        200,
        {"Content-Type": "text/html"},
        (
            b"<html><body><table><tr><th>Image type</th><th>Image address</th></tr>"
            b"<tr><td>PPU</td><td><code>accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/sglang:v0.5.15-ppu2.2.1-20260901</code></td></tr>"
            b"</table></body></html>"
        ),
    )
    routes["/musa/sglang/releasenotes"] = (
        200,
        {"Content-Type": "text/html"},
        (
            "<html><body><table><thead><tr><th>适用模型<th>CPU 平台<th>镜像地址"
            "<tbody><tr><td>通用<td>Intel/AMD<td><code>registry.mthreads.com/mcconline/sglang:v0.5.7-amd64-ph1-musa4.3.3</code>"
            "</table></body></html>"
        ).encode(),
    )

    crane_mock = _FakeCraneConfig(crane_images)
    crane_bin = crane_mock.write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="all",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("hggc", "vllm")]["status"] == "skipped"
    assert outcomes[("hggc", "vllm")]["reason_code"] == "already_published"
    assert outcomes[("hggc", "sglang")]["status"] == "skipped"
    assert outcomes[("hggc", "sglang")]["reason_code"] == "older_than_supported_floor"
    assert outcomes[("musa", "sglang")]["status"] == "skipped"
    assert outcomes[("musa", "sglang")]["reason_code"] == "patch_runtime_tag_collision"


def test_new_runtime_line_accepted_for_musa_sglang_same_engine(tmp_path: Path) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)
    ref = "registry.mthreads.com/mcconline/sglang:v0.5.7-amd64-ph1-musa5.2.0"
    crane_images = {
        ref: {
            "digest": "sha256:" + ("5" * 64),
            "manifest": _std_manifest(),
            "config": _std_config(env=["MUSA_VERSION=5.2.0"]),
        },
    }
    routes = _build_happy_routes()
    routes["/musa/sglang/releasenotes"] = (
        200,
        {"Content-Type": "text/html"},
        (
            "<html><body><table><thead><tr><th>适用模型<th>CPU 平台<th>镜像地址"
            f"<tbody><tr><td>通用<td>Intel/AMD<td><code>{ref}</code>"
            "</table></body></html>"
        ).encode(),
    )
    crane_mock = _FakeCraneConfig(crane_images)
    crane_bin = crane_mock.write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="musa",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("musa", "sglang")]["status"] == "proposed"
    assert outcomes[("musa", "sglang")]["runtime"] == "5.2"


def test_musa_runtime_conflict_and_unparseable_source_and_backend_isolation(
    tmp_path: Path,
) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)
    crane_images = _happy_crane_images()
    crane_images["registry.mthreads.com/mcconline/inference/vllm/vllm-openai:v0.28.0"][
        "config"
    ] = _std_config(labels={"com.mthreads.musa.runtime": "4.3"})

    routes = _build_happy_routes()
    # HTTP 500 on hggc index -> source_error for hggc, while dtk & musa continue.
    routes["/en/document_detail/3180274.html"] = (500, {}, b"internal error")

    crane_mock = _FakeCraneConfig(crane_images)
    crane_bin = crane_mock.write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="all",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("hggc", "vllm")]["status"] == "error"
    assert outcomes[("hggc", "sglang")]["status"] == "error"
    assert outcomes[("musa", "vllm")]["status"] == "blocked"
    assert outcomes[("musa", "vllm")]["reason_code"] == "musa_runtime_conflict"
    assert outcomes[("dtk", "sglang")]["status"] == "proposed"
    assert outcomes[("musa", "sglang")]["status"] == "proposed"

    # Unparseable JS-only Aliyun page -> blocked (unparseable_vendor_source).
    routes2 = _build_happy_routes()
    routes2["/en/document_detail/3180274.html"] = (
        200,
        {"Content-Type": "text/html"},
        b'<html><body><div id="app">Loading...</div></body></html>',
    )
    with _RouterServer(routes2) as srv2:
        sources_path2 = _rewrite_sources_to_server(tmp_path, srv2.base_url)
        exit_code2, report2, _ = mod.run_sync(
            sources_path=sources_path2,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code2 == 0
    outcomes2 = {(item["backend"], item["service"]): item for item in report2["items"]}
    assert outcomes2[("hggc", "vllm")]["status"] == "blocked"
    assert outcomes2[("hggc", "vllm")]["reason_code"] == "unparseable_vendor_source"


# ---------------------------------------------------------------------------
# 6. CLI & Workflow Lint Tests
# ---------------------------------------------------------------------------


def test_cli_github_output_and_summary_json(tmp_path: Path) -> None:
    repo = _setup_repo_copy(tmp_path)
    summary_file = tmp_path / "summary.json"
    pr_body_file = tmp_path / "pr_body.md"
    gh_output = tmp_path / "github_output.txt"
    # Use a loopback HTTPS URL so production UrlPolicy fails closed offline via SSRF check.
    offline_sources = _rewrite_sources_to_server(tmp_path, "https://127.0.0.1:1")

    res = subprocess.run(
        [
            sys.executable,
            str(SYNC_MODULE_PATH),
            "--sources",
            str(offline_sources),
            "--repo-root",
            str(repo),
            "--backend",
            "musa",
            "--dry-run",
            "--summary-json",
            str(summary_file),
            "--pr-body-out",
            str(pr_body_file),
            "--github-output",
            str(gh_output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert summary_file.is_file()
    assert pr_body_file.is_file()
    assert gh_output.is_file()
    gh_text = gh_output.read_text(encoding="utf-8")
    assert "changed=false\n" in gh_text
    assert "error_count=2\n" in gh_text

    bad_res = subprocess.run(
        [
            sys.executable,
            str(SYNC_MODULE_PATH),
            "--sources",
            str(tmp_path / "missing.yaml"),
            "--repo-root",
            str(repo),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_res.returncode == 2


def test_auto_sync_unsure_workflow_passes_lint_and_security_contract() -> None:
    assert WORKFLOW_PATH.is_file()
    wf_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "CI_DOCKERHUB" not in wf_text
    assert "docker/login-action" not in wf_text

    wf = yaml.safe_load(wf_text)
    assert wf["name"] == "Auto Sync Unsure"
    assert wf["permissions"] == {"contents": "read", "pull-requests": "read"}
    steps = wf["jobs"]["sync"]["steps"]
    uses_list = [s.get("uses") for s in steps if "uses" in s]
    assert "actions/checkout@v7" in uses_list
    assert "gpustack/loopwright@main" in uses_list
    assert "actions/upload-artifact@v7" in uses_list

    lw_step = next(s for s in steps if s.get("uses") == "gpustack/loopwright@main")
    assert lw_step["with"]["taskpack-path"] == ".auto-sync-unsure/taskpack.yaml"
    assert lw_step["with"]["allow-privileged-execution"] == "false"
    assert lw_step["with"]["allow-workflow-writes"] == "false"
    assert "UNSURE_MCP_EVIDENCE_DIR" in lw_step["env"]
    assert "UNSURE_CHECK_EVIDENCE_DIR" in lw_step["env"]

    lint_cmd = [sys.executable, "-B", str(LINT_WORKFLOWS_PATH), str(WORKFLOW_PATH)]
    if shutil.which("actionlint") and shutil.which("shellcheck"):
        lint_cmd.insert(3, "--require-actionlint")
    lint_res = subprocess.run(
        lint_cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert lint_res.returncode == 0, lint_res.stderr + lint_res.stdout


def test_http_fetcher_redirect_and_header_edge_cases() -> None:
    mod = _load_sync_module()
    for ipv6 in (
        "2002:0a00:0001::1",
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
        "fe80::1%lo0",
    ):
        with pytest.raises(mod.SSRFError):
            mod.check_resolved_ip(
                ipv6,
                scheme="https",
                url_policy=mod.UrlPolicy(),
                host="test.local",
            )

    routes = {
        "/no-loc": (302, {}, b""),
        "/loop": (302, {"Location": "/loop"}, b""),
        "/bad-cl": (200, {"Content-Length": "abc"}, b"hi"),
        "/huge-cl": (200, {"Content-Length": "99999"}, b"hi"),
    }
    with _RouterServer(routes) as srv:
        fetcher = mod.HttpFetcher(
            url_policy=mod.UrlPolicy(allow_loopback_http=True, max_redirects=2),
        )
        with pytest.raises(mod.SecurityError, match="missing Location"):
            fetcher.fetch_bytes(f"{srv.base_url}/no-loc", max_bytes=1024, timeout=5)
        with pytest.raises(mod.SecurityError, match="maximum redirects"):
            fetcher.fetch_bytes(f"{srv.base_url}/loop", max_bytes=1024, timeout=5)
        with pytest.raises(mod.SecurityError, match="Content-Length"):
            fetcher.fetch_bytes(f"{srv.base_url}/bad-cl", max_bytes=1024, timeout=5)
        with pytest.raises(mod.ResponseTooLargeError):
            fetcher.fetch_bytes(f"{srv.base_url}/huge-cl", max_bytes=1024, timeout=5)


def test_archive_metadata_and_crane_error_edges(tmp_path: Path) -> None:
    mod = _load_sync_module()
    with pytest.raises(mod.ArchiveVerificationError, match="extension"):
        mod.inspect_distribution_metadata(b"abc", filename="pkg.tar.bz2")
    with pytest.raises(mod.ArchiveVerificationError, match="zip"):
        mod.inspect_distribution_metadata(b"not-a-zip", filename="pkg.zip")
    with pytest.raises(mod.ArchiveVerificationError, match="zip"):
        mod.inspect_distribution_metadata(b"not-a-zip", filename="pkg.whl")
    with pytest.raises(mod.ArchiveVerificationError, match=r"tar\.gz"):
        mod.inspect_distribution_metadata(b"not-a-tar", filename="pkg.tar.gz")

    bad_utf8_buf = io.BytesIO()
    with zipfile.ZipFile(bad_utf8_buf, "w") as zf:
        zf.writestr("pkg-1.0.dist-info/METADATA", b"\xff\xfe")
    with pytest.raises(mod.ArchiveVerificationError, match="UTF-8"):
        mod.inspect_distribution_metadata(
            bad_utf8_buf.getvalue(),
            filename="pkg-1.0-py3-none-any.whl",
        )

    missing_name_buf = io.BytesIO()
    with zipfile.ZipFile(missing_name_buf, "w") as zf:
        zf.writestr("pkg-1.0.dist-info/METADATA", b"Metadata-Version: 2.1\n")
    with pytest.raises(mod.ArchiveVerificationError, match="Name or Version"):
        mod.inspect_distribution_metadata(
            missing_name_buf.getvalue(),
            filename="pkg-1.0-py3-none-any.whl",
        )

    # Crane missing binary, timeout, malformed JSON, and unreachable error.
    missing_crane = mod.CraneVerifier(crane_bin="definitely-nonexistent-crane-bin")
    st, code, _, _ = missing_crane.verify("accr-registry.cn/acc/vllm:v1")
    assert (st, code) == ("error", "crane_missing")

    slow_crane = tmp_path / "slow_crane"
    slow_crane.write_text("#!/bin/sh\nsleep 2\n", encoding="utf-8")
    slow_crane.chmod(0o755)
    st_t, code_t, _, _ = mod.CraneVerifier(
        crane_bin=str(slow_crane),
        timeout=0.1,
    ).verify("accr-registry.cn/acc/vllm:v1")
    assert (st_t, code_t) == ("error", "registry_unreachable")

    bad_json_crane = tmp_path / "bad_json_crane"
    bad_json_crane.write_text("#!/bin/sh\necho '{bad'\n", encoding="utf-8")
    bad_json_crane.chmod(0o755)
    st_j, code_j, _, _ = mod.CraneVerifier(crane_bin=str(bad_json_crane)).verify(
        "accr-registry.cn/acc/vllm:v1",
    )
    assert (st_j, code_j) == ("error", "malformed_manifest")


def test_adapters_overlays_and_mutation_edge_cases(tmp_path: Path) -> None:
    mod = _load_sync_module()
    cfg = mod.load_sources_config(SOURCES_YAML_PATH)
    fetcher = mod.HttpFetcher(url_policy=mod.UrlPolicy(allow_loopback_http=True))
    assert (
        mod.DtkLmcacheGate(cfg.defaults, fetcher)
        .verify(
            policy={"pypi_index_url": None, "block_when_unconfigured": False},
        )
        .status
        == "ok"
    )
    with pytest.raises(mod.SyncUnsureError, match="requires defaults and fetcher"):
        mod.DtkLmcacheGate().verify(
            policy={"pypi_index_url": "https://pypi.example.com/simple/"},
        )

    # FlyTiger verifier missing PPU SDK + 404 generic index + metadata Name mismatch.
    res_no_sdk = mod.FlytigerPypiVerifier(cfg.defaults, fetcher).verify(
        policy=cfg.sources[0].service_policies["vllm"]["overlay_verifier"],
        engine_version="0.35.0",
        runtime=mod.ResolvedRuntime("13.0", "13.0", None, "3.12", "13.0"),
    )
    assert (res_no_sdk.status, res_no_sdk.reason_code) == (
        "blocked",
        "missing_ppu_sdk_version",
    )

    mismatched_whl = _make_wheel_bytes(
        dist_name="wrong-pkg",
        version="0.35.0+v0.1.0.ppu2.2.1",
    )
    cache_whl = _make_wheel_bytes(
        dist_name="cache-dit",
        version="1.3.0+v0.1.0.ppu2.2.1",
    )
    with _RouterServer(
        {
            "/simple/vllm-omni/": (
                200,
                {"Content-Type": "text/html"},
                b'<a href="/pkgs/vllm_omni-0.35.0+v0.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl">vllm_omni</a>',
            ),
            "/simple/cache-dit/": (
                200,
                {"Content-Type": "text/html"},
                b'<a href="/pkgs/cache_dit-1.3.0+v0.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl">cache_dit</a>',
            ),
            "/pkgs/vllm_omni-0.35.0+v0.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl": (
                200,
                {},
                mismatched_whl,
            ),
            "/pkgs/cache_dit-1.3.0+v0.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl": (
                200,
                {},
                cache_whl,
            ),
        },
    ) as srv:
        ov_res = mod.FlytigerPypiVerifier(cfg.defaults, fetcher).verify(
            policy={
                "simple_index_url": f"{srv.base_url}/simple/",
                "generic_base_url": f"{srv.base_url}/generic/",
                "packages": cfg.sources[0].service_policies["vllm"]["overlay_verifier"][
                    "packages"
                ],
            },
            engine_version="0.35.0",
            runtime=mod.ResolvedRuntime("13.0", "13.0", "2.2.1", "3.12", "13.0"),
        )
        assert (ov_res.status, ov_res.reason_code) == (
            "blocked",
            "flytiger_archive_verification_failed",
        )

    # Support-records placement inserts vllm before existing sglang row & protects published rows.
    base_support = (
        "<!-- runner-support-records:start -->\n"
        "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| dtk | 26.04 | sglang | - | 0.5.18 | - | linux/amd64 | published |\n"
        "<!-- runner-support-records:end -->\n"
    )
    prop = mod.VerifiedProposal(
        backend="dtk",
        service="vllm",
        runtime_mm="26.04",
        original_backend_version="26.04",
        engine_version="0.28.1",
        python_mm="3.12",
        pinned_image_ref="harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.28.1@sha256:"
        + "a" * 64,
        extra_build_args={},
        provenance_url="https://github.com/HYGON-AI/inference-cookbook-das",
        crane=mod.CraneResult(
            image_ref="harbor",
            pinned_image_ref="harbor@sha256:" + "a" * 64,
            digest="sha256:" + "a" * 64,
            platform="linux/amd64",
            os="linux",
            architecture="amd64",
            env_map={},
            labels_map={},
            layer_count=1,
            foreign_layer_count=0,
            url_layer_count=0,
        ),
    )
    updated_sup = mod.update_support_records_md(base_support, [prop])
    assert updated_sup.index("| dtk | 26.04 | vllm |") < updated_sup.index(
        "| dtk | 26.04 | sglang |",
    )

    with pytest.raises(mod.MutationValidationError, match=r"major\.minor"):
        mod.update_support_records_md(
            base_support,
            [
                mod.VerifiedProposal(
                    **{**prop.__dict__, "runtime_mm": "26.04.1"},
                ),
            ],
        )

    with pytest.raises(mod.MutationValidationError, match="no rule"):
        mod.update_matrix_yaml(
            'rules:\n  - backend: "cuda"\n    services: ["vllm"]\n',
            [prop],
        )

    # MUSA Python label & missing runtime coverage + in-process main() CLI test.
    musa_src = next(
        s for s in cfg.sources if s.backend == "musa" and s.services == ("vllm",)
    )
    st_miss, code_miss, _, _ = mod.resolve_runtime_and_python(
        musa_src,
        mod.RawCandidate(
            "musa_vllm_github",
            "musa",
            "vllm",
            "r:v1",
            "1.0.0",
            None,
            None,
            None,
            "https://x",
        ),
        mod.CraneResult(
            "r:v1",
            "r:v1@sha256:" + "a" * 64,
            "sha256:" + "a" * 64,
            "linux/amd64",
            "linux",
            "amd64",
            {},
            {"com.mthreads.python.version": "py310"},
            1,
            0,
            0,
        ),
    )
    assert (st_miss, code_miss) == ("blocked", "missing_musa_runtime_version")

    with pytest.raises(mod.SyncUnsureError, match="unsafe character"):
        mod._write_github_output(tmp_path / "bad_gh", [("changed", "true\nbad")])  # noqa: SLF001

    repo = _setup_repo_copy(tmp_path)
    offline_sources = _rewrite_sources_to_server(tmp_path, "https://127.0.0.1:1")
    rc = mod.main(
        [
            "--sources",
            str(offline_sources),
            "--repo-root",
            str(repo),
            "--backend",
            "musa",
            "--dry-run",
            "--summary-json",
            str(tmp_path / "sum.json"),
            "--pr-body-out",
            str(tmp_path / "body.md"),
            "--github-output",
            str(tmp_path / "out.txt"),
        ],
    )
    assert rc == 0
    assert (
        mod.main(
            ["--sources", str(tmp_path / "missing.yaml"), "--repo-root", str(repo)],
        )
        == 2
    )

    # HGGC child 404 resilience & non-table code-block fallback.
    routes = _build_happy_routes()
    routes["/en/document_detail/3180274.html"] = (
        200,
        {"Content-Type": "text/html"},
        (
            b"<html><head><title>SGLang v0.5.17</title></head><body>"
            b'<a href="/en/document_detail/4040404.html">SGLang image 404</a>'
            b"<pre>docker pull egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun/sglang:v0.5.24-ppu2.2.1-20261201</pre>"
            b"</body></html>"
        ),
    )
    with _RouterServer(routes) as srv:
        hggc_src = next(s for s in cfg.sources if s.backend == "hggc")
        hggc_local = mod.SourceConfig(
            **{
                **hggc_src.__dict__,
                "urls": (f"{srv.base_url}/en/document_detail/3180274.html",),
                "follow_links": mod.FollowLinksConfig(
                    url_regex=re.compile(
                        rf"\A{re.escape(srv.base_url)}/en/document_detail/[0-9]+\.html\Z",
                    ),
                    title_regex=hggc_src.follow_links.title_regex,
                    max_child_pages=5,
                ),
            },
        )
        out = mod.HggcAliyunPpuAdapter().extract(hggc_local, cfg.defaults, fetcher)
        assert any(c.engine_version == "0.5.24" for c in out.candidates)
        assert any("404" in note for note in out.notes)


def test_remaining_guard_paths_and_cli_exit_3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)
    cfg = mod.load_sources_config(SOURCES_YAML_PATH)

    # Streaming body exceeding max_bytes without Content-Length header.
    with _RouterServer(
        {"/stream": (200, {"Content-Type": "text/plain"}, b"X" * 2048)},
    ) as srv:
        # Force Content-Length omission by using raw handler behavior or testing chunked read.
        fetcher = mod.HttpFetcher(url_policy=mod.UrlPolicy(allow_loopback_http=True))
        with pytest.raises(mod.ResponseTooLargeError):
            fetcher.fetch_bytes(f"{srv.base_url}/stream", max_bytes=100, timeout=5)

    # MusaGithubReleases invalid JSON / non-array JSON.
    musa_src = next(s for s in cfg.sources if s.id == "musa_vllm_github")
    with _RouterServer(
        {
            "/badjson": (200, {}, b"{not json"),
            "/notarray": (200, {}, b'{"tag": "v1"}'),
        },
    ) as srv:
        fetcher = mod.HttpFetcher(url_policy=mod.UrlPolicy(allow_loopback_http=True))
        bad_src = mod.SourceConfig(
            **{**musa_src.__dict__, "urls": (f"{srv.base_url}/badjson",)},
        )
        with pytest.raises(mod.SyncUnsureError, match="invalid GitHub Releases JSON"):
            mod.MusaGithubReleasesAdapter().extract(bad_src, cfg.defaults, fetcher)
        obj_src = mod.SourceConfig(
            **{**musa_src.__dict__, "urls": (f"{srv.base_url}/notarray",)},
        )
        with pytest.raises(mod.SyncUnsureError, match="JSON array"):
            mod.MusaGithubReleasesAdapter().extract(obj_src, cfg.defaults, fetcher)

    # Matrix validator rejects -vanilla, duplicate keys, invalid keys, and non-mapping root.
    with pytest.raises(mod.MutationValidationError, match="-vanilla"):
        mod._validate_mutated_matrix(  # noqa: SLF001
            'rules:\n  - backend: "dtk"\n    services: ["vllm"]\n    args: ["VLLM_BASE_IMAGE=foo:1-vanilla"]\n',
        )
    with pytest.raises(mod.MutationValidationError, match="duplicate arg"):
        mod._validate_mutated_matrix(  # noqa: SLF001
            'rules:\n  - backend: "dtk"\n    services: ["vllm"]\n    args: ["A=1", "A=2"]\n',
        )
    with pytest.raises(mod.MutationValidationError, match="invalid keys"):
        mod._validate_mutated_matrix(  # noqa: SLF001
            'rules:\n  - backend: "dtk"\n    services: ["vllm"]\n    extra: true\n',
        )
    with pytest.raises(mod.MutationValidationError, match="top-level"):
        mod._validate_mutated_matrix('["not-a-dict"]\n')  # noqa: SLF001

    # update_support_records_md protects published rows against tampering.
    support_base = (
        "<!-- runner-support-records:start -->\n"
        "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| hggc | 13.0 | vllm | - | 0.33.0 | - | linux/amd64 | published |\n"
        "<!-- runner-support-records:end -->\n"
    )
    monkeypatch.setattr(
        mod,
        "_insert_support_row",
        lambda text, _p: text.replace("published", "prepared"),
    )
    prop = mod.VerifiedProposal(
        backend="hggc",
        service="vllm",
        runtime_mm="13.0",
        original_backend_version="13.0",
        engine_version="0.35.0",
        python_mm="3.12",
        pinned_image_ref="accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/vllm:v0.35.0@sha256:"
        + "a" * 64,
        extra_build_args={},
        provenance_url="https://help.aliyun.com/en/document_detail/3190697.html",
        crane=mod.CraneResult(
            "x",
            "x@sha256:" + "a" * 64,
            "sha256:" + "a" * 64,
            "linux/amd64",
            "linux",
            "amd64",
            {},
            {},
            1,
            0,
            0,
        ),
    )
    with pytest.raises(mod.MutationValidationError, match="altered or removed"):
        mod.update_support_records_md(support_base, [prop])

    # CLI exit code 3 on MutationValidationError.
    def _raise_mut(**_kwargs: Any) -> tuple[int, dict[str, Any], str]:
        msg = "bad mutation"
        raise mod.MutationValidationError(msg)

    monkeypatch.setattr(mod, "run_sync", _raise_mut)
    assert (
        mod.main(["--sources", str(SOURCES_YAML_PATH), "--repo-root", str(repo)]) == 3
    )

    # Flavor preservation in _render_yaml_rule.
    rendered = mod._render_yaml_rule(  # noqa: SLF001
        {
            "backend": "cann",
            "flavor": "openeuler",
            "services": ["vllm"],
            "platforms": ["linux/amd64"],
            "args": ["CANN_VERSION=9.3.0"],
        },
    )
    assert '    flavor: "openeuler"' in rendered

    # Crane child manifest 404, digest error, and config malformed JSON.
    c1_dir = tmp_path / "c1"
    c1_dir.mkdir()
    c1_bin = _FakeCraneConfig(
        {
            "accr-registry.cn/acc/vllm:idx": {
                "digest": "sha256:" + "1" * 64,
                "manifest": {
                    "schemaVersion": 2,
                    "manifests": [
                        {
                            "digest": "sha256:" + "9" * 64,
                            "platform": {"os": "linux", "architecture": "amd64"},
                        },
                    ],
                },
            },
        },
    ).write_executable(c1_dir)
    st_c, code_c, _, _ = mod.CraneVerifier(crane_bin=str(c1_bin)).verify(
        "accr-registry.cn/acc/vllm:idx",
    )
    assert (st_c, code_c) == ("blocked", "image_not_found")

    c2_dir = tmp_path / "c2"
    c2_dir.mkdir()
    c2_bin = _FakeCraneConfig(
        {
            "accr-registry.cn/acc/vllm:badcfg": {
                "digest": "not-a-sha256",
                "manifest": _std_manifest(),
                "config": {},
            },
        },
    ).write_executable(c2_dir)
    st_d, code_d, _, _ = mod.CraneVerifier(crane_bin=str(c2_bin)).verify(
        "accr-registry.cn/acc/vllm:badcfg",
    )
    assert (st_d, code_d) == ("error", "malformed_digest")


# ---------------------------------------------------------------------------
# 7. Review Fix Regression Tests (F2, F3, F4, F6, F7, F8)
# ---------------------------------------------------------------------------


def _make_loopback_tls_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> ssl.SSLContext:
    openssl_bin = shutil.which("openssl")
    assert openssl_bin is not None
    cert_path = tmp_path / "loopback_cert.pem"
    key_path = tmp_path / "loopback_key.pem"
    subprocess.run(
        [
            openssl_bin,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    monkeypatch.setenv("SSL_CERT_FILE", str(cert_path))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    return ctx


def test_f2_non_pep440_external_versions_never_crash(tmp_path: Path) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)

    # 1. Non-PEP-440 PPU SDK cell in HGGC page must not crash hggc sync.
    routes = _build_happy_routes()
    routes["/en/document_detail/3180274.html"] = (
        200,
        {"Content-Type": "text/html"},
        (
            b"<html><body>"
            b'<a href="/en/document_detail/3189671.html">SGLang v1.0.0 image release notes</a>'
            b'<a href="/en/document_detail/3172891.html">SGLang v0.5.17 image release notes</a>'
            b"</body></html>"
        ),
    )
    routes["/en/document_detail/3172891.html"] = (
        200,
        {"Content-Type": "text/html"},
        (
            b"<html><head><title>SGLang v0.5.17</title></head><body>"
            b"<table><tr><th>Image type</th><th>Image address</th></tr>"
            b"<tr><td>PPU</td><td><code>egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun/inference-xpu-pytorch-opt:v0.5.17_abc123_20261015</code></td></tr>"
            b"</table>"
            b"<table><tr><th>Component</th><th>Version</th></tr>"
            b"<tr><td>SGLang</td><td>0.5.17</td></tr>"
            b"<tr><td>PPU SDK</td><td>2.2.1 (build 20261230)</td></tr>"
            b"</table></body></html>"
        ),
    )
    crane_mock = _FakeCraneConfig(_happy_crane_images())
    crane_bin = crane_mock.write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("hggc", "sglang")]["status"] == "proposed"

    # 2. Malformed Version in FlyTiger METADATA settles ONLY hggc/vllm as blocked.
    bad_ver_whl = _make_wheel_bytes(
        dist_name="vllm-omni",
        version="not-a-version",
        requires_dist=["cache-dit==1.5.0"],
    )
    routes_bad_meta = _build_happy_routes(omni_direct_wheel=True)
    bad_sha = _sha256_hex(bad_ver_whl)
    whl_href = (
        "/artifactory/api/pypi/pypi_index/packages/"
        "vllm_omni-0.35.0+v0.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl"
    )
    routes_bad_meta["/artifactory/api/pypi/pypi_index/simple/vllm-omni/"] = (
        200,
        {"Content-Type": "text/html"},
        (
            "<html><body>"
            f'<a href="{whl_href}#sha256={bad_sha}">'
            "vllm_omni-0.35.0+v0.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl</a>"
            "</body></html>"
        ).encode(),
    )
    routes_bad_meta[whl_href] = (
        200,
        {"Content-Type": "application/octet-stream"},
        bad_ver_whl,
    )
    with _RouterServer(routes_bad_meta) as srv_bad:
        sources_bad = _rewrite_sources_to_server(tmp_path, srv_bad.base_url)
        exit_bad, report_bad, _ = mod.run_sync(
            sources_path=sources_bad,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_bad == 0
    outcomes_bad = {
        (item["backend"], item["service"]): item for item in report_bad["items"]
    }
    assert outcomes_bad[("hggc", "vllm")]["status"] == "blocked"
    assert (
        outcomes_bad[("hggc", "vllm")]["reason_code"]
        == "flytiger_archive_verification_failed"
    )
    assert outcomes_bad[("hggc", "sglang")]["status"] == "proposed"

    # 3. Malformed catalog service_version does not crash SupportIndex.from_repo.
    catalog_path = repo / "gpustack_runner" / "runner.py.json"
    catalog_data = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog_data.append(
        {
            "backend": "hggc",
            "backend_version": "13.0",
            "service": "vllm",
            "service_version": "not-a-pep440-version",
        },
    )
    catalog_path.write_text(json.dumps(catalog_data), encoding="utf-8")
    idx = mod.SupportIndex.from_repo(repo)
    assert ("hggc", "vllm") in idx.active_by_pair


def test_f3_unparsed_allowlisted_tags_block_cleanly_without_0_0_0_or_outranking(
    tmp_path: Path,
) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)

    # Strip all dtk/sglang floor records from repo copy to verify NO prior floor still blocks.
    (repo / "docs" / "support-records.md").write_text(
        "<!-- runner-support-records:start -->\n"
        "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "<!-- runner-support-records:end -->\n",
        encoding="utf-8",
    )
    (repo / "docs" / "supported-runners.md").write_text(
        "### NVIDIA CUDA\n| Runtime | vLLM |\n| --- | --- |\n| 13.2 | `0.36.0` |\n",
        encoding="utf-8",
    )
    (repo / "gpustack_runner" / "runner.py.json").write_text("[]\n", encoding="utf-8")
    (repo / "pack" / "matrix.yaml").write_text(
        'rules:\n  - backend: "dtk"\n    services: ["vllm"]\n  - backend: "dtk"\n    services: ["sglang"]\n',
        encoding="utf-8",
    )

    routes = _build_happy_routes()
    routes["/hygon/docker_images.md"] = (
        200,
        {"Content-Type": "text/markdown"},
        (
            "| 框架 | 推荐镜像 |\n"
            "| --- | --- |\n"
            "| SGLang | `harbor.sourcefind.cn:5443/hcu/admin/base/sglang:0.5.12-ubuntu22.04-dtk27.04-py3.10-fp8` |\n"
        ).encode(),
    )
    crane_mock = _FakeCraneConfig({})
    crane_bin = crane_mock.write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="dtk",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    assert report["changed"] is False
    assert crane_mock.recorded_calls() == []
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("dtk", "sglang")]["status"] == "blocked"
    assert outcomes[("dtk", "sglang")]["reason_code"] == "unparseable_vendor_source"
    assert "0.0.0" not in json.dumps(report)

    # Allowlisted non-mainline hggc table token must NOT outrank a valid code-block candidate.
    repo2 = _setup_repo_copy(tmp_path / "r2")
    routes2 = _build_happy_routes()
    routes2["/en/document_detail/3180274.html"] = (
        200,
        {"Content-Type": "text/html"},
        (
            b"<html><head><title>SGLang release notes</title></head><body>"
            b"<table><tr><th>Image type</th><th>Image address</th></tr>"
            b"<tr><td>PPU</td><td><code>accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/sglang:fp8-preview</code></td></tr>"
            b"</table>"
            b"<pre>docker pull accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/sglang:v1.0.0-ppu2.2.2-20261220</pre>"
            b"</body></html>"
        ),
    )
    crane_mock2 = _FakeCraneConfig(_happy_crane_images())
    crane_bin2 = crane_mock2.write_executable(tmp_path / "r2")
    with _RouterServer(routes2) as srv2:
        sources_path2 = _rewrite_sources_to_server(tmp_path / "r2", srv2.base_url)
        exit2, report2, _ = mod.run_sync(
            sources_path=sources_path2,
            repo_root=repo2,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin2),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit2 == 0
    outcomes2 = {(item["backend"], item["service"]): item for item in report2["items"]}
    assert outcomes2[("hggc", "sglang")]["status"] == "proposed"
    assert outcomes2[("hggc", "sglang")]["engine_version"] == "1.0.0"


def test_f4_corrupt_tier2_flytiger_wheel_blocks_only_hggc_vllm(
    tmp_path: Path,
) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)
    routes = _build_happy_routes()
    tier2_path = (
        "/artifactory/pypi_generic/vllm_omni/0.35.0+v0.1.0.ppu2.2.1/"
        "vllm_omni-0.35.0+cu130ubuntu2404oe-cp312-cp312-linux_x86_64.whl"
    )
    routes[tier2_path] = (
        200,
        {"Content-Type": "application/octet-stream"},
        b"truncated-not-a-zip-wheel",
    )
    crane_mock = _FakeCraneConfig(_happy_crane_images())
    crane_bin = crane_mock.write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("hggc", "vllm")]["status"] == "blocked"
    assert (
        outcomes[("hggc", "vllm")]["reason_code"]
        == "flytiger_archive_verification_failed"
    )
    assert outcomes[("hggc", "sglang")]["status"] == "proposed"


def test_f6_flytiger_cross_version_sdk_bleed_and_exact_match_fallback(
    tmp_path: Path,
) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)
    crane_images = _happy_crane_images()

    # 1. Older 0.33.0 marks 2.2.1 unsupported, while 0.35.0 marks 2.2.1 supported.
    override_json = {
        "releases": [
            {
                "version": "0.33.0",
                "sub_version": "0.33.0+v0.1.0.ppu2.2.1",
                "cuda": "cu130",
                "python": "cp312",
                "filename": "vllm_omni-0.33.0+cu130ubuntu2404oe-cp312-cp312-linux_x86_64.whl",
                "url": "0.33.0+v0.1.0.ppu2.2.1/vllm_omni-0.33.0+cu130ubuntu2404oe-cp312-cp312-linux_x86_64.whl",
                "sdk": {
                    "2.2.1": {
                        "supported": ["2.2.0"],
                        "unsupported": ["2.2.1"],
                    },
                },
            },
            {
                "version": "0.35.0",
                "sub_version": "0.35.0+v0.1.0.ppu2.2.1",
                "cuda": "cu130",
                "python": "cp312",
                "filename": "vllm_omni-0.35.0+cu130ubuntu2404oe-cp312-cp312-linux_x86_64.whl",
                "url": "0.35.0+v0.1.0.ppu2.2.1/vllm_omni-0.35.0+cu130ubuntu2404oe-cp312-cp312-linux_x86_64.whl",
                "sdk": {
                    "2.2.1": {
                        "supported": ["2.2.0", "2.2.1"],
                        "unsupported": ["2.3.0"],
                    },
                },
            },
        ],
    }
    routes = _build_happy_routes(override_sdk_json=override_json)
    crane_mock = _FakeCraneConfig(crane_images)
    crane_bin = crane_mock.write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("hggc", "vllm")]["status"] == "proposed"

    # 2. Brand-new exact-match SDK 2.3.0 absent from 0.33.0's sdk dict succeeds.
    omni_230 = _make_wheel_bytes(
        dist_name="vllm-omni",
        version="0.35.0+v0.1.0.ppu2.3.0",
        requires_dist=["cache-dit==1.5.0"],
    )
    cd_230 = _make_wheel_bytes(
        dist_name="cache-dit",
        version="1.3.0+v0.1.0.ppu2.3.0",
    )
    vllm_ref = (
        "accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/vllm:v0.35.0-ppu2.2.1-20261228"
    )
    crane_images[vllm_ref]["config"] = _std_config(
        env=[
            "HGGC_VERSION=13.0",
            "PYTHON_VERSION=3.12.3",
            "PPU_VERSION=2.3.0",
        ],
    )
    routes_230 = _build_happy_routes(override_sdk_json=override_json)
    routes_230["/artifactory/api/pypi/pypi_index/simple/vllm-omni/"] = (
        200,
        {"Content-Type": "text/html"},
        (
            "<html><body>"
            f'<a href="/artifactory/api/pypi/pypi_index/packages/vllm_omni-0.35.0+v0.1.0.ppu2.3.0-cp312-cp312-linux_x86_64.whl#sha256={_sha256_hex(omni_230)}">'
            "vllm_omni-0.35.0+v0.1.0.ppu2.3.0-cp312-cp312-linux_x86_64.whl</a>"
            "</body></html>"
        ).encode(),
    )
    routes_230[
        "/artifactory/api/pypi/pypi_index/packages/vllm_omni-0.35.0+v0.1.0.ppu2.3.0-cp312-cp312-linux_x86_64.whl"
    ] = (200, {"Content-Type": "application/octet-stream"}, omni_230)
    routes_230["/artifactory/api/pypi/pypi_index/simple/cache-dit/"] = (
        200,
        {"Content-Type": "text/html"},
        (
            "<html><body>"
            f'<a href="/artifactory/api/pypi/pypi_index/packages/cache_dit-1.3.0+v0.1.0.ppu2.3.0-cp312-cp312-linux_x86_64.whl#sha256={_sha256_hex(cd_230)}">'
            "cache_dit-1.3.0+v0.1.0.ppu2.3.0-cp312-cp312-linux_x86_64.whl</a>"
            "</body></html>"
        ).encode(),
    )
    routes_230[
        "/artifactory/api/pypi/pypi_index/packages/cache_dit-1.3.0+v0.1.0.ppu2.3.0-cp312-cp312-linux_x86_64.whl"
    ] = (200, {"Content-Type": "application/octet-stream"}, cd_230)
    c230_dir = tmp_path / "c230"
    c230_dir.mkdir()
    crane_bin_230 = _FakeCraneConfig(crane_images).write_executable(c230_dir)
    with _RouterServer(routes_230) as srv2:
        sources_path2 = _rewrite_sources_to_server(c230_dir, srv2.base_url)
        exit2, report2, _ = mod.run_sync(
            sources_path=sources_path2,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin_230),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit2 == 0
    outcomes2 = {(item["backend"], item["service"]): item for item in report2["items"]}
    assert outcomes2[("hggc", "vllm")]["status"] == "proposed"
    assert outcomes2[("hggc", "vllm")]["extra_build_args"] == {
        "VLLM_OMNI_VERSION": "0.35.0+v0.1.0.ppu2.3.0",
        "VLLM_CACHE_DIT_VERSION": "1.3.0+v0.1.0.ppu2.3.0",
    }


@pytest.mark.parametrize("ext", [".tgz", ".zip"])
def test_f6_pep503_tgz_and_zip_sdists_parsed_and_verified(
    tmp_path: Path,
    ext: str,
) -> None:
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)
    maker = _make_sdist_bytes if ext == ".tgz" else _make_zip_sdist_bytes
    omni_sdist = maker(
        dist_name="vllm-omni",
        version="0.35.0+v0.1.0.ppu2.2.1",
        requires_dist=["numpy"],
        dynamic_fields=["requires-dist"],
    )
    routes = _build_happy_routes()
    pkg_path = f"/artifactory/api/pypi/pypi_index/packages/vllm_omni-0.35.0+v0.1.0.ppu2.2.1{ext}"
    routes["/artifactory/api/pypi/pypi_index/simple/vllm-omni/"] = (
        200,
        {"Content-Type": "text/html"},
        (
            "<html><body>"
            f'<a href="{pkg_path}#sha256={_sha256_hex(omni_sdist)}" data-requires-python=">=3.12">'
            f"vllm_omni-0.35.0+v0.1.0.ppu2.2.1{ext}</a>"
            "</body></html>"
        ).encode(),
    )
    routes[pkg_path] = (200, {"Content-Type": "application/octet-stream"}, omni_sdist)

    crane_bin = _FakeCraneConfig(_happy_crane_images()).write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("hggc", "vllm")]["status"] == "proposed"


@pytest.mark.parametrize(
    "bad_zip_kind",
    [
        "zip_traversal_dotdot",
        "zip_traversal_abs",
        "zip_symlink_pkg_info",
        "zip_member_bomb",
        "zip_oversized_pkg_info",
    ],
)
def test_f6_malicious_zip_sdist_rejected_as_blocked(
    tmp_path: Path,
    bad_zip_kind: str,
) -> None:
    mod = _load_sync_module()
    if bad_zip_kind == "zip_traversal_dotdot":
        data = _make_zip_sdist_bytes(
            dist_name="vllm-omni",
            version="0.35.0",
            pkg_info_path="../PKG-INFO",
        )
    elif bad_zip_kind == "zip_traversal_abs":
        data = _make_zip_sdist_bytes(
            dist_name="vllm-omni",
            version="0.35.0",
            pkg_info_path="/etc/PKG-INFO",
        )
    elif bad_zip_kind == "zip_symlink_pkg_info":
        data = _make_zip_sdist_bytes(
            dist_name="vllm-omni",
            version="0.35.0",
            symlink_pkg_info=True,
        )
    elif bad_zip_kind == "zip_member_bomb":
        data = _make_zip_sdist_bytes(
            dist_name="vllm-omni",
            version="0.35.0",
            extra_dummy_entries=520,
        )
    else:
        data = _make_zip_sdist_bytes(
            dist_name="vllm-omni",
            version="0.35.0",
            metadata_padding_bytes=2048,
        )

    expected_pattern = {
        "zip_traversal_dotdot": "unsafe",
        "zip_traversal_abs": "unsafe",
        "zip_symlink_pkg_info": "symlink|non-regular",
        "zip_member_bomb": "member limit",
        "zip_oversized_pkg_info": "exceeds cap",
    }[bad_zip_kind]
    with pytest.raises(mod.ArchiveVerificationError, match=expected_pattern):
        mod.inspect_distribution_metadata(
            data,
            filename="vllm_omni-0.35.0.zip",
            max_metadata_bytes=1024,
        )

    # Also confirm FlyTiger settles malicious zip sdist cleanly as blocked.
    repo = _setup_repo_copy(tmp_path)
    routes = _build_happy_routes()
    pkg_path = (
        "/artifactory/api/pypi/pypi_index/packages/vllm_omni-0.35.0+v0.1.0.ppu2.2.1.zip"
    )
    routes["/artifactory/api/pypi/pypi_index/simple/vllm-omni/"] = (
        200,
        {"Content-Type": "text/html"},
        (
            "<html><body>"
            f'<a href="{pkg_path}#sha256={_sha256_hex(data)}">'
            "vllm_omni-0.35.0+v0.1.0.ppu2.2.1.zip</a>"
            "</body></html>"
        ).encode(),
    )
    routes[pkg_path] = (200, {"Content-Type": "application/octet-stream"}, data)
    crane_bin = _FakeCraneConfig(_happy_crane_images()).write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("hggc", "vllm")]["status"] == "blocked"
    assert (
        outcomes[("hggc", "vllm")]["reason_code"]
        == "flytiger_archive_verification_failed"
    )


def test_f7_dtk_lmcache_gate_https_loopback_positive_and_negative(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_sync_module()
    vc = _load_validate_candidate()
    ssl_ctx = _make_loopback_tls_server(tmp_path, monkeypatch)

    # 1. Positive: configured HTTPS loopback pypi_index_url verifies lmcache & emits matrix args.
    repo = _setup_repo_copy(tmp_path)
    lmcache_whl = _make_wheel_bytes(
        dist_name="lmcache",
        version="0.5.0+dtk2610",
        requires_python=">=3.10",
    )
    whl_path = "/packages/lmcache-0.5.0+dtk2610-cp312-cp312-linux_x86_64.whl"
    pypi_routes = {
        "/simple/lmcache/": (
            200,
            {"Content-Type": "text/html"},
            (
                "<html><body>"
                f'<a href="{whl_path}#sha256={_sha256_hex(lmcache_whl)}" data-requires-python=">=3.10">'
                "lmcache-0.5.0+dtk2610-cp312-cp312-linux_x86_64.whl</a>"
                "</body></html>"
            ).encode(),
        ),
        whl_path: (200, {"Content-Type": "application/octet-stream"}, lmcache_whl),
    }
    crane_bin = _FakeCraneConfig(_happy_crane_images()).write_executable(tmp_path)
    with _RouterServer(pypi_routes, ssl_context=ssl_ctx) as pypi_srv:
        dtk_pypi_url = f"{pypi_srv.base_url}/simple/"
        with _RouterServer(_build_happy_routes()) as doc_srv:
            sources_path = _rewrite_sources_to_server(
                tmp_path,
                doc_srv.base_url,
                dtk_pypi_url=dtk_pypi_url,
            )
            exit_code, report, _ = mod.run_sync(
                sources_path=sources_path,
                repo_root=repo,
                backend="dtk",
                dry_run=False,
                crane_bin=str(crane_bin),
                url_policy=mod.UrlPolicy(allow_loopback_http=True),
            )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("dtk", "vllm")]["status"] == "proposed"
    assert outcomes[("dtk", "vllm")]["extra_build_args"] == {
        "DTK_PYPI_INDEX": dtk_pypi_url,
        "VLLM_LMCACHE_VERSION": "0.5.0+dtk2610",
    }
    matrix_text = (repo / "pack" / "matrix.yaml").read_text(encoding="utf-8")
    assert f"DTK_PYPI_INDEX={dtk_pypi_url}" in matrix_text
    assert "VLLM_LMCACHE_VERSION=0.5.0+dtk2610" in matrix_text
    vc._validate_matrix(repo)  # noqa: SLF001

    # 2. Negative: absent lmcache blocks cleanly.
    repo_absent = _setup_repo_copy(tmp_path / "absent")
    with (
        _RouterServer({}, ssl_context=ssl_ctx) as pypi_absent,
        _RouterServer(_build_happy_routes()) as doc_srv,
    ):
        sources_absent = _rewrite_sources_to_server(
            tmp_path / "absent",
            doc_srv.base_url,
            dtk_pypi_url=f"{pypi_absent.base_url}/simple/",
        )
        exit_abs, report_abs, _ = mod.run_sync(
            sources_path=sources_absent,
            repo_root=repo_absent,
            backend="dtk",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_abs == 0
    outcomes_abs = {
        (item["backend"], item["service"]): item for item in report_abs["items"]
    }
    assert outcomes_abs[("dtk", "vllm")]["status"] == "blocked"
    assert outcomes_abs[("dtk", "sglang")]["status"] == "proposed"

    # 3. Negative: Python-incompatible lmcache blocks cleanly.
    repo_py = _setup_repo_copy(tmp_path / "pyinc")
    incompat_whl = _make_wheel_bytes(
        dist_name="lmcache",
        version="0.6.0",
        requires_python=">=3.13",
    )
    incompat_path = "/packages/lmcache-0.6.0-cp312-cp312-linux_x86_64.whl"
    with (
        _RouterServer(
            {
                "/simple/lmcache/": (
                    200,
                    {"Content-Type": "text/html"},
                    (
                        f'<a href="{incompat_path}#sha256={_sha256_hex(incompat_whl)}">'
                        "lmcache-0.6.0-cp312-cp312-linux_x86_64.whl</a>"
                    ).encode(),
                ),
                incompat_path: (
                    200,
                    {"Content-Type": "application/octet-stream"},
                    incompat_whl,
                ),
            },
            ssl_context=ssl_ctx,
        ) as pypi_py,
        _RouterServer(_build_happy_routes()) as doc_srv,
    ):
        sources_py = _rewrite_sources_to_server(
            tmp_path / "pyinc",
            doc_srv.base_url,
            dtk_pypi_url=f"{pypi_py.base_url}/simple/",
        )
        exit_py, report_py, _ = mod.run_sync(
            sources_path=sources_py,
            repo_root=repo_py,
            backend="dtk",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_py == 0
    outcomes_py = {
        (item["backend"], item["service"]): item for item in report_py["items"]
    }
    assert outcomes_py[("dtk", "vllm")]["status"] == "blocked"
    assert (
        outcomes_py[("dtk", "vllm")]["reason_code"] == "incompatible_python_requirement"
    )


def test_f8_workflow_issue_comment_trigger_and_ref_guard() -> None:
    wf = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    job = wf["jobs"]["sync"]
    cond = str(job["if"])
    assert "/auto-sync-unsure" in cond
    assert "OWNER" in cond
    assert "MEMBER" in cond
    assert "COLLABORATOR" in cond
    assert "user.type != 'Bot'" in cond

    step_names = [s.get("name") for s in job["steps"]]
    assert "Verify main ref" in step_names
    assert "Fetch PR head" in step_names
    assert "Setup bubblewrap and validator dependencies" in step_names
    assert "Setup research tools and vendor-verify MCP" in step_names


def test_newer_code_block_candidate_outranks_older_table_candidate(
    tmp_path: Path,
) -> None:
    """Version ordering must precede extraction-source priority so newer code-block releases win."""
    mod = _load_sync_module()
    repo = _setup_repo_copy(tmp_path)
    routes = _build_happy_routes()

    # Older 0.5.17 appears inside a structured table (priority=2), while newer 1.0.0
    # appears in a code block without an Image address table (priority=1).
    routes["/en/document_detail/3172891.html"] = (
        200,
        {"Content-Type": "text/html"},
        (
            b"<html><head><title>SGLang v0.5.17 image release notes</title></head><body>"
            b"<table><tr><th>Image type</th><th>Image address</th></tr>"
            b"<tr><td>Inference</td><td><code>"
            b"egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun/"
            b"inference-xpu-pytorch-opt:v0.5.17_8ee0e46bd4_20261019_195235"
            b"</code></td></tr></table>"
            b'<a href="/en/document_detail/3189671.html">'
            b"SGLang v1.0.0 Image Release Notes 2026.12</a>"
            b"</body></html>"
        ),
    )
    routes["/en/document_detail/3189671.html"] = (
        200,
        {"Content-Type": "text/html"},
        (
            b"<html><head><title>SGLang v1.0.0 Image Release Notes 2026.12</title></head><body>"
            b"<pre><code>accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/"
            b"sglang:v1.0.0-ppu2.2.2-20261220</code></pre>"
            b"</body></html>"
        ),
    )
    routes["/en/document_detail/3180274.html"] = (
        200,
        {"Content-Type": "text/html"},
        (
            b"<html><head><title>PPU Images</title></head><body>"
            b'<a href="/en/document_detail/3172891.html">SGLang v0.5.17 image release notes</a>'
            b'<a href="/en/document_detail/3189671.html">SGLang v1.0.0 Image Release Notes 2026.12</a>'
            b"</body></html>"
        ),
    )
    routes["/en/document_detail/3190717.html"] = (
        200,
        {"Content-Type": "text/html"},
        b"<html><head><title>vLLM index</title></head><body></body></html>",
    )
    routes["/en/document_detail/3190718.html"] = (
        200,
        {"Content-Type": "text/html"},
        b"<html><head><title>SGLang index</title></head><body></body></html>",
    )

    images = _happy_crane_images()
    sglang_digest = "sha256:" + "d" * 64
    images[
        "accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/sglang:v1.0.0-ppu2.2.2-20261220"
    ] = {
        "digest": sglang_digest,
        "manifest": {
            "schemaVersion": 2,
            "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
            "layers": [
                {
                    "mediaType": "application/vnd.docker.image.rootfs.diff.tar.gzip",
                    "size": 123,
                    "digest": "sha256:" + "e" * 64,
                },
            ],
        },
        "config": {
            "os": "linux",
            "architecture": "amd64",
            "config": {
                "Env": [
                    "PPU_VERSION=2.2.2",
                    "PYTHON_VERSION=3.12",
                ],
                "Labels": {},
            },
        },
    }
    crane_bin = _FakeCraneConfig(images).write_executable(tmp_path)
    with _RouterServer(routes) as srv:
        sources_path = _rewrite_sources_to_server(tmp_path, srv.base_url)
        exit_code, report, _ = mod.run_sync(
            sources_path=sources_path,
            repo_root=repo,
            backend="hggc",
            dry_run=True,
            crane_bin=str(crane_bin),
            url_policy=mod.UrlPolicy(allow_loopback_http=True),
        )
    assert exit_code == 0
    outcomes = {(item["backend"], item["service"]): item for item in report["items"]}
    assert outcomes[("hggc", "sglang")]["status"] == "proposed"
    assert outcomes[("hggc", "sglang")]["engine_version"] == "1.0.0"
    assert (
        outcomes[("hggc", "sglang")]["image_ref"]
        == f"accr-registry.cn-wulanchabu.cr.aliyuncs.com/acc/sglang:v1.0.0-ppu2.2.2-20261220@{sglang_digest}"
    )
