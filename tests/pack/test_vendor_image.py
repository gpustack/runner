"""Offline unit and CLI tests for pack/vendor_image.py."""

from __future__ import annotations

import ast
import gzip
import hashlib
import http.client
import http.server
import importlib.util
import io
import json
import socket
import ssl
import subprocess
import sys
import tarfile
import threading
from pathlib import Path

import pytest

# Subprocess calls invoke sys.executable or temporary fake binaries with fixed argument arrays.
# ruff: noqa: S603

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "pack" / "vendor_image.py"

SPEC = importlib.util.spec_from_file_location("vendor_image", MODULE_PATH)
assert SPEC is not None
assert SPEC.loader is not None
vendor_mod = importlib.util.module_from_spec(SPEC)
sys.modules["vendor_image"] = vendor_mod
SPEC.loader.exec_module(vendor_mod)

_OCI_HELPER_SOURCE = """
import gzip, hashlib, io, json, pathlib, tarfile

def sha256_digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()

def make_gzip_tar_layer(entries: dict[str, bytes]) -> tuple[bytes, str]:
    raw_tar_buf = io.BytesIO()
    with tarfile.open(fileobj=raw_tar_buf, mode="w") as tf:
        for name, content in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(content))
    raw_tar = raw_tar_buf.getvalue()
    diff_id = sha256_digest(raw_tar)
    gz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=gz_buf, mode="wb", mtime=0) as gz:
        gz.write(raw_tar)
    return gz_buf.getvalue(), diff_id

def write_blob(oci_dir: pathlib.Path, data: bytes) -> tuple[str, int]:
    digest = sha256_digest(data)
    hex_digest = digest.split(":", 1)[1]
    blobs_dir = oci_dir / "blobs" / "sha256"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    (blobs_dir / hex_digest).write_bytes(data)
    return digest, len(data)

def build_single_manifest_oci(
    oci_dir: pathlib.Path,
    *,
    os_name: str = "linux",
    arch: str = "amd64",
    variant: str = "",
    created: str = "",
    layers: list[dict] | None = None,
    config_rt: dict | None = None,
    include_descriptor_platform: bool = True,
    manifest_media_type: str = "application/vnd.oci.image.manifest.v1+json",
    config_media_type: str = "application/vnd.oci.image.config.v1+json",
) -> dict:
    oci_dir.mkdir(parents=True, exist_ok=True)
    (oci_dir / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}\\n', encoding="utf-8")
    if layers is None:
        layer_bytes, diff_id = make_gzip_tar_layer({"etc/hello.txt": b"hello\\n"})
        layer_digest, layer_size = write_blob(oci_dir, layer_bytes)
        layer_descs = [{
            "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
            "digest": layer_digest,
            "size": layer_size,
        }]
        diff_ids = [diff_id]
    else:
        layer_descs = []
        diff_ids = []
        for spec in layers:
            data = spec["data"]
            digest = spec.get("digest") or sha256_digest(data)
            size = spec.get("size", len(data))
            if spec.get("write_blob", True):
                hex_digest = digest.split(":", 1)[1]
                blobs_dir = oci_dir / "blobs" / "sha256"
                blobs_dir.mkdir(parents=True, exist_ok=True)
                (blobs_dir / hex_digest).write_bytes(data)
            desc = {"mediaType": spec["mediaType"], "digest": digest, "size": size}
            if "urls" in spec:
                desc["urls"] = spec["urls"]
            layer_descs.append(desc)
            diff_ids.append(spec.get("diff_id") or digest)
    cfg_obj = {
        "architecture": arch,
        "os": os_name,
        "config": config_rt if config_rt is not None else {},
        "rootfs": {"type": "layers", "diff_ids": diff_ids},
        "history": [{"created_by": "test-builder"}],
    }
    if variant:
        cfg_obj["variant"] = variant
    if created:
        cfg_obj["created"] = created
    cfg_bytes = json.dumps(cfg_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    cfg_digest, cfg_size = write_blob(oci_dir, cfg_bytes)
    manifest_obj = {
        "schemaVersion": 2,
        "mediaType": manifest_media_type,
        "config": {"mediaType": config_media_type, "digest": cfg_digest, "size": cfg_size},
        "layers": layer_descs,
    }
    manifest_bytes = json.dumps(manifest_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    manifest_digest, manifest_size = write_blob(oci_dir, manifest_bytes)
    index_desc = {"mediaType": manifest_media_type, "digest": manifest_digest, "size": manifest_size}
    if include_descriptor_platform:
        plat = {"os": os_name, "architecture": arch}
        if variant:
            plat["variant"] = variant
        index_desc["platform"] = plat
    index_obj = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [index_desc],
    }
    (oci_dir / "index.json").write_text(json.dumps(index_obj, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    return {
        "manifest_digest": manifest_digest,
        "manifest_bytes": manifest_bytes,
        "manifest": manifest_obj,
        "config_digest": cfg_digest,
        "config": cfg_obj,
    }
"""


def _sha256_digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _make_gzip_tar_layer(entries: dict[str, bytes]) -> tuple[bytes, str]:
    raw_tar_buf = io.BytesIO()
    with tarfile.open(fileobj=raw_tar_buf, mode="w") as tf:
        for name, content in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(content))
    raw_tar = raw_tar_buf.getvalue()
    diff_id = _sha256_digest(raw_tar)
    gz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=gz_buf, mode="wb", mtime=0) as gz:
        gz.write(raw_tar)
    return gz_buf.getvalue(), diff_id


def _write_blob(oci_dir: Path, data: bytes) -> tuple[str, int]:
    digest = _sha256_digest(data)
    hex_digest = digest.split(":", 1)[1]
    blobs_dir = oci_dir / "blobs" / "sha256"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    (blobs_dir / hex_digest).write_bytes(data)
    return digest, len(data)


def _build_single_manifest_oci(
    oci_dir: Path,
    *,
    os_name: str = "linux",
    arch: str = "amd64",
    variant: str = "",
    created: str = "",
    layers: list[dict] | None = None,
    config_rt: dict | None = None,
    include_descriptor_platform: bool = True,
    manifest_media_type: str = "application/vnd.oci.image.manifest.v1+json",
    config_media_type: str = "application/vnd.oci.image.config.v1+json",
) -> dict:
    oci_dir.mkdir(parents=True, exist_ok=True)
    (oci_dir / "oci-layout").write_text(
        '{"imageLayoutVersion":"1.0.0"}\n',
        encoding="utf-8",
    )
    if layers is None:
        layer_bytes, diff_id = _make_gzip_tar_layer({"etc/hello.txt": b"hello\n"})
        layer_digest, layer_size = _write_blob(oci_dir, layer_bytes)
        layer_descs = [
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "digest": layer_digest,
                "size": layer_size,
            },
        ]
        diff_ids = [diff_id]
    else:
        layer_descs = []
        diff_ids = []
        for spec in layers:
            data = spec["data"]
            digest = spec.get("digest") or _sha256_digest(data)
            size = spec.get("size", len(data))
            if spec.get("write_blob", True):
                hex_digest = digest.split(":", 1)[1]
                blobs_dir = oci_dir / "blobs" / "sha256"
                blobs_dir.mkdir(parents=True, exist_ok=True)
                (blobs_dir / hex_digest).write_bytes(data)
            desc = {"mediaType": spec["mediaType"], "digest": digest, "size": size}
            if "urls" in spec:
                desc["urls"] = spec["urls"]
            layer_descs.append(desc)
            diff_ids.append(spec.get("diff_id") or digest)

    cfg_obj: dict = {
        "architecture": arch,
        "os": os_name,
        "config": config_rt if config_rt is not None else {},
        "rootfs": {"type": "layers", "diff_ids": diff_ids},
        "history": [{"created_by": "test-builder"}],
    }
    if variant:
        cfg_obj["variant"] = variant
    if created:
        cfg_obj["created"] = created
    cfg_bytes = json.dumps(cfg_obj, separators=(",", ":"), sort_keys=True).encode(
        "utf-8",
    )
    cfg_digest, cfg_size = _write_blob(oci_dir, cfg_bytes)

    manifest_obj = {
        "schemaVersion": 2,
        "mediaType": manifest_media_type,
        "config": {
            "mediaType": config_media_type,
            "digest": cfg_digest,
            "size": cfg_size,
        },
        "layers": layer_descs,
    }
    manifest_bytes = json.dumps(
        manifest_obj,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    manifest_digest, manifest_size = _write_blob(oci_dir, manifest_bytes)

    index_desc: dict = {
        "mediaType": manifest_media_type,
        "digest": manifest_digest,
        "size": manifest_size,
    }
    if include_descriptor_platform:
        plat = {"os": os_name, "architecture": arch}
        if variant:
            plat["variant"] = variant
        index_desc["platform"] = plat

    index_obj = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [index_desc],
    }
    (oci_dir / "index.json").write_text(
        json.dumps(index_obj, separators=(",", ":"), sort_keys=True),
        encoding="utf-8",
    )
    return {
        "manifest_digest": manifest_digest,
        "manifest_bytes": manifest_bytes,
        "manifest": manifest_obj,
        "config_digest": cfg_digest,
        "config": cfg_obj,
    }


def _build_oci_tar_from_dir(
    oci_dir: Path,
    tar_path: Path,
    *,
    use_dot_slash: bool = True,
) -> Path:
    with tarfile.open(tar_path, "w") as tf:
        for path in sorted(oci_dir.rglob("*")):
            rel = path.relative_to(oci_dir).as_posix()
            arcname = f"./{rel}" if use_dot_slash else rel
            tf.add(path, arcname=arcname, recursive=False)
    return tar_path


@pytest.fixture(scope="module")
def oci_helper_dir(tmp_path_factory) -> str:
    """Lightweight stdlib-only helper directory so fake CLIs never import pytest."""
    helper_dir = tmp_path_factory.mktemp("oci_helper")
    (helper_dir / "oci_helper.py").write_text(_OCI_HELPER_SOURCE, encoding="utf-8")
    return str(helper_dir)


@pytest.fixture
def local_blob_server():
    """Ephemeral HTTP server on 127.0.0.1 supporting scripted routes and redirect chains."""
    routes: dict[str, list[dict]] = {}
    requests_log: list[dict] = []
    sent_chunks: list[int] = []
    stream_done = threading.Event()
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            del fmt, args

        def do_GET(self) -> None:
            with lock:
                requests_log.append(
                    {
                        "path": self.path,
                        "headers": dict(self.headers.items()),
                    },
                )
                queue = routes.get(self.path, [])
                spec = queue.pop(0) if len(queue) > 1 else (queue[0] if queue else None)

            if spec is None:
                body = b"not found"
                self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            status = spec.get("status", 200)
            headers = spec.get("headers", {})
            body = spec.get("body", b"")
            chunked_stream = spec.get("stream_chunks")

            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            if "Content-Length" not in headers and not spec.get("omit_content_length"):
                self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()

            if chunked_stream is not None:
                written_chunks = 0
                try:
                    for chunk in chunked_stream:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        written_chunks += 1
                except OSError:
                    pass
                with lock:
                    sent_chunks.append(written_chunks)
                stream_done.set()
            elif spec.get("truncate_at") is not None:
                self.wfile.write(body[: spec["truncate_at"]])
            else:
                self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.02},
        daemon=True,
    )
    thread.start()
    port = server.server_address[1]

    class Controller:
        base_url = f"http://127.0.0.1:{port}"
        log = requests_log
        chunks_sent = sent_chunks
        stream_event = stream_done

        def add_route(self, path: str, *responses: dict) -> str:
            with lock:
                routes[path] = list(responses)
            return f"{self.base_url}{path}"

    try:
        yield Controller()
    finally:
        server.shutdown()
        server.server_close()


def _make_fake_cli(bin_dir: Path, name: str, script_body: str) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / name
    exe.write_text(f"#!{sys.executable}\n{script_body}", encoding="utf-8")
    exe.chmod(0o755)
    return exe


def test_module_is_stdlib_only_and_has_no_shebang():
    source = MODULE_PATH.read_text(encoding="utf-8")
    assert not source.startswith("#!")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    non_stdlib = imported - sys.stdlib_module_names
    assert non_stdlib == set(), f"non-stdlib imports forbidden: {non_stdlib}"


def test_cli_bad_args_and_inprocess_main_validation(tmp_path, capsys):
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "materialize", "--unknown-flag"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert proc.stderr.startswith("[ERROR] ")
    payload = json.loads(proc.stderr[len("[ERROR] ") :])
    assert payload["category"] == "invalid_input"
    assert payload["code"] == "invalid_cli_args"
    assert payload["retryable"] is False

    # In-process main() error coverage for invalid numeric / path inputs
    for argv in (
        [
            "materialize",
            "--image",
            "org/img:1",
            "--platform",
            "linux/amd64",
            "--oci-dir",
            str(tmp_path / "oci"),
            "--retries",
            "-1",
        ],
        [
            "materialize",
            "--image",
            "org/img:1",
            "--platform",
            "linux/amd64",
            "--oci-dir",
            str(tmp_path / "oci"),
            "--retry-backoff",
            "-0.5",
        ],
        [
            "materialize",
            "--image",
            "org/img:1",
            "--platform",
            "linux/amd64",
            "--oci-dir",
            str(tmp_path / "oci"),
            "--timeout",
            "0",
        ],
        [
            "materialize",
            "--image",
            "org/img:1",
            "--platform",
            "linux/amd64",
            "--oci-dir",
            str(tmp_path / "oci"),
            "--context-name",
            "bad=name",
        ],
        [
            "materialize",
            "--image",
            "org/img:1",
            "--platform",
            "linux/amd64",
            "--oci-dir",
            "/",
        ],
        [
            "verify-manifest",
            "--image",
            f"org/img@{'sha256:' + 'a' * 64}",
            "--expected-layers",
            "0",
        ],
    ):
        rc = vendor_mod.main(argv)
        assert rc == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert (
            json.loads(captured.err[len("[ERROR] ") :])["category"] == "invalid_input"
        )


@pytest.mark.parametrize(
    "bad_ref",
    [
        "",
        "   ",
        "-insecure",
        "--insecure",
        "http://registry.example.com/org/img:1.0",
        "https://registry.example.com/org/img:1.0",
        "ubuntu",
        "org/img@md5:1234",
        "org/img@sha256:AAAA" + "a" * 60,
        "org/img\n--flag",
        "org/img name:tag",
        "org/img//sub:tag",
        "a" * 513 + "/img:tag",
    ],
)
def test_validate_image_ref_rejects_invalid_and_injection_inputs(bad_ref):
    with pytest.raises(vendor_mod.VendorImageError) as exc:
        vendor_mod.validate_image_ref(bad_ref)
    assert exc.value.code is vendor_mod.ErrorCode.INVALID_IMAGE_REF
    assert exc.value.code.exit_code == 2


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("linux/amd64", "linux/amd64"),
        ("linux/amd64/v1", "linux/amd64"),
        ("linux/arm64", "linux/arm64"),
        ("linux/arm64/v8", "linux/arm64"),
        ("linux/arm64/v9", "linux/arm64/v9"),
    ],
)
def test_validate_platform_canonicalizes_valid_platforms(raw, expected):
    assert vendor_mod.validate_platform(raw) == expected


@pytest.mark.parametrize(
    "bad_platform",
    [
        "",
        "windows/amd64",
        "darwin/arm64",
        "linux/386",
        "linux/amd64/v0",
        "linux/amd64;id",
    ],
)
def test_validate_platform_rejects_unsupported_platforms(bad_platform):
    with pytest.raises(vendor_mod.VendorImageError) as exc:
        vendor_mod.validate_platform(bad_platform)
    assert exc.value.code is vendor_mod.ErrorCode.INVALID_PLATFORM
    assert exc.value.code.exit_code == 2


@pytest.mark.parametrize(
    "key, value",
    [
        ("BadKey", "ok"),
        ("1abc", "ok"),
        ("bad-key", "ok"),
        ("good_key", "line1\nline2=injected"),
        ("good_key", "val\r"),
        ("good_key", "val\x00"),
    ],
)
def test_write_github_output_blocks_injection(tmp_path, key, value):
    gh_out = tmp_path / "github_output.txt"
    gh_out.write_text("existing=1\n", encoding="utf-8")
    with pytest.raises(vendor_mod.VendorImageError) as exc:
        vendor_mod.write_github_output(gh_out, [(key, value)])
    assert exc.value.code is vendor_mod.ErrorCode.GITHUB_OUTPUT_INJECTION
    assert exc.value.code.exit_code == 2
    assert gh_out.read_text(encoding="utf-8") == "existing=1\n"


def test_main_handles_output_write_oserror(tmp_path, oci_helper_dir, capsys):
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
oci_helper.build_single_manifest_oci(pathlib.Path(sys.argv[-1]))
""",
    )
    bad_output_dir = tmp_path / "existing-dir"
    bad_output_dir.mkdir()
    rc = vendor_mod.main(
        [
            "materialize",
            "--image",
            "org/img:1.0",
            "--platform",
            "linux/amd64",
            "--oci-dir",
            str(tmp_path / "oci"),
            "--crane-bin",
            str(crane_bin),
            "--output",
            str(bad_output_dir),
        ],
    )
    assert rc == 2
    err = json.loads(capsys.readouterr().err[len("[ERROR] ") :])
    assert err["category"] == "invalid_input"


def test_materialize_isolates_docker_config_and_pops_docker_auth_config(
    tmp_path,
    monkeypatch,
    oci_helper_dir,
):
    caller_dcfg = tmp_path / "caller-dcfg"
    caller_dcfg.mkdir()
    (caller_dcfg / "config.json").write_text(
        '{"auths":{"secret":{"auth":"dG9rZW4="}}}',
        encoding="utf-8",
    )
    monkeypatch.setenv("DOCKER_CONFIG", str(caller_dcfg))
    monkeypatch.setenv("DOCKER_AUTH_CONFIG", '{"auths":{"secret":{"auth":"dG9rZW4="}}}')

    record_file = tmp_path / "crane_invocations.json"
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        f"""
import json, os, pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper

argv = sys.argv[1:]
dcfg = os.environ.get("DOCKER_CONFIG")
dcfg_content = pathlib.Path(dcfg, "config.json").read_text(encoding="utf-8") if dcfg else None
rec = {{
    "argv": argv,
    "docker_config_dir": dcfg,
    "docker_config_json": dcfg_content,
    "has_docker_auth_config": "DOCKER_AUTH_CONFIG" in os.environ,
}}
pathlib.Path({str(record_file)!r}).write_text(json.dumps(rec), encoding="utf-8")
oci_helper.build_single_manifest_oci(pathlib.Path(argv[-1]))
""",
    )
    oci_dir = tmp_path / "out-oci"
    out_json = tmp_path / "out.json"
    gh_out = tmp_path / "gh_out.txt"

    proc = subprocess.run(
        [
            sys.executable,
            str(MODULE_PATH),
            "materialize",
            "--image",
            "harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.18.1",
            "--platform",
            "linux/amd64",
            "--oci-dir",
            str(oci_dir),
            "--crane-bin",
            str(crane_bin),
            "--output",
            str(out_json),
            "--github-output",
            str(gh_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == 1
    result = json.loads(lines[0])
    assert json.loads(out_json.read_text(encoding="utf-8")) == result
    assert result["command"] == "materialize"
    assert result["layer_count"] == 1
    assert result["rewritten_layers"] == 0
    assert result["fetched_foreign_blobs"] == 0
    assert result["oci_dir"] == str(oci_dir.resolve())
    assert result["build_context"] == (
        f"harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.18.1=oci-layout://{oci_dir.resolve()}@{result['manifest_digest']}"
    )

    rec = json.loads(record_file.read_text(encoding="utf-8"))
    assert rec["argv"] == [
        "pull",
        "--format=oci",
        "--allow-nondistributable-artifacts",
        "--platform",
        "linux/amd64",
        "harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.18.1",
        str(oci_dir),
    ]
    assert rec["docker_config_dir"] != str(caller_dcfg)
    assert json.loads(rec["docker_config_json"]) == {"auths": {}}
    assert rec["has_docker_auth_config"] is False
    assert not Path(rec["docker_config_dir"]).exists()

    gh_lines = gh_out.read_text(encoding="utf-8").splitlines()
    assert gh_lines == [
        f"oci_dir={oci_dir.resolve()}",
        f"manifest_digest={result['manifest_digest']}",
        f"build_context={result['build_context']}",
    ]

    # Also exercise in-process main() dispatch for materialize
    rc = vendor_mod.main(
        [
            "materialize",
            "--image",
            "harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.18.1",
            "--platform",
            "linux/amd64",
            "--oci-dir",
            str(tmp_path / "out-oci-2"),
            "--context-name",
            "base",
            "--crane-bin",
            str(crane_bin),
            "--output",
            str(tmp_path / "out2.json"),
            "--github-output",
            str(tmp_path / "gh2.txt"),
        ],
    )
    assert rc == 0


def test_materialize_retries_transient_and_wipes_partial_oci_dir(
    tmp_path,
    oci_helper_dir,
):
    counter_file = tmp_path / "attempts.txt"
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper

cpath = pathlib.Path({str(counter_file)!r})
attempt = int(cpath.read_text()) + 1 if cpath.exists() else 1
cpath.write_text(str(attempt))
oci_dir = pathlib.Path(sys.argv[-1])
if attempt < 3:
    (oci_dir / "partial-garbage.txt").write_text("corrupt")
    sys.stderr.write("GET https://example.com: 503 Service Unavailable\\n")
    sys.exit(1)
oci_helper.build_single_manifest_oci(oci_dir)
""",
    )
    oci_dir = tmp_path / "oci"
    result = vendor_mod.materialize(
        image="registry.example.com/org/img:1.0",
        platform="linux/amd64",
        oci_dir=oci_dir,
        crane_bin=str(crane_bin),
        retries=3,
        retry_backoff=0.0,
    )
    assert int(counter_file.read_text(encoding="utf-8")) == 3
    assert not (oci_dir / "partial-garbage.txt").exists()
    assert result["manifest_digest"].startswith("sha256:")


def test_materialize_timeout_kills_process_group_including_grandchild(tmp_path):
    crane_hang = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        """
import subprocess, sys, time
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
time.sleep(30)
""",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc:
        vendor_mod.materialize(
            image="registry.example.com/org/img:1.0",
            platform="linux/amd64",
            oci_dir=tmp_path / "oci",
            crane_bin=str(crane_hang),
            retries=1,
            retry_backoff=0.0,
            timeout=0.15,
        )
    assert exc.value.code is vendor_mod.ErrorCode.UPSTREAM_TRANSIENT_EXHAUSTED
    assert exc.value.code.exit_code == 4


@pytest.mark.parametrize(
    "stderr_text, expected_code, expected_exit, expected_attempts",
    [
        (
            "UNAUTHORIZED: authentication required",
            vendor_mod.ErrorCode.REGISTRY_AUTH_DENIED,
            3,
            1,
        ),
        (
            "Error: DENIED: requested access is denied (403)",
            vendor_mod.ErrorCode.REGISTRY_AUTH_DENIED,
            3,
            1,
        ),
        (
            "MANIFEST_UNKNOWN: manifest unknown",
            vendor_mod.ErrorCode.UPSTREAM_NOT_FOUND,
            4,
            1,
        ),
        (
            "Error: sha256:0000401000000403000000000000000000000000000000000000000000000000: MANIFEST_UNKNOWN",
            vendor_mod.ErrorCode.UPSTREAM_NOT_FOUND,
            4,
            1,
        ),
        (
            "no child with platform linux/amd64 in index",
            vendor_mod.ErrorCode.PLATFORM_NOT_FOUND,
            4,
            1,
        ),
        (
            "169.254.169.254 is a private or link-local address",
            vendor_mod.ErrorCode.SSRF_BLOCKED_ADDRESS,
            5,
            1,
        ),
        (
            "dial tcp: i/o timeout",
            vendor_mod.ErrorCode.UPSTREAM_TRANSIENT_EXHAUSTED,
            4,
            3,
        ),
    ],
)
def test_materialize_crane_error_classification_and_retry_counts(
    tmp_path,
    stderr_text,
    expected_code,
    expected_exit,
    expected_attempts,
):
    counter_file = tmp_path / "attempts.txt"
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        f"""
import pathlib, sys
cpath = pathlib.Path({str(counter_file)!r})
attempt = int(cpath.read_text()) + 1 if cpath.exists() else 1
cpath.write_text(str(attempt))
sys.stderr.write({stderr_text!r} + "\\n")
sys.exit(1)
""",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc:
        vendor_mod.materialize(
            image="registry.example.com/org/img:1.0",
            platform="linux/amd64",
            oci_dir=tmp_path / "oci",
            crane_bin=str(crane_bin),
            retries=2,
            retry_backoff=0.0,
        )
    assert exc.value.code is expected_code
    assert exc.value.code.exit_code == expected_exit
    assert int(counter_file.read_text(encoding="utf-8")) == expected_attempts


def test_materialize_single_arch_nested_index_variant_and_pruning(
    tmp_path,
    oci_helper_dir,
):
    # Case 1: single-arch without platform in index.json + linux/arm64/v8 variant preservation
    oci_single = tmp_path / "oci-single"
    crane_single = _make_fake_cli(
        tmp_path / "bin1",
        "crane",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
oci_helper.build_single_manifest_oci(
    pathlib.Path(sys.argv[-1]),
    arch="arm64",
    variant="v8",
    include_descriptor_platform=False,
)
""",
    )
    res_single = vendor_mod.materialize(
        image="registry.example.com/org/single:1.0",
        platform="linux/arm64/v8",
        oci_dir=oci_single,
        crane_bin=str(crane_single),
    )
    assert res_single["platform"] == "linux/arm64"
    idx = json.loads((oci_single / "index.json").read_text(encoding="utf-8"))
    assert len(idx["manifests"]) == 1
    assert (
        idx["manifests"][0]["annotations"]["org.opencontainers.image.ref.name"]
        == "latest"
    )
    assert idx["manifests"][0]["platform"] == {
        "architecture": "arm64",
        "os": "linux",
        "variant": "v8",
    }
    assert idx["manifests"][0]["digest"] == res_single["manifest_digest"]

    # Case 2: nested multi-arch index + attestation descriptor + stale unreferenced blob pruning
    oci_nested = tmp_path / "oci-nested"
    stale_hex = "f" * 64
    crane_nested = _make_fake_cli(
        tmp_path / "bin2",
        "crane",
        f"""
import json, pathlib, shutil, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper

oci_dir = pathlib.Path(sys.argv[-1])
oci_dir.mkdir(parents=True, exist_ok=True)
(oci_dir / "oci-layout").write_text('{{"imageLayoutVersion":"1.0.0"}}\\n')

arm_dir = oci_dir / "_tmp_arm"
arm = oci_helper.build_single_manifest_oci(arm_dir, arch="arm64", variant="v8")
amd_dir = oci_dir / "_tmp_amd"
amd = oci_helper.build_single_manifest_oci(amd_dir, arch="amd64")

blobs = oci_dir / "blobs" / "sha256"
blobs.mkdir(parents=True, exist_ok=True)
for sub in (arm_dir, amd_dir):
    for p in (sub / "blobs" / "sha256").iterdir():
        (blobs / p.name).write_bytes(p.read_bytes())
shutil.rmtree(arm_dir)
shutil.rmtree(amd_dir)

(blobs / {stale_hex!r}).write_bytes(b"unused-stale-blob")
att_bytes = b'{{"schemaVersion":2}}'
att_digest, att_size = oci_helper.write_blob(oci_dir, att_bytes)

nested_index = {{
    "schemaVersion": 2,
    "mediaType": "application/vnd.oci.image.index.v1+json",
    "manifests": [
        {{
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "digest": att_digest,
            "size": att_size,
            "platform": {{"os": "unknown", "architecture": "unknown"}},
            "annotations": {{"vnd.docker.reference.type": "attestation-manifest"}},
        }},
        {{
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "digest": arm["manifest_digest"],
            "size": len(arm["manifest_bytes"]),
            "platform": {{"os": "linux", "architecture": "arm64", "variant": "v8"}},
        }},
        {{
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "digest": amd["manifest_digest"],
            "size": len(amd["manifest_bytes"]),
            "platform": {{"os": "linux", "architecture": "amd64"}},
        }},
    ],
}}
nested_bytes = json.dumps(nested_index, separators=(",", ":")).encode("utf-8")
nested_digest, nested_size = oci_helper.write_blob(oci_dir, nested_bytes)

top_index = {{
    "schemaVersion": 2,
    "mediaType": "application/vnd.oci.image.index.v1+json",
    "manifests": [
        {{
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "digest": nested_digest,
            "size": nested_size,
        }},
    ],
}}
(oci_dir / "index.json").write_text(json.dumps(top_index))
""",
    )
    res_nested = vendor_mod.materialize(
        image="registry.example.com/org/multi:1.0",
        platform="linux/amd64",
        oci_dir=oci_nested,
        crane_bin=str(crane_nested),
    )
    assert res_nested["platform"] == "linux/amd64"
    kept_blobs = {p.name for p in (oci_nested / "blobs" / "sha256").iterdir()}
    assert stale_hex not in kept_blobs
    assert len(kept_blobs) == 3


@pytest.mark.parametrize(
    "foreign_mt, expected_mt",
    [
        (
            "application/vnd.docker.image.rootfs.foreign.diff.tar",
            "application/vnd.docker.image.rootfs.diff.tar",
        ),
        (
            "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip",
            "application/vnd.docker.image.rootfs.diff.tar.gzip",
        ),
        (
            "application/vnd.docker.image.rootfs.foreign.diff.tar.zstd",
            "application/vnd.docker.image.rootfs.diff.tar.zstd",
        ),
        (
            "application/vnd.oci.image.layer.nondistributable.v1.tar",
            "application/vnd.oci.image.layer.v1.tar",
        ),
        (
            "application/vnd.oci.image.layer.nondistributable.v1.tar+gzip",
            "application/vnd.oci.image.layer.v1.tar+gzip",
        ),
        (
            "application/vnd.oci.image.layer.nondistributable.v1.tar+zstd",
            "application/vnd.oci.image.layer.v1.tar+zstd",
        ),
    ],
)
def test_materialize_fetches_all_6_foreign_mediatypes_and_strips_urls(
    tmp_path,
    local_blob_server,
    oci_helper_dir,
    foreign_mt,
    expected_mt,
):
    foreign_data = b"foreign-layer-payload-" + foreign_mt.encode("utf-8")
    foreign_url = local_blob_server.add_route(
        "/foreign-layer",
        {"status": 200, "body": foreign_data},
    )
    normal_data, normal_diff = _make_gzip_tar_layer({"usr/local/bin/app": b"ok"})

    spec_json = tmp_path / "layers.json"
    spec_json.write_text(
        json.dumps(
            [
                {
                    "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                    "hex_data": normal_data.hex(),
                    "diff_id": normal_diff,
                    "urls": ["https://cdn.example.com/optional-mirror"],
                    "write_blob": True,
                },
                {
                    "mediaType": foreign_mt,
                    "hex_data": foreign_data.hex(),
                    "urls": [foreign_url],
                    "write_blob": False,
                },
            ],
        ),
        encoding="utf-8",
    )
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        f"""
import json, pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
raw_specs = json.loads(pathlib.Path({str(spec_json)!r}).read_text())
layers = []
for item in raw_specs:
    item["data"] = bytes.fromhex(item.pop("hex_data"))
    layers.append(item)
oci_helper.build_single_manifest_oci(pathlib.Path(sys.argv[-1]), layers=layers)
""",
    )

    oci_dir = tmp_path / "oci"
    result = vendor_mod.materialize(
        image="registry.example.com/org/vendor:1.0",
        platform="linux/amd64",
        oci_dir=oci_dir,
        context_name="registry.example.com/org/vendor:1.0",
        crane_bin=str(crane_bin),
        url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
    )
    assert result["fetched_foreign_blobs"] == 1
    assert result["rewritten_layers"] == 2
    assert result["layer_count"] == 2

    manifest_hex = result["manifest_digest"].split(":", 1)[1]
    rewritten_manifest = json.loads(
        (oci_dir / "blobs" / "sha256" / manifest_hex).read_text(encoding="utf-8"),
    )
    assert (
        rewritten_manifest["layers"][0]["mediaType"]
        == "application/vnd.oci.image.layer.v1.tar+gzip"
    )
    assert "urls" not in rewritten_manifest["layers"][0]
    assert rewritten_manifest["layers"][1]["mediaType"] == expected_mt
    assert "urls" not in rewritten_manifest["layers"][1]
    foreign_hex = rewritten_manifest["layers"][1]["digest"].split(":", 1)[1]
    assert (oci_dir / "blobs" / "sha256" / foreign_hex).read_bytes() == foreign_data


def test_materialize_prefetched_foreign_blob_verified_and_corrupt_rejected(
    tmp_path,
    local_blob_server,
    oci_helper_dir,
):
    foreign_data = b"already-downloaded-by-crane"
    foreign_url = local_blob_server.add_route("/should-not-hit", {"status": 500})
    crane_ok = _make_fake_cli(
        tmp_path / "bin_ok",
        "crane",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
oci_helper.build_single_manifest_oci(
    pathlib.Path(sys.argv[-1]),
    layers=[{{
        "mediaType": "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip",
        "data": {foreign_data!r},
        "write_blob": True,
        "urls": [{foreign_url!r}],
    }}],
)
""",
    )
    result = vendor_mod.materialize(
        image="registry.example.com/org/vendor:1.0",
        platform="linux/amd64",
        oci_dir=tmp_path / "oci_ok",
        crane_bin=str(crane_ok),
        url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
    )
    assert result["fetched_foreign_blobs"] == 0
    assert result["rewritten_layers"] == 1
    assert local_blob_server.log == []

    # Corrupted pre-fetched foreign blob -> DIGEST_MISMATCH
    crane_bad_hash = _make_fake_cli(
        tmp_path / "bin_bad_hash",
        "crane",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
expected_digest = oci_helper.sha256_digest(b"expected-abc")
oci_helper.build_single_manifest_oci(
    pathlib.Path(sys.argv[-1]),
    layers=[{{
        "mediaType": "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip",
        "digest": expected_digest,
        "size": len(b"corrupted123"),
        "data": b"corrupted123",
        "write_blob": True,
    }}],
)
""",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_hash:
        vendor_mod.materialize(
            image="registry.example.com/org/vendor:1.0",
            platform="linux/amd64",
            oci_dir=tmp_path / "oci_bad_hash",
            crane_bin=str(crane_bad_hash),
        )
    assert exc_hash.value.code is vendor_mod.ErrorCode.DIGEST_MISMATCH

    # Non-foreign pre-existing blob size mismatch -> SIZE_MISMATCH
    crane_bad_size = _make_fake_cli(
        tmp_path / "bin_bad_size",
        "crane",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
oci_helper.build_single_manifest_oci(
    pathlib.Path(sys.argv[-1]),
    layers=[{{
        "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
        "digest": oci_helper.sha256_digest(b"short"),
        "size": 999,
        "data": b"short",
        "write_blob": True,
    }}],
)
""",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_size:
        vendor_mod.materialize(
            image="registry.example.com/org/vendor:1.0",
            platform="linux/amd64",
            oci_dir=tmp_path / "oci_bad_size",
            crane_bin=str(crane_bad_size),
        )
    assert exc_size.value.code is vendor_mod.ErrorCode.SIZE_MISMATCH


def test_materialize_multi_url_fallback_succeeds(
    tmp_path,
    local_blob_server,
    oci_helper_dir,
):
    foreign_data = b"mirror-two-payload"
    u1 = local_blob_server.add_route("/mirror1", {"status": 503, "body": b"busy"})
    u2 = local_blob_server.add_route("/mirror2", {"status": 200, "body": foreign_data})
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
oci_helper.build_single_manifest_oci(
    pathlib.Path(sys.argv[-1]),
    layers=[{{
        "mediaType": "application/vnd.oci.image.layer.nondistributable.v1.tar+gzip",
        "data": {foreign_data!r},
        "write_blob": False,
        "urls": [{u1!r}, {u2!r}],
    }}],
)
""",
    )
    result = vendor_mod.materialize(
        image="registry.example.com/org/vendor:1.0",
        platform="linux/amd64",
        oci_dir=tmp_path / "oci",
        crane_bin=str(crane_bin),
        retries=1,
        retry_backoff=0.0,
        url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
    )
    assert result["fetched_foreign_blobs"] == 1
    assert [r["path"] for r in local_blob_server.log] == [
        "/mirror1",
        "/mirror1",
        "/mirror2",
    ]


def test_materialize_cli_uses_strict_https_default_policy_and_rejects_http(
    tmp_path,
    local_blob_server,
    oci_helper_dir,
):
    foreign_data = b"payload"
    u = local_blob_server.add_route("/blob", {"status": 200, "body": foreign_data})
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
oci_helper.build_single_manifest_oci(
    pathlib.Path(sys.argv[-1]),
    layers=[{{
        "mediaType": "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip",
        "data": {foreign_data!r},
        "write_blob": False,
        "urls": [{u!r}],
    }}],
)
""",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(MODULE_PATH),
            "materialize",
            "--image",
            "registry.example.com/org/vendor:1.0",
            "--platform",
            "linux/amd64",
            "--oci-dir",
            str(tmp_path / "oci"),
            "--crane-bin",
            str(crane_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 5
    err = json.loads(proc.stderr[len("[ERROR] ") :])
    assert err["category"] == "integrity_violation"
    assert err["code"] == "disallowed_url_scheme"
    assert local_blob_server.log == []


@pytest.mark.parametrize(
    "bad_url, allow_loopback, expected_code",
    [
        ("file:///etc/passwd", False, vendor_mod.ErrorCode.DISALLOWED_URL_SCHEME),
        ("ftp://example.com/blob", False, vendor_mod.ErrorCode.DISALLOWED_URL_SCHEME),
        (
            "http://127.0.0.1:8080/blob",
            False,
            vendor_mod.ErrorCode.DISALLOWED_URL_SCHEME,
        ),
        (
            "https://user:pass@example.com/blob",
            False,
            vendor_mod.ErrorCode.DISALLOWED_URL_SCHEME,
        ),
        (
            "https://example.com/blob\n",
            False,
            vendor_mod.ErrorCode.DISALLOWED_URL_SCHEME,
        ),
        (
            "https:///missing-host",
            False,
            vendor_mod.ErrorCode.DISALLOWED_URL_SCHEME,
        ),
        (
            "https://example.com:99999/bad-port",
            False,
            vendor_mod.ErrorCode.DISALLOWED_URL_SCHEME,
        ),
    ],
)
def test_validate_fetch_url_rejects_disallowed_schemes_and_userinfo(
    bad_url,
    allow_loopback,
    expected_code,
):
    policy = vendor_mod.UrlPolicy(allow_loopback_http=allow_loopback)
    with pytest.raises(vendor_mod.VendorImageError) as exc:
        vendor_mod.validate_fetch_url(bad_url, policy)
    assert exc.value.code is expected_code
    assert exc.value.code.exit_code == 5


@pytest.mark.parametrize(
    "resolved_ip, scheme, allow_loopback",
    [
        ("169.254.169.254", "https", False),
        ("169.254.169.254", "http", True),
        ("10.0.0.1", "https", False),
        ("10.0.0.1", "http", True),
        ("172.16.0.5", "https", False),
        ("192.168.1.10", "https", False),
        ("127.0.0.1", "https", False),
        ("::1", "https", False),
        ("::ffff:169.254.169.254", "https", False),
        ("::ffff:169.254.169.254", "http", True),
        ("fe80::1", "https", False),
        ("100.64.0.1", "https", False),
        ("0.0.0.0", "https", False),  # noqa: S104 - SSRF test fixture IP literal
        ("2002:0a00:0001::1", "https", False),
        (
            "2001:0000:4136:e378:8000:63bf:f5ff:fffe",
            "https",
            False,
        ),  # Teredo -> 10.0.0.1
        ("8.8.8.8", "http", True),
    ],
)
def test_safe_connection_blocks_ssrf_and_prevents_dns_rebinding(
    monkeypatch,
    resolved_ip,
    scheme,
    allow_loopback,
):
    calls = 0

    def fake_getaddrinfo(host, port, *args, **kwargs):
        del host, args, kwargs
        nonlocal calls
        calls += 1
        family = socket.AF_INET6 if ":" in resolved_ip else socket.AF_INET
        sockaddr = (
            (resolved_ip, port, 0, 0)
            if family == socket.AF_INET6
            else (resolved_ip, port)
        )
        return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr)]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    policy = vendor_mod.UrlPolicy(allow_loopback_http=allow_loopback)
    conn_cls = (
        vendor_mod.SafeHTTPSConnection
        if scheme == "https"
        else vendor_mod.SafeHTTPConnection
    )
    conn = conn_cls(
        "evil.example.com",
        443 if scheme == "https" else 80,
        url_policy=policy,
        timeout=5,
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc:
        conn.connect()
    assert exc.value.code is vendor_mod.ErrorCode.SSRF_BLOCKED_ADDRESS
    assert exc.value.code.exit_code == 5
    assert calls == 1


def test_safe_https_connection_sni_multi_ip_block_tunnel_and_cert_error(
    tmp_path,
    monkeypatch,
):
    # 1. Multi-IP DNS where 2nd IP is private must block BEFORE opening any socket.
    socket_opened = False

    def fake_getaddrinfo_mixed(host, port, *args, **kwargs):
        del host, args, kwargs
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("93.184.216.34", port),
            ),
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("169.254.169.254", port),
            ),
        ]

    def fake_socket(*args, **kwargs):
        del args, kwargs
        nonlocal socket_opened
        socket_opened = True
        msg = "socket must not be opened when any resolved IP fails policy"
        raise AssertionError(msg)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo_mixed)
    monkeypatch.setattr(socket, "socket", fake_socket)
    conn = vendor_mod.SafeHTTPSConnection("cdn.example.com", 443, timeout=5)
    with pytest.raises(vendor_mod.VendorImageError) as exc_mixed:
        conn.connect()
    assert exc_mixed.value.code is vendor_mod.ErrorCode.SSRF_BLOCKED_ADDRESS
    assert socket_opened is False

    # 2. Tunnel host rejected
    conn_tunnel = vendor_mod.SafeHTTPSConnection("cdn.example.com", 443, timeout=5)
    conn_tunnel.set_tunnel("proxy.internal", 8080)
    with pytest.raises(vendor_mod.VendorImageError) as exc_tunnel:
        conn_tunnel.connect()
    assert exc_tunnel.value.code is vendor_mod.ErrorCode.SSRF_BLOCKED_ADDRESS

    # 3. Single resolution + direct IP sockaddr connect + SNI preserved on wrap_socket
    recorded: dict = {"getaddrinfo": 0, "connect_addr": None, "server_hostname": None}

    class FakeSock:
        def settimeout(self, t):
            recorded["timeout"] = t

        def connect(self, addr):
            recorded["connect_addr"] = addr

        def setsockopt(self, *args):
            del args

        def close(self):
            recorded["closed"] = True

    class FakeTLSContext:
        verify_mode = ssl.CERT_REQUIRED
        check_hostname = True

        def wrap_socket(self, sock, *, server_hostname):
            recorded["server_hostname"] = server_hostname
            return sock

    def fake_getaddrinfo_pub(host, port, *args, **kwargs):
        del host, args, kwargs
        recorded["getaddrinfo"] += 1
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("93.184.216.34", port),
            ),
        ]

    def fake_socket(*args, **kwargs):
        del args, kwargs
        return FakeSock()

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo_pub)
    monkeypatch.setattr(socket, "socket", fake_socket)
    conn_sni = vendor_mod.SafeHTTPSConnection(
        "cdn.example.com",
        443,
        timeout=7.5,
        context=FakeTLSContext(),  # type: ignore[arg-type]
    )
    conn_sni.connect()
    assert recorded["getaddrinfo"] == 1
    assert recorded["connect_addr"] == ("93.184.216.34", 443)
    assert recorded["server_hostname"] == "cdn.example.com"

    # 4. SSLCertVerificationError is non-retryable integrity failure (exit 5, 1 attempt)
    attempts = 0

    class FailingTLSContext:
        verify_mode = ssl.CERT_REQUIRED
        check_hostname = True

        def wrap_socket(self, sock, *, server_hostname):
            del sock, server_hostname
            nonlocal attempts
            attempts += 1
            msg = "hostname mismatch"
            raise ssl.SSLCertVerificationError(msg)

    orig_https_cls = vendor_mod.SafeHTTPSConnection
    monkeypatch.setattr(
        vendor_mod,
        "SafeHTTPSConnection",
        lambda host, port=443, **kw: orig_https_cls(
            host,
            port=port,
            context=FailingTLSContext(),  # type: ignore[arg-type]
            **{k: v for k, v in kw.items() if k != "context"},
        ),
    )
    payload = b"ok"
    with pytest.raises(vendor_mod.VendorImageError) as exc_cert:
        vendor_mod.download_foreign_blob(
            ["https://cdn.example.com/blob"],
            _sha256_digest(payload),
            len(payload),
            tmp_path / "cert-fail-blob",
            retries=3,
            retry_backoff=0.0,
        )
    assert exc_cert.value.code is vendor_mod.ErrorCode.REDIRECT_LIMIT_OR_UNSAFE
    assert exc_cert.value.code.exit_code == 5
    assert attempts == 1


def test_download_redirects_valid_and_blocked_paths(
    tmp_path,
    local_blob_server,
    monkeypatch,
):
    data = b"redirect-target-payload"
    digest = _sha256_digest(data)
    target = local_blob_server.add_route("/final", {"status": 200, "body": data})
    hop1 = local_blob_server.add_route(
        "/r1",
        {"status": 302, "headers": {"Location": target}},
    )
    dest = tmp_path / "blob"
    vendor_mod.download_foreign_blob(
        [hop1],
        digest,
        len(data),
        dest,
        url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
        retries=0,
    )
    assert dest.read_bytes() == data

    # Too many redirects (> 5 hops)
    hops = [f"/loop-{i}" for i in range(7)]
    for i, path in enumerate(hops):
        nxt = hops[i + 1] if i + 1 < len(hops) else "/final"
        local_blob_server.add_route(path, {"status": 302, "headers": {"Location": nxt}})
    with pytest.raises(vendor_mod.VendorImageError) as exc:
        vendor_mod.download_foreign_blob(
            [f"{local_blob_server.base_url}/loop-0"],
            digest,
            len(data),
            tmp_path / "blob-loop",
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True, max_redirects=5),
            retries=0,
        )
    assert exc.value.code is vendor_mod.ErrorCode.REDIRECT_LIMIT_OR_UNSAFE

    # Missing Location header
    no_loc = local_blob_server.add_route("/noloc", {"status": 302})
    with pytest.raises(vendor_mod.VendorImageError) as exc2:
        vendor_mod.download_foreign_blob(
            [no_loc],
            digest,
            len(data),
            tmp_path / "blob-noloc",
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
            retries=0,
        )
    assert exc2.value.code is vendor_mod.ErrorCode.REDIRECT_LIMIT_OR_UNSAFE

    # Redirect to private IP blocked
    to_imds = local_blob_server.add_route(
        "/to-imds",
        {
            "status": 302,
            "headers": {"Location": "http://169.254.169.254/latest/meta-data"},
        },
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc3:
        vendor_mod.download_foreign_blob(
            [to_imds],
            digest,
            len(data),
            tmp_path / "blob-imds",
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
            retries=0,
        )
    assert exc3.value.code is vendor_mod.ErrorCode.SSRF_BLOCKED_ADDRESS

    # HTTPS -> HTTP downgrade blocked even when allow_loopback_http=True
    class FakeResp:
        status = 302

        def getheader(self, name: str):
            return "http://127.0.0.1:8080/plain" if name == "Location" else None

        def close(self) -> None:
            return

    class FakeConn:
        def close(self) -> None:
            return

    def fake_open_hop(*args, **kwargs):
        del args, kwargs
        return FakeConn(), FakeResp()

    monkeypatch.setattr(vendor_mod, "_open_url_hop", fake_open_hop)
    with pytest.raises(vendor_mod.VendorImageError) as exc_down:
        vendor_mod.download_foreign_blob(
            ["https://cdn.example.com/start"],
            digest,
            len(data),
            tmp_path / "blob-down",
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
            retries=0,
        )
    assert exc_down.value.code is vendor_mod.ErrorCode.REDIRECT_LIMIT_OR_UNSAFE


def test_download_streaming_guards_zero_byte_upfront_urls_and_incomplete_read(
    tmp_path,
    local_blob_server,
    monkeypatch,
):
    expected = b"A" * 256
    digest = _sha256_digest(expected)
    blobs_dir = tmp_path / "blobs"
    blobs_dir.mkdir()

    # 1. Upfront rejection if ANY URL in list is disallowed (even if first URL is HTTPS)
    with pytest.raises(vendor_mod.VendorImageError) as exc_upfront:
        vendor_mod.download_foreign_blob(
            ["https://cdn.example.com/blob", "http://127.0.0.1:8080/bad"],
            digest,
            len(expected),
            blobs_dir / "b0",
            url_policy=vendor_mod.DEFAULT_URL_POLICY,
        )
    assert exc_upfront.value.code is vendor_mod.ErrorCode.DISALLOWED_URL_SCHEME

    # 2. Zero-byte valid blob + zero-byte oversize rejection
    zero_digest = _sha256_digest(b"")
    zero_ok = local_blob_server.add_route("/zero-ok", {"status": 200, "body": b""})
    vendor_mod.download_foreign_blob(
        [zero_ok],
        zero_digest,
        0,
        blobs_dir / "zero",
        url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
        retries=0,
    )
    assert (blobs_dir / "zero").read_bytes() == b""
    (blobs_dir / "zero").unlink()

    zero_bad = local_blob_server.add_route(
        "/zero-bad",
        {"status": 200, "body": b"x", "omit_content_length": True},
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_zb:
        vendor_mod.download_foreign_blob(
            [zero_bad],
            zero_digest,
            0,
            blobs_dir / "zero-bad",
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
            retries=0,
        )
    assert exc_zb.value.code is vendor_mod.ErrorCode.SIZE_MISMATCH

    # 3. Corrupted bytes (same size, wrong sha256)
    bad_hash_url = local_blob_server.add_route(
        "/bad-hash",
        {"status": 200, "body": b"B" * 256},
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_hash:
        vendor_mod.download_foreign_blob(
            [bad_hash_url],
            digest,
            len(expected),
            blobs_dir / "b1",
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
            retries=2,
            retry_backoff=0.0,
        )
    assert exc_hash.value.code is vendor_mod.ErrorCode.DIGEST_MISMATCH
    assert list(blobs_dir.iterdir()) == []

    # 4. Truncated body (premature EOF)
    trunc_url = local_blob_server.add_route(
        "/trunc",
        {
            "status": 200,
            "body": expected,
            "truncate_at": 100,
            "omit_content_length": True,
        },
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_trunc:
        vendor_mod.download_foreign_blob(
            [trunc_url],
            digest,
            len(expected),
            blobs_dir / "b2",
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
            retries=0,
        )
    assert exc_trunc.value.code is vendor_mod.ErrorCode.SIZE_MISMATCH
    assert list(blobs_dir.iterdir()) == []

    # 5. Oversize stream without Content-Length aborts immediately (does not read 30 MiB)
    local_blob_server.chunks_sent.clear()
    local_blob_server.stream_event.clear()
    oversize_url = local_blob_server.add_route(
        "/oversize",
        {
            "status": 200,
            "omit_content_length": True,
            "stream_chunks": [b"A" * (1024 * 1024)] * 30,
        },
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_over:
        vendor_mod.download_foreign_blob(
            [oversize_url],
            digest,
            len(expected),
            blobs_dir / "b3",
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
            retries=0,
        )
    assert exc_over.value.code is vendor_mod.ErrorCode.SIZE_MISMATCH
    assert list(blobs_dir.iterdir()) == []
    assert local_blob_server.stream_event.wait(timeout=5.0)
    assert local_blob_server.chunks_sent[0] < 20

    # 6. Mismatched / non-numeric Content-Length rejects immediately
    for headers in ({"Content-Length": "999"}, {"Content-Length": "abc"}):
        bad_cl_url = local_blob_server.add_route(
            "/bad-cl",
            {"status": 200, "body": b"A" * 999, "headers": headers},
        )
        with pytest.raises(vendor_mod.VendorImageError) as exc_cl:
            vendor_mod.download_foreign_blob(
                [bad_cl_url],
                digest,
                len(expected),
                blobs_dir / "b4",
                url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
                retries=0,
            )
        assert exc_cl.value.code is vendor_mod.ErrorCode.SIZE_MISMATCH
        assert list(blobs_dir.iterdir()) == []

    # 7. 401/403 from foreign URL fails immediately without retry
    local_blob_server.log.clear()
    auth_url = local_blob_server.add_route(
        "/denied",
        {"status": 403, "body": b"forbidden"},
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_auth:
        vendor_mod.download_foreign_blob(
            [auth_url],
            digest,
            len(expected),
            blobs_dir / "b5",
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
            retries=3,
            retry_backoff=0.0,
        )
    assert exc_auth.value.code is vendor_mod.ErrorCode.FOREIGN_URL_AUTH_DENIED
    assert exc_auth.value.code.exit_code == 3
    assert len(local_blob_server.log) == 1

    # 8. All URLs 404 -> UPSTREAM_NOT_FOUND
    not_found_url = local_blob_server.add_route(
        "/missing",
        {"status": 404, "body": b"missing"},
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_404:
        vendor_mod.download_foreign_blob(
            [not_found_url],
            digest,
            len(expected),
            blobs_dir / "b6",
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
            retries=1,
            retry_backoff=0.0,
        )
    assert exc_404.value.code is vendor_mod.ErrorCode.UPSTREAM_NOT_FOUND
    assert exc_404.value.code.exit_code == 4

    # 9. IncompleteRead maps to SIZE_MISMATCH
    def _raise_incomplete(*args, **kwargs):
        del args, kwargs
        msg = b"partial"
        raise http.client.IncompleteRead(msg, 100)

    monkeypatch.setattr(vendor_mod, "_stream_response_to_blob", _raise_incomplete)
    ok_url = local_blob_server.add_route("/inc", {"status": 200, "body": expected})
    with pytest.raises(vendor_mod.VendorImageError) as exc_inc:
        vendor_mod.download_foreign_blob(
            [ok_url],
            digest,
            len(expected),
            blobs_dir / "b7",
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
            retries=0,
        )
    assert exc_inc.value.code is vendor_mod.ErrorCode.SIZE_MISMATCH


def test_materialize_rejects_unmapped_foreign_missing_urls_bad_digest_wrong_arch_cycle_depth(
    tmp_path,
    oci_helper_dir,
):
    # 1. Unmapped foreign mediaType
    crane_unmapped = _make_fake_cli(
        tmp_path / "bin1",
        "crane",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
oci_helper.build_single_manifest_oci(
    pathlib.Path(sys.argv[-1]),
    layers=[{{"mediaType": "application/vnd.custom.foreign.layer", "data": b"x"}}],
)
""",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc1:
        vendor_mod.materialize(
            image="registry.example.com/org/v:1",
            platform="linux/amd64",
            oci_dir=tmp_path / "oci1",
            crane_bin=str(crane_unmapped),
        )
    assert exc1.value.code is vendor_mod.ErrorCode.UNMAPPED_FOREIGN_MEDIATYPE

    # 2. Missing blob without urls
    crane_missing = _make_fake_cli(
        tmp_path / "bin2",
        "crane",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
oci_helper.build_single_manifest_oci(
    pathlib.Path(sys.argv[-1]),
    layers=[{{"mediaType": "application/vnd.oci.image.layer.v1.tar+gzip", "data": b"x", "write_blob": False}}],
)
""",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc2:
        vendor_mod.materialize(
            image="registry.example.com/org/v:1",
            platform="linux/amd64",
            oci_dir=tmp_path / "oci2",
            crane_bin=str(crane_missing),
        )
    assert exc2.value.code is vendor_mod.ErrorCode.MALFORMED_OCI_LAYOUT

    # 3. Path traversal digest in manifest
    crane_bad_digest = _make_fake_cli(
        tmp_path / "bin3",
        "crane",
        f"""
import json, pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
oci = pathlib.Path(sys.argv[-1])
info = oci_helper.build_single_manifest_oci(oci)
m = info["manifest"]
m["layers"][0]["digest"] = "sha256:../../etc/passwd"
mb = json.dumps(m).encode()
md, ms = oci_helper.write_blob(oci, mb)
idx = json.loads((oci / "index.json").read_text())
idx["manifests"][0]["digest"] = md
idx["manifests"][0]["size"] = ms
(oci / "index.json").write_text(json.dumps(idx))
""",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc3:
        vendor_mod.materialize(
            image="registry.example.com/org/v:1",
            platform="linux/amd64",
            oci_dir=tmp_path / "oci3",
            crane_bin=str(crane_bad_digest),
        )
    assert exc3.value.code is vendor_mod.ErrorCode.MALFORMED_OCI_LAYOUT

    # 4. Wrong config architecture for requested platform
    crane_wrong_arch = _make_fake_cli(
        tmp_path / "bin4",
        "crane",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
oci_helper.build_single_manifest_oci(
    pathlib.Path(sys.argv[-1]),
    arch="arm64",
    include_descriptor_platform=False,
)
""",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc4:
        vendor_mod.materialize(
            image="registry.example.com/org/v:1",
            platform="linux/amd64",
            oci_dir=tmp_path / "oci4",
            crane_bin=str(crane_wrong_arch),
        )
    assert exc4.value.code is vendor_mod.ErrorCode.PLATFORM_NOT_FOUND
    assert exc4.value.code.exit_code == 4

    # 5. Descriptor platform disagreeing with config platform
    mismatch_dir = tmp_path / "oci_plat_mismatch"
    info = _build_single_manifest_oci(mismatch_dir, arch="arm64")
    idx = json.loads((mismatch_dir / "index.json").read_text(encoding="utf-8"))
    idx["manifests"][0]["platform"] = {"os": "linux", "architecture": "amd64"}
    (mismatch_dir / "index.json").write_text(json.dumps(idx), encoding="utf-8")
    assert info["manifest_digest"].startswith("sha256:")
    with pytest.raises(vendor_mod.VendorImageError) as exc5:
        vendor_mod.resolve_layout_manifest(mismatch_dir, "linux/amd64")
    assert exc5.value.code is vendor_mod.ErrorCode.MALFORMED_OCI_LAYOUT

    # 6. Nested index depth > MAX_INDEX_DEPTH (5 nested indexes)
    deep_dir = tmp_path / "oci_deep"
    deep_dir.mkdir()
    (deep_dir / "oci-layout").write_text(
        '{"imageLayoutVersion":"1.0.0"}\n',
        encoding="utf-8",
    )
    child_bytes = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [],
        },
    ).encode()
    for level in range(6):
        d, sz = _write_blob(deep_dir, child_bytes)
        child_bytes = json.dumps(
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [
                    {
                        "mediaType": "application/vnd.oci.image.index.v1+json",
                        "digest": d,
                        "size": sz,
                    },
                ],
            },
        ).encode()
        if level == 5:
            (deep_dir / "index.json").write_bytes(child_bytes)
    with pytest.raises(vendor_mod.VendorImageError) as exc6:
        vendor_mod.resolve_layout_manifest(deep_dir, "linux/amd64")
    assert exc6.value.code is vendor_mod.ErrorCode.MALFORMED_OCI_LAYOUT


@pytest.mark.parametrize("use_tar", [False, True])
def test_squash_oci_directory_and_tar_preserve_config_and_push(
    tmp_path,
    oci_helper_dir,
    use_tar,
):
    src_dir = tmp_path / "src-oci"
    l1_bytes, l1_diff = _make_gzip_tar_layer({"a.txt": b"1"})
    l2_bytes, l2_diff = _make_gzip_tar_layer({"b.txt": b"2"})
    special_rt = {
        "Env": [
            "PATH=/usr/local/bin:/usr/bin",
            "EXPR=$FOO ${BAR}",
            "QUOTES=\"hello\" 'world'",
            "BACKSLASH=a\\b\\c",
            "MULTI=a=b=c",
            "EMPTY=",
        ],
        "Labels": {
            "com.nvidia.cuda": "12.4",
            "custom.quote": 'a"b',
            "custom.dollar": "$KEEP",
            "maintainer": "upstream-drop",
            "org.opencontainers.image.created": "2025-01-01T00:00:00Z",
            "org.opencontainers.image.url": "https://upstream.example.com",
            "org.opencontainers.image.source": "https://git.example.com/repo",
            "org.opencontainers.image.revision": "deadbeef",
            "org.opencontainers.image.ref.name": "upstream:old",
            "org.opencontainers.image.base.digest": "sha256:" + "0" * 64,
            "org.opencontainers.image.base.name": "upstream/base:1",
            "org.mobyproject.buildkit.cacheconfig": "drop",
            "com.docker.desktop.x": "drop",
            "desktop.docker.io/y": "drop",
        },
        "User": "1000:1000",
        "WorkingDir": "/workspace",
        "ExposedPorts": {"8000/tcp": {}, "8001/udp": {}},
        "Volumes": {"/data": {}},
        "StopSignal": "SIGRTMIN+3",
        "Entrypoint": ["tini", "--"],
        "Cmd": ["python3", "-m", "vllm.entrypoints.openai.api_server"],
        "Healthcheck": {"Test": ["CMD-SHELL", "exit 0"], "Interval": 30000000000},
        "OnBuild": ["RUN echo should-be-stripped"],
        "ArgsEscaped": True,
    }
    _build_single_manifest_oci(
        src_dir,
        created="2026-12-30T00:00:00Z",
        layers=[
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "data": l1_bytes,
                "diff_id": l1_diff,
            },
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "data": l2_bytes,
                "diff_id": l2_diff,
            },
        ],
        config_rt=special_rt,
    )
    src_input = (
        _build_oci_tar_from_dir(src_dir, tmp_path / "src.tar") if use_tar else src_dir
    )

    docker_rec = tmp_path / "docker_rec.json"
    crane_rec = tmp_path / "crane_rec.json"
    pushed_snapshot = tmp_path / "pushed_oci"

    docker_bin = _make_fake_cli(
        tmp_path / "bin",
        "docker",
        f"""
import json, pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper

argv = sys.argv[1:]
dockerfile_idx = argv.index("--file") + 1
out_arg = argv[argv.index("--output") + 1]
dest = pathlib.Path(out_arg.split("dest=", 1)[1])
rec = {{
    "argv": argv,
    "dockerfile": pathlib.Path(argv[dockerfile_idx]).read_text(encoding="utf-8"),
}}
pathlib.Path({str(docker_rec)!r}).write_text(json.dumps(rec), encoding="utf-8")
flat_bytes, flat_diff = oci_helper.make_gzip_tar_layer({{"a.txt": b"1", "b.txt": b"2"}})
oci_helper.build_single_manifest_oci(
    dest,
    created="2026-12-30T01:02:03Z",
    layers=[{{
        "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
        "data": flat_bytes,
        "diff_id": flat_diff,
    }}],
    config_rt={{"Env": ["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"]}},
)
""",
    )
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        f"""
import json, pathlib, shutil, sys
argv = sys.argv[1:]
refs_path = pathlib.Path(argv[argv.index("--image-refs") + 1])
oci_dir = pathlib.Path(argv[-2])
dst_tag = argv[-1]
shutil.copytree(oci_dir, pathlib.Path({str(pushed_snapshot)!r}), dirs_exist_ok=True)
idx = json.loads((oci_dir / "index.json").read_text(encoding="utf-8"))
digest = idx["manifests"][0]["digest"]
repo = dst_tag.rsplit(":", 1)[0] if ":" in dst_tag.rsplit("/", 1)[-1] else dst_tag
refs_path.write_text(f"{{repo}}@{{digest}}\\n", encoding="utf-8")
pathlib.Path({str(crane_rec)!r}).write_text(json.dumps({{"argv": argv}}), encoding="utf-8")
""",
    )

    work_dir = tmp_path / "work"
    out_json = work_dir / "squash.json"
    gh_out = tmp_path / "squash_gh.txt"
    proc = subprocess.run(
        [
            sys.executable,
            str(MODULE_PATH),
            "squash-oci",
            "--src-oci",
            str(src_input),
            "--platform",
            "linux/amd64",
            "--tag",
            "harbor.sourcefind.cn:5443/gpustack/runner:hggc13.0-vllm0.33.0-linux-amd64",
            "--work-dir",
            str(work_dir),
            "--docker-bin",
            str(docker_bin),
            "--crane-bin",
            str(crane_bin),
            "--output",
            str(out_json),
            "--github-output",
            str(gh_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["command"] == "squash-oci"
    assert result["source_layers"] == 2
    assert (
        result["image_ref"]
        == f"harbor.sourcefind.cn:5443/gpustack/runner@{result['digest']}"
    )
    assert [p.name for p in work_dir.iterdir()] == ["squash.json"]
    assert gh_out.read_text(encoding="utf-8").splitlines() == [
        f"digest={result['digest']}",
        f"image_ref={result['image_ref']}",
        f"tag={result['tag']}",
    ]

    d_rec = json.loads(docker_rec.read_text(encoding="utf-8"))
    assert (
        d_rec["dockerfile"]
        == "# syntax=docker/dockerfile:1\nFROM scratch\nCOPY --from=src / /\n"
    )
    assert "--provenance=false" in d_rec["argv"]
    assert "--sbom=false" in d_rec["argv"]
    assert any(a.startswith("src=oci-layout://") for a in d_rec["argv"])

    c_rec = json.loads(crane_rec.read_text(encoding="utf-8"))
    assert "--allow-nondistributable-artifacts" not in c_rec["argv"]

    pushed_manifest = json.loads(
        (
            pushed_snapshot / "blobs" / "sha256" / result["digest"].split(":", 1)[1]
        ).read_text(encoding="utf-8"),
    )
    assert len(pushed_manifest["layers"]) == 1
    assert pushed_manifest["config"]["digest"] == result["config_digest"]

    pushed_cfg = json.loads(
        (
            pushed_snapshot
            / "blobs"
            / "sha256"
            / result["config_digest"].split(":", 1)[1]
        ).read_text(encoding="utf-8"),
    )
    assert pushed_cfg["created"] == "2026-12-30T01:02:03Z"
    rt = pushed_cfg["config"]
    assert rt["Env"] == special_rt["Env"]
    assert rt["Labels"] == {
        "com.nvidia.cuda": "12.4",
        "custom.quote": 'a"b',
        "custom.dollar": "$KEEP",
    }
    assert rt["User"] == "1000:1000"
    assert rt["WorkingDir"] == "/workspace"
    assert rt["ExposedPorts"] == {"8000/tcp": {}, "8001/udp": {}}
    assert rt["Volumes"] == {"/data": {}}
    assert rt["StopSignal"] == "SIGRTMIN+3"
    assert rt["Entrypoint"] == ["tini", "--"]
    assert rt["Cmd"] == ["python3", "-m", "vllm.entrypoints.openai.api_server"]
    assert rt["Healthcheck"] == special_rt["Healthcheck"]
    assert "OnBuild" not in rt
    assert "ArgsEscaped" not in rt
    assert len(pushed_cfg["rootfs"]["diff_ids"]) == 1
    assert len(pushed_cfg["history"]) == 1


def test_squash_oci_standalone_cmd_variant_stripped_labels_stdout_push_and_retries(
    tmp_path,
    oci_helper_dir,
):
    src_dir = tmp_path / "src-oci"
    _build_single_manifest_oci(
        src_dir,
        arch="arm64",
        variant="v8",
        config_rt={
            "Entrypoint": [],
            "Cmd": ["/bin/bash", "-lc", "echo standalone"],
            "Labels": {"maintainer": "drop-only", "org.mobyproject.buildkit.x": "drop"},
        },
    )
    pushed_snapshot = tmp_path / "pushed"
    docker_bin = _make_fake_cli(
        tmp_path / "bin",
        "docker",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
out_arg = sys.argv[sys.argv.index("--output") + 1]
dest = pathlib.Path(out_arg.split("dest=", 1)[1])
oci_helper.build_single_manifest_oci(dest, arch="arm64", variant="v8")
""",
    )
    attempts_file = tmp_path / "push_attempts.txt"
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        f"""
import json, pathlib, shutil, sys
ap = pathlib.Path({str(attempts_file)!r})
n = int(ap.read_text()) + 1 if ap.exists() else 1
ap.write_text(str(n))
if n == 1:
    sys.stderr.write("503 Service Unavailable\\n")
    sys.exit(1)
argv = sys.argv[1:]
oci_dir = pathlib.Path(argv[-2])
shutil.copytree(oci_dir, pathlib.Path({str(pushed_snapshot)!r}), dirs_exist_ok=True)
digest = json.loads((oci_dir / "index.json").read_text())["manifests"][0]["digest"]
# Leave --image-refs empty to exercise stdout digest fallback
sys.stdout.write(f"gpustack/runner@{{digest}}\\n")
""",
    )
    res = vendor_mod.squash_oci(
        src_oci=src_dir,
        platform="linux/arm64/v8",
        tag="gpustack/runner:test",
        docker_bin=str(docker_bin),
        crane_bin=str(crane_bin),
        retries=2,
        retry_backoff=0.0,
    )
    assert int(attempts_file.read_text()) == 2
    cfg = json.loads(
        (
            pushed_snapshot / "blobs" / "sha256" / res["config_digest"].split(":", 1)[1]
        ).read_text(encoding="utf-8"),
    )
    assert cfg["variant"] == "v8"
    assert "Entrypoint" not in cfg["config"]
    assert "Labels" not in cfg["config"]
    assert cfg["config"]["Cmd"] == ["/bin/bash", "-lc", "echo standalone"]


def test_squash_oci_valid_intra_blobs_hardlink_tar(tmp_path, oci_helper_dir):
    src_dir = tmp_path / "src-oci"
    info = _build_single_manifest_oci(src_dir)
    # Create a tar with an intra-blobs/sha256 hardlink (LNKTYPE)
    tar_path = tmp_path / "hl.tar"
    cfg_hex = info["config_digest"].split(":", 1)[1]
    with tarfile.open(tar_path, "w") as tf:
        for path in sorted(src_dir.rglob("*")):
            rel = path.relative_to(src_dir).as_posix()
            tf.add(path, arcname=f"./{rel}", recursive=False)
        hl_info = tarfile.TarInfo(name=f"./blobs/sha256/{cfg_hex}.alias")
        hl_info.type = tarfile.LNKTYPE
        hl_info.linkname = f"./blobs/sha256/{cfg_hex}"
        tf.addfile(hl_info)

    docker_bin = _make_fake_cli(
        tmp_path / "bin",
        "docker",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
dest = pathlib.Path(sys.argv[sys.argv.index("--output") + 1].split("dest=", 1)[1])
oci_helper.build_single_manifest_oci(dest)
""",
    )
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        """
import json, pathlib, sys
refs = pathlib.Path(sys.argv[sys.argv.index("--image-refs") + 1])
oci = pathlib.Path(sys.argv[-2])
digest = json.loads((oci / "index.json").read_text())["manifests"][0]["digest"]
refs.write_text(f"gpustack/runner@{digest}\\n")
""",
    )
    res = vendor_mod.squash_oci(
        src_oci=tar_path,
        platform="linux/amd64",
        tag="gpustack/runner:hl",
        docker_bin=str(docker_bin),
        crane_bin=str(crane_bin),
    )
    assert res["digest"].startswith("sha256:")


@pytest.mark.parametrize(
    "member_name, member_type, linkname",
    [
        ("../escape.txt", tarfile.REGTYPE, ""),
        ("/etc/passwd", tarfile.REGTYPE, ""),
        ("blobs\\evil", tarfile.REGTYPE, ""),
        ("blobs/sha256/sym", tarfile.SYMTYPE, "/etc/passwd"),
        ("blobs/sha256/pipe", tarfile.FIFOTYPE, ""),
        ("blobs/sha256/dev", tarfile.CHRTYPE, ""),
        ("blobs/sha256/hl", tarfile.LNKTYPE, "../index.json"),
        ("blobs/sha256/hl-missing", tarfile.LNKTYPE, "blobs/sha256/missing"),
    ],
)
def test_squash_oci_rejects_unsafe_tar_entries(
    tmp_path,
    member_name,
    member_type,
    linkname,
):
    bad_tar = tmp_path / "bad.tar"
    with tarfile.open(bad_tar, "w") as tf:
        info = tarfile.TarInfo(name=member_name)
        info.type = member_type
        if linkname:
            info.linkname = linkname
        if member_type == tarfile.REGTYPE:
            data = b"evil"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        else:
            tf.addfile(info)

    with pytest.raises(vendor_mod.VendorImageError) as exc:
        vendor_mod.squash_oci(
            src_oci=bad_tar,
            platform="linux/amd64",
            tag="gpustack/runner:test",
        )
    assert exc.value.code is vendor_mod.ErrorCode.UNSAFE_ARCHIVE_ENTRY
    assert exc.value.code.exit_code == 5


def test_squash_oci_negative_missing_src_buildx_fail_two_layers_auth_timeout_and_mismatch(
    tmp_path,
    oci_helper_dir,
):
    with pytest.raises(vendor_mod.VendorImageError) as exc_missing:
        vendor_mod.squash_oci(
            src_oci=tmp_path / "does-not-exist",
            platform="linux/amd64",
            tag="gpustack/runner:test",
        )
    assert exc_missing.value.code is vendor_mod.ErrorCode.MISSING_SOURCE_PATH
    assert exc_missing.value.code.exit_code == 2

    src_dir = tmp_path / "src"
    _build_single_manifest_oci(src_dir)

    # Buildx fails
    docker_fail = _make_fake_cli(
        tmp_path / "b1",
        "docker",
        "import sys; sys.stderr.write('boom\\n'); sys.exit(1)",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_bfail:
        vendor_mod.squash_oci(
            src_oci=src_dir,
            platform="linux/amd64",
            tag="gpustack/runner:test",
            docker_bin=str(docker_fail),
        )
    assert exc_bfail.value.code is vendor_mod.ErrorCode.BUILDX_FLATTEN_FAILED
    assert exc_bfail.value.code.exit_code == 7

    # Buildx times out
    docker_timeout = _make_fake_cli(
        tmp_path / "b_to",
        "docker",
        "import time; time.sleep(30)",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_bto:
        vendor_mod.squash_oci(
            src_oci=src_dir,
            platform="linux/amd64",
            tag="gpustack/runner:test",
            docker_bin=str(docker_timeout),
            build_timeout=0.1,
        )
    assert exc_bto.value.code is vendor_mod.ErrorCode.BUILDX_FLATTEN_FAILED
    assert exc_bto.value.code.exit_code == 7

    # Buildx produces 2 layers
    docker_two = _make_fake_cli(
        tmp_path / "b2",
        "docker",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
dest = pathlib.Path(sys.argv[sys.argv.index("--output") + 1].split("dest=", 1)[1])
l1, d1 = oci_helper.make_gzip_tar_layer({{"1": b"1"}})
l2, d2 = oci_helper.make_gzip_tar_layer({{"2": b"2"}})
oci_helper.build_single_manifest_oci(dest, layers=[
    {{"mediaType": "application/vnd.oci.image.layer.v1.tar+gzip", "data": l1, "diff_id": d1}},
    {{"mediaType": "application/vnd.oci.image.layer.v1.tar+gzip", "data": l2, "diff_id": d2}},
])
""",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_two:
        vendor_mod.squash_oci(
            src_oci=src_dir,
            platform="linux/amd64",
            tag="gpustack/runner:test",
            docker_bin=str(docker_two),
        )
    assert exc_two.value.code is vendor_mod.ErrorCode.BUILDX_FLATTEN_FAILED

    # Valid buildx
    docker_ok = _make_fake_cli(
        tmp_path / "b3",
        "docker",
        f"""
import pathlib, sys
sys.path.insert(0, {oci_helper_dir!r})
import oci_helper
dest = pathlib.Path(sys.argv[sys.argv.index("--output") + 1].split("dest=", 1)[1])
oci_helper.build_single_manifest_oci(dest)
""",
    )

    # crane push 401
    crane_auth = _make_fake_cli(
        tmp_path / "b3",
        "crane",
        "import sys; sys.stderr.write('401 UNAUTHORIZED\\n'); sys.exit(1)",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_auth:
        vendor_mod.squash_oci(
            src_oci=src_dir,
            platform="linux/amd64",
            tag="gpustack/runner:test",
            docker_bin=str(docker_ok),
            crane_bin=str(crane_auth),
        )
    assert exc_auth.value.code is vendor_mod.ErrorCode.REGISTRY_AUTH_DENIED
    assert exc_auth.value.code.exit_code == 3

    # crane push timeout exhausted -> PUSH_FAILED (exit 7)
    crane_to = _make_fake_cli(
        tmp_path / "b_cto",
        "crane",
        "import time; time.sleep(30)",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_cto:
        vendor_mod.squash_oci(
            src_oci=src_dir,
            platform="linux/amd64",
            tag="gpustack/runner:test",
            docker_bin=str(docker_ok),
            crane_bin=str(crane_to),
            retries=0,
            push_timeout=0.1,
        )
    assert exc_cto.value.code is vendor_mod.ErrorCode.PUSH_FAILED
    assert exc_cto.value.code.exit_code == 7

    # crane push digest mismatch
    crane_mismatch = _make_fake_cli(
        tmp_path / "b4",
        "crane",
        """
import pathlib, sys
refs = pathlib.Path(sys.argv[sys.argv.index("--image-refs") + 1])
refs.write_text("gpustack/runner@sha256:" + "1" * 64 + "\\n")
""",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_mm:
        vendor_mod.squash_oci(
            src_oci=src_dir,
            platform="linux/amd64",
            tag="gpustack/runner:test",
            docker_bin=str(docker_ok),
            crane_bin=str(crane_mismatch),
        )
    assert exc_mm.value.code is vendor_mod.ErrorCode.PUSHED_DIGEST_MISMATCH
    assert exc_mm.value.code.exit_code == 7


def test_verify_manifest_single_and_multi_arch_with_port_diamond_and_anonymous(
    tmp_path,
    monkeypatch,
):
    caller_dcfg = tmp_path / "caller-dcfg"
    caller_dcfg.mkdir()
    (caller_dcfg / "config.json").write_text(
        '{"auths":{"hub":{"auth":"abc"}}}',
        encoding="utf-8",
    )
    monkeypatch.setenv("DOCKER_CONFIG", str(caller_dcfg))

    m_amd = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": "sha256:" + "a" * 64,
                "size": 100,
            },
            "layers": [
                {
                    "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                    "digest": "sha256:" + "b" * 64,
                    "size": 200,
                },
            ],
        },
        separators=(",", ":"),
    ).encode("utf-8")
    d_amd = _sha256_digest(m_amd)

    m_arm = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
            "config": {
                "mediaType": "application/vnd.docker.container.image.v1+json",
                "digest": "sha256:" + "c" * 64,
                "size": 100,
            },
            "layers": [
                {
                    "mediaType": "application/vnd.docker.image.rootfs.diff.tar.gzip",
                    "digest": "sha256:" + "d" * 64,
                    "size": 200,
                },
            ],
        },
        separators=(",", ":"),
    ).encode("utf-8")
    d_arm = _sha256_digest(m_arm)

    # Also test diamond duplicate reference inside index: d_amd referenced twice -> fetched once
    idx_bytes = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.docker.distribution.manifest.list.v2+json",
            "manifests": [
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": d_amd,
                    "size": len(m_amd),
                    "platform": {"os": "linux", "architecture": "amd64"},
                },
                {
                    "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                    "digest": d_arm,
                    "size": len(m_arm),
                    "platform": {"os": "linux", "architecture": "arm64"},
                },
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": d_amd,
                    "size": len(m_amd),
                },
            ],
        },
        separators=(",", ":"),
    ).encode("utf-8")
    d_idx = _sha256_digest(idx_bytes)

    store_file = tmp_path / "manifests.json"
    store_file.write_text(
        json.dumps(
            {
                f"harbor.sourcefind.cn:5443/org/img@{d_idx}": idx_bytes.decode(),
                f"harbor.sourcefind.cn:5443/org/img@{d_amd}": m_amd.decode(),
                f"harbor.sourcefind.cn:5443/org/img@{d_arm}": m_arm.decode(),
            },
        ),
        encoding="utf-8",
    )
    calls_log = tmp_path / "calls.json"
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        f"""
import json, os, pathlib, sys
store = json.loads(pathlib.Path({str(store_file)!r}).read_text())
log_p = pathlib.Path({str(calls_log)!r})
calls = json.loads(log_p.read_text()) if log_p.exists() else []
dcfg = os.environ.get("DOCKER_CONFIG")
dcfg_json = pathlib.Path(dcfg, "config.json").read_text() if dcfg and pathlib.Path(dcfg, "config.json").exists() else None
calls.append({{"argv": sys.argv[1:], "dcfg_json": dcfg_json}})
log_p.write_text(json.dumps(calls))
ref = sys.argv[-1]
sys.stdout.write(store[ref])
""",
    )

    out_json = tmp_path / "verify_out.json"
    gh_out = tmp_path / "verify_gh.txt"
    proc = subprocess.run(
        [
            sys.executable,
            str(MODULE_PATH),
            "verify-manifest",
            "--image",
            f"harbor.sourcefind.cn:5443/org/img:v1@{d_idx}",
            "--expected-layers",
            "1",
            "--crane-bin",
            str(crane_bin),
            "--output",
            str(out_json),
            "--github-output",
            str(gh_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["verified"] is True
    assert res["digest"] == d_idx
    assert len(res["checked_manifests"]) == 2
    assert gh_out.read_text(encoding="utf-8").splitlines() == [
        "verified=true",
        f"digest={d_idx}",
    ]

    calls = json.loads(calls_log.read_text(encoding="utf-8"))
    assert [c["argv"] for c in calls] == [
        ["manifest", f"harbor.sourcefind.cn:5443/org/img@{d_idx}"],
        ["manifest", f"harbor.sourcefind.cn:5443/org/img@{d_amd}"],
        ["manifest", f"harbor.sourcefind.cn:5443/org/img@{d_arm}"],
    ]
    assert json.loads(calls[0]["dcfg_json"]) == {"auths": {"hub": {"auth": "abc"}}}

    # Verify --anonymous via in-process main() isolates DOCKER_CONFIG
    calls_log.unlink()
    rc = vendor_mod.main(
        [
            "verify-manifest",
            "--image",
            f"harbor.sourcefind.cn:5443/org/img@{d_amd}",
            "--crane-bin",
            str(crane_bin),
            "--anonymous",
            "--output",
            str(tmp_path / "verify_anon.json"),
            "--github-output",
            str(tmp_path / "verify_anon_gh.txt"),
        ],
    )
    assert rc == 0
    anon_calls = json.loads(calls_log.read_text(encoding="utf-8"))
    assert json.loads(anon_calls[0]["dcfg_json"]) == {"auths": {}}


def test_verify_manifest_rejects_tag_only_tampered_unknown_cycle_and_foreign(tmp_path):
    with pytest.raises(vendor_mod.VendorImageError) as exc_tag:
        vendor_mod.verify_manifest(image="gpustack/runner:latest")
    assert exc_tag.value.code is vendor_mod.ErrorCode.MISSING_DIGEST_REF
    assert exc_tag.value.code.exit_code == 2

    def _run_with_payload(
        raw_bytes: bytes,
        requested_digest: str | None = None,
        expected_layers: int | None = None,
    ):
        digest = requested_digest or _sha256_digest(raw_bytes)
        payload_file = tmp_path / "payload.bin"
        payload_file.write_bytes(raw_bytes)
        crane_bin = _make_fake_cli(
            tmp_path / "bin_payload",
            "crane",
            f"import pathlib, sys; sys.stdout.buffer.write(pathlib.Path({str(payload_file)!r}).read_bytes())",
        )
        return vendor_mod.verify_manifest(
            image=f"gpustack/runner@{digest}",
            expected_layers=expected_layers,
            crane_bin=str(crane_bin),
        )

    # Digest mismatch (tampered bytes)
    with pytest.raises(vendor_mod.VendorImageError) as exc_tamper:
        _run_with_payload(b'{"schemaVersion":2}', requested_digest="sha256:" + "0" * 64)
    assert exc_tamper.value.code is vendor_mod.ErrorCode.DIGEST_MISMATCH
    assert exc_tamper.value.code.exit_code == 5

    # Empty, non-JSON, wrong schemaVersion, unknown mediaType, empty layers
    for bad_bytes in (
        b"",
        b"not json",
        json.dumps(
            {
                "schemaVersion": 1,
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
            },
        ).encode(),
        json.dumps(
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.custom.unknown+json",
            },
        ).encode(),
        json.dumps(
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "config": {
                    "mediaType": "application/vnd.oci.image.config.v1+json",
                    "digest": "sha256:" + "a" * 64,
                    "size": 10,
                },
                "layers": [],
            },
        ).encode(),
    ):
        with pytest.raises(vendor_mod.VendorImageError) as exc_mal:
            _run_with_payload(bad_bytes)
        assert exc_mal.value.code.exit_code == 5

    # Foreign mediaType
    foreign_manifest = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": "sha256:" + "a" * 64,
                "size": 10,
            },
            "layers": [
                {
                    "mediaType": "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip",
                    "digest": "sha256:" + "b" * 64,
                    "size": 20,
                },
            ],
        },
    ).encode()
    with pytest.raises(vendor_mod.VendorImageError) as exc_for:
        _run_with_payload(foreign_manifest)
    assert exc_for.value.code is vendor_mod.ErrorCode.MANIFEST_FOREIGN_MEDIATYPE
    assert exc_for.value.code.exit_code == 6
    assert exc_for.value.details["layer_digest"] == "sha256:" + "b" * 64

    # Nondistributable mediaType on config descriptor
    nondist_cfg = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.layer.nondistributable.v1.tar+gzip",
                "digest": "sha256:" + "a" * 64,
                "size": 10,
            },
            "layers": [
                {
                    "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                    "digest": "sha256:" + "c" * 64,
                    "size": 20,
                },
            ],
        },
    ).encode()
    with pytest.raises(vendor_mod.VendorImageError) as exc_nd:
        _run_with_payload(nondist_cfg)
    assert exc_nd.value.code is vendor_mod.ErrorCode.MANIFEST_FOREIGN_MEDIATYPE
    assert exc_nd.value.code.exit_code == 6

    # Non-empty urls
    url_manifest = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": "sha256:" + "a" * 64,
                "size": 10,
            },
            "layers": [
                {
                    "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                    "digest": "sha256:" + "d" * 64,
                    "size": 20,
                    "urls": ["https://vendor.example.com/layer"],
                },
            ],
        },
    ).encode()
    with pytest.raises(vendor_mod.VendorImageError) as exc_url:
        _run_with_payload(url_manifest)
    assert exc_url.value.code is vendor_mod.ErrorCode.MANIFEST_EXTERNAL_URLS
    assert exc_url.value.code.exit_code == 6

    # Expected layers mismatch
    two_layer_manifest = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": "sha256:" + "a" * 64,
                "size": 10,
            },
            "layers": [
                {
                    "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                    "digest": "sha256:" + "1" * 64,
                    "size": 20,
                },
                {
                    "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                    "digest": "sha256:" + "2" * 64,
                    "size": 20,
                },
            ],
        },
    ).encode()
    with pytest.raises(vendor_mod.VendorImageError) as exc_cnt:
        _run_with_payload(two_layer_manifest, expected_layers=1)
    assert exc_cnt.value.code is vendor_mod.ErrorCode.MANIFEST_LAYER_COUNT_MISMATCH
    assert exc_cnt.value.code.exit_code == 6


def test_verify_manifest_rejects_foreign_in_second_child_depth_and_crane_errors(
    tmp_path,
):
    good = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": "sha256:" + "a" * 64,
                "size": 10,
            },
            "layers": [
                {
                    "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                    "digest": "sha256:" + "b" * 64,
                    "size": 20,
                },
            ],
        },
    ).encode()
    bad_child = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": "sha256:" + "c" * 64,
                "size": 10,
            },
            "layers": [
                {
                    "mediaType": "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip",
                    "digest": "sha256:" + "d" * 64,
                    "size": 20,
                },
            ],
        },
    ).encode()
    d_good = _sha256_digest(good)
    d_bad = _sha256_digest(bad_child)
    idx = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": d_good,
                    "size": len(good),
                },
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": d_bad,
                    "size": len(bad_child),
                },
            ],
        },
    ).encode()
    d_idx = _sha256_digest(idx)
    store = tmp_path / "store.json"
    store.write_text(
        json.dumps(
            {
                f"gpustack/runner@{d_idx}": idx.decode(),
                f"gpustack/runner@{d_good}": good.decode(),
                f"gpustack/runner@{d_bad}": bad_child.decode(),
            },
        ),
    )
    crane_bin = _make_fake_cli(
        tmp_path / "bin",
        "crane",
        f"import json, pathlib, sys; store = json.loads(pathlib.Path({str(store)!r}).read_text()); sys.stdout.write(store[sys.argv[-1]])",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc:
        vendor_mod.verify_manifest(
            image=f"gpustack/runner@{d_idx}",
            crane_bin=str(crane_bin),
        )
    assert exc.value.code is vendor_mod.ErrorCode.MANIFEST_FOREIGN_MEDIATYPE
    assert exc.value.code.exit_code == 6
    assert exc.value.details["manifest_digest"] == d_bad

    # Depth > 4 nested index rejected (exit 5)
    deep_store: dict[str, str] = {}
    cur_bytes = good
    cur_digest = d_good
    cur_mt = "application/vnd.oci.image.manifest.v1+json"
    for _ in range(5):
        parent_bytes = json.dumps(
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [
                    {
                        "mediaType": cur_mt,
                        "digest": cur_digest,
                        "size": len(cur_bytes),
                    },
                ],
            },
        ).encode()
        cur_bytes = parent_bytes
        cur_digest = _sha256_digest(cur_bytes)
        cur_mt = "application/vnd.oci.image.index.v1+json"
        deep_store[f"gpustack/runner@{cur_digest}"] = cur_bytes.decode()
    deep_store_path = tmp_path / "deep_store.json"
    deep_store_path.write_text(json.dumps(deep_store), encoding="utf-8")
    crane_deep = _make_fake_cli(
        tmp_path / "bin_deep",
        "crane",
        f"import json, pathlib, sys; store = json.loads(pathlib.Path({str(deep_store_path)!r}).read_text()); sys.stdout.write(store[sys.argv[-1]])",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_depth:
        vendor_mod.verify_manifest(
            image=f"gpustack/runner@{cur_digest}",
            crane_bin=str(crane_deep),
        )
    assert exc_depth.value.code is vendor_mod.ErrorCode.MALFORMED_OCI_LAYOUT
    assert exc_depth.value.code.exit_code == 5

    # Crane auth error / 404 / transient retry recovery in verify-manifest
    crane_401 = _make_fake_cli(
        tmp_path / "b401",
        "crane",
        "import sys; sys.stderr.write('401 UNAUTHORIZED\\n'); sys.exit(1)",
    )
    with pytest.raises(vendor_mod.VendorImageError) as exc_401:
        vendor_mod.verify_manifest(
            image=f"gpustack/runner@{d_good}",
            crane_bin=str(crane_401),
        )
    assert exc_401.value.code is vendor_mod.ErrorCode.REGISTRY_AUTH_DENIED

    cnt_file = tmp_path / "vm_cnt.txt"
    good_file = tmp_path / "good.bin"
    good_file.write_bytes(good)
    crane_retry = _make_fake_cli(
        tmp_path / "bretry",
        "crane",
        f"""
import pathlib, sys
cp = pathlib.Path({str(cnt_file)!r})
n = int(cp.read_text()) + 1 if cp.exists() else 1
cp.write_text(str(n))
if n < 2:
    sys.stderr.write("429 TOOMANYREQUESTS\\n")
    sys.exit(1)
sys.stdout.buffer.write(pathlib.Path({str(good_file)!r}).read_bytes())
""",
    )
    res_vm = vendor_mod.verify_manifest(
        image=f"gpustack/runner@{d_good}",
        crane_bin=str(crane_retry),
        retries=2,
        retry_backoff=0.0,
    )
    assert res_vm["verified"] is True
    assert int(cnt_file.read_text()) == 2
