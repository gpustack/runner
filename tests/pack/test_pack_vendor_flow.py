"""Offline workflow policy and end-to-end vendor digest continuity tests for Pack."""

from __future__ import annotations

import gzip
import hashlib
import http.server
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

# Subprocess calls invoke sys.executable, bash, or temporary fake binaries on fixed paths.
# ruff: noqa: S603

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = REPO_ROOT / "pack"
PACK_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "pack.yml"
EXPAND_MATRIX = PACK_DIR / "expand_matrix.sh"
RESOLVE_DOCKERFILE = PACK_DIR / "resolve_dockerfile.sh"
VENDOR_IMAGE_PATH = PACK_DIR / "vendor_image.py"
COLLECT_DEPS_PATH = PACK_DIR / "collect_dependencies.py"
PROMOTE_SUPPORT_PATH = PACK_DIR / "promote_support.py"
MAPPING_PATH = PACK_DIR / "dependencies.json"
LINT_WORKFLOWS_PATH = REPO_ROOT / ".auto-sync" / "checks" / "lint_workflows.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


vendor_mod = _load_module("pack_vendor_image_flow_test", VENDOR_IMAGE_PATH)
collector_mod = _load_module("pack_collect_deps_flow_test", COLLECT_DEPS_PATH)
lint_mod = _load_module("pack_lint_workflows_flow_test", LINT_WORKFLOWS_PATH)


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


def _build_oci_layout(
    oci_dir: Path,
    *,
    layers: list[dict],
    config_rt: dict | None = None,
    os_name: str = "linux",
    arch: str = "amd64",
    manifest_media_type: str = "application/vnd.oci.image.manifest.v1+json",
    config_media_type: str = "application/vnd.oci.image.config.v1+json",
) -> dict:
    oci_dir.mkdir(parents=True, exist_ok=True)
    (oci_dir / "oci-layout").write_text(
        '{"imageLayoutVersion":"1.0.0"}\n',
        encoding="utf-8",
    )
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

    cfg_obj = {
        "architecture": arch,
        "os": os_name,
        "config": config_rt if config_rt is not None else {},
        "rootfs": {"type": "layers", "diff_ids": diff_ids},
        "history": [{"created_by": "pack-flow-test"}],
    }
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
    index_obj = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {
                "mediaType": manifest_media_type,
                "digest": manifest_digest,
                "size": manifest_size,
                "platform": {"os": os_name, "architecture": arch},
            },
        ],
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


def _write_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_fake_crane(
    bin_dir: Path,
    *,
    registry_dir: Path,
    pull_source_dir: Path,
) -> Path:
    """Create a fake crane CLI backed by local directories."""
    script = f"""#!{sys.executable}
import hashlib
import json
import pathlib
import shutil
import sys

REGISTRY_DIR = pathlib.Path({str(registry_dir)!r})
PULL_SOURCE_DIR = pathlib.Path({str(pull_source_dir)!r})
REGISTRY_DIR.mkdir(parents=True, exist_ok=True)


def sha256_digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def cmd_pull(argv: list[str]) -> int:
    dest = pathlib.Path(argv[-1])
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(PULL_SOURCE_DIR, dest)
    return 0


def cmd_push(argv: list[str]) -> int:
    refs_file = None
    positional = []
    i = 0
    while i < len(argv):
        if argv[i] == "--image-refs":
            refs_file = pathlib.Path(argv[i + 1])
            i += 2
        else:
            positional.append(argv[i])
            i += 1
    oci_dir = pathlib.Path(positional[0])
    dst_tag = positional[1]
    index = json.loads((oci_dir / "index.json").read_text(encoding="utf-8"))
    manifest_digest = index["manifests"][0]["digest"]
    manifest_hex = manifest_digest.split(":", 1)[1]
    manifest_bytes = (oci_dir / "blobs" / "sha256" / manifest_hex).read_bytes()
    if sha256_digest(manifest_bytes) != manifest_digest:
        sys.stderr.write("manifest digest mismatch on push\\n")
        return 1
    manifests_dir = REGISTRY_DIR / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / manifest_hex).write_bytes(manifest_bytes)
    repo = dst_tag.rsplit(":", 1)[0] if ":" in dst_tag.rsplit("/", 1)[-1] else dst_tag
    pushed_ref = f"{{repo}}@{{manifest_digest}}"
    if refs_file is not None:
        refs_file.write_text(pushed_ref + "\\n", encoding="utf-8")
    sys.stdout.write(pushed_ref + "\\n")
    return 0


def cmd_manifest(argv: list[str]) -> int:
    ref = argv[-1]
    if "@" not in ref:
        sys.stderr.write(f"MANIFEST_UNKNOWN: {{ref}}\\n")
        return 1
    digest = ref.rsplit("@", 1)[1]
    hex_digest = digest.split(":", 1)[1]
    manifest_path = REGISTRY_DIR / "manifests" / hex_digest
    if not manifest_path.is_file():
        sys.stderr.write(f"MANIFEST_UNKNOWN: {{ref}}\\n")
        return 1
    sys.stdout.buffer.write(manifest_path.read_bytes())
    return 0


def main() -> int:
    cmd = sys.argv[1]
    rest = sys.argv[2:]
    if cmd == "pull":
        return cmd_pull(rest)
    if cmd == "push":
        return cmd_push(rest)
    if cmd == "manifest":
        return cmd_manifest(rest)
    sys.stderr.write(f"unsupported fake crane subcommand: {{cmd}}\\n")
    return 2


raise SystemExit(main())
"""
    return _write_executable(bin_dir / "crane", script)


def _make_fake_docker(
    bin_dir: Path,
    *,
    state_dir: Path,
    probe_distributions: dict[str, str],
) -> Path:
    """Create a fake docker CLI supporting buildx flatten, pull/inspect/run, and imagetools."""
    script = f"""#!{sys.executable}
import gzip
import hashlib
import io
import json
import pathlib
import sys
import tarfile

STATE_DIR = pathlib.Path({str(state_dir)!r})
STATE_DIR.mkdir(parents=True, exist_ok=True)
PROBE_DISTRIBUTIONS = json.loads({json.dumps(probe_distributions)!r})
LOG_FILE = STATE_DIR / "docker-calls.jsonl"


def log_call(args: list[str]) -> None:
    with LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(args) + "\\n")


def sha256_digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def make_flat_layer() -> tuple[bytes, str]:
    raw_buf = io.BytesIO()
    with tarfile.open(fileobj=raw_buf, mode="w") as tf:
        payload = b"squashed-rootfs\\n"
        info = tarfile.TarInfo(name="usr/local/bin/tini")
        info.size = len(payload)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(payload))
    raw_tar = raw_buf.getvalue()
    diff_id = sha256_digest(raw_tar)
    gz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=gz_buf, mode="wb", mtime=0) as gz:
        gz.write(raw_tar)
    return gz_buf.getvalue(), diff_id


def cmd_buildx_build(argv: list[str]) -> int:
    output_spec = ""
    platform = "linux/amd64"
    i = 0
    while i < len(argv):
        if argv[i] == "--output":
            output_spec = argv[i + 1]
            i += 2
        elif argv[i] == "--platform":
            platform = argv[i + 1]
            i += 2
        else:
            i += 1
    dest = ""
    for part in output_spec.split(","):
        if part.startswith("dest="):
            dest = part.split("=", 1)[1]
    out_dir = pathlib.Path(dest)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "oci-layout").write_text('{{"imageLayoutVersion":"1.0.0"}}\\n', encoding="utf-8")
    layer_bytes, diff_id = make_flat_layer()
    layer_digest = sha256_digest(layer_bytes)
    blobs_dir = out_dir / "blobs" / "sha256"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    (blobs_dir / layer_digest.split(":", 1)[1]).write_bytes(layer_bytes)
    os_name, arch = platform.split("/", 1)
    cfg = {{
        "architecture": arch,
        "os": os_name,
        "config": {{}},
        "rootfs": {{"type": "layers", "diff_ids": [diff_id]}},
        "history": [{{"created_by": "COPY --from=src / /"}}],
    }}
    cfg_bytes = json.dumps(cfg, separators=(",", ":"), sort_keys=True).encode("utf-8")
    cfg_digest = sha256_digest(cfg_bytes)
    (blobs_dir / cfg_digest.split(":", 1)[1]).write_bytes(cfg_bytes)
    manifest = {{
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {{
            "mediaType": "application/vnd.oci.image.config.v1+json",
            "digest": cfg_digest,
            "size": len(cfg_bytes),
        }},
        "layers": [
            {{
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "digest": layer_digest,
                "size": len(layer_bytes),
            }}
        ],
    }}
    manifest_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
    manifest_digest = sha256_digest(manifest_bytes)
    (blobs_dir / manifest_digest.split(":", 1)[1]).write_bytes(manifest_bytes)
    index = {{
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {{
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "digest": manifest_digest,
                "size": len(manifest_bytes),
                "platform": {{"os": os_name, "architecture": arch}},
            }}
        ],
    }}
    (out_dir / "index.json").write_text(json.dumps(index, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    return 0


def cmd_imagetools(argv: list[str]) -> int:
    sub = argv[0]
    rest = argv[1:]
    tags_dir = STATE_DIR / "imagetools"
    tags_dir.mkdir(parents=True, exist_ok=True)
    if sub == "create":
        tag = ""
        sources = []
        i = 0
        while i < len(rest):
            if rest[i] == "--tag":
                tag = rest[i + 1]
                i += 2
            elif rest[i].startswith("--"):
                i += 1
            else:
                sources.append(rest[i])
                i += 1
        descriptors = []
        for src in sources:
            digest = src.rsplit("@", 1)[1]
            descriptors.append(
                {{
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": digest,
                    "size": 123,
                    "platform": {{"os": "linux", "architecture": "amd64"}},
                }}
            )
        index_doc = {{
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": descriptors,
        }}
        key = hashlib.sha256(tag.encode("utf-8")).hexdigest()
        (tags_dir / f"{{key}}.json").write_bytes(
            json.dumps(index_doc, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        return 0
    if sub == "inspect":
        ref = rest[-1]
        key = hashlib.sha256(ref.encode("utf-8")).hexdigest()
        data = (tags_dir / f"{{key}}.json").read_bytes()
        sys.stdout.buffer.write(data)
        return 0
    sys.stderr.write(f"unsupported imagetools subcommand: {{sub}}\\n")
    return 2


def main() -> int:
    args = sys.argv[1:]
    log_call(args)
    if len(args) >= 2 and args[0] == "buildx" and args[1] == "build":
        return cmd_buildx_build(args[2:])
    if len(args) >= 2 and args[0] == "buildx" and args[1] == "imagetools":
        return cmd_imagetools(args[2:])
    if args[0] == "pull":
        return 0
    if len(args) >= 2 and args[0] == "image" and args[1] == "inspect":
        sys.stdout.write(json.dumps([{{"Os": "linux", "Architecture": "amd64"}}]))
        return 0
    if args[0] == "run":
        _ = sys.stdin.read()
        sys.stdout.write(
            json.dumps(
                {{
                    "interpreter": "/usr/bin/python3",
                    "prefix": "/usr",
                    "distributions": PROBE_DISTRIBUTIONS,
                }}
            )
        )
        return 0
    sys.stderr.write(f"unsupported fake docker args: {{args}}\\n")
    return 2


raise SystemExit(main())
"""
    return _write_executable(bin_dir / "docker", script)


def _start_blob_server(blobs: dict[str, bytes]):
    """Start a local loopback HTTP server serving exact foreign-layer blobs."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            payload = blobs.get(self.path)
            if payload is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002, ARG002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _parse_github_output(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if "<<" in line:
            key, marker = line.split("<<", 1)
            body: list[str] = []
            i += 1
            while i < len(lines) and lines[i] != marker:
                body.append(lines[i])
                i += 1
            values[key] = "\n".join(body)
        elif "=" in line:
            key, val = line.split("=", 1)
            values[key] = val
        i += 1
    return values


def _load_pack_build_steps() -> list[dict]:
    doc = yaml.safe_load(PACK_WORKFLOW.read_text(encoding="utf-8"))
    return doc["jobs"]["build"]["steps"]


def _step_by_name(steps: list[dict], name: str) -> tuple[int, dict]:
    for idx, step in enumerate(steps):
        if step.get("name") == name:
            return idx, step
    msg = f"step {name!r} not found in pack.yml build job"
    raise AssertionError(msg)


def _step_by_id(steps: list[dict], step_id: str) -> tuple[int, dict]:
    for idx, step in enumerate(steps):
        if step.get("id") == step_id:
            return idx, step
    msg = f"step id {step_id!r} not found in pack.yml build job"
    raise AssertionError(msg)


def _iter_strings(obj: object):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _iter_strings(value)


def test_pack_workflow_lint_passes() -> None:
    assert lint_mod.main([str(PACK_WORKFLOW)]) == 0


def test_pack_workflow_vendor_wiring_order_and_guards() -> None:
    raw_doc = yaml.safe_load(PACK_WORKFLOW.read_text(encoding="utf-8"))
    for text in _iter_strings(raw_doc):
        assert "&& ''" not in text, f"falsy ternary expression in pack.yml: {text}"

    steps = raw_doc["jobs"]["build"]["steps"]

    root_disk_idx, root_disk_step = _step_by_name(steps, "Maximize Root Space")
    disk_idx, disk_step = _step_by_name(steps, "Maximize Docker Build Space")
    crane_idx, crane_step = _step_by_name(steps, "Install Crane")
    meta_idx, meta_step = _step_by_id(steps, "metadata")
    mat_idx, mat_step = _step_by_id(steps, "materialize")
    pkg_idx, pkg_step = _step_by_id(steps, "package")
    squash_idx, squash_step = _step_by_id(steps, "squash")
    verify_idx, verify_step = _step_by_id(steps, "verify-manifest")
    cleanup_idx, cleanup_step = _step_by_name(steps, "Cleanup Vendor OCI Directories")
    record_idx, record_step = _step_by_name(steps, "Record Package Output")
    upload_idx, _ = _step_by_name(steps, "Upload Package Output")
    collect_idx, _ = _step_by_id(steps, "collect")

    assert (
        root_disk_idx
        < disk_idx
        < crane_idx
        < mat_idx
        < pkg_idx
        < squash_idx
        < verify_idx
    )
    assert meta_idx < pkg_idx
    assert verify_idx < record_idx < upload_idx < collect_idx
    assert verify_idx < cleanup_idx < collect_idx

    # Vendor jobs maximize unified root space (so /var/lib/docker and runner.temp
    # share the full disk and python3 stays intact), mutually exclusive with the
    # LVM-split docker build space step used by non-vendor jobs.
    assert (
        root_disk_step.get("uses")
        == "gpustack/.github/.github/actions/maximize-root-space@main"
    )
    root_disk_if = str(root_disk_step.get("if", ""))
    assert "runner.environment == 'github-hosted'" in root_disk_if
    assert "matrix.preserve_base_layers == true" in root_disk_if
    assert "dry_run == 'false'" in root_disk_if

    disk_if = str(disk_step.get("if", ""))
    assert "runner.environment == 'github-hosted'" in disk_if
    assert "matrix.preserve_base_layers != true" in disk_if
    assert "runner_profile == 'normal'" in disk_if
    assert "dry_run == 'false'" in disk_if

    # Self-hosted runners remove only the exact digest pulled by Collect Dependencies.
    self_hosted_cleanup_idx, self_hosted_cleanup_step = _step_by_name(
        steps,
        "Cleanup Self-Hosted Pulled Image",
    )
    upload_deps_idx, _ = _step_by_name(steps, "Upload Dependencies")
    assert collect_idx < upload_deps_idx < self_hosted_cleanup_idx
    sh_cleanup_if = str(self_hosted_cleanup_step.get("if", ""))
    assert "always()" in sh_cleanup_if
    assert "runner.environment == 'self-hosted'" in sh_cleanup_if
    assert "dry_run == 'false'" in sh_cleanup_if
    assert "${{" not in str(self_hosted_cleanup_step.get("run", ""))

    # Pack defaults to 8x while allowing normal, 4x, 8x, 16x, and 32x profiles.
    runner_profile_input = raw_doc[True]["workflow_dispatch"]["inputs"][
        "runner_profile"
    ]
    assert runner_profile_input["default"] == "8x"
    assert {"normal", "4x", "8x", "16x", "32x"}.issubset(
        set(runner_profile_input["options"]),
    )

    # Pinned local crane composite action is installed only for non-dry-run vendor builds.
    assert crane_step.get("uses") == "./.github/actions/install-crane"
    crane_if = str(crane_step.get("if", ""))
    assert "matrix.preserve_base_layers == true" in crane_if
    assert "dry_run == 'false'" in crane_if

    # Metadata passes preserve_base_layers via env without adding new ${{ }} to run:.
    assert (
        meta_step["env"]["INPUT_PRESERVE_BASE_LAYERS"]
        == "${{ matrix.preserve_base_layers }}"
    )

    # Vendor steps bind dynamic inputs via env: and never interpolate ${{ matrix.* }} into run:.
    for step in (mat_step, squash_step, verify_step, cleanup_step, record_step):
        run_body = str(step.get("run", ""))
        assert "${{" not in run_body, (
            f"unsafe GitHub expression interpolation inside run: of {step.get('name')}"
        )

    assert mat_step["env"]["BASE_IMAGE"] == "${{ matrix.base_image }}"
    assert mat_step["env"]["PLATFORM"] == "${{ matrix.platform }}"
    assert "vendor-base-oci" in mat_step["env"]["OCI_DIR"]
    assert "matrix.preserve_base_layers == true" in str(mat_step.get("if", ""))

    # Package wires materialized build_context and switches push/outputs only for squashed vendors.
    pkg_with = pkg_step["with"]
    build_contexts = str(pkg_with.get("build-contexts", ""))
    assert "steps.metadata.outputs.build_contexts" in build_contexts
    assert "steps.materialize.outputs.build_context" in build_contexts

    push_expr = str(pkg_with.get("push", ""))
    assert "matrix.preserve_base_layers == true" in push_expr
    assert "matrix.squash == true" in push_expr

    outputs_expr = str(pkg_with.get("outputs", ""))
    assert "type=oci,tar=false,dest=" in outputs_expr
    assert "vendor-built-oci" in outputs_expr
    assert "matrix.preserve_base_layers == true" in outputs_expr
    assert "matrix.squash == true" in outputs_expr

    # Squash runs only when dry_run == false && preserve_base_layers == true && squash == true.
    squash_if = str(squash_step.get("if", ""))
    assert "dry_run == 'false'" in squash_if
    assert "matrix.preserve_base_layers == true" in squash_if
    assert "matrix.squash == true" in squash_if

    # Verify manifest runs for all non-dry-run vendor builds before Record Package Output.
    verify_if = str(verify_step.get("if", ""))
    assert "dry_run == 'false'" in verify_if
    assert "matrix.preserve_base_layers == true" in verify_if
    assert verify_step["env"]["SQUASH_DIGEST"] == "${{ steps.squash.outputs.digest }}"
    assert verify_step["env"]["PACKAGE_DIGEST"] == "${{ steps.package.outputs.digest }}"

    # Cleanup runs under always() for non-dry-run vendor builds before Collect Dependencies.
    cleanup_if = str(cleanup_step.get("if", ""))
    assert "always()" in cleanup_if
    assert "dry_run == 'false'" in cleanup_if
    assert "matrix.preserve_base_layers == true" in cleanup_if

    # Record Package Output receives both digests and IS_SQUASHED via env:.
    assert record_step["env"]["SQUASH_DIGEST"] == "${{ steps.squash.outputs.digest }}"
    assert record_step["env"]["PACKAGE_DIGEST"] == "${{ steps.package.outputs.digest }}"
    assert "matrix.squash == true" in str(record_step["env"]["IS_SQUASHED"])


@pytest.mark.parametrize(
    "preserve_base_layers, expect_cache_to",
    [
        ("false", True),
        ("true", False),
    ],
)
def test_metadata_step_cache_to_policy(
    tmp_path: Path,
    preserve_base_layers: str,
    expect_cache_to: bool,
) -> None:
    steps = _load_pack_build_steps()
    _, meta_step = _step_by_id(steps, "metadata")

    pack = tmp_path / "pack"
    (pack / "cuda").mkdir(parents=True)
    shutil.copy(RESOLVE_DOCKERFILE, pack / RESOLVE_DOCKERFILE.name)
    (pack / "cuda" / "Dockerfile.vllm").write_text("FROM scratch\n", encoding="utf-8")

    gh_output = tmp_path / "gh-output.txt"
    script = (
        meta_step["run"]
        .replace("${{ github.workspace }}", str(tmp_path))
        .replace("${{ matrix.backend }}", "cuda")
        .replace("${{ matrix.service }}", "vllm")
    )
    assert "${{" not in script

    env = {
        **os.environ,
        "GITHUB_OUTPUT": str(gh_output),
        "INPUT_NAMESPACE": "gpustack",
        "INPUT_REPOSITORY": "runner",
        "INPUT_CACHE_REPOSITORY": "runner-build-cache",
        "INPUT_POST_OPERATION": "",
        "INPUT_WITH_CACHE": "true",
        "INPUT_PLATFORM_TAG": "cuda13.0-vllm0.18.0-linux-amd64",
        "INPUT_PLATFORM_TAG_CACHE": "cuda13.0-vllm0.18.0-linux-amd64 cuda13.0-vllm0.18-linux-amd64",
        "INPUT_ARGS": "CUDA_VERSION=13.0.0 VLLM_VERSION=0.18.0",
        "INPUT_DOCKERFILE_FLAVOR": "",
        "INPUT_PRESERVE_BASE_LAYERS": preserve_base_layers,
    }
    proc = subprocess.run(
        ["bash", "-c", script],  # noqa: S607
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = _parse_github_output(gh_output)
    if expect_cache_to:
        assert "mode=max" in parsed["cache_to"]
        assert (
            "runner-build-cache:cuda13.0-vllm0.18.0-linux-amd64" in parsed["cache_to"]
        )
    else:
        assert parsed["cache_to"] == ""


def test_pack_vendor_workflow_scripts_execute_and_enforce_gates(
    tmp_path: Path,
) -> None:
    """Execute actual run: scripts from pack.yml against real vendor_image.py and collect_dependencies.py."""
    steps = _load_pack_build_steps()
    _, mat_step = _step_by_id(steps, "materialize")
    _, squash_step = _step_by_id(steps, "squash")
    _, verify_step = _step_by_id(steps, "verify-manifest")
    _, cleanup_step = _step_by_name(steps, "Cleanup Vendor OCI Directories")
    _, record_step = _step_by_name(steps, "Record Package Output")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    registry_dir = tmp_path / "registry"
    pull_src_dir = tmp_path / "upstream-base-oci"
    docker_state_dir = tmp_path / "docker-state"

    layer_bytes, diff_id = _make_gzip_tar_layer({"etc/vendor.conf": b"dtk=26.04\n"})
    _build_oci_layout(
        pull_src_dir,
        layers=[
            {
                "mediaType": "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip",
                "data": layer_bytes,
                "diff_id": diff_id,
                "urls": ["https://vendor.example.com/blobs/base.tar.gz"],
            },
        ],
        config_rt={"Entrypoint": ["/bin/sh"], "Env": ["DTK=26.04"]},
    )
    _make_fake_crane(bin_dir, registry_dir=registry_dir, pull_source_dir=pull_src_dir)
    _make_fake_docker(
        bin_dir,
        state_dir=docker_state_dir,
        probe_distributions={"vllm": "0.18.1+dtk2604"},
    )

    base_oci_dir = tmp_path / "vendor-base-oci"
    built_oci_dir = tmp_path / "vendor-built-oci"
    squash_work_dir = tmp_path / "vendor-squash-work"
    base_image = "harbor.sourcefind.cn:5443/hcu/admin/base/vllm:dtk26.04"
    platform_tag = "dtk26.04-vllm0.18.1-linux-amd64"

    base_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
        "INPUT_NAMESPACE": "gpustack",
        "INPUT_REPOSITORY": "runner",
    }

    # 1. Execute Materialize Vendor Base Image step script.
    mat_out = tmp_path / "mat-out.txt"
    mat_proc = subprocess.run(
        ["bash", "-c", mat_step["run"]],  # noqa: S607
        cwd=REPO_ROOT,
        env={
            **base_env,
            "GITHUB_OUTPUT": str(mat_out),
            "BASE_IMAGE": base_image,
            "PLATFORM": "linux/amd64",
            "OCI_DIR": str(base_oci_dir),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert mat_proc.returncode == 0, mat_proc.stderr
    mat_outputs = _parse_github_output(mat_out)
    assert mat_outputs["build_context"].startswith(
        f"{base_image}=oci-layout://{base_oci_dir.resolve()}@sha256:",
    )

    # Prepare a 2-layer built OCI directory as if Package exported type=oci,tar=false.
    overlay_bytes, overlay_diff = _make_gzip_tar_layer({"usr/local/bin/tini": b"tini"})
    _build_oci_layout(
        built_oci_dir,
        layers=[
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "data": layer_bytes,
                "diff_id": diff_id,
            },
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "data": overlay_bytes,
                "diff_id": overlay_diff,
            },
        ],
        config_rt={
            "Entrypoint": ["tini", "--"],
            "Env": ["PATH=/usr/local/bin:/usr/bin:/bin", "VLLM_USE_MODELSCOPE=False"],
            "StopSignal": "SIGTERM",
        },
    )

    # 2. Execute Squash Vendor Image step script.
    squash_out = tmp_path / "squash-out.txt"
    squash_proc = subprocess.run(
        ["bash", "-c", squash_step["run"]],  # noqa: S607
        cwd=REPO_ROOT,
        env={
            **base_env,
            "GITHUB_OUTPUT": str(squash_out),
            "BASE_OCI_DIR": str(base_oci_dir),
            "SRC_OCI": str(built_oci_dir),
            "PLATFORM": "linux/amd64",
            "TARGET_TAG": f"gpustack/runner:{platform_tag}",
            "WORK_DIR": str(squash_work_dir),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert squash_proc.returncode == 0, squash_proc.stderr
    squash_outputs = _parse_github_output(squash_out)
    post_squash_digest = squash_outputs["digest"]
    assert post_squash_digest.startswith("sha256:")
    # vendor-base-oci should already be freed before squash finishes.
    assert not base_oci_dir.exists()

    # 3a. Execute Verify Vendor Manifest on the squashed 1-layer digest (positive).
    verify_out = tmp_path / "verify-out.txt"
    verify_proc = subprocess.run(
        ["bash", "-c", verify_step["run"]],  # noqa: S607
        cwd=REPO_ROOT,
        env={
            **base_env,
            "GITHUB_OUTPUT": str(verify_out),
            "REPOSITORY": "gpustack/runner",
            "PACKAGE_DIGEST": "",
            "SQUASH_DIGEST": post_squash_digest,
            "IS_SQUASHED": "true",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr
    assert _parse_github_output(verify_out)["verified"] == "true"

    # 3b. Negative gate: squashed job with missing SQUASH_DIGEST must NOT fall back to PACKAGE_DIGEST.
    fallback_proc = subprocess.run(
        ["bash", "-c", verify_step["run"]],  # noqa: S607
        cwd=REPO_ROOT,
        env={
            **base_env,
            "GITHUB_OUTPUT": str(tmp_path / "verify-fallback.txt"),
            "REPOSITORY": "gpustack/runner",
            "PACKAGE_DIGEST": post_squash_digest,
            "SQUASH_DIGEST": "",
            "IS_SQUASHED": "true",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert fallback_proc.returncode != 0

    # 3c. Negative gate: remote manifest with foreign layer is rejected with exit code 6.
    foreign_manifest = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {
            "mediaType": "application/vnd.oci.image.config.v1+json",
            "digest": "sha256:" + "1" * 64,
            "size": 10,
        },
        "layers": [
            {
                "mediaType": "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip",
                "digest": "sha256:" + "2" * 64,
                "size": 20,
                "urls": ["https://vendor.example.com/foreign.tar.gz"],
            },
        ],
    }
    foreign_bytes = json.dumps(foreign_manifest, separators=(",", ":")).encode("utf-8")
    foreign_digest = _sha256_digest(foreign_bytes)
    (registry_dir / "manifests" / foreign_digest.split(":", 1)[1]).write_bytes(
        foreign_bytes,
    )
    bad_verify_proc = subprocess.run(
        ["bash", "-c", verify_step["run"]],  # noqa: S607
        cwd=REPO_ROOT,
        env={
            **base_env,
            "GITHUB_OUTPUT": str(tmp_path / "verify-bad.txt"),
            "REPOSITORY": "gpustack/runner",
            "PACKAGE_DIGEST": "",
            "SQUASH_DIGEST": foreign_digest,
            "IS_SQUASHED": "true",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_verify_proc.returncode == 6

    # 4. Execute Cleanup Vendor OCI Directories step script and confirm all 3 dirs removed.
    base_oci_dir.mkdir(parents=True, exist_ok=True)
    squash_work_dir.mkdir(parents=True, exist_ok=True)
    assert built_oci_dir.exists()
    cleanup_proc = subprocess.run(
        ["bash", "-c", cleanup_step["run"]],  # noqa: S607
        cwd=REPO_ROOT,
        env={
            **base_env,
            "BASE_OCI_DIR": str(base_oci_dir),
            "BUILT_OCI_DIR": str(built_oci_dir),
            "SQUASH_WORK_DIR": str(squash_work_dir),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert cleanup_proc.returncode == 0, cleanup_proc.stderr
    assert not base_oci_dir.exists()
    assert not built_oci_dir.exists()
    assert not squash_work_dir.exists()

    # 5. Execute Record Package Output step script for squashed vs unsquashed and fail-closed empty digest.
    matrix_payload = {
        "repository": "gpustack/runner",
        "build_jobs": [
            {
                "backend": "dtk",
                "service": "vllm",
                "platform": "linux/amd64",
                "platform_tag": platform_tag,
                "tag": "dtk26.04-vllm0.18.1",
            },
        ],
        "manifest_jobs": {"dtk26.04-vllm0.18.1": [platform_tag]},
    }
    mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    context = {
        "invocation": {
            "workflow_run": "9001",
            "source_revision": "c" * 40,
            "matrix_digest": collector_mod.content_digest(matrix_payload),
            "mapping_digest": collector_mod.content_digest(mapping),
        },
        "matrix": matrix_payload,
    }

    pre_squash_digest = "sha256:" + "d" * 64
    rec_proc = subprocess.run(
        ["bash", "-c", record_step["run"]],  # noqa: S607
        cwd=REPO_ROOT,
        env={
            **base_env,
            "INPUT_CONTEXT": json.dumps(context),
            "PACKAGE_DIGEST": pre_squash_digest,
            "SQUASH_DIGEST": post_squash_digest,
            "IS_SQUASHED": "true",
            "BUILD_JOB": platform_tag,
            "BUILD_ATTEMPT": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert rec_proc.returncode == 0, rec_proc.stderr
    build_record = json.loads((tmp_path / "build.json").read_text(encoding="utf-8"))
    assert build_record["build"]["image_digest"] == post_squash_digest

    # Unsquashed path uses PACKAGE_DIGEST.
    rec_unsquashed = subprocess.run(
        ["bash", "-c", record_step["run"]],  # noqa: S607
        cwd=REPO_ROOT,
        env={
            **base_env,
            "INPUT_CONTEXT": json.dumps(context),
            "PACKAGE_DIGEST": pre_squash_digest,
            "SQUASH_DIGEST": "",
            "IS_SQUASHED": "false",
            "BUILD_JOB": platform_tag,
            "BUILD_ATTEMPT": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert rec_unsquashed.returncode == 0, rec_unsquashed.stderr
    build_record_unsquashed = json.loads(
        (tmp_path / "build.json").read_text(encoding="utf-8"),
    )
    assert build_record_unsquashed["build"]["image_digest"] == pre_squash_digest

    # Squashed path with missing SQUASH_DIGEST fails closed without falling back.
    (tmp_path / "build.json").unlink()
    rec_missing = subprocess.run(
        ["bash", "-c", record_step["run"]],  # noqa: S607
        cwd=REPO_ROOT,
        env={
            **base_env,
            "INPUT_CONTEXT": json.dumps(context),
            "PACKAGE_DIGEST": pre_squash_digest,
            "SQUASH_DIGEST": "",
            "IS_SQUASHED": "true",
            "BUILD_JOB": platform_tag,
            "BUILD_ATTEMPT": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert rec_missing.returncode != 0
    assert not (tmp_path / "build.json").exists()


def _create_mock_pack_workspace(tmp_path: Path) -> Path:
    pack = tmp_path / "mock-pack"
    pack.mkdir()
    shutil.copy(RESOLVE_DOCKERFILE, pack / RESOLVE_DOCKERFILE.name)
    for backend, defaults in [
        (
            "dtk",
            'ARG DTK_VERSION="26.04"\nARG VLLM_VERSION="0.18.1"\nARG VLLM_BASE_IMAGE=""\n',
        ),
        (
            "hggc",
            'ARG HGGC_VERSION="2.2.1"\nARG VLLM_VERSION="0.16.0"\nARG VLLM_BASE_IMAGE=""\n',
        ),
        (
            "cuda",
            'ARG CUDA_VERSION="13.0.0"\nARG VLLM_VERSION="0.18.0"\nARG VLLM_BASE_IMAGE="vllm/vllm-openai:v0.18.0"\n',
        ),
    ]:
        (pack / backend).mkdir()
        (pack / backend / "Dockerfile.vllm").write_text(defaults, encoding="utf-8")

    dtk_base_digest = "sha256:" + "a" * 64
    hggc_base_digest = "sha256:" + "b" * 64
    matrix = {
        "rules": [
            {
                "backend": "dtk",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [
                    "DTK_VERSION=26.04",
                    "VLLM_VERSION=0.18.1",
                    f"VLLM_BASE_IMAGE=harbor.sourcefind.cn:5443/hcu/admin/base/vllm:dtk26.04@{dtk_base_digest}",
                ],
            },
            {
                "backend": "hggc",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [
                    "HGGC_VERSION=2.2.1",
                    "VLLM_VERSION=0.16.0",
                    f"VLLM_BASE_IMAGE=egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun/llm-inference:vllm0.16.0-ppu2.2.1@{hggc_base_digest}",
                    "PACK_SQUASH=false",
                ],
            },
            {
                "backend": "cuda",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [
                    "CUDA_VERSION=13.0.0",
                    "VLLM_VERSION=0.18.0",
                ],
            },
        ],
    }
    (pack / "matrix.yaml").write_text(yaml.safe_dump(matrix), encoding="utf-8")
    return pack


def _expand_mock_matrix(pack: Path, tmp_path: Path, backend: str) -> dict:
    gh_out = tmp_path / f"expand-{backend}.txt"
    proc = subprocess.run(
        ["bash", str(EXPAND_MATRIX)],  # noqa: S607
        env={
            **os.environ,
            "INPUT_BACKEND": backend,
            "INPUT_TARGET": "vllm",
            "INPUT_FOR_RELEASE": "true",
            "INPUT_RUNNER_PROFILE": "8x",
            "INPUT_WORKSPACE": str(pack),
            "INPUT_TEMPDIR": str(tmp_path),
            "GITHUB_OUTPUT": str(gh_out),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    parsed = _parse_github_output(gh_out)
    return {
        "build_jobs": json.loads(parsed["build_jobs"]),
        "manifest_jobs": json.loads(parsed["manifest_jobs"]),
    }


def test_end_to_end_vendor_squash_digest_continuity_and_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chain expand_matrix -> freeze -> materialize(HTTP foreign blob) -> squash-oci -> verify-manifest -> record-build -> collect-record -> publish -> catalog -> promote."""
    pack = _create_mock_pack_workspace(tmp_path)

    # Verify matrix policy expansion for vendor default, vendor opt-out, and primary cuda control.
    dtk_expanded = _expand_mock_matrix(pack, tmp_path, "dtk")
    hggc_expanded = _expand_mock_matrix(pack, tmp_path, "hggc")
    cuda_expanded = _expand_mock_matrix(pack, tmp_path, "cuda")

    dtk_job = dtk_expanded["build_jobs"][0]
    assert dtk_job["preserve_base_layers"] is True
    assert dtk_job["squash"] is True
    assert dtk_job["base_image"].startswith(
        "harbor.sourcefind.cn:5443/hcu/admin/base/vllm:dtk26.04@sha256:",
    )
    assert all(not arg.startswith("PACK_") for arg in dtk_job["args"])

    hggc_job = hggc_expanded["build_jobs"][0]
    assert hggc_job["preserve_base_layers"] is True
    assert hggc_job["squash"] is False
    assert all(not arg.startswith("PACK_") for arg in hggc_job["args"])

    cuda_job = cuda_expanded["build_jobs"][0]
    assert cuda_job["preserve_base_layers"] is False
    assert cuda_job["squash"] is False

    # Freeze invocation for the DTK vendor slice.
    matrix_file = tmp_path / "matrix.json"
    matrix_file.write_text(
        json.dumps(
            {
                "repository": "gpustack/runner",
                "build_jobs": dtk_expanded["build_jobs"],
                "manifest_jobs": dtk_expanded["manifest_jobs"],
            },
        ),
        encoding="utf-8",
    )
    context_file = tmp_path / "context.json"
    subprocess.run(
        [
            sys.executable,
            str(COLLECT_DEPS_PATH),
            "freeze",
            "--matrix",
            str(matrix_file),
            "--workflow-run",
            "4242",
            "--source-revision",
            "a" * 40,
            "--mapping",
            str(MAPPING_PATH),
            "--output",
            str(context_file),
        ],
        check=True,
    )

    # Local HTTP server provides a missing foreign layer blob for materialize().
    foreign_bytes, foreign_diff = _make_gzip_tar_layer(
        {"opt/dtk/version.txt": b"26.04\n"},
    )
    server, _ = _start_blob_server({"/blobs/dtk-foreign.tar.gz": foreign_bytes})
    try:
        foreign_url = f"http://127.0.0.1:{server.server_port}/blobs/dtk-foreign.tar.gz"
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        registry_dir = tmp_path / "registry"
        docker_state_dir = tmp_path / "docker-state"
        upstream_oci = tmp_path / "upstream-oci"

        _build_oci_layout(
            upstream_oci,
            layers=[
                {
                    "mediaType": "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip",
                    "data": foreign_bytes,
                    "diff_id": foreign_diff,
                    "urls": [foreign_url],
                    "write_blob": False,
                },
            ],
            config_rt={"Env": ["DTK_HOME=/opt/dtk"]},
        )

        crane_bin = _make_fake_crane(
            bin_dir,
            registry_dir=registry_dir,
            pull_source_dir=upstream_oci,
        )
        docker_bin = _make_fake_docker(
            bin_dir,
            state_dir=docker_state_dir,
            probe_distributions={
                "vllm": "0.18.1+das.opt1.dtk2604",
                "torch": "2.6.0+dtk2604",
            },
        )

        materialized_dir = tmp_path / "vendor-base-oci"
        mat_res = vendor_mod.materialize(
            image=dtk_job["base_image"],
            platform=dtk_job["platform"],
            oci_dir=materialized_dir,
            crane_bin=str(crane_bin),
            url_policy=vendor_mod.UrlPolicy(allow_loopback_http=True),
        )
        assert mat_res["fetched_foreign_blobs"] == 1
        assert mat_res["rewritten_layers"] == 1
        assert mat_res["build_context"].startswith(
            f"{dtk_job['base_image']}=oci-layout://{materialized_dir.resolve()}@sha256:",
        )
    finally:
        server.shutdown()
        server.server_close()

    # Build a 2-layer vendor-built-oci and squash + push via real CLI.
    built_oci = tmp_path / "vendor-built-oci"
    overlay_bytes, overlay_diff = _make_gzip_tar_layer({"usr/local/bin/tini": b"tini"})
    _build_oci_layout(
        built_oci,
        layers=[
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "data": foreign_bytes,
                "diff_id": foreign_diff,
            },
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "data": overlay_bytes,
                "diff_id": overlay_diff,
            },
        ],
        config_rt={
            "Entrypoint": ["tini", "--"],
            "Env": ["DTK_HOME=/opt/dtk", 'QUOTED=a="$B"'],
            "StopSignal": "SIGTERM",
        },
    )

    squash_gh_out = tmp_path / "squash-gh-out.txt"
    squash_proc = subprocess.run(
        [
            sys.executable,
            str(VENDOR_IMAGE_PATH),
            "squash-oci",
            "--src-oci",
            str(built_oci),
            "--platform",
            dtk_job["platform"],
            "--tag",
            f"gpustack/runner:{dtk_job['platform_tag']}",
            "--work-dir",
            str(tmp_path / "squash-work"),
            "--docker-bin",
            str(docker_bin),
            "--crane-bin",
            str(crane_bin),
            "--github-output",
            str(squash_gh_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert squash_proc.returncode == 0, squash_proc.stderr
    post_squash_digest = _parse_github_output(squash_gh_out)["digest"]
    assert post_squash_digest.startswith("sha256:")

    # Verify manifest gate passes on clean squashed manifest.
    verify_proc = subprocess.run(
        [
            sys.executable,
            str(VENDOR_IMAGE_PATH),
            "verify-manifest",
            "--image",
            f"gpustack/runner@{post_squash_digest}",
            "--expected-layers",
            "1",
            "--crane-bin",
            str(crane_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr

    # Record build with exact post-squash digest.
    artifacts_dir = tmp_path / "artifacts"
    build_dir = artifacts_dir / f"builds-{dtk_job['platform_tag']}"
    deps_dir = artifacts_dir / f"dependencies-{dtk_job['platform_tag']}"
    build_dir.mkdir(parents=True)
    deps_dir.mkdir(parents=True)
    build_file = build_dir / "build.json"
    receipt_file = deps_dir / "receipt.json"

    subprocess.run(
        [
            sys.executable,
            str(COLLECT_DEPS_PATH),
            "record-build",
            "--context",
            str(context_file),
            "--mapping",
            str(MAPPING_PATH),
            "--job",
            dtk_job["platform_tag"],
            "--attempt",
            "1",
            "--digest",
            post_squash_digest,
            "--output",
            str(build_file),
        ],
        check=True,
    )

    # Collect dependencies from exact post-squash digest via fake docker on PATH.
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setattr(collector_mod.host_platform, "system", lambda: "Linux")
    monkeypatch.setattr(collector_mod.host_platform, "machine", lambda: "x86_64")
    receipt = collector_mod.publication_command(
        SimpleNamespace(
            command="collect-record",
            context=context_file,
            mapping=MAPPING_PATH,
            build=build_file,
            timeout=60.0,
        ),
    )
    assert receipt["status"] == "succeeded", receipt
    assert receipt["build"]["image_digest"] == post_squash_digest
    collector_mod.write_json(receipt_file, receipt)

    # Confirm fake docker pulled and ran the exact post-squash digest.
    docker_calls = [
        json.loads(line)
        for line in (docker_state_dir / "docker-calls.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [
        "pull",
        "--platform",
        "linux/amd64",
        f"gpustack/runner@{post_squash_digest}",
    ] in docker_calls

    # Publish manifest index and run catalog validation.
    manifests_file = tmp_path / "manifests.json"
    deps_out_file = tmp_path / "dependencies.json"
    subprocess.run(
        [
            sys.executable,
            str(COLLECT_DEPS_PATH),
            "publish",
            "--context",
            str(context_file),
            "--mapping",
            str(MAPPING_PATH),
            "--artifacts",
            str(artifacts_dir),
            "--output",
            str(manifests_file),
        ],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(COLLECT_DEPS_PATH),
            "catalog",
            "--context",
            str(context_file),
            "--mapping",
            str(MAPPING_PATH),
            "--artifacts",
            str(artifacts_dir),
            "--manifests",
            str(manifests_file),
            "--output",
            str(deps_out_file),
        ],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        check=True,
    )
    catalog_deps = json.loads(deps_out_file.read_text(encoding="utf-8"))
    assert catalog_deps[dtk_job["platform_tag"]]["vllm"] == "0.18.1+das.opt1.dtk2604"

    # Promote prepared DTK support row -> published.
    support_in = tmp_path / "support-records.md"
    support_out = tmp_path / "support-records-promoted.md"
    support_in.write_text(
        "# Support Records\n\n"
        "<!-- runner-support-records:start -->\n"
        "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| dtk | 26.04 | vllm | - | 0.18.1 | - | linux/amd64 | prepared |\n"
        "<!-- runner-support-records:end -->\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            str(PROMOTE_SUPPORT_PATH),
            "promote",
            "--support",
            str(support_in),
            "--context",
            str(context_file),
            "--dependencies",
            str(deps_out_file),
            "--output",
            str(support_out),
        ],
        check=True,
    )
    promoted_text = support_out.read_text(encoding="utf-8")
    assert (
        "| dtk | 26.04 | vllm | - | 0.18.1 | - | linux/amd64 | published |"
        in promoted_text
    )


def test_end_to_end_vendor_unsquashed_opt_out_digest_continuity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PACK_SQUASH=false vendor jobs skip squash, verify multi-layer manifests without --expected-layers, and promote."""
    pack = _create_mock_pack_workspace(tmp_path)
    hggc_expanded = _expand_mock_matrix(pack, tmp_path, "hggc")
    hggc_job = hggc_expanded["build_jobs"][0]
    assert hggc_job["preserve_base_layers"] is True
    assert hggc_job["squash"] is False

    matrix_file = tmp_path / "matrix.json"
    matrix_file.write_text(
        json.dumps(
            {
                "repository": "gpustack/runner",
                "build_jobs": hggc_expanded["build_jobs"],
                "manifest_jobs": hggc_expanded["manifest_jobs"],
            },
        ),
        encoding="utf-8",
    )
    context_file = tmp_path / "context.json"
    subprocess.run(
        [
            sys.executable,
            str(COLLECT_DEPS_PATH),
            "freeze",
            "--matrix",
            str(matrix_file),
            "--workflow-run",
            "4243",
            "--source-revision",
            "b" * 40,
            "--mapping",
            str(MAPPING_PATH),
            "--output",
            str(context_file),
        ],
        check=True,
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    registry_dir = tmp_path / "registry"
    docker_state_dir = tmp_path / "docker-state"
    crane_bin = _make_fake_crane(
        bin_dir,
        registry_dir=registry_dir,
        pull_source_dir=tmp_path / "unused",
    )
    _make_fake_docker(
        bin_dir,
        state_dir=docker_state_dir,
        probe_distributions={"vllm": "0.16.0+v0.1.0.ppu2.2.1"},
    )

    # Simulate a directly pushed 2-layer clean manifest (no foreign mediaType, no urls).
    two_layer_manifest = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {
            "mediaType": "application/vnd.oci.image.config.v1+json",
            "digest": "sha256:" + "3" * 64,
            "size": 100,
        },
        "layers": [
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "digest": "sha256:" + "4" * 64,
                "size": 200,
            },
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "digest": "sha256:" + "5" * 64,
                "size": 300,
            },
        ],
    }
    manifest_bytes = json.dumps(two_layer_manifest, separators=(",", ":")).encode(
        "utf-8",
    )
    direct_digest = _sha256_digest(manifest_bytes)
    manifests_dir = registry_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / direct_digest.split(":", 1)[1]).write_bytes(manifest_bytes)

    # Omitting --expected-layers accepts the clean 2-layer manifest; --expected-layers 1 rejects it.
    verify_ok = subprocess.run(
        [
            sys.executable,
            str(VENDOR_IMAGE_PATH),
            "verify-manifest",
            "--image",
            f"gpustack/runner@{direct_digest}",
            "--crane-bin",
            str(crane_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_ok.returncode == 0, verify_ok.stderr

    verify_strict_fail = subprocess.run(
        [
            sys.executable,
            str(VENDOR_IMAGE_PATH),
            "verify-manifest",
            "--image",
            f"gpustack/runner@{direct_digest}",
            "--expected-layers",
            "1",
            "--crane-bin",
            str(crane_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_strict_fail.returncode == 6

    artifacts_dir = tmp_path / "artifacts"
    build_dir = artifacts_dir / f"builds-{hggc_job['platform_tag']}"
    deps_dir = artifacts_dir / f"dependencies-{hggc_job['platform_tag']}"
    build_dir.mkdir(parents=True)
    deps_dir.mkdir(parents=True)
    build_file = build_dir / "build.json"
    receipt_file = deps_dir / "receipt.json"

    subprocess.run(
        [
            sys.executable,
            str(COLLECT_DEPS_PATH),
            "record-build",
            "--context",
            str(context_file),
            "--mapping",
            str(MAPPING_PATH),
            "--job",
            hggc_job["platform_tag"],
            "--attempt",
            "1",
            "--digest",
            direct_digest,
            "--output",
            str(build_file),
        ],
        check=True,
    )

    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setattr(collector_mod.host_platform, "system", lambda: "Linux")
    monkeypatch.setattr(collector_mod.host_platform, "machine", lambda: "x86_64")
    receipt = collector_mod.publication_command(
        SimpleNamespace(
            command="collect-record",
            context=context_file,
            mapping=MAPPING_PATH,
            build=build_file,
            timeout=60.0,
        ),
    )
    assert receipt["status"] == "succeeded", receipt
    assert receipt["build"]["image_digest"] == direct_digest
    collector_mod.write_json(receipt_file, receipt)

    manifests_file = tmp_path / "manifests.json"
    deps_out_file = tmp_path / "dependencies.json"
    subprocess.run(
        [
            sys.executable,
            str(COLLECT_DEPS_PATH),
            "publish",
            "--context",
            str(context_file),
            "--mapping",
            str(MAPPING_PATH),
            "--artifacts",
            str(artifacts_dir),
            "--output",
            str(manifests_file),
        ],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(COLLECT_DEPS_PATH),
            "catalog",
            "--context",
            str(context_file),
            "--mapping",
            str(MAPPING_PATH),
            "--artifacts",
            str(artifacts_dir),
            "--manifests",
            str(manifests_file),
            "--output",
            str(deps_out_file),
        ],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        check=True,
    )

    support_in = tmp_path / "support-records.md"
    support_out = tmp_path / "support-records-promoted.md"
    support_in.write_text(
        "# Support Records\n\n"
        "<!-- runner-support-records:start -->\n"
        "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| hggc | 2.2 | vllm | - | 0.16.0 | - | linux/amd64 | prepared |\n"
        "<!-- runner-support-records:end -->\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            str(PROMOTE_SUPPORT_PATH),
            "promote",
            "--support",
            str(support_in),
            "--context",
            str(context_file),
            "--dependencies",
            str(deps_out_file),
            "--output",
            str(support_out),
        ],
        check=True,
    )
    promoted_text = support_out.read_text(encoding="utf-8")
    assert (
        "| hggc | 2.2 | vllm | - | 0.16.0 | - | linux/amd64 | published |"
        in promoted_text
    )
