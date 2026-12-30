"""Offline unit and integration tests for Loopwright Auto Sync Unsure & vendor_verify MCP."""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from typing_extensions import Self

# Subprocess calls invoke sys.executable or trusted repo scripts with fixed args.
# ruff: noqa: S603

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKPACK_PATH = REPO_ROOT / ".auto-sync-unsure" / "taskpack.yaml"
DIGESTS_LOCK_PATH = REPO_ROOT / ".auto-sync-unsure" / "digests.lock.json"
VALIDATOR_PY_PATH = (
    REPO_ROOT / ".auto-sync-unsure" / "checks" / "validate_unsure_candidate.py"
)
VALIDATOR_SH_PATH = (
    REPO_ROOT / ".auto-sync-unsure" / "checks" / "validate_unsure_candidate.sh"
)
MCP_SCRIPT_PATH = REPO_ROOT / "pack" / "unsure_mcp.py"
SYNC_MODULE_PATH = REPO_ROOT / "pack" / "sync_unsure.py"
LINT_WORKFLOWS_PATH = REPO_ROOT / ".auto-sync" / "checks" / "lint_workflows.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev
    return module


def _compute_lock_entry_sha256(root: Path, rel_path: str, kind: str) -> str:
    target = root / rel_path
    if kind == "file":
        return hashlib.sha256(target.read_bytes()).hexdigest()
    assert kind == "directory"
    files: list[tuple[str, int, str]] = []
    for item in sorted(target.rglob("*")):
        if item.name in {"__pycache__", ".DS_Store"} or "__pycache__" in item.parts:
            continue
        if item.is_file():
            data = item.read_bytes()
            files.append(
                (
                    item.relative_to(target).as_posix(),
                    len(data),
                    hashlib.sha256(data).hexdigest(),
                ),
            )
    files.sort(key=lambda entry: entry[0])
    tree_hash = hashlib.sha256(b"loopwright.dev/digests/tree/v1\n")
    for rel_child, byte_len, digest_hex in files:
        tree_hash.update(f"{rel_child}\0{byte_len}\0{digest_hex}\n".encode())
    return tree_hash.hexdigest()


class _FakeHttpServer:
    def __init__(self, routes: dict[str, tuple[int, dict[str, str], bytes]]) -> None:
        self.routes = routes
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""

    def __enter__(self) -> Self:
        routes = self.routes

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                status, headers, body = routes.get(
                    self.path,
                    (404, {"Content-Type": "text/plain"}, b"not found"),
                )
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: object) -> None:
                _ = (fmt, args)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def _make_wheel_bytes(
    *,
    dist_name: str,
    version: str,
    requires_dist: list[str] | None = None,
    requires_python: str = ">=3.12",
) -> bytes:
    dist_norm = dist_name.replace("-", "_")
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {dist_name}",
        f"Version: {version}",
        f"Requires-Python: {requires_python}",
    ]
    for req in requires_dist or []:
        lines.append(f"Requires-Dist: {req}")
    meta = ("\n".join(lines) + "\n").encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{dist_norm}-{version}.dist-info/METADATA", meta)
        zf.writestr(f"{dist_norm}-{version}.dist-info/WHEEL", b"Wheel-Version: 1.0\n")
    return buf.getvalue()


def _write_fake_crane(directory: Path, images: dict[str, dict[str, Any]]) -> Path:
    state_file = directory / "crane_state.json"
    state_file.write_text(json.dumps(images), encoding="utf-8")
    script = directory / "crane"
    script.write_text(
        f"""#!{sys.executable}
import json, os, pathlib, sys

state = json.loads(pathlib.Path({str(state_file)!r}).read_text(encoding="utf-8"))
dcfg = os.environ.get("DOCKER_CONFIG", "")
if not dcfg or json.loads((pathlib.Path(dcfg) / "config.json").read_text()) != {{"auths": {{}}}}:
    sys.stderr.write("crane must run with empty isolated DOCKER_CONFIG\\n")
    sys.exit(99)
if "DOCKER_AUTH_CONFIG" in os.environ:
    sys.stderr.write("DOCKER_AUTH_CONFIG must be unset\\n")
    sys.exit(99)

args = sys.argv[1:]
subcmd = args[0]
ref = args[-1]
base = ref.split("@", 1)[0]
entry = state.get(ref) or state.get(base)
if entry is None:
    sys.stderr.write(f"MANIFEST_UNKNOWN: {{ref}}\\n")
    sys.exit(1)
if subcmd == "digest":
    print(entry["digest"])
elif subcmd == "manifest":
    print(json.dumps(entry["manifest"]))
elif subcmd == "config":
    print(json.dumps(entry["config"]))
else:
    sys.exit(2)
""",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _copy_minimal_repo(tmp_path: Path) -> tuple[Path, Path]:
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    for dst in (base, cand):
        shutil.copytree(REPO_ROOT / ".auto-sync-unsure", dst / ".auto-sync-unsure")
        shutil.copytree(REPO_ROOT / "pack", dst / "pack")
        shutil.copytree(REPO_ROOT / "docs", dst / "docs")
        (dst / "gpustack_runner").mkdir(parents=True)
        shutil.copy2(
            REPO_ROOT / "gpustack_runner" / "runner.py.json",
            dst / "gpustack_runner" / "runner.py.json",
        )
    return base, cand


def test_taskpack_manifest_digests_and_env_disjointness() -> None:
    tp = yaml.safe_load(TASKPACK_PATH.read_text(encoding="utf-8"))
    assert tp["apiVersion"] == "loopwright.dev/v1alpha1"
    assert tp["kind"] == "Taskpack"
    assert tp["metadata"]["name"] == "auto-sync-unsure"

    spec = tp["spec"]
    assert spec["execution"]["mode"] == "strict"
    assert spec["execution"]["digests"]["pinDigests"] is True
    assert spec["sandbox"]["networkMode"] == "none"
    assert "linux-bwrap" in spec["sandbox"]["preferredBackends"]
    assert spec["web"]["fetch"]["enabled"] is True
    assert {
        "help.aliyun.com",
        "docs.mthreads.com",
        "pkg.flytiger-eco.com",
        "raw.githubusercontent.com",
    }.issubset(set(spec["web"]["fetch"]["allowedDomains"]))

    assert spec["publication"]["headBranchPrefix"] == "auto-sync-unsure/"
    assert spec["baselineAlignment"]["policy"] == "extract-context"
    assert spec["triggers"]["commentPrefixes"] == ["/auto-sync-unsure"]

    # Ensure zero env-binding collision between mcp.servers[].envFrom and localChecks[].env.
    mcp_envs: set[str] = set()
    for srv in spec["mcp"]["servers"]:
        for src_env in (srv.get("envFrom") or {}).values():
            mcp_envs.add(str(src_env))
    check_envs: set[str] = set()
    for chk in spec["verification"]["localChecks"]:
        if chk["implementation"] == "command.v1":
            check_envs.update(str(e) for e in (chk["parameters"].get("env") or []))
    assert not (mcp_envs & check_envs), (
        f"env conflict between MCP envFrom and command.v1 env: {mcp_envs & check_envs}"
    )

    # Verify exact Loopwright v1 digest lockfile parity.
    lock_data = json.loads(DIGESTS_LOCK_PATH.read_text(encoding="utf-8"))
    assert lock_data["version"] == 1
    assert lock_data["taskpack"] == "auto-sync-unsure"
    pinned = {e["path"] for e in lock_data["entries"]}
    assert {".auto-sync-unsure/checks", ".auto-sync-unsure/instructions.md"} == pinned
    for entry in lock_data["entries"]:
        actual = _compute_lock_entry_sha256(REPO_ROOT, entry["path"], entry["kind"])
        assert actual == entry["sha256"], f"stale digest for {entry['path']}"

    # Cross-taskpack protection: auto-gate protects .auto-sync-unsure/**.
    ag_tp = yaml.safe_load(
        (REPO_ROOT / ".auto-gate" / "taskpack.yaml").read_text(encoding="utf-8"),
    )
    assert ".auto-sync-unsure/**" in ag_tp["spec"]["scope"]["protected"]

    # linux-bwrap rejects dynamic protected globs (any *, ?, [ outside trailing /**)
    # whose static prefix overlaps a writable directory.
    for tp_doc in (tp, ag_tp):
        for pat in tp_doc["spec"]["scope"]["protected"]:
            trimmed = pat.removesuffix("/**")
            assert not any(ch in trimmed for ch in ("*", "?", "[")), (
                f"dynamic protected glob unsupported by linux-bwrap: {pat}"
            )

    # Workflow contract: bubblewrap must run during dry-run (web.fetch checks bwrap)
    # and host verification receipts must live under /usr (ro-bound into bwrap).
    wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "auto-sync-unsure.yml").read_text(
            encoding="utf-8",
        ),
    )
    steps = {step["name"]: step for step in wf["jobs"]["sync"]["steps"]}
    assert "if" not in steps["Setup bubblewrap and validator dependencies"]
    lw_env = steps["Run Loopwright Auto Sync Unsure"]["env"]
    assert lw_env["UNSURE_MCP_EVIDENCE_DIR"] == lw_env["UNSURE_CHECK_EVIDENCE_DIR"]
    assert lw_env["UNSURE_CHECK_EVIDENCE_DIR"].startswith("/usr/")


def test_unsure_mcp_stdio_protocol_and_host_receipts(tmp_path: Path) -> None:
    sglang_digest = "sha256:" + "a" * 64
    sglang_ref = "registry.mthreads.com/mcconline/sglang:v0.5.16-amd64-ph1-musa4.3.8"
    crane_bin = _write_fake_crane(
        tmp_path,
        {
            sglang_ref: {
                "digest": sglang_digest,
                "manifest": {
                    "schemaVersion": 2,
                    "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                    "layers": [
                        {
                            "mediaType": "application/vnd.docker.image.rootfs.diff.tar.gzip",
                            "size": 100,
                            "digest": "sha256:" + "b" * 64,
                        },
                    ],
                },
                "config": {
                    "os": "linux",
                    "architecture": "amd64",
                    "config": {
                        "Env": ["MUSA_VERSION=4.3.8", "PYTHON_VERSION=3.10"],
                        "Labels": {},
                    },
                },
            },
        },
    )
    evidence_dir = tmp_path / "evidence"
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "inspect_oci_image",
                "arguments": {
                    "backend": "musa",
                    "service": "sglang",
                    "image_ref": sglang_ref,
                },
            },
        },
        # Negative: -vanilla must be rejected and NOT write a receipt.
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "inspect_oci_image",
                "arguments": {
                    "backend": "musa",
                    "service": "sglang",
                    "image_ref": "gpustack/runner:musa4.3-sglang0.5.16-vanilla",
                },
            },
        },
        {"jsonrpc": "2.0", "id": 7, "method": "unknown/method"},
    ]
    stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(MCP_SCRIPT_PATH),
            "--sources",
            str(REPO_ROOT / "pack" / "unsure_sources.yaml"),
            "--crane-bin",
            str(crane_bin),
            "--evidence-dir",
            str(evidence_dir),
        ],
        input=stdin_payload,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_id = {resp["id"]: resp for resp in responses}

    assert by_id[1]["result"]["serverInfo"]["name"] == "gpustack-unsure-mcp"
    assert by_id[2]["result"] == {}
    tool_names = [t["name"] for t in by_id[3]["result"]["tools"]]
    assert tool_names == [
        "probe_vendor_sources",
        "inspect_oci_image",
        "verify_flytiger_overlay",
    ]

    ok_payload = json.loads(by_id[4]["result"]["content"][0]["text"])
    assert ok_payload["status"] == "ok"
    assert ok_payload["pinned_image_ref"] == f"{sglang_ref}@{sglang_digest}"
    assert ok_payload["runtime_major_minor"] == "4.3"
    assert ok_payload["original_backend_version"] == "4.3.8"

    vanilla_payload = json.loads(by_id[5]["result"]["content"][0]["text"])
    assert vanilla_payload["status"] == "blocked"
    assert vanilla_payload["reason_code"] == "vanilla_tag_forbidden"

    assert by_id[7]["error"]["code"] == -32601

    # Only the passing inspect_oci_image call wrote a host receipt.
    receipt_lines = (
        (evidence_dir / "verified.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(receipt_lines) == 1
    receipt = json.loads(receipt_lines[0])
    assert receipt["kind"] == "oci_image"
    assert receipt["pinned_image_ref"] == f"{sglang_ref}@{sglang_digest}"
    assert "layer_audit" not in receipt  # keep JSONL receipt lean
    assert "layer_audit" in ok_payload
    assert ok_payload["layer_audit"]["compressed_size_bytes"] == 100


def test_unsure_mcp_inspect_oci_image_layer_audit_and_secret_scrubbing(
    tmp_path: Path,
) -> None:
    dtk_digest = "sha256:" + "d" * 64
    dtk_ref = "harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.28.1-ubuntu22.04-dtk2610-py3.12"
    large_layer_bytes = 6 * 1024**3
    crane_bin = _write_fake_crane(
        tmp_path,
        {
            dtk_ref: {
                "digest": dtk_digest,
                "manifest": {
                    "schemaVersion": 2,
                    "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                    "layers": [
                        {
                            "mediaType": "application/vnd.docker.image.rootfs.diff.tar.gzip",
                            "size": large_layer_bytes,
                            "digest": "sha256:" + "1" * 64,
                        },
                        {
                            "mediaType": "application/vnd.docker.image.rootfs.diff.tar.gzip",
                            "size": large_layer_bytes,
                            "digest": "sha256:" + "2" * 64,
                        },
                    ],
                },
                "config": {
                    "os": "linux",
                    "architecture": "amd64",
                    "config": {
                        "Entrypoint": ["/usr/local/bin/hcu_image_info"],
                        "Cmd": ["/bin/bash"],
                        "WorkingDir": "/workspace",
                        "Env": [
                            "DTK_VERSION=26.10",
                            "PYTHON_VERSION=3.12",
                            "VLLM_USE_V1=1",
                            "PATH=/usr/local/bin:/usr/bin:/bin",
                            "VIRTUAL_ENV=/root/.virtualenvs/sglang-default",
                            "PIP_INDEX_URL=https://user:supersecret@mirror.internal/simple?token=abc123",
                            "MY_API_TOKEN=ghp_1234567890abcdef1234567890",
                        ],
                        "Labels": {
                            "org.opencontainers.image.title": "vllm-dtk",
                            "BUILD_SECRET": "top-secret-label",
                        },
                    },
                    "history": [
                        {
                            "created_by": "RUN pip install https://build:pass123@pkg.internal/vllm-0.28.1+dtk2610-cp312.whl vllm_omni-0.29.0rc1+dtk2610-py3-none-any.whl",
                        },
                        {
                            "created_by": "RUN pip install lmcache==0.5.6+dtk2610 nixl==1.3.0+dtk2610 numpy==2.1.0 --token secret_cli_tok && rm -f /etc/pip.conf",
                        },
                        {
                            "created_by": "RUN curl -H 'Authorization: Bearer mybearer99999999' https://api.internal/info?api_key=leakme",
                        },
                    ],
                },
            },
        },
    )
    evidence_dir = tmp_path / "evidence"
    req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "inspect_oci_image",
            "arguments": {
                "backend": "dtk",
                "service": "vllm",
                "image_ref": dtk_ref,
            },
        },
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(MCP_SCRIPT_PATH),
            "--sources",
            str(REPO_ROOT / "pack" / "unsure_sources.yaml"),
            "--crane-bin",
            str(crane_bin),
            "--evidence-dir",
            str(evidence_dir),
        ],
        input=json.dumps(req) + "\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    resp = json.loads(proc.stdout.strip())
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["status"] == "ok"
    audit = payload["layer_audit"]
    expected_gib = 12.0
    assert audit["compressed_size_gib"] == expected_gib
    assert audit["entrypoint"] == ["/usr/local/bin/hcu_image_info"]
    assert audit["working_dir"] == "/workspace"

    signals = audit["detected_base_signals"]
    assert signals["has_tini"] is False
    assert signals["has_vllm_omni"] is True
    assert signals["has_lmcache"] is True
    assert signals["has_nixl"] is True
    assert signals["has_pip_conf_mention"] is True
    assert signals["vllm_use_v1_env"] == "1"
    assert signals["venv_not_on_path"] is True

    hints = set(audit["bundled_package_hints"])
    assert "vllm==0.28.1+dtk2610" in hints
    assert "vllm-omni==0.29.0rc1+dtk2610" in hints
    assert "lmcache==0.5.6+dtk2610" in hints
    assert "nixl==1.3.0+dtk2610" in hints
    assert "numpy==2.1.0" in hints

    warnings = set(audit["audit_warnings"])
    assert "custom_base_entrypoint:/usr/local/bin/hcu_image_info" in warnings
    assert "base_missing_tini" in warnings
    assert "large_base_image:2_layers_12.0GiB" in warnings
    assert "base_mentions_vllm_omni" in warnings
    assert "base_mentions_lmcache" in warnings
    assert "base_mentions_nixl" in warnings
    assert "base_mentions_pip_conf_or_index" in warnings
    assert "base_sets_VLLM_USE_V1=1" in warnings
    assert "venv_not_on_path:/root/.virtualenvs/sglang-default" in warnings
    # Only 2 layers and 0 foreign/url layers -> lean base recommends no_squash.
    assert audit["squash_recommendation"] == "no_squash"
    assert "recommend_no_squash_lean_base:2_layers" in warnings

    # Secret keys and embedded credentials/tokens must never leak into audit output.
    serialized_audit = json.dumps(audit)
    assert "MY_API_TOKEN" not in audit["relevant_env"]
    for secret in (
        "supersecret",
        "abc123",
        "ghp_1234567890abcdef1234567890",
        "pass123",
        "secret_cli_tok",
        "mybearer99999999",
        "leakme",
        "top-secret-label",
    ):
        assert secret not in serialized_audit, (
            f"secret leaked into layer_audit: {secret}"
        )


@pytest.mark.parametrize(
    "layer_count,size_gib,foreign,url,expected_rec,expected_warn",
    [
        (8, 5.0, 0, 0, "no_squash", "recommend_no_squash_lean_base:8_layers"),
        (8, 5.0, 1, 0, "squash", None),
        (24, 5.0, 0, 0, "squash", None),
        (35, 16.0, 1, 0, "no_squash", "recommend_no_squash_oversized:16.0GiB"),
    ],
)
def test_layer_audit_squash_recommendation_thresholds(
    layer_count: int,
    size_gib: float,
    foreign: int,
    url: int,
    expected_rec: str,
    expected_warn: str | None,
) -> None:
    sync_mod = _load_module("sync_unsure_squash_rec_test", SYNC_MODULE_PATH)
    total_bytes = int(size_gib * (1024**3))
    crane_res = sync_mod.CraneResult(
        image_ref="registry.mthreads.com/mcconline/sglang:v0.5.16-amd64-ph1-musa4.3.8",
        pinned_image_ref="registry.mthreads.com/mcconline/sglang:v0.5.16-amd64-ph1-musa4.3.8@sha256:"
        + "a" * 64,
        digest="sha256:" + "a" * 64,
        platform="linux/amd64",
        os="linux",
        architecture="amd64",
        env_map={},
        labels_map={},
        layer_count=layer_count,
        foreign_layer_count=foreign,
        url_layer_count=url,
        compressed_size_bytes=total_bytes,
        layer_sizes=(total_bytes,),
    )
    audit = sync_mod.build_layer_audit(crane_res)
    assert audit["squash_recommendation"] == expected_rec
    if expected_warn is not None:
        assert expected_warn in audit["audit_warnings"]
    else:
        assert not any(
            w.startswith("recommend_no_squash_") for w in audit["audit_warnings"]
        )


def test_unsure_mcp_flytiger_overlay_and_receipt(tmp_path: Path) -> None:
    mcp_mod = _load_module("unsure_mcp_flytiger_test", MCP_SCRIPT_PATH)
    sync_mod = mcp_mod.SYNC

    omni_whl = _make_wheel_bytes(
        dist_name="vllm-omni",
        version="0.35.0+v0.1.0.ppu2.2.2",
        requires_dist=["cache-dit==1.2.0"],
    )
    cd_whl = _make_wheel_bytes(
        dist_name="cache-dit",
        version="1.2.0+v0.1.0.ppu2.2.2",
    )
    omni_sha = hashlib.sha256(omni_whl).hexdigest()
    cd_sha = hashlib.sha256(cd_whl).hexdigest()

    routes = {
        "/simple/vllm-omni/": (
            200,
            {"Content-Type": "text/html"},
            (
                f'<a href="/pkgs/vllm_omni-0.35.0+v0.1.0.ppu2.2.2-py3-none-any.whl#sha256={omni_sha}">'
                "vllm_omni-0.35.0+v0.1.0.ppu2.2.2-py3-none-any.whl</a>"
            ).encode(),
        ),
        "/simple/cache-dit/": (
            200,
            {"Content-Type": "text/html"},
            (
                f'<a href="/pkgs/cache_dit-1.2.0+v0.1.0.ppu2.2.2-py3-none-any.whl#sha256={cd_sha}">'
                "cache_dit-1.2.0+v0.1.0.ppu2.2.2-py3-none-any.whl</a>"
            ).encode(),
        ),
        "/pkgs/vllm_omni-0.35.0+v0.1.0.ppu2.2.2-py3-none-any.whl": (
            200,
            {"Content-Type": "application/octet-stream"},
            omni_whl,
        ),
        "/pkgs/cache_dit-1.2.0+v0.1.0.ppu2.2.2-py3-none-any.whl": (
            200,
            {"Content-Type": "application/octet-stream"},
            cd_whl,
        ),
    }

    with _FakeHttpServer(routes) as srv:
        raw_sources = yaml.safe_load(
            (REPO_ROOT / "pack" / "unsure_sources.yaml").read_text(encoding="utf-8"),
        )
        for item in raw_sources["sources"]:
            if item["backend"] == "hggc":
                ov = item["service_policies"]["vllm"]["overlay_verifier"]
                ov["simple_index_url"] = f"{srv.base_url}/simple/"
                ov["generic_base_url"] = f"{srv.base_url}/generic/"
        sources_file = tmp_path / "sources.yaml"
        sources_file.write_text(yaml.safe_dump(raw_sources), encoding="utf-8")

        evidence_dir = tmp_path / "evidence"
        server = mcp_mod.UnsureMcpServer(
            sources_path=sources_file,
            evidence_dir=evidence_dir,
            url_policy=sync_mod.UrlPolicy(allow_loopback_http=True),
        )
        resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "verify_flytiger_overlay",
                    "arguments": {
                        "engine_version": "0.35.0",
                        "ppu_sdk": "2.2.2",
                        "python_version": "3.12",
                    },
                },
            },
        )
        assert resp is not None
        payload = json.loads(resp["result"]["content"][0]["text"])
        assert payload["status"] == "ok"
        assert payload["extra_build_args"] == {
            "VLLM_OMNI_VERSION": "0.35.0+v0.1.0.ppu2.2.2",
            "VLLM_CACHE_DIT_VERSION": "1.2.0+v0.1.0.ppu2.2.2",
        }
        receipts = [
            json.loads(line)
            for line in (evidence_dir / "verified.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(receipts) == 1
        assert receipts[0]["kind"] == "flytiger_overlay"


def test_validator_passes_live_repo_and_enforces_receipt_and_security_gates(
    tmp_path: Path,
) -> None:
    # 1. Live repo passes via shell entrypoint.
    live_res = subprocess.run(
        ["bash", str(VALIDATOR_SH_PATH)],  # noqa: S607
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "LOOPWRIGHT_CANDIDATE_DIR": str(REPO_ROOT),
            "LOOPWRIGHT_BASE_DIR": str(REPO_ROOT),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert live_res.returncode == 0, live_res.stderr + live_res.stdout

    # 2. Valid ready musa/sglang candidate passes WITH matching host receipt and FAILS WITHOUT it.
    # Mutate matrix.yaml and Dockerfile.sglang dynamically to a synthetic future release so
    # this test never breaks when live repository versions advance.
    base, cand = _copy_minimal_repo(tmp_path / "ready-case")
    digest = "sha256:" + "c" * 64
    pinned_ref = (
        f"registry.mthreads.com/mcconline/sglang:v99.0.0-amd64-ph1-musa9.9.1@{digest}"
    )

    matrix_path = cand / "pack" / "matrix.yaml"
    matrix_doc = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    for rule in matrix_doc["rules"]:
        if rule.get("backend") == "musa" and rule.get("services") == ["sglang"]:
            rule["args"] = [
                "MUSA_VERSION=9.9.1",
                "PYTHON_VERSION=3.10",
                "SGLANG_VERSION=99.0.0",
                f"SGLANG_BASE_IMAGE={pinned_ref}",
            ]
            break
    matrix_path.write_text(
        yaml.safe_dump(matrix_doc, sort_keys=False),
        encoding="utf-8",
    )

    df_path = cand / "pack" / "musa" / "Dockerfile.sglang"
    df_lines: list[str] = []
    seen_from = False
    for line in df_path.read_text(encoding="utf-8").splitlines():
        if not seen_from and line.strip().upper().startswith("FROM "):
            seen_from = True
        if not seen_from and line.startswith("ARG MUSA_VERSION="):
            df_lines.append("ARG MUSA_VERSION=9.9.1")
        elif not seen_from and line.startswith("ARG SGLANG_VERSION="):
            df_lines.append("ARG SGLANG_VERSION=99.0.0")
        elif not seen_from and line.startswith("ARG SGLANG_BASE_IMAGE="):
            df_lines.append(f"ARG SGLANG_BASE_IMAGE={pinned_ref}")
        else:
            df_lines.append(line)
    df_path.write_text("\n".join(df_lines) + "\n", encoding="utf-8")

    support_path = cand / "docs" / "support-records.md"
    support_text = support_path.read_text(encoding="utf-8")
    marker = "<!-- runner-support-records:end -->"
    assert marker in support_text
    support_text = support_text.replace(
        marker,
        f"| musa | 9.9 | sglang | - | 99.0.0 | - | linux/amd64 | prepared |\n{marker}",
    )
    support_path.write_text(support_text, encoding="utf-8")

    proposal_path = cand / ".auto-sync-unsure" / "proposal.json"
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    # Reset unrelated subscriptions to unchanged so this synthetic test stays isolated
    # even when run on an auto-sync-unsure/* PR branch that already marks other pairs ready.
    for sub_id, sub_entry in proposal["subscriptions"].items():
        if sub_id != "musa/sglang":
            sub_entry["status"] = "unchanged"
    proposal.setdefault("versions", {})["musa-sglang"] = "99.0.0"
    proposal["subscriptions"]["musa/sglang"] = {
        "status": "ready",
        "runtime": "9.9",
        "original_backend_version": "9.9.1",
        "engine_version": "99.0.0",
        "python_version": "3.10",
        "base_image": pinned_ref,
        "reason": "Verified Intel/AMD MUSA SGLang 99.0.0 synthetic release.",
        "overlay_args": {},
        "patches": [],
        "sources": [
            "https://docs.mthreads.com/sglang-musa/sglang-musa-doc-online/releasenotes",
        ],
    }
    proposal_path.write_text(json.dumps(proposal, indent=2) + "\n", encoding="utf-8")

    # Without receipt in UNSURE_CHECK_EVIDENCE_DIR -> MUST FAIL CLOSED!
    empty_ev = tmp_path / "empty-ev"
    empty_ev.mkdir()
    fail_no_receipt = subprocess.run(
        [sys.executable, "-B", str(VALIDATOR_PY_PATH)],
        env={
            **os.environ,
            "LOOPWRIGHT_CANDIDATE_DIR": str(cand),
            "LOOPWRIGHT_BASE_DIR": str(base),
            "UNSURE_CHECK_EVIDENCE_DIR": str(empty_ev),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_no_receipt.returncode != 0
    assert "missing host verification receipts" in fail_no_receipt.stderr

    # With matching receipt -> PASSES!
    valid_ev = tmp_path / "valid-ev"
    valid_ev.mkdir()
    (valid_ev / "verified.jsonl").write_text(
        json.dumps(
            {
                "kind": "oci_image",
                "status": "ok",
                "backend": "musa",
                "service": "sglang",
                "pinned_image_ref": pinned_ref,
                "runtime_major_minor": "9.9",
                "original_backend_version": "9.9.1",
            },
        )
        + "\n",
        encoding="utf-8",
    )
    ok_res = subprocess.run(
        [sys.executable, "-B", str(VALIDATOR_PY_PATH)],
        env={
            **os.environ,
            "LOOPWRIGHT_CANDIDATE_DIR": str(cand),
            "LOOPWRIGHT_BASE_DIR": str(base),
            "UNSURE_CHECK_EVIDENCE_DIR": str(valid_ev),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_res.returncode == 0, ok_res.stderr + ok_res.stdout

    # Negative: Dockerfile pre-FROM ARG drift from pack/matrix.yaml is rejected.
    saved_df = df_path.read_text(encoding="utf-8")
    df_path.write_text(
        saved_df.replace("ARG SGLANG_VERSION=99.0.0", "ARG SGLANG_VERSION=0.5.7"),
        encoding="utf-8",
    )
    drift_res = subprocess.run(
        [sys.executable, "-B", str(VALIDATOR_PY_PATH)],
        env={
            **os.environ,
            "LOOPWRIGHT_CANDIDATE_DIR": str(cand),
            "LOOPWRIGHT_BASE_DIR": str(base),
            "UNSURE_CHECK_EVIDENCE_DIR": str(valid_ev),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert drift_res.returncode != 0
    assert "pre-FROM ARG SGLANG_VERSION" in drift_res.stderr
    df_path.write_text(saved_df, encoding="utf-8")

    # Negative: advertising an unverified upstream version in proposal.versions for
    # a blocked subscription is rejected.
    saved_proposal = proposal_path.read_text(encoding="utf-8")
    bad_prop = json.loads(saved_proposal)
    bad_prop["versions"]["dtk-vllm"] = "99.99.0"
    bad_prop["subscriptions"]["dtk/vllm"]["status"] = "blocked"
    proposal_path.write_text(json.dumps(bad_prop, indent=2) + "\n", encoding="utf-8")
    bad_ver_res = subprocess.run(
        [sys.executable, "-B", str(VALIDATOR_PY_PATH)],
        env={
            **os.environ,
            "LOOPWRIGHT_CANDIDATE_DIR": str(cand),
            "LOOPWRIGHT_BASE_DIR": str(base),
            "UNSURE_CHECK_EVIDENCE_DIR": str(valid_ev),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_ver_res.returncode != 0
    assert "versions['dtk-vllm']" in bad_ver_res.stderr
    proposal_path.write_text(saved_proposal, encoding="utf-8")

    # Negative: VENDOR_BACKEND_SCOPE=hggc rejects ready musa/sglang.
    scope_res = subprocess.run(
        [sys.executable, "-B", str(VALIDATOR_PY_PATH)],
        env={
            **os.environ,
            "LOOPWRIGHT_CANDIDATE_DIR": str(cand),
            "LOOPWRIGHT_BASE_DIR": str(base),
            "UNSURE_CHECK_EVIDENCE_DIR": str(valid_ev),
            "VENDOR_BACKEND_SCOPE": "hggc",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert scope_res.returncode != 0
    assert "VENDOR_BACKEND_SCOPE" in scope_res.stderr

    # Negative: PACK_RUN_URL missing from proposal fails closed.
    pack_url_res = subprocess.run(
        [sys.executable, "-B", str(VALIDATOR_PY_PATH)],
        env={
            **os.environ,
            "LOOPWRIGHT_CANDIDATE_DIR": str(cand),
            "LOOPWRIGHT_BASE_DIR": str(base),
            "UNSURE_CHECK_EVIDENCE_DIR": str(valid_ev),
            "PACK_RUN_URL": "https://github.com/gpustack/runner/actions/runs/52697025108",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert pack_url_res.returncode != 0
    assert "PACK_RUN_URL" in pack_url_res.stderr

    # Positive: once Pack (merge-runner) promotes a previously-ready release from
    # prepared -> published and records it in runner.py.json, live-repo validation
    # (candidate == base) must stay green without requiring manual edits to proposal.json.
    promoted_support = support_path.read_text(encoding="utf-8").replace(
        "| musa | 9.9 | sglang | - | 99.0.0 | - | linux/amd64 | prepared |",
        "| musa | 9.9 | sglang | - | 99.0.0 | - | linux/amd64 | published |",
    )
    support_path.write_text(promoted_support, encoding="utf-8")
    catalog_path = cand / "gpustack_runner" / "runner.py.json"
    catalog_entries = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog_entries.append(
        {
            "backend": "musa",
            "backend_version": "9.9",
            "original_backend_version": "9.9.1",
            "backend_variant": "",
            "service": "sglang",
            "service_version": "99.0.0",
            "platform": "linux/amd64",
            "docker_image": "gpustack/runner:musa9.9-sglang99.0.0",
            "deprecated": False,
        },
    )
    catalog_path.write_text(json.dumps(catalog_entries) + "\n", encoding="utf-8")

    promoted_live_res = subprocess.run(
        [sys.executable, "-B", str(VALIDATOR_PY_PATH)],
        env={
            **os.environ,
            "LOOPWRIGHT_CANDIDATE_DIR": str(cand),
            "LOOPWRIGHT_BASE_DIR": str(cand),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert promoted_live_res.returncode == 0, (
        promoted_live_res.stderr + promoted_live_res.stdout
    )

    # Negative: a NEW Auto Sync Unsure candidate proposing an already-published
    # release (base has it published and unchanged, candidate newly sets ready)
    # must still fail closed.
    (base / "docs" / "support-records.md").write_text(
        promoted_support,
        encoding="utf-8",
    )
    (base / "gpustack_runner" / "runner.py.json").write_text(
        json.dumps(catalog_entries) + "\n",
        encoding="utf-8",
    )
    dup_pub_res = subprocess.run(
        [sys.executable, "-B", str(VALIDATOR_PY_PATH)],
        env={
            **os.environ,
            "LOOPWRIGHT_CANDIDATE_DIR": str(cand),
            "LOOPWRIGHT_BASE_DIR": str(base),
            "UNSURE_CHECK_EVIDENCE_DIR": str(valid_ev),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert dup_pub_res.returncode != 0
    assert "already published" in dup_pub_res.stderr


@pytest.mark.parametrize(
    "mutation_kind,expected_error",
    [
        ("protected_file", "protected"),
        ("vanilla_dockerfile", "-vanilla"),
        ("forbidden_tool_dockerfile", "forbidden build/debug tools"),
        ("published_row_altered", "published rows"),
    ],
)
def test_validator_rejects_known_bad_mutations(
    tmp_path: Path,
    mutation_kind: str,
    expected_error: str,
) -> None:
    base, cand = _copy_minimal_repo(tmp_path / mutation_kind)
    if mutation_kind == "protected_file":
        (cand / "gpustack_runner" / "runner.py.json").write_text(
            "[]\n",
            encoding="utf-8",
        )
    elif mutation_kind == "vanilla_dockerfile":
        df = cand / "pack" / "musa" / "Dockerfile.sglang"
        df.write_text(
            df.read_text(encoding="utf-8") + "\n# gpustack/runner:musa4.3-vanilla\n",
            encoding="utf-8",
        )
    elif mutation_kind == "forbidden_tool_dockerfile":
        df = cand / "pack" / "musa" / "Dockerfile.sglang"
        df.write_text(
            df.read_text(encoding="utf-8") + "\nRUN apt-get install -y curl vim\n",
            encoding="utf-8",
        )
    elif mutation_kind == "published_row_altered":
        sr = cand / "docs" / "support-records.md"
        lines = sr.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if "| published |" in line:
                lines.pop(i)
                break
        sr.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = subprocess.run(
        [sys.executable, "-B", str(VALIDATOR_PY_PATH)],
        env={
            **os.environ,
            "LOOPWRIGHT_CANDIDATE_DIR": str(cand),
            "LOOPWRIGHT_BASE_DIR": str(base),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    assert expected_error in res.stderr
