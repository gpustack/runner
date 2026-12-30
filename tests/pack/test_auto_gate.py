"""Behavior tests for .auto-gate slice extraction, repair checks, and workflows."""

from __future__ import annotations

import fnmatch
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SLICE_SCRIPT_PATH = REPO_ROOT / ".auto-gate" / "scripts" / "extract_pack_slices.py"
REPAIR_VALIDATOR_PATH = REPO_ROOT / ".auto-gate" / "checks" / "validate_repair.py"
REPAIR_SHELL_PATH = REPO_ROOT / ".auto-gate" / "checks" / "validate_repair.sh"
LINT_WORKFLOWS_PATH = REPO_ROOT / ".auto-sync" / "checks" / "lint_workflows.py"


def _load_module(name: str, path: Path):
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


slice_mod = _load_module("extract_pack_slices_test_mod", SLICE_SCRIPT_PATH)
repair_mod = _load_module("validate_repair_test_mod", REPAIR_VALIDATOR_PATH)
lint_mod = _load_module("lint_workflows_auto_gate_test_mod", LINT_WORKFLOWS_PATH)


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


def test_auto_gate_workflows_and_digests_are_valid() -> None:
    for wf in ("auto-sync.yml", "auto-sync-unsure.yml", "auto-gate.yml", "pack.yml"):
        assert lint_mod.main([str(REPO_ROOT / ".github" / "workflows" / wf)]) == 0
    squash_doc = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "squash.yml").read_text(
            encoding="utf-8",
        ),
    )
    assert (
        "4x"
        in squash_doc[True]["workflow_dispatch"]["inputs"]["runner_profile"]["options"]
    )

    auto_sync_raw = (REPO_ROOT / ".github" / "workflows" / "auto-sync.yml").read_text(
        encoding="utf-8",
    )
    assert "uses: gpustack/loopwright@main" in auto_sync_raw
    auto_sync_doc = yaml.safe_load(auto_sync_raw)
    assert (
        auto_sync_doc[True]["workflow_dispatch"]["inputs"]["runner_profile"]["default"]
        == "4x"
    )
    assert "'ubuntu-24.04-4x'" in str(auto_sync_doc["jobs"]["sync"]["runs-on"])

    auto_sync_unsure_raw = (
        REPO_ROOT / ".github" / "workflows" / "auto-sync-unsure.yml"
    ).read_text(encoding="utf-8")
    assert "uses: gpustack/loopwright@main" in auto_sync_unsure_raw
    auto_sync_unsure_doc = yaml.safe_load(auto_sync_unsure_raw)
    assert (
        auto_sync_unsure_doc[True]["workflow_dispatch"]["inputs"]["runner_profile"][
            "default"
        ]
        == "4x"
    )
    assert "'ubuntu-24.04-4x'" in str(
        auto_sync_unsure_doc["jobs"]["sync"]["runs-on"],
    )

    auto_gate_raw = (REPO_ROOT / ".github" / "workflows" / "auto-gate.yml").read_text(
        encoding="utf-8",
    )
    assert "uses: gpustack/loopwright@main" in auto_gate_raw
    auto_gate_doc = yaml.safe_load(auto_gate_raw)
    assert (
        auto_gate_doc[True]["workflow_dispatch"]["inputs"]["runner_profile"]["default"]
        == "4x"
    )
    assert "'ubuntu-24.04-4x'" in str(
        auto_gate_doc["jobs"]["dispatch-pack"]["runs-on"],
    )
    assert "'ubuntu-24.04-4x'" in str(auto_gate_doc["jobs"]["repair-pack"]["runs-on"])

    pack_doc = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "pack.yml").read_text(encoding="utf-8"),
    )
    assert "loopwright_chain:" in str(pack_doc.get("run-name") or "")
    pack_inputs = pack_doc[True]["workflow_dispatch"]["inputs"]
    assert "loopwright_chain" in pack_inputs
    pr_step = next(
        (
            step
            for step in pack_doc["jobs"]["merge-runner"]["steps"]
            if step.get("name") == "Pull Request"
        ),
        None,
    )
    assert pr_step is not None, "Step 'Pull Request' not found in merge-runner job"
    for field in ("reviewers", "assignees"):
        expr = str(pr_step["with"][field])
        assert "&& ''" not in expr, f"falsy ternary in pack.yml {field}: {expr}"
        assert "!endsWith(github.actor, '[bot]') && github.actor || ''" in expr

    suite_doc = yaml.safe_load(
        (REPO_ROOT / ".auto-gate" / "suite.yaml").read_text(encoding="utf-8"),
    )
    handoff = suite_doc["spec"]["handoffs"][0]
    assert handoff["mode"] == "workflow-dispatch"
    assert handoff["workflow"] == ".github/workflows/pack.yml"
    assert handoff["chainInputName"] == "loopwright_chain"
    assert handoff["staticInputs"]["runner_profile"] == "8x"
    assert handoff["staticInputs"]["for_release"] == "true"

    lock_data = json.loads(
        (REPO_ROOT / ".auto-gate" / "digests.lock.json").read_text(encoding="utf-8"),
    )
    assert lock_data["version"] == 1
    assert lock_data["taskpack"] == "auto-gate"
    pinned_paths = {entry["path"] for entry in lock_data["entries"]}
    assert {
        ".auto-gate/checks",
        ".auto-gate/instructions.md",
        ".auto-gate/scripts/extract_pack_slices.py",
    }.issubset(pinned_paths)
    for entry in lock_data["entries"]:
        actual = _compute_lock_entry_sha256(REPO_ROOT, entry["path"], entry["kind"])
        assert actual == entry["sha256"], f"stale digest lock entry for {entry['path']}"


def test_extract_pack_slices_handles_dockerfiles_patches_and_matrix_diffs(
    tmp_path: Path,
) -> None:
    # 1. Stdlib fallback parser matches PyYAML on the checked-in pack/matrix.yaml
    live_matrix = (REPO_ROOT / "pack" / "matrix.yaml").read_text(encoding="utf-8")
    assert slice_mod.rules_by_pair(
        slice_mod.parse_matrix_rules(live_matrix),
    ) == slice_mod.rules_by_pair(
        slice_mod.parse_matrix_rules_fallback(live_matrix),
    )

    # 2. Direct Dockerfile, flavor Dockerfile, patch subdirs, and ignored paths
    slices = slice_mod.extract_slices(
        REPO_ROOT,
        [
            "pack/cuda/Dockerfile.vllm",
            "pack/cann/Dockerfile.vllm.openeuler",
            "pack/rocm/patches/ray/fix.patch",
            "pack/cuda/Dockerfile.voxbox",
            "pack/cann/Dockerfile.mindie",
            "docs/support-records.md",
        ],
    )
    assert slices == [
        {"backend": "cann", "target": "vllm"},
        {"backend": "cuda", "target": "vllm"},
        {"backend": "rocm", "target": "vllm"},
    ]

    # 3. Real git commit diff on pack/matrix.yaml emits only modified active rules
    repo = tmp_path / "repo"
    (repo / "pack").mkdir(parents=True)
    initial_matrix = (
        "rules:\n"
        '  - backend: "cuda"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    args:\n"
        '      - "VLLM_VERSION=0.35.0"\n'
        '  - backend: "rocm"\n'
        "    services:\n"
        '      - "sglang"\n'
        "    args:\n"
        '      - "SGLANG_VERSION=1.0.0"\n'
        '  - backend: "cann"\n'
        "    services:\n"
        '      - "sglang"\n'
        "    args:\n"
        '      - "SGLANG_VERSION=1.0.0"\n'
    )
    (repo / "pack" / "matrix.yaml").write_text(initial_matrix, encoding="utf-8")
    git_env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    git_bin = shutil.which("git")
    assert git_bin is not None

    def _run_git(*args: str, env: dict[str, str] | None = None) -> str:
        res = subprocess.run(  # noqa: S603 - resolved local git binary in temp test repo.
            [git_bin, *args],
            cwd=repo,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()

    _run_git("init")
    _run_git("add", ".")
    _run_git("commit", "-m", "initial", env=git_env)

    # Bump rocm/sglang and retire cann/sglang while leaving cuda/vllm unchanged
    updated_matrix = (
        "rules:\n"
        '  - backend: "cuda"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    args:\n"
        '      - "VLLM_VERSION=0.35.0"\n'
        '  - backend: "rocm"\n'
        "    services:\n"
        '      - "sglang"\n'
        "    args:\n"
        '      - "SGLANG_VERSION=1.0.1"\n'
    )
    (repo / "pack" / "matrix.yaml").write_text(updated_matrix, encoding="utf-8")
    _run_git("add", ".")
    _run_git("commit", "-m", "bump rocm sglang", env=git_env)
    merge_sha = _run_git("rev-parse", "HEAD")

    proc = subprocess.run(  # noqa: S603 - fixed local python and trusted slice script.
        [sys.executable, str(SLICE_SCRIPT_PATH)],
        cwd=repo,
        input=json.dumps(
            {
                "version": 1,
                "changedFiles": ["pack/matrix.yaml"],
                "mergeCommitSha": merge_sha,
            },
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == [{"backend": "rocm", "target": "sglang"}]


def test_validate_repair_passes_live_repo_and_rejects_broken_candidates(
    tmp_path: Path,
) -> None:
    assert (
        repair_mod.main(
            ["--candidate-dir", str(REPO_ROOT), "--base-dir", str(REPO_ROOT)],
        )
        == 0
    )

    cand = tmp_path / "cand"
    base = tmp_path / "base"
    for root in (cand, base):
        (root / "pack" / "cuda").mkdir(parents=True)
        (root / "docs").mkdir(parents=True)
        (root / "pack" / "matrix.yaml").write_text(
            'rules:\n  - backend: "cuda"\n    services:\n      - "vllm"\n    args:\n      - "VLLM_VERSION=0.35.0"\n',
            encoding="utf-8",
        )
        (root / "pack" / "cuda" / "Dockerfile.vllm").write_text(
            "ARG VLLM_VERSION=0.35.0\nFROM vllm/vllm-openai:v0.35.0 AS vllm\n",
            encoding="utf-8",
        )
        (root / "docs" / "support-records.md").write_text(
            "<!-- runner-support-records:start -->\n"
            "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| cuda | 13.2 | vllm | - | 0.35.0 | - | linux/amd64 | published |\n"
            "<!-- runner-support-records:end -->\n",
            encoding="utf-8",
        )

    repair_mod.validate_candidate(cand, base)

    # 1. Conflict markers in Dockerfile fail closed
    (cand / "pack" / "cuda" / "Dockerfile.vllm").write_text(
        "<<<<<<< HEAD\nFROM a\n=======\nFROM b\n>>>>>>> main\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflict markers"):
        repair_mod.validate_candidate(cand, base)

    # 2. Embedded Loopwright repair trailer fails closed
    (cand / "pack" / "cuda" / "Dockerfile.vllm").write_text(
        "# Loopwright-Repair-Chain: 0123456789abcdef\nFROM vllm/vllm-openai:v0.35.0 AS vllm\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repair trailers"):
        repair_mod.validate_candidate(cand, base)

    # 3. Mutating published row in support-records.md fails closed
    (cand / "pack" / "cuda" / "Dockerfile.vllm").write_text(
        "ARG VLLM_VERSION=0.35.0\nFROM vllm/vllm-openai:v0.35.0 AS vllm\n",
        encoding="utf-8",
    )
    (cand / "docs" / "support-records.md").write_text(
        "<!-- runner-support-records:start -->\n"
        "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| cuda | 13.2 | vllm | - | 0.35.0 | - | linux/amd64 | prepared |\n"
        "<!-- runner-support-records:end -->\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="published rows"):
        repair_mod.validate_candidate(cand, base)


def _path_matches_scope_pattern(rel_path: str, pattern: str) -> bool:
    if pattern.endswith("/**"):
        prefix = pattern[:-3]
        return rel_path == prefix or rel_path.startswith(f"{prefix}/")
    return fnmatch.fnmatchcase(rel_path, pattern)


def _is_writable_in_taskpack(taskpack_doc: dict, rel_path: str) -> bool:
    scope = taskpack_doc["spec"]["scope"]
    writable = any(
        _path_matches_scope_pattern(rel_path, pat) for pat in scope["writable"]
    )
    protected = any(
        _path_matches_scope_pattern(rel_path, pat) for pat in scope["protected"]
    )
    return writable and not protected


def test_auto_gate_workflow_and_taskpack_cover_unsure_and_vendor_scopes() -> None:
    auto_gate_doc = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "auto-gate.yml").read_text(
            encoding="utf-8",
        ),
    )
    dispatch_if = str(auto_gate_doc["jobs"]["dispatch-pack"]["if"])
    branch_prefixes = re.findall(
        r"startsWith\(\s*github\.event\.pull_request\.head\.ref\s*,\s*'([^']+)'\s*\)",
        dispatch_if,
    )
    assert set(branch_prefixes) == {
        "auto-sync/",
        "auto-sync-unsure/",
        "loopwright/repair/",
    }

    def _dispatch_accepts_branch(ref: str) -> bool:
        return any(ref.startswith(prefix) for prefix in branch_prefixes)

    assert _dispatch_accepts_branch("auto-sync/vllm-0.36.0")
    assert _dispatch_accepts_branch("auto-sync-unsure/hggc")
    assert _dispatch_accepts_branch("auto-sync-unsure/dtk")
    assert _dispatch_accepts_branch("auto-sync-unsure/musa")
    assert _dispatch_accepts_branch("loopwright/repair/0123456789abcdef")
    assert not _dispatch_accepts_branch("feat/vendor-updates")
    assert not _dispatch_accepts_branch("auto-sync-other/hggc")
    assert not _dispatch_accepts_branch("main")

    taskpack_doc = yaml.safe_load(
        (REPO_ROOT / ".auto-gate" / "taskpack.yaml").read_text(encoding="utf-8"),
    )
    for editable_path in (
        "pack/matrix.yaml",
        "pack/cuda/Dockerfile.vllm",
        "pack/rocm/Dockerfile.sglang",
        "pack/cann/Dockerfile.vllm.openeuler",
        "pack/hggc/Dockerfile.vllm",
        "pack/hggc/patches/vllm_omni/001_wrong_patch.patch",
        "pack/dtk/Dockerfile.vllm",
        "pack/dtk/Dockerfile.sglang",
        "pack/musa/Dockerfile.vllm",
        "pack/musa/Dockerfile.sglang",
        "docs/support-records.md",
    ):
        assert _is_writable_in_taskpack(taskpack_doc, editable_path), (
            f"expected writable path: {editable_path}"
        )

    for protected_path in (
        "pack/corex/Dockerfile.vllm",
        "pack/maca/Dockerfile.sglang",
        ".github/workflows/pack.yml",
        ".github/workflows/auto-gate.yml",
        ".auto-sync/taskpack.yaml",
        ".auto-gate/taskpack.yaml",
        "gpustack_runner/runner.py.json",
        "pack/vendor_image.py",
        "pack/expand_matrix.sh",
        "pack/cuda/Dockerfile.voxbox",
        "pack/cann/Dockerfile.mindie",
    ):
        assert not _is_writable_in_taskpack(taskpack_doc, protected_path), (
            f"expected protected/non-writable path: {protected_path}"
        )
        assert any(
            _path_matches_scope_pattern(protected_path, pat)
            for pat in taskpack_doc["spec"]["scope"]["protected"]
        ), f"expected explicit protected rule for: {protected_path}"

    pr_merged_trigger = next(
        ev
        for ev in taskpack_doc["spec"]["triggers"]["events"]
        if ev.get("on", ev.get(True)) == "pull_request.merged"
    )
    assert set(pr_merged_trigger["where"]["headBranchPrefixes"]) == {
        "auto-sync/",
        "auto-sync-unsure/",
        "loopwright/repair/",
    }
    trigger_paths = set(pr_merged_trigger["where"]["paths"])
    assert {
        "pack/matrix.yaml",
        "pack/cuda/**",
        "pack/rocm/**",
        "pack/cann/**",
        "pack/hggc/**",
        "pack/dtk/**",
        "pack/musa/**",
    }.issubset(trigger_paths)

    repair_chain = taskpack_doc["spec"]["repairChain"]
    assert repair_chain["maxRepairIterations"] == 3
    assert repair_chain["maxRepairPrsPer24h"] == 6

    instructions_bytes = (REPO_ROOT / ".auto-gate" / "instructions.md").read_bytes()
    assert 0 < len(instructions_bytes) < 24 * 1024


def test_extract_pack_slices_handles_vendor_diffs_and_excludes_private_backends(
    tmp_path: Path,
) -> None:
    # Direct vendor files and patches emit exact slices; private backends stay excluded.
    assert slice_mod.extract_slices(
        REPO_ROOT,
        [
            "pack/hggc/patches/vllm_omni/001_wrong_patch.patch",
            "pack/hggc/patches/ray/0001-restore-split-container-driver-fallback.patch",
        ],
    ) == [{"backend": "hggc", "target": "vllm"}]

    assert slice_mod.extract_slices(
        REPO_ROOT,
        [
            "pack/dtk/Dockerfile.sglang",
            "pack/musa/Dockerfile.sglang",
            "pack/corex/Dockerfile.vllm",
            "pack/maca/Dockerfile.vllm",
            "pack/maca/Dockerfile.sglang",
        ],
    ) == [
        {"backend": "dtk", "target": "sglang"},
        {"backend": "musa", "target": "sglang"},
    ]

    repo = tmp_path / "vendor-repo"
    (repo / "pack").mkdir(parents=True)
    base_matrix = (
        "rules:\n"
        '  - backend: "hggc"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    platforms:\n"
        '      - "linux/amd64"\n'
        "    args:\n"
        '      - "HGGC_VERSION=13.0"\n'
        '      - "VLLM_VERSION=0.33.0"\n'
        '      - "VLLM_BASE_IMAGE=ghcr.io/flytiger-eco/vllm-ppu-nightly:v0.33.0"\n'
        '  - backend: "hggc"\n'
        "    services:\n"
        '      - "sglang"\n'
        "    platforms:\n"
        '      - "linux/amd64"\n'
        "    args:\n"
        '      - "HGGC_VERSION=13.0"\n'
        '      - "SGLANG_VERSION=0.5.23"\n'
        '      - "SGLANG_BASE_IMAGE=ghcr.io/flytiger-eco/sglang-ppu-nightly:v0.5.23"\n'
        '  - backend: "dtk"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    platforms:\n"
        '      - "linux/amd64"\n'
        "    args:\n"
        '      - "DTK_VERSION=26.04"\n'
        '      - "VLLM_VERSION=0.18.1"\n'
        '      - "VLLM_BASE_IMAGE=harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.18.1"\n'
        '  - backend: "dtk"\n'
        "    services:\n"
        '      - "sglang"\n'
        "    platforms:\n"
        '      - "linux/amd64"\n'
        "    args:\n"
        '      - "DTK_VERSION=26.04"\n'
        '      - "SGLANG_VERSION=0.5.10rc0"\n'
        '      - "SGLANG_BASE_IMAGE=harbor.sourcefind.cn:5443/hcu/admin/base/sglang:0.5.10rc0"\n'
        '  - backend: "musa"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    platforms:\n"
        '      - "linux/amd64"\n'
        "    args:\n"
        '      - "MUSA_VERSION=4.1.0"\n'
        '      - "VLLM_VERSION=0.9.2"\n'
        '      - "VLLM_BASE_IMAGE=registry.mthreads.com/mcconline/vllm:v0.9.2"\n'
        '  - backend: "musa"\n'
        "    services:\n"
        '      - "sglang"\n'
        "    platforms:\n"
        '      - "linux/amd64"\n'
        "    args:\n"
        '      - "MUSA_VERSION=4.3.2"\n'
        '      - "SGLANG_VERSION=0.5.7"\n'
        '      - "SGLANG_BASE_IMAGE=registry.mthreads.com/mcconline/inference/sglang:v0.5.7"\n'
        '  - backend: "corex"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    args:\n"
        '      - "COREX_VERSION="\n'
    )
    (repo / "pack" / "matrix.yaml").write_text(base_matrix, encoding="utf-8")
    git_env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    git_bin = shutil.which("git")
    assert git_bin is not None

    def _git(*args: str) -> str:
        res = subprocess.run(  # noqa: S603 - resolved local git binary in temp test repo.
            [git_bin, *args],
            cwd=repo,
            env=git_env,
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()

    def _run_slice_script(
        merge_sha: str,
        changed_files: list[str],
    ) -> list[dict[str, str]]:
        proc = subprocess.run(  # noqa: S603 - fixed local python and trusted slice script.
            [sys.executable, str(SLICE_SCRIPT_PATH)],
            cwd=repo,
            input=json.dumps(
                {
                    "version": 1,
                    "changedFiles": changed_files,
                    "mergeCommitSha": merge_sha,
                },
            ),
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    _git("init")
    _git("add", ".")
    _git("commit", "-m", "initial")

    # 1. hggc/vllm-only base image bump does not emit hggc/sglang
    step1 = base_matrix.replace(
        "VLLM_BASE_IMAGE=ghcr.io/flytiger-eco/vllm-ppu-nightly:v0.33.0",
        "VLLM_BASE_IMAGE=ghcr.io/flytiger-eco/vllm-ppu-nightly:v0.34.0@sha256:"
        + "a" * 64,
    )
    (repo / "pack" / "matrix.yaml").write_text(step1, encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "bump hggc vllm")
    assert _run_slice_script(_git("rev-parse", "HEAD"), ["pack/matrix.yaml"]) == [
        {"backend": "hggc", "target": "vllm"},
    ]

    # 2. PACK_SQUASH=false toggle in args: emits only the exact affected slice
    step2 = step1.replace(
        '      - "VLLM_BASE_IMAGE=harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.18.1"\n',
        '      - "VLLM_BASE_IMAGE=harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.18.1"\n'
        '      - "PACK_SQUASH=false"\n',
    )
    (repo / "pack" / "matrix.yaml").write_text(step2, encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "opt out squash on dtk vllm")
    assert _run_slice_script(_git("rev-parse", "HEAD"), ["pack/matrix.yaml"]) == [
        {"backend": "dtk", "target": "vllm"},
    ]

    # 3. musa/sglang bump emits only musa/sglang; corex edit emits nothing
    step3 = step2.replace(
        "SGLANG_BASE_IMAGE=registry.mthreads.com/mcconline/inference/sglang:v0.5.7",
        "SGLANG_BASE_IMAGE=registry.mthreads.com/mcconline/inference/sglang:v0.5.8",
    ).replace(
        '      - "COREX_VERSION="\n',
        '      - "COREX_VERSION=4.3.0"\n',
    )
    (repo / "pack" / "matrix.yaml").write_text(step3, encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "bump musa sglang and touch corex")
    assert _run_slice_script(_git("rev-parse", "HEAD"), ["pack/matrix.yaml"]) == [
        {"backend": "musa", "target": "sglang"},
    ]


def _make_vendor_candidate_tree(root: Path, matrix_yaml: str) -> None:
    for backend in ("cuda", "hggc", "dtk", "musa", "corex"):
        (root / "pack" / backend).mkdir(parents=True, exist_ok=True)
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / ".github" / "workflows").mkdir(parents=True, exist_ok=True)
    (root / "gpustack_runner").mkdir(parents=True, exist_ok=True)
    (root / "pack" / "matrix.yaml").write_text(matrix_yaml, encoding="utf-8")
    (root / "pack" / "cuda" / "Dockerfile.vllm").write_text(
        "ARG VLLM_VERSION=0.36.0\nFROM vllm/vllm-openai:v0.36.0 AS vllm\n",
        encoding="utf-8",
    )
    for backend in ("hggc", "dtk", "musa"):
        for service in ("vllm", "sglang"):
            (root / "pack" / backend / f"Dockerfile.{service}").write_text(
                f"ARG {service.upper()}_BASE_IMAGE=registry.example.com/{backend}/{service}:1.0\n"
                f"FROM ${{{service.upper()}_BASE_IMAGE}} AS {service}\n",
                encoding="utf-8",
            )
    (root / "pack" / "corex" / "Dockerfile.vllm").write_text(
        "FROM gpustack/runner:corex4.0-vanilla AS vllm\n",
        encoding="utf-8",
    )
    (root / "pack" / "vendor_image.py").write_text("# protected\n", encoding="utf-8")
    (root / ".github" / "workflows" / "pack.yml").write_text(
        "name: Pack\n",
        encoding="utf-8",
    )
    (root / "gpustack_runner" / "runner.py.json").write_text("{}\n", encoding="utf-8")
    (root / "docs" / "support-records.md").write_text(
        "<!-- runner-support-records:start -->\n"
        "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| hggc | 13.0 | vllm | - | 0.33.0 | - | linux/amd64 | published |\n"
        "<!-- runner-support-records:end -->\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("backend", ["hggc", "dtk", "musa"])
def test_validate_repair_validates_vendor_patches(
    tmp_path: Path,
    backend: str,
) -> None:
    matrix_yaml = (
        "rules:\n"
        f'  - backend: "{backend}"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    args:\n"
        '      - "VLLM_BASE_IMAGE=registry.example.com/vendor/vllm:1.0"\n'
    )
    cand = tmp_path / "cand"
    base = tmp_path / "base"
    for root in (cand, base):
        _make_vendor_candidate_tree(root, matrix_yaml)

    patch_path = cand / "pack" / backend / "patches" / "vllm" / "001_fix.patch"
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_text(
        "diff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-a\n+b\n",
        encoding="utf-8",
    )
    repair_mod.validate_candidate(cand, base)

    # Malformed vendor patch header fails closed
    patch_path.write_text("not a valid unified diff\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected header"):
        repair_mod.validate_candidate(cand, base)

    # Conflict markers inside vendor patch fail closed
    patch_path.write_text(
        "diff --git a/foo.py b/foo.py\n<<<<<<< HEAD\n-a\n=======\n+b\n>>>>>>> main\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflict markers"):
        repair_mod.validate_candidate(cand, base)


@pytest.mark.parametrize("backend", ["hggc", "dtk", "musa"])
def test_validate_repair_rejects_vanilla_in_active_vendor_rules_and_dockerfiles(
    tmp_path: Path,
    backend: str,
) -> None:
    bad_matrix = (
        "rules:\n"
        f'  - backend: "{backend}"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    args:\n"
        f'      - "VLLM_BASE_IMAGE=gpustack/runner:{backend}1.0-vllm0.1-vanilla"\n'
    )
    cand = tmp_path / "cand"
    _make_vendor_candidate_tree(cand, bad_matrix)
    with pytest.raises(ValueError, match="-vanilla"):
        repair_mod.validate_candidate(cand)

    good_matrix = (
        "rules:\n"
        f'  - backend: "{backend}"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    args:\n"
        '      - "VLLM_BASE_IMAGE=registry.example.com/vendor/vllm:1.0"\n'
    )
    (cand / "pack" / "matrix.yaml").write_text(good_matrix, encoding="utf-8")
    (cand / "pack" / backend / "Dockerfile.vllm").write_text(
        f"FROM gpustack/runner:{backend}1.0-vllm0.1-vanilla AS vllm\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="-vanilla"):
        repair_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "backend,extra_args,should_pass,error_match",
    [
        ("hggc", ["PACK_SQUASH=false"], True, ""),
        ("dtk", ["PACK_PRESERVE_BASE_LAYERS=true", "PACK_SQUASH=true"], True, ""),
        ("musa", ["PACK_PRESERVE_BASE_LAYERS=false", "PACK_SQUASH=false"], True, ""),
        ("cuda", ["PACK_SQUASH=false"], True, ""),
        ("hggc", ["PACK_SQASH=false"], False, "unknown PACK_\\*"),
        ("dtk", ["PACK_SQUASH=False"], False, "PACK_SQUASH"),
        ("musa", ["PACK_SQUASH=0"], False, "PACK_SQUASH"),
        (
            "hggc",
            ["PACK_PRESERVE_BASE_LAYERS=TRUE"],
            False,
            "PACK_PRESERVE_BASE_LAYERS",
        ),
        ("cuda", ["PACK_SQUASH=true"], False, "preserve_base_layers=true"),
        (
            "hggc",
            ["PACK_PRESERVE_BASE_LAYERS=false", "PACK_SQUASH=true"],
            False,
            "preserve_base_layers=true",
        ),
    ],
)
def test_validate_repair_enforces_pack_control_args_policy(
    tmp_path: Path,
    backend: str,
    extra_args: list[str],
    should_pass: bool,
    error_match: str,
) -> None:
    args_lines = "".join(f'      - "{item}"\n' for item in extra_args)
    matrix_yaml = (
        "rules:\n"
        f'  - backend: "{backend}"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    args:\n"
        '      - "VLLM_BASE_IMAGE=registry.example.com/vendor/vllm:1.0"\n'
        f"{args_lines}"
    )
    cand = tmp_path / "cand"
    _make_vendor_candidate_tree(cand, matrix_yaml)

    if should_pass:
        repair_mod.validate_candidate(cand)
    else:
        with pytest.raises(ValueError, match=error_match):
            repair_mod.validate_candidate(cand)


def test_validate_repair_guards_protected_paths_and_matrix_schema(
    tmp_path: Path,
) -> None:
    valid_matrix = (
        "rules:\n"
        '  - backend: "hggc"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    args:\n"
        '      - "VLLM_BASE_IMAGE=registry.example.com/vendor/vllm:1.0"\n'
        '  - backend: "corex"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    args:\n"
        '      - "COREX_VERSION="\n'
    )
    cand = tmp_path / "cand"
    base = tmp_path / "base"
    for root in (cand, base):
        _make_vendor_candidate_tree(root, valid_matrix)

    repair_mod.validate_candidate(cand, base)

    # Disallowed top-level rule key in pack/matrix.yaml fails closed
    (cand / "pack" / "matrix.yaml").write_text(
        valid_matrix.replace(
            '  - backend: "hggc"\n',
            '  - backend: "hggc"\n    squash: false\n',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported key"):
        repair_mod.validate_candidate(cand, base)
    (cand / "pack" / "matrix.yaml").write_text(valid_matrix, encoding="utf-8")

    # Mutating protected paths fails closed
    for rel_path in (
        "pack/corex/Dockerfile.vllm",
        ".github/workflows/pack.yml",
        "pack/vendor_image.py",
        "gpustack_runner/runner.py.json",
    ):
        target = cand / rel_path
        original = target.read_text(encoding="utf-8")
        target.write_text(original + "\n# mutated\n", encoding="utf-8")
        with pytest.raises(ValueError, match="protected path"):
            repair_mod.validate_candidate(cand, base)
        target.write_text(original, encoding="utf-8")

    # Adding a new file under pack/maca/ fails closed
    maca_new = cand / "pack" / "maca" / "Dockerfile.vllm"
    maca_new.parent.mkdir(parents=True, exist_ok=True)
    maca_new.write_text("FROM scratch\n", encoding="utf-8")
    with pytest.raises(ValueError, match="protected path"):
        repair_mod.validate_candidate(cand, base)
    maca_new.unlink()

    # Mutating a private backend (corex/maca) rule in pack/matrix.yaml fails closed
    (cand / "pack" / "matrix.yaml").write_text(
        valid_matrix.replace("COREX_VERSION=", "COREX_VERSION=4.3.0"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="private backend"):
        repair_mod.validate_candidate(cand, base)
    (cand / "pack" / "matrix.yaml").write_text(valid_matrix, encoding="utf-8")

    # Mutating published vendor row in docs/support-records.md fails closed
    (cand / "docs" / "support-records.md").write_text(
        "<!-- runner-support-records:start -->\n"
        "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| hggc | 13.0 | vllm | - | 0.33.0 | - | linux/amd64 | prepared |\n"
        "<!-- runner-support-records:end -->\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="published rows"):
        repair_mod.validate_candidate(cand, base)


def test_validate_repair_enforces_strict_matrix_yaml_and_schema(
    tmp_path: Path,
) -> None:
    base_matrix = (
        "rules:\n"
        '  - backend: "cuda"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    platforms:\n"
        '      - "linux/amd64"\n'
        '      - "linux/arm64"\n'
        "    args:\n"
        '      - "VLLM_VERSION=0.36.0"\n'
    )
    cand = tmp_path / "cand"
    _make_vendor_candidate_tree(cand, base_matrix)
    (cand / "pack" / "cann").mkdir(parents=True, exist_ok=True)
    (cand / "pack" / "cann" / "Dockerfile.vllm.openeuler").write_text(
        "FROM quay.io/ascend/vllm-ascend:v0.35.0rc1-a5-openeuler AS vllm\n",
        encoding="utf-8",
    )
    (cand / "pack" / "cuda" / "Dockerfile.vllm.openeuler").write_text(
        "FROM vllm/vllm-openai:v0.36.0 AS vllm\n",
        encoding="utf-8",
    )

    # Positive baseline with valid platforms + valid cann/vllm openeuler flavor
    valid_with_flavor = (
        base_matrix
        + '  - backend: "cann"\n'
        + '    flavor: "openeuler"\n'
        + "    services:\n"
        + '      - "vllm"\n'
        + "    args:\n"
        + '      - "VLLM_VERSION=0.35.0"\n'
    )
    (cand / "pack" / "matrix.yaml").write_text(valid_with_flavor, encoding="utf-8")
    repair_mod.validate_candidate(cand)

    # 1. Duplicate YAML keys (top-level and nested) fail closed
    dup_top = base_matrix + "rules:\n  - backend: cuda\n    services: [vllm]\n"
    (cand / "pack" / "matrix.yaml").write_text(dup_top, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate YAML"):
        repair_mod.validate_candidate(cand)

    dup_nested = (
        "rules:\n"
        '  - backend: "cuda"\n'
        '    backend: "rocm"\n'
        "    services:\n"
        '      - "vllm"\n'
    )
    (cand / "pack" / "matrix.yaml").write_text(dup_nested, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate YAML"):
        repair_mod.validate_candidate(cand)

    # 2. Unexpected top-level key fails closed
    (cand / "pack" / "matrix.yaml").write_text(
        base_matrix + "extra: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="top-level"):
        repair_mod.validate_candidate(cand)

    # 3. Duplicate service within a rule fails closed
    dup_service = (
        'rules:\n  - backend: "cuda"\n    services:\n      - "vllm"\n      - "vllm"\n'
    )
    (cand / "pack" / "matrix.yaml").write_text(dup_service, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate service"):
        repair_mod.validate_candidate(cand)

    # 4. Unsupported flavor on cuda/vllm fails closed even if Dockerfile exists
    bad_flavor = (
        "rules:\n"
        '  - backend: "cuda"\n'
        '    flavor: "openeuler"\n'
        "    services:\n"
        '      - "vllm"\n'
    )
    (cand / "pack" / "matrix.yaml").write_text(bad_flavor, encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported flavor"):
        repair_mod.validate_candidate(cand)

    # 5. Invalid, empty, or duplicate platforms fail closed
    for bad_platforms in (
        "    platforms: []\n",
        '    platforms:\n      - "linux/amd64"\n      - "linux/amd64"\n',
        '    platforms:\n      - "windows/amd64"\n',
        '    platforms:\n      - "linux/amd64/v8"\n',
        '    platforms: "linux/amd64"\n',
    ):
        matrix = (
            'rules:\n  - backend: "cuda"\n    services:\n      - "vllm"\n'
            + bad_platforms
        )
        (cand / "pack" / "matrix.yaml").write_text(matrix, encoding="utf-8")
        with pytest.raises(ValueError, match="platforms"):
            repair_mod.validate_candidate(cand)

    # 6. Lowercase arg key, spaces, shell metacharacters, ${...}, and duplicate arg keys
    for bad_arg in (
        "vllm_version=0.36.0",
        "VLLM_VERSION=0.36.0 extra",
        "VLLM_VERSION=${OTHER}",
        "VLLM_VERSION=0.36.0;rm",
        "VLLM_VERSION=0.36.0$(id)",
    ):
        matrix = (
            'rules:\n  - backend: "cuda"\n    services:\n      - "vllm"\n'
            f'    args:\n      - "{bad_arg}"\n'
        )
        (cand / "pack" / "matrix.yaml").write_text(matrix, encoding="utf-8")
        with pytest.raises(ValueError, match="invalid build arg"):
            repair_mod.validate_candidate(cand)

    dup_args = (
        "rules:\n"
        '  - backend: "cuda"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    args:\n"
        '      - "VLLM_VERSION=0.35.0"\n'
        '      - "VLLM_VERSION=0.36.0"\n'
    )
    (cand / "pack" / "matrix.yaml").write_text(dup_args, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate build arg"):
        repair_mod.validate_candidate(cand)


def test_validate_repair_validates_support_records_strictly(
    tmp_path: Path,
) -> None:
    matrix_yaml = (
        "rules:\n"
        '  - backend: "musa"\n'
        "    services:\n"
        '      - "sglang"\n'
        "    platforms:\n"
        '      - "linux/amd64"\n'
        "    args:\n"
        '      - "MUSA_VERSION=4.3.2"\n'
        '      - "SGLANG_VERSION=0.5.7"\n'
        '      - "SGLANG_BASE_IMAGE=registry.example.com/musa/sglang:0.5.7"\n'
    )
    cand = tmp_path / "cand"
    base = tmp_path / "base"
    for root in (cand, base):
        _make_vendor_candidate_tree(root, matrix_yaml)

    # Positive: adding a valid prepared row with major.minor runtime passes
    valid_records = (
        "<!-- runner-support-records:start -->\n"
        "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| hggc | 13.0 | vllm | - | 0.33.0 | - | linux/amd64 | published |\n"
        "| musa | 4.3 | sglang | - | 0.5.7 | - | linux/amd64 | prepared |\n"
        "<!-- runner-support-records:end -->\n"
    )
    (cand / "docs" / "support-records.md").write_text(valid_records, encoding="utf-8")
    repair_mod.validate_candidate(cand, base)

    # 1. Deleting docs/support-records.md fails closed when base_dir has it
    (cand / "docs" / "support-records.md").unlink()
    with pytest.raises(ValueError, match=r"support-records\.md"):
        repair_mod.validate_candidate(cand, base)

    # 2. Malformed prepared row (invalid status / missing plugin / wrong columns) fails closed
    malformed_rows = [
        (
            "<!-- runner-support-records:start -->\n"
            "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| hggc | 13.0 | vllm | - | 0.33.0 | - | linux/amd64 | published |\n"
            "| musa | 4.3 | sglang | - | 0.5.7 | - | linux/amd64 | draft |\n"
            "<!-- runner-support-records:end -->\n"
        ),
        (
            "<!-- runner-support-records:start -->\n"
            "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| hggc | 13.0 | vllm | - | 0.33.0 | - | linux/amd64 | published |\n"
            "| cann | 9.3 | vllm | a3 | 0.35.0 | - | linux/amd64 | prepared |\n"
            "<!-- runner-support-records:end -->\n"
        ),
    ]
    for bad_table in malformed_rows:
        (cand / "docs" / "support-records.md").write_text(bad_table, encoding="utf-8")
        with pytest.raises(ValueError, match="invalid support table"):
            repair_mod.validate_candidate(cand, base)

    # 3. Non-major.minor Runtime (e.g. 4.3.2) fails closed
    bad_runtime = (
        "<!-- runner-support-records:start -->\n"
        "| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| hggc | 13.0 | vllm | - | 0.33.0 | - | linux/amd64 | published |\n"
        "| musa | 4.3.2 | sglang | - | 0.5.7 | - | linux/amd64 | prepared |\n"
        "<!-- runner-support-records:end -->\n"
    )
    (cand / "docs" / "support-records.md").write_text(bad_runtime, encoding="utf-8")
    with pytest.raises(ValueError, match="major\\.minor"):
        repair_mod.validate_candidate(cand, base)


def test_validate_repair_runs_expand_matrix_when_present(
    tmp_path: Path,
) -> None:
    if not (shutil.which("yq") and shutil.which("jq")):
        pytest.skip("yq and jq required for expand_matrix.sh test")

    valid_matrix = (
        "rules:\n"
        '  - backend: "hggc"\n'
        "    services:\n"
        '      - "vllm"\n'
        "    platforms:\n"
        '      - "linux/amd64"\n'
        "    args:\n"
        '      - "HGGC_VERSION=13.0"\n'
        '      - "VLLM_VERSION=0.33.0"\n'
        '      - "VLLM_BASE_IMAGE=registry.example.com/hggc/vllm:0.33.0"\n'
        '  - backend: "hggc"\n'
        "    services:\n"
        '      - "sglang"\n'
        "    platforms:\n"
        '      - "linux/amd64"\n'
        "    args:\n"
        '      - "HGGC_VERSION=13.0"\n'
        '      - "SGLANG_VERSION=0.5.23"\n'
        '      - "SGLANG_BASE_IMAGE=registry.example.com/hggc/sglang:0.5.23"\n'
    )
    cand = tmp_path / "cand"
    _make_vendor_candidate_tree(cand, valid_matrix)
    for script_name in (
        "expand_matrix.sh",
        "resolve_dockerfile.sh",
        "promote_support.py",
    ):
        shutil.copy2(REPO_ROOT / "pack" / script_name, cand / "pack" / script_name)

    # Positive: full candidate with expand_matrix.sh passes for both vllm and sglang
    repair_mod.validate_candidate(cand)

    # Negative: empty VLLM_BASE_IMAGE= on vendor rule is caught by expand_matrix.sh
    empty_base_matrix = valid_matrix.replace(
        "VLLM_BASE_IMAGE=registry.example.com/hggc/vllm:0.33.0",
        "VLLM_BASE_IMAGE=",
    )
    (cand / "pack" / "matrix.yaml").write_text(empty_base_matrix, encoding="utf-8")
    with pytest.raises(ValueError, match="expand_matrix\\.sh"):
        repair_mod.validate_candidate(cand)
