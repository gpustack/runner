"""Behavior tests for .auto-gate slice extraction, repair checks, and workflows."""

from __future__ import annotations

import hashlib
import importlib.util
import json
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
    for wf in ("auto-sync.yml", "auto-gate.yml", "pack.yml"):
        assert lint_mod.main([str(REPO_ROOT / ".github" / "workflows" / wf)]) == 0

    auto_sync_raw = (REPO_ROOT / ".github" / "workflows" / "auto-sync.yml").read_text(
        encoding="utf-8",
    )
    assert "uses: gpustack/loopwright@main" in auto_sync_raw

    auto_gate_raw = (REPO_ROOT / ".github" / "workflows" / "auto-gate.yml").read_text(
        encoding="utf-8",
    )
    assert "uses: gpustack/loopwright@main" in auto_gate_raw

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
            "| backend | service | version | status |\n| --- | --- | --- | --- |\n| cuda | vllm | 0.35.0 | published |\n",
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
        "| backend | service | version | status |\n| --- | --- | --- | --- |\n| cuda | vllm | 0.35.0 | prepared |\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="published rows"):
        repair_mod.validate_candidate(cand, base)
