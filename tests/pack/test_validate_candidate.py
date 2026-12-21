"""Behavior tests for .auto-sync/checks/validate_candidate.py and workflow linting."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from packaging.version import Version

# Subprocess calls invoke fixed git and bash binaries on temporary candidate directories.
# ruff: noqa: S603

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / ".auto-sync" / "checks" / "validate_candidate.py"
LINT_WORKFLOWS_PATH = REPO_ROOT / ".auto-sync" / "checks" / "lint_workflows.py"
SCRIPT_PATH = REPO_ROOT / ".auto-sync" / "checks" / "validate_candidate.sh"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    prev_dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev_dont_write_bytecode
    return module


vc_mod = _load_module("validate_candidate", MODULE_PATH)
lint_workflows = _load_module("lint_workflows", LINT_WORKFLOWS_PATH)

CANDIDATE_COPY_PATHS = (
    ".auto-sync",
    "README.md",
    "docs",
    "gpustack_runner",
    "pack",
)
LARGE_FIXTURE_THRESHOLD_BYTES = 1_048_576


def _copy_fixture_file(src: str, dst: str) -> str:
    src_path = Path(src)
    dst_path = Path(dst)
    if src_path.stat().st_size > LARGE_FIXTURE_THRESHOLD_BYTES:
        dst_path.write_bytes(b"placeholder\n")
        return dst
    return shutil.copy2(src, dst)


def _ignore_copy(_src: str, names: list[str]) -> set[str]:
    return {name for name in names if name in {"__pycache__", ".DS_Store"}}


def _build_candidate_workspace(tmp_path: Path, *, with_git: bool = True) -> Path:
    cand = tmp_path / "candidate"
    cand.mkdir()
    for rel in CANDIDATE_COPY_PATHS:
        src = REPO_ROOT / rel
        dst = cand / rel
        if src.is_dir():
            shutil.copytree(
                src,
                dst,
                symlinks=False,
                ignore=_ignore_copy,
                copy_function=_copy_fixture_file,
            )
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            _copy_fixture_file(str(src), str(dst))

    if with_git:
        git_bin = shutil.which("git")
        assert git_bin is not None
        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test Bot",
            "GIT_AUTHOR_EMAIL": "bot@gpustack.ai",
            "GIT_COMMITTER_NAME": "Test Bot",
            "GIT_COMMITTER_EMAIL": "bot@gpustack.ai",
        }
        subprocess.run([git_bin, "init", "-q"], cwd=cand, env=git_env, check=True)
        subprocess.run([git_bin, "add", "-A"], cwd=cand, env=git_env, check=True)
        subprocess.run(
            [git_bin, "commit", "-q", "-m", "baseline"],
            cwd=cand,
            env=git_env,
            check=True,
        )
    return cand


@pytest.fixture(scope="module")
def baseline_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("candidate_template")
    return _build_candidate_workspace(base, with_git=True)


def _clone_candidate(baseline_template: Path, tmp_path: Path) -> Path:
    cand = tmp_path / "candidate"
    shutil.copytree(baseline_template, cand, symlinks=True)
    return cand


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
            rel_child = item.relative_to(target).as_posix()
            files.append((rel_child, len(data), hashlib.sha256(data).hexdigest()))
    files.sort(key=lambda entry: entry[0])
    tree_hash = hashlib.sha256(b"loopwright.dev/digests/tree/v1\n")
    for rel_child, byte_len, digest_hex in files:
        tree_hash.update(f"{rel_child}\0{byte_len}\0{digest_hex}\n".encode())
    return tree_hash.hexdigest()


def test_instructions_size_budget_and_auto_sync_workflow_pass_lint(
    tmp_path: Path,
) -> None:
    instructions_bytes = (REPO_ROOT / ".auto-sync" / "instructions.md").read_bytes()
    # 26 KiB: the lmcache-ascend input source and its pairing rule need the
    # room over the former 24 KiB ceiling.
    assert len(instructions_bytes) <= 26624
    assert (
        lint_workflows.main(
            [str(REPO_ROOT / ".github" / "workflows" / "auto-sync.yml")],
        )
        == 0
    )

    taskpack = yaml.safe_load(
        (REPO_ROOT / ".auto-sync" / "taskpack.yaml").read_text(encoding="utf-8"),
    )
    assert taskpack["spec"]["baselineAlignment"] == {"policy": "extract-context"}

    memory_index = REPO_ROOT / ".auto-sync" / "memory" / "auto-sync" / "index.json"
    assert memory_index.read_bytes().endswith(b"\n")

    pre_commit = yaml.safe_load(
        (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"),
    )
    eof_hooks = [
        hook
        for repo in pre_commit["repos"]
        for hook in repo.get("hooks", [])
        if hook.get("id") == "end-of-file-fixer"
    ]
    assert len(eof_hooks) == 1
    assert eof_hooks[0].get("exclude") == r"\.patch$"

    lock_data = json.loads(
        (REPO_ROOT / ".auto-sync" / "digests.lock.json").read_text(encoding="utf-8"),
    )
    for entry in lock_data["entries"]:
        actual = _compute_lock_entry_sha256(REPO_ROOT, entry["path"], entry["kind"])
        assert actual == entry["sha256"], f"stale digest lock entry for {entry['path']}"

    drifted_root = tmp_path / "drifted"
    shutil.copytree(
        REPO_ROOT / ".auto-sync" / "checks",
        drifted_root / ".auto-sync" / "checks",
        ignore=_ignore_copy,
    )
    (drifted_root / ".auto-sync" / "checks" / "validate_candidate.sh").write_text(
        "#!/usr/bin/env bash\nexit 1\n",
        encoding="utf-8",
    )
    checks_expected = next(
        e["sha256"] for e in lock_data["entries"] if e["path"] == ".auto-sync/checks"
    )
    assert (
        _compute_lock_entry_sha256(drifted_root, ".auto-sync/checks", "directory")
        != checks_expected
    )


def test_baseline_and_shell_entrypoint_ignore_poisoned_candidate_script(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    assert not (cand / ".claude").exists()
    vc_mod.validate_candidate(cand)

    shutil.rmtree(cand / ".git")
    poisoned = cand / ".auto-sync" / "checks" / "validate_candidate.py"
    poisoned.write_text("import sys; sys.exit(99)\n", encoding="utf-8")

    pycache_dir = REPO_ROOT / ".auto-sync" / "checks" / "__pycache__"
    if pycache_dir.exists():
        shutil.rmtree(pycache_dir)

    bash_bin = shutil.which("bash") or "/bin/bash"
    res = subprocess.run(
        [bash_bin, str(SCRIPT_PATH)],
        cwd=cand,
        env={**os.environ, "LOOPWRIGHT_CANDIDATE_DIR": str(cand)},
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert not pycache_dir.exists()


def test_classify_scope_path_defaults_fail_closed_and_protects_tool_paths(
    baseline_template: Path,
) -> None:
    writable, protected, manifest_protected = vc_mod.load_effective_scope(
        baseline_template,
    )
    assert (
        vc_mod.classify_scope_path(".auto-sync/proposal.json", writable, protected)
        == "protected"
    )
    assert (
        vc_mod.classify_scope_path(
            ".auto-sync/proposal.json",
            writable,
            protected,
            proposal_path=".auto-sync/proposal.json",
        )
        == "writable"
    )
    assert (
        vc_mod.classify_scope_path(
            ".auto-sync/proposal.json/nested.json",
            writable,
            protected,
            proposal_path=".auto-sync/proposal.json",
        )
        == "protected"
    )
    assert (
        vc_mod.classify_scope_path(
            ".auto-sync/instructions.md",
            writable,
            protected,
            proposal_path=".auto-sync/proposal.json",
        )
        == "protected"
    )
    assert (
        vc_mod.classify_scope_path("pack/cuda/Dockerfile.vllm", writable, protected)
        == "writable"
    )
    assert (
        vc_mod.classify_scope_path("pack/cuda/Dockerfile.voxbox", writable, protected)
        == "protected"
    )
    assert (
        vc_mod.classify_scope_path(
            "pack/cann/patches/hixl/001_fix.patch",
            writable,
            protected,
        )
        == "protected"
    )
    # Explicit manifest protection must cover tracked tool paths without relying on engine defaults.
    assert (
        vc_mod.classify_scope_path(".claude/skills", writable, manifest_protected)
        == "protected"
    )
    assert (
        vc_mod.classify_scope_path("AGENTS.md", writable, manifest_protected)
        == "protected"
    )


def test_git_scope_allows_proposal_edit_and_rejects_protected_edits(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)

    proposal_file = cand / ".auto-sync" / "proposal.json"
    orig_proposal = proposal_file.read_text(encoding="utf-8")
    payload = json.loads(orig_proposal)
    payload["summary"] = "Updated proposal summary inside .auto-sync/proposal.json."
    proposal_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    vc_mod.validate_candidate(cand)
    proposal_file.write_text(orig_proposal, encoding="utf-8")

    for protected_rel in (
        ".auto-sync/instructions.md",
        ".auto-sync/taskpack.yaml",
        ".auto-sync/digests.lock.json",
        ".auto-sync/checks/validate_candidate.sh",
        ".auto-sync/memory/.gitkeep",
    ):
        target = cand / protected_rel
        orig_text = target.read_text(encoding="utf-8")
        target.write_text(orig_text + "\n# unauthorized edit\n", encoding="utf-8")
        with pytest.raises(vc_mod.ValidationError, match="modified path is protected"):
            vc_mod.validate_candidate(cand)
        target.write_text(orig_text, encoding="utf-8")

    claude_dir = cand / ".claude"
    claude_dir.mkdir()
    (claude_dir / "settings.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match="modified path is protected"):
        vc_mod.validate_candidate(cand)
    shutil.rmtree(claude_dir)

    agents_file = cand / "AGENTS.md"
    agents_file.write_text("# unauthorized\n", encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match="modified path is protected"):
        vc_mod.validate_candidate(cand)
    agents_file.unlink()

    proposal_file.unlink()
    proposal_file.mkdir()
    (proposal_file / "nested.json").write_text("{}", encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match="modified path is protected"):
        vc_mod.validate_candidate(cand)


def test_control_root_rejects_unexpected_entries_symlinks_and_hardlinks(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")

    extra_file = cand / ".auto-sync" / "extra.json"
    extra_file.write_text("{}", encoding="utf-8")
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"\.auto-sync/ contains unexpected entries",
    ):
        vc_mod.validate_candidate(cand)
    extra_file.unlink()

    proposal_file = cand / ".auto-sync" / "proposal.json"
    outside = tmp_path / "outside.json"
    outside.write_text(proposal_file.read_text(encoding="utf-8"), encoding="utf-8")

    ds_store_link = cand / ".auto-sync" / ".DS_Store"
    ds_store_link.symlink_to(outside)
    with pytest.raises(vc_mod.ValidationError, match="symlink not allowed"):
        vc_mod.validate_candidate(cand)
    ds_store_link.unlink()

    hardlink_target = tmp_path / "hardlinked_proposal.json"
    os.link(proposal_file, hardlink_target)
    with pytest.raises(vc_mod.ValidationError, match="must not be hardlinked"):
        vc_mod.validate_candidate(cand)
    hardlink_target.unlink()

    proposal_file.unlink()
    proposal_file.symlink_to(outside)
    with pytest.raises(vc_mod.ValidationError, match="symlink not allowed"):
        vc_mod.validate_candidate(cand)


def test_proposal_unknown_top_level_keys_and_spoofed_unchanged_versions_rejected(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    proposal_file = cand / ".auto-sync" / "proposal.json"
    original = json.loads(proposal_file.read_text(encoding="utf-8"))

    with_upstreams = {**original, "upstreams": {"vllm": "v0.34.0"}}
    proposal_file.write_text(
        json.dumps(with_upstreams, indent=2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match="unknown top-level keys"):
        vc_mod.validate_candidate(cand)

    raw_subs = original.get("subscriptions")
    sub_items = (
        list(raw_subs.items())
        if isinstance(raw_subs, dict)
        else [(item["subscription"], item) for item in raw_subs]
    )
    spoof_upstream = "vllm"
    for sub_id, entry in sub_items:
        if entry.get("status") not in {"ready", "unchanged"}:
            continue
        target_ver = (
            entry.get("plugin_version")
            if sub_id == "cann/vllm"
            else entry.get("engine_version")
        )
        if target_ver is not None:
            spoof_upstream = (
                "vllm-ascend" if sub_id == "cann/vllm" else sub_id.split("/", 1)[1]
            )
            break

    spoofed_versions = {
        **original,
        "versions": {**(original.get("versions") or {}), spoof_upstream: "v9999.0.0"},
    }
    proposal_file.write_text(
        json.dumps(spoofed_versions, indent=2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match="does not match"):
        vc_mod.validate_candidate(cand)


def test_proposal_versions_accepts_lmcache_ascend_and_rejects_unknown_upstream(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    proposal_file = cand / ".auto-sync" / "proposal.json"
    original = json.loads(proposal_file.read_text(encoding="utf-8"))

    # Positive: lmcache-ascend is a known upstream with no stability rule,
    # so a plain version string is accepted alongside the engine upstreams.
    with_lmcache_ascend = {
        **original,
        "versions": {
            **(original.get("versions") or {}),
            "lmcache-ascend": "0.5.9",
        },
    }
    proposal_file.write_text(
        json.dumps(with_lmcache_ascend, indent=2) + "\n",
        encoding="utf-8",
    )
    vc_mod.validate_candidate(cand)

    # Negative: an unregistered upstream key is rejected.
    with_unknown = {
        **with_lmcache_ascend,
        "versions": {
            **with_lmcache_ascend["versions"],
            "unknown-upstream": "0.5.9",
        },
    }
    proposal_file.write_text(
        json.dumps(with_unknown, indent=2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"versions has unknown upstream key: 'unknown-upstream'",
    ):
        vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "mutator, expected_match",
    [
        (
            lambda data: data["spec"]["scope"].__setitem__(
                "writable",
                [".auto-sync/proposal.json", ".AUTO-SYNC", "pack/matrix.yaml"],
            ),
            r"writable path '\.AUTO-SYNC' lives inside protected path '\.auto-sync'",
        ),
        (
            lambda data: data["spec"]["scope"].__setitem__(
                "protected",
                [*data["spec"]["scope"]["protected"], ".AUTO-SYNC/PROPOSAL.JSON"],
            ),
            r"spec\.proposal\.path '\.auto-sync/proposal\.json' overlaps protected path '\.AUTO-SYNC/PROPOSAL\.JSON'",
        ),
        (
            lambda data: data["spec"]["scope"].__setitem__(
                "writable",
                ["pack/matrix.yaml"],
            ),
            r"control-root spec\.proposal\.path '\.auto-sync/proposal\.json' requires an exact entry",
        ),
        (
            lambda data: (
                data["spec"]["proposal"].__setitem__(
                    "path",
                    ".auto-sync/instructions.md",
                ),
                data["spec"]["scope"].__setitem__(
                    "writable",
                    [".auto-sync/instructions.md", "pack/matrix.yaml"],
                ),
            ),
            r"spec\.proposal\.path '\.auto-sync/instructions\.md' overlaps protected path",
        ),
        (
            lambda data: data["spec"]["scope"].__setitem__(
                "writable",
                [".auto-sync/proposal.json", "pack/cuda"],
            ),
            r"directory writable path 'pack/cuda' must use explicit 'pack/cuda/\*\*'",
        ),
        (
            lambda data: data["spec"]["scope"].__setitem__(
                "protected",
                ["pack/cann/patches/hixl"],
            ),
            r"directory protected path 'pack/cann/patches/hixl' must use explicit 'pack/cann/patches/hixl/\*\*'",
        ),
    ],
)
def test_invalid_taskpack_scope_configs_are_rejected(
    baseline_template: Path,
    tmp_path: Path,
    mutator: object,
    expected_match: str,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    taskpack_path = cand / ".auto-sync" / "taskpack.yaml"
    manifest = yaml.safe_load(taskpack_path.read_text(encoding="utf-8"))
    assert callable(mutator)
    mutator(manifest)
    taskpack_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(vc_mod.ValidationError, match=expected_match):
        vc_mod.load_effective_scope(cand)


def test_bare_outside_writable_dir_and_missing_writable_protected_file_are_rejected(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    taskpack_path = cand / ".auto-sync" / "taskpack.yaml"
    manifest = yaml.safe_load(taskpack_path.read_text(encoding="utf-8"))

    (cand / ".claude").mkdir()
    manifest["spec"]["scope"]["protected"] = [".claude"]
    taskpack_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False),
        encoding="utf-8",
    )
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"directory protected path '\.claude' must use explicit '\.claude/\*\*'",
    ):
        vc_mod.load_effective_scope(cand)

    manifest["spec"]["scope"]["protected"] = [
        ".claude/**",
        "pack/cuda/Dockerfile.voxbox",
    ]
    taskpack_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False),
        encoding="utf-8",
    )
    (cand / "pack" / "cuda" / "Dockerfile.voxbox").unlink()
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"protected path missing from candidate: pack/cuda/Dockerfile\.voxbox",
    ):
        vc_mod.load_effective_scope(cand)


def test_memory_store_validation_accepts_valid_and_rejects_corrupt_or_forbidden_files(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    entry_id = "entry.run-1.check.runner-static-checks"
    digest_hex = "a" * 64
    entry = {"id": entry_id, "claim": "Verified static checks on main."}
    taskpack_dir = cand / ".auto-sync" / "memory" / "auto-sync"
    if taskpack_dir.exists():
        shutil.rmtree(taskpack_dir)
    entries_dir = taskpack_dir / "entries"
    entries_dir.mkdir(parents=True, exist_ok=True)
    index_payload = {
        "version": 1,
        "taskpack": "auto-sync",
        "repository": "gpustack/runner",
        "entries": [entry],
        "retired": [],
        "storeDigest": {"algorithm": "sha256", "hex": digest_hex},
    }
    (taskpack_dir / "index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    entry_path = entries_dir / f"{entry_id}.md"
    entry_text = f"---\n{json.dumps(entry, sort_keys=True)}\n---\n\nVerified.\n"
    entry_path.write_text(entry_text, encoding="utf-8")
    vc_mod.validate_candidate(cand)

    for bad_name in (".cas.lock", "run.json", "ledger.sqlite", "active-snapshot.md"):
        bad_file = taskpack_dir / bad_name
        bad_file.write_text("bad\n", encoding="utf-8")
        with pytest.raises(vc_mod.ValidationError):
            vc_mod.validate_candidate(cand)
        bad_file.unlink()

    orphan = entries_dir / "orphan.md"
    orphan.write_text('---\n{"id":"orphan"}\n---\n\norphan\n', encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match=r"do not match index\.json"):
        vc_mod.validate_candidate(cand)
    orphan.unlink()

    entry_path.write_text("missing frontmatter\n", encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match="front-matter"):
        vc_mod.validate_candidate(cand)
    entry_path.write_text(entry_text, encoding="utf-8")
    vc_mod.validate_candidate(cand)


def test_loopwright_base_dir_enforces_scope_and_published_rows_without_git(
    baseline_template: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_snap = tmp_path / "base"
    shutil.copytree(baseline_template, base_snap, symlinks=True)
    shutil.rmtree(base_snap / ".git")

    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    monkeypatch.setenv("LOOPWRIGHT_BASE_DIR", str(base_snap))
    vc_mod.validate_candidate(cand)

    voxbox = cand / "pack" / "cuda" / "Dockerfile.voxbox"
    orig_voxbox = voxbox.read_text(encoding="utf-8")
    same_len_voxbox = ("#" if orig_voxbox[0] != "#" else " ") + orig_voxbox[1:]
    voxbox.write_text(same_len_voxbox, encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match="modified path is protected"):
        vc_mod.validate_candidate(cand)
    voxbox.write_text(orig_voxbox, encoding="utf-8")

    support_records = cand / "docs" / "support-records.md"
    lines = support_records.read_text(encoding="utf-8").splitlines()
    first_pub = next(r for r in lines if "| published |" in r)
    dropped = [line for line in lines if line != first_pub]
    support_records.write_text("\n".join(dropped) + "\n", encoding="utf-8")
    with pytest.raises(
        vc_mod.ValidationError,
        match="deleted or altered existing published row",
    ):
        vc_mod.validate_candidate(cand)


def test_ready_subscription_allows_published_record_and_rejects_missing_prepared(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    def _pin_ready(cand: Path) -> None:
        # The live proposal tracks the synced catalog; pin the ready state under
        # test so the fixture does not depend on the published history.
        proposal_path = cand / ".auto-sync" / "proposal.json"
        proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
        proposal["subscriptions"]["cuda/vllm"]["status"] = "ready"
        proposal_path.write_text(
            json.dumps(proposal, indent=2) + "\n",
            encoding="utf-8",
        )

    def _drop_support_row(cand: Path, engine: str, service: str = "vllm") -> None:
        support_records = cand / "docs" / "support-records.md"
        lines = support_records.read_text(encoding="utf-8").splitlines()
        filtered = [
            line
            for line in lines
            if not (
                "| cuda |" in line
                and f"| {service} |" in line
                and f"| {engine} |" in line
            )
        ]
        support_records.write_text("\n".join(filtered) + "\n", encoding="utf-8")

    def _catalog_rows(cand: Path) -> list[dict[str, object]]:
        catalog_path = cand / "gpustack_runner" / "runner.py.json"
        return json.loads(catalog_path.read_text(encoding="utf-8"))

    def _write_catalog(cand: Path, catalog: list[dict[str, object]]) -> None:
        catalog_path = cand / "gpustack_runner" / "runner.py.json"
        catalog_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")

    # Baseline on main carries the ready subscription with its prepared row.
    cand = _clone_candidate(baseline_template, tmp_path / "baseline")
    shutil.rmtree(cand / ".git")
    _pin_ready(cand)
    vc_mod.validate_candidate(cand)

    ready_engine = str(
        json.loads(
            (cand / ".auto-sync" / "proposal.json").read_text(encoding="utf-8"),
        )["subscriptions"]["cuda/vllm"]["engine_version"],
    )

    # With a measured published catalog row for the ready engine but no
    # support row, the gate accepts either 'prepared' or 'published'.
    cand = _clone_candidate(baseline_template, tmp_path / "published_catalog")
    shutil.rmtree(cand / ".git")
    _pin_ready(cand)
    catalog = _catalog_rows(cand)
    measured = next(
        (
            dict(item, service_version=ready_engine)
            for item in catalog
            if item.get("backend") == "cuda"
            and item.get("service") == "vllm"
            and item.get("service_version") == "0.34.0"
        ),
        None,
    )
    assert measured is not None, "fixture needs a cuda/vllm catalog row to clone"
    _write_catalog(cand, [*catalog, measured])
    _drop_support_row(cand, ready_engine)
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"requires at least one 'prepared' or 'published' row",
    ):
        vc_mod.validate_candidate(cand)

    # Without the measured row the engine is unmeasured, so only a 'prepared'
    # support row satisfies the ready gate.
    cand = _clone_candidate(baseline_template, tmp_path / "no_catalog")
    shutil.rmtree(cand / ".git")
    _pin_ready(cand)
    # The pack run may have already measured and promoted this engine; strip
    # its catalog rows so the unmeasured state is the fixture's own.
    _write_catalog(
        cand,
        [
            item
            for item in _catalog_rows(cand)
            if not (
                item.get("backend") == "cuda"
                and item.get("service") == "vllm"
                and item.get("service_version") == ready_engine
            )
        ],
    )
    _drop_support_row(cand, ready_engine)
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"requires at least one 'prepared' row",
    ):
        vc_mod.validate_candidate(cand)

    # The latest measured published row cannot be dropped, whichever engine
    # currently holds that title. A subscription without a ready engine is the
    # deterministic trigger: a pack run may promote the ready engine's row,
    # which makes the ready gate answer first for that subscription instead.
    measured_engines = [
        item.get("service_version")
        for item in _catalog_rows(baseline_template)
        if item.get("backend") == "cuda" and item.get("service") == "sglang"
    ]
    assert measured_engines, "fixture needs measured cuda/sglang catalog rows"
    latest_engine = str(max(measured_engines, key=lambda v: Version(str(v))))
    cand = _clone_candidate(baseline_template, tmp_path / "published_history")
    shutil.rmtree(cand / ".git")
    _drop_support_row(cand, latest_engine, service="sglang")
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"latest measured published support record missing",
    ):
        vc_mod.validate_candidate(cand)


def test_cann_recipe_must_carry_hixl_datadist_pairing_gate(
    baseline_template: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_snap = tmp_path / "base"
    shutil.copytree(baseline_template, base_snap, symlinks=True)

    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    monkeypatch.setenv("LOOPWRIGHT_BASE_DIR", str(base_snap))

    # The recipe replaces the hixl host library and carries the build-time
    # pairing gate, so the candidate validates.
    vc_mod.validate_candidate(cand)

    # Dropping the pairing gate while still replacing the host library
    # ships the 9.3.0-line failure it exists to catch: a pin older than the
    # base image's CANN build omits symbols the image's datadist needs.
    dockerfile = cand / "pack" / "cann" / "Dockerfile.vllm"
    text = dockerfile.read_text(encoding="utf-8")
    dockerfile.write_text(
        text.replace("HIXL_DATADIST_MISMATCH", "HIXL_PAIRING_CHECK_REMOVED"),
        encoding="utf-8",
    )
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"carries no symbol-pairing gate",
    ):
        vc_mod.validate_candidate(cand)


def test_recipe_gaining_router_must_reconcile_published_lines(
    baseline_template: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A baseline whose cann recipe predates the router, as the line was
    # before the router install entered pack/cann/Dockerfile.vllm.
    base_snap = tmp_path / "base"
    shutil.copytree(baseline_template, base_snap, symlinks=True)
    for rel in (
        "pack/cann/Dockerfile.vllm",
        "pack/cann/Dockerfile.vllm.openeuler",
    ):
        base_dockerfile = base_snap / rel
        base_dockerfile.write_text(
            base_dockerfile.read_text(encoding="utf-8").replace(
                "vllm-router==",
                "router-removed==",
            ),
            encoding="utf-8",
        )

    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    monkeypatch.setenv("LOOPWRIGHT_BASE_DIR", str(base_snap))

    # Attribution sources: the matrix builds the current line, and router
    # post operations cover the lines they re-ship.
    built = vc_mod._matrix_vllm_lines(  # noqa: SLF001 - fixture mirrors the gate's attribution source.
        cand,
        "pack/matrix.yaml",
    )
    patched = vc_mod._post_operation_router_lines(  # noqa: SLF001 - fixture mirrors the gate's attribution source.
        cand,
    )
    assert ("cann", "0.34.0") in built
    assert ("cann", "0.32.0") in patched
    assert ("cuda", "0.27.1") in patched

    gaps = {
        line
        for line in vc_mod._published_vllm_lines(  # noqa: SLF001 - fixture mirrors the gate's attribution source.
            cand,
        )
        if line[0] == "cann" and line not in built and line not in patched
    }
    assert gaps, "the rejection below requires at least one unattributed line"

    # A candidate that introduces the router while published lines stay
    # unattributed fails validation instead of shipping images the router
    # cannot run on.
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"newly installs vllm-router, but published non-deprecated line",
    ):
        vc_mod.validate_candidate(cand)

    # Rebuilding the unattributed lines through the matrix reconciles the
    # candidate; pack/matrix.yaml is a writable attribution source.
    matrix_path = cand / "pack" / "matrix.yaml"
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    matrix["rules"].extend(
        {
            "backend": "cann",
            "services": ["vllm"],
            "args": ["CANN_VERSION=9.2", f"VLLM_VERSION={version}"],
        }
        for _, version in sorted(gaps)
    )
    matrix_path.write_text(
        yaml.safe_dump(matrix, sort_keys=False),
        encoding="utf-8",
    )
    vc_mod.validate_candidate(cand)


def test_matrix_vllm_lines_skips_malformed_args_without_crashing(
    tmp_path: Path,
) -> None:
    # Post operation matrices are not schema-validated upstream; a malformed
    # args field must skip the rule instead of raising an unhandled TypeError
    # out of the validator.
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        "rules:\n"
        "- backend: cann\n"
        "  services: [vllm]\n"
        "  args: 5\n"
        "- backend: cuda\n"
        "  services: [vllm]\n"
        "  args: VLLM_VERSION=0.34.0\n"
        "- backend: rocm\n"
        "  services: [vllm]\n"
        "  args:\n"
        "  - VLLM_VERSION=0.34.0\n",
        encoding="utf-8",
    )
    lines = vc_mod._matrix_vllm_lines(  # noqa: SLF001 - locks the malformed-args guard.
        tmp_path,
        "matrix.yaml",
    )
    assert lines == {("rocm", "0.34.0")}


def test_router_reconciliation_does_not_false_trigger_when_openeuler_recipe_is_newly_added(
    baseline_template: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Baseline already ships vllm-router in pack/cann/Dockerfile.vllm but predates
    # pack/cann/Dockerfile.vllm.openeuler; adding the openEuler recipe must not
    # trigger router reconciliation for historical published lines.
    base_snap = tmp_path / "base"
    shutil.copytree(baseline_template, base_snap, symlinks=True)
    shutil.rmtree(base_snap / ".git")
    (base_snap / "pack" / "cann" / "Dockerfile.vllm.openeuler").unlink()

    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    monkeypatch.setenv("LOOPWRIGHT_BASE_DIR", str(base_snap))

    vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "backend, services, bad_flavor",
    [
        ("cann", ["vllm"], 123),
        ("cann", ["vllm"], None),
        ("cann", ["vllm"], True),
        ("cann", ["vllm"], ""),
        ("cann", ["vllm"], "openEuler"),
        ("cann", ["vllm"], " openeuler"),
        ("cann", ["vllm"], "openeuler\n"),
        ("cann", ["vllm"], "../openeuler"),
        ("cann", ["vllm"], "debian"),
        ("cann", ["sglang"], "openeuler"),
        ("cuda", ["vllm"], "openeuler"),
        ("cann", ["vllm", "sglang"], "openeuler"),
    ],
)
def test_matrix_flavor_validation_rejects_invalid_and_unsupported_values(
    baseline_template: Path,
    tmp_path: Path,
    backend: str,
    services: list[str],
    bad_flavor: object,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    matrix_path = cand / "pack" / "matrix.yaml"
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    matrix["rules"].append(
        {
            "backend": backend,
            "flavor": bad_flavor,
            "services": services,
        },
    )
    matrix_path.write_text(
        yaml.safe_dump(matrix, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(vc_mod.ValidationError, match=r"flavor"):
        vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "rule_index, mutator, expected_match",
    [
        (
            0,
            lambda rule: rule.pop("flavor", None),
            r"950.*openeuler|flavor",
        ),
        (
            0,
            lambda rule: rule.__setitem__(
                "args",
                [
                    "CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"950.*-openeuler",
        ),
        (
            0,
            lambda rule: (
                rule.pop("flavor", None),
                rule.__setitem__(
                    "args",
                    [
                        "CANN_ARCHS=a5" if a.startswith("CANN_ARCHS=") else a
                        for a in rule["args"]
                    ],
                ),
            ),
            r"950.*openeuler|flavor",
        ),
        (
            1,
            lambda rule: rule.__setitem__("flavor", "openeuler"),
            r"non-950|must omit flavor",
        ),
        (
            1,
            lambda rule: rule.__setitem__(
                "args",
                [
                    "CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3-openeuler"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"-openeuler",
        ),
        (
            2,
            lambda rule: (
                rule.__setitem__("flavor", "openeuler"),
                rule.__setitem__(
                    "args",
                    [
                        "CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler"
                        if a.startswith("CANN_BASE_IMAGE=")
                        else a
                        for a in rule["args"]
                    ],
                ),
            ),
            r"non-950|must omit flavor",
        ),
        (
            0,
            lambda rule: rule.__setitem__(
                "args",
                [
                    "CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"-a5-openeuler|-950-openeuler",
        ),
        (
            0,
            lambda rule: rule.__setitem__(
                "args",
                [
                    "CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3-openeuler"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"-a5-openeuler|-950-openeuler",
        ),
        (
            0,
            lambda rule: rule.__setitem__(
                "args",
                [
                    "CANN_ARCHS=a5" if a.startswith("CANN_ARCHS=") else a
                    for a in rule["args"]
                ],
            ),
            r"canonical lowercase",
        ),
        (
            0,
            lambda rule: (
                rule.pop("flavor", None),
                rule.__setitem__(
                    "args",
                    [
                        "CANN_ARCHS=a5/950"
                        if a.startswith("CANN_ARCHS=")
                        else (
                            "CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5"
                            if a.startswith("CANN_BASE_IMAGE=")
                            else a
                        )
                        for a in rule["args"]
                    ],
                ),
            ),
            r"unknown CANN_ARCHS",
        ),
        (
            1,
            lambda rule: rule.__setitem__(
                "args",
                [
                    "CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"must not reference 950/a5",
        ),
        (
            3,
            lambda rule: rule.__setitem__(
                "args",
                [
                    "CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-310p-openeuler"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"-openeuler",
        ),
    ],
)
def test_cann_vllm_os_policy_rejects_mismatched_950_and_non_950_rules(
    baseline_template: Path,
    tmp_path: Path,
    rule_index: int,
    mutator: object,
    expected_match: str,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    matrix_path = cand / "pack" / "matrix.yaml"
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    assert callable(mutator)
    mutator(matrix["rules"][rule_index])
    matrix_path.write_text(
        yaml.safe_dump(matrix, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(vc_mod.ValidationError, match=expected_match):
        vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "old_line, new_line",
    [
        (
            "ARG VLLM_OMNI_COMMIT=06a28821a7f72bdb436c3df656b10f67fded0846",
            "ARG VLLM_OMNI_COMMIT=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ),
        (
            "ARG VLLM_OMNI_COMMIT=06a28821a7f72bdb436c3df656b10f67fded0846",
            "",
        ),
        (
            "ARG VLLM_MOONCAKE_VERSION=0.3.14.post1",
            "ARG VLLM_MOONCAKE_VERSION=0.3.14",
        ),
        (
            "ARG VLLM_HIXL_COMMIT=cf8617188bbcc48e5eeca27572ea27bb80622da4",
            "ARG VLLM_HIXL_COMMIT=1111111111111111111111111111111111111111",
        ),
        (
            "ARG VLLM_ROUTER_VERSION=0.1.17",
            "ARG VLLM_ROUTER_VERSION=0.1.16",
        ),
        (
            "ARG VLLM_LMCACHE_VERSION=",
            "ARG VLLM_LMCACHE_VERSION=0.5.6",
        ),
        (
            "ARG PYTHON_VERSION=3.12",
            "ARG PYTHON_VERSION=3.11",
        ),
        (
            "ARG CANN_VERSION=9.3.0",
            "ARG CANN_VERSION=9.2.1",
        ),
        (
            "ARG VLLM_VERSION=0.34.0",
            "ARG VLLM_VERSION=0.33.0",
        ),
        (
            "ARG VLLM_TORCH_VERSION=2.10.0",
            "ARG VLLM_TORCH_VERSION=2.9.0",
        ),
        (
            "ARG VLLM_LMCACHE_ASCEND_VERSION=",
            "ARG VLLM_LMCACHE_ASCEND_VERSION=0.5.9",
        ),
    ],
)
def test_cann_vllm_shared_arg_drift_rejected(
    baseline_template: Path,
    tmp_path: Path,
    old_line: str,
    new_line: str,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    dockerfile = cand / "pack" / "cann" / "Dockerfile.vllm.openeuler"
    text = dockerfile.read_text(encoding="utf-8")
    assert old_line in text
    dockerfile.write_text(text.replace(old_line, new_line, 1), encoding="utf-8")

    with pytest.raises(vc_mod.ValidationError, match=r"ARG|parity|must match"):
        vc_mod.validate_candidate(cand)


def test_cann_vllm_ray_patch_and_hixl_parity_rejects_drift(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    dockerfile = cand / "pack" / "cann" / "Dockerfile.vllm.openeuler"
    orig = dockerfile.read_text(encoding="utf-8")

    # Ray client pin drift
    dockerfile.write_text(
        orig.replace("ray[client]>=2.47.1,<=2.48.0", "ray[client]==2.47.1", 1),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"ray"):
        vc_mod.validate_candidate(cand)

    # Ray default pin drift
    dockerfile.write_text(
        orig.replace("ray[default]>=2.47.1,<=2.48.0", "ray[default]==2.47.1", 1),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"ray"):
        vc_mod.validate_candidate(cand)

    # Patch hook drift
    dockerfile.write_text(
        orig.replace(
            "/workspace/patches/vllm_omni/*.patch",
            "/workspace/no_patches/*.patch",
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"patch"):
        vc_mod.validate_candidate(cand)

    # Missing HIXL pairing gate in openEuler recipe
    dockerfile.write_text(
        orig.replace("HIXL_DATADIST_MISMATCH", "HIXL_PAIRING_CHECK_REMOVED"),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"carries no symbol-pairing gate"):
        vc_mod.validate_candidate(cand)


def test_ray_pins_must_be_stable_rejects_prereleases(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    # Positive: the recorded stable ray holds pass unchanged.
    cand = _clone_candidate(baseline_template, tmp_path / "baseline")
    shutil.rmtree(cand / ".git")
    vc_mod.validate_candidate(cand)

    # Negative: a prerelease RAY_VERSION heredoc pin is rejected.
    cand = _clone_candidate(baseline_template, tmp_path / "cuda_prerelease")
    shutil.rmtree(cand / ".git")
    dockerfile = cand / "pack" / "cuda" / "Dockerfile.vllm"
    text = dockerfile.read_text(encoding="utf-8")
    assert "RAY_VERSION=2.56.1" in text
    dockerfile.write_text(
        text.replace("RAY_VERSION=2.56.1", "RAY_VERSION=2.58.2rc0", 1),
        encoding="utf-8",
    )
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"ray pin '2\.58\.2rc0' must be a stable release",
    ):
        vc_mod.validate_candidate(cand)

    # Negative: a prerelease bound in the CANN inline range is rejected on
    # both flavor Dockerfiles, which must stay in lockstep.
    cand = _clone_candidate(baseline_template, tmp_path / "cann_prerelease")
    shutil.rmtree(cand / ".git")
    for rel in ("pack/cann/Dockerfile.vllm", "pack/cann/Dockerfile.vllm.openeuler"):
        dockerfile = cand / rel
        text = dockerfile.read_text(encoding="utf-8")
        assert "ray[client]>=2.47.1,<=2.48.0" in text
        assert "ray[default]>=2.47.1,<=2.48.0" in text
        dockerfile.write_text(
            text.replace("<=2.48.0", "<=2.49.0rc1"),
            encoding="utf-8",
        )
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"ray pin '2\.49\.0rc1' must be a stable release",
    ):
        vc_mod.validate_candidate(cand)


def test_ray_canonical_package_key_accepted_and_alias_names_rejected(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    def _mutate_ray_package(proposal: object, name: str, version: str) -> None:
        raw_subs = proposal["subscriptions"]  # type: ignore[index]
        subs = (
            [("cuda/vllm", raw_subs["cuda/vllm"])]
            if isinstance(raw_subs, dict)
            else [
                (item.get("subscription"), item)
                for item in raw_subs
                if item.get("subscription") == "cuda/vllm"
            ]
        )
        assert subs, "cuda/vllm subscription missing from baseline proposal"
        _, entry_container = subs[0]
        packages = entry_container["packages"]
        ray_entries = [p for p in packages if p.get("name") == "ray"]
        assert ray_entries, "baseline proposal must carry the real ray entry"
        ray_entries[0]["name"] = name
        ray_entries[0]["version"] = version

    def _write(cand: Path, name: str, version: str) -> None:
        proposal_file = cand / ".auto-sync" / "proposal.json"
        proposal = json.loads(proposal_file.read_text(encoding="utf-8"))
        _mutate_ray_package(proposal, name, version)
        proposal_file.write_text(
            json.dumps(proposal, indent=2) + "\n",
            encoding="utf-8",
        )

    # Positive: the baseline's real ray entry (canonical key, stable
    # version) validates as-is.
    cand = _clone_candidate(baseline_template, tmp_path / "canonical_ray")
    shutil.rmtree(cand / ".git")
    vc_mod.validate_candidate(cand)

    # Negative: a distribution alias is not a canonical key.
    cand = _clone_candidate(baseline_template, tmp_path / "alias_name")
    shutil.rmtree(cand / ".git")
    _write(cand, "ray-core", "2.56.1")
    with pytest.raises(vc_mod.ValidationError, match=r"unknown package name"):
        vc_mod.validate_candidate(cand)

    # Negative: a prerelease ray version is never whitelisted in
    # pack/prereleases.yaml.
    cand = _clone_candidate(baseline_template, tmp_path / "prerelease_version")
    shutil.rmtree(cand / ".git")
    _write(cand, "ray", "2.62.0rc0")
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"prerelease .* is not whitelisted",
    ):
        vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "rel_dockerfile",
    [
        "pack/cuda/Dockerfile.vllm",
        "pack/rocm/Dockerfile.vllm",
        "pack/cann/Dockerfile.vllm",
        "pack/cann/Dockerfile.vllm.openeuler",
    ],
)
def test_vllm_fastokens_lockstep_rejects_drift_across_all_four_dockerfiles(
    baseline_template: Path,
    tmp_path: Path,
    rel_dockerfile: str,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    dockerfile = cand / rel_dockerfile
    text = dockerfile.read_text(encoding="utf-8")
    assert "fastokens==0.3.6" in text
    dockerfile.write_text(
        text.replace("fastokens==0.3.6", "fastokens==0.3.5", 1),
        encoding="utf-8",
    )

    with pytest.raises(vc_mod.ValidationError, match=r"fastokens"):
        vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "old_text, new_text, expected_match",
    [
        (
            "ARG CANN_ARCHS=950",
            "ARG CANN_ARCHS=910b",
            r"CANN_ARCHS.*950",
        ),
        (
            "ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler",
            "ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5",
            r"-openeuler",
        ),
        (
            "dnf clean all",
            "apt-get update && dnf clean all",
            r"apt-get|dpkg",
        ),
        (
            "dnf clean all",
            "dpkg-reconfigure tzdata && dnf clean all",
            r"apt-get|dpkg",
        ),
        (
            "dnf clean all",
            "apt install -y curl && dnf clean all",
            r"apt|dpkg|update-alternatives",
        ),
        (
            "dnf clean all",
            "update-alternatives --list python && dnf clean all",
            r"apt|dpkg|update-alternatives",
        ),
        (
            "ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler",
            "ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler",
            r"-a5-openeuler|-950-openeuler",
        ),
        (
            "export LD_PRELOAD=/usr/lib64/libjemalloc.so.2:\\${LD_PRELOAD}",
            "export LD_PRELOAD=/usr/lib/$(uname -m)-linux-gnu/libjemalloc.so.2:\\${LD_PRELOAD}",
            r"LD_PRELOAD|jemalloc",
        ),
    ],
)
def test_cann_openeuler_dockerfile_sanity_rejects_bad_defaults_and_debian_tools(
    baseline_template: Path,
    tmp_path: Path,
    old_text: str,
    new_text: str,
    expected_match: str,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    dockerfile = cand / "pack" / "cann" / "Dockerfile.vllm.openeuler"
    text = dockerfile.read_text(encoding="utf-8")
    assert old_text in text
    dockerfile.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")

    with pytest.raises(vc_mod.ValidationError, match=expected_match):
        vc_mod.validate_candidate(cand)


def test_cann_openeuler_comment_and_bypass_hardening(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    ubuntu_df = cand / "pack" / "cann" / "Dockerfile.vllm"
    oe_df = cand / "pack" / "cann" / "Dockerfile.vllm.openeuler"
    orig_ubuntu = ubuntu_df.read_text(encoding="utf-8")
    orig_oe = oe_df.read_text(encoding="utf-8")

    # Positive: a `#` comment mentioning apt-get must NOT trigger false rejection.
    oe_df.write_text(
        orig_oe.replace(
            "# Tools",
            "# Tools: openEuler uses dnf instead of apt-get or dpkg",
            1,
        ),
        encoding="utf-8",
    )
    vc_mod.validate_candidate(cand)

    # Commented-out HIXL mismatch line must be rejected.
    oe_df.write_text(
        orig_oe.replace(
            'echo "HIXL_DATADIST_MISMATCH:',
            '# echo "HIXL_DATADIST_MISMATCH:',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"symbol-pairing gate"):
        vc_mod.validate_candidate(cand)

    # Commented-out patch hook must be rejected.
    oe_df.write_text(
        orig_oe.replace(
            "&& for f in /workspace/patches/vllm_omni/*.patch;",
            "# && for f in /workspace/patches/vllm_omni/*.patch;",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"patch"):
        vc_mod.validate_candidate(cand)

    # Trailing inline comment bypass on fastokens must be rejected.
    oe_df.write_text(
        orig_oe.replace(
            "fastokens==0.3.6",
            "fastokens>=0.1.0 # fastokens==0.3.6",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"fastokens"):
        vc_mod.validate_candidate(cand)

    # Quoted RAY_VERSION drift across CANN recipes must be rejected.
    ubuntu_df.write_text(
        orig_ubuntu.replace(
            "ray[client]>=2.47.1,<=2.48.0\nray[default]>=2.47.1,<=2.48.0",
            'RAY_VERSION="2.54.0"\nray[client]==${RAY_VERSION}\nray[default]==${RAY_VERSION}',
            1,
        ),
        encoding="utf-8",
    )
    oe_df.write_text(
        orig_oe.replace(
            "ray[client]>=2.47.1,<=2.48.0\nray[default]>=2.47.1,<=2.48.0",
            'RAY_VERSION="2.48.0"\nray[client]==${RAY_VERSION}\nray[default]==${RAY_VERSION}',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"ray"):
        vc_mod.validate_candidate(cand)
    ubuntu_df.write_text(orig_ubuntu, encoding="utf-8")

    # Deleting vllm-router install step while keeping ARG VLLM_ROUTER_VERSION must be rejected.
    oe_df.write_text(
        orig_oe.replace(
            "vllm-router==${VLLM_ROUTER_VERSION}",
            "true",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"vllm-router"):
        vc_mod.validate_candidate(cand)

    # Non-ready CANN_BASE_IMAGE plugin version drift between CANN recipes must be rejected.
    oe_df.write_text(
        orig_oe.replace(
            "ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler",
            "ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.30.0.post2-a5-openeuler",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"plugin version parity"):
        vc_mod.validate_candidate(cand)

    # Post-FROM stage ARG override must be rejected.
    oe_df.write_text(
        orig_oe.replace(
            "ARG VLLM_HIXL_COMMIT\n",
            "ARG VLLM_HIXL_COMMIT=1111111111111111111111111111111111111111\n",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"after FROM"):
        vc_mod.validate_candidate(cand)
    oe_df.write_text(orig_oe, encoding="utf-8")

    # Positive: flavored rule omitting CANN_ARCHS/CANN_BASE_IMAGE falls back to Dockerfile.vllm.openeuler defaults.
    matrix_path = cand / "pack" / "matrix.yaml"
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    matrix["rules"][0]["args"] = [
        a
        for a in matrix["rules"][0]["args"]
        if not a.startswith(("CANN_ARCHS=", "CANN_BASE_IMAGE="))
    ]
    matrix_path.write_text(
        yaml.safe_dump(matrix, sort_keys=False),
        encoding="utf-8",
    )
    vc_mod.validate_candidate(cand)
