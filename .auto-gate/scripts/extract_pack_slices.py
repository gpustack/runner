#!/usr/bin/env python3
"""
Deterministically derive Pack (backend, target) slices from a merged PR diff.

Invoked by Loopwright TaskpackSuite `spec.outputs.slices` (`kind: script`) with
stripped environment and JSON stdin:
  {"version": 1, "changedFiles": [...], "repository": "...",
   "baseRevision": "...", "mergeCommitSha": "..."}

Prints a deterministic JSON array of `{"backend": ..., "target": ...}` objects
matching `.github/workflows/pack.yml` workflow_dispatch inputs.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore[import-untyped]
except (
    ModuleNotFoundError
):  # pragma: no cover - stdlib fallback handles macOS/minimal Python
    yaml = None

PRIMARY_BACKENDS: frozenset[str] = frozenset({"cann", "cuda", "rocm"})
VENDOR_BACKENDS: frozenset[str] = frozenset({"dtk", "hggc", "musa"})
AUTO_GATE_BACKENDS: frozenset[str] = PRIMARY_BACKENDS | VENDOR_BACKENDS
AUTO_GATE_TARGETS: frozenset[str] = frozenset({"vllm", "sglang"})
PATCH_SUBDIR_TO_TARGET: dict[str, str] = {
    "vllm": "vllm",
    "vllm_ascend": "vllm",
    "vllm_omni": "vllm",
    "ray": "vllm",
    "sglang": "sglang",
}
HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
DOCKERFILE_PATH_RE = re.compile(
    r"^pack/([a-z0-9_-]+)/Dockerfile\.([a-z0-9_-]+)(?:\.[a-z0-9_-]+)?$",
)
PATCH_PATH_RE = re.compile(r"^pack/([a-z0-9_-]+)/patches/([a-z0-9_-]+)/.+$")


def _strip_yaml_scalar(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return text[1:-1]
    return text


def parse_matrix_rules_fallback(source: str) -> list[dict[str, Any]]:
    """Minimal stdlib parser for `pack/matrix.yaml` when PyYAML is unavailable."""
    rules: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    active_list_key: str | None = None

    for raw_line in source.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if indent == 0 and stripped == "rules:":
            continue
        if stripped.startswith("- ") and indent <= 4:
            if current is not None:
                rules.append(current)
            current = {}
            active_list_key = None
            rest = stripped[2:].strip()
            if ":" in rest:
                key, val = rest.split(":", 1)
                current[key.strip()] = _strip_yaml_scalar(val)
            continue
        if current is None:
            continue
        if stripped.startswith("- "):
            if active_list_key is not None:
                current.setdefault(active_list_key, []).append(
                    _strip_yaml_scalar(stripped[2:]),
                )
            continue
        if ":" in stripped:
            key, val = stripped.split(":", 1)
            key = key.strip()
            val = val.strip()
            if val == "":
                current[key] = []
                active_list_key = key
            elif val == "[]":
                current[key] = []
                active_list_key = None
            else:
                current[key] = _strip_yaml_scalar(val)
                active_list_key = None

    if current is not None:
        rules.append(current)
    return rules


def parse_matrix_rules(source: str) -> list[dict[str, Any]]:
    """Parse `pack/matrix.yaml` into a list of rule mappings."""
    if not source.strip():
        return []
    if yaml is not None:
        doc = yaml.safe_load(source)
        if not isinstance(doc, dict):
            return []
        raw_rules = doc.get("rules")
        if not isinstance(raw_rules, list):
            return []
        return [item for item in raw_rules if isinstance(item, dict)]
    return parse_matrix_rules_fallback(source)


def _canonical_rule_signature(rule: dict[str, Any], target: str) -> str:
    payload = {
        "backend": str(rule.get("backend") or ""),
        "flavor": str(rule.get("flavor") or ""),
        "service": target,
        "platforms": sorted(str(p) for p in (rule.get("platforms") or [])),
        "args": [str(a) for a in (rule.get("args") or [])],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def rules_by_pair(rules: list[dict[str, Any]]) -> dict[tuple[str, str], list[str]]:
    grouped: dict[tuple[str, str], list[str]] = {}
    for rule in rules:
        backend = str(rule.get("backend") or "").strip()
        if backend not in AUTO_GATE_BACKENDS:
            continue
        services = rule.get("services") or []
        if not isinstance(services, list):
            continue
        for service_raw in services:
            target = str(service_raw).strip()
            if target not in AUTO_GATE_TARGETS:
                continue
            grouped.setdefault((backend, target), []).append(
                _canonical_rule_signature(rule, target),
            )
    return {pair: sorted(sigs) for pair, sigs in grouped.items()}


def _git_show_text(repo_root: Path, rev_spec: str) -> str | None:
    proc = subprocess.run(  # noqa: S603 - fixed git executable and validated SHA spec.
        ["git", "-C", str(repo_root), "show", rev_spec],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _infer_patch_targets(
    repo_root: Path,
    backend: str,
    subdir: str,
) -> set[str]:
    mapped = PATCH_SUBDIR_TO_TARGET.get(subdir)
    if mapped is not None:
        return {mapped}
    matched: set[str] = set()
    backend_dir = repo_root / "pack" / backend
    if not backend_dir.is_dir():
        return matched
    needle = f"patches/{subdir}"
    for df in sorted(backend_dir.glob("Dockerfile.*")):
        if not df.is_file():
            continue
        parts = df.name.split(".")
        if len(parts) < 2:
            continue
        target = parts[1]
        if target not in AUTO_GATE_TARGETS:
            continue
        try:
            if needle in df.read_text(encoding="utf-8", errors="replace"):
                matched.add(target)
        except OSError:
            continue
    return matched


def extract_slices(
    repo_root: Path,
    changed_files: list[str],
    *,
    merge_commit_sha: str | None = None,
    base_revision: str | None = None,
) -> list[dict[str, str]]:
    """Return sorted, deduplicated `(backend, target)` slices for `pack.yml`."""
    matrix_path = repo_root / "pack" / "matrix.yaml"
    current_matrix_text = (
        matrix_path.read_text(encoding="utf-8") if matrix_path.is_file() else ""
    )
    current_rules = parse_matrix_rules(current_matrix_text)
    active_by_pair = rules_by_pair(current_rules)

    candidates: set[tuple[str, str]] = set()
    matrix_changed = False

    for raw_path in changed_files:
        rel = raw_path.strip().lstrip("./")
        if not rel:
            continue
        if rel == "pack/matrix.yaml":
            matrix_changed = True
            continue
        df_match = DOCKERFILE_PATH_RE.match(rel)
        if df_match is not None:
            backend, target = df_match.group(1), df_match.group(2)
            if backend in AUTO_GATE_BACKENDS and target in AUTO_GATE_TARGETS:
                candidates.add((backend, target))
            continue
        patch_match = PATCH_PATH_RE.match(rel)
        if patch_match is not None:
            backend, subdir = patch_match.group(1), patch_match.group(2)
            if backend in AUTO_GATE_BACKENDS:
                for target in _infer_patch_targets(repo_root, backend, subdir):
                    candidates.add((backend, target))

    if matrix_changed:
        target_rev: str | None = None
        for candidate_rev in (merge_commit_sha, base_revision):
            if candidate_rev and HEX_SHA_RE.match(candidate_rev):
                target_rev = candidate_rev
                break
        new_text = (
            _git_show_text(repo_root, f"{target_rev}:pack/matrix.yaml")
            if target_rev is not None
            else current_matrix_text
        )
        old_text = (
            _git_show_text(repo_root, f"{target_rev}^1:pack/matrix.yaml")
            if target_rev is not None
            else _git_show_text(repo_root, "HEAD^1:pack/matrix.yaml")
        )
        if new_text is not None:
            new_by_pair = rules_by_pair(parse_matrix_rules(new_text))
            old_by_pair = (
                rules_by_pair(parse_matrix_rules(old_text))
                if old_text is not None
                else {}
            )
            for pair, new_sigs in new_by_pair.items():
                if new_sigs and new_sigs != old_by_pair.get(pair, []):
                    candidates.add(pair)

    active_candidates = sorted(pair for pair in candidates if pair in active_by_pair)
    return [
        {"backend": backend, "target": target} for backend, target in active_candidates
    ]


def main() -> int:
    raw = sys.stdin.read()
    if not raw.strip():
        print("[]")
        return 0
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        msg = "slice extractor stdin payload must be a JSON object"
        raise TypeError(msg)
    raw_files = payload.get("changedFiles")
    if not isinstance(raw_files, list) or not all(
        isinstance(item, str) for item in raw_files
    ):
        msg = "slice extractor stdin payload must include string list changedFiles"
        raise TypeError(msg)

    merge_sha = payload.get("mergeCommitSha")
    base_rev = payload.get("baseRevision")
    slices = extract_slices(
        Path.cwd(),
        raw_files,
        merge_commit_sha=merge_sha if isinstance(merge_sha, str) else None,
        base_revision=base_rev if isinstance(base_rev, str) else None,
    )
    print(json.dumps(slices, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
