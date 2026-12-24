"""Offline static validator for auto-gate Pack repair candidates."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

ALLOWED_BACKENDS: frozenset[str] = frozenset(
    {"cann", "corex", "cuda", "dtk", "hggc", "maca", "musa", "rocm"},
)
ALLOWED_SERVICES: frozenset[str] = frozenset({"voxbox", "mindie", "vllm", "sglang"})
FLAVOR_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
ARG_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
CONFLICT_MARKER_RE = re.compile(r"^(?:<{7}|={7}|>{7})(?:\s|$)", re.MULTILINE)
PUBLISHED_ROW_RE = re.compile(r"^\|\s*[^|]+(?:\|\s*[^|]+)+\|\s*$")
REPAIR_TRAILER_RE = re.compile(
    r"^\s*(?:#\s*)?Loopwright-(?:Repair|Failed|Root|Workflow)[A-Za-z0-9-]*\s*:",
    re.IGNORECASE | re.MULTILINE,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _resolve_dockerfile(
    root: Path,
    backend: str,
    service: str,
    flavor: str,
) -> Path:
    suffix = f".{flavor}" if flavor else ""
    return root / "pack" / backend / f"Dockerfile.{service}{suffix}"


def _validate_matrix_and_dockerfiles(root: Path) -> None:
    matrix_path = root / "pack" / "matrix.yaml"
    _require(matrix_path.is_file(), "missing pack/matrix.yaml")
    matrix_text = matrix_path.read_text(encoding="utf-8")
    _require(
        not CONFLICT_MARKER_RE.search(matrix_text),
        "pack/matrix.yaml contains Git conflict markers",
    )
    doc: Any = yaml.safe_load(matrix_text)
    _require(isinstance(doc, dict), "pack/matrix.yaml must parse to a YAML mapping")
    rules = doc.get("rules")
    _require(
        isinstance(rules, list) and len(rules) > 0,
        "pack/matrix.yaml must contain a non-empty rules list",
    )

    referenced_dockerfiles: set[Path] = set()
    for idx, rule in enumerate(rules):
        _require(isinstance(rule, dict), f"pack/matrix.yaml rules[{idx}] must be a map")
        backend = rule.get("backend")
        _require(
            isinstance(backend, str) and backend in ALLOWED_BACKENDS,
            f"pack/matrix.yaml rules[{idx}] has invalid backend: {backend!r}",
        )
        flavor_raw = rule.get("flavor")
        flavor = ""
        if flavor_raw is not None:
            _require(
                isinstance(flavor_raw, str) and bool(FLAVOR_RE.match(flavor_raw)),
                f"pack/matrix.yaml rules[{idx}] has invalid flavor: {flavor_raw!r}",
            )
            flavor = flavor_raw
        services = rule.get("services")
        _require(
            isinstance(services, list) and len(services) > 0,
            f"pack/matrix.yaml rules[{idx}] must declare non-empty services",
        )
        for svc in services:
            _require(
                isinstance(svc, str) and svc in ALLOWED_SERVICES,
                f"pack/matrix.yaml rules[{idx}] has invalid service: {svc!r}",
            )
            df = _resolve_dockerfile(root, backend, svc, flavor)
            _require(
                df.is_file() and not df.is_symlink(),
                f"pack/matrix.yaml rules[{idx}] references missing Dockerfile: {df.relative_to(root).as_posix()}",
            )
            referenced_dockerfiles.add(df)
        args = rule.get("args", [])
        _require(
            isinstance(args, list),
            f"pack/matrix.yaml rules[{idx}].args must be a list",
        )
        for arg in args:
            _require(
                isinstance(arg, str) and bool(ARG_ASSIGN_RE.match(arg)),
                f"pack/matrix.yaml rules[{idx}] has invalid build arg: {arg!r}",
            )

    for df in sorted(referenced_dockerfiles):
        rel = df.relative_to(root).as_posix()
        text = df.read_text(encoding="utf-8")
        _require(bool(text.strip()), f"{rel} must not be empty")
        _require(
            not CONFLICT_MARKER_RE.search(text),
            f"{rel} contains Git conflict markers",
        )
        _require(
            not REPAIR_TRAILER_RE.search(text),
            f"{rel} must not embed Loopwright repair trailers",
        )
        has_from = any(
            line.lstrip().upper().startswith("FROM ") for line in text.splitlines()
        )
        _require(has_from, f"{rel} is missing a FROM instruction")


def _validate_patches(root: Path) -> None:
    for backend in ("cuda", "rocm", "cann"):
        patches_root = root / "pack" / backend / "patches"
        if not patches_root.is_dir():
            continue
        for patch_file in sorted(patches_root.rglob("*.patch")):
            rel = patch_file.relative_to(root).as_posix()
            if rel.startswith("pack/cann/patches/hixl/"):
                continue
            _require(
                patch_file.is_file() and not patch_file.is_symlink(),
                f"patch must be a regular file: {rel}",
            )
            text = patch_file.read_text(encoding="utf-8", errors="strict")
            _require(bool(text.strip()), f"patch must not be empty: {rel}")
            _require(
                not CONFLICT_MARKER_RE.search(text),
                f"patch contains Git conflict markers: {rel}",
            )
            first_non_empty = next(
                (line for line in text.splitlines() if line.strip()),
                "",
            )
            _require(
                first_non_empty.startswith(("diff --git ", "--- ", "From ", "Index: ")),
                f"patch has unexpected header line in {rel}: {first_non_empty!r}",
            )


def _extract_published_support_rows(text: str) -> list[str]:
    rows: list[str] = []
    for line in text.splitlines():
        if not PUBLISHED_ROW_RE.match(line):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if any(cell.lower() == "published" for cell in cells):
            rows.append("| " + " | ".join(cells) + " |")
    return rows


def _validate_support_records(candidate_dir: Path, base_dir: Path | None) -> None:
    cand_doc = candidate_dir / "docs" / "support-records.md"
    if not cand_doc.is_file():
        return
    cand_text = cand_doc.read_text(encoding="utf-8")
    _require(
        not CONFLICT_MARKER_RE.search(cand_text),
        "docs/support-records.md contains Git conflict markers",
    )
    if base_dir is None:
        return
    base_doc = base_dir / "docs" / "support-records.md"
    if not base_doc.is_file():
        return
    base_published = _extract_published_support_rows(
        base_doc.read_text(encoding="utf-8"),
    )
    cand_published = _extract_published_support_rows(cand_text)
    _require(
        base_published == cand_published,
        "docs/support-records.md must not modify or remove published rows during Pack repair",
    )


def validate_candidate(candidate_dir: Path, base_dir: Path | None = None) -> None:
    """Validate an auto-gate repair candidate directory offline."""
    _require(candidate_dir.is_dir(), f"candidate directory missing: {candidate_dir}")
    _validate_matrix_and_dockerfiles(candidate_dir)
    _validate_patches(candidate_dir)
    _validate_support_records(candidate_dir, base_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=Path.cwd(),
        help="Path to the candidate repository checkout.",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Optional path to the baseline repository snapshot.",
    )
    args = parser.parse_args(argv)
    base_dir = args.base_dir
    if base_dir is None:
        env_base = os.environ.get("LOOPWRIGHT_BASE_DIR", "").strip()
        if env_base:
            base_dir = Path(env_base)

    try:
        validate_candidate(args.candidate_dir.resolve(), base_dir)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"auto-gate repair validation failed: {exc}", file=sys.stderr)
        return 1
    print("auto-gate repair static checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
