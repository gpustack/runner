"""Offline static validator for auto-gate Pack repair candidates."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

PRIMARY_BACKENDS: frozenset[str] = frozenset({"cann", "cuda", "rocm"})
VENDOR_BACKENDS: frozenset[str] = frozenset({"dtk", "hggc", "musa"})
ACTIVE_BACKENDS: frozenset[str] = PRIMARY_BACKENDS | VENDOR_BACKENDS
PRIVATE_BACKENDS: frozenset[str] = frozenset({"corex", "maca"})
ALLOWED_BACKENDS: frozenset[str] = ACTIVE_BACKENDS | PRIVATE_BACKENDS
ALLOWED_SERVICES: frozenset[str] = frozenset({"voxbox", "mindie", "vllm", "sglang"})
ACTIVE_TARGETS: tuple[str, ...] = ("vllm", "sglang")
ALLOWED_PLATFORMS: frozenset[str] = frozenset({"linux/amd64", "linux/arm64"})
SUPPORTED_FLAVORS: dict[tuple[str, str], frozenset[str]] = {
    ("cann", "vllm"): frozenset({"openeuler"}),
}
ALLOWED_RULE_KEYS: frozenset[str] = frozenset(
    {"backend", "services", "flavor", "platforms", "args"},
)
ALLOWED_PACK_CONTROL_ARGS: frozenset[str] = frozenset(
    {"PACK_PRESERVE_BASE_LAYERS", "PACK_SQUASH"},
)
VALID_BOOL_VALUES: frozenset[str] = frozenset({"true", "false"})
PROTECTED_PATH_PATTERNS: tuple[str, ...] = (
    ".claude/**",
    "AGENTS.md",
    ".auto-sync/**",
    ".auto-sync-unsure/**",
    ".auto-gate/**",
    ".github/**",
    "gpustack_runner/**",
    "pack/*.py",
    "pack/*.sh",
    "pack/corex/**",
    "pack/maca/**",
    "pack/cuda/Dockerfile.voxbox",
    "pack/cann/Dockerfile.mindie",
    "pack/cann/mindie-atb-models_2.3.0_linux-amd64_py3.11_torch2.1.0-abi0.tar.gz",
    "pack/cann/mindie-atb-models_2.3.0_linux-arm64_py3.11_torch2.1.0-abi0.tar.gz",
    "pack/cann/patches/hixl/**",
    "pack/cann/patches/mindie.zip",
)
IGNORED_TREE_NAMES: frozenset[str] = frozenset({"__pycache__", ".DS_Store"})

FLAVOR_RE = re.compile(r"\A[a-z0-9][a-z0-9_-]*\Z", re.ASCII)
ARG_ASSIGN_RE = re.compile(r"\A[A-Z][A-Z0-9_]*=[A-Za-z0-9_./:+@,=-]*\Z", re.ASCII)
RUNTIME_LINE_RE = re.compile(r"\A[0-9]+\.[0-9]+\Z", re.ASCII)
BARE_VERSION_RE = re.compile(r"\A[0-9]", re.ASCII)
CONFLICT_MARKER_RE = re.compile(r"^(?:<{7}|={7}|>{7})(?:\s|$)", re.MULTILINE)
PUBLISHED_ROW_RE = re.compile(r"^\|\s*[^|]+(?:\|\s*[^|]+)+\|\s*$")
REPAIR_TRAILER_RE = re.compile(
    r"^\s*(?:#\s*)?Loopwright-(?:Repair|Failed|Root|Workflow)[A-Za-z0-9-]*\s*:",
    re.IGNORECASE | re.MULTILINE,
)
VANILLA_REF_RE = re.compile(r"-vanilla(?:$|[@:/\s._-])", re.IGNORECASE)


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


def _parse_bool_control_arg(key: str, value: str, idx: int, backend: str) -> bool:
    _require(
        value in VALID_BOOL_VALUES,
        f"pack/matrix.yaml rules[{idx}] ({backend}) has invalid {key} value "
        f"{value!r} (expected lowercase 'true' or 'false')",
    )
    return value == "true"


def _validate_rule_args(
    idx: int,
    backend: str,
    args: list[Any],
) -> None:
    default_preserve = backend not in PRIMARY_BACKENDS
    parsed_preserve: bool | None = None
    parsed_squash: bool | None = None
    seen_keys: set[str] = set()

    for arg in args:
        _require(
            isinstance(arg, str) and bool(ARG_ASSIGN_RE.fullmatch(arg)),
            f"pack/matrix.yaml rules[{idx}] has invalid build arg: {arg!r}",
        )
        key, value = arg.split("=", 1)
        _require(
            key not in seen_keys,
            f"pack/matrix.yaml rules[{idx}] has duplicate build arg key: {key!r}",
        )
        seen_keys.add(key)
        if key == "PACK_PRESERVE_BASE_LAYERS":
            parsed_preserve = _parse_bool_control_arg(key, value, idx, backend)
        elif key == "PACK_SQUASH":
            parsed_squash = _parse_bool_control_arg(key, value, idx, backend)
        elif key.startswith("PACK_"):
            _require(
                key in ALLOWED_PACK_CONTROL_ARGS,
                f"pack/matrix.yaml rules[{idx}] ({backend}) has unknown PACK_* "
                f"control arg: {key!r}",
            )
        elif backend in VENDOR_BACKENDS:
            _require(
                not VANILLA_REF_RE.search(value),
                f"pack/matrix.yaml rules[{idx}] ({backend}) must not reference "
                f"-vanilla tags: {arg!r}",
            )

    preserve_base_layers = (
        parsed_preserve if parsed_preserve is not None else default_preserve
    )
    squash = parsed_squash if parsed_squash is not None else preserve_base_layers
    _require(
        not (squash and not preserve_base_layers),
        f"pack/matrix.yaml rules[{idx}] ({backend}): "
        "PACK_SQUASH=true requires preserve_base_layers=true",
    )


def _check_yaml_duplicates(node: Node, seen: set[int], label: str) -> None:
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, MappingNode):
        keys: set[object] = set()
        for key, value in node.value:
            if isinstance(key, ScalarNode):
                _require(
                    key.value not in keys,
                    f"{label} contains duplicate YAML mapping key: {key.value!r}",
                )
                keys.add(key.value)
            _check_yaml_duplicates(key, seen, label)
            _check_yaml_duplicates(value, seen, label)
    elif isinstance(node, SequenceNode):
        for item in node.value:
            _check_yaml_duplicates(item, seen, label)


def _load_strict_yaml(text: str, label: str) -> Any:
    try:
        node = yaml.compose(text, Loader=yaml.SafeLoader)
        if node is not None:
            _check_yaml_duplicates(node, set(), label)
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        msg = f"{label} invalid YAML: {exc}"
        raise ValueError(msg) from exc


def _load_matrix_rules(matrix_path: Path) -> list[dict[str, Any]]:
    _require(matrix_path.is_file(), "missing pack/matrix.yaml")
    matrix_text = matrix_path.read_text(encoding="utf-8")
    _require(
        not CONFLICT_MARKER_RE.search(matrix_text),
        "pack/matrix.yaml contains Git conflict markers",
    )
    doc: Any = _load_strict_yaml(matrix_text, "pack/matrix.yaml")
    _require(
        isinstance(doc, dict) and set(doc.keys()) == {"rules"},
        "pack/matrix.yaml must contain only top-level 'rules'",
    )
    rules = doc["rules"]
    _require(
        isinstance(rules, list) and len(rules) > 0,
        "pack/matrix.yaml must contain a non-empty rules list",
    )
    return rules


def _validate_matrix_and_dockerfiles(root: Path) -> list[dict[str, Any]]:
    rules = _load_matrix_rules(root / "pack" / "matrix.yaml")

    referenced_dockerfiles: dict[Path, str] = {}
    for idx, rule in enumerate(rules):
        _require(isinstance(rule, dict), f"pack/matrix.yaml rules[{idx}] must be a map")
        extra_keys = sorted(set(rule.keys()) - ALLOWED_RULE_KEYS)
        _require(
            not extra_keys,
            f"pack/matrix.yaml rules[{idx}] has unsupported key(s): "
            f"{', '.join(extra_keys)}",
        )
        backend = rule.get("backend")
        _require(
            isinstance(backend, str) and backend in ALLOWED_BACKENDS,
            f"pack/matrix.yaml rules[{idx}] has invalid backend: {backend!r}",
        )
        services = rule.get("services")
        _require(
            isinstance(services, list) and len(services) > 0,
            f"pack/matrix.yaml rules[{idx}] must declare non-empty services",
        )
        seen_services: set[str] = set()
        for svc in services:
            _require(
                isinstance(svc, str) and svc in ALLOWED_SERVICES,
                f"pack/matrix.yaml rules[{idx}] has invalid service: {svc!r}",
            )
            _require(
                svc not in seen_services,
                f"pack/matrix.yaml rules[{idx}] has duplicate service: {svc!r}",
            )
            seen_services.add(svc)

        flavor = ""
        if "flavor" in rule:
            flavor_raw = rule["flavor"]
            _require(
                isinstance(flavor_raw, str) and bool(FLAVOR_RE.fullmatch(flavor_raw)),
                f"pack/matrix.yaml rules[{idx}] has invalid flavor: {flavor_raw!r}",
            )
            for svc in services:
                _require(
                    flavor_raw in SUPPORTED_FLAVORS.get((backend, svc), frozenset()),
                    f"pack/matrix.yaml rules[{idx}] unsupported flavor "
                    f"{flavor_raw!r} for {backend}/{svc}",
                )
            flavor = flavor_raw

        if "platforms" in rule:
            platforms = rule["platforms"]
            _require(
                isinstance(platforms, list)
                and bool(platforms)
                and all(
                    isinstance(p, str) and p in ALLOWED_PLATFORMS for p in platforms
                )
                and len(set(platforms)) == len(platforms),
                f"pack/matrix.yaml rules[{idx}] has invalid platforms: {platforms!r}",
            )

        for svc in services:
            df = _resolve_dockerfile(root, backend, svc, flavor)
            _require(
                df.is_file() and not df.is_symlink(),
                f"pack/matrix.yaml rules[{idx}] references missing Dockerfile: "
                f"{df.relative_to(root).as_posix()}",
            )
            referenced_dockerfiles[df] = backend

        if "args" in rule:
            args = rule["args"]
            _require(
                isinstance(args, list),
                f"pack/matrix.yaml rules[{idx}].args must be a list",
            )
        else:
            args = []
        _validate_rule_args(idx, backend, args)

    for df, backend in sorted(referenced_dockerfiles.items()):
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
        lines = text.splitlines()
        has_from = any(line.lstrip().upper().startswith("FROM ") for line in lines)
        _require(has_from, f"{rel} is missing a FROM instruction")
        if backend in VENDOR_BACKENDS:
            has_vanilla = any(
                not line.lstrip().startswith("#") and VANILLA_REF_RE.search(line)
                for line in lines
            )
            _require(
                not has_vanilla,
                f"{rel} must not reference -vanilla tags",
            )

    return rules


def _validate_patches(root: Path) -> None:
    for backend in sorted(ACTIVE_BACKENDS):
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
            _require(
                not REPAIR_TRAILER_RE.search(text),
                f"patch must not embed Loopwright repair trailers: {rel}",
            )
            first_non_empty = next(
                (line for line in text.splitlines() if line.strip()),
                "",
            )
            _require(
                first_non_empty.startswith(("diff --git ", "--- ", "From ", "Index: ")),
                f"patch has unexpected header line in {rel}: {first_non_empty!r}",
            )


def _snapshot_entry(path: Path) -> tuple[str, bytes]:
    if path.is_symlink():
        return ("symlink", str(path.readlink()).encode("utf-8"))
    return ("file", path.read_bytes())


def _collect_protected_files(root: Path) -> dict[str, tuple[str, bytes]]:
    snapshot: dict[str, tuple[str, bytes]] = {}
    for pattern in PROTECTED_PATH_PATTERNS:
        if pattern.endswith("/**"):
            base = root / pattern[:-3]
            if not base.exists():
                continue
            if base.is_file() or base.is_symlink():
                rel = base.relative_to(root).as_posix()
                snapshot[rel] = _snapshot_entry(base)
                continue
            for item in sorted(base.rglob("*")):
                if any(part in IGNORED_TREE_NAMES for part in item.parts):
                    continue
                if item.is_file() or item.is_symlink():
                    rel = item.relative_to(root).as_posix()
                    snapshot[rel] = _snapshot_entry(item)
        elif "*" in pattern:
            parent_rel, glob_pat = pattern.rsplit("/", 1)
            parent = root / parent_rel
            if not parent.is_dir():
                continue
            for item in sorted(parent.glob(glob_pat)):
                if item.name in IGNORED_TREE_NAMES:
                    continue
                if item.is_file() or item.is_symlink():
                    rel = item.relative_to(root).as_posix()
                    snapshot[rel] = _snapshot_entry(item)
        else:
            item = root / pattern
            if item.is_file() or item.is_symlink():
                snapshot[pattern] = _snapshot_entry(item)
    return snapshot


def _validate_protected_paths(
    candidate_dir: Path,
    base_dir: Path | None,
    cand_rules: list[dict[str, Any]],
) -> None:
    if base_dir is None or candidate_dir.resolve() == base_dir.resolve():
        return

    base_snapshot = _collect_protected_files(base_dir)
    cand_snapshot = _collect_protected_files(candidate_dir)
    for rel in sorted(set(base_snapshot) | set(cand_snapshot)):
        _require(
            base_snapshot.get(rel) == cand_snapshot.get(rel),
            f"protected path must not be modified during Pack repair: {rel}",
        )

    base_matrix = base_dir / "pack" / "matrix.yaml"
    if base_matrix.is_file():
        base_rules = _load_matrix_rules(base_matrix)
        base_private = [
            rule for rule in base_rules if rule.get("backend") in PRIVATE_BACKENDS
        ]
        cand_private = [
            rule for rule in cand_rules if rule.get("backend") in PRIVATE_BACKENDS
        ]
        _require(
            base_private == cand_private,
            "protected private backend rules (corex/maca) in pack/matrix.yaml "
            "must not be modified during Pack repair",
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


def _load_promote_support_module(
    candidate_dir: Path,
    base_dir: Path | None,
) -> Any:
    search_paths: list[Path] = [candidate_dir / "pack" / "promote_support.py"]
    if base_dir is not None:
        search_paths.append(base_dir / "pack" / "promote_support.py")
    repo_fallback = Path(__file__).resolve().parents[2] / "pack" / "promote_support.py"
    search_paths.append(repo_fallback)

    promote_path: Path | None = None
    for path in search_paths:
        _require(
            not path.is_symlink(),
            "pack/promote_support.py must be a regular file",
        )
        if path.is_file():
            promote_path = path
            break
    if promote_path is None:
        msg = "missing required regular file: pack/promote_support.py"
        raise ValueError(msg)
    spec = importlib.util.spec_from_file_location(
        "auto_gate_promote_support",
        promote_path,
    )
    if spec is None or spec.loader is None:
        msg = "unable to load pack/promote_support.py"
        raise ValueError(msg)
    module = importlib.util.module_from_spec(spec)
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev_dont_write
    return module


def _validate_support_records(candidate_dir: Path, base_dir: Path | None) -> None:
    cand_doc = candidate_dir / "docs" / "support-records.md"
    base_doc = (
        base_dir / "docs" / "support-records.md" if base_dir is not None else None
    )
    _require(
        not cand_doc.is_symlink(),
        "docs/support-records.md must be a regular file",
    )
    if base_doc is not None and (base_doc.is_file() or base_doc.is_symlink()):
        _require(
            cand_doc.is_file(),
            "docs/support-records.md must not be removed during Pack repair",
        )
    _require(
        cand_doc.is_file(),
        "missing required regular file: docs/support-records.md",
    )
    cand_text = cand_doc.read_text(encoding="utf-8")
    _require(
        not CONFLICT_MARKER_RE.search(cand_text),
        "docs/support-records.md contains Git conflict markers",
    )

    promote_mod = _load_promote_support_module(candidate_dir, base_dir)
    try:
        records = promote_mod.parse_support(cand_text, require_explicit=True)
    except promote_mod.PromoteSupportError as exc:
        msg = f"docs/support-records.md invalid support table: {exc}"
        raise ValueError(msg) from exc

    for record in records:
        if record.get("status") not in {"prepared", "published"}:
            continue
        runtime = str(record.get("runtime", ""))
        _require(
            bool(RUNTIME_LINE_RE.fullmatch(runtime)),
            f"docs/support-records.md runtime must be major.minor line: {runtime!r}",
        )
        engine = str(record.get("engine_version", ""))
        _require(
            bool(BARE_VERSION_RE.match(engine)),
            "docs/support-records.md Engine must be a bare PEP 440 version "
            f"without prefix: {engine!r}",
        )
        plugin = record.get("plugin_version")
        if plugin is not None:
            plugin_str = str(plugin)
            _require(
                bool(BARE_VERSION_RE.match(plugin_str)),
                "docs/support-records.md Plugin must be a bare PEP 440 version "
                f"without prefix: {plugin_str!r}",
            )

    if base_doc is None or not base_doc.is_file():
        return
    base_published = _extract_published_support_rows(
        base_doc.read_text(encoding="utf-8"),
    )
    cand_published = _extract_published_support_rows(cand_text)
    _require(
        base_published == cand_published,
        "docs/support-records.md must not modify or remove published rows during Pack repair",
    )


def _validate_expand_matrix(root: Path) -> None:
    expand_script = root / "pack" / "expand_matrix.sh"
    resolve_script = root / "pack" / "resolve_dockerfile.sh"
    if not expand_script.exists() and not resolve_script.exists():
        return
    _require(
        expand_script.is_file() and not expand_script.is_symlink(),
        "pack/expand_matrix.sh must be a regular file",
    )
    _require(
        resolve_script.is_file() and not resolve_script.is_symlink(),
        "pack/resolve_dockerfile.sh must be a regular file",
    )
    if not (shutil.which("yq") and shutil.which("jq")):
        return

    bash_bin = shutil.which("bash") or "/bin/bash"
    with tempfile.TemporaryDirectory() as tmp_dir:
        for target in ACTIVE_TARGETS:
            gh_output = Path(tmp_dir) / f"github_output_{target}.txt"
            try:
                expand_res = subprocess.run(  # noqa: S603 - fixed repository matrix expander.
                    [bash_bin, str(expand_script)],
                    cwd=root,
                    env={
                        **os.environ,
                        "INPUT_WORKSPACE": str(root / "pack"),
                        "INPUT_TARGET": target,
                        "INPUT_BACKEND": "all",
                        "INPUT_FOR_RELEASE": "true",
                        "INPUT_RUNNER_PROFILE": "normal",
                        "INPUT_TEMPDIR": tmp_dir,
                        "GITHUB_OUTPUT": str(gh_output),
                    },
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=30,
                )
            except subprocess.TimeoutExpired as exc:
                msg = f"pack/expand_matrix.sh timed out for target {target}"
                raise ValueError(msg) from exc
            _require(
                expand_res.returncode == 0,
                f"pack/expand_matrix.sh failed for target {target}: "
                f"{expand_res.stderr.strip() or expand_res.stdout.strip()}",
            )
            _require(
                gh_output.is_file(),
                f"pack/expand_matrix.sh did not write GITHUB_OUTPUT for target {target}",
            )
            build_jobs: Any = None
            for line in gh_output.read_text(encoding="utf-8").splitlines():
                if line.startswith("build_jobs="):
                    build_jobs = json.loads(line.split("=", 1)[1])
                    break
            _require(
                isinstance(build_jobs, list) and bool(build_jobs),
                "pack/expand_matrix.sh must produce a non-empty build_jobs JSON list "
                f"for target {target}",
            )


def validate_candidate(candidate_dir: Path, base_dir: Path | None = None) -> None:
    """Validate an auto-gate repair candidate directory offline."""
    _require(candidate_dir.is_dir(), f"candidate directory missing: {candidate_dir}")
    cand_rules = _validate_matrix_and_dockerfiles(candidate_dir)
    _validate_patches(candidate_dir)
    _validate_protected_paths(candidate_dir, base_dir, cand_rules)
    _validate_support_records(candidate_dir, base_dir)
    _validate_expand_matrix(candidate_dir)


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
