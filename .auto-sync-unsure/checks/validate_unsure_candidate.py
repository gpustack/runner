"""Deterministic offline + host-receipt validator for Loopwright Auto Sync Unsure."""

from __future__ import annotations

import argparse
import filecmp
import fnmatch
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
from urllib.parse import urlsplit

import yaml
from packaging.version import InvalidVersion, Version
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

VENDOR_BACKENDS: frozenset[str] = frozenset({"hggc", "dtk", "musa"})
VENDOR_SERVICES: tuple[str, ...] = ("vllm", "sglang")
SUBSCRIPTIONS: tuple[str, ...] = (
    "hggc/vllm",
    "hggc/sglang",
    "dtk/vllm",
    "dtk/sglang",
    "musa/vllm",
    "musa/sglang",
)
STATUSES: frozenset[str] = frozenset({"ready", "unchanged", "blocked", "failed"})
DISPOSITIONS: frozenset[str] = frozenset({"retain", "adapt", "remove", "add"})
ALLOWED_PLATFORMS: frozenset[str] = frozenset({"linux/amd64", "linux/arm64"})
ALLOWED_RULE_KEYS: frozenset[str] = frozenset(
    {"backend", "services", "flavor", "platforms", "args"},
)
ALLOWED_PACK_CONTROL_ARGS: frozenset[str] = frozenset(
    {"PACK_PRESERVE_BASE_LAYERS", "PACK_SQUASH"},
)
VALID_BOOL_VALUES: frozenset[str] = frozenset({"true", "false"})
IGNORED_TREE_NAMES: frozenset[str] = frozenset({"__pycache__", ".DS_Store"})

WRITABLE_PATTERNS: tuple[str, ...] = (
    ".auto-sync-unsure/proposal.json",
    "pack/matrix.yaml",
    "pack/hggc/**",
    "pack/dtk/**",
    "pack/musa/**",
    "docs/support-records.md",
    "docs/supported-runners.md",
    "README.md",
)
PROTECTED_PATTERNS: tuple[str, ...] = (
    ".claude/**",
    "AGENTS.md",
    ".auto-sync/**",
    ".auto-gate/**",
    ".auto-sync-unsure/taskpack.yaml",
    ".auto-sync-unsure/digests.lock.json",
    ".auto-sync-unsure/instructions.md",
    ".auto-sync-unsure/checks/**",
    ".auto-sync-unsure/memory/**",
    ".auto-sync-unsure/observed/**",
    ".github/**",
    "gpustack_runner/**",
    "pack/*.py",
    "pack/*.sh",
    "pack/unsure_sources.yaml",
    "pack/dependencies.json",
    "pack/prereleases.yaml",
    "pack/.post_operation/**",
    "pack/cuda/**",
    "pack/rocm/**",
    "pack/cann/**",
    "pack/corex/**",
    "pack/maca/**",
    "pack/shared/**",
)

BLOCKED_HOSTS: frozenset[str] = frozenset(
    {
        "example.com",
        "example.org",
        "example.net",
        "localhost",
        "127.0.0.1",
        "0.0.0.0",  # noqa: S104 - denylisted host literal.
        "::1",
        "[::1]",
    },
)
BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (
    ".example.com",
    ".invalid",
    ".local",
    ".test",
)
PACK_RUN_URL_RE = re.compile(
    r"\Ahttps://github\.com/gpustack/runner/actions/runs/[0-9]+(?:/job/[0-9]+)?\Z",
)
DIGEST_PINNED_REF_RE = re.compile(r"\A(.+)@(sha256:[0-9a-f]{64})\Z")
ARG_ASSIGN_RE = re.compile(r"\A[A-Z][A-Z0-9_]*=[A-Za-z0-9_./:+@,=-]*\Z", re.ASCII)
RUNTIME_LINE_RE = re.compile(r"\A[0-9]+\.[0-9]+\Z", re.ASCII)
BARE_VERSION_RE = re.compile(r"\A[0-9]", re.ASCII)
VANILLA_REF_RE = re.compile(r"-vanilla(?:$|[@:/\s._-])", re.IGNORECASE)
CONFLICT_MARKER_RE = re.compile(r"^(?:<{7}|={7}|>{7})(?:\s|$)", re.MULTILINE)
FORBIDDEN_THIN_TOOLS_RE = re.compile(
    r"\b(?:apt-get\s+install|apt\s+install|dnf\s+install|yum\s+install)\b[^\n]*"
    r"\b(?:curl|wget|git|vim|nano|tmux|patch|tree|gcc|g\+\+|make|cmake)\b",
    re.IGNORECASE,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _matches_pattern(rel_path: str, pattern: str) -> bool:
    if pattern.endswith("/**"):
        prefix = pattern[:-3]
        return rel_path == prefix or rel_path.startswith(f"{prefix}/")
    return fnmatch.fnmatchcase(rel_path, pattern)


def _check_yaml_duplicates(node: Node, seen: set[int]) -> None:
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, MappingNode):
        keys: set[str] = set()
        for key, value in node.value:
            if isinstance(key, ScalarNode):
                if key.value in keys:
                    msg = (
                        f"duplicate YAML key {key.value!r} at line "
                        f"{key.start_mark.line + 1}"
                    )
                    raise ValueError(msg)
                keys.add(key.value)
            _check_yaml_duplicates(key, seen)
            _check_yaml_duplicates(value, seen)
    elif isinstance(node, SequenceNode):
        for value in node.value:
            _check_yaml_duplicates(value, seen)


def _load_yaml_strict(path: Path, label: str) -> Any:
    text = path.read_text(encoding="utf-8")
    _require(
        not CONFLICT_MARKER_RE.search(text),
        f"{label} contains unresolved Git conflict markers",
    )
    try:
        root_node = yaml.compose(text, Loader=yaml.SafeLoader)
        if root_node is not None:
            _check_yaml_duplicates(root_node, set())
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        msg = f"{label} invalid YAML: {exc}"
        raise ValueError(msg) from exc


def _load_json_strict(path: Path, label: str) -> Any:
    text = path.read_text(encoding="utf-8")
    _require(
        not CONFLICT_MARKER_RE.search(text),
        f"{label} contains unresolved Git conflict markers",
    )

    def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, val in pairs:
            if key in out:
                msg = f"{label} has duplicate JSON key {key!r}"
                raise ValueError(msg)
            out[key] = val
        return out

    try:
        return json.loads(text, object_pairs_hook=_reject_dup_keys)
    except json.JSONDecodeError as exc:
        msg = f"{label} invalid JSON: {exc}"
        raise ValueError(msg) from exc


def _load_promote_support(root: Path) -> Any:
    path = root / "pack" / "promote_support.py"
    _require(path.is_file(), "missing pack/promote_support.py")
    spec = importlib.util.spec_from_file_location(
        "unsure_validate_promote_support",
        path,
    )
    if spec is None or spec.loader is None:
        msg = "cannot load promote_support"
        raise ValueError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev
    return module


def _validate_https_url(raw: Any, label: str) -> str:
    _require(isinstance(raw, str) and bool(raw.strip()), f"{label} must be non-empty")
    url = raw.strip()
    _require(url == raw, f"{label} must not have surrounding whitespace")
    parsed = urlsplit(url)
    _require(parsed.scheme == "https", f"{label} must use https://: {url!r}")
    host = (parsed.hostname or "").lower()
    _require(bool(host), f"{label} missing hostname: {url!r}")
    _require(
        host not in BLOCKED_HOSTS
        and not any(host.endswith(suf) for suf in BLOCKED_HOST_SUFFIXES),
        f"{label} uses disallowed host: {url!r}",
    )
    _require(
        bool(parsed.path) and parsed.path != "/",
        f"{label} must include a non-root path: {url!r}",
    )
    return url


def _list_repo_files(root: Path) -> set[str]:
    files: set[str] = set()
    for item in root.rglob("*"):
        if ".git" in item.parts or any(p in IGNORED_TREE_NAMES for p in item.parts):
            continue
        if item.is_symlink() or item.is_file():
            files.add(item.relative_to(root).as_posix())
    return files


def _diff_changed_paths(candidate_dir: Path, base_dir: Path) -> list[str]:
    cand_files = _list_repo_files(candidate_dir)
    base_files = _list_repo_files(base_dir)
    changed: list[str] = []
    for rel in sorted(cand_files | base_files):
        cand_path = candidate_dir / rel
        base_path = base_dir / rel
        if rel not in cand_files or rel not in base_files:
            changed.append(rel)
            continue
        if cand_path.is_symlink() != base_path.is_symlink():
            changed.append(rel)
            continue
        if cand_path.is_symlink():
            if cand_path.readlink() != base_path.readlink():
                changed.append(rel)
            continue
        if not filecmp.cmp(cand_path, base_path, shallow=False):
            changed.append(rel)
    return changed


def _validate_scope(
    changed_paths: list[str],
    backend_scope: str | None,
) -> None:
    for rel in changed_paths:
        _require(
            not any(_matches_pattern(rel, pat) for pat in PROTECTED_PATTERNS),
            f"modified path is protected: {rel}",
        )
        _require(
            any(_matches_pattern(rel, pat) for pat in WRITABLE_PATTERNS),
            f"modified path is outside writable scope: {rel}",
        )
        if backend_scope in VENDOR_BACKENDS and rel.startswith("pack/"):
            parts = rel.split("/")
            if (
                len(parts) >= 2
                and parts[1] in VENDOR_BACKENDS
                and parts[1] != backend_scope
            ):
                msg = (
                    f"modified path {rel} is outside VENDOR_BACKEND_SCOPE="
                    f"{backend_scope!r}"
                )
                raise ValueError(msg)


def _load_allowed_regexes_by_pair(
    root: Path,
) -> dict[tuple[str, str], tuple[re.Pattern[str], ...]]:
    sources_path = root / "pack" / "unsure_sources.yaml"
    _require(sources_path.is_file(), "missing pack/unsure_sources.yaml")
    data = _load_yaml_strict(sources_path, "pack/unsure_sources.yaml")
    _require(isinstance(data, dict), "pack/unsure_sources.yaml must be a mapping")
    result: dict[tuple[str, str], tuple[re.Pattern[str], ...]] = {}
    for src in data.get("sources") or []:
        if not isinstance(src, dict):
            continue
        backend = str(src.get("backend") or "")
        patterns = tuple(
            re.compile(str(pat)) for pat in (src.get("allowed_image_regexes") or [])
        )
        for svc in src.get("services") or []:
            result[(backend, str(svc))] = patterns
    return result


def _parse_rule_args_map(args: list[Any], idx: int, backend: str) -> dict[str, str]:
    default_preserve = backend in VENDOR_BACKENDS
    parsed_preserve: bool | None = None
    parsed_squash: bool | None = None
    arg_map: dict[str, str] = {}

    for raw_arg in args:
        _require(
            isinstance(raw_arg, str) and bool(ARG_ASSIGN_RE.fullmatch(raw_arg)),
            f"pack/matrix.yaml rules[{idx}] has invalid build arg: {raw_arg!r}",
        )
        key, value = raw_arg.split("=", 1)
        _require(
            key not in arg_map,
            f"pack/matrix.yaml rules[{idx}] has duplicate build arg key: {key!r}",
        )
        arg_map[key] = value
        if key == "PACK_PRESERVE_BASE_LAYERS":
            _require(
                value in VALID_BOOL_VALUES,
                f"pack/matrix.yaml rules[{idx}] invalid PACK_PRESERVE_BASE_LAYERS={value!r}",
            )
            parsed_preserve = value == "true"
        elif key == "PACK_SQUASH":
            _require(
                value in VALID_BOOL_VALUES,
                f"pack/matrix.yaml rules[{idx}] invalid PACK_SQUASH={value!r}",
            )
            parsed_squash = value == "true"
        elif key.startswith("PACK_"):
            msg = f"pack/matrix.yaml rules[{idx}] unknown PACK_* control arg: {key!r}"
            raise ValueError(msg)

    preserve = parsed_preserve if parsed_preserve is not None else default_preserve
    squash = parsed_squash if parsed_squash is not None else preserve
    _require(
        not (squash and not preserve),
        f"pack/matrix.yaml rules[{idx}] ({backend}): PACK_SQUASH=true requires preserve_base_layers=true",
    )
    return arg_map


def _validate_proposal(
    candidate_dir: Path,
    pack_run_url: str | None,
    backend_scope: str | None,
) -> dict[str, Any]:
    proposal_path = candidate_dir / ".auto-sync-unsure" / "proposal.json"
    _require(proposal_path.is_file(), "missing .auto-sync-unsure/proposal.json")
    raw = _load_json_strict(proposal_path, ".auto-sync-unsure/proposal.json")
    _require(
        isinstance(raw, dict),
        ".auto-sync-unsure/proposal.json must be a JSON object",
    )

    allowed_top = {
        "schema_version",
        "summary",
        "versions",
        "pack_run_url",
        "subscriptions",
    }
    unknown_top = sorted(set(raw) - allowed_top)
    _require(
        not unknown_top,
        f".auto-sync-unsure/proposal.json has unknown top-level keys: {unknown_top}",
    )
    _require(
        raw.get("schema_version") == 1
        and not isinstance(raw.get("schema_version"), bool),
        ".auto-sync-unsure/proposal.json schema_version must be integer 1",
    )
    summary = raw.get("summary")
    _require(
        isinstance(summary, str) and bool(summary.strip()),
        ".auto-sync-unsure/proposal.json summary must be a non-empty string",
    )

    if "pack_run_url" in raw and raw["pack_run_url"] is not None:
        pru = raw["pack_run_url"]
        _require(
            isinstance(pru, str) and bool(PACK_RUN_URL_RE.fullmatch(pru)),
            f".auto-sync-unsure/proposal.json invalid pack_run_url: {pru!r}",
        )

    subs = raw.get("subscriptions")
    _require(
        isinstance(subs, dict),
        ".auto-sync-unsure/proposal.json subscriptions must be an object",
    )
    _require(
        set(subs.keys()) == set(SUBSCRIPTIONS),
        f".auto-sync-unsure/proposal.json subscriptions must contain exact keys {list(SUBSCRIPTIONS)}",
    )

    found_pack_run_url = (
        raw.get("pack_run_url") == pack_run_url if pack_run_url else True
    )
    for sub_id in SUBSCRIPTIONS:
        backend, service = sub_id.split("/", 1)
        entry = subs[sub_id]
        _require(
            isinstance(entry, dict),
            f"subscriptions[{sub_id!r}] must be an object",
        )
        status = entry.get("status")
        _require(
            isinstance(status, str) and status in STATUSES,
            f"subscriptions[{sub_id!r}].status invalid: {status!r}",
        )
        if backend_scope in VENDOR_BACKENDS and backend != backend_scope:
            _require(
                status == "unchanged",
                f"subscriptions[{sub_id!r}] must stay 'unchanged' under VENDOR_BACKEND_SCOPE={backend_scope!r}",
            )
        reason = entry.get("reason")
        _require(
            isinstance(reason, str) and bool(reason.strip()),
            f"subscriptions[{sub_id!r}].reason must be non-empty",
        )
        if pack_run_url and pack_run_url in reason:
            found_pack_run_url = True

        sources = entry.get("sources")
        _require(
            isinstance(sources, list),
            f"subscriptions[{sub_id!r}].sources must be a list",
        )
        for s_idx, src_url in enumerate(sources):
            validated_url = _validate_https_url(
                src_url,
                f"subscriptions[{sub_id!r}].sources[{s_idx}]",
            )
            if pack_run_url and validated_url == pack_run_url:
                found_pack_run_url = True

        overlay_args = entry.get("overlay_args", {})
        _require(
            isinstance(overlay_args, dict)
            and all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in overlay_args.items()
            ),
            f"subscriptions[{sub_id!r}].overlay_args must be a string-to-string object",
        )

        patches = entry.get("patches", [])
        _require(
            isinstance(patches, list),
            f"subscriptions[{sub_id!r}].patches must be a list",
        )
        for p_idx, patch_item in enumerate(patches):
            _require(
                isinstance(patch_item, dict),
                f"subscriptions[{sub_id!r}].patches[{p_idx}] must be an object",
            )
            p_path = patch_item.get("path")
            p_disp = patch_item.get("disposition")
            p_reason = patch_item.get("reason")
            _require(
                isinstance(p_path, str)
                and p_path.startswith(f"pack/{backend}/patches/"),
                f"subscriptions[{sub_id!r}].patches[{p_idx}].path must be under pack/{backend}/patches/",
            )
            _require(
                isinstance(p_disp, str) and p_disp in DISPOSITIONS,
                f"subscriptions[{sub_id!r}].patches[{p_idx}].disposition invalid: {p_disp!r}",
            )
            _require(
                isinstance(p_reason, str) and bool(p_reason.strip()),
                f"subscriptions[{sub_id!r}].patches[{p_idx}].reason must be non-empty",
            )
            if p_disp in {"retain", "adapt", "add"}:
                _require(
                    (candidate_dir / p_path).is_file(),
                    f"patch {p_path} marked {p_disp} does not exist",
                )
            elif p_disp == "remove":
                _require(
                    not (candidate_dir / p_path).exists(),
                    f"patch {p_path} marked remove still exists",
                )

        if status == "ready":
            _require(
                bool(sources),
                f"subscriptions[{sub_id!r}] is ready and requires non-empty sources",
            )
            rt = entry.get("runtime")
            _require(
                isinstance(rt, str) and bool(RUNTIME_LINE_RE.fullmatch(rt)),
                f"subscriptions[{sub_id!r}].runtime must be major.minor, got {rt!r}",
            )
            orig_rt = entry.get("original_backend_version")
            _require(
                isinstance(orig_rt, str) and bool(BARE_VERSION_RE.match(orig_rt)),
                f"subscriptions[{sub_id!r}].original_backend_version invalid: {orig_rt!r}",
            )
            eng = entry.get("engine_version")
            _require(
                isinstance(eng, str) and bool(BARE_VERSION_RE.match(eng)),
                f"subscriptions[{sub_id!r}].engine_version must be bare PEP 440, got {eng!r}",
            )
            try:
                Version(eng)
            except InvalidVersion as exc:
                msg = (
                    f"subscriptions[{sub_id!r}].engine_version invalid PEP 440: {eng!r}"
                )
                raise ValueError(msg) from exc
            base_img = entry.get("base_image")
            _require(
                isinstance(base_img, str)
                and bool(DIGEST_PINNED_REF_RE.fullmatch(base_img)),
                f"subscriptions[{sub_id!r}].base_image must be digest-pinned (@sha256:...), got {base_img!r}",
            )
            _require(
                not VANILLA_REF_RE.search(base_img),
                f"subscriptions[{sub_id!r}].base_image forbids -vanilla tag: {base_img!r}",
            )
            _ = service

    if pack_run_url:
        _require(
            found_pack_run_url,
            f".auto-sync-unsure/proposal.json must reference PACK_RUN_URL ({pack_run_url})",
        )
    return raw


def _validate_matrix_and_recipes(
    candidate_dir: Path,
    base_dir: Path | None,
    proposal: dict[str, Any],
    allowed_regexes: dict[tuple[str, str], tuple[re.Pattern[str], ...]],
) -> dict[tuple[str, str], dict[str, str]]:
    matrix_path = candidate_dir / "pack" / "matrix.yaml"
    _require(matrix_path.is_file(), "missing pack/matrix.yaml")
    data = _load_yaml_strict(matrix_path, "pack/matrix.yaml")
    _require(
        isinstance(data, dict) and set(data.keys()) == {"rules"},
        "pack/matrix.yaml must contain only top-level 'rules'",
    )
    rules = data["rules"]
    _require(
        isinstance(rules, list) and bool(rules),
        "pack/matrix.yaml rules must be a non-empty list",
    )

    base_non_vendor_rules: list[dict[str, Any]] | None = None
    if base_dir is not None and (base_dir / "pack" / "matrix.yaml").is_file():
        base_data = _load_yaml_strict(
            base_dir / "pack" / "matrix.yaml",
            "baseline pack/matrix.yaml",
        )
        base_non_vendor_rules = [
            r
            for r in (base_data.get("rules") or [])
            if isinstance(r, dict)
            and str(r.get("backend") or "") not in VENDOR_BACKENDS
        ]

    cand_non_vendor_rules: list[dict[str, Any]] = []
    vendor_args_by_pair: dict[tuple[str, str], dict[str, str]] = {}

    for idx, rule in enumerate(rules):
        _require(
            isinstance(rule, dict),
            f"pack/matrix.yaml rules[{idx}] must be a mapping",
        )
        unknown = sorted(set(rule.keys()) - ALLOWED_RULE_KEYS)
        _require(
            not unknown,
            f"pack/matrix.yaml rules[{idx}] has unknown keys: {unknown}",
        )
        backend = str(rule.get("backend") or "")
        services = rule.get("services")
        _require(
            isinstance(services, list) and bool(services),
            f"pack/matrix.yaml rules[{idx}] services must be non-empty",
        )
        if backend not in VENDOR_BACKENDS:
            cand_non_vendor_rules.append(rule)
            continue

        _require(
            len(services) == 1 and services[0] in VENDOR_SERVICES,
            f"pack/matrix.yaml rules[{idx}] ({backend}) must be split to a single vendor service, got {services!r}",
        )
        svc = str(services[0])
        platforms = rule.get("platforms") or []
        _require(
            platforms == ["linux/amd64"],
            f"pack/matrix.yaml rules[{idx}] ({backend}/{svc}) platforms must be ['linux/amd64'], got {platforms!r}",
        )
        arg_map = _parse_rule_args_map(list(rule.get("args") or []), idx, backend)
        pair = (backend, svc)
        _require(
            pair not in vendor_args_by_pair,
            f"pack/matrix.yaml has duplicate rule for {backend}/{svc}",
        )
        vendor_args_by_pair[pair] = arg_map

        for key, val in arg_map.items():
            _require(
                not VANILLA_REF_RE.search(val),
                f"pack/matrix.yaml rules[{idx}] ({backend}/{svc}) retains retired -vanilla ref in {key}={val!r}",
            )

    if base_non_vendor_rules is not None:
        _require(
            cand_non_vendor_rules == base_non_vendor_rules,
            "pack/matrix.yaml modified non-vendor rules outside Auto Sync Unsure scope",
        )

    # Validate each vendor subscription consistency with matrix.yaml & allowlists.
    subs = proposal["subscriptions"]
    for sub_id in SUBSCRIPTIONS:
        backend, svc = sub_id.split("/", 1)
        entry = subs[sub_id]
        arg_map = vendor_args_by_pair.get((backend, svc))
        if arg_map is None:
            msg = f"pack/matrix.yaml missing rule for {sub_id}"
            raise ValueError(msg)
        if entry["status"] != "ready":
            continue

        b_upper = backend.upper()
        s_upper = svc.upper()
        base_key = f"{s_upper}_BASE_IMAGE"
        actual_base = arg_map.get(base_key, "")
        _require(
            actual_base == entry["base_image"],
            f"pack/matrix.yaml {sub_id} {base_key}={actual_base!r} != proposal.base_image={entry['base_image']!r}",
        )
        m_pin = DIGEST_PINNED_REF_RE.fullmatch(actual_base)
        if m_pin is None:
            msg = f"pack/matrix.yaml {sub_id} {base_key} must carry @sha256 digest pin"
            raise ValueError(msg)
        unpinned_ref = m_pin.group(1)
        patterns = allowed_regexes.get((backend, svc), ())
        _require(
            any(pat.fullmatch(unpinned_ref) for pat in patterns),
            f"pack/matrix.yaml {sub_id} {base_key} ({unpinned_ref!r}) is outside pack/unsure_sources.yaml allowed_image_regexes",
        )
        _require(
            arg_map.get(f"{b_upper}_VERSION") == entry["original_backend_version"],
            f"pack/matrix.yaml {sub_id} {b_upper}_VERSION mismatches proposal",
        )
        _require(
            arg_map.get(f"{s_upper}_VERSION") == entry["engine_version"],
            f"pack/matrix.yaml {sub_id} {s_upper}_VERSION mismatches proposal",
        )
        for ov_key, ov_val in (entry.get("overlay_args") or {}).items():
            _require(
                arg_map.get(ov_key) == ov_val,
                f"pack/matrix.yaml {sub_id} missing or mismatched overlay arg {ov_key}={ov_val!r}",
            )
        if sub_id == "hggc/vllm":
            _require(
                bool(arg_map.get("VLLM_OMNI_VERSION"))
                and bool(arg_map.get("VLLM_CACHE_DIT_VERSION")),
                "ready hggc/vllm rule must pin both VLLM_OMNI_VERSION and VLLM_CACHE_DIT_VERSION",
            )

    # Validate thin vendor Dockerfiles preserve tini, match matrix.yaml pre-FROM ARG defaults,
    # and never reintroduce -vanilla or heavy tools.
    pre_from_arg_re = re.compile(r"^\s*ARG\s+([A-Z][A-Z0-9_]*)=(.+?)\s*$")
    for backend in sorted(VENDOR_BACKENDS):
        for svc in VENDOR_SERVICES:
            df_path = candidate_dir / "pack" / backend / f"Dockerfile.{svc}"
            _require(df_path.is_file(), f"missing vendor Dockerfile: {df_path}")
            df_text = df_path.read_text(encoding="utf-8")
            _require(
                not CONFLICT_MARKER_RE.search(df_text),
                f"pack/{backend}/Dockerfile.{svc} contains Git conflict markers",
            )
            _require(
                not VANILLA_REF_RE.search(df_text),
                f"pack/{backend}/Dockerfile.{svc} references retired -vanilla tag",
            )
            _require(
                "/usr/local/bin/tini" in df_text and "TINI_VERSION" in df_text,
                f"pack/{backend}/Dockerfile.{svc} must preserve tini installation",
            )
            _require(
                not FORBIDDEN_THIN_TOOLS_RE.search(df_text),
                f"pack/{backend}/Dockerfile.{svc} installs forbidden build/debug tools",
            )
            pre_from_args: dict[str, str] = {}
            for line in df_text.splitlines():
                if line.strip().upper().startswith("FROM "):
                    break
                m_arg = pre_from_arg_re.match(line)
                if m_arg is not None:
                    pre_from_args[m_arg.group(1)] = m_arg.group(2)
            arg_map = vendor_args_by_pair[(backend, svc)]
            for key in (
                f"{backend.upper()}_VERSION",
                f"{svc.upper()}_VERSION",
                f"{svc.upper()}_BASE_IMAGE",
            ):
                _require(
                    pre_from_args.get(key) == arg_map.get(key),
                    f"pack/{backend}/Dockerfile.{svc} pre-FROM ARG {key}={pre_from_args.get(key)!r} != pack/matrix.yaml {key}={arg_map.get(key)!r}",
                )

    # Validate top-level proposal.versions reflects effective pack/matrix.yaml versions
    # (never advertising unverified blocked upstream versions as updated).
    versions_map = proposal.get("versions")
    if versions_map is not None:
        _require(
            isinstance(versions_map, dict)
            and all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in versions_map.items()
            ),
            ".auto-sync-unsure/proposal.json versions must be a string-to-string object",
        )
        for sub_id in SUBSCRIPTIONS:
            backend, svc = sub_id.split("/", 1)
            ver_key = f"{backend}-{svc}"
            if ver_key not in versions_map:
                continue
            expected_ver = vendor_args_by_pair[(backend, svc)].get(
                f"{svc.upper()}_VERSION",
                "",
            )
            recorded_ver = versions_map[ver_key].removeprefix("v")
            _require(
                recorded_ver == expected_ver,
                f".auto-sync-unsure/proposal.json versions[{ver_key!r}]={versions_map[ver_key]!r} must match effective pack/matrix.yaml {svc.upper()}_VERSION={expected_ver!r} (do not record unverified blocked upstream versions)",
            )

    # Validate expand_matrix.sh succeeds for every vendor backend/target if yq is available.
    if (
        shutil.which("yq") is not None
        and (candidate_dir / "pack" / "expand_matrix.sh").is_file()
    ):
        with tempfile.TemporaryDirectory(prefix="unsure-expand-") as tmpdir:
            for backend in sorted(VENDOR_BACKENDS):
                for svc in VENDOR_SERVICES:
                    proc = subprocess.run(  # noqa: S603 - fixed local repo script.
                        ["bash", str(candidate_dir / "pack" / "expand_matrix.sh")],  # noqa: S607
                        cwd=candidate_dir,
                        env={
                            "PATH": os.environ.get(
                                "PATH",
                                "/usr/local/bin:/usr/bin:/bin",
                            ),
                            "INPUT_BACKEND": backend,
                            "INPUT_TARGET": svc,
                            "INPUT_WORKSPACE": str(candidate_dir / "pack"),
                            "INPUT_TEMPDIR": tmpdir,
                        },
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    _require(
                        proc.returncode == 0,
                        f"pack/expand_matrix.sh failed for {backend}/{svc}: {proc.stderr or proc.stdout}",
                    )

    return vendor_args_by_pair


def _published_row_lines(text: str, promote: Any) -> list[str]:
    rows: list[str] = []
    inside = False
    for line in text.splitlines():
        s = line.strip()
        if s == promote.START:
            inside = True
            continue
        if s == promote.END:
            inside = False
            continue
        if inside and s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s[1:-1].split("|")]
            if len(cells) == len(promote.COLUMNS) and cells[-1] == "published":
                rows.append(s)
    return rows


def _validate_support_records_and_floor(
    candidate_dir: Path,
    base_dir: Path | None,
    proposal: dict[str, Any],
) -> None:
    promote = _load_promote_support(candidate_dir)
    support_path = candidate_dir / "docs" / "support-records.md"
    runners_path = candidate_dir / "docs" / "supported-runners.md"
    catalog_path = candidate_dir / "gpustack_runner" / "runner.py.json"
    _require(support_path.is_file(), "missing docs/support-records.md")
    _require(runners_path.is_file(), "missing docs/supported-runners.md")
    _require(catalog_path.is_file(), "missing gpustack_runner/runner.py.json")

    support_text = support_path.read_text(encoding="utf-8")
    _require(
        not CONFLICT_MARKER_RE.search(support_text),
        "docs/support-records.md contains Git conflict markers",
    )
    try:
        cand_records = promote.parse_support(support_text, require_explicit=True)
    except promote.PromoteSupportError as exc:
        msg = f"docs/support-records.md invalid: {exc}"
        raise ValueError(msg) from exc

    for rec in cand_records:
        if rec["status"] == "historical":
            continue
        _require(
            bool(RUNTIME_LINE_RE.fullmatch(str(rec["runtime"]))),
            f"docs/support-records.md Runtime must be major.minor, got {rec['runtime']!r}",
        )

    base_ref_dir = base_dir if base_dir is not None else candidate_dir
    base_support_text = (base_ref_dir / "docs" / "support-records.md").read_text(
        encoding="utf-8",
    )
    _require(
        _published_row_lines(support_text, promote)
        == _published_row_lines(base_support_text, promote),
        "docs/support-records.md altered, added, or removed published rows",
    )

    # Build baseline published + active floor index from baseline files.
    published_tuples: set[tuple[str, Version, str, str, Version]] = set()
    active_by_pair: dict[tuple[str, str], list[tuple[Version, Version]]] = {}

    for rec in promote.parse_support(base_support_text, require_explicit=True):
        rt_v = promote._runtime_version(str(rec["runtime"]))  # noqa: SLF001
        eng_v = Version(str(rec["engine_version"]))
        key = (
            str(rec["backend"]),
            rt_v,
            str(rec["service"]),
            str(rec["variant"]),
            eng_v,
        )
        if rec["status"] == "published":
            published_tuples.add(key)
        active_by_pair.setdefault((key[0], key[2]), []).append((rt_v, eng_v))

    for rec in promote.parse_support(
        (base_ref_dir / "docs" / "supported-runners.md").read_text(encoding="utf-8"),
    ):
        rt_v = promote._runtime_version(str(rec["runtime"]))  # noqa: SLF001
        eng_v = Version(str(rec["engine_version"]))
        key = (
            str(rec["backend"]),
            rt_v,
            str(rec["service"]),
            str(rec["variant"]),
            eng_v,
        )
        published_tuples.add(key)
        active_by_pair.setdefault((key[0], key[2]), []).append((rt_v, eng_v))

    catalog = json.loads(
        (base_ref_dir / "gpustack_runner" / "runner.py.json").read_text(
            encoding="utf-8",
        ),
    )
    for entry in catalog:
        if not isinstance(entry, dict):
            continue
        b = str(entry.get("backend") or "")
        rt = str(entry.get("backend_version") or "")
        s = str(entry.get("service") or "")
        var = str(entry.get("backend_variant") or "").lower()
        ev = str(entry.get("service_version") or "")
        if not all((b, rt, s, ev)):
            continue
        try:
            rt_v = promote._runtime_version(rt)  # noqa: SLF001
            eng_v = promote.version(ev)
        except (promote.PromoteSupportError, InvalidVersion):
            continue
        published_tuples.add((b, rt_v, s, var, eng_v))
        if not entry.get("deprecated", False):
            active_by_pair.setdefault((b, s), []).append((rt_v, eng_v))

    # Identify ready subscriptions carried over unchanged from baseline proposal.json
    # (for example, on main or a merge-runner PR after Pack promotes prepared -> published).
    baseline_same_ready: set[str] = set()
    if base_dir is None or base_dir == candidate_dir:
        baseline_same_ready = set(SUBSCRIPTIONS)
    elif (base_dir / ".auto-sync-unsure" / "proposal.json").is_file():
        base_prop = _load_json_strict(
            base_dir / ".auto-sync-unsure" / "proposal.json",
            "baseline .auto-sync-unsure/proposal.json",
        )
        base_subs = (
            base_prop.get("subscriptions") if isinstance(base_prop, dict) else None
        )
        if isinstance(base_subs, dict):
            for sub_id in SUBSCRIPTIONS:
                b_ent = base_subs.get(sub_id)
                c_ent = proposal["subscriptions"][sub_id]
                if (
                    isinstance(b_ent, dict)
                    and b_ent.get("status") == "ready"
                    and c_ent.get("status") == "ready"
                    and b_ent.get("runtime") == c_ent.get("runtime")
                    and b_ent.get("engine_version") == c_ent.get("engine_version")
                    and b_ent.get("base_image") == c_ent.get("base_image")
                ):
                    baseline_same_ready.add(sub_id)

    # Every ready vendor subscription must have a matching prepared (or carried-over published)
    # row and pass the monotonic version floor.
    records_by_status: dict[
        str,
        set[tuple[str, Version, str, str, Version, tuple[str, ...]]],
    ] = {"prepared": set(), "published": set()}
    for rec in cand_records:
        rec_status = str(rec["status"])
        if rec_status in records_by_status:
            records_by_status[rec_status].add(
                (
                    str(rec["backend"]),
                    promote._runtime_version(str(rec["runtime"])),  # noqa: SLF001
                    str(rec["service"]),
                    str(rec["variant"]),
                    Version(str(rec["engine_version"])),
                    tuple(sorted(rec["platforms"])),
                ),
            )
    for sub_id in SUBSCRIPTIONS:
        entry = proposal["subscriptions"][sub_id]
        if entry["status"] != "ready":
            continue
        backend, svc = sub_id.split("/", 1)
        rt_v = promote._runtime_version(str(entry["runtime"]))  # noqa: SLF001
        eng_v = Version(str(entry["engine_version"]))
        pub_key = (backend, rt_v, svc, "", eng_v)
        is_carried_over = sub_id in baseline_same_ready
        is_already_published = pub_key in published_tuples
        if not is_carried_over:
            _require(
                not is_already_published,
                f"ready subscription {sub_id} ({entry['runtime']}/{entry['engine_version']}) is already published",
            )
        # Monotonic floor check.
        floor_entries = active_by_pair.get((backend, svc), [])
        same_rt_max = max((e for r, e in floor_entries if r == rt_v), default=None)
        if same_rt_max is not None:
            _require(
                eng_v >= same_rt_max,
                f"ready subscription {sub_id} ({entry['engine_version']}) downgrades below floor {same_rt_max} on runtime {entry['runtime']}",
            )
        elif floor_entries:
            max_rt = max(r for r, _ in floor_entries)
            overall_max = max(e for _, e in floor_entries)
            if rt_v < max_rt:
                _require(
                    eng_v >= overall_max,
                    f"ready subscription {sub_id} ({entry['engine_version']}) on older runtime {entry['runtime']} is below floor {overall_max}",
                )
        row_key = (backend, rt_v, svc, "", eng_v, ("linux/amd64",))
        if is_carried_over and is_already_published:
            _require(
                row_key in records_by_status["prepared"]
                or row_key in records_by_status["published"],
                f"docs/support-records.md missing prepared or published row for ready subscription {sub_id} ({entry['runtime']}/{entry['engine_version']} linux/amd64)",
            )
        else:
            _require(
                row_key in records_by_status["prepared"],
                f"docs/support-records.md missing prepared row for ready subscription {sub_id} ({entry['runtime']}/{entry['engine_version']} linux/amd64)",
            )


def _validate_host_receipts(
    proposal: dict[str, Any],
    vendor_args_by_pair: dict[tuple[str, str], dict[str, str]],
    evidence_dir: Path,
) -> None:
    """Verify every ready subscription against host-written MCP verification receipts."""
    ready_subs = [
        sub_id
        for sub_id in SUBSCRIPTIONS
        if proposal["subscriptions"][sub_id]["status"] == "ready"
    ]
    if not ready_subs:
        return

    receipt_file = evidence_dir / "verified.jsonl"
    _require(
        receipt_file.is_file(),
        f"missing host verification receipts ({receipt_file}) for ready subscriptions: {ready_subs}",
    )

    oci_receipts: list[dict[str, Any]] = []
    flytiger_receipts: list[dict[str, Any]] = []
    for raw_line in receipt_file.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        rec = json.loads(raw_line)
        if not isinstance(rec, dict) or rec.get("status") != "ok":
            continue
        kind = rec.get("kind")
        if kind == "oci_image":
            oci_receipts.append(rec)
        elif kind == "flytiger_overlay":
            flytiger_receipts.append(rec)

    for sub_id in ready_subs:
        backend, svc = sub_id.split("/", 1)
        entry = proposal["subscriptions"][sub_id]
        arg_map = vendor_args_by_pair[(backend, svc)]

        matched_oci = [
            rec
            for rec in oci_receipts
            if rec.get("backend") == backend
            and rec.get("service") == svc
            and rec.get("pinned_image_ref") == entry["base_image"]
            and rec.get("runtime_major_minor") == entry["runtime"]
            and rec.get("original_backend_version") == entry["original_backend_version"]
        ]
        _require(
            bool(matched_oci),
            f"ready subscription {sub_id} lacks matching host-verified inspect_oci_image receipt for {entry['base_image']} (runtime {entry['runtime']} / {entry['original_backend_version']})",
        )

        if sub_id == "hggc/vllm":
            matched_ft = [
                rec
                for rec in flytiger_receipts
                if rec.get("engine_version") == entry["engine_version"]
                and (rec.get("extra_build_args") or {}).get("VLLM_OMNI_VERSION")
                == arg_map.get("VLLM_OMNI_VERSION")
                and (rec.get("extra_build_args") or {}).get("VLLM_CACHE_DIT_VERSION")
                == arg_map.get("VLLM_CACHE_DIT_VERSION")
            ]
            _require(
                bool(matched_ft),
                f"ready hggc/vllm lacks matching host-verified verify_flytiger_overlay receipt for VLLM_OMNI_VERSION={arg_map.get('VLLM_OMNI_VERSION')!r} / VLLM_CACHE_DIT_VERSION={arg_map.get('VLLM_CACHE_DIT_VERSION')!r}",
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=Path(os.environ.get("LOOPWRIGHT_CANDIDATE_DIR", ".")),
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=(
            Path(os.environ["LOOPWRIGHT_BASE_DIR"])
            if os.environ.get("LOOPWRIGHT_BASE_DIR")
            else None
        ),
    )
    args = parser.parse_args(argv)

    candidate_dir = args.candidate_dir.resolve()
    base_dir = args.base_dir.resolve() if args.base_dir is not None else None

    raw_scope = (os.environ.get("VENDOR_BACKEND_SCOPE") or "").strip()
    backend_scope = raw_scope if raw_scope and raw_scope != "all" else None
    pack_run_url = (os.environ.get("PACK_RUN_URL") or "").strip() or None
    evidence_env = (os.environ.get("UNSURE_CHECK_EVIDENCE_DIR") or "").strip()
    evidence_dir = Path(evidence_env) if evidence_env else None

    try:
        if backend_scope is not None:
            _require(
                backend_scope in VENDOR_BACKENDS,
                f"invalid VENDOR_BACKEND_SCOPE: {backend_scope!r}",
            )
        if base_dir is not None:
            changed = _diff_changed_paths(candidate_dir, base_dir)
            _validate_scope(changed, backend_scope)

        allowed_regexes = _load_allowed_regexes_by_pair(candidate_dir)
        proposal = _validate_proposal(candidate_dir, pack_run_url, backend_scope)
        vendor_args = _validate_matrix_and_recipes(
            candidate_dir,
            base_dir,
            proposal,
            allowed_regexes,
        )
        _validate_support_records_and_floor(candidate_dir, base_dir, proposal)
        if evidence_dir is not None:
            _validate_host_receipts(proposal, vendor_args, evidence_dir)
    except ValueError as exc:
        print(f"auto-sync-unsure candidate validation failed: {exc}", file=sys.stderr)
        return 1

    print("auto-sync-unsure candidate checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
