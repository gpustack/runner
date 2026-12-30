#!/usr/bin/env bash

set -eo pipefail

INPUT_POST_OPERATION=${INPUT_POST_OPERATION:-""}
INPUT_BACKEND="${INPUT_BACKEND:-"all"}"
INPUT_TARGET=${INPUT_TARGET:-""}
INPUT_FOR_RELEASE=${INPUT_FOR_RELEASE:-"false"}
INPUT_RUNNER_PROFILE=${INPUT_RUNNER_PROFILE:-"normal"}
SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
INPUT_WORKSPACE="${INPUT_WORKSPACE:-"${SCRIPT_DIR}"}"
INPUT_TEMPDIR="${INPUT_TEMPDIR:-"/tmp"}"

if [[ -z "${INPUT_TARGET}" ]]; then
    echo "[ERROR] No target specified. Please set the INPUT_TARGET input." >&2
    exit 1
fi

MATRIX_WORKSPACE="${INPUT_WORKSPACE}"
if [[ -n "${INPUT_POST_OPERATION}" ]]; then
    MATRIX_WORKSPACE="${MATRIX_WORKSPACE}/.post_operation/${INPUT_POST_OPERATION}"
fi
echo "[INFO] Using workspace: ${MATRIX_WORKSPACE}"
echo "[INFO] Using tempdir: ${INPUT_TEMPDIR}"
echo "[INFO] Expanding matrix for backend: ${INPUT_BACKEND}, target: ${INPUT_TARGET}, for_release: ${INPUT_FOR_RELEASE}, runner_profile: ${INPUT_RUNNER_PROFILE}"

EXPAND_RESULT="$(
    EXPAND_RESOLVER="${SCRIPT_DIR}/resolve_dockerfile.sh" \
    EXPAND_MATRIX_FILE="${MATRIX_WORKSPACE}/matrix.yaml" \
    INPUT_POST_OPERATION="${INPUT_POST_OPERATION}" \
    INPUT_BACKEND="${INPUT_BACKEND}" \
    INPUT_TARGET="${INPUT_TARGET}" \
    INPUT_FOR_RELEASE="${INPUT_FOR_RELEASE}" \
    INPUT_RUNNER_PROFILE="${INPUT_RUNNER_PROFILE}" \
    INPUT_WORKSPACE="${INPUT_WORKSPACE}" \
    INPUT_ARGS="${INPUT_ARGS:-}" \
    INPUT_TAG="${INPUT_TAG:-}" \
    python3 - <<'PY'
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

PRIMARY_BACKENDS = frozenset({"cuda", "rocm", "cann"})
FLAVOR_RE = re.compile(r"\A[a-z0-9][a-z0-9_-]*\Z", re.ASCII)
ARG_DECL_RE = re.compile(r"^ARG\s+([A-Za-z0-9_]+)(?:=(.*)|\s*)$")
ASSIGNMENT_RE = re.compile(r"\A([A-Za-z_][A-Za-z0-9_]*)=(.*)\Z", re.DOTALL)
VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
RESERVED_ENV_KEYS = frozenset(
    {
        "ORIGINAL_BACKEND_VERSION",
        "BACKEND_VERSION",
        "BACKEND_VARIANT",
        "SERVICE_VERSION",
        "TAG",
        "TAG_X",
        "TAG_XY",
        "BASE_IMAGE",
        "SERVICE_BASE_IMAGE",
        "BACKEND_BASE_IMAGE",
    }
)


def _fail(message: str) -> None:
    print(f"[ERROR] {message}", file=sys.stderr)
    sys.exit(1)


def _load_rules(matrix_file: Path) -> list[dict[str, Any]]:
    proc = subprocess.run(
        ["yq", ".[]", "--output-format", "json", "--indent", "0", str(matrix_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "yq failed"
        _fail(f"Failed to read {matrix_file}: {detail}")
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        _fail(f"Invalid JSON from yq for {matrix_file}: {exc}")
    if not isinstance(parsed, list):
        _fail(f"Expected rule list in {matrix_file}")
    return parsed


def _parse_extra_args(raw: str) -> list[str]:
    if not raw:
        return []
    result: list[str] = []
    for line in raw.split("\n"):
        for token in line.split(" "):
            if token and token != "null":
                result.append(token)
    return result


def _validate_flavor(raw_flavor: Any, rule_idx: int) -> str:
    if raw_flavor is None:
        return ""
    if isinstance(raw_flavor, str) and FLAVOR_RE.fullmatch(raw_flavor):
        return raw_flavor
    _fail(f"Invalid Dockerfile flavor for rule {rule_idx}")
    return ""


def _resolve_dockerfile(
    resolver: str,
    workspace: str,
    backend: str,
    target: str,
    post_operation: str,
    flavor: str,
) -> Path:
    proc = subprocess.run(
        ["bash", resolver, workspace, backend, target, post_operation, flavor],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        elif proc.stdout:
            sys.stderr.write(proc.stdout)
        sys.exit(proc.returncode or 1)
    return Path(proc.stdout.strip())


def _parse_dockerfile_args(
    dockerfile: Path,
) -> tuple[list[str], list[tuple[str, str | None]]]:
    full_args: list[str] = []
    arg_decls: list[tuple[str, str | None]] = []
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        match = ARG_DECL_RE.match(line)
        if not match:
            continue
        key = match.group(1)
        raw_val = match.group(2)
        if raw_val is None:
            arg_decls.append((key, None))
            continue
        val = raw_val.rstrip()
        if val.startswith('"'):
            val = val[1:]
        if val.endswith('"'):
            val = val[:-1]
        full_args.append(f"{key}={val}")
        arg_decls.append((key, val))
    return full_args, arg_decls


def _split_assignment(item: Any) -> tuple[str, str]:
    if not isinstance(item, str):
        _fail(f"Invalid build arg assignment: {item}")
    match = ASSIGNMENT_RE.match(item)
    if not match:
        _fail(f"Invalid build arg assignment: {item}")
    return match.group(1), match.group(2)


def _parse_bool_arg(key: str, value: str, backend: str) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    _fail(
        f"Invalid {key} value '{value}' for backend '{backend}' "
        "(expected 'true' or 'false')"
    )
    return False


def _parse_rule_policy(
    backend: str,
    merged_args: list[Any],
    post_operation: str,
) -> tuple[bool, bool, list[str]]:
    default_preserve = (post_operation == "") and (backend not in PRIMARY_BACKENDS)
    parsed_preserve: bool | None = None
    parsed_squash: bool | None = None
    docker_args: list[str] = []

    for item in merged_args:
        key, value = _split_assignment(item)
        if key == "PACK_PRESERVE_BASE_LAYERS":
            parsed_preserve = _parse_bool_arg(key, value, backend)
        elif key == "PACK_SQUASH":
            parsed_squash = _parse_bool_arg(key, value, backend)
        elif key.startswith("PACK_"):
            _fail(f"Unknown PACK_* control arg '{key}' for backend '{backend}'")
        else:
            docker_args.append(item)

    preserve_base_layers = (
        parsed_preserve if parsed_preserve is not None else default_preserve
    )
    squash = parsed_squash if parsed_squash is not None else preserve_base_layers
    if squash and not preserve_base_layers:
        _fail(
            f"Invalid policy for backend '{backend}': "
            "PACK_SQUASH=true requires preserve_base_layers=true"
        )
    return preserve_base_layers, squash, docker_args


def _interpolate_vars(raw_value: str, env: dict[str, str]) -> str:
    return VAR_REF_RE.sub(lambda match: env.get(match.group(1), ""), raw_value)


def _split_dot_fields(value: str, count: int) -> list[str]:
    parts = value.split(".", count - 1) if value else []
    while len(parts) < count:
        parts.append("")
    return parts


def main() -> None:
    resolver = os.environ["EXPAND_RESOLVER"]
    matrix_file = Path(os.environ["EXPAND_MATRIX_FILE"])
    post_operation = os.environ.get("INPUT_POST_OPERATION", "")
    input_backend = os.environ.get("INPUT_BACKEND", "all")
    input_target = os.environ["INPUT_TARGET"]
    input_for_release = os.environ.get("INPUT_FOR_RELEASE", "false")
    input_runner_profile = os.environ.get("INPUT_RUNNER_PROFILE", "normal")
    input_workspace = os.environ["INPUT_WORKSPACE"]
    input_args = os.environ.get("INPUT_ARGS", "")
    input_tag = os.environ.get("INPUT_TAG", "")

    raw_rules = _load_rules(matrix_file)
    rules = [
        rule
        for rule in raw_rules
        if (input_backend == "all" or rule.get("backend") == input_backend)
        and input_target in (rule.get("services") or [])
    ]
    extra_args = _parse_extra_args(input_args)

    enriched_rules: list[dict[str, Any]] = []
    manifest_jobs: dict[str, list[str]] = {}
    build_jobs: list[dict[str, Any]] = []
    logs: list[str] = []

    tag_suffix = "" if input_for_release == "true" else "-dev"
    base_process_env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("PACK_") and key not in RESERVED_ENV_KEYS
    }

    for rule_idx, rule in enumerate(rules):
        backend = str(rule.get("backend", ""))
        backend_upper = backend.upper()
        flavor = _validate_flavor(rule.get("flavor"), rule_idx)
        dockerfile = _resolve_dockerfile(
            resolver,
            input_workspace,
            backend,
            input_target,
            post_operation,
            flavor,
        )
        full_args, arg_decls = _parse_dockerfile_args(dockerfile)
        merged_args = list(rule.get("args") or []) + extra_args
        preserve_base_layers, squash, docker_args = _parse_rule_policy(
            backend,
            merged_args,
            post_operation,
        )

        # Validate every Dockerfile ARG declaration and strip any PACK_* key.
        filtered_arg_decls: list[tuple[str, str | None]] = []
        for key, val in arg_decls:
            if val is not None:
                key, val = _split_assignment(f"{key}={val}")
            else:
                key, _ = _split_assignment(f"{key}=")
            if not key.startswith("PACK_"):
                filtered_arg_decls.append((key, val))
        parsed_docker_args = [_split_assignment(item) for item in docker_args]
        override_map: dict[str, str] = {}
        for key, raw_val in parsed_docker_args:
            override_map[key] = raw_val

        enriched_rule = {
            "full_args": full_args,
            **rule,
            "flavor": flavor,
            "args": docker_args,
        }
        enriched_rules.append(enriched_rule)

        services = list(rule.get("services") or [])
        if not services:
            logs.append(f"[WARN] No services defined for backend '{backend}', skipping...")
            continue

        for service in services:
            service_upper = service.upper()
            if input_target != service:
                logs.append(
                    f"[INFO] Skipping build service '{service}' for backend '{backend}' "
                    f"as input target '{input_target}'..."
                )
                continue

            # Evaluate per-rule env in isolation; never leak across rules or via shell.
            # Apply overrides at their Dockerfile ARG declaration sites (BuildKit order)
            # so dependent ARG defaults interpolate overridden values.
            env = dict(base_process_env)
            env.pop(f"{service_upper}_BASE_IMAGE", None)
            env.pop(f"{backend_upper}_BASE_IMAGE", None)
            declared_keys: set[str] = set()
            for key, raw_val in filtered_arg_decls:
                first_decl = key not in declared_keys
                declared_keys.add(key)
                if key in override_map:
                    if first_decl:
                        env[key] = _interpolate_vars(override_map[key], env)
                elif raw_val is not None:
                    env[key] = _interpolate_vars(raw_val, env)
            for key, raw_val in parsed_docker_args:
                if key not in declared_keys:
                    env[key] = _interpolate_vars(raw_val, env)

            service_base_image = env.get(f"{service_upper}_BASE_IMAGE", "")
            backend_base_image = env.get(f"{backend_upper}_BASE_IMAGE", "")
            if (
                service_base_image
                and backend_base_image
                and service_base_image != backend_base_image
            ):
                _fail(
                    f"Conflicting base image args: "
                    f"{service_upper}_BASE_IMAGE='{service_base_image}' and "
                    f"{backend_upper}_BASE_IMAGE='{backend_base_image}'"
                )
            base_image = service_base_image or backend_base_image

            original_backend_version = env.get(f"{backend_upper}_VERSION", "")
            bv_major, bv_minor, _, _ = _split_dot_fields(original_backend_version, 4)
            backend_version = f"{bv_major}.{bv_minor}"
            backend_variant = (
                env.get(f"{backend_upper}_ARCHS", "") if backend == "cann" else ""
            )

            service_version = env.get(f"{service_upper}_VERSION", "")
            sv_major, sv_minor, sv_patch, _ = _split_dot_fields(service_version, 4)
            if not sv_patch:
                sv_patch = "0"

            tag_prefix = f"{backend}{backend_version}-"
            if backend == "cann":
                tag_prefix = f"{tag_prefix}{env.get(f'{backend_upper}_ARCHS', '')}-"

            tag = f"{tag_prefix}{service}{service_version}".lower()
            if input_tag and not input_tag.startswith(tag):
                logs.append(
                    f"[INFO] Skipping build tag '{tag}{tag_suffix}' for backend '{backend}' "
                    f"service '{service}' as input tag '{input_tag}'..."
                )
                continue

            if preserve_base_layers and (
                not base_image
                or base_image.startswith("-")
                or any(ch.isspace() for ch in base_image)
            ):
                _fail(
                    f"Invalid or missing base_image '{base_image}' for backend '{backend}' "
                    f"service '{service}' with preserve_base_layers=true."
                )

            tag_x = f"{tag_prefix}{service}{sv_major}".lower()
            tag_xy = f"{tag_prefix}{service}{sv_major}.{sv_minor}".lower()

            full_tag = f"{tag}{tag_suffix}"
            manifest_jobs.setdefault(full_tag, [])

            platforms = list(rule.get("platforms") or [])
            if not platforms:
                platforms = ["linux/amd64", "linux/arm64"]

            for platform in platforms:
                parts = platform.split("/", 2)
                os_name = parts[0] if len(parts) > 0 else ""
                arch = parts[1] if len(parts) > 1 else ""
                platform_tag = f"{tag}-{os_name}-{arch}"
                if input_tag and not platform_tag.startswith(input_tag):
                    logs.append(
                        f"[INFO] Skipping build tag '{platform_tag}' for backend '{backend}' "
                        f"service '{service}' as input tag '{input_tag}'..."
                    )
                    continue

                platform_tag_x = f"{tag_x}-{os_name}-{arch}"
                platform_tag_xy = f"{tag_xy}-{os_name}-{arch}"
                runner = "ubuntu-24.04-arm" if platform == "linux/arm64" else "ubuntu-24.04"
                if input_runner_profile != "normal":
                    runner = f"{runner}-{input_runner_profile}"

                manifest_jobs[full_tag].append(platform_tag)
                build_jobs.insert(
                    0,
                    {
                        "backend": backend,
                        "backend_version": backend_version,
                        "backend_variant": backend_variant,
                        "service": service,
                        "service_version": service_version,
                        "platform": platform,
                        "platform_tag": platform_tag,
                        "tag": full_tag,
                        "flavor": flavor,
                        "args": docker_args,
                        "runner": runner,
                        "platform_tag_cache": [
                            platform_tag,
                            platform_tag_xy,
                            platform_tag_x,
                        ],
                        "original_backend_version": original_backend_version,
                        "preserve_base_layers": preserve_base_layers,
                        "squash": squash,
                        "base_image": base_image,
                        "deprecated": False,
                    },
                )

    print(
        json.dumps(
            {
                "rules": enriched_rules,
                "build_jobs": build_jobs,
                "manifest_jobs": manifest_jobs,
                "logs": logs,
            },
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
PY
)"

printf '%s' "${EXPAND_RESULT}" | jq -r '.logs[]'
RULES="$(printf '%s' "${EXPAND_RESULT}" | jq -cr '.rules')"
BUILD_JOBS="$(printf '%s' "${EXPAND_RESULT}" | jq -cr '.build_jobs')"
MANIFEST_JOBS="$(printf '%s' "${EXPAND_RESULT}" | jq -cr '.manifest_jobs')"

# Export variables.
export RULES
export BUILD_JOBS
export MANIFEST_JOBS

# Review the generated matrix.
echo "[INFO]: Generated Matrix:"
echo "build_jobs="
echo "${BUILD_JOBS}" | jq -r '.'
echo "manifest_jobs="
echo "${MANIFEST_JOBS}" | jq -r '.'

# Export the build_jobs/manifest_jobs to GH output.
if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    echo "build_jobs=${BUILD_JOBS}" >>"${GITHUB_OUTPUT}" || true
    echo "manifest_jobs=${MANIFEST_JOBS}" >>"${GITHUB_OUTPUT}" || true
fi
