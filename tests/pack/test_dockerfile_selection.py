"""Exercise the shared selector and real matrix expansion without building images."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = REPO_ROOT / "pack"
RESOLVER = PACK_DIR / "resolve_dockerfile.sh"
EXPAND_MATRIX = PACK_DIR / "expand_matrix.sh"
ARG_DEFAULT_RE = re.compile(r"^ARG\s+(\w+)=(.*)$")


def _matrix_rules(pack: Path = PACK_DIR) -> list[dict]:
    data = yaml.safe_load((pack / "matrix.yaml").read_text(encoding="utf-8"))
    return data["rules"]


def _dockerfile_arg_defaults(path: Path) -> dict[str, str]:
    defaults: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = ARG_DEFAULT_RE.match(line.strip())
        if match:
            defaults[match.group(1)] = match.group(2).strip().strip('"')
    return defaults


def _rule_args(rule: dict) -> dict[str, str]:
    return dict(arg.split("=", 1) for arg in rule.get("args") or [])


MATRIX_TARGETS = sorted(
    {
        (rule["backend"], service, rule.get("flavor") or "")
        for rule in _matrix_rules()
        for service in rule.get("services") or []
    },
)
MATRIX_PAIRS = sorted(
    {(backend, service) for backend, service, _ in MATRIX_TARGETS},
)
MATRIX_BACKENDS = sorted({backend for backend, _ in MATRIX_PAIRS})
MATRIX_SERVICES = sorted({service for _, service in MATRIX_PAIRS})


def _resolve(
    pack: Path,
    backend="cuda",
    service="vllm",
    operation: str | None = "",
    flavor: str | None = None,
):
    command = ["bash", str(RESOLVER), str(pack), backend, service]
    if operation is not None:
        command.append(operation)
        if flavor is not None:
            command.append(flavor)
    elif flavor is not None:
        command.extend(["", flavor])
    return subprocess.run(  # noqa: S603
        command,
        capture_output=True,
        text=True,
        check=False,
    )


def _dockerfile(pack: Path, name: str, defaults: str = "") -> Path:
    path = pack / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(defaults, encoding="utf-8")
    return path


@pytest.mark.parametrize("operation", ["", "repair"])
def test_split_recipe_wins_over_combined_recipe(tmp_path, operation):
    context = tmp_path / ".post_operation" / operation if operation else tmp_path
    expected = _dockerfile(context, "cuda/Dockerfile.vllm")
    _dockerfile(context, "cuda/Dockerfile")

    result = _resolve(tmp_path, operation=operation)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(expected)


@pytest.mark.parametrize("backend", MATRIX_BACKENDS)
def test_active_selection_rejects_combined_recipe(tmp_path, backend):
    _dockerfile(tmp_path, f"{backend}/Dockerfile")

    result = _resolve(tmp_path, backend=backend)

    assert result.returncode != 0
    assert not result.stdout
    assert "Dockerfile not found" in result.stderr
    assert str(tmp_path / backend / "Dockerfile.vllm") in result.stderr


@pytest.mark.parametrize("backend, service, flavor", MATRIX_TARGETS)
def test_repository_active_recipes_are_service_specific(backend, service, flavor):
    result = _resolve(PACK_DIR, backend=backend, service=service, flavor=flavor)

    expected_name = (
        f"Dockerfile.{service}.{flavor}" if flavor else f"Dockerfile.{service}"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(PACK_DIR / backend / expected_name)
    assert not (PACK_DIR / backend / "Dockerfile").exists()


def test_combined_recipe_remains_available_for_explicit_historical_operation(tmp_path):
    operation = "repair"
    context = tmp_path / ".post_operation" / operation
    expected = _dockerfile(context, "cuda/Dockerfile")
    _dockerfile(tmp_path, "cuda/Dockerfile.vllm")

    result = _resolve(tmp_path, operation=operation)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(expected)


@pytest.mark.parametrize("operation", ["", "repair"])
def test_missing_selected_recipe_fails_without_using_another_context(
    tmp_path,
    operation,
):
    other_context = tmp_path if operation else tmp_path / ".post_operation" / "repair"
    _dockerfile(other_context, "cuda/Dockerfile.vllm")

    result = _resolve(tmp_path, operation=operation)

    assert result.returncode != 0
    assert not result.stdout
    assert "Dockerfile" in result.stderr
    assert "cuda" in result.stderr
    assert "vllm" in result.stderr


@pytest.mark.parametrize(
    "operation,flavor",
    [(None, None), ("", None), ("", "")],
)
def test_resolve_preserves_3_arg_and_4_arg_behavior(tmp_path, operation, flavor):
    expected = _dockerfile(tmp_path, "cuda/Dockerfile.vllm")

    result = _resolve(tmp_path, operation=operation, flavor=flavor)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(expected)


@pytest.mark.parametrize("operation", ["", "repair"])
def test_flavored_recipe_resolves_for_active_and_post_operation(tmp_path, operation):
    context = tmp_path / ".post_operation" / operation if operation else tmp_path
    expected = _dockerfile(context, "cann/Dockerfile.vllm.openeuler")
    _dockerfile(context, "cann/Dockerfile.vllm")
    _dockerfile(context, "cann/Dockerfile")

    result = _resolve(
        tmp_path,
        backend="cann",
        service="vllm",
        operation=operation,
        flavor="openeuler",
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(expected)


@pytest.mark.parametrize("operation", ["", "repair"])
def test_missing_flavored_recipe_fails_closed_without_fallback(tmp_path, operation):
    context = tmp_path / ".post_operation" / operation if operation else tmp_path
    _dockerfile(context, "cann/Dockerfile.vllm")
    _dockerfile(context, "cann/Dockerfile")

    result = _resolve(
        tmp_path,
        backend="cann",
        service="vllm",
        operation=operation,
        flavor="openeuler",
    )

    assert result.returncode != 0
    assert not result.stdout
    assert "Dockerfile not found" in result.stderr
    assert str(context / "cann/Dockerfile.vllm.openeuler") in result.stderr


@pytest.mark.parametrize(
    "flavor",
    [
        "../etc",
        "a/b",
        "/openeuler",
        ".hidden",
        "openeuler.extra",
        "-bad",
        "_bad",
        "OpenEuler",
        "open euler",
        "openeuler\nfoo",
        "openeulér",
    ],
)
def test_invalid_flavor_is_rejected_fail_closed(tmp_path, flavor):
    _dockerfile(tmp_path, "cann/Dockerfile.vllm")
    # Place decoy targets on disk so removing regex validation would resolve them
    # (including case-insensitive filesystems such as macOS APFS).
    _dockerfile(tmp_path, "cann/Dockerfile.vllm.openeuler")
    _dockerfile(tmp_path, "cann/Dockerfile.vllm.openeuler.extra")
    _dockerfile(tmp_path, "cann/Dockerfile.vllm.a/b")
    _dockerfile(tmp_path, "cann/Dockerfile.vllm.openeulér")

    result = subprocess.run(  # noqa: S603
        ["bash", str(RESOLVER), str(tmp_path), "cann", "vllm", "", flavor],  # noqa: S607
        env={**os.environ, "LC_ALL": "en_US.UTF-8"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert not result.stdout
    assert "Invalid Dockerfile flavor" in result.stderr


def _expand(
    pack: Path,
    tmp_path: Path,
    service="vllm",
    backend="all",
    operation="",
    args="",
):
    output = tmp_path / "output"
    result = subprocess.run(  # noqa: S603
        ["bash", str(EXPAND_MATRIX)],  # noqa: S607
        env={
            **os.environ,
            "INPUT_WORKSPACE": str(pack),
            "INPUT_TEMPDIR": str(tmp_path),
            "INPUT_TARGET": service,
            "INPUT_BACKEND": backend,
            "INPUT_POST_OPERATION": operation,
            "INPUT_ARGS": args,
            "INPUT_TAG": "",
            "INPUT_FOR_RELEASE": "true",
            "INPUT_RUNNER_PROFILE": "normal",
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    values = {}
    if output.exists():
        values = {
            key: json.loads(value)
            for key, value in (
                line.split("=", 1) for line in output.read_text().splitlines()
            )
        }
    return result, values


def _matrix(pack: Path, rules: list[dict]):
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "matrix.yaml").write_text(json.dumps({"rules": rules}), encoding="utf-8")


def test_broad_expansion_filters_unsupported_pairs_before_reading_defaults(tmp_path):
    pack = tmp_path / "pack"
    _matrix(
        pack,
        [
            {"backend": "corex", "services": ["vllm"]},
            {"backend": "cuda", "services": ["sglang"]},
        ],
    )
    _dockerfile(
        pack,
        "cuda/Dockerfile.sglang",
        "ARG CUDA_VERSION=13.0.1\nARG SGLANG_VERSION=0.5.18\n",
    )

    result, output = _expand(pack, tmp_path, service="sglang")

    assert result.returncode == 0, result.stdout + result.stderr
    jobs = output["build_jobs"]
    assert len(jobs) == 2
    assert {(job["backend"], job["service"]) for job in jobs} == {("cuda", "sglang")}
    assert {job["platform"] for job in jobs} == {"linux/amd64", "linux/arm64"}
    assert {job["service_version"] for job in jobs} == {"0.5.18"}


@pytest.mark.parametrize("backend", ["all", "corex"])
def test_selection_with_no_supported_pair_returns_empty_jobs(tmp_path, backend):
    pack = tmp_path / "pack"
    _matrix(pack, [{"backend": "corex", "services": ["vllm"]}])

    result, output = _expand(pack, tmp_path, service="sglang", backend=backend)

    assert result.returncode == 0, result.stdout + result.stderr
    assert output == {"build_jobs": [], "manifest_jobs": {}}


@pytest.mark.parametrize("backend", ["all", "cuda"])
@pytest.mark.parametrize("combined_recipe", [False, True])
def test_matrix_rejects_a_supported_pair_without_service_recipe(
    tmp_path,
    backend,
    combined_recipe,
):
    pack = tmp_path / "pack"
    _matrix(pack, [{"backend": "cuda", "services": ["vllm"]}])
    if combined_recipe:
        _dockerfile(
            pack,
            "cuda/Dockerfile",
            "ARG CUDA_VERSION=13.0.1\nARG VLLM_VERSION=0.29.0\n",
        )

    result, output = _expand(pack, tmp_path, backend=backend)

    assert result.returncode != 0
    assert "Dockerfile" in result.stdout + result.stderr
    assert not output


def test_explicit_historical_operation_uses_its_matrix_and_defaults(tmp_path):
    pack = tmp_path / "pack"
    operation = pack / ".post_operation" / "repair"
    _matrix(pack, [{"backend": "corex", "services": ["vllm"]}])
    _matrix(operation, [{"backend": "cuda", "services": ["vllm"]}])
    _dockerfile(pack, "cuda/Dockerfile.vllm", "ARG VLLM_VERSION=0.29.0\n")
    _dockerfile(
        operation,
        "cuda/Dockerfile",
        "ARG CUDA_VERSION=12.6.3\nARG VLLM_VERSION=0.10.0\n",
    )

    result, output = _expand(pack, tmp_path, operation="repair")

    assert result.returncode == 0, result.stdout + result.stderr
    jobs = output["build_jobs"]
    assert len(jobs) == 2
    assert {job["tag"] for job in jobs} == {"cuda12.6-vllm0.10.0"}
    assert output["manifest_jobs"] == {
        "cuda12.6-vllm0.10.0": [
            "cuda12.6-vllm0.10.0-linux-amd64",
            "cuda12.6-vllm0.10.0-linux-arm64",
        ],
    }


def test_multi_flavor_rules_resolve_per_rule_defaults_without_env_leakage(tmp_path):
    pack = tmp_path / "pack"
    _matrix(
        pack,
        [
            {
                "backend": "cann",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": ["CANN_ARCHS=a3"],
            },
            {
                "backend": "cann",
                "flavor": "openeuler",
                "services": ["vllm"],
                "platforms": ["linux/amd64", "linux/arm64"],
            },
        ],
    )
    _dockerfile(
        pack,
        "cann/Dockerfile.vllm",
        "ARG CANN_VERSION=9.3.0\n"
        "ARG CANN_ARCHS=910b\n"
        "ARG VLLM_VERSION=0.34.0\n"
        "ARG RULE1_ONLY=leaked\n",
    )
    _dockerfile(
        pack,
        "cann/Dockerfile.vllm.openeuler",
        "ARG CANN_VERSION=9.3.0\n"
        "ARG CANN_ARCHS=950\n"
        "ARG VLLM_VERSION=0.34.0${RULE1_ONLY}\n",
    )

    result, output = _expand(pack, tmp_path, backend="cann", service="vllm")

    assert result.returncode == 0, result.stdout + result.stderr
    jobs = {
        (job["backend_variant"], job["platform"]): job for job in output["build_jobs"]
    }
    assert set(jobs) == {
        ("a3", "linux/amd64"),
        ("950", "linux/amd64"),
        ("950", "linux/arm64"),
    }
    a3_job = jobs[("a3", "linux/amd64")]
    assert a3_job["flavor"] == ""
    assert a3_job["tag"] == "cann9.3-a3-vllm0.34.0"
    assert a3_job["service_version"] == "0.34.0"
    for platform in ("linux/amd64", "linux/arm64"):
        oe_job = jobs[("950", platform)]
        assert oe_job["flavor"] == "openeuler"
        assert oe_job["tag"] == "cann9.3-950-vllm0.34.0"
        assert oe_job["service_version"] == "0.34.0"
    for job in output["build_jobs"]:
        assert "/" not in job["flavor"]
        assert str(tmp_path) not in job["flavor"]


def test_input_args_applied_cleanly_across_multiple_rules(tmp_path):
    pack = tmp_path / "pack"
    _matrix(
        pack,
        [
            {
                "backend": "cann",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": ["CANN_ARCHS=a3"],
            },
            {
                "backend": "cann",
                "flavor": "openeuler",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
            },
            {
                "backend": "cuda",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": ["CUDA_VERSION=13.0.3"],
            },
        ],
    )
    _dockerfile(
        pack,
        "cann/Dockerfile.vllm",
        "ARG CANN_VERSION=9.3.0\nARG CANN_ARCHS=910b\nARG VLLM_VERSION=0.34.0\n",
    )
    _dockerfile(
        pack,
        "cann/Dockerfile.vllm.openeuler",
        "ARG CANN_VERSION=9.3.0\nARG CANN_ARCHS=950\nARG VLLM_VERSION=0.34.0\n",
    )
    _dockerfile(
        pack,
        "cuda/Dockerfile.vllm",
        "ARG CUDA_VERSION=13.0.3\nARG VLLM_VERSION=0.34.0\n",
    )

    result, output = _expand(
        pack,
        tmp_path,
        backend="all",
        service="vllm",
        args="EXTRA_ONE=1 EXTRA_TWO=2",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    jobs = output["build_jobs"]
    assert len(jobs) == 3
    for job in jobs:
        assert "EXTRA_ONE=1" in job["args"]
        assert "EXTRA_TWO=2" in job["args"]
        assert not any(arg.startswith("[") for arg in job["args"])


@pytest.mark.parametrize(
    "bad_flavor",
    ["../evil", "missing", "", "\n", "openeuler\n", 123, True],
)
def test_matrix_expansion_rejects_invalid_or_missing_flavor(tmp_path, bad_flavor):
    pack = tmp_path / "pack"
    _matrix(
        pack,
        [
            {
                "backend": "cann",
                "flavor": bad_flavor,
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
            },
        ],
    )
    _dockerfile(
        pack,
        "cann/Dockerfile.vllm",
        "ARG CANN_VERSION=9.3.0\nARG CANN_ARCHS=950\nARG VLLM_VERSION=0.34.0\n",
    )
    _dockerfile(
        pack,
        "cann/Dockerfile.vllm.openeuler",
        "ARG CANN_VERSION=9.3.0\nARG CANN_ARCHS=950\nARG VLLM_VERSION=0.34.0\n",
    )

    result, output = _expand(pack, tmp_path, backend="cann", service="vllm")

    assert result.returncode != 0
    assert not output
    assert not (tmp_path / "envs_shared").exists()
    assert not (tmp_path / "envs_dedicated").exists()


def test_matrix_expansion_handles_quoted_args_and_leaves_no_temp_env_files(tmp_path):
    pack = tmp_path / "pack"
    _matrix(
        pack,
        [
            {
                "backend": "cuda",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
            },
        ],
    )
    _dockerfile(
        pack,
        "cuda/Dockerfile.vllm",
        'ARG DESC="foo (bar)"\n'
        'ARG EXTRA_FLAGS="-O2 -Wall"\n'
        "ARG CUDA_VERSION=13.0.3\n"
        "ARG VLLM_VERSION=0.34.0\n",
    )

    result, output = _expand(pack, tmp_path, backend="cuda", service="vllm")

    assert result.returncode == 0, result.stdout + result.stderr
    assert len(output["build_jobs"]) == 1
    job = output["build_jobs"][0]
    assert job["original_backend_version"] == "13.0.3"
    assert job["backend_version"] == "13.0"
    assert job["service_version"] == "0.34.0"
    assert job["tag"] == "cuda13.0-vllm0.34.0"
    assert not (tmp_path / "envs_shared").exists()
    assert not (tmp_path / "envs_dedicated").exists()


@pytest.mark.parametrize("bad_arg", ["BAD-KEY=1", "NOT_AN_ASSIGNMENT"])
def test_matrix_expansion_fails_closed_on_malformed_arg(tmp_path, bad_arg):
    pack = tmp_path / "pack"
    _matrix(
        pack,
        [
            {
                "backend": "cuda",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [bad_arg],
            },
        ],
    )
    _dockerfile(
        pack,
        "cuda/Dockerfile.vllm",
        "ARG CUDA_VERSION=13.0.3\nARG VLLM_VERSION=0.34.0\n",
    )

    result, output = _expand(pack, tmp_path, backend="cuda", service="vllm")

    assert result.returncode != 0
    assert not output
    assert not (tmp_path / "envs_shared").exists()
    assert not (tmp_path / "envs_dedicated").exists()


def test_flavored_expansion_freezes_deterministically_across_workspaces(tmp_path):
    rules = [
        {
            "backend": "cann",
            "services": ["vllm"],
            "platforms": ["linux/amd64"],
            "args": ["CANN_ARCHS=a3"],
        },
        {
            "backend": "cann",
            "flavor": "openeuler",
            "services": ["vllm"],
            "platforms": ["linux/amd64", "linux/arm64"],
            "args": ["CANN_ARCHS=950"],
        },
    ]
    contexts: list[Path] = []
    for name in ("runner_a", "runner_b"):
        ws = tmp_path / name
        pack = ws / "pack"
        _matrix(pack, rules)
        _dockerfile(
            pack,
            "cann/Dockerfile.vllm",
            "ARG CANN_VERSION=9.3.0\nARG CANN_ARCHS=910b\nARG VLLM_VERSION=0.34.0\n",
        )
        _dockerfile(
            pack,
            "cann/Dockerfile.vllm.openeuler",
            "ARG CANN_VERSION=9.3.0\nARG CANN_ARCHS=950\nARG VLLM_VERSION=0.34.0\n",
        )
        result, expanded = _expand(pack, ws, backend="cann", service="vllm")
        assert result.returncode == 0, result.stdout + result.stderr
        matrix_path = ws / "matrix.json"
        matrix_path.write_text(
            json.dumps(
                {
                    "repository": "gpustack/runner",
                    "build_jobs": expanded["build_jobs"],
                    "manifest_jobs": expanded["manifest_jobs"],
                },
            ),
            encoding="utf-8",
        )
        context_path = ws / "context.json"
        cmd = [
            "python3",
            str(PACK_DIR / "collect_dependencies.py"),
            "freeze",
            "--matrix",
            str(matrix_path),
            "--mapping",
            str(PACK_DIR / "dependencies.json"),
            "--workflow-run",
            "42",
            "--source-revision",
            "a" * 40,
            "--output",
            str(context_path),
        ]
        if contexts:
            cmd.extend(["--previous", str(contexts[0])])
        freeze = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        assert freeze.returncode == 0, freeze.stderr
        contexts.append(context_path)

    first = json.loads(contexts[0].read_text(encoding="utf-8"))
    second = json.loads(contexts[1].read_text(encoding="utf-8"))
    assert first == second
    assert {job["flavor"] for job in first["matrix"]["build_jobs"]} == {
        "",
        "openeuler",
    }


def test_expand_matrix_blocks_shell_injection_while_preserving_arg_refs(tmp_path):
    canary = tmp_path / "pwned"
    pack = tmp_path / "pack"
    _matrix(
        pack,
        [
            {
                "backend": "cuda",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [
                    f"INJECT_SUB=$(touch {canary})",
                    f"INJECT_BT=`touch {canary}`",
                    "INJECT_AT_P=${INJECT_SUB@P}",
                    f"INJECT_FALLBACK=${{UNSET:-$(touch {canary})}}",
                    'INJECT_QUOTE="hello"',
                    r"INJECT_SLASH=a\b",
                ],
            },
        ],
    )
    _dockerfile(
        pack,
        "cuda/Dockerfile.vllm",
        (
            "ARG CUDA_VERSION=12.9.1\n"
            "ARG BASE_VLLM_VERSION=0.34.0\n"
            "ARG VLLM_VERSION=${BASE_VLLM_VERSION}\n"
            "ARG VLLM_TORCH_CUDA_VERSION=${CUDA_VERSION}\n"
        ),
    )

    result, expanded = _expand(pack, tmp_path, backend="cuda", service="vllm")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not canary.exists()
    assert len(expanded["build_jobs"]) == 1
    assert expanded["build_jobs"][0]["tag"] == "cuda12.9-vllm0.34.0"


def test_expand_matrix_interpolates_dependent_args_in_buildkit_order(tmp_path):
    # Real maca/vllm recipe: INPUT_ARGS overrides must apply before VLLM_BASE_IMAGE
    # interpolates ${MACA_VERSION}, ${MACA_VERSION_EXTRA}, and ${VLLM_VERSION}.
    maca_tmp = tmp_path / "maca_real"
    maca_tmp.mkdir()
    result, output = _expand(
        PACK_DIR,
        maca_tmp,
        backend="maca",
        service="vllm",
        args="MACA_VERSION=3.8 VLLM_VERSION=0.22.0",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(output["build_jobs"]) == 1
    job = output["build_jobs"][0]
    assert job["tag"] == "maca3.8-vllm0.22.0"
    assert job["base_image"] == "gpustack/runner:maca3.8-vllm0.22.0-python3.12-vanilla"

    # Valueless ARG overrides (MACA_VERSION_EXTRA) must also interpolate in place.
    maca_extra_tmp = tmp_path / "maca_extra"
    maca_extra_tmp.mkdir()
    extra_res, extra_out = _expand(
        PACK_DIR,
        maca_extra_tmp,
        backend="maca",
        service="vllm",
        args="MACA_VERSION=3.8 MACA_VERSION_EXTRA=-rc1 VLLM_VERSION=0.22.0",
    )
    assert extra_res.returncode == 0, extra_res.stdout + extra_res.stderr
    assert (
        extra_out["build_jobs"][0]["base_image"]
        == "gpustack/runner:maca3.8-rc1-vllm0.22.0-python3.12-vanilla"
    )

    # Explicit VLLM_BASE_IMAGE override still wins over interpolated default.
    maca_override_tmp = tmp_path / "maca_override"
    maca_override_tmp.mkdir()
    override_res, override_out = _expand(
        PACK_DIR,
        maca_override_tmp,
        backend="maca",
        service="vllm",
        args=(
            "MACA_VERSION=3.8 VLLM_VERSION=0.22.0 "
            "VLLM_BASE_IMAGE=registry.example.com/maca/custom:1"
        ),
    )
    assert override_res.returncode == 0, override_res.stdout + override_res.stderr
    assert (
        override_out["build_jobs"][0]["base_image"]
        == "registry.example.com/maca/custom:1"
    )

    # Synthetic rule: INPUT_ARGS overrides matrix.yaml args via last-assignment-wins
    # before dependent VLLM_BASE_IMAGE interpolation, including across later ARG re-decls.
    pack = tmp_path / "synthetic_pack"
    _matrix(
        pack,
        [
            {
                "backend": "maca",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": ["MACA_VERSION=3.7", "VLLM_VERSION=0.21.0"],
            },
        ],
    )
    _dockerfile(
        pack,
        "maca/Dockerfile.vllm",
        "ARG PYTHON_VERSION=3.12\n"
        "ARG MACA_VERSION=3.6\n"
        "ARG VLLM_VERSION=0.20.0\n"
        "ARG VLLM_BASE_IMAGE=gpustack/runner:maca${MACA_VERSION}-vllm${VLLM_VERSION}-py${PYTHON_VERSION}\n"
        "FROM ${VLLM_BASE_IMAGE} AS vllm\n"
        "ARG MACA_VERSION\n"
        "ARG VLLM_VERSION\n",
    )
    synth_tmp = tmp_path / "synthetic_tmp"
    synth_tmp.mkdir()
    synth_res, synth_out = _expand(
        pack,
        synth_tmp,
        backend="maca",
        service="vllm",
        args="MACA_VERSION=3.9 VLLM_VERSION=0.23.0",
    )
    assert synth_res.returncode == 0, synth_res.stdout + synth_res.stderr
    synth_job = synth_out["build_jobs"][0]
    assert synth_job["tag"] == "maca3.9-vllm0.23.0"
    assert synth_job["base_image"] == "gpustack/runner:maca3.9-vllm0.23.0-py3.12"


def test_expand_matrix_derives_policy_defaults_for_primary_and_vendor_backends(
    tmp_path,
):
    pack = tmp_path / "pack"
    _matrix(
        pack,
        [
            {
                "backend": "cuda",
                "services": ["vllm", "sglang"],
                "platforms": ["linux/amd64"],
            },
            {
                "backend": "rocm",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
            },
            {
                "backend": "cann",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
            },
            {
                "backend": "hggc",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
            },
            {
                "backend": "dtk",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
            },
            {
                "backend": "musa",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
            },
            {
                "backend": "maca",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
            },
            {
                "backend": "corex",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
            },
        ],
    )
    _dockerfile(
        pack,
        "cuda/Dockerfile.vllm",
        "ARG CUDA_VERSION=13.2.1\n"
        "ARG VLLM_VERSION=0.36.0\n"
        "ARG VLLM_BASE_IMAGE=vllm/vllm-openai:v0.36.0\n",
    )
    _dockerfile(
        pack,
        "cuda/Dockerfile.sglang",
        "ARG CUDA_VERSION=13.4.1\n"
        "ARG SGLANG_VERSION=1.0.1\n"
        "ARG SGLANG_BASE_IMAGE=lmsysorg/sglang:v1.0.1\n",
    )
    _dockerfile(
        pack,
        "rocm/Dockerfile.vllm",
        "ARG ROCM_VERSION=10.1.0\n"
        "ARG VLLM_VERSION=0.36.0\n"
        "ARG VLLM_BASE_IMAGE=vllm/vllm-openai-rocm:v0.36.0\n",
    )
    _dockerfile(
        pack,
        "cann/Dockerfile.vllm",
        "ARG CANN_VERSION=9.3.0\n"
        "ARG CANN_ARCHS=910b\n"
        "ARG VLLM_VERSION=0.35.0\n"
        "ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.35.0rc1\n",
    )
    _dockerfile(
        pack,
        "hggc/Dockerfile.vllm",
        "ARG HGGC_VERSION=13.0\n"
        "ARG VLLM_VERSION=0.33.0\n"
        "ARG VLLM_BASE_IMAGE=egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun/llm-inference:vllm0.33.0\n",
    )
    _dockerfile(
        pack,
        "dtk/Dockerfile.vllm",
        "ARG DTK_VERSION=26.04\n"
        "ARG VLLM_VERSION=0.18.1\n"
        "ARG VLLM_BASE_IMAGE=harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.18.1\n",
    )
    _dockerfile(
        pack,
        "musa/Dockerfile.vllm",
        "ARG MUSA_VERSION=4.3.2\n"
        "ARG VLLM_VERSION=0.10.0\n"
        "ARG VLLM_BASE_IMAGE=registry.mthreads.com/mcconline/inference/vllm:v0.10.0\n",
    )
    _dockerfile(
        pack,
        "maca/Dockerfile.vllm",
        "ARG MACA_VERSION=3.7\n"
        "ARG VLLM_VERSION=0.21.0\n"
        "ARG VLLM_BASE_IMAGE=registry.example.com/maca/vllm:0.21.0\n",
    )
    # Exercise ${BACKEND_UPPER}_BASE_IMAGE fallback for an external vendor backend.
    _dockerfile(
        pack,
        "corex/Dockerfile.vllm",
        "ARG COREX_VERSION=4.2.0\n"
        "ARG VLLM_VERSION=0.8.3\n"
        "ARG COREX_BASE_IMAGE=registry.example.com/corex/base:4.2.0\n",
    )

    result, output = _expand(pack, tmp_path, backend="all", service="vllm")
    assert result.returncode == 0, result.stdout + result.stderr
    jobs = {job["backend"]: job for job in output["build_jobs"]}
    assert set(jobs) == {
        "cuda",
        "rocm",
        "cann",
        "hggc",
        "dtk",
        "musa",
        "maca",
        "corex",
    }

    expected_base = {
        "cuda": "vllm/vllm-openai:v0.36.0",
        "rocm": "vllm/vllm-openai-rocm:v0.36.0",
        "cann": "quay.io/ascend/vllm-ascend:v0.35.0rc1",
        "hggc": "egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun/llm-inference:vllm0.33.0",
        "dtk": "harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.18.1",
        "musa": "registry.mthreads.com/mcconline/inference/vllm:v0.10.0",
        "maca": "registry.example.com/maca/vllm:0.21.0",
        "corex": "registry.example.com/corex/base:4.2.0",
    }
    for backend in ("cuda", "rocm", "cann"):
        assert jobs[backend]["preserve_base_layers"] is False
        assert jobs[backend]["squash"] is False
        assert jobs[backend]["base_image"] == expected_base[backend]
    for backend in ("hggc", "dtk", "musa", "maca", "corex"):
        assert jobs[backend]["preserve_base_layers"] is True
        assert jobs[backend]["squash"] is True
        assert jobs[backend]["base_image"] == expected_base[backend]

    sglang_res, sglang_out = _expand(pack, tmp_path, backend="cuda", service="sglang")
    assert sglang_res.returncode == 0, sglang_res.stdout + sglang_res.stderr
    sglang_job = sglang_out["build_jobs"][0]
    assert sglang_job["preserve_base_layers"] is False
    assert sglang_job["squash"] is False
    assert sglang_job["base_image"] == "lmsysorg/sglang:v1.0.1"

    # Historical vendor post-operations default preserve_base_layers and squash to False
    # and permit absent *_BASE_IMAGE args.
    post_op = pack / ".post_operation" / "dtk_patch"
    _matrix(
        post_op,
        [
            {
                "backend": "dtk",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
            },
        ],
    )
    _dockerfile(
        post_op,
        "dtk/Dockerfile",
        "ARG DTK_VERSION=26.04\nARG VLLM_VERSION=0.18.1\n",
    )
    post_res, post_out = _expand(
        pack,
        tmp_path,
        backend="dtk",
        service="vllm",
        operation="dtk_patch",
    )
    assert post_res.returncode == 0, post_res.stdout + post_res.stderr
    post_job = post_out["build_jobs"][0]
    assert post_job["preserve_base_layers"] is False
    assert post_job["squash"] is False
    assert post_job["base_image"] == ""


def test_expand_matrix_honors_pack_policy_overrides_and_strips_control_args(tmp_path):
    pack = tmp_path / "pack"
    _matrix(
        pack,
        [
            {
                "backend": "hggc",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [
                    "HGGC_VERSION=13.0",
                    "VLLM_VERSION=0.33.0",
                    "PACK_SQUASH=false",
                ],
            },
            {
                "backend": "dtk",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [
                    "DTK_VERSION=26.04",
                    "VLLM_VERSION=0.18.1",
                    "PACK_PRESERVE_BASE_LAYERS=false",
                ],
            },
            {
                "backend": "cuda",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [
                    "CUDA_VERSION=13.2.1",
                    "VLLM_VERSION=0.36.0",
                    "PACK_PRESERVE_BASE_LAYERS=true",
                ],
            },
            {
                "backend": "rocm",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [
                    "ROCM_VERSION=10.1.0",
                    "VLLM_VERSION=0.36.0",
                    "PACK_PRESERVE_BASE_LAYERS=true",
                    "PACK_SQUASH=false",
                ],
            },
        ],
    )
    _dockerfile(
        pack,
        "hggc/Dockerfile.vllm",
        "ARG HGGC_VERSION=13.0\n"
        "ARG VLLM_VERSION=0.33.0\n"
        "ARG VLLM_BASE_IMAGE=registry.example.com/hggc/vllm:0.33.0\n",
    )
    _dockerfile(
        pack,
        "dtk/Dockerfile.vllm",
        "ARG DTK_VERSION=26.04\nARG VLLM_VERSION=0.18.1\n",
    )
    _dockerfile(
        pack,
        "cuda/Dockerfile.vllm",
        "ARG CUDA_VERSION=13.2.1\n"
        "ARG VLLM_VERSION=0.36.0\n"
        "ARG VLLM_BASE_IMAGE=vllm/vllm-openai:v0.36.0\n",
    )
    _dockerfile(
        pack,
        "rocm/Dockerfile.vllm",
        "ARG ROCM_VERSION=10.1.0\n"
        "ARG VLLM_VERSION=0.36.0\n"
        "ARG VLLM_BASE_IMAGE=vllm/vllm-openai-rocm:v0.36.0\n",
    )

    result, output = _expand(pack, tmp_path, backend="all", service="vllm")
    assert result.returncode == 0, result.stdout + result.stderr
    jobs = {job["backend"]: job for job in output["build_jobs"]}

    assert jobs["hggc"]["preserve_base_layers"] is True
    assert jobs["hggc"]["squash"] is False
    assert jobs["dtk"]["preserve_base_layers"] is False
    assert jobs["dtk"]["squash"] is False
    assert jobs["cuda"]["preserve_base_layers"] is True
    assert jobs["cuda"]["squash"] is True
    assert jobs["rocm"]["preserve_base_layers"] is True
    assert jobs["rocm"]["squash"] is False

    for job in jobs.values():
        assert not any(arg.startswith("PACK_") for arg in job["args"])

    # INPUT_ARGS overrides matrix.yaml PACK_SQUASH=true via last-assignment-wins.
    override_pack = tmp_path / "override_pack"
    _matrix(
        override_pack,
        [
            {
                "backend": "hggc",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [
                    "HGGC_VERSION=13.0",
                    "VLLM_VERSION=0.33.0",
                    "PACK_SQUASH=true",
                ],
            },
        ],
    )
    _dockerfile(
        override_pack,
        "hggc/Dockerfile.vllm",
        "ARG HGGC_VERSION=13.0\n"
        "ARG VLLM_VERSION=0.33.0\n"
        "ARG VLLM_BASE_IMAGE=registry.example.com/hggc/vllm:0.33.0\n",
    )
    override_tmp = tmp_path / "override_tmp"
    override_tmp.mkdir()
    override_res, override_out = _expand(
        override_pack,
        override_tmp,
        backend="hggc",
        service="vllm",
        args="PACK_SQUASH=false",
    )
    assert override_res.returncode == 0, override_res.stdout + override_res.stderr
    override_job = override_out["build_jobs"][0]
    assert override_job["preserve_base_layers"] is True
    assert override_job["squash"] is False
    assert not any(arg.startswith("PACK_") for arg in override_job["args"])

    # Sourcing expand_matrix.sh (as Makefile does) exports BUILD_JOBS without GITHUB_OUTPUT.
    source_env = {
        **os.environ,
        "INPUT_WORKSPACE": str(override_pack),
        "INPUT_TEMPDIR": str(override_tmp),
        "INPUT_TARGET": "vllm",
        "INPUT_BACKEND": "hggc",
        "INPUT_POST_OPERATION": "",
        "INPUT_ARGS": "PACK_SQUASH=false",
        "INPUT_TAG": "",
        "INPUT_FOR_RELEASE": "true",
        "INPUT_RUNNER_PROFILE": "normal",
    }
    source_env.pop("GITHUB_OUTPUT", None)
    sourced = subprocess.run(  # noqa: S603
        [  # noqa: S607
            "bash",
            "-eo",
            "pipefail",
            "-c",
            f'source "{EXPAND_MATRIX}" >/dev/null && printf "%s" "${{BUILD_JOBS}}"',
        ],
        env=source_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sourced.returncode == 0, sourced.stderr
    sourced_jobs = json.loads(sourced.stdout)
    assert len(sourced_jobs) == 1
    assert sourced_jobs[0]["preserve_base_layers"] is True
    assert sourced_jobs[0]["squash"] is False
    assert sourced_jobs[0]["base_image"] == "registry.example.com/hggc/vllm:0.33.0"
    assert not any(arg.startswith("PACK_") for arg in sourced_jobs[0]["args"])


@pytest.mark.parametrize(
    "backend, rule_args, dockerfile_text",
    [
        *(
            (
                "hggc",
                [f"PACK_SQUASH={bad}"],
                "ARG HGGC_VERSION=13.0\n"
                "ARG VLLM_VERSION=0.33.0\n"
                "ARG VLLM_BASE_IMAGE=registry.example.com/hggc/vllm:0.33.0\n",
            )
            for bad in ("", "yes", "no", "1", "0", "True", "False", "TRUE", "FALSE")
        ),
        *(
            (
                "hggc",
                [f"PACK_PRESERVE_BASE_LAYERS={bad}"],
                "ARG HGGC_VERSION=13.0\n"
                "ARG VLLM_VERSION=0.33.0\n"
                "ARG VLLM_BASE_IMAGE=registry.example.com/hggc/vllm:0.33.0\n",
            )
            for bad in ("", "yes", "no", "1", "0", "True", "False", "TRUE", "FALSE")
        ),
        (
            "hggc",
            ["PACK_UNKNOWN=true"],
            "ARG HGGC_VERSION=13.0\n"
            "ARG VLLM_VERSION=0.33.0\n"
            "ARG VLLM_BASE_IMAGE=registry.example.com/hggc/vllm:0.33.0\n",
        ),
        (
            "hggc",
            ["PACK_SQASH=false"],
            "ARG HGGC_VERSION=13.0\n"
            "ARG VLLM_VERSION=0.33.0\n"
            "ARG VLLM_BASE_IMAGE=registry.example.com/hggc/vllm:0.33.0\n",
        ),
        (
            "cuda",
            ["PACK_SQUASH=true"],
            "ARG CUDA_VERSION=13.2.1\n"
            "ARG VLLM_VERSION=0.36.0\n"
            "ARG VLLM_BASE_IMAGE=vllm/vllm-openai:v0.36.0\n",
        ),
        (
            "hggc",
            ["PACK_PRESERVE_BASE_LAYERS=false", "PACK_SQUASH=true"],
            "ARG HGGC_VERSION=13.0\n"
            "ARG VLLM_VERSION=0.33.0\n"
            "ARG VLLM_BASE_IMAGE=registry.example.com/hggc/vllm:0.33.0\n",
        ),
        (
            "hggc",
            [],
            "ARG HGGC_VERSION=13.0\nARG VLLM_VERSION=0.33.0\n",
        ),
        (
            "hggc",
            ["VLLM_BASE_IMAGE="],
            "ARG HGGC_VERSION=13.0\n"
            "ARG VLLM_VERSION=0.33.0\n"
            "ARG VLLM_BASE_IMAGE=registry.example.com/hggc/vllm:0.33.0\n",
        ),
        (
            "hggc",
            ["VLLM_BASE_IMAGE=--insecure"],
            "ARG HGGC_VERSION=13.0\nARG VLLM_VERSION=0.33.0\n",
        ),
        (
            "hggc",
            ["VLLM_BASE_IMAGE=registry.example.com/vllm:1 extra"],
            "ARG HGGC_VERSION=13.0\nARG VLLM_VERSION=0.33.0\n",
        ),
        (
            "hggc",
            [
                "VLLM_BASE_IMAGE=registry.example.com/vllm:1",
                "HGGC_BASE_IMAGE=registry.example.com/hggc:2",
            ],
            "ARG HGGC_VERSION=13.0\nARG VLLM_VERSION=0.33.0\n",
        ),
    ],
)
def test_expand_matrix_rejects_invalid_pack_policy_inputs(
    tmp_path,
    backend,
    rule_args,
    dockerfile_text,
):
    pack = tmp_path / "pack"
    _matrix(
        pack,
        [
            {
                "backend": backend,
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": rule_args,
            },
        ],
    )
    _dockerfile(pack, f"{backend}/Dockerfile.vllm", dockerfile_text)

    result, output = _expand(pack, tmp_path, backend=backend, service="vllm")

    assert result.returncode != 0
    assert not output


def test_expand_matrix_preserves_digest_and_port_base_image_through_freeze(tmp_path):
    pinned_ref = (
        "harbor.sourcefind.cn:5443/hcu/admin/base/vllm:"
        "0.18.1-ubuntu22.04-dtk26.04-py310"
        f"@sha256:{'a' * 64}"
    )
    rules = [
        {
            "backend": "dtk",
            "services": ["vllm"],
            "platforms": ["linux/amd64"],
            "args": [
                "DTK_VERSION=26.04",
                "VLLM_VERSION=0.18.1",
                f"VLLM_BASE_IMAGE={pinned_ref}",
                "PACK_SQUASH=false",
            ],
        },
    ]
    contexts: list[Path] = []
    for name in ("ws_a", "ws_b"):
        ws = tmp_path / name
        pack = ws / "pack"
        _matrix(pack, rules)
        _dockerfile(
            pack,
            "dtk/Dockerfile.vllm",
            "ARG DTK_VERSION=26.04\n"
            "ARG VLLM_VERSION=0.18.1\n"
            "ARG VLLM_BASE_IMAGE=unused\n",
        )
        result, expanded = _expand(pack, ws, backend="dtk", service="vllm")
        assert result.returncode == 0, result.stdout + result.stderr
        assert len(expanded["build_jobs"]) == 1
        job = expanded["build_jobs"][0]
        assert job["preserve_base_layers"] is True
        assert job["squash"] is False
        assert job["base_image"] == pinned_ref
        assert f"VLLM_BASE_IMAGE={pinned_ref}" in job["args"]
        assert not any(arg.startswith("PACK_") for arg in job["args"])

        matrix_path = ws / "matrix.json"
        matrix_path.write_text(
            json.dumps(
                {
                    "repository": "gpustack/runner",
                    "build_jobs": expanded["build_jobs"],
                    "manifest_jobs": expanded["manifest_jobs"],
                },
            ),
            encoding="utf-8",
        )
        context_path = ws / "context.json"
        cmd = [
            "python3",
            str(PACK_DIR / "collect_dependencies.py"),
            "freeze",
            "--matrix",
            str(matrix_path),
            "--mapping",
            str(PACK_DIR / "dependencies.json"),
            "--workflow-run",
            "77",
            "--source-revision",
            "b" * 40,
            "--output",
            str(context_path),
        ]
        if contexts:
            cmd.extend(["--previous", str(contexts[0])])
        freeze = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        assert freeze.returncode == 0, freeze.stderr
        contexts.append(context_path)

    first = json.loads(contexts[0].read_text(encoding="utf-8"))
    second = json.loads(contexts[1].read_text(encoding="utf-8"))
    assert first == second
    assert first["matrix"]["build_jobs"][0]["base_image"] == pinned_ref
    assert first["matrix"]["build_jobs"][0]["squash"] is False


@pytest.mark.parametrize(
    "backend,service",
    [("cuda", "voxbox"), ("cann", "mindie")],
)
def test_service_matrix_matches_the_existing_runtime(tmp_path, backend, service):
    catalog = json.loads((REPO_ROOT / "gpustack_runner/runner.py.json").read_text())
    recipe = (PACK_DIR / backend / f"Dockerfile.{service}").read_text()
    selected_version = next(
        line.split("=", 1)[1]
        for line in recipe.splitlines()
        if line.startswith(f"ARG {service.upper()}_VERSION=")
    )
    supported = [
        row
        for row in catalog
        if row["backend"] == backend
        and row["service"] == service
        and row["service_version"] == selected_version
        and not row["deprecated"]
    ]
    assert supported
    result, output = _expand(PACK_DIR, tmp_path, service=service, backend=backend)
    assert result.returncode == 0, result.stdout + result.stderr
    jobs = output["build_jobs"]
    assert jobs
    assert {
        (job["original_backend_version"], job["service_version"], job["platform"])
        for job in jobs
    } == {
        (row["original_backend_version"], row["service_version"], row["platform"])
        for row in supported
    }


@pytest.mark.parametrize("service", MATRIX_SERVICES)
def test_repository_matrix_expands_every_supported_pair(tmp_path, service):
    expected = {
        (rule["backend"], service)
        for rule in _matrix_rules(PACK_DIR)
        if service in (rule.get("services") or [])
    }
    assert expected

    result, output = _expand(PACK_DIR, tmp_path, service=service)

    assert result.returncode == 0, result.stdout + result.stderr
    assert {
        (job["backend"], job["service"]) for job in output["build_jobs"]
    } == expected


@pytest.mark.parametrize(
    "service, backends, standalone_version_arg, standalone_source",
    [
        ("vllm", ("cuda", "cann"), None, "vllm/vllm-router:"),
        ("sglang", ("cuda", "cann", "rocm"), "SGL_ROUTER_VERSION", "sgl-router=="),
    ],
)
def test_engine_builds_keep_bundled_routers_independent_of_standalone_releases(
    tmp_path,
    service,
    backends,
    standalone_version_arg,
    standalone_source,
):
    result, output = _expand(PACK_DIR, tmp_path, service=service)
    assert result.returncode == 0, result.stderr

    jobs = output["build_jobs"]
    assert set(backends) <= {job["backend"] for job in jobs}
    flavors_by_backend: dict[str, set[str]] = {}
    for job in jobs:
        if job["backend"] in backends:
            flavors_by_backend.setdefault(job["backend"], set()).add(
                job.get("flavor", ""),
            )
    for backend in backends:
        for flavor in sorted(flavors_by_backend[backend]):
            recipe = _resolve(
                PACK_DIR,
                backend=backend,
                service=service,
                flavor=flavor,
            )
            assert recipe.returncode == 0, recipe.stderr
            dockerfile = Path(recipe.stdout.strip())
            instructions = dockerfile.read_text(encoding="utf-8")
            assert standalone_source not in instructions
            if service == "vllm":
                assert _dockerfile_arg_defaults(dockerfile)["VLLM_ROUTER_VERSION"]
                assert instructions.count("vllm-router==${VLLM_ROUTER_VERSION}") == 1
                assert "VLLM_LEGACY_ROUTER_VERSION" not in instructions
            else:
                assert standalone_version_arg not in _dockerfile_arg_defaults(
                    dockerfile,
                )


def test_rocm_vllm_matrix_expansion_matches_rules(tmp_path):
    defaults = _dockerfile_arg_defaults(PACK_DIR / "rocm" / "Dockerfile.vllm")
    rocm_rules = [
        rule
        for rule in _matrix_rules(PACK_DIR)
        if rule.get("backend") == "rocm" and "vllm" in (rule.get("services") or [])
    ]
    assert rocm_rules, "expected at least one rocm/vllm rule in pack/matrix.yaml"

    result, output = _expand(PACK_DIR, tmp_path, backend="rocm", service="vllm")

    assert result.returncode == 0, result.stdout + result.stderr
    expected_by_key: dict[tuple[str, str], tuple[str, str]] = {}
    expected_manifest: dict[str, list[str]] = {}
    for rule in rocm_rules:
        args = _rule_args(rule)
        runtime = args.get("ROCM_VERSION") or defaults["ROCM_VERSION"]
        vllm_version = args.get("VLLM_VERSION") or defaults["VLLM_VERSION"]
        base_image = args.get("VLLM_BASE_IMAGE") or defaults["VLLM_BASE_IMAGE"]
        platforms = rule.get("platforms") or ["linux/amd64", "linux/arm64"]
        backend_version = ".".join(runtime.split(".")[:2])
        tag = f"rocm{backend_version}-vllm{vllm_version}"
        for platform in platforms:
            expected_by_key[(runtime, platform)] = (vllm_version, base_image)
            os_name, arch = platform.split("/", 2)[:2]
            expected_manifest.setdefault(tag, []).append(f"{tag}-{os_name}-{arch}")

    jobs = {
        (job["original_backend_version"], job["platform"]): job
        for job in output["build_jobs"]
    }
    assert set(jobs) == set(expected_by_key)
    for (runtime, platform), (vllm_version, base_image) in expected_by_key.items():
        job = jobs[(runtime, platform)]
        assert job["backend"] == "rocm"
        assert job["service"] == "vllm"
        assert job["backend_variant"] == ""
        assert job["backend_version"] == ".".join(runtime.split(".")[:2])
        assert job["service_version"] == vllm_version
        assert (
            job["tag"] == f"rocm{job['backend_version']}-vllm{job['service_version']}"
        )
        job_args = dict(arg.split("=", 1) for arg in job["args"])
        effective_base = job_args.get("VLLM_BASE_IMAGE", defaults["VLLM_BASE_IMAGE"])
        assert effective_base == base_image
        assert f"v{vllm_version}" in effective_base
    assert output["manifest_jobs"] == expected_manifest


def test_multi_runtime_rocm_matrix_expansion(tmp_path):
    pack = tmp_path / "pack"
    _matrix(
        pack,
        [
            {
                "backend": "rocm",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [
                    "ROCM_VERSION=7.2.3",
                    "VLLM_VERSION=0.33.0",
                    "VLLM_BASE_IMAGE=vllm/vllm-openai-rocm:v0.33.0-rocm72",
                ],
            },
            {
                "backend": "rocm",
                "services": ["vllm"],
                "platforms": ["linux/amd64"],
                "args": [
                    "ROCM_VERSION=10.0.0",
                    "VLLM_VERSION=0.33.0",
                    "VLLM_BASE_IMAGE=vllm/vllm-openai-rocm:v0.33.0-rocm100",
                ],
            },
        ],
    )
    _dockerfile(
        pack,
        "rocm/Dockerfile.vllm",
        "ARG ROCM_VERSION=10.0.0\n"
        "ARG VLLM_VERSION=0.33.0\n"
        "ARG VLLM_BASE_IMAGE=vllm/vllm-openai-rocm:v0.33.0-rocm100\n",
    )

    result, output = _expand(pack, tmp_path, backend="rocm", service="vllm")

    assert result.returncode == 0, result.stdout + result.stderr
    jobs = {job["original_backend_version"]: job for job in output["build_jobs"]}
    assert set(jobs) == {"7.2.3", "10.0.0"}
    for runtime, short_ver, suffix in [
        ("7.2.3", "7.2", "rocm72"),
        ("10.0.0", "10.0", "rocm100"),
    ]:
        job = jobs[runtime]
        assert job["platform"] == "linux/amd64"
        assert job["backend_variant"] == ""
        assert job["backend_version"] == short_ver
        assert job["tag"] == f"rocm{short_ver}-vllm0.33.0"
        args = dict(arg.split("=", 1) for arg in job["args"])
        assert args["VLLM_BASE_IMAGE"] == f"vllm/vllm-openai-rocm:v0.33.0-{suffix}"
        assert output["manifest_jobs"][job["tag"]] == [job["platform_tag"]]


@pytest.mark.parametrize("entry_point", ["make", "workflow"])
@pytest.mark.parametrize("operation", ["", "repair"])
@pytest.mark.parametrize("flavor", ["", "openeuler"])
@pytest.mark.parametrize(
    "recipe",
    ["Dockerfile.vllm", "Dockerfile.vllm.openeuler", "Dockerfile", None],
)
def test_build_entry_point_selection(tmp_path, entry_point, operation, flavor, recipe):
    """Run the caller's selection code only; no build or Pack job is invoked."""
    pack = tmp_path / "pack"
    context = pack / ".post_operation" / operation if operation else pack
    pack.mkdir()
    shutil.copy(RESOLVER, pack / RESOLVER.name)
    shutil.copy(PACK_DIR / "dependencies.json", pack / "dependencies.json")
    expected = _dockerfile(context, f"cuda/{recipe}") if recipe else None
    output = tmp_path / "output"
    env = {
        **os.environ,
        "INPUT_POST_OPERATION": operation,
        "INPUT_DOCKERFILE_FLAVOR": flavor,
        "INPUT_WITH_CACHE": "false",
        "INPUT_ARGS": "",
        "GITHUB_OUTPUT": str(output),
        "JOB_BACKEND": "cuda",
        "JOB_TARGET": "vllm",
        "JOB_FLAVOR": flavor,
    }
    if entry_point == "make":
        lines = (REPO_ROOT / "Makefile").read_text().splitlines()
        start = next(i for i, line in enumerate(lines) if "JOB_DOCKERFILE=" in line)
        end = next(i for i in range(start, len(lines)) if "JOB_LOCATION=" in lines[i])
        selection = "\n".join(lines[start : end + 1])
        makefile = tmp_path / "Makefile"
        makefile.write_text(
            f"SHELL := /bin/bash\nSRCDIR := {tmp_path}\n"
            f"PACKAGE_POST_OPERATION := {operation}\n.SILENT:\nselect:\n"
            "\tset -e; \\\n"
            f"{selection}\n"
            '\techo "docker_file=$${JOB_DOCKERFILE}" >> "$${GITHUB_OUTPUT}"; \\\n'
            '\techo "docker_context=$${JOB_LOCATION}" >> "$${GITHUB_OUTPUT}"\n',
        )
        command = ["make", "-f", str(makefile), "select"]
    else:
        metadata_step = yaml.safe_load(
            (REPO_ROOT / ".github/workflows/pack.yml").read_text(encoding="utf-8"),
        )["jobs"]["build"]["steps"]
        step = next(s for s in metadata_step if s.get("id") == "metadata")
        assert step["env"]["INPUT_DOCKERFILE_FLAVOR"] == "${{ matrix.flavor }}"
        metadata = step["run"]
        metadata = metadata.replace("${{ github.workspace }}", str(tmp_path))
        metadata = metadata.replace("${{ matrix.backend }}", "cuda")
        metadata = metadata.replace("${{ matrix.service }}", "vllm")
        assert "${{" not in metadata
        command = ["bash", "-c", metadata]

    result = subprocess.run(  # noqa: S603
        command,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    exported = output.read_text() if output.exists() else ""
    should_succeed = expected is not None and (
        (flavor == "openeuler" and recipe == "Dockerfile.vllm.openeuler")
        or (
            flavor == ""
            and (
                recipe == "Dockerfile.vllm"
                or (bool(operation) and recipe == "Dockerfile")
            )
        )
    )
    if should_succeed:
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"docker_file={expected}\n" in exported
        assert f"docker_context={expected.parent}\n" in exported
    else:
        assert result.returncode != 0
        assert "Dockerfile not found" in result.stderr
        assert "docker_file=" not in exported


@pytest.mark.parametrize(
    "job_payload,expected_flavor",
    [
        ({"flavor": "openeuler"}, "openeuler"),
        ({"flavor": ""}, ""),
        ({}, ""),
    ],
)
def test_makefile_extracts_job_flavor_from_build_job(
    tmp_path,
    job_payload,
    expected_flavor,
):
    lines = (REPO_ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    flavor_line = next(line for line in lines if "JOB_FLAVOR=" in line)
    makefile = tmp_path / "Makefile"
    makefile.write_text(
        "SHELL := /bin/bash\n.SILENT:\nextract:\n"
        "\tset -e; \\\n"
        f"{flavor_line}\n"
        '\tprintf "%s" "$${JOB_FLAVOR}"\n',
        encoding="utf-8",
    )
    result = subprocess.run(  # noqa: S603
        ["make", "-f", str(makefile), "extract"],  # noqa: S607
        env={**os.environ, "BUILD_JOB": json.dumps(job_payload)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == expected_flavor


def _patch_preimage_block(patch_text: str) -> str:
    """Return the pre-patch context/removed lines of the first unified diff hunk."""
    in_hunk = False
    lines: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith("@@ "):
            if in_hunk:
                break
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("+"):
            continue
        if line.startswith((" ", "-")):
            lines.append(line[1:])
        elif line == "":
            lines.append("")
    return "\n".join(lines)


@pytest.fixture
def ascend_mooncake_lookup(tmp_path):
    if shutil.which("patch") is None:
        pytest.skip("patch utility is required for this test")
    patch = PACK_DIR / "cann/patches/vllm_ascend/001_remote_host_port.patch"
    if not patch.is_file():
        pytest.skip("001_remote_host_port.patch is not present in pack/cann/patches")
    # Freeze the upstream port lookup so the packaging patch runs without NPU imports.
    # vllm-ascend 8fde6d4e335fe300e2b949aab0e31659cce0811d.
    source = """class MooncakeConnectorWorker:
    def _get_remote_host_info_by_port(
        self,
        base_port: int,
        remote_handshake_port: int,
        remote_host: str,
        remote_engine_id: str,
        remote_multi_nodes_meta_mapping: dict,
    ):
        if remote_multi_nodes_meta_mapping is None:
            return remote_host, remote_engine_id

        kv_port = self.vllm_config.kv_transfer_config.kv_port
        rank = str(remote_handshake_port - kv_port)
        info = remote_multi_nodes_meta_mapping.get(rank)
        if info is None:
            rank = str(remote_handshake_port - base_port)
            info = remote_multi_nodes_meta_mapping.get(rank)
        if info is None:
            return remote_host, remote_engine_id
        return info.get("host", remote_host), info.get("engine_id", remote_engine_id)
"""
    patch_text = patch.read_text(encoding="utf-8")
    preimage = _patch_preimage_block(patch_text)
    if (
        preimage
        and "--- a/vllm_ascend/" in patch_text
        and "+++ b/vllm_ascend/" in patch_text
        and preimage not in source
    ):
        pytest.skip(
            "001_remote_host_port.patch context has been adapted for a newer vllm-ascend revision",
        )
    path = tmp_path / "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py"
    path.parent.mkdir(parents=True)
    path.write_text(source)
    result = subprocess.run(  # noqa: S603
        ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch)],  # noqa: S607
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    namespace = {}
    exec(compile(ast.parse(path.read_text()), str(path), "exec"), namespace)  # noqa: S102
    worker = namespace["MooncakeConnectorWorker"]()
    worker.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_port=44000),
    )
    return worker._get_remote_host_info_by_port  # noqa: SLF001


@pytest.mark.parametrize("dp_rank", [0, 1])
@pytest.mark.parametrize("tp_rank", range(4))
def test_ascend_mooncake_resolves_remote_worker_by_absolute_port(
    ascend_mooncake_lookup,
    dp_rank,
    tp_rank,
):
    # The sender's offsets include DP, while the receiver owns a different port band.
    offset = dp_rank * 4
    mapping = {
        str(offset + tp): {
            "host": "head" if tp < 2 else "headless",
            "engine_id": f"p{dp_rank}",
            "handshake_port": 43000 + offset + tp,
        }
        for tp in range(4)
    }
    assert ascend_mooncake_lookup(
        43000 + offset,
        43000 + offset + tp_rank,
        "head",
        "fallback",
        mapping,
    ) == ("head" if tp_rank < 2 else "headless", f"p{dp_rank}")


@pytest.mark.parametrize(
    "mapping,base,port,expected",
    [
        (None, 43000, 43002, ("head", "fallback")),
        ({}, 43000, 43002, ("head", "fallback")),
        ({"2": {"host": "legacy", "engine_id": "p0"}}, 43000, 43002, ("legacy", "p0")),
        (
            {"2": {"host": "legacy-local", "engine_id": "p1"}},
            43000,
            44002,
            ("legacy-local", "p1"),
        ),
        (
            {
                "6": {"handshake_port": 43006, "host": "explicit", "engine_id": "p1"},
                "2": {"host": "wrong", "engine_id": "wrong"},
            },
            43004,
            43006,
            ("explicit", "p1"),
        ),
        ({"6": {"handshake_port": 43006}}, 43004, 43006, ("head", "fallback")),
        (
            {
                "6": {"handshake_port": 43006, "host": "ambiguous"},
                "7": {"handshake_port": 43006, "host": "ambiguous2"},
            },
            43004,
            43006,
            ("head", "fallback"),
        ),
    ],
)
def test_ascend_mooncake_preserves_legacy_port_lookup(
    ascend_mooncake_lookup,
    mapping,
    base,
    port,
    expected,
):
    assert ascend_mooncake_lookup(base, port, "head", "fallback", mapping) == expected


def test_ascend_hixl_channel_ids_survive_server_restart(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None or shutil.which("patch") is None:
        pytest.skip("C++ compiler and patch utility are required for this test")
    # HIXL v9.2.0, 60dbe9d1d7d9a7eef04bc3dbf84edbad2188230a.
    source = tmp_path / "src/hixl/cs/hixl_cs_server.cc"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n" * 11
        + "#include <atomic>\n#include <cinttypes>\n#include <iostream>\n"
        + "\n" * 26
        + "std::atomic<uint64_t> g_next_server_channel_index{0UL};\n\n"
        "int main() {\n"
        '  std::cout << g_next_server_channel_index.fetch_add(1U) << " "\n'
        "            << g_next_server_channel_index.fetch_add(1U);\n"
        "}\n",
        encoding="utf-8",
    )
    executable = tmp_path / "channels"

    def run_processes():
        subprocess.run(  # noqa: S603
            [compiler, "-std=c++17", str(source), "-o", str(executable)],
            check=True,
            capture_output=True,
        )
        return [
            tuple(
                map(
                    int,
                    subprocess.check_output([str(executable)], text=True).split(),  # noqa: S603
                ),
            )
            for _ in range(2)
        ]

    assert run_processes() == [(0, 1), (0, 1)]
    patch = PACK_DIR / "cann/patches/hixl/001_channel_generation.patch"
    subprocess.run(  # noqa: S603
        ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch)],  # noqa: S607
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    generations = run_processes()
    assert all(first > 0 and second == first + 1 for first, second in generations)
    assert len({value for pair in generations for value in pair}) == 4


@pytest.mark.parametrize(
    "recipe,architecture,skipped",
    [
        ("cann/Dockerfile.vllm", "310p", True),
        ("cann/Dockerfile.vllm", "910b", False),
        ("cann/Dockerfile.vllm.openeuler", "310p", True),
        ("cann/Dockerfile.vllm.openeuler", "950", False),
    ],
)
def test_hixl_host_build_skips_architecture_without_mooncake(
    tmp_path,
    recipe,
    architecture,
    skipped,
):
    dockerfile = (PACK_DIR / recipe).read_text()
    stage_header = "FROM vllm-build AS vllm-build-hixl\n"
    if stage_header not in dockerfile:
        pytest.skip(f"vllm-build-hixl stage is not present in pack/{recipe}")
    stage = dockerfile.split(stage_header, 1)[1]
    script = stage.split("<<EOF\n", 1)[1].split("\nEOF", 1)[0]
    output = tmp_path / "output"
    script = script.replace("/output", str(output)).replace(
        "/tmp/hixl",  # noqa: S108 -- replace the Docker build path for isolation
        str(tmp_path / "hixl"),
    )
    # No source download or CANN installation is allowed in this recipe check.
    script = "source() { :; }; curl() { return 87; };\n" + script
    result = subprocess.run(  # noqa: S603
        ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
        env={**os.environ, "CANN_ARCHS": architecture},
        capture_output=True,
        check=False,
    )
    assert (result.returncode == 0) is skipped
    assert output.is_dir()
    assert not list(output.iterdir())
