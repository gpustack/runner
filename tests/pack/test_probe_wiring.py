"""Check service recipe selection and collection from final Package digests.

Only explicit historical operations receive the legacy shared build context.
Active recipes need no dependency instrumentation.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = REPO_ROOT / "pack"

MATRIX_YAML = PACK_DIR / "matrix.yaml"


def _dockerfile_service(path: Path) -> str:
    """Extract `<service>` from `Dockerfile.<service>[.<flavor>]`."""
    parts = path.name.split(".", 2)
    if len(parts) < 2 or parts[0] != "Dockerfile" or not parts[1]:
        msg = f"unexpected Dockerfile name: {path.name}"
        raise ValueError(msg)
    return parts[1]


FLAVOR_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _dockerfile_flavor(path: Path) -> str:
    """Extract and validate optional `<flavor>` from `Dockerfile.<service>[.<flavor>]`."""
    parts = path.name.split(".", 2)
    if len(parts) < 3:
        return ""
    flavor = parts[2]
    if not FLAVOR_RE.fullmatch(flavor):
        msg = f"invalid Dockerfile flavor in {path.name}: {flavor!r}"
        raise ValueError(msg)
    return flavor


def _matrix_build_targets() -> set[tuple[str, str, str]]:
    """Every (backend, service, flavor) tuple pack/matrix.yaml expands into.

    matrix.yaml is where a service actually enters the build -- expand_matrix.sh
    derives `matrix.backend`, `matrix.service`, and `matrix.flavor` from
    `rules[]` -- so a target absent from here is one no build can ever reach.
    """
    data = yaml.safe_load(MATRIX_YAML.read_text(encoding="utf-8")) or {}
    targets: set[tuple[str, str, str]] = set()
    for rule in data.get("rules") or []:
        backend = rule.get("backend")
        flavor = rule.get("flavor") or ""
        if not backend:
            continue
        for service in rule.get("services") or []:
            targets.add((backend, service, flavor))
    if not targets:
        errmsg = (
            f"no (backend, service) pairs found in {MATRIX_YAML} -- the matrix "
            f"layout changed, and every test in this file would otherwise "
            f"silently cover nothing"
        )
        raise RuntimeError(errmsg)
    return targets


def _resolve_dockerfile(backend: str, service: str, flavor: str = "") -> Path:
    """Ask the build selector which Dockerfile supplies this target."""
    command = [
        "bash",
        str(PACK_DIR / "resolve_dockerfile.sh"),
        str(PACK_DIR),
        backend,
        service,
        "",
    ]
    if flavor:
        command.append(flavor)
    result = subprocess.run(  # noqa: S603
        command,
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(result.stdout.strip())


BUILD_TARGETS = sorted(
    (_resolve_dockerfile(backend, service, flavor), service, flavor)
    for backend, service, flavor in _matrix_build_targets()
)
ACTIVE_DOCKERFILES = sorted(PACK_DIR.glob("*/Dockerfile.*"))
HISTORICAL_PROBE_RECIPES = sorted(
    path
    for path in (PACK_DIR / ".post_operation").rglob("Dockerfile*")
    if "probe_dependencies.sh" in path.read_text(encoding="utf-8")
)
FROM_RE = re.compile(r"^FROM\s+(\S+)\s+AS\s+(\S+)\s*$", re.IGNORECASE | re.MULTILINE)


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def _assert_runtime_recipe(text: str, service: str):
    instructions = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    for token in (
        "DEPENDENCY_PACKAGES",
        "probe_dependencies.sh",
        "/etc/gpustack-runner/dependencies.json",
        "from=shared",
    ):
        assert token not in instructions, f"active recipe contains {token}"
    stages = list(FROM_RE.finditer(instructions))
    assert stages, "recipe has no named stages"
    assert all(not stage[2].endswith("-deps") for stage in stages), (
        "dependency export stage"
    )
    assert stages[-1][2] == service, "default output is not the service target"
    assert stages[-1][1].lower() != "scratch", "service target is an empty export"
    entrypoint = re.search(
        r"^ENTRYPOINT\s",
        instructions[stages[-1].end() :],
        re.MULTILINE,
    )
    assert entrypoint, "service entrypoint is missing"


def test_discovery_found_build_targets():
    assert BUILD_TARGETS, f"no build targets resolved from {MATRIX_YAML}"
    assert ACTIVE_DOCKERFILES, "no active service recipes found"
    assert HISTORICAL_PROBE_RECIPES, "no historical probe callers found"
    for path, service, flavor in BUILD_TARGETS:
        assert path in ACTIVE_DOCKERFILES
        expected_name = (
            f"Dockerfile.{service}.{flavor}" if flavor else f"Dockerfile.{service}"
        )
        assert path.name == expected_name
        assert _dockerfile_service(path) == service


@pytest.mark.parametrize("path", ACTIVE_DOCKERFILES, ids=_rel)
def test_active_recipe_outputs_service_without_instrumentation(path):
    _dockerfile_flavor(path)
    _assert_runtime_recipe(path.read_text(encoding="utf-8"), _dockerfile_service(path))


@pytest.mark.parametrize(
    "bad_name",
    ["Dockerfile.vllm.", "Dockerfile.vllm.a.b", "Dockerfile.vllm.OpenEuler"],
)
def test_dockerfile_flavor_rejects_malformed_suffix(bad_name):
    with pytest.raises(ValueError, match="invalid Dockerfile flavor"):
        _dockerfile_flavor(PACK_DIR / "cann" / bad_name)


@pytest.mark.parametrize(
    "filename,expected_service,expected_flavor",
    [
        ("Dockerfile.vllm", "vllm", ""),
        ("Dockerfile.vllm.openeuler", "vllm", "openeuler"),
        ("Dockerfile.sglang.openeuler", "sglang", "openeuler"),
    ],
)
def test_flavored_dockerfile_name_extracts_service_target(
    filename,
    expected_service,
    expected_flavor,
):
    path = PACK_DIR / "cann" / filename
    assert _dockerfile_service(path) == expected_service
    assert _dockerfile_flavor(path) == expected_flavor
    recipe = f'FROM runtime AS {expected_service}\nENTRYPOINT ["tini", "--"]\n'
    _assert_runtime_recipe(recipe, _dockerfile_service(path))
    if expected_flavor:
        wrong_stage = f'FROM runtime AS {expected_flavor}\nENTRYPOINT ["tini", "--"]\n'
        with pytest.raises(AssertionError, match="service target"):
            _assert_runtime_recipe(wrong_stage, _dockerfile_service(path))


@pytest.mark.parametrize(
    "extra",
    [
        'ARG DEPENDENCY_PACKAGES=""',
        "RUN --mount=type=bind,from=shared,source=probe_dependencies.sh echo probe",
        "COPY dependencies.json /etc/gpustack-runner/dependencies.json",
        "FROM scratch AS vllm-deps",
    ],
)
def test_recipe_check_rejects_instrumentation(extra):
    recipe = 'FROM runtime AS vllm\nENTRYPOINT ["tini", "--"]\n'
    _assert_runtime_recipe(recipe, "vllm")
    with pytest.raises(AssertionError):
        _assert_runtime_recipe(recipe + extra + "\n", "vllm")


@pytest.fixture
def pack_workflow():
    result = subprocess.run(  # noqa: S603
        ["yq", "-o=json", ".", str(REPO_ROOT / ".github/workflows/pack.yml")],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    "path",
    [
        PACK_DIR / "cuda/Dockerfile.vllm",
        PACK_DIR / "cann/Dockerfile.vllm",
        *HISTORICAL_PROBE_RECIPES,
    ],
    ids=_rel,
)
def test_workflow_supplies_the_selected_recipe_build_contexts(
    tmp_path,
    pack_workflow,
    path,
):
    steps = {step["name"]: step for step in pack_workflow["jobs"]["build"]["steps"]}
    assert (
        steps["Get Metadata"]["env"]["INPUT_DOCKERFILE_FLAVOR"]
        == "${{ matrix.flavor }}"
    )
    historical = ".post_operation" in path.parts
    operation = path.parent.parent.name if historical else ""
    flavor = "" if historical else _dockerfile_flavor(path)
    script = steps["Get Metadata"]["run"]
    for expression, value in (
        ("github.workspace", str(REPO_ROOT)),
        ("matrix.backend", path.parent.name),
        ("matrix.service", "vllm"),
    ):
        script = script.replace("${{ " + expression + " }}", value)
    assert "${{" not in script
    output = tmp_path / "output"
    result = subprocess.run(  # noqa: S603 - Runs the workflow with controlled inputs.
        ["bash", "-c", script],  # noqa: S607
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(output),
            "INPUT_NAMESPACE": "gpustack",
            "INPUT_REPOSITORY": "runner",
            "INPUT_CACHE_REPOSITORY": "runner-cache",
            "INPUT_POST_OPERATION": operation,
            "INPUT_DOCKERFILE_FLAVOR": flavor,
            "INPUT_WITH_CACHE": "false",
            "INPUT_PLATFORM_TAG": "fixture-linux-amd64",
            "INPUT_PLATFORM_TAG_CACHE": "",
            "INPUT_ARGS": "VLLM_VERSION=0.29.0",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    exported = output.read_text()
    assert f"docker_file={path}\n" in exported
    assert "build_args<<EOF\nVLLM_VERSION=0.29.0\nEOF\n" in exported
    context = f"shared={PACK_DIR / 'shared'}\n" if historical else ""
    assert f"build_contexts<<EOF\n{context}EOF\n" in exported
    assert steps["Package"]["with"]["build-contexts"] == (
        "${{ steps.metadata.outputs.build_contexts }}"
    )
    assert steps["Package"]["with"]["target"] == "${{ matrix.service }}"
    if historical:
        helper = PACK_DIR / "shared/probe_dependencies.sh"
        assert helper.is_file()
        legacy_output = tmp_path / "legacy.json"
        result = subprocess.run(  # noqa: S603
            ["bash", str(helper), str(legacy_output)],  # noqa: S607
            env={**os.environ, "DEPENDENCY_PACKAGES": ""},
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        assert not legacy_output.exists()


def test_workflow_metadata_step_resolves_flavored_recipe(tmp_path, pack_workflow):
    steps = {step["name"]: step for step in pack_workflow["jobs"]["build"]["steps"]}
    assert (
        steps["Get Metadata"]["env"]["INPUT_DOCKERFILE_FLAVOR"]
        == "${{ matrix.flavor }}"
    )
    pack = tmp_path / "pack"
    (pack / "cann").mkdir(parents=True)
    shutil.copy(PACK_DIR / "resolve_dockerfile.sh", pack / "resolve_dockerfile.sh")
    (pack / "cann/Dockerfile.vllm").write_text(
        'FROM ubuntu AS vllm\nENTRYPOINT ["tini", "--"]\n',
        encoding="utf-8",
    )
    flavored = pack / "cann/Dockerfile.vllm.openeuler"
    flavored.write_text(
        'FROM openeuler AS vllm\nENTRYPOINT ["tini", "--"]\n',
        encoding="utf-8",
    )
    script = steps["Get Metadata"]["run"]
    for expression, value in (
        ("github.workspace", str(tmp_path)),
        ("matrix.backend", "cann"),
        ("matrix.service", "vllm"),
    ):
        script = script.replace("${{ " + expression + " }}", value)
    assert "${{" not in script
    output = tmp_path / "output"
    result = subprocess.run(  # noqa: S603
        ["bash", "-c", script],  # noqa: S607
        cwd=tmp_path,
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(output),
            "INPUT_NAMESPACE": "gpustack",
            "INPUT_REPOSITORY": "runner",
            "INPUT_CACHE_REPOSITORY": "runner-cache",
            "INPUT_POST_OPERATION": "",
            "INPUT_DOCKERFILE_FLAVOR": "openeuler",
            "INPUT_WITH_CACHE": "false",
            "INPUT_PLATFORM_TAG": "cann9.3-950-vllm0.34.0-linux-amd64",
            "INPUT_PLATFORM_TAG_CACHE": "",
            "INPUT_ARGS": "CANN_ARCHS=950",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    exported = output.read_text(encoding="utf-8")
    assert f"docker_file={flavored}\n" in exported
    assert f"docker_context={flavored.parent}\n" in exported


def test_workflow_collects_final_package_digest_on_native_build_job(pack_workflow):
    build = pack_workflow["jobs"]["build"]
    steps = {step["name"]: step for step in build["steps"]}
    assert build["runs-on"] == "${{ matrix.runner }}"
    assert steps["Package"]["id"] == "package"
    assert (
        steps["Record Package Output"]["env"]["PACKAGE_DIGEST"]
        == "${{ steps.package.outputs.digest }}"
    )
    assert (
        steps["Record Package Output"]["env"]["BUILD_ATTEMPT"]
        == "${{ github.run_attempt }}"
    )
    assert "collect-record" in steps["Collect Dependencies"]["run"]
    # Large backends (ROCm images exceed 20 GB) cannot pull and probe within
    # the collector's 300s default, so the workflow must raise the budget.
    assert "--timeout 1800" in steps["Collect Dependencies"]["run"]
    assert (
        steps["Collect Dependencies"]["if"]
        == "${{ github.event.inputs.dry_run == 'false' }}"
    )
    assert "Export Dependencies" not in steps
    names = list(steps)
    assert (
        names.index("Package")
        < names.index("Record Package Output")
        < names.index("Upload Package Output")
        < names.index("Collect Dependencies")
        < names.index("Upload Dependencies")
    )


def test_workflow_reruns_replace_only_the_selected_job_artifacts(pack_workflow):
    steps = {step["name"]: step for step in pack_workflow["jobs"]["build"]["steps"]}
    for name, prefix in (
        ("Upload Package Output", "builds"),
        ("Upload Dependencies", "dependencies"),
    ):
        upload = steps[name]
        assert upload["with"]["name"] == prefix + "-${{ matrix.platform_tag }}"
        assert upload["with"]["overwrite"] is True
        assert upload["with"]["if-no-files-found"] == "error"
    assert "always()" in steps["Upload Dependencies"]["if"]
    assert "invocation" not in steps["Upload Dependencies"]["with"]["name"]
    outputs = pack_workflow["jobs"]["expand-matrix"]["outputs"]
    assert outputs["context"] == "${{ steps.freeze.outputs.context }}"


def test_workflow_verifies_manifest_before_catalog(pack_workflow):
    manifest = pack_workflow["jobs"]["manifest"]
    steps = {step["name"]: step for step in manifest["steps"]}
    assert "build" in manifest["needs"]
    assert " publish " in steps["Manifest"]["run"]
    assert (
        steps["Manifest"]["env"]["INPUT_CONTEXT"]
        == "${{ needs.expand-matrix.outputs.context }}"
    )
    merge = pack_workflow["jobs"]["merge-runner"]
    assert "manifest" in merge["needs"]
    steps = {step["name"]: step for step in merge["steps"]}
    env = steps["Merge Runner"]["env"]
    assert env["INPUT_CONTEXT"] == "${{ needs.expand-matrix.outputs.context }}"
    assert env["INPUT_MANIFESTS_FILE"].endswith("/manifests/manifests.json")
    assert {step.get("with", {}).get("pattern") for step in merge["steps"]} >= {
        "builds-*",
        "dependencies-*",
    }


def test_merge_workflow_uses_locked_runtime_dependencies(tmp_path, pack_workflow):
    steps = {
        step["name"]: step for step in pack_workflow["jobs"]["merge-runner"]["steps"]
    }
    setup = steps["Setup UV"]
    assert setup["uses"] == "astral-sh/setup-uv@v7"
    assert setup["with"]["version"] == "0.8.24"
    assert setup["with"]["enable-cache"] is True
    assert setup["with"]["python-version"] in {"3.10", "3.11", "3.12"}
    assert not setup.get("continue-on-error", False)
    install = steps["Install Runtime Dependencies"]
    assert install["run"] == "uv sync --locked --no-dev --no-install-project"
    assert not install.get("continue-on-error", False)
    names = list(steps)
    assert names.index("Setup UV") < names.index("Install Runtime Dependencies")
    assert names.index("Install Runtime Dependencies") < names.index("Merge Runner")

    for name in ("pyproject.toml", "uv.lock"):
        shutil.copyfile(REPO_ROOT / name, tmp_path / name)
    script = tmp_path / "pack/merge_runner.sh"
    script.parent.mkdir()
    shutil.copyfile(
        REPO_ROOT / "pack/promote_support.py",
        tmp_path / "pack/promote_support.py",
    )
    script.write_text(
        "set -euo pipefail\n"
        "python3 - <<'PY'\n"
        "import importlib.util, json, sys\n"
        "from packaging.version import Version\n"
        "assert Version('1.0rc1') < Version('1.0')\n"
        "assert importlib.util.find_spec('pytest') is None\n"
        # The gate below keeps this test honest: if PyYAML ever enters the
        # locked runtime, the promote invocation no longer proves anything.
        "assert importlib.util.find_spec('yaml') is None\n"
        "assert importlib.util.find_spec('gpustack_runner') is None\n"
        "print(json.dumps({'prefix': sys.prefix}))\n"
        "PY\n"
        # Merge Runner ends by promoting support records through the exact
        # script line below; it must work in this PyYAML-free environment.
        "scratch=$(mktemp -d)\n"
        "{\n"
        "  echo '<!-- runner-support-records:start -->'\n"
        "  echo '| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |'\n"
        "  echo '| --- | --- | --- | --- | --- | --- | --- | --- |'\n"
        "  echo '<!-- runner-support-records:end -->'\n"
        '} >"$scratch/support.md"\n'
        'printf \'%s\' \'{"matrix": {"build_jobs": []}}\' >"$scratch/context.json"\n'
        "printf '%s' '{}' >\"$scratch/dependencies.json\"\n"
        'python3 "$(dirname "${BASH_SOURCE[0]}")/promote_support.py" promote \\\n'
        '  --support "$scratch/support.md" --context "$scratch/context.json" \\\n'
        '  --dependencies "$scratch/dependencies.json" --output "$scratch/promoted.md"\n'
        'cmp "$scratch/support.md" "$scratch/promoted.md"\n',
    )
    env = {
        **os.environ,
        "UV_PROJECT_ENVIRONMENT": str(tmp_path / ".venv"),
        # Exercise each CI Python without downloading another interpreter.
        "UV_PYTHON": sys.executable,
        "UV_OFFLINE": "1",
    }
    env.pop("VIRTUAL_ENV", None)
    for command in (
        install["run"],
        steps["Merge Runner"]["run"].replace("${{ github.workspace }}", str(tmp_path)),
    ):
        result = subprocess.run(  # noqa: S603 - Runs workflow setup in a temporary project.
            ["bash", "-c", command],  # noqa: S607
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["prefix"] == str(tmp_path / ".venv")
    assert not (tmp_path / "gpustack_runner").exists()


@pytest.mark.parametrize("shell", ["bash", "/bin/bash"])
def test_workflow_freeze_and_record_commands_execute(tmp_path, pack_workflow, shell):
    job = {
        "backend": "cuda",
        "service": "vllm",
        "platform": "linux/amd64",
        "platform_tag": "cuda-vllm-linux-amd64",
        "tag": "cuda-vllm",
    }
    steps = {
        step["name"]: step for step in pack_workflow["jobs"]["expand-matrix"]["steps"]
    }
    env = {
        **os.environ,
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_SHA": "b" * 40,
        "INPUT_NAMESPACE": "gpustack",
        "INPUT_REPOSITORY": "runner",
        "BUILD_JOBS": json.dumps([job]),
        "MANIFEST_JOBS": json.dumps({job["tag"]: [job["platform_tag"]]}),
    }
    result = subprocess.run(  # noqa: S603
        [shell, "-c", steps["Freeze Invocation"]["run"]],
        env=env,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    context = json.loads((tmp_path / "output").read_text().removeprefix("context="))
    assert context["matrix"]["build_jobs"] == [job]
    assert context["invocation"]["source_revision"] == env["GITHUB_SHA"]
    assert context["invocation"]["workflow_run"] == env["GITHUB_RUN_ID"]
    steps = {step["name"]: step for step in pack_workflow["jobs"]["build"]["steps"]}
    env.update(
        INPUT_CONTEXT=json.dumps(context),
        PACKAGE_DIGEST="sha256:" + "a" * 64,
        BUILD_JOB=job["platform_tag"],
        BUILD_ATTEMPT="2",
    )
    command = [shell, "-c", steps["Record Package Output"]["run"]]
    result = subprocess.run(  # noqa: S603 - Executes the repository workflow against fake inputs.
        command,
        env=env,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    record_path = tmp_path / "build.json"
    record = json.loads(record_path.read_text())
    assert record["invocation"] == context["invocation"]
    assert record["build"]["image_digest"] == env["PACKAGE_DIGEST"]
    assert record["build"]["attempt"] == 2
    assert record["build"]["platform"] == job["platform"]
    before = record_path.read_bytes()
    env["PACKAGE_DIGEST"] = ""
    result = subprocess.run(  # noqa: S603 - Executes the repository workflow against fake inputs.
        command,
        env=env,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert result.returncode != 0
    assert "invalid build image_digest" in result.stderr
    assert record_path.read_bytes() == before


def test_workflow_keeps_first_invocation_immutable(pack_workflow):
    steps = {
        step["name"]: step for step in pack_workflow["jobs"]["expand-matrix"]["steps"]
    }
    assert steps["Download Frozen Invocation"]["if"] == "${{ github.run_attempt > 1 }}"
    upload = steps["Upload Frozen Invocation"]
    assert upload["if"] == "${{ github.run_attempt == 1 }}"
    assert upload["with"]["name"] == "pack-context"
    assert upload["with"].get("overwrite", False) is False
    assert (
        '--previous "$RUNNER_TEMP/invocation/context.json"'
        in steps["Freeze Invocation"]["run"]
    )


@pytest.mark.parametrize(
    "workflow",
    sorted((REPO_ROOT / ".github/workflows").glob("*.yml")),
    ids=lambda path: path.name,
)
def test_generated_pull_requests_sign_off_commits(workflow):
    """Workflow-generated PRs must carry a DCO sign-off on every commit."""
    result = subprocess.run(  # noqa: S603
        ["yq", "-o=json", ".", str(workflow)],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(result.stdout)
    offenders = [
        f"{workflow.name}:{name}"
        for name, job in (parsed.get("jobs") or {}).items()
        for step in job.get("steps") or []
        if "create-pull-request" in (step.get("uses") or "")
        and str((step.get("with") or {}).get("signoff")).lower() != "true"
    ]
    assert not offenders, f"generated pull requests must sign off commits: {offenders}"
