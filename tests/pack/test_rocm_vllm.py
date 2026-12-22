"""Exercise ROCm vLLM compiler target selection without building images."""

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

ROOT = Path(__file__).resolve().parents[2]


def _active_rocm_vllm_runtimes() -> list[str]:
    recipe = (ROOT / "pack/rocm/Dockerfile.vllm").read_text(encoding="utf-8")
    default_match = re.search(r"^ARG\s+ROCM_VERSION=([^\s]+)", recipe, re.MULTILINE)
    default_runtime = default_match.group(1).strip('"') if default_match else ""
    rules = yaml.safe_load((ROOT / "pack/matrix.yaml").read_text(encoding="utf-8"))[
        "rules"
    ]
    runtimes: list[str] = []
    for rule in rules:
        if rule.get("backend") != "rocm" or "vllm" not in (rule.get("services") or []):
            continue
        args = dict(arg.split("=", 1) for arg in rule.get("args") or [])
        runtime = args.get("ROCM_VERSION") or default_runtime
        if runtime and runtime not in runtimes:
            runtimes.append(runtime)
    assert runtimes, "expected at least one rocm/vllm runtime in pack/matrix.yaml"
    return runtimes


def _is_therock_runtime(runtime: str) -> bool:
    return int(runtime.split(".", 1)[0]) >= 10


def _extract_target_selection_snippet(recipe: str, prefix: str) -> str:
    start = recipe.index(f'    {prefix}_ROCM_ARCHS="')
    end = recipe.index(
        f'    export PYTORCH_ROCM_ARCH="${{{prefix}_ROCM_ARCHS}}"',
        start,
    )
    end = recipe.index("\n", end)
    if prefix == "LC":
        end = recipe.index("    export TORCH_DONT_CHECK_COMPILER_ABI", end)
    return recipe[start:end]


def _run_selection(
    snippet: str,
    runtime: str,
    override: str,
    base: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - execute only the recipe's environment selection.
        [  # noqa: S607 - Bash is required by the repository and recipe.
            "bash",
            "-eu",
            "-c",
            snippet
            + '\nprintf "%s\\n%s" "$PYTORCH_ROCM_ARCH" "${HIPCC_COMPILE_FLAGS_APPEND:-}"',
        ],
        env={
            **os.environ,
            "ROCM_VERSION": runtime,
            "ROCM_ARCHS": override,
            "PYTORCH_ROCM_ARCH": base,
            "CMAKE_MAX_JOBS": "4",
            "HIPCC_COMPILE_FLAGS_APPEND": "",
        },
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("prefix", ["LC", "VL"])
@pytest.mark.parametrize("runtime", _active_rocm_vllm_runtimes())
@pytest.mark.parametrize(
    "override,base,expected_mode",
    [
        ("", "gfx942;gfx950", "inherit_or_default"),
        ("gfx1100", "gfx942;gfx950", "override"),
        ("", "", "empty_base"),
    ],
)
def test_build_stages_select_gpu_targets(
    prefix,
    runtime,
    override,
    base,
    expected_mode,
):
    recipe = (ROOT / "pack/rocm/Dockerfile.vllm").read_text(encoding="utf-8")
    snippet = _extract_target_selection_snippet(recipe, prefix)
    result = _run_selection(snippet, runtime, override, base)
    therock = _is_therock_runtime(runtime)

    if expected_mode == "empty_base" and therock:
        assert result.returncode != 0
        assert not result.stdout
        return

    assert result.returncode == 0, result.stderr
    targets, flags = result.stdout.split("\n", 1)
    if expected_mode == "override":
        assert targets == override
    elif expected_mode == "inherit_or_default":
        if therock:
            assert targets == base
        else:
            assert targets
    else:
        assert targets

    expected_flags = (
        " ".join(f"--offload-arch={arch}" for arch in targets.split(";"))
        if therock and prefix == "LC"
        else ""
    )
    assert flags.strip() == expected_flags


@pytest.mark.parametrize("prefix", ["LC", "VL"])
def test_build_stages_respect_override_for_legacy_runtime(prefix):
    recipe = (ROOT / "pack/rocm/Dockerfile.vllm").read_text(encoding="utf-8")
    snippet = _extract_target_selection_snippet(recipe, prefix)
    result = _run_selection(snippet, "7.2.3", "gfx942", "gfx950")
    assert result.returncode == 0, result.stderr
    targets, flags = result.stdout.split("\n", 1)
    assert targets == "gfx942"
    hipcc_gated = "ROCM_VERSION" in snippet.split("export PYTORCH_ROCM_ARCH", 1)[-1]
    if prefix == "LC" and not hipcc_gated:
        assert flags.strip() == "--offload-arch=gfx942"
    else:
        assert flags.strip() == ""


def _extract_run_heredoc(dockerfile_path: Path, anchor: str) -> str:
    text = dockerfile_path.read_text(encoding="utf-8")
    return text.split(anchor, 1)[1].split("<<EOF\n", 1)[1].split("\nEOF", 1)[0]


def _rewrite_sandbox_paths(script: str, sandbox: Path) -> str:
    replacements = {
        "/omni/workspace": (sandbox / "omni_workspace").as_posix(),
        "/lmcache/workspace": (sandbox / "lmcache_workspace").as_posix(),
        "/var/tmp": (sandbox / "vartmp").as_posix(),  # noqa: S108
        "/tmp": (sandbox / "tmp").as_posix(),  # noqa: S108
    }
    for path in replacements.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    pattern = re.compile(
        "|".join(re.escape(key) for key in sorted(replacements, key=len, reverse=True)),
    )
    return pattern.sub(lambda match: replacements[match.group(0)], script)


def _make_fake_uv(bin_dir: Path) -> Path:
    uv_bin = bin_dir / "uv"
    uv_bin.write_text(
        f"""#!{sys.executable}
import json
import os
import sys
from pathlib import Path

state_file = Path(os.environ["FAKE_UV_STATE"])
state = json.loads(state_file.read_text(encoding="utf-8"))
args = sys.argv[1:]
if args[:2] == ["pip", "show"]:
    for pkg in args[2:]:
        if pkg not in state:
            raise SystemExit(1)
        print(f"Name: {{pkg}}\\nVersion: {{state[pkg]}}")
    raise SystemExit(0)
if args[:2] != ["pip", "install"]:
    raise SystemExit(f"unexpected uv args: {{args}}")
rest = args[2:]
if any(Path(arg).name.startswith("vllm_omni") for arg in rest):
    state["vllm-omni"] = "0.35.0"
    otel_api = state.get("opentelemetry-api")
    if otel_api is not None and tuple(int(p) for p in otel_api.split(".")) < (1, 45, 1):
        state["opentelemetry-api"] = "1.46.2"
elif any(Path(arg).name.startswith("lmcache") for arg in rest):
    state["lmcache"] = "0.5.7.post1"
    state["opentelemetry-api"] = "1.40.0"
    state["opentelemetry-sdk"] = "1.40.0"
state_file.write_text(json.dumps(state), encoding="utf-8")
raise SystemExit(0)
""",
        encoding="utf-8",
    )
    uv_bin.chmod(0o755)
    return uv_bin


def _make_fake_python(bin_dir: Path, *, skip_check_lmcache: bool = False) -> Path:
    py_bin = bin_dir / "python"
    skip_clause = (
        'if sys.argv[1:] and sys.argv[1].endswith("check_lmcache.py"): raise SystemExit(0)\n'
        if skip_check_lmcache
        else ""
    )
    py_bin.write_text(
        f"""#!{sys.executable}
import os
import sys

{skip_clause}os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])
""",
        encoding="utf-8",
    )
    py_bin.chmod(0o755)
    return py_bin


def _install_fake_otel(
    site_dir: Path,
    *,
    api_version: str = "1.40.0",
    sdk_version: str = "1.40.0",
    broken_metrics: bool = False,
    broken_trace: bool = False,
    with_prometheus: bool = True,
    with_lmcache: bool = True,
) -> None:
    for stale in (
        site_dir / "opentelemetry",
        site_dir / "lmcache",
        *site_dir.glob("opentelemetry_*.dist-info"),
    ):
        if stale.exists():
            shutil.rmtree(stale)

    for dist, ver in (
        ("opentelemetry-api", api_version),
        ("opentelemetry-sdk", sdk_version),
    ):
        dist_dir = site_dir / f"{dist.replace('-', '_')}-{ver}.dist-info"
        dist_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {dist}\nVersion: {ver}\n",
            encoding="utf-8",
        )

    otel = site_dir / "opentelemetry"
    for pkg in (
        otel,
        otel / "trace",
        otel / "sdk",
        otel / "sdk" / "metrics",
        otel / "sdk" / "trace",
        otel / "exporter",
        otel / "exporter" / "otlp",
        otel / "exporter" / "otlp" / "proto",
        otel / "exporter" / "otlp" / "proto" / "grpc",
        otel / "exporter" / "otlp" / "proto" / "http",
    ):
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")

    (otel / "trace" / "__init__.py").write_text(
        "class SpanKind:\n    SERVER = 'SERVER'\n",
        encoding="utf-8",
    )
    (otel / "sdk" / "metrics" / "__init__.py").write_text(
        "raise ImportError(\"cannot import name '_MetricsHistogramAdvisory' from "
        "'opentelemetry.metrics._internal.instrument'\")\n"
        if broken_metrics
        else "class MeterProvider:\n    pass\n",
        encoding="utf-8",
    )
    (otel / "sdk" / "trace" / "__init__.py").write_text(
        "raise ImportError(\"cannot import name '_ExtendedAttributes' from "
        "'opentelemetry.util.types'\")\n"
        if broken_trace
        else "class TracerProvider:\n    pass\n",
        encoding="utf-8",
    )
    for proto in ("grpc", "http"):
        (otel / "exporter" / "otlp" / "proto" / proto / "trace_exporter.py").write_text(
            "class OTLPSpanExporter:\n    pass\n",
            encoding="utf-8",
        )
    if with_prometheus:
        prom = otel / "exporter" / "prometheus"
        prom.mkdir(parents=True, exist_ok=True)
        (prom / "__init__.py").write_text(
            "class PrometheusMetricReader:\n    pass\n",
            encoding="utf-8",
        )
    if with_lmcache:
        lmcache_dir = site_dir / "lmcache"
        lmcache_dir.mkdir(parents=True, exist_ok=True)
        (lmcache_dir / "__init__.py").write_text("", encoding="utf-8")


def test_install_omni_and_lmcache_order_keeps_opentelemetry_aligned(tmp_path):
    """Run ROCm vllm's Omni and LMCache install heredocs in Dockerfile order."""
    dockerfile_path = ROOT / "pack/rocm/Dockerfile.vllm"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    _make_fake_uv(bin_dir)
    _make_fake_python(bin_dir, skip_check_lmcache=True)

    state_file = tmp_path / "uv_state.json"
    state_file.write_text(
        json.dumps(
            {
                "opentelemetry-api": "1.45.2",
                "opentelemetry-sdk": "1.45.2",
            },
        ),
        encoding="utf-8",
    )

    text = dockerfile_path.read_text(encoding="utf-8")
    vllm_stage = text.split("FROM vllm-build AS vllm\n", 1)[1]
    ordered_anchors = sorted(
        ("## Install Omni", "## Install LMCache"),
        key=lambda anchor: vllm_stage.index(anchor),
    )

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "TARGETARCH": "amd64",
        "FAKE_UV_STATE": str(state_file),
    }
    for anchor in ordered_anchors:
        script = _rewrite_sandbox_paths(
            _extract_run_heredoc(dockerfile_path, anchor),
            tmp_path,
        )
        (tmp_path / "omni_workspace" / "vllm_omni-0.35.0-py3-none-any.whl").write_text(
            "wheel",
            encoding="utf-8",
        )
        (
            tmp_path / "lmcache_workspace" / "lmcache-0.5.7.post1-py3-none-any.whl"
        ).write_text(
            "wheel",
            encoding="utf-8",
        )
        res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{anchor} failed: {res.stdout}\n{res.stderr}"

    final_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert (
        final_state["opentelemetry-api"] == final_state["opentelemetry-sdk"] == "1.40.0"
    ), f"ROCm vLLM left OpenTelemetry mismatched after {ordered_anchors}: {final_state}"


def test_dependencies_stage_enforces_opentelemetry_gate(tmp_path):
    dockerfile_path = ROOT / "pack/rocm/Dockerfile.vllm"
    bin_dir = tmp_path / "bin"
    site_dir = tmp_path / "site"
    bin_dir.mkdir(parents=True, exist_ok=True)
    site_dir.mkdir(parents=True, exist_ok=True)
    _make_fake_uv(bin_dir)
    _make_fake_python(bin_dir)

    state_file = tmp_path / "uv_state.json"
    state_file.write_text(json.dumps({}), encoding="utf-8")
    script = _rewrite_sandbox_paths(
        _extract_run_heredoc(dockerfile_path, "## Dependencies"),
        tmp_path,
    )
    base_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PYTHONPATH": str(site_dir),
        "FAKE_UV_STATE": str(state_file),
    }

    _install_fake_otel(site_dir, api_version="1.46.2", sdk_version="1.40.0")
    mismatch_res = subprocess.run(  # noqa: S603
        ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert mismatch_res.returncode != 0
    assert "opentelemetry version mismatch" in mismatch_res.stderr

    _install_fake_otel(site_dir, broken_metrics=True)
    metrics_res = subprocess.run(  # noqa: S603
        ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert metrics_res.returncode != 0
    assert "_MetricsHistogramAdvisory" in metrics_res.stderr

    _install_fake_otel(site_dir, broken_trace=True)
    trace_res = subprocess.run(  # noqa: S603
        ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert trace_res.returncode != 0
    assert "_ExtendedAttributes" in trace_res.stderr

    _install_fake_otel(site_dir, with_prometheus=False, with_lmcache=True)
    prom_res = subprocess.run(  # noqa: S603
        ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert prom_res.returncode != 0
    assert "prometheus" in prom_res.stderr

    _install_fake_otel(site_dir, with_prometheus=True, with_lmcache=True)
    ok_res = subprocess.run(  # noqa: S603
        ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_res.returncode == 0, ok_res.stdout + ok_res.stderr
