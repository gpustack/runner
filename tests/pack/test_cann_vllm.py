"""Execute the active CANN vLLM recipes' embedded build logic offline.

Each test extracts one heredoc script from a recipe and runs it against
self-contained fakes, asserting only the script's observable behavior.
The recipes are the test subject; repository documents never are.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = REPO_ROOT / "pack"

RECIPES = (
    PACK_DIR / "cann/Dockerfile.vllm.openeuler",
    PACK_DIR / "cann/Dockerfile.vllm",
)


def _extract_run_heredoc(dockerfile_path: Path, anchor: str) -> str:
    text = dockerfile_path.read_text(encoding="utf-8")
    return text.split(anchor, 1)[1].split("<<EOF\n", 1)[1].split("\nEOF", 1)[0]


def _make_fake_uv(bin_dir: Path) -> Path:
    uv_bin = bin_dir / "uv"
    uv_bin.write_text(
        f"""#!{sys.executable}
import json
import os
import sys
from pathlib import Path

state_file = Path(os.environ["FAKE_UV_STATE"])
platlib = Path(os.environ["FAKE_PLATLIB"])
gui_platlib = Path(os.environ.get("FAKE_GUI_PLATLIB", os.environ["FAKE_PLATLIB"]))
log_file = Path(os.environ["FAKE_UV_LOG"])
state = json.loads(state_file.read_text(encoding="utf-8"))
args = sys.argv[1:]
with log_file.open("a", encoding="utf-8") as fp:
    fp.write(json.dumps(args) + "\\n")

if args[:2] != ["pip", "show"] and args[:2] != ["pip", "install"] and args[:2] != ["pip", "uninstall"]:
    raise SystemExit(f"unexpected uv args: {{args}}")

cmd = args[1]
rest = args[2:]

if cmd == "show":
    found = []
    for pkg in rest:
        ver = state.get(pkg)
        if not ver:
            continue
        loc = gui_platlib if pkg in ("opencv-python", "opencv-contrib-python") else platlib
        found.append(f"Name: {{pkg}}\\nVersion: {{ver}}\\nLocation: {{loc}}")
    if not found:
        raise SystemExit(1)
    print("\\n---\\n".join(found))
    raise SystemExit(0)

if cmd == "uninstall":
    for pkg in rest:
        if pkg.startswith("-"):
            continue
        state.pop(pkg, None)
    state_file.write_text(json.dumps(state), encoding="utf-8")
    raise SystemExit(0)

if cmd == "install":
    if any(arg.endswith(".whl") for arg in rest):
        state["vllm-omni"] = "0.34.0"
        # Mirror vllm-omni requirements/common.txt: opentelemetry-api>=1.45.1
        # without constraining opentelemetry-sdk.
        otel_api = state.get("opentelemetry-api")
        if otel_api is not None and tuple(int(p) for p in otel_api.split(".")) < (1, 45, 1):
            state["opentelemetry-api"] = "1.46.2"
        if os.environ.get("FAKE_OMNI_PULLS_GUI_OPENCV", "1") == "1":
            state["opencv-python"] = "4.11.0.86"
            cv2_dir = gui_platlib / "cv2"
            cv2_dir.mkdir(parents=True, exist_ok=True)
            (cv2_dir / "variant.txt").write_text("gui", encoding="utf-8")
            libs_dir = gui_platlib / "opencv_python.libs"
            libs_dir.mkdir(parents=True, exist_ok=True)
            (libs_dir / "libQt5Gui.so").write_text("qt5", encoding="utf-8")
            contrib_libs_dir = gui_platlib / "opencv_contrib_python.libs"
            contrib_libs_dir.mkdir(parents=True, exist_ok=True)
            (contrib_libs_dir / "libQt5Gui.so").write_text("qt5", encoding="utf-8")
    elif rest and Path(rest[-1]).is_dir() and "lmcache-ascend" in Path(rest[-1]).name:
        state["lmcache-ascend"] = "0.5.9"
    else:
        for arg in rest:
            if arg.startswith("opencv-python-headless=="):
                ver = arg.split("==", 1)[1]
                state["opencv-python-headless"] = ver
                cv2_dir = platlib / "cv2"
                cv2_dir.mkdir(parents=True, exist_ok=True)
                (cv2_dir / "variant.txt").write_text(f"headless:{{ver}}", encoding="utf-8")
    state_file.write_text(json.dumps(state), encoding="utf-8")
    raise SystemExit(0)
""",
        encoding="utf-8",
    )
    uv_bin.chmod(0o755)
    return uv_bin


def _make_fake_python3(bin_dir: Path) -> Path:
    py_bin = bin_dir / "python3"
    py_bin.write_text(
        f"""#!{sys.executable}
import os
import sys

os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])
""",
        encoding="utf-8",
    )
    py_bin.chmod(0o755)
    return py_bin


def _rewrite_sandbox_paths(script: str, sandbox: Path) -> str:
    fake_omni = sandbox / "omni_workspace"
    fake_tmp = sandbox / "tmp"
    fake_vartmp = sandbox / "vartmp"
    fake_omni.mkdir(parents=True, exist_ok=True)
    fake_tmp.mkdir(parents=True, exist_ok=True)
    fake_vartmp.mkdir(parents=True, exist_ok=True)
    replacements = {
        "/omni/workspace": fake_omni.as_posix(),
        "/var/tmp": fake_vartmp.as_posix(),  # noqa: S108
        "/tmp": fake_tmp.as_posix(),  # noqa: S108
    }
    pattern = re.compile(
        "|".join(re.escape(key) for key in sorted(replacements, key=len, reverse=True)),
    )
    return pattern.sub(lambda match: replacements[match.group(0)], script)


def _make_fake_pip(bin_dir: Path) -> Path:
    pip_bin = bin_dir / "pip"
    pip_bin.write_text(
        f"""#!{sys.executable}
import json
import os
import sys
from pathlib import Path

log_file = Path(os.environ["FAKE_PIP_LOG"])
env_file = Path(os.environ["FAKE_PIP_ENV"])
args = sys.argv[1:]
with log_file.open("a", encoding="utf-8") as fp:
    fp.write(json.dumps(args) + "\\n")
env_file.write_text(json.dumps(dict(os.environ), sort_keys=True), encoding="utf-8")
state_path = os.environ.get("FAKE_UV_STATE")
if state_path and any(arg.startswith("lmcache==") for arg in args):
    state_file = Path(state_path)
    state = json.loads(state_file.read_text(encoding="utf-8"))
    state["lmcache"] = next(arg.split("==", 1)[1] for arg in args if arg.startswith("lmcache=="))
    # Mirror lmcache==0.5.9 requirements/common.txt downgrading the OpenTelemetry family together.
    state["opentelemetry-api"] = "1.40.0"
    state["opentelemetry-sdk"] = "1.40.0"
    state_file.write_text(json.dumps(state), encoding="utf-8")
raise SystemExit(0)
""",
        encoding="utf-8",
    )
    pip_bin.chmod(0o755)
    return pip_bin


def _make_fake_git(bin_dir: Path) -> Path:
    git_bin = bin_dir / "git"
    git_bin.write_text(
        f"""#!{sys.executable}
import json
import os
import sys
from pathlib import Path

log_file = Path(os.environ["FAKE_GIT_LOG"])
args = sys.argv[1:]
with log_file.open("a", encoding="utf-8") as fp:
    fp.write(json.dumps(args) + "\\n")
if "clone" not in args or "-C" not in args:
    raise SystemExit(f"unexpected git args: {{args}}")
base = Path(args[args.index("-C") + 1])
target = base / args[-1]
target.mkdir(parents=True, exist_ok=True)
(target / "pyproject.toml").write_text(
    '[project]\\nname = "lmcache-ascend"\\n', encoding="utf-8"
)
raise SystemExit(0)
""",
        encoding="utf-8",
    )
    git_bin.chmod(0o755)
    return git_bin


def _make_fake_lmcache_uv(bin_dir: Path) -> Path:
    uv_bin = bin_dir / "uv"
    uv_bin.write_text(
        f"""#!{sys.executable}
import json
import os
import sys
from pathlib import Path

log_file = Path(os.environ["FAKE_UV_LOG"])
args = sys.argv[1:]
with log_file.open("a", encoding="utf-8") as fp:
    fp.write(json.dumps(args) + "\\n")
if args[:2] != ["pip", "install"] or "--no-build-isolation" not in args:
    raise SystemExit(f"unexpected uv args: {{args}}")
target = Path(args[-1])
if not target.is_dir():
    print(f"lmcache-ascend path does not exist: {{target}}", file=sys.stderr)
    raise SystemExit(1)
raise SystemExit(0)
""",
        encoding="utf-8",
    )
    uv_bin.chmod(0o755)
    return uv_bin


def _make_fake_uname(bin_dir: Path) -> Path:
    uname_bin = bin_dir / "uname"
    uname_bin.write_text(
        f"""#!{sys.executable}
import platform
import sys

if "-i" in sys.argv[1:]:
    print("x86_64")
else:
    print(platform.machine())
""",
        encoding="utf-8",
    )
    uname_bin.chmod(0o755)
    return uname_bin


def _rewrite_lmcache_sandbox_paths(script: str, sandbox: Path) -> str:
    fake_ascend = sandbox / "Ascend"
    fake_tmp = sandbox / "tmp"
    fake_vartmp = sandbox / "vartmp"
    (fake_ascend / "ascend-toolkit").mkdir(parents=True, exist_ok=True)
    (fake_ascend / "nnal" / "atb").mkdir(parents=True, exist_ok=True)
    fake_tmp.mkdir(parents=True, exist_ok=True)
    fake_vartmp.mkdir(parents=True, exist_ok=True)
    for set_env in (
        fake_ascend / "ascend-toolkit" / "set_env.sh",
        fake_ascend / "nnal" / "atb" / "set_env.sh",
    ):
        set_env.write_text(
            "# no-op CANN set_env.sh for offline LMCache tests\n",
            encoding="utf-8",
        )
    replacements = {
        "/usr/local/Ascend": fake_ascend.as_posix(),
        "/var/tmp": fake_vartmp.as_posix(),  # noqa: S108
        "/tmp": fake_tmp.as_posix(),  # noqa: S108
    }
    pattern = re.compile(
        "|".join(re.escape(key) for key in sorted(replacements, key=len, reverse=True)),
    )
    return pattern.sub(lambda match: replacements[match.group(0)], script)


def _read_jsonl(path: Path) -> list:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _run_lmcache_stage(
    dockerfile_path: Path,
    case_dir: Path,
    cann_archs: str,
    lmcache_version: str,
    ascend_version: str,
):
    bin_dir = case_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    _make_fake_pip(bin_dir)
    _make_fake_git(bin_dir)
    _make_fake_lmcache_uv(bin_dir)
    _make_fake_uname(bin_dir)
    pip_log = case_dir / "pip_log.jsonl"
    pip_env_file = case_dir / "pip_env.json"
    git_log = case_dir / "git_log.jsonl"
    uv_log = case_dir / "uv_log.jsonl"
    script = _rewrite_lmcache_sandbox_paths(
        _extract_run_heredoc(dockerfile_path, "## Install LMCache"),
        case_dir,
    )
    res = subprocess.run(  # noqa: S603
        ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "CANN_HOME": (case_dir / "Ascend").as_posix(),
            "CANN_ARCHS": cann_archs,
            "VLLM_LMCACHE_VERSION": lmcache_version,
            "VLLM_LMCACHE_ASCEND_VERSION": ascend_version,
            "CMAKE_MAX_JOBS": "8",
            "FAKE_PIP_LOG": str(pip_log),
            "FAKE_PIP_ENV": str(pip_env_file),
            "FAKE_GIT_LOG": str(git_log),
            "FAKE_UV_LOG": str(uv_log),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    logs = {
        "pip_log": pip_log,
        "pip_env": pip_env_file,
        "git_log": git_log,
        "uv_log": uv_log,
    }
    return res, logs


def test_install_omni_fails_closed_when_commit_set_but_wheel_missing(tmp_path):
    # Only the openEuler recipe guards a set commit with a missing wheel explicitly;
    # the Debian recipe fails through the package manager instead.
    for dockerfile_path in (PACK_DIR / "cann/Dockerfile.vllm.openeuler",):
        text = dockerfile_path.read_text(encoding="utf-8")
        install_script = (
            text.split("from=vllm-build-omni", 1)[1]
            .split("<<EOF\n", 1)[1]
            .split("\nEOF", 1)[0]
        )
        fake_omni = tmp_path / dockerfile_path.parent.name
        fake_omni.mkdir(parents=True, exist_ok=True)
        rewritten = install_script.replace("/omni/workspace", fake_omni.as_posix())

        missing_res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", rewritten],  # noqa: S607
            env={**os.environ, "VLLM_OMNI_COMMIT": "a8576ccb", "TARGETARCH": "amd64"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert missing_res.returncode != 0
        assert "no vllm-omni wheel was built" in missing_res.stderr

        skip_res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", rewritten],  # noqa: S607
            env={**os.environ, "VLLM_OMNI_COMMIT": "", "TARGETARCH": "amd64"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert skip_res.returncode == 0
        assert "Skipping vLLM Omni installation" in skip_res.stdout


def test_install_omni_deduplicates_gui_opencv_to_base_headless(tmp_path):
    for dockerfile_path in RECIPES:
        case_dir = tmp_path / dockerfile_path.parent.parent.name / dockerfile_path.name
        bin_dir = case_dir / "bin"
        platlib = case_dir / "base-dist-packages"
        gui_platlib = case_dir / "local-site-packages"
        bin_dir.mkdir(parents=True, exist_ok=True)
        platlib.mkdir(parents=True, exist_ok=True)
        gui_platlib.mkdir(parents=True, exist_ok=True)
        _make_fake_uv(bin_dir)
        _make_fake_python3(bin_dir)

        state_file = case_dir / "uv_state.json"
        log_file = case_dir / "uv_log.jsonl"
        state_file.write_text(
            json.dumps({"opencv-python-headless": "4.13.0.92"}),
            encoding="utf-8",
        )
        (platlib / "cv2").mkdir(parents=True, exist_ok=True)
        (platlib / "cv2" / "stale.txt").write_text("stale", encoding="utf-8")

        script = _rewrite_sandbox_paths(
            _extract_run_heredoc(dockerfile_path, "from=vllm-build-omni"),
            case_dir,
        )
        (case_dir / "omni_workspace" / "vllm_omni-0.34.0-py3-none-any.whl").write_text(
            "wheel",
            encoding="utf-8",
        )

        res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
            env={
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "VLLM_OMNI_COMMIT": "06a28821",
                "TARGETARCH": "arm64",
                "FAKE_UV_STATE": str(state_file),
                "FAKE_UV_LOG": str(log_file),
                "FAKE_PLATLIB": str(platlib),
                "FAKE_GUI_PLATLIB": str(gui_platlib),
                "FAKE_OMNI_PULLS_GUI_OPENCV": "1",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stdout + res.stderr

        final_state = json.loads(state_file.read_text(encoding="utf-8"))
        assert "opencv-python" not in final_state, (
            f"{dockerfile_path} left GUI opencv-python installed"
        )
        assert final_state.get("opencv-python-headless") == "4.13.0.92"
        assert not (platlib / "cv2" / "stale.txt").exists()
        assert not (gui_platlib / "cv2").exists()
        assert not (gui_platlib / "opencv_python.libs").exists()
        assert not (gui_platlib / "opencv_contrib_python.libs").exists()
        assert (platlib / "cv2" / "variant.txt").read_text(
            encoding="utf-8",
        ) == "headless:4.13.0.92"

        uv_calls = [
            json.loads(line)
            for line in log_file.read_text(encoding="utf-8").splitlines()
        ]
        assert [
            "pip",
            "install",
            "--no-deps",
            "opencv-python-headless==4.13.0.92",
        ] in uv_calls


def test_install_omni_opencv_dedup_edge_cases(tmp_path):
    for dockerfile_path in RECIPES:
        # Edge case 1: GUI opencv-python pulled but base opencv-python-headless missing -> fail closed.
        missing_dir = (
            tmp_path
            / "missing"
            / dockerfile_path.parent.parent.name
            / dockerfile_path.name
        )
        bin_dir = missing_dir / "bin"
        platlib = missing_dir / "platlib"
        bin_dir.mkdir(parents=True, exist_ok=True)
        platlib.mkdir(parents=True, exist_ok=True)
        _make_fake_uv(bin_dir)
        _make_fake_python3(bin_dir)

        state_file = missing_dir / "uv_state.json"
        log_file = missing_dir / "uv_log.jsonl"
        state_file.write_text(json.dumps({}), encoding="utf-8")

        script = _rewrite_sandbox_paths(
            _extract_run_heredoc(dockerfile_path, "from=vllm-build-omni"),
            missing_dir,
        )
        (
            missing_dir / "omni_workspace" / "vllm_omni-0.34.0-py3-none-any.whl"
        ).write_text(
            "wheel",
            encoding="utf-8",
        )
        missing_res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
            env={
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "VLLM_OMNI_COMMIT": "06a28821",
                "TARGETARCH": "arm64",
                "FAKE_UV_STATE": str(state_file),
                "FAKE_UV_LOG": str(log_file),
                "FAKE_PLATLIB": str(platlib),
                "FAKE_OMNI_PULLS_GUI_OPENCV": "1",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert missing_res.returncode != 0, (
            f"{dockerfile_path} must fail closed when base opencv-python-headless is absent"
        )
        assert "opencv-python-headless not found in base image" in missing_res.stderr

        # Edge case 2: vllm-omni does not pull GUI opencv-python -> no-op (no uninstall/reinstall).
        noop_dir = (
            tmp_path
            / "noop"
            / dockerfile_path.parent.parent.name
            / dockerfile_path.name
        )
        noop_bin = noop_dir / "bin"
        noop_platlib = noop_dir / "platlib"
        noop_bin.mkdir(parents=True, exist_ok=True)
        noop_platlib.mkdir(parents=True, exist_ok=True)
        _make_fake_uv(noop_bin)
        _make_fake_python3(noop_bin)
        noop_state = noop_dir / "uv_state.json"
        noop_log = noop_dir / "uv_log.jsonl"
        noop_state.write_text(
            json.dumps({"opencv-python-headless": "4.13.0.92"}),
            encoding="utf-8",
        )
        (noop_platlib / "cv2").mkdir(parents=True, exist_ok=True)
        (noop_platlib / "cv2" / "variant.txt").write_text(
            "base-headless",
            encoding="utf-8",
        )
        noop_script = _rewrite_sandbox_paths(
            _extract_run_heredoc(dockerfile_path, "from=vllm-build-omni"),
            noop_dir,
        )
        (noop_dir / "omni_workspace" / "vllm_omni-0.34.0-py3-none-any.whl").write_text(
            "wheel",
            encoding="utf-8",
        )
        noop_res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", noop_script],  # noqa: S607
            env={
                **os.environ,
                "PATH": f"{noop_bin}:{os.environ['PATH']}",
                "VLLM_OMNI_COMMIT": "06a28821",
                "TARGETARCH": "arm64",
                "FAKE_UV_STATE": str(noop_state),
                "FAKE_UV_LOG": str(noop_log),
                "FAKE_PLATLIB": str(noop_platlib),
                "FAKE_OMNI_PULLS_GUI_OPENCV": "0",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert noop_res.returncode == 0, noop_res.stdout + noop_res.stderr
        assert (noop_platlib / "cv2" / "variant.txt").read_text(
            encoding="utf-8",
        ) == "base-headless"
        noop_calls = [
            json.loads(line)
            for line in noop_log.read_text(encoding="utf-8").splitlines()
        ]
        assert not any(call[:2] == ["pip", "uninstall"] for call in noop_calls)


def _install_fake_otel(
    site_dir: Path,
    *,
    api_version: str = "1.40.0",
    sdk_version: str = "1.40.0",
    broken_metrics: bool = False,
    broken_trace: bool = False,
    with_prometheus: bool = True,
    with_lmcache: bool = False,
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
    metrics_body = (
        "raise ImportError(\"cannot import name '_MetricsHistogramAdvisory' from "
        "'opentelemetry.metrics._internal.instrument'\")\n"
        if broken_metrics
        else "class MeterProvider:\n    pass\n"
    )
    (otel / "sdk" / "metrics" / "__init__.py").write_text(
        metrics_body,
        encoding="utf-8",
    )
    trace_body = (
        "raise ImportError(\"cannot import name '_ExtendedAttributes' from "
        "'opentelemetry.util.types'\")\n"
        if broken_trace
        else "class TracerProvider:\n    pass\n"
    )
    (otel / "sdk" / "trace" / "__init__.py").write_text(
        trace_body,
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


def test_dependencies_stage_enforces_headless_opencv_and_spawn_gate(tmp_path):
    for dockerfile_path in RECIPES:
        case_dir = tmp_path / dockerfile_path.parent.parent.name / dockerfile_path.name
        bin_dir = case_dir / "bin"
        site_dir = case_dir / "site"
        cv2_dir = site_dir / "cv2"
        (cv2_dir / "typing").mkdir(parents=True, exist_ok=True)
        (cv2_dir / "typing" / "__init__.py").write_text(
            "from typing import Any\n",
            encoding="utf-8",
        )
        _install_fake_otel(site_dir)
        bin_dir.mkdir(parents=True, exist_ok=True)
        _make_fake_uv(bin_dir)
        _make_fake_python3(bin_dir)

        script = _rewrite_sandbox_paths(
            _extract_run_heredoc(dockerfile_path, "## Dependencies"),
            case_dir,
        )
        state_file = case_dir / "uv_state.json"
        log_file = case_dir / "uv_log.jsonl"

        base_env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PYTHONPATH": str(site_dir),
            "FAKE_UV_STATE": str(state_file),
            "FAKE_UV_LOG": str(log_file),
            "FAKE_PLATLIB": str(site_dir),
        }

        # Negative 1: GUI opencv-python still present must fail.
        state_file.write_text(
            json.dumps(
                {
                    "opencv-python": "4.11.0.86",
                    "opencv-python-headless": "4.13.0.92",
                },
            ),
            encoding="utf-8",
        )
        (cv2_dir / "__init__.py").write_text("OK = True\n", encoding="utf-8")
        gui_res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert gui_res.returncode != 0, (
            f"{dockerfile_path} must reject GUI opencv-python in ## Dependencies"
        )
        assert "GUI OpenCV distribution detected" in gui_res.stderr

        # Negative 2: Broken cv2 raising ImportError (e.g. missing libGL.so.1) must fail.
        state_file.write_text(
            json.dumps({"opencv-python-headless": "4.13.0.92"}),
            encoding="utf-8",
        )
        (cv2_dir / "__init__.py").write_text(
            "import os, sys\n"
            "sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))\n"
            "raise ImportError('libGL.so.1: cannot open shared object file')\n",
            encoding="utf-8",
        )
        broken_res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert broken_res.returncode != 0, (
            f"{dockerfile_path} must fail when import cv2 raises ImportError"
        )
        assert "libGL.so.1" in broken_res.stderr

        # Negative 3: cv2 leaking site-packages/cv2 into sys.path must fail.
        (cv2_dir / "__init__.py").write_text(
            "import os, sys\n"
            "sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))\n",
            encoding="utf-8",
        )
        leak_res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert leak_res.returncode != 0, (
            f"{dockerfile_path} must fail when cv2 leaks into sys.path"
        )
        assert "cv2 leaked into sys.path" in leak_res.stderr

        # Positive: clean headless cv2 passes import, sys.path check, and spawn child.
        (cv2_dir / "__init__.py").write_text("OK = True\n", encoding="utf-8")
        ok_res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_res.returncode == 0, ok_res.stdout + ok_res.stderr


def test_openeuler_prepare_python_shadows_system_python_behind_py3_dir(tmp_path):
    """openEuler Prepare Python must create ${py3_dir}/python even when a system python exists."""
    text = (PACK_DIR / "cann/Dockerfile.vllm.openeuler").read_text(encoding="utf-8")
    prepare_script = (
        text.split("## Prepare Python\n", 1)[1]
        .split("<<EOF\n", 1)[1]
        .split("\nEOF", 1)[0]
    )
    py312_bin = tmp_path / "py312" / "bin"
    sys_bin = tmp_path / "sys" / "bin"
    py312_bin.mkdir(parents=True)
    sys_bin.mkdir(parents=True)

    py312_exec = py312_bin / "python3"
    py312_exec.write_text(
        '#!/usr/bin/env bash\nprintf \'["/usr/local/python3.12", "/p", "/p"]\\n\'\n',
        encoding="utf-8",
    )
    py312_exec.chmod(0o755)

    # Decoy system python on a later PATH entry representing openEuler /usr/bin/python (3.11).
    sys_python = sys_bin / "python"
    sys_python.write_text(
        '#!/usr/bin/env bash\nprintf \'["/usr", "/s", "/s"]\\n\'\n',
        encoding="utf-8",
    )
    sys_python.chmod(0o755)

    result = subprocess.run(  # noqa: S603
        ["bash", "-eo", "pipefail", "-c", prepare_script],  # noqa: S607
        env={"PATH": f"{py312_bin}:{sys_bin}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    created = py312_bin / "python"
    assert created.is_symlink()
    assert created.readlink() == Path("python3")


def test_install_lmcache_skips_unsupported_archs(tmp_path):
    for dockerfile_path in RECIPES:
        for arch in ("310p", "950"):
            case_dir = tmp_path / dockerfile_path.name / arch
            res, logs = _run_lmcache_stage(
                dockerfile_path,
                case_dir,
                arch,
                "0.5.9",
                "0.5.9",
            )
            assert res.returncode == 0, res.stdout + res.stderr
            assert f"Skipping LMCache installation for {arch}" in res.stdout
            assert not logs["pip_log"].exists()
            assert not logs["git_log"].exists()
            assert not logs["uv_log"].exists()


def test_install_lmcache_disabled_when_pins_unset(tmp_path):
    for dockerfile_path in RECIPES:
        case_dir = tmp_path / dockerfile_path.name / "disabled"
        res, logs = _run_lmcache_stage(dockerfile_path, case_dir, "a3", "", "")
        assert res.returncode == 0, res.stdout + res.stderr
        assert "LMCache disabled" in res.stdout
        assert not logs["pip_log"].exists()
        assert not logs["git_log"].exists()
        assert not logs["uv_log"].exists()


def test_install_lmcache_installs_pair_on_supported_archs(tmp_path):
    expected_soc = {"a3": "Ascend910_9382", "910b": "Ascend910B3"}
    for dockerfile_path in RECIPES:
        for arch, soc_version in expected_soc.items():
            case_dir = tmp_path / dockerfile_path.name / arch
            res, logs = _run_lmcache_stage(
                dockerfile_path,
                case_dir,
                arch,
                "0.5.9",
                "0.5.9",
            )
            assert res.returncode == 0, res.stdout + res.stderr
            assert _read_jsonl(logs["pip_log"]) == [["install", "lmcache==0.5.9"]]
            pip_env = json.loads(logs["pip_env"].read_text(encoding="utf-8"))
            assert pip_env["NO_CUDA_EXT"] == "1"
            assert pip_env["SOC_VERSION"] == soc_version
            git_calls = _read_jsonl(logs["git_log"])
            assert len(git_calls) == 1
            git_args = git_calls[0]
            assert git_args[:3] == [
                "-C",
                (case_dir / "tmp").as_posix(),
                "clone",
            ]
            assert git_args[git_args.index("--branch") + 1] == "v0.5.9"
            assert "--single-branch" in git_args
            assert "--recursive" in git_args
            assert "--shallow-submodules" in git_args
            assert "https://github.com/LMCache/LMCache-Ascend.git" in git_args
            assert git_args[-1] == "lmcache-ascend-0.5.9"
            uv_calls = _read_jsonl(logs["uv_log"])
            assert len(uv_calls) == 1
            assert uv_calls[0][:2] == ["pip", "install"]
            assert "--no-build-isolation" in uv_calls[0]
            assert (
                uv_calls[0][-1]
                == (case_dir / "tmp" / "lmcache-ascend-0.5.9").as_posix()
            )


def test_install_omni_and_lmcache_order_keeps_opentelemetry_aligned(tmp_path):
    """Run the vllm stage's Omni and LMCache heredocs in Dockerfile order."""
    for dockerfile_path in RECIPES:
        case_dir = tmp_path / dockerfile_path.name
        bin_dir = case_dir / "bin"
        platlib = case_dir / "platlib"
        bin_dir.mkdir(parents=True, exist_ok=True)
        platlib.mkdir(parents=True, exist_ok=True)
        _make_fake_uv(bin_dir)
        _make_fake_pip(bin_dir)
        _make_fake_git(bin_dir)
        _make_fake_uname(bin_dir)
        _make_fake_python3(bin_dir)

        state_file = case_dir / "uv_state.json"
        state_file.write_text(
            json.dumps(
                {
                    "opencv-python-headless": "5.1.0.95",
                    "opentelemetry-api": "1.45.3",
                    "opentelemetry-sdk": "1.45.3",
                },
            ),
            encoding="utf-8",
        )
        (platlib / "cv2").mkdir(parents=True, exist_ok=True)

        text = dockerfile_path.read_text(encoding="utf-8")
        vllm_stage = text.split("FROM vllm-build AS vllm\n", 1)[1]
        ordered_anchors = sorted(
            ("## Install Omni", "## Install LMCache"),
            key=lambda anchor: vllm_stage.index(anchor),
        )

        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "CANN_HOME": (case_dir / "Ascend").as_posix(),
            "CANN_ARCHS": "910b",
            "VLLM_OMNI_COMMIT": "06a28821",
            "TARGETARCH": "arm64",
            "VLLM_LMCACHE_VERSION": "0.5.9",
            "VLLM_LMCACHE_ASCEND_VERSION": "0.5.9",
            "CMAKE_MAX_JOBS": "8",
            "FAKE_UV_STATE": str(state_file),
            "FAKE_UV_LOG": str(case_dir / "uv_log.jsonl"),
            "FAKE_PLATLIB": str(platlib),
            "FAKE_OMNI_PULLS_GUI_OPENCV": "0",
            "FAKE_PIP_LOG": str(case_dir / "pip_log.jsonl"),
            "FAKE_PIP_ENV": str(case_dir / "pip_env.json"),
            "FAKE_GIT_LOG": str(case_dir / "git_log.jsonl"),
        }

        for anchor in ordered_anchors:
            raw_script = _extract_run_heredoc(dockerfile_path, anchor)
            if anchor == "## Install Omni":
                script = _rewrite_sandbox_paths(raw_script, case_dir)
                (
                    case_dir / "omni_workspace" / "vllm_omni-0.34.0-py3-none-any.whl"
                ).write_text("wheel", encoding="utf-8")
            else:
                script = _rewrite_lmcache_sandbox_paths(raw_script, case_dir)
            res = subprocess.run(  # noqa: S603
                ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, (
                f"{dockerfile_path} {anchor} failed: {res.stdout}\n{res.stderr}"
            )

        final_state = json.loads(state_file.read_text(encoding="utf-8"))
        assert (
            final_state["opentelemetry-api"]
            == final_state["opentelemetry-sdk"]
            == "1.40.0"
        ), (
            f"{dockerfile_path} left OpenTelemetry mismatched after "
            f"{ordered_anchors}: {final_state}"
        )


def test_dependencies_stage_enforces_opentelemetry_gate(tmp_path):
    for dockerfile_path in RECIPES:
        case_dir = tmp_path / dockerfile_path.name
        bin_dir = case_dir / "bin"
        site_dir = case_dir / "site"
        cv2_dir = site_dir / "cv2"
        cv2_dir.mkdir(parents=True, exist_ok=True)
        (cv2_dir / "__init__.py").write_text("OK = True\n", encoding="utf-8")
        bin_dir.mkdir(parents=True, exist_ok=True)
        _make_fake_uv(bin_dir)
        _make_fake_python3(bin_dir)

        script = _rewrite_sandbox_paths(
            _extract_run_heredoc(dockerfile_path, "## Dependencies"),
            case_dir,
        )
        state_file = case_dir / "uv_state.json"
        state_file.write_text(
            json.dumps({"opencv-python-headless": "5.1.0.95"}),
            encoding="utf-8",
        )
        base_env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PYTHONPATH": str(site_dir),
            "FAKE_UV_STATE": str(state_file),
            "FAKE_UV_LOG": str(case_dir / "uv_log.jsonl"),
            "FAKE_PLATLIB": str(site_dir),
        }

        # Negative 1: opentelemetry-api != opentelemetry-sdk must fail.
        _install_fake_otel(site_dir, api_version="1.46.2", sdk_version="1.40.0")
        mismatch_res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert mismatch_res.returncode != 0, (
            f"{dockerfile_path} must reject opentelemetry version mismatch"
        )
        assert "opentelemetry version mismatch" in mismatch_res.stderr

        # Negative 2: broken MeterProvider import must fail.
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

        # Negative 3: broken TracerProvider import must fail.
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

        # Negative 4: lmcache installed without Prometheus exporter must fail.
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

        # Positive 1: aligned stack with lmcache and Prometheus exporter passes.
        _install_fake_otel(site_dir, with_prometheus=True, with_lmcache=True)
        ok_lmcache_res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_lmcache_res.returncode == 0, (
            ok_lmcache_res.stdout + ok_lmcache_res.stderr
        )

        # Positive 2: aligned stack without lmcache passes even without Prometheus exporter.
        _install_fake_otel(
            site_dir,
            api_version="1.45.3",
            sdk_version="1.45.3",
            with_prometheus=False,
            with_lmcache=False,
        )
        ok_no_lmcache_res = subprocess.run(  # noqa: S603
            ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_no_lmcache_res.returncode == 0, (
            ok_no_lmcache_res.stdout + ok_no_lmcache_res.stderr
        )
