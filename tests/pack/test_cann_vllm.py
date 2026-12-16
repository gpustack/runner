"""Execute the active CANN vLLM recipes' embedded build logic offline.

Each test extracts one heredoc script from a recipe and runs it against
self-contained fakes, asserting only the script's observable behavior.
The recipes are the test subject; repository documents never are.
"""

from __future__ import annotations

import json
import os
import re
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
