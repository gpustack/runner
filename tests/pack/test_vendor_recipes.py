"""Behavioral tests for thin vendor Dockerfiles and per-service matrix rules."""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from pack import collect_dependencies
from tests.pack._recipe_helpers import extract_run_heredoc

# Subprocess calls execute local repository scripts and temporary fakes only.
# ruff: noqa: S603, S607

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = REPO_ROOT / "pack"
EXPAND_MATRIX = PACK_DIR / "expand_matrix.sh"

VENDOR_RECIPES = (
    ("hggc", "vllm"),
    ("hggc", "sglang"),
    ("dtk", "vllm"),
    ("dtk", "sglang"),
    ("musa", "vllm"),
    ("musa", "sglang"),
)
PASSTHROUGH_RECIPES = (
    ("hggc", "sglang"),
    ("dtk", "sglang"),
    ("musa", "vllm"),
    ("musa", "sglang"),
)
TINI_SHA256 = {
    "amd64": "c5b0666b4cb676901f90dfcb37106783c5fe2077b04590973b885950611b30ee",
    "arm64": "eae1d3aa50c48fb23b8cbdf4e369d0910dfc538566bfd09df89a774aa84a48b9",
}
ARG_LINE_RE = re.compile(r"^ARG\s+([A-Z][A-Z0-9_]*)=(.*)$")
FORBIDDEN_TOOLS = ("apt-get", "gcc", "g++", "cmake", "uv", "tree")


def _recipe_path(backend: str, service: str) -> Path:
    return PACK_DIR / backend / f"Dockerfile.{service}"


def _pre_from_args(dockerfile: Path) -> dict[str, str]:
    defaults: dict[str, str] = {}
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("FROM "):
            break
        match = ARG_LINE_RE.match(stripped)
        if match:
            defaults[match.group(1)] = match.group(2).strip().strip('"')
    return defaults


def _extract_final_stage_heredocs(dockerfile: Path) -> list[str]:
    text = dockerfile.read_text(encoding="utf-8")
    from_positions = [m.start() for m in re.finditer(r"(?m)^FROM\s+", text)]
    assert from_positions, f"no FROM stage found in {dockerfile}"
    final_stage = text[from_positions[-1] :]
    return re.findall(r"<<EOF\n(.*?)\nEOF", final_stage, flags=re.DOTALL)


def _write_executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _install_forbidden_tool_traps(
    bin_dir: Path,
    extra: tuple[str, ...] = (),
) -> None:
    for tool in (*FORBIDDEN_TOOLS, *extra):
        _write_executable(
            bin_dir / tool,
            f"#!/bin/sh\necho 'FORBIDDEN_TOOL:{tool}' >&2\nexit 99\n",
        )


def _make_minimal_posix_bin(tmp_path: Path, *, include_python3: bool = True) -> Path:
    bin_dir = tmp_path / "minbin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for cmd in ("dirname", "ln", "rm", "chmod", "cat", "sleep"):
        for candidate in ("/usr/bin", "/bin"):
            src = Path(candidate) / cmd
            if src.exists():
                (bin_dir / cmd).symlink_to(src)
                break
    if include_python3:
        _write_executable(
            bin_dir / "python3",
            f'#!/bin/sh\nexec "{sys.executable}" "$@"\n',
        )
    return bin_dir


def _expand(tmp_path: Path, backend: str, service: str) -> dict:
    output = tmp_path / f"output-{backend}-{service}"
    result = subprocess.run(
        ["bash", str(EXPAND_MATRIX)],
        env={
            **os.environ,
            "INPUT_WORKSPACE": str(PACK_DIR),
            "INPUT_TEMPDIR": str(tmp_path),
            "INPUT_TARGET": service,
            "INPUT_BACKEND": backend,
            "INPUT_POST_OPERATION": "",
            "INPUT_ARGS": "",
            "INPUT_TAG": "",
            "INPUT_FOR_RELEASE": "true",
            "INPUT_RUNNER_PROFILE": "normal",
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return {
        key: json.loads(val)
        for key, val in (
            line.split("=", 1)
            for line in output.read_text(encoding="utf-8").splitlines()
        )
    }


def _reconstruct_patch_sides(patch_path: Path) -> tuple[str, str, str]:
    """Return (rel_target_path, pre_image, post_image) from a single-file unified diff."""
    text = patch_path.read_text(encoding="utf-8")
    rel_path = ""
    pre_lines: list[str] = []
    post_lines: list[str] = []
    in_hunk = False
    for line in text.splitlines():
        if line.startswith("+++ "):
            raw = line[4:].split("\t", 1)[0].strip()
            rel_path = raw.removeprefix("b/")
            continue
        if line.startswith(("--- ", "diff --git ")):
            continue
        if line.startswith("@@"):
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("+"):
            post_lines.append(line[1:])
        elif line.startswith("-"):
            pre_lines.append(line[1:])
        elif line.startswith(" "):
            pre_lines.append(line[1:])
            post_lines.append(line[1:])
        elif line == "":
            pre_lines.append("")
            post_lines.append("")
    assert rel_path, f"could not parse target path from {patch_path}"
    return rel_path, "\n".join(pre_lines) + "\n", "\n".join(post_lines) + "\n"


def _install_fake_pip_module(
    fake_pkg_root: Path,
    state_file: Path,
    log_file: Path,
) -> None:
    """Install a self-contained fake `pip` package importable via `python3 -m pip`."""
    pip_dir = fake_pkg_root / "pip"
    pip_dir.mkdir(parents=True, exist_ok=True)
    (pip_dir / "__init__.py").write_text("", encoding="utf-8")
    (pip_dir / "__main__.py").write_text(
        """from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

STATE_FILE = Path(os.environ["FAKE_PIP_STATE"])
LOG_FILE = Path(os.environ["FAKE_PIP_LOG"])


def _norm(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _load() -> dict:
    return json.loads(STATE_FILE.read_text(encoding="utf-8"))


def _save(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state), encoding="utf-8")


def _record(argv: list[str]) -> None:
    entries = json.loads(LOG_FILE.read_text(encoding="utf-8")) if LOG_FILE.exists() else []
    entries.append(argv)
    LOG_FILE.write_text(json.dumps(entries), encoding="utf-8")


def main() -> int:
    argv = sys.argv[1:]
    _record(argv)
    if not argv:
        return 2
    cmd = argv[0]
    state = _load()
    site_dir = Path(state["site_packages"])
    packages: dict[str, dict] = state["packages"]

    if cmd == "show":
        targets = [a for a in argv[1:] if not a.startswith("-")]
        found_blocks = []
        for raw_name in targets:
            key = _norm(raw_name)
            info = packages.get(key)
            if info is not None:
                found_blocks.append(
                    f"Name: {info['name']}\\nVersion: {info['version']}\\nLocation: {info['location']}"
                )
        if not found_blocks:
            return 1
        print("\\n---\\n".join(found_blocks))
        return 0

    if cmd == "install":
        specs: list[str] = []
        i = 1
        while i < len(argv):
            tok = argv[i]
            if tok in ("--index-url", "--extra-index-url", "--trusted-host"):
                i += 2
                continue
            if tok == "-r":
                req_path = Path(argv[i + 1])
                for line in req_path.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if s and not s.startswith("#"):
                        specs.append(s)
                i += 2
                continue
            if tok.startswith("-"):
                i += 1
                continue
            specs.append(tok)
            i += 1

        for spec in specs:
            if "==" in spec:
                pkg_name, version = spec.split("==", 1)
            else:
                pkg_name, version = spec, "1.0.0"
            key = _norm(pkg_name)
            packages[key] = {
                "name": pkg_name,
                "version": version,
                "location": str(site_dir),
            }
            if key == "vllm-omni":
                dist_dir = site_dir / f"vllm_omni-{version}.dist-info"
                dist_dir.mkdir(parents=True, exist_ok=True)
                (dist_dir / "METADATA").write_text(
                    state["omni_metadata"],
                    encoding="utf-8",
                )
            elif key == "cosmos-guardrail" and state.get("pull_gui_opencv"):
                packages["opencv-python"] = {
                    "name": "opencv-python",
                    "version": "4.10.0.84",
                    "location": str(site_dir),
                }
                (site_dir / "cv2").mkdir(parents=True, exist_ok=True)
                (site_dir / "cv2" / "__init__.py").write_text("GUI = True\\n", encoding="utf-8")
                (site_dir / "opencv_python.libs").mkdir(parents=True, exist_ok=True)
                (site_dir / "opencv_python.libs" / "libQt5Core.so").write_text("qt", encoding="utf-8")
            elif key == "opencv-python-headless":
                (site_dir / "cv2").mkdir(parents=True, exist_ok=True)
                (site_dir / "cv2" / "__init__.py").write_text("HEADLESS = True\\n", encoding="utf-8")
            elif key == "numpy":
                (site_dir / "numpy").mkdir(parents=True, exist_ok=True)
                (site_dir / "numpy" / "__init__.py").write_text(
                    f'__version__ = "{version}"\\n',
                    encoding="utf-8",
                )
        _save(state)
        return 0

    if cmd == "uninstall":
        targets = [a for a in argv[1:] if not a.startswith("-")]
        removed_any = False
        for raw_name in targets:
            key = _norm(raw_name)
            if key in packages:
                del packages[key]
                removed_any = True
            if key.startswith("nixl") and not state.get("keep_nixl_on_uninstall"):
                for mod in ("nixl_ep", "nixl_ep_cu12", "nixl_ep_cu13"):
                    mod_dir = site_dir / mod
                    if mod_dir.exists():
                        shutil.rmtree(mod_dir)
        _save(state)
        return 0 if removed_any else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
""",
        encoding="utf-8",
    )
    assert state_file is not None
    assert log_file is not None


# ---------------------------------------------------------------------------
# 1. Matrix split and BuildKit contract
# ---------------------------------------------------------------------------


def test_vendor_matrix_rules_are_split_per_service_and_public(tmp_path: Path) -> None:
    data = yaml.safe_load((PACK_DIR / "matrix.yaml").read_text(encoding="utf-8"))
    rules = data["rules"]
    allowed_keys = {"backend", "services", "flavor", "platforms", "args"}

    for backend in ("hggc", "dtk", "musa"):
        backend_rules = [r for r in rules if r["backend"] == backend]
        assert len(backend_rules) == 2, f"expected 2 per-service rules for {backend}"
        seen_services: list[str] = []
        for rule in backend_rules:
            assert set(rule.keys()) <= allowed_keys
            assert len(rule["services"]) == 1
            seen_services.append(rule["services"][0])
            for arg in rule.get("args") or []:
                assert "-vanilla" not in arg
        assert set(seen_services) == {"vllm", "sglang"}

    for backend, service in VENDOR_RECIPES:
        expanded = _expand(tmp_path, backend, service)
        jobs = expanded["build_jobs"]
        assert len(jobs) == 1
        job = jobs[0]
        assert job["preserve_base_layers"] is True
        assert job["squash"] is True
        assert job["base_image"]
        assert "-vanilla" not in job["base_image"]
        defaults = _pre_from_args(_recipe_path(backend, service))
        assert job["base_image"] == defaults[f"{service.upper()}_BASE_IMAGE"]


@pytest.mark.parametrize("backend,service", VENDOR_RECIPES)
def test_vendor_recipes_declare_buildkit_syntax_and_base_image_from(
    backend: str,
    service: str,
) -> None:
    dockerfile = _recipe_path(backend, service)
    text = dockerfile.read_text(encoding="utf-8")
    lines = text.splitlines()
    base_arg = f"{service.upper()}_BASE_IMAGE"

    assert lines[0] == "# syntax=docker/dockerfile:1"
    assert "-vanilla" not in text
    assert f"FROM ${{{base_arg}}} AS {service}" in lines
    assert "COPY --from=tini-fetch /tini /usr/local/bin/tini" in lines
    assert 'ENV PATH="${VIRTUAL_ENV:+${VIRTUAL_ENV}/bin:}${PATH}"' in lines
    assert (
        'ENTRYPOINT [ "tini", "--" ]' in lines or 'ENTRYPOINT ["tini", "--"]' in lines
    )

    defaults = _pre_from_args(dockerfile)
    assert defaults.get(base_arg), f"{dockerfile} missing pre-FROM {base_arg}"
    if (backend, service) == ("dtk", "vllm"):
        assert "DTK_PYPI_INDEX" not in defaults
        assert "VLLM_LMCACHE_VERSION" not in defaults


# ---------------------------------------------------------------------------
# 2. Static tini helper stage execution (positive & negative)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend,service", VENDOR_RECIPES)
@pytest.mark.parametrize("arch", ["amd64", "arm64"])
def test_tini_fetch_verifies_sha256_and_installs_executable(
    tmp_path: Path,
    backend: str,
    service: str,
    arch: str,
) -> None:
    script = extract_run_heredoc(_recipe_path(backend, service), "## Static tini")
    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=False)
    url_log = tmp_path / "wget_url.txt"
    tini_out = tmp_path / "tini"

    _write_executable(
        bin_dir / "wget",
        f"""#!/bin/sh
out=""
url=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        -O) out="$2"; shift 2 ;;
        -T) shift 2 ;;
        -q) shift ;;
        *) url="$1"; shift ;;
    esac
done
printf '%s' "$url" > "{url_log}"
printf 'valid-static-tini-{arch}' > "$out"
""",
    )
    _write_executable(
        bin_dir / "sha256sum",
        f"""#!/bin/sh
read -r expected path
[ "$expected" = "{TINI_SHA256[arch]}" ] || {{ echo "unexpected hash: $expected" >&2; exit 1; }}
content="$(cat "$path")"
[ "$content" = "valid-static-tini-{arch}" ] || {{ echo "corrupted payload" >&2; exit 1; }}
exit 0
""",
    )

    result = subprocess.run(
        ["/bin/sh", "-c", script],
        env={
            "PATH": str(bin_dir),
            "TARGETARCH": arch,
            "TINI_OUT": str(tini_out),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert url_log.read_text(encoding="utf-8").endswith(
        f"/v0.19.0/tini-static-{arch}",
    )
    assert tini_out.is_file()
    assert stat.S_IMODE(tini_out.stat().st_mode) == 0o755


@pytest.mark.parametrize("backend,service", VENDOR_RECIPES)
def test_tini_fetch_rejects_corrupted_checksum(
    tmp_path: Path,
    backend: str,
    service: str,
) -> None:
    script = extract_run_heredoc(_recipe_path(backend, service), "## Static tini")
    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=False)
    tini_out = tmp_path / "tini"

    _write_executable(
        bin_dir / "wget",
        """#!/bin/sh
out=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        -O) out="$2"; shift 2 ;;
        -T) shift 2 ;;
        -q) shift ;;
        *) shift ;;
    esac
done
printf 'tampered-binary-bytes' > "$out"
""",
    )
    _write_executable(
        bin_dir / "sha256sum",
        """#!/bin/sh
echo "tini: FAILED" >&2
exit 1
""",
    )

    result = subprocess.run(
        ["/bin/sh", "-c", script],
        env={
            "PATH": str(bin_dir),
            "TARGETARCH": "amd64",
            "TINI_OUT": str(tini_out),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert stat.S_IMODE(tini_out.stat().st_mode) != 0o755


@pytest.mark.parametrize("backend,service", VENDOR_RECIPES)
def test_tini_fetch_rejects_unsupported_arch(
    tmp_path: Path,
    backend: str,
    service: str,
) -> None:
    script = extract_run_heredoc(_recipe_path(backend, service), "## Static tini")
    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=False)
    tini_out = tmp_path / "tini"

    result = subprocess.run(
        ["/bin/sh", "-c", script],
        env={
            "PATH": str(bin_dir),
            "TARGETARCH": "ppc64le",
            "TINI_OUT": str(tini_out),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Unsupported TARGETARCH" in result.stderr
    assert not tini_out.exists()


# ---------------------------------------------------------------------------
# 3. Python SELECT_INTERPRETER alignment and passthrough hygiene
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend,service", VENDOR_RECIPES)
def test_python_alignment_creates_symlink_and_satisfies_select_interpreter(
    tmp_path: Path,
    backend: str,
    service: str,
) -> None:
    script = extract_run_heredoc(_recipe_path(backend, service), "## Python")
    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=True)
    traps = tmp_path / "traps"
    _install_forbidden_tool_traps(traps, extra=("curl",))

    env = {"PATH": f"{bin_dir}:{traps}"}
    assert not (bin_dir / "python").exists()

    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (bin_dir / "python").is_symlink()
    assert (bin_dir / "python").readlink() == Path("python3")

    # Run the real SELECT_INTERPRETER probe from pack/collect_dependencies.py.
    probe = subprocess.run(
        [
            "/bin/sh",
            "-c",
            collect_dependencies.SELECT_INTERPRETER,
            "probe",
            "",
            "import sys; print(sys.executable)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip()


@pytest.mark.parametrize("backend,service", VENDOR_RECIPES)
def test_python_alignment_rejects_mismatched_interpreters(
    tmp_path: Path,
    backend: str,
    service: str,
) -> None:
    script = extract_run_heredoc(_recipe_path(backend, service), "## Python")
    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=False)

    _write_executable(
        bin_dir / "python",
        '#!/bin/sh\nprintf \'["/opt/venv-a", "/opt/venv-a/pure", "/opt/venv-a/plat"]\\n\'\n',
    )
    _write_executable(
        bin_dir / "python3",
        '#!/bin/sh\nprintf \'["/usr", "/usr/pure", "/usr/plat"]\\n\'\n',
    )

    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env={"PATH": str(bin_dir)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Python interpreter mismatch" in result.stderr


@pytest.mark.parametrize("backend,service", VENDOR_RECIPES)
def test_python_alignment_enforces_virtual_env_parity(
    tmp_path: Path,
    backend: str,
    service: str,
) -> None:
    script = extract_run_heredoc(_recipe_path(backend, service), "## Python")
    sys_bin = _make_minimal_posix_bin(tmp_path / "sys", include_python3=True)
    venv_dir = tmp_path / "venv"
    venv_bin = venv_dir / "bin"
    venv_bin.mkdir(parents=True)

    # Positive: venv/bin precedes sys_bin on PATH (as set by ENV PATH) and only
    # ships `python`; the block creates `python3` symlink and satisfies SELECT_INTERPRETER.
    _write_executable(
        venv_bin / "python",
        f'#!/bin/sh\nexec "{sys.executable}" "$@"\n',
    )
    ok_env = {
        "PATH": f"{venv_bin}:{sys_bin}",
        "VIRTUAL_ENV": str(venv_dir),
    }
    ok_res = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env=ok_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_res.returncode == 0, ok_res.stdout + ok_res.stderr
    assert (venv_bin / "python3").is_symlink()
    probe = subprocess.run(
        [
            "/bin/sh",
            "-c",
            collect_dependencies.SELECT_INTERPRETER,
            "probe",
            "",
            "import sys; print(sys.executable)",
        ],
        env=ok_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr

    # Negative: VIRTUAL_ENV points at a different interpreter than PATH's python.
    other_venv = tmp_path / "other_venv"
    (other_venv / "bin").mkdir(parents=True)
    _write_executable(
        other_venv / "bin" / "python",
        '#!/bin/sh\nprintf \'["/opt/other-venv", "/opt/other-venv/pure", "/opt/other-venv/plat"]\\n\'\n',
    )
    bad_res = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env={
            "PATH": str(sys_bin),
            "VIRTUAL_ENV": str(other_venv),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_res.returncode != 0
    assert "Python interpreter mismatch" in bad_res.stderr


@pytest.mark.parametrize("backend,service", PASSTHROUGH_RECIPES)
def test_passthrough_service_stage_runs_cleanly_without_forbidden_tools(
    tmp_path: Path,
    backend: str,
    service: str,
) -> None:
    heredocs = _extract_final_stage_heredocs(_recipe_path(backend, service))
    assert heredocs, "expected at least the Python alignment RUN block"
    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=True)
    traps = tmp_path / "traps"
    _install_forbidden_tool_traps(traps, extra=("pip", "curl"))
    env = {"PATH": f"{bin_dir}:{traps}"}

    for script in heredocs:
        result = subprocess.run(
            ["/bin/bash", "-eo", "pipefail", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "FORBIDDEN_TOOL:" not in result.stderr


# ---------------------------------------------------------------------------
# 4. hggc/vllm thin overlay (vllm_omni, cache-dit, OpenCV dedup, patches)
# ---------------------------------------------------------------------------


def _run_hggc_omni(
    tmp_path: Path,
    *,
    omni_metadata: str,
    has_headless_opencv: bool = True,
    pull_gui_opencv: bool = True,
) -> tuple[subprocess.CompletedProcess[str], dict, list[list[str]]]:
    script = extract_run_heredoc(_recipe_path("hggc", "vllm"), "## Omni")
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir(parents=True, exist_ok=True)
    fake_pkg_root = tmp_path / "fake_pkgs"
    state_file = tmp_path / "pip_state.json"
    log_file = tmp_path / "pip_log.json"
    _install_fake_pip_module(fake_pkg_root, state_file, log_file)

    packages: dict[str, dict] = {}
    if has_headless_opencv:
        packages["opencv-python-headless"] = {
            "name": "opencv-python-headless",
            "version": "4.10.0.84",
            "location": str(site_dir),
        }
        (site_dir / "cv2").mkdir(parents=True, exist_ok=True)
        (site_dir / "cv2" / "__init__.py").write_text(
            "HEADLESS = True\n",
            encoding="utf-8",
        )

    state_file.write_text(
        json.dumps(
            {
                "site_packages": str(site_dir),
                "packages": packages,
                "omni_metadata": omni_metadata,
                "pull_gui_opencv": pull_gui_opencv,
            },
        ),
        encoding="utf-8",
    )

    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=True)
    traps = tmp_path / "traps"
    _install_forbidden_tool_traps(traps)

    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env={
            "PATH": f"{bin_dir}:{traps}",
            "PYTHONPATH": f"{fake_pkg_root}:{site_dir}",
            "FAKE_PIP_STATE": str(state_file),
            "FAKE_PIP_LOG": str(log_file),
            "VLLM_OMNI_VERSION": "0.33.0+v0.1.0.ppu2.2.1",
            "VLLM_CACHE_DIT_VERSION": "1.3.0+v0.1.0.ppu2.2.1",
            "HGGC_PYPI_INDEX": "https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple",
            "TMPDIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    final_state = json.loads(state_file.read_text(encoding="utf-8"))
    pip_log = (
        json.loads(log_file.read_text(encoding="utf-8")) if log_file.exists() else []
    )
    return result, final_state, pip_log


def test_hggc_vllm_omni_overlay_installs_and_deduplicates_opencv(
    tmp_path: Path,
) -> None:
    metadata = (
        "Metadata-Version: 2.1\n"
        "Name: vllm-omni\n"
        "Version: 0.33.0+v0.1.0.ppu2.2.1\n"
        "Requires-Dist: cache-dit==1.5.0\n"
        "Requires-Dist: cosmos-guardrail==0.1.0\n"
        'Requires-Dist: pytest; extra == "dev"\n'
    )
    result, state, pip_log = _run_hggc_omni(tmp_path, omni_metadata=metadata)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FORBIDDEN_TOOL:" not in result.stderr

    site_dir = Path(state["site_packages"])
    assert "vllm-omni" in state["packages"]
    assert state["packages"]["vllm-omni"]["version"] == "0.33.0+v0.1.0.ppu2.2.1"
    assert "cache-dit" in state["packages"]
    assert state["packages"]["cache-dit"]["version"] == "1.3.0+v0.1.0.ppu2.2.1"
    assert "cosmos-guardrail" in state["packages"]
    assert "pytest" not in state["packages"]
    assert "opencv-python" not in state["packages"]
    assert "opencv-contrib-python" not in state["packages"]
    assert state["packages"]["opencv-python-headless"]["version"] == "4.10.0.84"
    assert not (site_dir / "opencv_python.libs").exists()
    assert "HEADLESS = True" in (site_dir / "cv2" / "__init__.py").read_text(
        encoding="utf-8",
    )
    assert any(
        "--no-deps" in call and "opencv-python-headless==4.10.0.84" in call
        for call in pip_log
    )


def test_hggc_vllm_omni_overlay_fails_when_cache_dit_pin_drifts(
    tmp_path: Path,
) -> None:
    metadata = (
        "Metadata-Version: 2.1\n"
        "Name: vllm-omni\n"
        "Version: 0.33.0+v0.1.0.ppu2.2.1\n"
        "Requires-Dist: cosmos-guardrail==0.1.0\n"
    )
    result, _, _ = _run_hggc_omni(tmp_path, omni_metadata=metadata)
    assert result.returncode != 0


def test_hggc_vllm_omni_overlay_fails_when_base_lacks_headless_opencv(
    tmp_path: Path,
) -> None:
    metadata = (
        "Metadata-Version: 2.1\n"
        "Name: vllm-omni\n"
        "Version: 0.33.0+v0.1.0.ppu2.2.1\n"
        "Requires-Dist: cache-dit==1.5.0\n"
        "Requires-Dist: cosmos-guardrail==0.1.0\n"
    )
    result, _, _ = _run_hggc_omni(
        tmp_path,
        omni_metadata=metadata,
        has_headless_opencv=False,
        pull_gui_opencv=True,
    )
    assert result.returncode != 0


def test_hggc_vllm_patch_step_applies_real_patches_without_gnu_patch_or_tree(
    tmp_path: Path,
) -> None:
    script = extract_run_heredoc(_recipe_path("hggc", "vllm"), "## Patch")
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir(parents=True, exist_ok=True)
    fake_pkg_root = tmp_path / "fake_pkgs"
    state_file = tmp_path / "pip_state.json"
    log_file = tmp_path / "pip_log.json"
    _install_fake_pip_module(fake_pkg_root, state_file, log_file)

    patches_root = PACK_DIR / "hggc" / "patches"
    omni_patch = patches_root / "vllm_omni" / "001_wrong_patch.patch"
    ray_patch = (
        patches_root / "ray" / "0001-restore-split-container-driver-fallback.patch"
    )

    omni_rel, omni_pre, omni_post = _reconstruct_patch_sides(omni_patch)
    ray_rel, ray_pre, ray_post = _reconstruct_patch_sides(ray_patch)

    # Pad with realistic leading/trailing lines so offset matching is exercised.
    prefix = "# header line\n" * 20
    suffix = "# footer line\n" * 10
    omni_file = site_dir / omni_rel
    omni_file.parent.mkdir(parents=True, exist_ok=True)
    omni_file.write_text(prefix + omni_pre + suffix, encoding="utf-8")

    ray_file = site_dir / ray_rel
    ray_file.parent.mkdir(parents=True, exist_ok=True)
    ray_file.write_text(prefix + ray_pre + suffix, encoding="utf-8")

    state_file.write_text(
        json.dumps(
            {
                "site_packages": str(site_dir),
                "packages": {
                    "vllm-omni": {
                        "name": "vllm-omni",
                        "version": "0.33.0+v0.1.0.ppu2.2.1",
                        "location": str(site_dir),
                    },
                    "ray": {
                        "name": "ray",
                        "version": "2.60.0",
                        "location": str(site_dir),
                    },
                },
            },
        ),
        encoding="utf-8",
    )

    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=True)
    traps = tmp_path / "traps"
    _install_forbidden_tool_traps(traps, extra=("patch",))

    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env={
            "PATH": f"{bin_dir}:{traps}",
            "PYTHONPATH": f"{fake_pkg_root}:{site_dir}",
            "FAKE_PIP_STATE": str(state_file),
            "FAKE_PIP_LOG": str(log_file),
            "PATCHES_ROOT": str(patches_root),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FORBIDDEN_TOOL:" not in result.stderr
    assert omni_file.read_text(encoding="utf-8") == prefix + omni_post + suffix
    assert ray_file.read_text(encoding="utf-8") == prefix + ray_post + suffix
    assert 'if "--omni" not in sys.argv:' in omni_file.read_text(encoding="utf-8")
    assert "ray-project/ray#61029" in ray_file.read_text(encoding="utf-8")


@pytest.mark.parametrize("failure_mode", ["broken_patch", "missing_vllm_omni"])
def test_hggc_vllm_patch_step_fails_closed(
    tmp_path: Path,
    failure_mode: str,
) -> None:
    script = extract_run_heredoc(_recipe_path("hggc", "vllm"), "## Patch")
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir(parents=True, exist_ok=True)
    fake_pkg_root = tmp_path / "fake_pkgs"
    state_file = tmp_path / "pip_state.json"
    log_file = tmp_path / "pip_log.json"
    _install_fake_pip_module(fake_pkg_root, state_file, log_file)

    patches_root = PACK_DIR / "hggc" / "patches"
    omni_file = site_dir / "vllm_omni" / "patch.py"
    omni_file.parent.mkdir(parents=True, exist_ok=True)
    omni_file.write_text("# completely different upstream code\n", encoding="utf-8")

    packages: dict[str, dict] = {
        "ray": {
            "name": "ray",
            "version": "2.60.0",
            "location": str(site_dir),
        },
    }
    if failure_mode == "broken_patch":
        packages["vllm-omni"] = {
            "name": "vllm-omni",
            "version": "0.33.0+v0.1.0.ppu2.2.1",
            "location": str(site_dir),
        }

    state_file.write_text(
        json.dumps({"site_packages": str(site_dir), "packages": packages}),
        encoding="utf-8",
    )
    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=True)

    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env={
            "PATH": str(bin_dir),
            "PYTHONPATH": f"{fake_pkg_root}:{site_dir}",
            "FAKE_PIP_STATE": str(state_file),
            "FAKE_PIP_LOG": str(log_file),
            "PATCHES_ROOT": str(patches_root),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0


def test_hggc_vllm_patch_step_handles_diff_marker_prefixes_in_hunk_body(
    tmp_path: Path,
) -> None:
    script = extract_run_heredoc(_recipe_path("hggc", "vllm"), "## Patch")
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir(parents=True, exist_ok=True)
    fake_pkg_root = tmp_path / "fake_pkgs"
    state_file = tmp_path / "pip_state.json"
    log_file = tmp_path / "pip_log.json"
    _install_fake_pip_module(fake_pkg_root, state_file, log_file)

    patches_root = tmp_path / "patches"
    (patches_root / "vllm_omni").mkdir(parents=True, exist_ok=True)
    (patches_root / "ray").mkdir(parents=True, exist_ok=True)

    # Removing "-- foo" produces "--- foo" and adding "++ bar" produces "+++ bar"
    # inside the unified diff hunk body; parser must follow hunk counts, not prefixes.
    omni_file = site_dir / "vllm_omni" / "patch.py"
    omni_file.parent.mkdir(parents=True, exist_ok=True)
    omni_file.write_text(
        "header = True\n-- foo\nfooter = True\n",
        encoding="utf-8",
    )
    (patches_root / "vllm_omni" / "001_marker_lines.patch").write_text(
        "diff --git a/vllm_omni/patch.py b/vllm_omni/patch.py\n"
        "--- a/vllm_omni/patch.py\n"
        "+++ b/vllm_omni/patch.py\n"
        "@@ -1,3 +1,4 @@\n"
        " header = True\n"
        "--- foo\n"
        "+++ bar\n"
        '+if "--omni" not in sys.argv:\n'
        " footer = True\n",
        encoding="utf-8",
    )

    ray_file = site_dir / "ray" / "_private" / "services.py"
    ray_file.parent.mkdir(parents=True, exist_ok=True)
    ray_file.write_text("line1 = 1\nline2 = 2\n", encoding="utf-8")
    (patches_root / "ray" / "001_ray.patch").write_text(
        "--- a/ray/_private/services.py\n"
        "+++ b/ray/_private/services.py\n"
        "@@ -1,2 +1,3 @@\n"
        " line1 = 1\n"
        "+# ray-project/ray#61029\n"
        " line2 = 2\n",
        encoding="utf-8",
    )

    state_file.write_text(
        json.dumps(
            {
                "site_packages": str(site_dir),
                "packages": {
                    "vllm-omni": {
                        "name": "vllm-omni",
                        "version": "0.33.0+v0.1.0.ppu2.2.1",
                        "location": str(site_dir),
                    },
                    "ray": {
                        "name": "ray",
                        "version": "2.60.0",
                        "location": str(site_dir),
                    },
                },
            },
        ),
        encoding="utf-8",
    )
    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=True)

    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env={
            "PATH": str(bin_dir),
            "PYTHONPATH": f"{fake_pkg_root}:{site_dir}",
            "FAKE_PIP_STATE": str(state_file),
            "FAKE_PIP_LOG": str(log_file),
            "PATCHES_ROOT": str(patches_root),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert omni_file.read_text(encoding="utf-8") == (
        'header = True\n++ bar\nif "--omni" not in sys.argv:\nfooter = True\n'
    )


@pytest.mark.parametrize("bad_kind", ["traversal", "absolute", "truncated"])
def test_hggc_vllm_patch_step_rejects_traversal_and_truncated_hunks(
    tmp_path: Path,
    bad_kind: str,
) -> None:
    script = extract_run_heredoc(_recipe_path("hggc", "vllm"), "## Patch")
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir(parents=True, exist_ok=True)
    fake_pkg_root = tmp_path / "fake_pkgs"
    state_file = tmp_path / "pip_state.json"
    log_file = tmp_path / "pip_log.json"
    _install_fake_pip_module(fake_pkg_root, state_file, log_file)

    patches_root = tmp_path / "patches"
    (patches_root / "vllm_omni").mkdir(parents=True, exist_ok=True)
    (patches_root / "ray").mkdir(parents=True, exist_ok=True)

    outside_target = tmp_path / "escape.py"
    outside_target.write_text("original = True\n", encoding="utf-8")
    omni_file = site_dir / "vllm_omni" / "patch.py"
    omni_file.parent.mkdir(parents=True, exist_ok=True)
    omni_file.write_text('a = 1\nif "--omni" not in sys.argv:\n', encoding="utf-8")

    ray_file = site_dir / "ray" / "_private" / "services.py"
    ray_file.parent.mkdir(parents=True, exist_ok=True)
    ray_file.write_text("line1 = 1\nline2 = 2\n", encoding="utf-8")
    (patches_root / "ray" / "001_ray.patch").write_text(
        "--- a/ray/_private/services.py\n"
        "+++ b/ray/_private/services.py\n"
        "@@ -1,2 +1,3 @@\n"
        " line1 = 1\n"
        "+# ray-project/ray#61029\n"
        " line2 = 2\n",
        encoding="utf-8",
    )

    if bad_kind == "traversal":
        patch_body = (
            "--- a/../escape.py\n"
            "+++ b/../escape.py\n"
            "@@ -1,1 +1,1 @@\n"
            "-original = True\n"
            "+pwned = True\n"
        )
    elif bad_kind == "absolute":
        patch_body = (
            f"--- {outside_target}\n"
            f"+++ {outside_target}\n"
            "@@ -1,1 +1,1 @@\n"
            "-original = True\n"
            "+pwned = True\n"
        )
    else:
        patch_body = (
            "--- a/vllm_omni/patch.py\n"
            "+++ b/vllm_omni/patch.py\n"
            "@@ -1,4 +1,4 @@\n"
            " a = 1\n"
            '-if "--omni" not in sys.argv:\n'
            '+if "--omni" not in sys.argv:\n'
        )
    (patches_root / "vllm_omni" / "001_bad.patch").write_text(
        patch_body,
        encoding="utf-8",
    )

    state_file.write_text(
        json.dumps(
            {
                "site_packages": str(site_dir),
                "packages": {
                    "vllm-omni": {
                        "name": "vllm-omni",
                        "version": "0.33.0+v0.1.0.ppu2.2.1",
                        "location": str(site_dir),
                    },
                    "ray": {
                        "name": "ray",
                        "version": "2.60.0",
                        "location": str(site_dir),
                    },
                },
            },
        ),
        encoding="utf-8",
    )
    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=True)

    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env={
            "PATH": str(bin_dir),
            "PYTHONPATH": f"{fake_pkg_root}:{site_dir}",
            "FAKE_PIP_STATE": str(state_file),
            "FAKE_PIP_LOG": str(log_file),
            "PATCHES_ROOT": str(patches_root),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert outside_target.read_text(encoding="utf-8") == "original = True\n"


# ---------------------------------------------------------------------------
# 5. dtk/vllm thin overlay (pip.conf cleanup only; zero pip mutations)
# ---------------------------------------------------------------------------


def _run_dtk_overlay(
    tmp_path: Path,
    *,
    seed_pip_confs: bool = True,
) -> tuple[subprocess.CompletedProcess[str], Path, Path, list[list[str]]]:
    script = extract_run_heredoc(_recipe_path("dtk", "vllm"), "## Overlay")
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir(parents=True, exist_ok=True)
    fake_pkg_root = tmp_path / "fake_pkgs"
    state_file = tmp_path / "pip_state.json"
    log_file = tmp_path / "pip_log.json"
    _install_fake_pip_module(fake_pkg_root, state_file, log_file)

    # Seed preinstalled DTK 26.10 native NumPy 2.x and NIXL modules that must survive untouched.
    (site_dir / "numpy").mkdir(parents=True, exist_ok=True)
    (site_dir / "numpy" / "__init__.py").write_text(
        '__version__ = "2.1.0"\n',
        encoding="utf-8",
    )
    (site_dir / "nixl").mkdir(parents=True, exist_ok=True)
    (site_dir / "nixl" / "__init__.py").write_text(
        '__version__ = "1.3.0+dtk2610"\n',
        encoding="utf-8",
    )

    # Optionally seed vendor internal pip.conf files under fake root.
    pip_conf_root = tmp_path / "rootfs"
    pip_conf_root.mkdir(parents=True, exist_ok=True)
    if seed_pip_confs:
        for rel in ("root/.pip/pip.conf", "etc/pip.conf"):
            conf_path = pip_conf_root / rel
            conf_path.parent.mkdir(parents=True, exist_ok=True)
            conf_path.write_text(
                "[global]\nindex-url = http://internal.local/simple\n",
                encoding="utf-8",
            )

    state_file.write_text(
        json.dumps(
            {
                "site_packages": str(site_dir),
                "packages": {
                    "numpy": {
                        "name": "numpy",
                        "version": "2.1.0",
                        "location": str(site_dir),
                    },
                    "nixl": {
                        "name": "nixl",
                        "version": "1.3.0+dtk2610",
                        "location": str(site_dir),
                    },
                },
            },
        ),
        encoding="utf-8",
    )

    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=True)
    traps = tmp_path / "traps"
    _install_forbidden_tool_traps(traps, extra=("pip", "curl"))

    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env={
            "PATH": f"{bin_dir}:{traps}",
            "PYTHONPATH": f"{fake_pkg_root}:{site_dir}",
            "FAKE_PIP_STATE": str(state_file),
            "FAKE_PIP_LOG": str(log_file),
            "PIP_CONF_ROOT": str(pip_conf_root),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    pip_log = (
        json.loads(log_file.read_text(encoding="utf-8")) if log_file.exists() else []
    )
    return result, pip_conf_root, site_dir, pip_log


def test_dtk_vllm_overlay_cleans_pip_conf_without_mutating_preinstalled_packages(
    tmp_path: Path,
) -> None:
    result, pip_conf_root, site_dir, pip_log = _run_dtk_overlay(
        tmp_path,
        seed_pip_confs=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FORBIDDEN_TOOL:" not in result.stderr
    assert not (pip_conf_root / "root/.pip/pip.conf").exists()
    assert not (pip_conf_root / "etc/pip.conf").exists()
    assert pip_log == []
    assert "2.1.0" in (site_dir / "numpy" / "__init__.py").read_text(encoding="utf-8")
    assert "1.3.0+dtk2610" in (site_dir / "nixl" / "__init__.py").read_text(
        encoding="utf-8",
    )


def test_dtk_vllm_overlay_is_noop_when_pip_conf_absent(tmp_path: Path) -> None:
    result, pip_conf_root, _, pip_log = _run_dtk_overlay(
        tmp_path,
        seed_pip_confs=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FORBIDDEN_TOOL:" not in result.stderr
    assert not (pip_conf_root / "root/.pip/pip.conf").exists()
    assert not (pip_conf_root / "etc/pip.conf").exists()
    assert pip_log == []


# ---------------------------------------------------------------------------
# 6. musa thin symlink fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "service,musa_version",
    [
        ("vllm", "4.1.0"),
        ("sglang", "4.3.2"),
    ],
)
def test_musa_symlink_fallback_creates_link_when_versioned_dir_exists(
    tmp_path: Path,
    service: str,
    musa_version: str,
) -> None:
    script = extract_run_heredoc(_recipe_path("musa", service), "## MUSA Home")
    rootfs = tmp_path / "rootfs"
    versioned_dir = rootfs / "usr/local" / f"musa-{musa_version}"
    versioned_dir.mkdir(parents=True)
    musa_home = rootfs / "usr/local/musa"

    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=True)
    traps = tmp_path / "traps"
    _install_forbidden_tool_traps(traps, extra=("pip", "curl"))

    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env={
            "PATH": f"{bin_dir}:{traps}",
            "MUSA_ROOT_PREFIX": str(rootfs),
            "MUSA_HOME": "/usr/local/musa",
            "MUSA_VERSION": musa_version,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FORBIDDEN_TOOL:" not in result.stderr
    assert musa_home.is_symlink()
    assert musa_home.readlink() == Path(f"musa-{musa_version}")
    assert musa_home.resolve() == versioned_dir.resolve()


@pytest.mark.parametrize(
    "service,musa_version",
    [
        ("vllm", "4.1.0"),
        ("sglang", "4.3.2"),
    ],
)
def test_musa_symlink_fallback_is_noop_when_musa_home_exists(
    tmp_path: Path,
    service: str,
    musa_version: str,
) -> None:
    script = extract_run_heredoc(_recipe_path("musa", service), "## MUSA Home")
    rootfs = tmp_path / "rootfs"
    versioned_dir = rootfs / "usr/local" / f"musa-{musa_version}"
    versioned_dir.mkdir(parents=True)
    musa_home = rootfs / "usr/local/musa"
    musa_home.mkdir(parents=True)
    sentinel = musa_home / "existing.txt"
    sentinel.write_text("keep\n", encoding="utf-8")

    bin_dir = _make_minimal_posix_bin(tmp_path, include_python3=True)
    traps = tmp_path / "traps"
    _install_forbidden_tool_traps(traps, extra=("pip", "curl"))

    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", script],
        env={
            "PATH": f"{bin_dir}:{traps}",
            "MUSA_ROOT_PREFIX": str(rootfs),
            "MUSA_HOME": "/usr/local/musa",
            "MUSA_VERSION": musa_version,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FORBIDDEN_TOOL:" not in result.stderr
    assert musa_home.is_dir()
    assert not musa_home.is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "keep\n"
