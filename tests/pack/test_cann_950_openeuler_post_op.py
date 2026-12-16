"""Tests for the parameterized CANN 9.2 950 openEuler post operation."""

from __future__ import annotations

import hashlib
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
POST_OP_NAME = "20261213_cann_950_openeuler"
POST_OP_DIR = PACK_DIR / ".post_operation" / POST_OP_NAME
POST_OP_MATRIX = POST_OP_DIR / "matrix.yaml"
POST_OP_DOCKERFILE = POST_OP_DIR / "cann" / "Dockerfile.vllm"
POST_OP_README = PACK_DIR / ".post_operation" / "README.md"
SUPPORT_RECORDS = REPO_ROOT / "docs" / "support-records.md"
DEPENDENCIES_FILE = PACK_DIR / "dependencies.json"

FROM_RE = re.compile(r"^FROM\s+(\S+)\s+AS\s+(\S+)\s*$", re.IGNORECASE | re.MULTILINE)


def _expand_post_op(
    tmp_path: Path,
    tag: str = "",
) -> tuple[subprocess.CompletedProcess, dict]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    output = tmp_path / "github_output"
    result = subprocess.run(  # noqa: S603
        ["bash", str(PACK_DIR / "expand_matrix.sh")],  # noqa: S607
        env={
            **os.environ,
            "INPUT_WORKSPACE": str(PACK_DIR),
            "INPUT_TEMPDIR": str(tmp_path),
            "INPUT_POST_OPERATION": POST_OP_NAME,
            "INPUT_BACKEND": "cann",
            "INPUT_TARGET": "vllm",
            "INPUT_TAG": tag,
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
                line.split("=", 1)
                for line in output.read_text(encoding="utf-8").splitlines()
            )
        }
    return result, values


def _rule_args_map(job: dict) -> dict[str, str]:
    return dict(item.split("=", 1) for item in job["args"])


def _seed_sandbox(
    tmp_path: Path,
    jobs: list[dict],
    probed: dict[str, dict[str, str]],
) -> tuple[Path, Path]:
    """Create a sandbox workspace running real merge_runner.sh and promote_support.py."""
    sandbox_pack = tmp_path / "pack"
    sandbox_pack.mkdir(parents=True)
    shutil.copy2(PACK_DIR / "matrix.yaml", sandbox_pack / "matrix.yaml")
    for name in (
        "merge_runner.sh",
        "collect_dependencies.py",
        "promote_support.py",
        "dependencies.json",
    ):
        shutil.copy2(PACK_DIR / name, sandbox_pack / name)

    (tmp_path / "gpustack_runner").mkdir()
    (tmp_path / "tests" / "gpustack_runner" / "fixtures").mkdir(parents=True)

    untouched_row = {
        "backend": "cann",
        "backend_version": "9.2",
        "original_backend_version": "9.2.1",
        "backend_variant": "910b",
        "service": "vllm",
        "service_version": "0.32.0",
        "platform": "linux/amd64",
        "docker_image": "gpustack/runner:cann9.2-910b-vllm0.32.0",
        "deprecated": False,
        "dependencies": {"vllm": "0.32.0+empty", "vllm-ascend": "0.32.0rc1"},
    }
    initial_rows = [
        untouched_row,
        *[
            {
                "backend": "cann",
                "backend_version": "9.2",
                "original_backend_version": "9.2.1",
                "backend_variant": "950",
                "service": "vllm",
                "service_version": version,
                "platform": platform,
                "docker_image": f"gpustack/runner:cann9.2-950-vllm{version}",
                "deprecated": False,
                "dependencies": {"vllm": f"{version}+empty", "vllm-ascend": plugin},
            }
            for version, plugin in [("0.30.0", "0.30.0"), ("0.32.0", "0.32.0rc1")]
            for platform in ("linux/amd64", "linux/arm64")
        ],
    ]
    (tmp_path / "gpustack_runner" / "runner.py.json").write_text(
        json.dumps(initial_rows, indent=2),
        encoding="utf-8",
    )

    support_path = tmp_path / "docs" / "support-records.md"
    support_path.parent.mkdir(parents=True)
    # Seed the sandbox copy with the target 950 0.30.0.post2 row in `prepared`
    # state so promotion and partial-platform non-promotion tests stay valid
    # after the live support ledger promotes to `published`.
    seeded_support = SUPPORT_RECORDS.read_text(encoding="utf-8").replace(
        "| cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | published |",
        "| cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | prepared |",
    )
    support_path.write_text(seeded_support, encoding="utf-8")

    matrix = {
        "repository": "gpustack/runner",
        "build_jobs": jobs,
        "manifest_jobs": {},
    }
    for job in jobs:
        matrix["manifest_jobs"].setdefault(job["tag"], []).append(job["platform_tag"])

    matrix_path = tmp_path / "matrix.json"
    matrix_path.write_text(json.dumps(matrix), encoding="utf-8")
    context_path = tmp_path / "context.json"
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(sandbox_pack / "collect_dependencies.py"),
            "freeze",
            "--matrix",
            str(matrix_path),
            "--mapping",
            str(sandbox_pack / "dependencies.json"),
            "--workflow-run",
            "900",
            "--source-revision",
            "c" * 40,
            "--output",
            str(context_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    context = json.loads(context_path.read_text(encoding="utf-8"))
    invocation = context["invocation"]

    artifacts = tmp_path / "artifacts"
    registry: dict[str, dict] = {}
    for index, job in enumerate(jobs):
        build = {
            "job": job["platform_tag"],
            "attempt": 1,
            "backend": job["backend"],
            "service": job["service"],
            "image": f"gpustack/runner:{job['platform_tag']}",
            "platform": job["platform"],
            "image_digest": "sha256:" + f"{index + 1:02x}" * 32,
        }
        record = {"invocation": invocation, "build": build}
        receipt = {
            **record,
            "schema_version": 1,
            "status": "succeeded",
            "distributions": probed[job["platform_tag"]],
            "interpreter": "/usr/local/python3.12/bin/python",
            "prefix": "/usr/local/python3.12",
        }
        for prefix, filename, payload in (
            ("builds", "build.json", record),
            ("dependencies", "receipt.json", receipt),
        ):
            dest = artifacts / f"{prefix}-{job['platform_tag']}"
            dest.mkdir(parents=True)
            (dest / filename).write_text(json.dumps(payload), encoding="utf-8")

        manifest = registry.setdefault(
            f"gpustack/runner:{job['tag']}",
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [],
            },
        )
        manifest["manifests"].append(
            {
                "digest": build["image_digest"],
                "platform": {
                    "os": "linux",
                    "architecture": job["platform"].split("/")[1],
                },
            },
        )

    published = {
        "invocation": invocation,
        "manifests": {
            tag: "sha256:"
            + hashlib.sha256(
                json.dumps(registry[f"gpustack/runner:{tag}"]).encode(),
            ).hexdigest()
            for tag in matrix["manifest_jobs"]
        },
    }
    (tmp_path / "manifests.json").write_text(json.dumps(published), encoding="utf-8")
    (tmp_path / "registry.json").write_text(json.dumps(registry), encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "assert sys.argv[1:5] == ['buildx', 'imagetools', 'inspect', '--raw']\n"
        "with open(os.environ['FAKE_REGISTRY']) as source:\n"
        "    registry = json.load(source)\n"
        "sys.stdout.write(json.dumps(registry[sys.argv[5]]))\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    return sandbox_pack, artifacts


def test_post_op_matrix_expands_all_four_950_jobs(tmp_path):
    assert POST_OP_MATRIX.is_file()
    raw_matrix = yaml.safe_load(POST_OP_MATRIX.read_text(encoding="utf-8"))
    rules = raw_matrix.get("rules") or []
    assert len(rules) == 2
    assert all("flavor" not in rule for rule in rules)

    result, output = _expand_post_op(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    jobs = output["build_jobs"]
    assert len(jobs) == 4
    by_key = {(job["service_version"], job["platform"]): job for job in jobs}
    assert set(by_key) == {
        ("0.30.0", "linux/amd64"),
        ("0.30.0", "linux/arm64"),
        ("0.32.0", "linux/amd64"),
        ("0.32.0", "linux/arm64"),
    }

    expected_by_version = {
        "0.30.0": {
            "CANN_VERSION": "9.2.1",
            "CANN_ARCHS": "950",
            "PYTHON_VERSION": "3.12",
            "VLLM_VERSION": "0.30.0",
            "CANN_BASE_IMAGE": "quay.io/ascend/vllm-ascend:v0.30.0.post2-a5-openeuler",
            "VLLM_LMCACHE_VERSION": "0.4.4",
            "VLLM_LMCACHE_ASCEND_VERSION": "0.5.6",
            "VLLM_MOONCAKE_VERSION": "0.3.11.post1",
            "VLLM_ROUTER_VERSION": "0.1.17",
            "VLLM_HIXL_COMMIT": "60dbe9d1d7d9a7eef04bc3dbf84edbad2188230a",
        },
        "0.32.0": {
            "CANN_VERSION": "9.2.1",
            "CANN_ARCHS": "950",
            "PYTHON_VERSION": "3.12",
            "VLLM_VERSION": "0.32.0",
            "CANN_BASE_IMAGE": "quay.io/ascend/vllm-ascend:v0.32.0rc1-a5-openeuler",
            "VLLM_LMCACHE_VERSION": "",
            "VLLM_LMCACHE_ASCEND_VERSION": "",
            "VLLM_MOONCAKE_VERSION": "0.3.14",
            "VLLM_ROUTER_VERSION": "0.1.17",
            "VLLM_HIXL_COMMIT": "60dbe9d1d7d9a7eef04bc3dbf84edbad2188230a",
        },
    }

    for (version, platform), job in by_key.items():
        assert job["backend"] == "cann"
        assert job["backend_version"] == "9.2"
        assert job["original_backend_version"] == "9.2.1"
        assert job["backend_variant"] == "950"
        assert job["service"] == "vllm"
        assert job["flavor"] == ""
        assert job["tag"] == f"cann9.2-950-vllm{version}"
        os_name, arch = platform.split("/", 1)
        assert job["platform_tag"] == f"cann9.2-950-vllm{version}-{os_name}-{arch}"
        args = _rule_args_map(job)
        for key, expected_val in expected_by_version[version].items():
            assert args[key] == expected_val

    assert output["manifest_jobs"] == {
        "cann9.2-950-vllm0.30.0": [
            "cann9.2-950-vllm0.30.0-linux-amd64",
            "cann9.2-950-vllm0.30.0-linux-arm64",
        ],
        "cann9.2-950-vllm0.32.0": [
            "cann9.2-950-vllm0.32.0-linux-amd64",
            "cann9.2-950-vllm0.32.0-linux-arm64",
        ],
    }


def test_post_op_resolve_dockerfile_resolves_without_flavor():
    bash_bin = shutil.which("bash") or "/bin/bash"
    resolved = subprocess.run(  # noqa: S603
        [
            bash_bin,
            str(PACK_DIR / "resolve_dockerfile.sh"),
            str(PACK_DIR),
            "cann",
            "vllm",
            POST_OP_NAME,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert resolved.returncode == 0, resolved.stderr
    assert Path(resolved.stdout.strip()) == POST_OP_DOCKERFILE

    bad_flavor = subprocess.run(  # noqa: S603
        [
            bash_bin,
            str(PACK_DIR / "resolve_dockerfile.sh"),
            str(PACK_DIR),
            "cann",
            "vllm",
            POST_OP_NAME,
            "openeuler",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_flavor.returncode != 0
    assert "Dockerfile not found" in bad_flavor.stderr


def test_post_op_dockerfile_static_invariants(tmp_path):
    text = POST_OP_DOCKERFILE.read_text(encoding="utf-8")
    instructions = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )

    stages = list(FROM_RE.finditer(instructions))
    assert [m[2] for m in stages] == [
        "vllm-build",
        "vllm-build-omni",
        "vllm-build-hixl",
        "vllm",
    ]
    assert "ARG VLLM_OMNI_COMMIT=" in instructions

    for forbidden in (
        "apt-get",
        "dpkg",
        "update-alternatives",
        "DEBIAN_FRONTEND",
        "DEPENDENCY_PACKAGES",
        "probe_dependencies.sh",
        "/etc/gpustack-runner/dependencies.json",
        "from=shared",
        "-linux-gnu/libjemalloc.so.2",
    ):
        assert forbidden not in instructions, f"unexpected token: {forbidden}"

    assert "--disablerepo='*source*,*debuginfo*'" in instructions
    assert "--setopt=install_weak_deps=False" in instructions
    assert "--setopt=max_parallel_downloads=10" in instructions
    assert instructions.count("dnf install -y") == 1
    for rpm in (
        "pkgconf",
        "glibc-all-langpacks",
        "glibc-locale-source",
        "jemalloc",
        "gzip",
        "rdma-core",
        "librdmacm-utils",
        "infiniband-diags",
        "bind-utils",
        "procps-ng",
        "ninja-build",
        "ccache",
        "htop",
    ):
        assert rpm in instructions

    assert "/usr/bin/ffmpeg" in instructions
    assert "/usr/bin/ffprobe" in instructions
    assert "ffmpeg -version && ffprobe -version" in instructions
    assert "/workspace/patches/vllm_omni/${VLLM_VERSION}" in instructions

    for absent_tool in ("tini", "aria2", "git-lfs", "ifstat"):
        assert absent_tool in text

    assert (
        "93dcc18adc78c65a028a84799ecf8ad40c936fdfc5f2a57b1acda5a8117fa82c"
        in instructions
    )
    assert (
        "07952557df20bfd2a95f9bef198b445e006171969499a1d361bd9e6f8e5e0e81"
        in instructions
    )
    assert "/usr/bin/tini" in instructions
    assert "sha256sum -c -" in instructions

    assert "sys.prefix" in instructions
    assert 'sysconfig.get_path("purelib")' in instructions
    assert 'sysconfig.get_path("platlib")' in instructions

    assert "3c4a9da4a0e81faa47dcc1c8e11db63ec7ff6231" in instructions
    assert "/workspace/patches/hixl/*.patch" in instructions
    assert "HIXL_DATADIST_MISMATCH" in instructions
    assert "/tmp/hixl-host/libcann_hixl.so" in instructions  # noqa: S108

    assert "vllm-router==${VLLM_ROUTER_VERSION}" in instructions
    assert "command -v vllm-router >/dev/null" in instructions
    assert "ray[client]>=2.47.1,<=2.48.0" in instructions
    assert "ray[default]>=2.47.1,<=2.48.0" in instructions
    assert "lmcache==${VLLM_LMCACHE_VERSION}" in instructions
    assert "mooncake-transfer-engine-npu==${VLLM_MOONCAKE_VERSION}" in instructions
    assert "/usr/lib64/libjemalloc.so.2" in instructions
    assert "LD_PRELOAD=/usr/lib64/libjemalloc.so.2" in instructions
    assert "/workspace/patches/vllm/${VLLM_VERSION}" in instructions
    assert "/workspace/patches/vllm_ascend/*.patch" in instructions
    assert "--batch --fuzz=0 -p1" in instructions

    for pkg in ("librosa", "soundfile", "mistral_common[audio]", "fastokens==0.2.0"):
        assert pkg in instructions
    assert "fastokens==0.3.6" not in instructions

    tail = instructions[stages[-1].end() :]
    assert "WORKDIR /" in tail
    assert 'ENTRYPOINT [ "tini", "--" ]' in tail

    # Confirm 310p skip in vllm-build-hixl works cleanly and fails closed for 950 without network.
    stage_script = (
        text.split("FROM vllm-build AS vllm-build-hixl\n", 1)[1]
        .split("<<EOF\n", 1)[1]
        .split("\nEOF", 1)[0]
    )
    output_dir = tmp_path / "output"
    isolated_script = (
        "source() { :; }; curl() { return 87; };\n"
        + stage_script.replace("/output", str(output_dir)).replace(
            "/tmp/hixl",  # noqa: S108
            str(tmp_path / "hixl"),
        )
    )
    skip_res = subprocess.run(  # noqa: S603
        ["bash", "-eo", "pipefail", "-c", isolated_script],  # noqa: S607
        env={**os.environ, "CANN_ARCHS": "310p"},
        capture_output=True,
        check=False,
    )
    assert skip_res.returncode == 0
    assert output_dir.is_dir()
    assert not list(output_dir.iterdir())

    build_res = subprocess.run(  # noqa: S603
        ["bash", "-eo", "pipefail", "-c", isolated_script],  # noqa: S607
        env={**os.environ, "CANN_ARCHS": "950"},
        capture_output=True,
        check=False,
    )
    assert build_res.returncode != 0
    assert not list(output_dir.iterdir())


def test_openeuler_dockerfiles_avoid_archive_mode_localedef():
    for dockerfile_path in (
        PACK_DIR / "cann/Dockerfile.vllm.openeuler",
        POST_OP_DIR / "cann/Dockerfile.vllm",
    ):
        text = dockerfile_path.read_text(encoding="utf-8")
        instructions = "\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("#")
        )
        assert "localedef -i en_US" not in text, (
            f"{dockerfile_path} must not invoke archive-mode localedef on openEuler"
        )
        assert (
            "localedef --no-archive -i en_US -c -f UTF-8 /usr/lib/locale/en_US.utf8"
            in text
        )
        assert "locale -a | grep -qiE '^en_US\\.utf-?8$'" in text
        assert "--disablerepo='*source*,*debuginfo*'" in instructions
        assert "--setopt=max_parallel_downloads=10" in instructions
        assert instructions.count("dnf install -y") == 1
        dnf_block = instructions.split("dnf install -y", 1)[1].split("\n\n", 1)[0]
        assert "ffmpeg" not in dnf_block, (
            f"{dockerfile_path} must use static ffmpeg instead of openEuler ffmpeg RPM"
        )
        assert (
            "bfe8a8fc511530457b528c48d77b5737527b504a3797a9bc4866aeca69c2dffa"
            in instructions
        )
        assert (
            "754a678672298bc68156adff58aa7385a592c2b30b1d0ae8750c45c915c4bac0"
            in instructions
        )
        assert "ffmpeg -version && ffprobe -version" in instructions
        assert 'uv pip install pyyaml "setuptools>=77.0.3,<81.0.0"' in instructions
        omni_build = instructions.split("FROM vllm-build AS vllm-build-omni", 1)[
            1
        ].split("FROM vllm-build AS vllm-build-hixl", 1)[0]
        assert "set -eo pipefail" in omni_build
        install_omni = instructions.split("from=vllm-build-omni", 1)[1].split(
            "\nEOF",
            1,
        )[0]
        assert 'if [[ -z "${VLLM_OMNI_COMMIT}" ]]; then' in install_omni
        assert 'if [[ "${#omni_wheels[@]}" -eq 0 ]]; then' in install_omni
        assert "exit 1" in install_omni

    matrix = yaml.safe_load((PACK_DIR / "matrix.yaml").read_text(encoding="utf-8"))
    rules_950 = [
        r
        for r in matrix["rules"]
        if r.get("backend") == "cann"
        and "vllm" in (r.get("services") or [])
        and "CANN_ARCHS=950" in (r.get("args") or [])
    ]
    assert len(rules_950) == 1
    assert "VLLM_OMNI_COMMIT=" not in (rules_950[0].get("args") or [])


def test_install_omni_fails_closed_when_commit_set_but_wheel_missing(tmp_path):
    for dockerfile_path in (
        PACK_DIR / "cann/Dockerfile.vllm.openeuler",
        POST_OP_DIR / "cann/Dockerfile.vllm",
    ):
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


def test_install_omni_deduplicates_gui_opencv_to_base_headless(tmp_path):
    for dockerfile_path in (
        PACK_DIR / "cann/Dockerfile.vllm.openeuler",
        POST_OP_DOCKERFILE,
        PACK_DIR / "cann/Dockerfile.vllm",
    ):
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
    for dockerfile_path in (
        PACK_DIR / "cann/Dockerfile.vllm.openeuler",
        POST_OP_DOCKERFILE,
        PACK_DIR / "cann/Dockerfile.vllm",
    ):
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
    for dockerfile_path in (
        PACK_DIR / "cann/Dockerfile.vllm.openeuler",
        POST_OP_DOCKERFILE,
        PACK_DIR / "cann/Dockerfile.vllm",
    ):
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


def _apply_patch(
    tmp_path: Path,
    patch_path: Path,
    rel_target: str,
    content: str,
) -> subprocess.CompletedProcess:
    target = tmp_path / rel_target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return subprocess.run(  # noqa: S603
        ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch_path)],  # noqa: S607
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


def _vllm_0300_preimage() -> str:
    return (
        "\n" * 169
        + "def _get_reserved_port_range() -> range:\n"
        + "    return range(dp_master_port, dp_master_port + 10)\n\n\n"
        + "def get_open_port() -> int:\n"
        + '    """\n'
        + "    Get an open port for the vLLM process to listen on.\n"
        + "    An edge case to handle, is when we run data parallel,\n"
        + "    we need to avoid ports that are potentially used by\n"
        + "    the data parallel master process.\n"
        + "    Right now we reserve 10 ports for the data parallel master\n"
        + "    process. Currently it uses 2 ports.\n"
        + '    """\n'
        + "    reserved_port_range = _get_reserved_port_range()\n"
        + "    port = _get_open_port()\n"
        + "    if port in reserved_port_range:\n"
        + "        port = _get_open_port(start_port=reserved_port_range.stop, max_attempts=1000)\n"
        + "    return port\n\n\n"
        + "def get_open_ports_list(count: int = 5) -> list[int]:\n"
        + "    return []\n"
    )


def _vllm_0320_preimage() -> str:
    return (
        "\n" * 187
        + "def _get_reserved_port_range() -> range:\n"
        + "    return range(dp_master_port, dp_master_port + 10)\n\n\n"
        + "def get_open_port() -> int:\n"
        + '    """Get an open port for the vLLM process to listen on.\n'
        + "    An edge case to handle, is when we run data parallel,\n"
        + "    we need to avoid ports that are potentially used by\n"
        + "    the data parallel master process.\n"
        + "    Right now we reserve 10 ports for the data parallel master\n"
        + "    process. Currently it uses 2 ports.\n"
        + '    """\n'
        + "    reserved_port_range = _get_reserved_port_range()\n"
        + "    port = _get_open_port()\n"
        + "    if port in reserved_port_range:\n"
        + "        port = _get_open_port(start_port=reserved_port_range.stop, max_attempts=1000)\n"
        + "    return port\n\n\n"
        + "def get_open_ports_list(count: int = 5) -> list[int]:\n"
        + "    return []\n"
    )


def _patch_change_lines(patch_path: Path) -> list[str]:
    return [
        line
        for line in patch_path.read_text(encoding="utf-8").splitlines()
        if (line.startswith("+") and not line.startswith("+++"))
        or (line.startswith("-") and not line.startswith("---"))
    ]


def _assert_non_eof_hunks_have_symmetric_context(patch_path: Path) -> None:
    lines = patch_path.read_text(encoding="utf-8").splitlines()
    hunks: list[list[str]] = []
    for line in lines:
        if line.startswith("@@ "):
            hunks.append([])
        elif hunks and not line.startswith("diff --git "):
            hunks[-1].append(line)
    # GNU patch --fuzz=0 treats any hunk with trailing context < leading context as EOF-anchored.
    for idx, hunk in enumerate(hunks, 1):
        leading = 0
        for line in hunk:
            if line.startswith(("+", "-")):
                break
            leading += 1
        trailing = 0
        for line in reversed(hunk):
            if line.startswith(("+", "-")):
                break
            trailing += 1
        assert trailing >= leading, (
            f"{patch_path} hunk #{idx} has {trailing} trailing < {leading} leading context lines"
        )


def test_vendored_patches_apply_cleanly_and_reject_cross_version_mismatch(tmp_path):
    if shutil.which("patch") is None:
        pytest.skip("patch utility is required")

    patches_root = POST_OP_DIR / "cann" / "patches"
    hixl_patch = patches_root / "hixl" / "001_channel_generation.patch"
    ascend_patch = patches_root / "vllm_ascend" / "001_remote_host_port.patch"
    vllm_030_patch = patches_root / "vllm" / "0.30.0" / "001_wrong_dp_ray.patch"
    vllm_032_patch = patches_root / "vllm" / "0.32.0" / "001_wrong_dp_ray.patch"
    omni_030_wrong = patches_root / "vllm_omni" / "0.30.0" / "001_wrong_patch.patch"
    omni_030_humming = (
        patches_root / "vllm_omni" / "0.30.0" / "002_remove_humming_stub.patch"
    )
    omni_032_wrong = patches_root / "vllm_omni" / "0.32.0" / "001_wrong_patch.patch"
    omni_032_humming = (
        patches_root / "vllm_omni" / "0.32.0" / "002_remove_humming_stub.patch"
    )

    for path in (
        hixl_patch,
        ascend_patch,
        vllm_030_patch,
        vllm_032_patch,
        omni_030_wrong,
        omni_030_humming,
        omni_032_wrong,
        omni_032_humming,
    ):
        assert path.is_file(), f"missing vendored patch: {path}"
        _assert_non_eof_hunks_have_symmetric_context(path)

    assert (
        hixl_patch.read_bytes()
        == (PACK_DIR / "cann/patches/hixl/001_channel_generation.patch").read_bytes()
    )
    assert (
        ascend_patch.read_bytes()
        == (
            PACK_DIR / "cann/patches/vllm_ascend/001_remote_host_port.patch"
        ).read_bytes()
    )
    assert _patch_change_lines(vllm_032_patch) == _patch_change_lines(
        PACK_DIR / "cann/patches/vllm/001_wrong_dp_ray.patch",
    )

    hixl_source = (
        "\n" * 11
        + "#include <atomic>\n#include <cinttypes>\n#include <iostream>\n"
        + "\n" * 26
        + "std::atomic<uint64_t> g_next_server_channel_index{0UL};\n\n"
    )
    res_hixl = _apply_patch(
        tmp_path / "hixl",
        hixl_patch,
        "src/hixl/cs/hixl_cs_server.cc",
        hixl_source,
    )
    assert res_hixl.returncode == 0, res_hixl.stdout + res_hixl.stderr

    ascend_source = (
        "\n" * 3971
        + "        if remote_multi_nodes_meta_mapping is None:\n"
        + "            return remote_host, remote_engine_id\n\n"
        + "        kv_port = self.vllm_config.kv_transfer_config.kv_port\n"
        + "        rank = str(remote_handshake_port - kv_port)\n"
        + "        info = remote_multi_nodes_meta_mapping.get(rank)\n"
    )
    res_ascend = _apply_patch(
        tmp_path / "ascend",
        ascend_patch,
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py",
        ascend_source,
    )
    assert res_ascend.returncode == 0, res_ascend.stdout + res_ascend.stderr

    res_030 = _apply_patch(
        tmp_path / "vllm_030",
        vllm_030_patch,
        "vllm/utils/network_utils.py",
        _vllm_0300_preimage(),
    )
    assert res_030.returncode == 0, res_030.stdout + res_030.stderr
    assert "start_port=_next_port, max_attempts=1000" in (
        tmp_path / "vllm_030/vllm/utils/network_utils.py"
    ).read_text(encoding="utf-8")

    res_032 = _apply_patch(
        tmp_path / "vllm_032",
        vllm_032_patch,
        "vllm/utils/network_utils.py",
        _vllm_0320_preimage(),
    )
    assert res_032.returncode == 0, res_032.stdout + res_032.stderr
    assert "start_port=_next_port" in (
        tmp_path / "vllm_032/vllm/utils/network_utils.py"
    ).read_text(encoding="utf-8")

    # Negative cross-version mismatch: 0.32.0 patch must fail with --fuzz=0 on 0.30.0 source and vice versa.
    mismatch_32_on_30 = _apply_patch(
        tmp_path / "mismatch_32_on_30",
        vllm_032_patch,
        "vllm/utils/network_utils.py",
        _vllm_0300_preimage(),
    )
    assert mismatch_32_on_30.returncode != 0

    mismatch_30_on_32 = _apply_patch(
        tmp_path / "mismatch_30_on_32",
        vllm_030_patch,
        "vllm/utils/network_utils.py",
        _vllm_0320_preimage(),
    )
    assert mismatch_30_on_32.returncode != 0


def test_prepare_python_shadows_system_python_behind_py3_dir(tmp_path):
    """Post-op Prepare Python must create ${py3_dir}/python even when /usr/bin/python exists."""
    text = POST_OP_DOCKERFILE.read_text(encoding="utf-8")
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


def test_post_op_targets_match_real_runner_catalog_entries(tmp_path):
    """Every expanded post-op job must match exactly one released entry in runner.py.json."""
    catalog = json.loads(
        (REPO_ROOT / "gpustack_runner" / "runner.py.json").read_text(encoding="utf-8"),
    )
    result, output = _expand_post_op(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    for job in output["build_jobs"]:
        image = f"gpustack/runner:{job['tag']}"
        matches = [
            entry
            for entry in catalog
            if entry["docker_image"] == image and entry["platform"] == job["platform"]
        ]
        assert len(matches) == 1, (
            f"expected 1 catalog row for {image} ({job['platform']})"
        )
        assert matches[0]["original_backend_version"] == "9.2.1"


def test_support_records_and_post_op_readme_ledger():
    readme_text = POST_OP_README.read_text(encoding="utf-8")
    expected_entry = (
        "- [x] 2026-12-13: Rebuild vLLM 0.30.0 (vllm-ascend 0.30.0.post2) and 0.32.0 "
        "(vllm-ascend 0.32.0rc1) for CANN 9.2 950 (A5) on openEuler 24.03 base images."
    )
    assert expected_entry in readme_text

    support_lines = SUPPORT_RECORDS.read_text(encoding="utf-8").splitlines()
    target_prefix = (
        "| cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 |"
    )
    matching_rows = [
        (idx, line)
        for idx, line in enumerate(support_lines)
        if line.startswith(target_prefix)
    ]
    assert len(matching_rows) == 1
    target_idx, target_row = matching_rows[0]
    assert target_row in {
        f"{target_prefix} prepared |",
        f"{target_prefix} published |",
    }
    existing_92_a3 = "| cann | 9.2 | vllm | a3 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | published |"
    assert existing_92_a3 in support_lines
    assert target_idx == support_lines.index(existing_92_a3) - 1
    assert (
        "| cann | 9.2 | vllm | 950 | 0.32.0 | 0.32.0rc1 | linux/amd64, linux/arm64 | published |"
        in support_lines
    )


@pytest.mark.skipif(
    shutil.which("yq") is None or shutil.which("jq") is None,
    reason="merge_runner.sh needs yq and jq",
)
def test_sandbox_merge_and_support_promotion_dual_platform(tmp_path):
    expand_res, expanded = _expand_post_op(tmp_path / "expand")
    assert expand_res.returncode == 0, expand_res.stdout + expand_res.stderr
    jobs = expanded["build_jobs"]

    probed = {}
    for job in jobs:
        if job["service_version"] == "0.30.0":
            probed[job["platform_tag"]] = {
                "vllm": "0.30.0+empty",
                "vllm-ascend": "0.30.0.post2",
                "vllm-router": "0.1.17",
                "lmcache": "0.4.4",
                "lmcache-ascend": "0.5.6",
                "mooncake-transfer-engine-npu": "0.3.11.post1",
            }
        else:
            probed[job["platform_tag"]] = {
                "vllm": "0.32.0+empty",
                "vllm-ascend": "0.32.0rc1",
                "vllm-router": "0.1.17",
                "mooncake-transfer-engine-npu": "0.3.14",
            }

    sandbox_pack, artifacts = _seed_sandbox(tmp_path / "sandbox", jobs, probed)
    merge_res = subprocess.run(  # noqa: S603
        ["bash", str(sandbox_pack / "merge_runner.sh")],  # noqa: S607
        env={
            "PATH": f"{tmp_path / 'sandbox' / 'bin'}:{Path(sys.executable).parent}:{os.environ['PATH']}",
            "INPUT_WORKSPACE": str(sandbox_pack),
            "INPUT_TEMPDIR": str(tmp_path / "sandbox"),
            "INPUT_POST_OPERATION": POST_OP_NAME,
            "INPUT_CONTEXT": (tmp_path / "sandbox" / "context.json").read_text(
                encoding="utf-8",
            ),
            "INPUT_DEPENDENCIES_FILE": str(sandbox_pack / "dependencies.json"),
            "INPUT_DEPENDENCIES_DIR": str(artifacts),
            "INPUT_MANIFESTS_FILE": str(tmp_path / "sandbox" / "manifests.json"),
            "FAKE_REGISTRY": str(tmp_path / "sandbox" / "registry.json"),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert merge_res.returncode == 0, merge_res.stdout + merge_res.stderr

    merged = json.loads(
        (tmp_path / "sandbox" / "gpustack_runner" / "runner.py.json").read_text(
            encoding="utf-8",
        ),
    )
    assert len(merged) == 5
    for row in merged:
        assert "flavor" not in row
        assert row["original_backend_version"] == "9.2.1"

    updated_030 = [
        row
        for row in merged
        if row["docker_image"] == "gpustack/runner:cann9.2-950-vllm0.30.0"
    ]
    assert len(updated_030) == 2
    for row in updated_030:
        assert row["dependencies"]["vllm-ascend"] == "0.30.0.post2"
        assert row["dependencies"]["vllm-router"] == "0.1.17"
        assert row["dependencies"]["lmcache"] == "0.4.4"
        assert row["dependencies"]["lmcache-ascend"] == "0.5.6"

    updated_032 = [
        row
        for row in merged
        if row["docker_image"] == "gpustack/runner:cann9.2-950-vllm0.32.0"
    ]
    assert len(updated_032) == 2
    for row in updated_032:
        assert row["dependencies"]["vllm-ascend"] == "0.32.0rc1"
        assert row["dependencies"]["vllm-router"] == "0.1.17"
        assert "lmcache" not in row["dependencies"]

    promoted_support = (tmp_path / "sandbox" / "docs" / "support-records.md").read_text(
        encoding="utf-8",
    )
    assert (
        "| cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | published |"
        in promoted_support
    )
    assert (
        "| cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | prepared |"
        not in promoted_support
    )


@pytest.mark.skipif(
    shutil.which("yq") is None or shutil.which("jq") is None,
    reason="merge_runner.sh needs yq and jq",
)
def test_sandbox_partial_platform_receipt_does_not_promote_support(tmp_path):
    expand_res, expanded = _expand_post_op(
        tmp_path / "expand",
        tag="cann9.2-950-vllm0.30.0-linux-amd64",
    )
    assert expand_res.returncode == 0, expand_res.stdout + expand_res.stderr
    jobs = expanded["build_jobs"]
    assert len(jobs) == 1
    assert jobs[0]["platform"] == "linux/amd64"

    probed = {
        jobs[0]["platform_tag"]: {
            "vllm": "0.30.0+empty",
            "vllm-ascend": "0.30.0.post2",
            "vllm-router": "0.1.17",
        },
    }
    sandbox_pack, artifacts = _seed_sandbox(tmp_path / "sandbox", jobs, probed)
    merge_res = subprocess.run(  # noqa: S603
        ["bash", str(sandbox_pack / "merge_runner.sh")],  # noqa: S607
        env={
            "PATH": f"{tmp_path / 'sandbox' / 'bin'}:{Path(sys.executable).parent}:{os.environ['PATH']}",
            "INPUT_WORKSPACE": str(sandbox_pack),
            "INPUT_TEMPDIR": str(tmp_path / "sandbox"),
            "INPUT_POST_OPERATION": POST_OP_NAME,
            "INPUT_CONTEXT": (tmp_path / "sandbox" / "context.json").read_text(
                encoding="utf-8",
            ),
            "INPUT_DEPENDENCIES_FILE": str(sandbox_pack / "dependencies.json"),
            "INPUT_DEPENDENCIES_DIR": str(artifacts),
            "INPUT_MANIFESTS_FILE": str(tmp_path / "sandbox" / "manifests.json"),
            "FAKE_REGISTRY": str(tmp_path / "sandbox" / "registry.json"),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert merge_res.returncode == 0, merge_res.stdout + merge_res.stderr

    merged = json.loads(
        (tmp_path / "sandbox" / "gpustack_runner" / "runner.py.json").read_text(
            encoding="utf-8",
        ),
    )
    for row in merged:
        assert "flavor" not in row
        assert row["original_backend_version"] == "9.2.1"

    support_text = (tmp_path / "sandbox" / "docs" / "support-records.md").read_text(
        encoding="utf-8",
    )
    assert (
        "| cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | prepared |"
        in support_text
    )
    assert (
        "| cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | published |"
        not in support_text
    )
