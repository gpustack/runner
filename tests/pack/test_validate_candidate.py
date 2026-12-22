"""Behavior tests for .auto-sync/checks/validate_candidate.py and workflow linting."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from packaging.version import Version

# Subprocess calls invoke fixed git and bash binaries on temporary candidate directories.
# ruff: noqa: S603

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / ".auto-sync" / "checks" / "validate_candidate.py"
LINT_WORKFLOWS_PATH = REPO_ROOT / ".auto-sync" / "checks" / "lint_workflows.py"
SCRIPT_PATH = REPO_ROOT / ".auto-sync" / "checks" / "validate_candidate.sh"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    prev_dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev_dont_write_bytecode
    return module


vc_mod = _load_module("validate_candidate", MODULE_PATH)
lint_workflows = _load_module("lint_workflows", LINT_WORKFLOWS_PATH)

CANDIDATE_COPY_PATHS = (
    ".auto-sync",
    "README.md",
    "docs",
    "gpustack_runner",
    "pack",
)
LARGE_FIXTURE_THRESHOLD_BYTES = 1_048_576


def _copy_fixture_file(src: str, dst: str) -> str:
    src_path = Path(src)
    dst_path = Path(dst)
    if src_path.stat().st_size > LARGE_FIXTURE_THRESHOLD_BYTES:
        dst_path.write_bytes(b"placeholder\n")
        return dst
    return shutil.copy2(src, dst)


def _ignore_copy(_src: str, names: list[str]) -> set[str]:
    return {name for name in names if name in {"__pycache__", ".DS_Store"}}


def _build_candidate_workspace(tmp_path: Path, *, with_git: bool = True) -> Path:
    cand = tmp_path / "candidate"
    cand.mkdir()
    for rel in CANDIDATE_COPY_PATHS:
        src = REPO_ROOT / rel
        dst = cand / rel
        if src.is_dir():
            shutil.copytree(
                src,
                dst,
                symlinks=False,
                ignore=_ignore_copy,
                copy_function=_copy_fixture_file,
            )
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            _copy_fixture_file(str(src), str(dst))

    if with_git:
        git_bin = shutil.which("git")
        assert git_bin is not None
        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test Bot",
            "GIT_AUTHOR_EMAIL": "bot@gpustack.ai",
            "GIT_COMMITTER_NAME": "Test Bot",
            "GIT_COMMITTER_EMAIL": "bot@gpustack.ai",
        }
        subprocess.run([git_bin, "init", "-q"], cwd=cand, env=git_env, check=True)
        subprocess.run([git_bin, "add", "-A"], cwd=cand, env=git_env, check=True)
        subprocess.run(
            [git_bin, "commit", "-q", "-m", "baseline"],
            cwd=cand,
            env=git_env,
            check=True,
        )
    return cand


@pytest.fixture(scope="module")
def baseline_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("candidate_template")
    return _build_candidate_workspace(base, with_git=True)


def _clone_candidate(template: Path, tmp_path: Path) -> Path:
    cand = tmp_path / "candidate"
    shutil.copytree(template, cand, symlinks=True)
    return cand


def _replace_once(text: str, old: str, new: str) -> str:
    assert old in text, f"expected substring not found: {old!r}"
    return text.replace(old, new, 1)


SYNTH_VLLM_VERSION = "1.0.0"
SYNTH_VLLM_ASCEND_VERSION = "1.0.0rc1"
SYNTH_SGLANG_VERSION = "2.0.0"
SYNTH_TORCH_VERSION = "2.10.0"
SYNTH_RAY_VERSION = "2.56.1"
SYNTH_CANN_RAY_SPEC = ">=2.47.1,<=2.48.0"
SYNTH_FASTOKENS_VERSION = "0.3.6"
SYNTH_LMCACHE_VERSION = "0.5.7"
SYNTH_MOONCAKE_VERSION = "0.3.14"
SYNTH_ROUTER_VERSION = "0.1.17"
SYNTH_HIXL_COMMIT = "1234567890abcdef1234567890abcdef12345678"
SYNTH_OMNI_COMMIT = "abcdef1234567890abcdef1234567890abcdef12"
SYNTH_SOURCE_URL = "https://github.com/gpustack/runner/releases/tag/v1.0.0"


def _write_text(root: Path, rel: str, content: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _build_synthetic_candidate_workspace(
    tmp_path: Path,
    *,
    with_git: bool = True,
) -> Path:
    """Build a minimal, self-contained candidate workspace for rule behavior tests."""
    cand = tmp_path / "synthetic_candidate"
    cand.mkdir()

    # Copy only the packaging helper scripts exercised by validate_candidate.py.
    for script_rel in (
        "pack/resolve_dockerfile.sh",
        "pack/expand_matrix.sh",
        "pack/promote_support.py",
    ):
        src = REPO_ROOT / script_rel
        dst = cand / script_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    _write_text(
        cand,
        ".auto-sync/taskpack.yaml",
        yaml.safe_dump(
            {
                "apiVersion": "loopwright.dev/v1alpha1",
                "kind": "Taskpack",
                "metadata": {"name": "auto-sync"},
                "spec": {
                    "scope": {
                        "writable": [
                            ".auto-sync/proposal.json",
                            "pack/matrix.yaml",
                            "pack/cuda/**",
                            "pack/rocm/**",
                            "pack/cann/**",
                            "docs/support-records.md",
                            "docs/supported-runners.md",
                            "README.md",
                        ],
                        "protected": [
                            ".claude/**",
                            "AGENTS.md",
                            "pack/cuda/Dockerfile.voxbox",
                            "pack/cann/Dockerfile.mindie",
                            "pack/cann/patches/hixl/**",
                        ],
                    },
                    "instructions": [".auto-sync/instructions.md"],
                    "proposal": {"path": ".auto-sync/proposal.json"},
                    "memory": {"directory": ".auto-sync/memory"},
                    "verification": {
                        "localChecks": [
                            {
                                "id": "runner-static-checks",
                                "implementation": "command.v1",
                                "parameters": {
                                    "script": ".auto-sync/checks/validate_candidate.sh",
                                },
                            },
                        ],
                    },
                },
            },
            sort_keys=False,
        ),
    )
    _write_text(cand, ".auto-sync/instructions.md", "# Synthetic instructions\n")
    _write_text(
        cand,
        ".auto-sync/checks/validate_candidate.sh",
        "#!/usr/bin/env bash\nexit 0\n",
    )
    _write_text(
        cand,
        ".auto-sync/digests.lock.json",
        json.dumps(
            {
                "version": 1,
                "taskpack": "auto-sync",
                "entries": [
                    {
                        "path": ".auto-sync/checks",
                        "kind": "directory",
                        "sha256": _compute_lock_entry_sha256(
                            cand,
                            ".auto-sync/checks",
                            "directory",
                        ),
                    },
                    {
                        "path": ".auto-sync/instructions.md",
                        "kind": "file",
                        "sha256": _compute_lock_entry_sha256(
                            cand,
                            ".auto-sync/instructions.md",
                            "file",
                        ),
                    },
                ],
            },
            indent=2,
        )
        + "\n",
    )
    _write_text(cand, ".auto-sync/memory/.gitkeep", "")

    proposal = {
        "schema_version": 1,
        "summary": "Synthetic baseline candidate for validator unit tests.",
        "versions": {
            "vllm": f"v{SYNTH_VLLM_VERSION}",
            "sglang": f"v{SYNTH_SGLANG_VERSION}",
            "vllm-ascend": f"v{SYNTH_VLLM_ASCEND_VERSION}",
        },
        "subscriptions": {
            "cuda/vllm": {
                "status": "unchanged",
                "engine_version": SYNTH_VLLM_VERSION,
                "plugin_version": None,
                "reason": "Synthetic baseline cuda/vllm.",
                "packages": [
                    {
                        "name": "ray",
                        "version": SYNTH_RAY_VERSION,
                        "decision": "retain",
                        "reason": "Synthetic stable ray pin.",
                        "sources": [SYNTH_SOURCE_URL],
                    },
                ],
                "patches": [],
                "sources": [SYNTH_SOURCE_URL],
            },
            "cuda/sglang": {
                "status": "unchanged",
                "engine_version": SYNTH_SGLANG_VERSION,
                "plugin_version": None,
                "reason": "Synthetic baseline cuda/sglang.",
                "packages": [],
                "patches": [],
                "sources": [SYNTH_SOURCE_URL],
            },
            "rocm/vllm": {
                "status": "unchanged",
                "engine_version": SYNTH_VLLM_VERSION,
                "plugin_version": None,
                "reason": "Synthetic baseline rocm/vllm.",
                "packages": [],
                "patches": [],
                "sources": [SYNTH_SOURCE_URL],
            },
            "rocm/sglang": {
                "status": "unchanged",
                "engine_version": SYNTH_SGLANG_VERSION,
                "plugin_version": None,
                "reason": "Synthetic baseline rocm/sglang.",
                "packages": [],
                "patches": [],
                "sources": [SYNTH_SOURCE_URL],
            },
            "cann/vllm": {
                "status": "unchanged",
                "engine_version": SYNTH_VLLM_VERSION,
                "plugin_version": SYNTH_VLLM_ASCEND_VERSION,
                "reason": "Synthetic baseline cann/vllm.",
                "packages": [],
                "patches": [],
                "sources": [SYNTH_SOURCE_URL],
            },
            "cann/sglang": {
                "status": "unchanged",
                "engine_version": SYNTH_SGLANG_VERSION,
                "plugin_version": None,
                "reason": "Synthetic baseline cann/sglang.",
                "packages": [],
                "patches": [],
                "sources": [SYNTH_SOURCE_URL],
            },
        },
    }
    _write_text(
        cand,
        ".auto-sync/proposal.json",
        json.dumps(proposal, indent=2) + "\n",
    )

    _write_text(
        cand,
        "pack/prereleases.yaml",
        "packages:\n  - lmcache\n  - lmcache-ascend\n  - vllm-ascend\n  - vllm-omni\n",
    )
    _write_text(
        cand,
        "pack/matrix.yaml",
        yaml.safe_dump(
            {
                "rules": [
                    {
                        "backend": "cann",
                        "flavor": "openeuler",
                        "services": ["vllm"],
                        "args": [
                            "CANN_VERSION=9.3.0",
                            "CANN_ARCHS=950",
                            "PYTHON_VERSION=3.12",
                            f"VLLM_VERSION={SYNTH_VLLM_VERSION}",
                            f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a5-openeuler",
                        ],
                    },
                    {
                        "backend": "cann",
                        "services": ["vllm"],
                        "args": [
                            "CANN_VERSION=9.3.0",
                            "CANN_ARCHS=a3",
                            "PYTHON_VERSION=3.12",
                            f"VLLM_VERSION={SYNTH_VLLM_VERSION}",
                            f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a3",
                        ],
                    },
                    {
                        "backend": "cann",
                        "services": ["vllm"],
                        "args": [
                            "CANN_VERSION=9.3.0",
                            "CANN_ARCHS=910b",
                            "PYTHON_VERSION=3.12",
                            f"VLLM_VERSION={SYNTH_VLLM_VERSION}",
                            f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}",
                        ],
                    },
                    {
                        "backend": "cann",
                        "services": ["vllm"],
                        "args": [
                            "CANN_VERSION=9.3.0",
                            "CANN_ARCHS=310p",
                            "PYTHON_VERSION=3.12",
                            f"VLLM_VERSION={SYNTH_VLLM_VERSION}",
                            f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-310p",
                        ],
                    },
                    {
                        "backend": "cann",
                        "services": ["sglang"],
                        "args": [
                            "CANN_VERSION=9.2.0",
                            "CANN_ARCHS=a3",
                            "PYTHON_VERSION=3.12",
                            f"SGLANG_VERSION={SYNTH_SGLANG_VERSION}",
                            f"SGLANG_BASE_IMAGE=lmsysorg/sglang-npu:v{SYNTH_SGLANG_VERSION}-cann9.2.0-a3",
                        ],
                    },
                    {
                        "backend": "rocm",
                        "services": ["vllm"],
                        "platforms": ["linux/amd64"],
                        "args": [
                            "ROCM_VERSION=10.1.0",
                            f"VLLM_VERSION={SYNTH_VLLM_VERSION}",
                            f"VLLM_BASE_IMAGE=vllm/vllm-openai-rocm:v{SYNTH_VLLM_VERSION}",
                        ],
                    },
                    {
                        "backend": "rocm",
                        "services": ["sglang"],
                        "platforms": ["linux/amd64"],
                        "args": [
                            "ROCM_VERSION=10.0.0",
                            f"SGLANG_VERSION={SYNTH_SGLANG_VERSION}",
                            f"SGLANG_BASE_IMAGE=lmsysorg/sglang-rocm:v{SYNTH_SGLANG_VERSION}-rocm10-mi30x",
                        ],
                    },
                    {
                        "backend": "cuda",
                        "services": ["vllm"],
                        "args": [
                            "CUDA_VERSION=13.2.1",
                            f"VLLM_VERSION={SYNTH_VLLM_VERSION}",
                            f"VLLM_BASE_IMAGE=vllm/vllm-openai:v{SYNTH_VLLM_VERSION}",
                        ],
                    },
                    {
                        "backend": "cuda",
                        "services": ["sglang"],
                        "args": [
                            "CUDA_VERSION=13.0.3",
                            f"SGLANG_VERSION={SYNTH_SGLANG_VERSION}",
                            f"SGLANG_BASE_IMAGE=lmsysorg/sglang:v{SYNTH_SGLANG_VERSION}-cu130",
                        ],
                    },
                ],
            },
            sort_keys=False,
        ),
    )

    _write_text(
        cand,
        "pack/cuda/Dockerfile.vllm",
        f"""ARG PYTHON_VERSION=3.12
ARG CUDA_VERSION=13.2.1
ARG VLLM_BASE_IMAGE=vllm/vllm-openai:v{SYNTH_VLLM_VERSION}
ARG VLLM_VERSION={SYNTH_VLLM_VERSION}
ARG VLLM_TORCH_VERSION={SYNTH_TORCH_VERSION}
ARG VLLM_LMCACHE_VERSION={SYNTH_LMCACHE_VERSION}
ARG VLLM_ROUTER_VERSION={SYNTH_ROUTER_VERSION}

FROM ${{VLLM_BASE_IMAGE}} AS vllm
RUN <<EOF
    RAY_VERSION={SYNTH_RAY_VERSION}
    uv pip install vllm-router==${{VLLM_ROUTER_VERSION}}
    uv pip install ray[client]==${{RAY_VERSION}} ray[default]==${{RAY_VERSION}}
    uv pip install fastokens=={SYNTH_FASTOKENS_VERSION}
EOF
""",
    )
    _write_text(
        cand,
        "pack/cuda/Dockerfile.sglang",
        f"""ARG PYTHON_VERSION=3.12
ARG CUDA_VERSION=13.0.3
ARG SGLANG_BASE_IMAGE=lmsysorg/sglang:v{SYNTH_SGLANG_VERSION}-cu130
ARG SGLANG_VERSION={SYNTH_SGLANG_VERSION}
ARG SGLANG_TORCH_VERSION={SYNTH_TORCH_VERSION}
ARG SGLANG_LMCACHE_VERSION={SYNTH_LMCACHE_VERSION}

FROM ${{SGLANG_BASE_IMAGE}} AS sglang
RUN echo synthetic
""",
    )
    _write_text(cand, "pack/cuda/Dockerfile.voxbox", "FROM scratch AS voxbox\n")

    _write_text(
        cand,
        "pack/rocm/Dockerfile.vllm",
        f"""ARG PYTHON_VERSION=3.12
ARG ROCM_VERSION=10.1.0
ARG VLLM_BASE_IMAGE=vllm/vllm-openai-rocm:v{SYNTH_VLLM_VERSION}
ARG VLLM_VERSION={SYNTH_VLLM_VERSION}
ARG VLLM_TORCH_VERSION={SYNTH_TORCH_VERSION}
ARG VLLM_LMCACHE_VERSION={SYNTH_LMCACHE_VERSION}
ARG VLLM_ROUTER_VERSION={SYNTH_ROUTER_VERSION}

FROM ${{VLLM_BASE_IMAGE}} AS vllm
RUN <<EOF
    RAY_VERSION={SYNTH_RAY_VERSION}
    uv pip install vllm-router==${{VLLM_ROUTER_VERSION}}
    uv pip install ray[client]==${{RAY_VERSION}} ray[default]==${{RAY_VERSION}}
    uv pip install fastokens=={SYNTH_FASTOKENS_VERSION}
EOF
""",
    )
    _write_text(
        cand,
        "pack/rocm/Dockerfile.sglang",
        f"""ARG PYTHON_VERSION=3.12
ARG ROCM_VERSION=10.0.0
ARG SGLANG_BASE_IMAGE=lmsysorg/sglang-rocm:v{SYNTH_SGLANG_VERSION}-rocm10-mi30x
ARG SGLANG_VERSION={SYNTH_SGLANG_VERSION}
ARG SGLANG_TORCH_VERSION={SYNTH_TORCH_VERSION}
ARG SGLANG_LMCACHE_VERSION={SYNTH_LMCACHE_VERSION}

FROM ${{SGLANG_BASE_IMAGE}} AS sglang
RUN echo synthetic
""",
    )

    cann_common_tail = f"""
FROM ${{CANN_BASE_IMAGE}} AS vllm-build-hixl
ARG VLLM_HIXL_COMMIT
RUN <<EOF
    for f in /workspace/patches/hixl/*.patch; do patch -p1 < "$f"; done
EOF

FROM ${{CANN_BASE_IMAGE}} AS vllm
RUN <<EOF
    datadist="$(find "${{ASCEND_HOME_PATH}}" -name libllm_datadist.so -print -quit)"
    if [[ -n "${{missing}}" ]]; then
        echo "HIXL_DATADIST_MISMATCH: ${{hixl_host}} lacks symbols ${{datadist}} needs:" >&2
        exit 1
    fi
EOF
RUN <<EOF
    uv pip install vllm-router==${{VLLM_ROUTER_VERSION}}
    command -v vllm-router >/dev/null
    cat <<EOT >/tmp/requirements.txt
ray[client]{SYNTH_CANN_RAY_SPEC}
ray[default]{SYNTH_CANN_RAY_SPEC}
EOT
    uv pip install -r /tmp/requirements.txt
EOF
RUN <<EOF
    pushd /vllm-workspace/vllm \\
        && for f in /workspace/patches/vllm/*.patch; do patch -p1 < "$f" || exit 1; done
    pushd /vllm-workspace/vllm-ascend \\
        && for f in /workspace/patches/vllm_ascend/*.patch; do patch -p1 < "$f" || exit 1; done
    pushd /vllm-workspace/vllm-omni \\
        && for f in /workspace/patches/vllm_omni/*.patch; do patch -p1 < "$f" || exit 1; done
EOF
RUN <<EOF
    cat <<EOT >/tmp/requirements.txt
fastokens=={SYNTH_FASTOKENS_VERSION}
EOT
    uv pip install -r /tmp/requirements.txt
EOF
"""

    _write_text(
        cand,
        "pack/cann/Dockerfile.vllm",
        f"""ARG PYTHON_VERSION=3.12
ARG CANN_VERSION=9.3.0
ARG CANN_ARCHS=910b
ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}
ARG VLLM_VERSION={SYNTH_VLLM_VERSION}
ARG VLLM_TORCH_VERSION={SYNTH_TORCH_VERSION}
ARG VLLM_LMCACHE_VERSION=
ARG VLLM_LMCACHE_ASCEND_VERSION=
ARG VLLM_MOONCAKE_VERSION={SYNTH_MOONCAKE_VERSION}
ARG VLLM_ROUTER_VERSION={SYNTH_ROUTER_VERSION}
ARG VLLM_HIXL_COMMIT={SYNTH_HIXL_COMMIT}
ARG VLLM_OMNI_COMMIT={SYNTH_OMNI_COMMIT}
{cann_common_tail}
""",
    )
    _write_text(
        cand,
        "pack/cann/Dockerfile.vllm.openeuler",
        f"""ARG PYTHON_VERSION=3.12
ARG CANN_VERSION=9.3.0
ARG CANN_ARCHS=950
ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a5-openeuler
ARG VLLM_VERSION={SYNTH_VLLM_VERSION}
ARG VLLM_TORCH_VERSION={SYNTH_TORCH_VERSION}
ARG VLLM_LMCACHE_VERSION=
ARG VLLM_LMCACHE_ASCEND_VERSION=
ARG VLLM_MOONCAKE_VERSION={SYNTH_MOONCAKE_VERSION}
ARG VLLM_ROUTER_VERSION={SYNTH_ROUTER_VERSION}
ARG VLLM_HIXL_COMMIT={SYNTH_HIXL_COMMIT}
ARG VLLM_OMNI_COMMIT={SYNTH_OMNI_COMMIT}

FROM ${{CANN_BASE_IMAGE}} AS vllm-build
RUN <<EOF
    # Tools
    dnf install -y jemalloc
    dnf clean all
EOF
RUN <<EOF
    cat <<EOT >/usr/local/bin/vllm
#!/usr/bin/bash
export LD_PRELOAD=/usr/lib64/libjemalloc.so.2:\\${{LD_PRELOAD}}
EOT
EOF
{cann_common_tail}
""",
    )
    _write_text(
        cand,
        "pack/cann/Dockerfile.sglang",
        f"""ARG PYTHON_VERSION=3.12
ARG CANN_VERSION=9.2.0
ARG CANN_ARCHS=a3
ARG SGLANG_BASE_IMAGE=lmsysorg/sglang-npu:v{SYNTH_SGLANG_VERSION}-cann9.2.0-a3
ARG SGLANG_VERSION={SYNTH_SGLANG_VERSION}
ARG SGLANG_TORCH_VERSION={SYNTH_TORCH_VERSION}

FROM ${{SGLANG_BASE_IMAGE}} AS sglang
RUN echo synthetic
""",
    )
    _write_text(cand, "pack/cann/Dockerfile.mindie", "FROM scratch AS mindie\n")

    for patch_rel in (
        "pack/cann/patches/vllm/001_fix.patch",
        "pack/cann/patches/vllm_ascend/001_fix.patch",
        "pack/cann/patches/vllm_omni/001_fix.patch",
        "pack/cann/patches/hixl/001_fix.patch",
    ):
        _write_text(cand, patch_rel, "--- a/file\n+++ b/file\n@@ -1 +1 @@\n-a\n+b\n")

    # Minimal post-operation fixture covering one CANN line (0.9.0) and one CUDA line (0.8.0).
    _write_text(
        cand,
        "pack/.post_operation/20260101_vllm_install_router/Dockerfile",
        "FROM scratch AS vllm\nRUN uv pip install vllm-router==0.1.17\n",
    )
    _write_text(
        cand,
        "pack/.post_operation/20260101_vllm_install_router/matrix.yaml",
        yaml.safe_dump(
            {
                "rules": [
                    {
                        "backend": "cann",
                        "services": ["vllm"],
                        "args": ["CANN_VERSION=9.2.0", "VLLM_VERSION=0.9.0"],
                    },
                    {
                        "backend": "cuda",
                        "services": ["vllm"],
                        "args": ["CUDA_VERSION=12.9.0", "VLLM_VERSION=0.8.0"],
                    },
                ],
            },
            sort_keys=False,
        ),
    )

    _write_text(
        cand,
        "README.md",
        "# GPUStack Runner\n\nSee [Supported runners](docs/supported-runners.md).\n",
    )
    _write_text(
        cand,
        "docs/supported-runners.md",
        f"""# Supported runners

### Ascend CANN

| CANN Version <br/> (Variant) | vLLM | SGLang |
|---|---|---|
| 9.3 (950/A5) | `{SYNTH_VLLM_VERSION}`(rc) | |
| 9.3 (A3/910C) | `{SYNTH_VLLM_VERSION}`(rc) | |
| 9.3 (910B) | `{SYNTH_VLLM_VERSION}`(rc), `0.9.0`(rc), `0.8.0`(rc) | |
| 9.3 (310P) | `{SYNTH_VLLM_VERSION}`(rc) | |
| 9.2 (A3/910C) | | `{SYNTH_SGLANG_VERSION}` |

### AMD ROCm

| ROCm Version <br/> (Variant) | vLLM | SGLang |
|---|---|---|
| 10.1 | `{SYNTH_VLLM_VERSION}` | |
| 10.0 | | `{SYNTH_SGLANG_VERSION}` |

### NVIDIA CUDA

| CUDA Version <br/> (Variant) | vLLM | SGLang |
|---|---|---|
| 13.2 | `{SYNTH_VLLM_VERSION}` | |
| 13.0 | | `{SYNTH_SGLANG_VERSION}` |
""",
    )
    _write_text(
        cand,
        "docs/support-records.md",
        f"""# Support records

<!-- runner-support-records:start -->
| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cuda | 13.2 | vllm | - | {SYNTH_VLLM_VERSION} | - | linux/amd64, linux/arm64 | published |
| cuda | 13.0 | sglang | - | {SYNTH_SGLANG_VERSION} | - | linux/amd64, linux/arm64 | published |
| rocm | 10.1 | vllm | - | {SYNTH_VLLM_VERSION} | - | linux/amd64 | published |
| rocm | 10.0 | sglang | - | {SYNTH_SGLANG_VERSION} | - | linux/amd64 | published |
| cann | 9.3 | vllm | 950 | {SYNTH_VLLM_VERSION} | {SYNTH_VLLM_ASCEND_VERSION} | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | a3 | {SYNTH_VLLM_VERSION} | {SYNTH_VLLM_ASCEND_VERSION} | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | 910b | {SYNTH_VLLM_VERSION} | {SYNTH_VLLM_ASCEND_VERSION} | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | 310p | {SYNTH_VLLM_VERSION} | {SYNTH_VLLM_ASCEND_VERSION} | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | 910b | 0.9.0 | 0.9.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | 910b | 0.8.0 | 0.8.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | sglang | a3 | {SYNTH_SGLANG_VERSION} | - | linux/amd64, linux/arm64 | published |
<!-- runner-support-records:end -->
""",
    )

    def _catalog_entries(
        backend: str,
        runtime: str,
        service: str,
        version: str,
        platforms: tuple[str, ...],
        *,
        variant: str = "",
        plugin: str | None = None,
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for platform in platforms:
            entry: dict[str, object] = {
                "backend": backend,
                "backend_version": runtime,
                "backend_variant": variant,
                "service": service,
                "service_version": version,
                "platform": platform,
                "deprecated": False,
            }
            if plugin is not None:
                entry["dependencies"] = {"vllm-ascend": plugin}
            rows.append(entry)
        return rows

    both_platforms = ("linux/amd64", "linux/arm64")
    amd64_only = ("linux/amd64",)
    catalog = [
        *_catalog_entries("cuda", "13.2", "vllm", SYNTH_VLLM_VERSION, both_platforms),
        *_catalog_entries(
            "cuda",
            "13.0",
            "sglang",
            SYNTH_SGLANG_VERSION,
            both_platforms,
        ),
        *_catalog_entries("rocm", "10.1", "vllm", SYNTH_VLLM_VERSION, amd64_only),
        *_catalog_entries("rocm", "10.0", "sglang", SYNTH_SGLANG_VERSION, amd64_only),
        *_catalog_entries(
            "cann",
            "9.3",
            "vllm",
            SYNTH_VLLM_VERSION,
            both_platforms,
            variant="950",
            plugin=SYNTH_VLLM_ASCEND_VERSION,
        ),
        *_catalog_entries(
            "cann",
            "9.3",
            "vllm",
            SYNTH_VLLM_VERSION,
            both_platforms,
            variant="a3",
            plugin=SYNTH_VLLM_ASCEND_VERSION,
        ),
        *_catalog_entries(
            "cann",
            "9.3",
            "vllm",
            SYNTH_VLLM_VERSION,
            both_platforms,
            variant="910b",
            plugin=SYNTH_VLLM_ASCEND_VERSION,
        ),
        *_catalog_entries(
            "cann",
            "9.3",
            "vllm",
            SYNTH_VLLM_VERSION,
            both_platforms,
            variant="310p",
            plugin=SYNTH_VLLM_ASCEND_VERSION,
        ),
        *_catalog_entries(
            "cann",
            "9.3",
            "vllm",
            "0.9.0",
            both_platforms,
            variant="910b",
            plugin="0.9.0rc1",
        ),
        *_catalog_entries(
            "cann",
            "9.3",
            "vllm",
            "0.8.0",
            both_platforms,
            variant="910b",
            plugin="0.8.0rc1",
        ),
        *_catalog_entries(
            "cann",
            "9.2",
            "sglang",
            SYNTH_SGLANG_VERSION,
            both_platforms,
            variant="a3",
        ),
    ]
    _write_text(
        cand,
        "gpustack_runner/runner.py.json",
        json.dumps(catalog, indent=2) + "\n",
    )

    if with_git:
        git_bin = shutil.which("git")
        assert git_bin is not None
        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test Bot",
            "GIT_AUTHOR_EMAIL": "bot@gpustack.ai",
            "GIT_COMMITTER_NAME": "Test Bot",
            "GIT_COMMITTER_EMAIL": "bot@gpustack.ai",
        }
        subprocess.run([git_bin, "init", "-q"], cwd=cand, env=git_env, check=True)
        subprocess.run([git_bin, "add", "-A"], cwd=cand, env=git_env, check=True)
        subprocess.run(
            [git_bin, "commit", "-q", "-m", "synthetic baseline"],
            cwd=cand,
            env=git_env,
            check=True,
        )
    return cand


@pytest.fixture(scope="module")
def synthetic_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("synthetic_candidate_template")
    return _build_synthetic_candidate_workspace(base, with_git=True)


def test_synthetic_template_passes_validate_candidate(
    synthetic_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(synthetic_template, tmp_path)
    vc_mod.validate_candidate(cand)
    shutil.rmtree(cand / ".git")
    vc_mod.validate_candidate(cand)


def _compute_lock_entry_sha256(root: Path, rel_path: str, kind: str) -> str:
    target = root / rel_path
    if kind == "file":
        return hashlib.sha256(target.read_bytes()).hexdigest()
    assert kind == "directory"
    files: list[tuple[str, int, str]] = []
    for item in sorted(target.rglob("*")):
        if item.name in {"__pycache__", ".DS_Store"} or "__pycache__" in item.parts:
            continue
        if item.is_file():
            data = item.read_bytes()
            rel_child = item.relative_to(target).as_posix()
            files.append((rel_child, len(data), hashlib.sha256(data).hexdigest()))
    files.sort(key=lambda entry: entry[0])
    tree_hash = hashlib.sha256(b"loopwright.dev/digests/tree/v1\n")
    for rel_child, byte_len, digest_hex in files:
        tree_hash.update(f"{rel_child}\0{byte_len}\0{digest_hex}\n".encode())
    return tree_hash.hexdigest()


def test_instructions_size_budget_and_auto_sync_workflow_pass_lint(
    tmp_path: Path,
) -> None:
    instructions_bytes = (REPO_ROOT / ".auto-sync" / "instructions.md").read_bytes()
    # 26 KiB: the lmcache-ascend input source and its pairing rule need the
    # room over the former 24 KiB ceiling.
    assert len(instructions_bytes) <= 26624
    assert (
        lint_workflows.main(
            [str(REPO_ROOT / ".github" / "workflows" / "auto-sync.yml")],
        )
        == 0
    )

    taskpack = yaml.safe_load(
        (REPO_ROOT / ".auto-sync" / "taskpack.yaml").read_text(encoding="utf-8"),
    )
    assert taskpack["spec"]["baselineAlignment"] == {"policy": "extract-context"}

    memory_index = REPO_ROOT / ".auto-sync" / "memory" / "auto-sync" / "index.json"
    assert memory_index.read_bytes().endswith(b"\n")

    pre_commit = yaml.safe_load(
        (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"),
    )
    eof_hooks = [
        hook
        for repo in pre_commit["repos"]
        for hook in repo.get("hooks", [])
        if hook.get("id") == "end-of-file-fixer"
    ]
    assert len(eof_hooks) == 1
    assert eof_hooks[0].get("exclude") == r"\.patch$"

    lock_data = json.loads(
        (REPO_ROOT / ".auto-sync" / "digests.lock.json").read_text(encoding="utf-8"),
    )
    for entry in lock_data["entries"]:
        actual = _compute_lock_entry_sha256(REPO_ROOT, entry["path"], entry["kind"])
        assert actual == entry["sha256"], f"stale digest lock entry for {entry['path']}"

    drifted_root = tmp_path / "drifted"
    shutil.copytree(
        REPO_ROOT / ".auto-sync" / "checks",
        drifted_root / ".auto-sync" / "checks",
        ignore=_ignore_copy,
    )
    (drifted_root / ".auto-sync" / "checks" / "validate_candidate.sh").write_text(
        "#!/usr/bin/env bash\nexit 1\n",
        encoding="utf-8",
    )
    checks_expected = next(
        e["sha256"] for e in lock_data["entries"] if e["path"] == ".auto-sync/checks"
    )
    assert (
        _compute_lock_entry_sha256(drifted_root, ".auto-sync/checks", "directory")
        != checks_expected
    )


def test_baseline_and_shell_entrypoint_ignore_poisoned_candidate_script(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    assert not (cand / ".claude").exists()
    vc_mod.validate_candidate(cand)

    shutil.rmtree(cand / ".git")
    poisoned = cand / ".auto-sync" / "checks" / "validate_candidate.py"
    poisoned.write_text("import sys; sys.exit(99)\n", encoding="utf-8")

    pycache_dir = REPO_ROOT / ".auto-sync" / "checks" / "__pycache__"
    if pycache_dir.exists():
        shutil.rmtree(pycache_dir)

    bash_bin = shutil.which("bash") or "/bin/bash"
    res = subprocess.run(
        [bash_bin, str(SCRIPT_PATH)],
        cwd=cand,
        env={**os.environ, "LOOPWRIGHT_CANDIDATE_DIR": str(cand)},
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert not pycache_dir.exists()


def test_classify_scope_path_defaults_fail_closed_and_protects_tool_paths() -> None:
    writable, protected, manifest_protected = vc_mod.load_effective_scope(
        REPO_ROOT,
    )
    assert (
        vc_mod.classify_scope_path(".auto-sync/proposal.json", writable, protected)
        == "protected"
    )
    assert (
        vc_mod.classify_scope_path(
            ".auto-sync/proposal.json",
            writable,
            protected,
            proposal_path=".auto-sync/proposal.json",
        )
        == "writable"
    )
    assert (
        vc_mod.classify_scope_path(
            ".auto-sync/proposal.json/nested.json",
            writable,
            protected,
            proposal_path=".auto-sync/proposal.json",
        )
        == "protected"
    )
    assert (
        vc_mod.classify_scope_path(
            ".auto-sync/instructions.md",
            writable,
            protected,
            proposal_path=".auto-sync/proposal.json",
        )
        == "protected"
    )
    assert (
        vc_mod.classify_scope_path("pack/cuda/Dockerfile.vllm", writable, protected)
        == "writable"
    )
    assert (
        vc_mod.classify_scope_path("pack/cuda/Dockerfile.voxbox", writable, protected)
        == "protected"
    )
    assert (
        vc_mod.classify_scope_path(
            "pack/cann/patches/hixl/001_fix.patch",
            writable,
            protected,
        )
        == "protected"
    )
    # Explicit manifest protection must cover tracked tool paths without relying on engine defaults.
    assert (
        vc_mod.classify_scope_path(".claude/skills", writable, manifest_protected)
        == "protected"
    )
    assert (
        vc_mod.classify_scope_path("AGENTS.md", writable, manifest_protected)
        == "protected"
    )


def test_git_scope_allows_proposal_edit_and_rejects_protected_edits(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)

    proposal_file = cand / ".auto-sync" / "proposal.json"
    orig_proposal = proposal_file.read_text(encoding="utf-8")
    payload = json.loads(orig_proposal)
    payload["summary"] = "Updated proposal summary inside .auto-sync/proposal.json."
    proposal_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    vc_mod.validate_candidate(cand)
    proposal_file.write_text(orig_proposal, encoding="utf-8")

    for protected_rel in (
        ".auto-sync/instructions.md",
        ".auto-sync/taskpack.yaml",
        ".auto-sync/digests.lock.json",
        ".auto-sync/checks/validate_candidate.sh",
        ".auto-sync/memory/.gitkeep",
    ):
        target = cand / protected_rel
        orig_text = target.read_text(encoding="utf-8")
        target.write_text(orig_text + "\n# unauthorized edit\n", encoding="utf-8")
        with pytest.raises(vc_mod.ValidationError, match="modified path is protected"):
            vc_mod.validate_candidate(cand)
        target.write_text(orig_text, encoding="utf-8")

    claude_dir = cand / ".claude"
    claude_dir.mkdir()
    (claude_dir / "settings.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match="modified path is protected"):
        vc_mod.validate_candidate(cand)
    shutil.rmtree(claude_dir)

    agents_file = cand / "AGENTS.md"
    agents_file.write_text("# unauthorized\n", encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match="modified path is protected"):
        vc_mod.validate_candidate(cand)
    agents_file.unlink()

    proposal_file.unlink()
    proposal_file.mkdir()
    (proposal_file / "nested.json").write_text("{}", encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match="modified path is protected"):
        vc_mod.validate_candidate(cand)


def test_control_root_rejects_unexpected_entries_symlinks_and_hardlinks(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")

    extra_file = cand / ".auto-sync" / "extra.json"
    extra_file.write_text("{}", encoding="utf-8")
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"\.auto-sync/ contains unexpected entries",
    ):
        vc_mod.validate_candidate(cand)
    extra_file.unlink()

    proposal_file = cand / ".auto-sync" / "proposal.json"
    outside = tmp_path / "outside.json"
    outside.write_text(proposal_file.read_text(encoding="utf-8"), encoding="utf-8")

    ds_store_link = cand / ".auto-sync" / ".DS_Store"
    ds_store_link.symlink_to(outside)
    with pytest.raises(vc_mod.ValidationError, match="symlink not allowed"):
        vc_mod.validate_candidate(cand)
    ds_store_link.unlink()

    hardlink_target = tmp_path / "hardlinked_proposal.json"
    os.link(proposal_file, hardlink_target)
    with pytest.raises(vc_mod.ValidationError, match="must not be hardlinked"):
        vc_mod.validate_candidate(cand)
    hardlink_target.unlink()

    proposal_file.unlink()
    proposal_file.symlink_to(outside)
    with pytest.raises(vc_mod.ValidationError, match="symlink not allowed"):
        vc_mod.validate_candidate(cand)


def test_proposal_unknown_top_level_keys_and_spoofed_unchanged_versions_rejected(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    proposal_file = cand / ".auto-sync" / "proposal.json"
    original = json.loads(proposal_file.read_text(encoding="utf-8"))

    with_upstreams = {**original, "upstreams": {"vllm": "v0.34.0"}}
    proposal_file.write_text(
        json.dumps(with_upstreams, indent=2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match="unknown top-level keys"):
        vc_mod.validate_candidate(cand)

    raw_subs = original.get("subscriptions")
    sub_items = (
        list(raw_subs.items())
        if isinstance(raw_subs, dict)
        else [(item["subscription"], item) for item in raw_subs]
    )
    spoof_upstream = "vllm"
    for sub_id, entry in sub_items:
        if entry.get("status") not in {"ready", "unchanged"}:
            continue
        target_ver = (
            entry.get("plugin_version")
            if sub_id == "cann/vllm"
            else entry.get("engine_version")
        )
        if target_ver is not None:
            spoof_upstream = (
                "vllm-ascend" if sub_id == "cann/vllm" else sub_id.split("/", 1)[1]
            )
            break

    spoofed_versions = {
        **original,
        "versions": {**(original.get("versions") or {}), spoof_upstream: "v9999.0.0"},
    }
    proposal_file.write_text(
        json.dumps(spoofed_versions, indent=2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match="does not match"):
        vc_mod.validate_candidate(cand)


def test_proposal_versions_accepts_lmcache_ascend_and_rejects_unknown_upstream(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    proposal_file = cand / ".auto-sync" / "proposal.json"
    original = json.loads(proposal_file.read_text(encoding="utf-8"))

    # Positive: lmcache-ascend is a known upstream with no stability rule,
    # so a plain version string is accepted alongside the engine upstreams.
    with_lmcache_ascend = {
        **original,
        "versions": {
            **(original.get("versions") or {}),
            "lmcache-ascend": "0.5.9",
        },
    }
    proposal_file.write_text(
        json.dumps(with_lmcache_ascend, indent=2) + "\n",
        encoding="utf-8",
    )
    vc_mod.validate_candidate(cand)

    # Negative: an unregistered upstream key is rejected.
    with_unknown = {
        **with_lmcache_ascend,
        "versions": {
            **with_lmcache_ascend["versions"],
            "unknown-upstream": "0.5.9",
        },
    }
    proposal_file.write_text(
        json.dumps(with_unknown, indent=2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"versions has unknown upstream key: 'unknown-upstream'",
    ):
        vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "mutator, expected_match",
    [
        (
            lambda data: data["spec"]["scope"].__setitem__(
                "writable",
                [".auto-sync/proposal.json", ".AUTO-SYNC", "pack/matrix.yaml"],
            ),
            r"writable path '\.AUTO-SYNC' lives inside protected path '\.auto-sync'",
        ),
        (
            lambda data: data["spec"]["scope"].__setitem__(
                "protected",
                [*data["spec"]["scope"]["protected"], ".AUTO-SYNC/PROPOSAL.JSON"],
            ),
            r"spec\.proposal\.path '\.auto-sync/proposal\.json' overlaps protected path '\.AUTO-SYNC/PROPOSAL\.JSON'",
        ),
        (
            lambda data: data["spec"]["scope"].__setitem__(
                "writable",
                ["pack/matrix.yaml"],
            ),
            r"control-root spec\.proposal\.path '\.auto-sync/proposal\.json' requires an exact entry",
        ),
        (
            lambda data: (
                data["spec"]["proposal"].__setitem__(
                    "path",
                    ".auto-sync/instructions.md",
                ),
                data["spec"]["scope"].__setitem__(
                    "writable",
                    [".auto-sync/instructions.md", "pack/matrix.yaml"],
                ),
            ),
            r"spec\.proposal\.path '\.auto-sync/instructions\.md' overlaps protected path",
        ),
        (
            lambda data: data["spec"]["scope"].__setitem__(
                "writable",
                [".auto-sync/proposal.json", "pack/cuda"],
            ),
            r"directory writable path 'pack/cuda' must use explicit 'pack/cuda/\*\*'",
        ),
        (
            lambda data: data["spec"]["scope"].__setitem__(
                "protected",
                ["pack/cann/patches/hixl"],
            ),
            r"directory protected path 'pack/cann/patches/hixl' must use explicit 'pack/cann/patches/hixl/\*\*'",
        ),
    ],
)
def test_invalid_taskpack_scope_configs_are_rejected(
    baseline_template: Path,
    tmp_path: Path,
    mutator: object,
    expected_match: str,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    taskpack_path = cand / ".auto-sync" / "taskpack.yaml"
    manifest = yaml.safe_load(taskpack_path.read_text(encoding="utf-8"))
    assert callable(mutator)
    mutator(manifest)
    taskpack_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(vc_mod.ValidationError, match=expected_match):
        vc_mod.load_effective_scope(cand)


def test_bare_outside_writable_dir_and_missing_writable_protected_file_are_rejected(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    taskpack_path = cand / ".auto-sync" / "taskpack.yaml"
    manifest = yaml.safe_load(taskpack_path.read_text(encoding="utf-8"))

    (cand / ".claude").mkdir()
    manifest["spec"]["scope"]["protected"] = [".claude"]
    taskpack_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False),
        encoding="utf-8",
    )
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"directory protected path '\.claude' must use explicit '\.claude/\*\*'",
    ):
        vc_mod.load_effective_scope(cand)

    manifest["spec"]["scope"]["protected"] = [
        ".claude/**",
        "pack/cuda/Dockerfile.voxbox",
    ]
    taskpack_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False),
        encoding="utf-8",
    )
    (cand / "pack" / "cuda" / "Dockerfile.voxbox").unlink()
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"protected path missing from candidate: pack/cuda/Dockerfile\.voxbox",
    ):
        vc_mod.load_effective_scope(cand)


def test_memory_store_validation_accepts_valid_and_rejects_corrupt_or_forbidden_files(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    entry_id = "entry.run-1.check.runner-static-checks"
    digest_hex = "a" * 64
    entry = {"id": entry_id, "claim": "Verified static checks on main."}
    taskpack_dir = cand / ".auto-sync" / "memory" / "auto-sync"
    if taskpack_dir.exists():
        shutil.rmtree(taskpack_dir)
    entries_dir = taskpack_dir / "entries"
    entries_dir.mkdir(parents=True, exist_ok=True)
    index_payload = {
        "version": 1,
        "taskpack": "auto-sync",
        "repository": "gpustack/runner",
        "entries": [entry],
        "retired": [],
        "storeDigest": {"algorithm": "sha256", "hex": digest_hex},
    }
    (taskpack_dir / "index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    entry_path = entries_dir / f"{entry_id}.md"
    entry_text = f"---\n{json.dumps(entry, sort_keys=True)}\n---\n\nVerified.\n"
    entry_path.write_text(entry_text, encoding="utf-8")
    vc_mod.validate_candidate(cand)

    for bad_name in (".cas.lock", "run.json", "ledger.sqlite", "active-snapshot.md"):
        bad_file = taskpack_dir / bad_name
        bad_file.write_text("bad\n", encoding="utf-8")
        with pytest.raises(vc_mod.ValidationError):
            vc_mod.validate_candidate(cand)
        bad_file.unlink()

    orphan = entries_dir / "orphan.md"
    orphan.write_text('---\n{"id":"orphan"}\n---\n\norphan\n', encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match=r"do not match index\.json"):
        vc_mod.validate_candidate(cand)
    orphan.unlink()

    entry_path.write_text("missing frontmatter\n", encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match="front-matter"):
        vc_mod.validate_candidate(cand)
    entry_path.write_text(entry_text, encoding="utf-8")
    vc_mod.validate_candidate(cand)


def test_loopwright_base_dir_enforces_scope_and_published_rows_without_git(
    baseline_template: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_snap = tmp_path / "base"
    shutil.copytree(baseline_template, base_snap, symlinks=True)
    shutil.rmtree(base_snap / ".git")

    cand = _clone_candidate(baseline_template, tmp_path)
    shutil.rmtree(cand / ".git")
    monkeypatch.setenv("LOOPWRIGHT_BASE_DIR", str(base_snap))
    vc_mod.validate_candidate(cand)

    voxbox = cand / "pack" / "cuda" / "Dockerfile.voxbox"
    orig_voxbox = voxbox.read_text(encoding="utf-8")
    same_len_voxbox = ("#" if orig_voxbox[0] != "#" else " ") + orig_voxbox[1:]
    voxbox.write_text(same_len_voxbox, encoding="utf-8")
    with pytest.raises(vc_mod.ValidationError, match="modified path is protected"):
        vc_mod.validate_candidate(cand)
    voxbox.write_text(orig_voxbox, encoding="utf-8")

    support_records = cand / "docs" / "support-records.md"
    lines = support_records.read_text(encoding="utf-8").splitlines()
    first_pub = next(r for r in lines if "| published |" in r)
    dropped = [line for line in lines if line != first_pub]
    support_records.write_text("\n".join(dropped) + "\n", encoding="utf-8")
    with pytest.raises(
        vc_mod.ValidationError,
        match="deleted or altered existing published row",
    ):
        vc_mod.validate_candidate(cand)


def test_ready_subscription_allows_published_record_and_rejects_missing_prepared(
    baseline_template: Path,
    tmp_path: Path,
) -> None:
    def _pin_ready(cand: Path) -> None:
        # The live proposal tracks the synced catalog; pin the ready state under
        # test so the fixture does not depend on the published history.
        proposal_path = cand / ".auto-sync" / "proposal.json"
        proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
        proposal["subscriptions"]["cuda/vllm"]["status"] = "ready"
        proposal_path.write_text(
            json.dumps(proposal, indent=2) + "\n",
            encoding="utf-8",
        )

    def _drop_support_row(cand: Path, engine: str, service: str = "vllm") -> None:
        support_records = cand / "docs" / "support-records.md"
        lines = support_records.read_text(encoding="utf-8").splitlines()
        filtered = [
            line
            for line in lines
            if not (
                "| cuda |" in line
                and f"| {service} |" in line
                and f"| {engine} |" in line
            )
        ]
        support_records.write_text("\n".join(filtered) + "\n", encoding="utf-8")

    def _catalog_rows(cand: Path) -> list[dict[str, object]]:
        catalog_path = cand / "gpustack_runner" / "runner.py.json"
        return json.loads(catalog_path.read_text(encoding="utf-8"))

    def _write_catalog(cand: Path, catalog: list[dict[str, object]]) -> None:
        catalog_path = cand / "gpustack_runner" / "runner.py.json"
        catalog_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")

    # Baseline on main carries the ready subscription with its prepared row.
    cand = _clone_candidate(baseline_template, tmp_path / "baseline")
    shutil.rmtree(cand / ".git")
    _pin_ready(cand)
    vc_mod.validate_candidate(cand)

    ready_engine = str(
        json.loads(
            (cand / ".auto-sync" / "proposal.json").read_text(encoding="utf-8"),
        )["subscriptions"]["cuda/vllm"]["engine_version"],
    )

    # With a measured published catalog row for the ready engine but no
    # support row, the gate accepts either 'prepared' or 'published'.
    cand = _clone_candidate(baseline_template, tmp_path / "published_catalog")
    shutil.rmtree(cand / ".git")
    _pin_ready(cand)
    catalog = _catalog_rows(cand)
    measured = next(
        (
            dict(item, service_version=ready_engine)
            for item in catalog
            if item.get("backend") == "cuda"
            and item.get("service") == "vllm"
            and item.get("service_version") == "0.34.0"
        ),
        None,
    )
    assert measured is not None, "fixture needs a cuda/vllm catalog row to clone"
    _write_catalog(cand, [*catalog, measured])
    _drop_support_row(cand, ready_engine)
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"requires at least one 'prepared' or 'published' row",
    ):
        vc_mod.validate_candidate(cand)

    # Without the measured row the engine is unmeasured, so only a 'prepared'
    # support row satisfies the ready gate.
    cand = _clone_candidate(baseline_template, tmp_path / "no_catalog")
    shutil.rmtree(cand / ".git")
    _pin_ready(cand)
    # The pack run may have already measured and promoted this engine; strip
    # its catalog rows so the unmeasured state is the fixture's own.
    _write_catalog(
        cand,
        [
            item
            for item in _catalog_rows(cand)
            if not (
                item.get("backend") == "cuda"
                and item.get("service") == "vllm"
                and item.get("service_version") == ready_engine
            )
        ],
    )
    _drop_support_row(cand, ready_engine)
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"requires at least one 'prepared' row",
    ):
        vc_mod.validate_candidate(cand)

    # The latest measured published row cannot be dropped, whichever engine
    # currently holds that title. A subscription without a ready engine is the
    # deterministic trigger: a pack run may promote the ready engine's row,
    # which makes the ready gate answer first for that subscription instead.
    measured_engines = [
        item.get("service_version")
        for item in _catalog_rows(baseline_template)
        if item.get("backend") == "cuda" and item.get("service") == "sglang"
    ]
    assert measured_engines, "fixture needs measured cuda/sglang catalog rows"
    latest_engine = str(max(measured_engines, key=lambda v: Version(str(v))))
    cand = _clone_candidate(baseline_template, tmp_path / "published_history")
    shutil.rmtree(cand / ".git")
    _drop_support_row(cand, latest_engine, service="sglang")
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"latest measured published support record missing",
    ):
        vc_mod.validate_candidate(cand)


def test_cann_recipe_must_carry_hixl_datadist_pairing_gate(
    synthetic_template: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_snap = tmp_path / "base"
    shutil.copytree(synthetic_template, base_snap, symlinks=True)

    cand = _clone_candidate(synthetic_template, tmp_path)
    shutil.rmtree(cand / ".git")
    monkeypatch.setenv("LOOPWRIGHT_BASE_DIR", str(base_snap))

    # The recipe replaces the hixl host library and carries the build-time
    # pairing gate, so the candidate validates.
    vc_mod.validate_candidate(cand)

    # Dropping the pairing gate while still replacing the host library
    # ships the 9.3.0-line failure it exists to catch: a pin older than the
    # base image's CANN build omits symbols the image's datadist needs.
    dockerfile = cand / "pack" / "cann" / "Dockerfile.vllm"
    text = dockerfile.read_text(encoding="utf-8")
    dockerfile.write_text(
        _replace_once(text, "HIXL_DATADIST_MISMATCH", "HIXL_PAIRING_CHECK_REMOVED"),
        encoding="utf-8",
    )
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"carries no symbol-pairing gate",
    ):
        vc_mod.validate_candidate(cand)


def test_recipe_gaining_router_must_reconcile_published_lines(
    synthetic_template: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A baseline whose cann recipe predates the router, as the line was
    # before the router install entered pack/cann/Dockerfile.vllm.
    base_snap = tmp_path / "base"
    shutil.copytree(synthetic_template, base_snap, symlinks=True)
    for rel in (
        "pack/cann/Dockerfile.vllm",
        "pack/cann/Dockerfile.vllm.openeuler",
    ):
        base_dockerfile = base_snap / rel
        base_dockerfile.write_text(
            _replace_once(
                base_dockerfile.read_text(encoding="utf-8"),
                "vllm-router==",
                "router-removed==",
            ),
            encoding="utf-8",
        )

    cand = _clone_candidate(synthetic_template, tmp_path)
    shutil.rmtree(cand / ".git")
    monkeypatch.setenv("LOOPWRIGHT_BASE_DIR", str(base_snap))

    # Attribution sources: the matrix builds the current line, and router
    # post operations cover the lines they re-ship.
    built = vc_mod._matrix_vllm_lines(  # noqa: SLF001 - fixture mirrors the gate's attribution source.
        cand,
        "pack/matrix.yaml",
    )
    patched = vc_mod._post_operation_router_lines(  # noqa: SLF001 - fixture mirrors the gate's attribution source.
        cand,
    )
    assert ("cann", SYNTH_VLLM_VERSION) in built
    assert ("cann", "0.9.0") in patched
    assert ("cuda", "0.8.0") in patched

    gaps = {
        line
        for line in vc_mod._published_vllm_lines(  # noqa: SLF001 - fixture mirrors the gate's attribution source.
            cand,
        )
        if line[0] == "cann" and line not in built and line not in patched
    }
    assert gaps == {("cann", "0.8.0")}

    # A candidate that introduces the router while published lines stay
    # unattributed fails validation instead of shipping images the router
    # cannot run on.
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"newly installs vllm-router, but published non-deprecated line",
    ):
        vc_mod.validate_candidate(cand)

    # Rebuilding the unattributed lines through the matrix reconciles the
    # candidate; pack/matrix.yaml is a writable attribution source.
    matrix_path = cand / "pack" / "matrix.yaml"
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    matrix["rules"].extend(
        {
            "backend": "cann",
            "services": ["vllm"],
            "args": ["CANN_VERSION=9.2", f"VLLM_VERSION={version}"],
        }
        for _, version in sorted(gaps)
    )
    matrix_path.write_text(
        yaml.safe_dump(matrix, sort_keys=False),
        encoding="utf-8",
    )
    vc_mod.validate_candidate(cand)


def test_matrix_vllm_lines_skips_malformed_args_without_crashing(
    tmp_path: Path,
) -> None:
    # Post operation matrices are not schema-validated upstream; a malformed
    # args field must skip the rule instead of raising an unhandled TypeError
    # out of the validator.
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        "rules:\n"
        "- backend: cann\n"
        "  services: [vllm]\n"
        "  args: 5\n"
        "- backend: cuda\n"
        "  services: [vllm]\n"
        "  args: VLLM_VERSION=0.34.0\n"
        "- backend: rocm\n"
        "  services: [vllm]\n"
        "  args:\n"
        "  - VLLM_VERSION=0.34.0\n",
        encoding="utf-8",
    )
    lines = vc_mod._matrix_vllm_lines(  # noqa: SLF001 - locks the malformed-args guard.
        tmp_path,
        "matrix.yaml",
    )
    assert lines == {("rocm", "0.34.0")}


def test_router_reconciliation_does_not_false_trigger_when_openeuler_recipe_is_newly_added(
    synthetic_template: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Baseline already ships vllm-router in pack/cann/Dockerfile.vllm but predates
    # pack/cann/Dockerfile.vllm.openeuler; adding the openEuler recipe must not
    # trigger router reconciliation for historical published lines.
    base_snap = tmp_path / "base"
    shutil.copytree(synthetic_template, base_snap, symlinks=True)
    shutil.rmtree(base_snap / ".git")
    (base_snap / "pack" / "cann" / "Dockerfile.vllm.openeuler").unlink()

    cand = _clone_candidate(synthetic_template, tmp_path)
    shutil.rmtree(cand / ".git")
    monkeypatch.setenv("LOOPWRIGHT_BASE_DIR", str(base_snap))

    vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "backend, services, bad_flavor",
    [
        ("cann", ["vllm"], 123),
        ("cann", ["vllm"], None),
        ("cann", ["vllm"], True),
        ("cann", ["vllm"], ""),
        ("cann", ["vllm"], "openEuler"),
        ("cann", ["vllm"], " openeuler"),
        ("cann", ["vllm"], "openeuler\n"),
        ("cann", ["vllm"], "../openeuler"),
        ("cann", ["vllm"], "debian"),
        ("cann", ["sglang"], "openeuler"),
        ("cuda", ["vllm"], "openeuler"),
        ("cann", ["vllm", "sglang"], "openeuler"),
    ],
)
def test_matrix_flavor_validation_rejects_invalid_and_unsupported_values(
    synthetic_template: Path,
    tmp_path: Path,
    backend: str,
    services: list[str],
    bad_flavor: object,
) -> None:
    cand = _clone_candidate(synthetic_template, tmp_path)
    shutil.rmtree(cand / ".git")
    matrix_path = cand / "pack" / "matrix.yaml"
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    matrix["rules"].append(
        {
            "backend": backend,
            "flavor": bad_flavor,
            "services": services,
        },
    )
    matrix_path.write_text(
        yaml.safe_dump(matrix, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(vc_mod.ValidationError, match=r"flavor"):
        vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "rule_index, mutator, expected_match",
    [
        (
            0,
            lambda rule: rule.pop("flavor", None),
            r"950.*openeuler|flavor",
        ),
        (
            0,
            lambda rule: rule.__setitem__(
                "args",
                [
                    f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a5"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"950.*-openeuler",
        ),
        (
            0,
            lambda rule: (
                rule.pop("flavor", None),
                rule.__setitem__(
                    "args",
                    [
                        "CANN_ARCHS=a5" if a.startswith("CANN_ARCHS=") else a
                        for a in rule["args"]
                    ],
                ),
            ),
            r"950.*openeuler|flavor",
        ),
        (
            1,
            lambda rule: rule.__setitem__("flavor", "openeuler"),
            r"non-950|must omit flavor",
        ),
        (
            1,
            lambda rule: rule.__setitem__(
                "args",
                [
                    f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a3-openeuler"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"-openeuler",
        ),
        (
            2,
            lambda rule: (
                rule.__setitem__("flavor", "openeuler"),
                rule.__setitem__(
                    "args",
                    [
                        f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-openeuler"
                        if a.startswith("CANN_BASE_IMAGE=")
                        else a
                        for a in rule["args"]
                    ],
                ),
            ),
            r"non-950|must omit flavor",
        ),
        (
            0,
            lambda rule: rule.__setitem__(
                "args",
                [
                    f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-openeuler"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"-a5-openeuler|-950-openeuler",
        ),
        (
            0,
            lambda rule: rule.__setitem__(
                "args",
                [
                    f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a3-openeuler"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"-a5-openeuler|-950-openeuler",
        ),
        (
            0,
            lambda rule: rule.__setitem__(
                "args",
                [
                    "CANN_ARCHS=a5" if a.startswith("CANN_ARCHS=") else a
                    for a in rule["args"]
                ],
            ),
            r"canonical lowercase",
        ),
        (
            0,
            lambda rule: (
                rule.pop("flavor", None),
                rule.__setitem__(
                    "args",
                    [
                        "CANN_ARCHS=a5/950"
                        if a.startswith("CANN_ARCHS=")
                        else (
                            f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a5"
                            if a.startswith("CANN_BASE_IMAGE=")
                            else a
                        )
                        for a in rule["args"]
                    ],
                ),
            ),
            r"unknown CANN_ARCHS",
        ),
        (
            1,
            lambda rule: rule.__setitem__(
                "args",
                [
                    f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a5"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"must not reference 950/a5",
        ),
        (
            3,
            lambda rule: rule.__setitem__(
                "args",
                [
                    f"CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-310p-openeuler"
                    if a.startswith("CANN_BASE_IMAGE=")
                    else a
                    for a in rule["args"]
                ],
            ),
            r"-openeuler",
        ),
    ],
)
def test_cann_vllm_os_policy_rejects_mismatched_950_and_non_950_rules(
    synthetic_template: Path,
    tmp_path: Path,
    rule_index: int,
    mutator: object,
    expected_match: str,
) -> None:
    cand = _clone_candidate(synthetic_template, tmp_path)
    shutil.rmtree(cand / ".git")
    matrix_path = cand / "pack" / "matrix.yaml"
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    assert callable(mutator)
    mutator(matrix["rules"][rule_index])
    matrix_path.write_text(
        yaml.safe_dump(matrix, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(vc_mod.ValidationError, match=expected_match):
        vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "old_line, new_line",
    [
        (
            f"ARG VLLM_OMNI_COMMIT={SYNTH_OMNI_COMMIT}",
            "ARG VLLM_OMNI_COMMIT=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ),
        (
            f"ARG VLLM_OMNI_COMMIT={SYNTH_OMNI_COMMIT}",
            "",
        ),
        (
            f"ARG VLLM_MOONCAKE_VERSION={SYNTH_MOONCAKE_VERSION}",
            "ARG VLLM_MOONCAKE_VERSION=0.3.13",
        ),
        (
            f"ARG VLLM_HIXL_COMMIT={SYNTH_HIXL_COMMIT}",
            "ARG VLLM_HIXL_COMMIT=1111111111111111111111111111111111111111",
        ),
        (
            f"ARG VLLM_ROUTER_VERSION={SYNTH_ROUTER_VERSION}",
            "ARG VLLM_ROUTER_VERSION=0.1.16",
        ),
        (
            "ARG VLLM_LMCACHE_VERSION=\n",
            "ARG VLLM_LMCACHE_VERSION=0.5.6\n",
        ),
        (
            "ARG PYTHON_VERSION=3.12",
            "ARG PYTHON_VERSION=3.11",
        ),
        (
            "ARG CANN_VERSION=9.3.0",
            "ARG CANN_VERSION=9.2.1",
        ),
        (
            f"ARG VLLM_VERSION={SYNTH_VLLM_VERSION}",
            "ARG VLLM_VERSION=0.9.0",
        ),
        (
            f"ARG VLLM_TORCH_VERSION={SYNTH_TORCH_VERSION}",
            "ARG VLLM_TORCH_VERSION=2.9.0",
        ),
        (
            "ARG VLLM_LMCACHE_ASCEND_VERSION=\n",
            "ARG VLLM_LMCACHE_ASCEND_VERSION=0.5.9\n",
        ),
    ],
)
def test_cann_vllm_shared_arg_drift_rejected(
    synthetic_template: Path,
    tmp_path: Path,
    old_line: str,
    new_line: str,
) -> None:
    cand = _clone_candidate(synthetic_template, tmp_path)
    shutil.rmtree(cand / ".git")
    dockerfile = cand / "pack" / "cann" / "Dockerfile.vllm.openeuler"
    text = dockerfile.read_text(encoding="utf-8")
    dockerfile.write_text(_replace_once(text, old_line, new_line), encoding="utf-8")

    with pytest.raises(vc_mod.ValidationError, match=r"ARG|parity|must match"):
        vc_mod.validate_candidate(cand)


def test_cann_vllm_ray_patch_and_hixl_parity_rejects_drift(
    synthetic_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(synthetic_template, tmp_path)
    shutil.rmtree(cand / ".git")
    dockerfile = cand / "pack" / "cann" / "Dockerfile.vllm.openeuler"
    orig = dockerfile.read_text(encoding="utf-8")

    # Ray client pin drift
    dockerfile.write_text(
        _replace_once(
            orig,
            f"ray[client]{SYNTH_CANN_RAY_SPEC}",
            "ray[client]==2.47.1",
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"ray"):
        vc_mod.validate_candidate(cand)

    # Ray default pin drift
    dockerfile.write_text(
        _replace_once(
            orig,
            f"ray[default]{SYNTH_CANN_RAY_SPEC}",
            "ray[default]==2.47.1",
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"ray"):
        vc_mod.validate_candidate(cand)

    # Patch hook drift
    dockerfile.write_text(
        _replace_once(
            orig,
            "/workspace/patches/vllm_omni/*.patch",
            "/workspace/no_patches/*.patch",
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"patch"):
        vc_mod.validate_candidate(cand)

    # Missing HIXL pairing gate in openEuler recipe
    dockerfile.write_text(
        _replace_once(orig, "HIXL_DATADIST_MISMATCH", "HIXL_PAIRING_CHECK_REMOVED"),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"carries no symbol-pairing gate"):
        vc_mod.validate_candidate(cand)


def test_ray_pins_must_be_stable_rejects_prereleases(
    synthetic_template: Path,
    tmp_path: Path,
) -> None:
    # Positive: the recorded stable ray holds pass unchanged.
    cand = _clone_candidate(synthetic_template, tmp_path / "baseline")
    shutil.rmtree(cand / ".git")
    vc_mod.validate_candidate(cand)

    # Negative: a prerelease RAY_VERSION heredoc pin is rejected.
    cand = _clone_candidate(synthetic_template, tmp_path / "cuda_prerelease")
    shutil.rmtree(cand / ".git")
    dockerfile = cand / "pack" / "cuda" / "Dockerfile.vllm"
    text = dockerfile.read_text(encoding="utf-8")
    dockerfile.write_text(
        _replace_once(
            text,
            f"RAY_VERSION={SYNTH_RAY_VERSION}",
            "RAY_VERSION=2.58.2rc0",
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"ray pin '2\.58\.2rc0' must be a stable release",
    ):
        vc_mod.validate_candidate(cand)

    # Negative: a prerelease bound in the CANN inline range is rejected on
    # both flavor Dockerfiles, which must stay in lockstep.
    cand = _clone_candidate(synthetic_template, tmp_path / "cann_prerelease")
    shutil.rmtree(cand / ".git")
    for rel in ("pack/cann/Dockerfile.vllm", "pack/cann/Dockerfile.vllm.openeuler"):
        dockerfile = cand / rel
        text = dockerfile.read_text(encoding="utf-8")
        assert f"ray[client]{SYNTH_CANN_RAY_SPEC}" in text
        assert f"ray[default]{SYNTH_CANN_RAY_SPEC}" in text
        dockerfile.write_text(
            text.replace("<=2.48.0", "<=2.49.0rc1"),
            encoding="utf-8",
        )
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"ray pin '2\.49\.0rc1' must be a stable release",
    ):
        vc_mod.validate_candidate(cand)


def test_ray_canonical_package_key_accepted_and_alias_names_rejected(
    synthetic_template: Path,
    tmp_path: Path,
) -> None:
    def _mutate_ray_package(proposal: object, name: str, version: str) -> None:
        raw_subs = proposal["subscriptions"]  # type: ignore[index]
        subs = (
            [("cuda/vllm", raw_subs["cuda/vllm"])]
            if isinstance(raw_subs, dict)
            else [
                (item.get("subscription"), item)
                for item in raw_subs
                if item.get("subscription") == "cuda/vllm"
            ]
        )
        assert subs, "cuda/vllm subscription missing from baseline proposal"
        _, entry_container = subs[0]
        packages = entry_container["packages"]
        ray_entries = [p for p in packages if p.get("name") == "ray"]
        assert ray_entries, "baseline proposal must carry the real ray entry"
        ray_entries[0]["name"] = name
        ray_entries[0]["version"] = version

    def _write(cand: Path, name: str, version: str) -> None:
        proposal_file = cand / ".auto-sync" / "proposal.json"
        proposal = json.loads(proposal_file.read_text(encoding="utf-8"))
        _mutate_ray_package(proposal, name, version)
        proposal_file.write_text(
            json.dumps(proposal, indent=2) + "\n",
            encoding="utf-8",
        )

    # Positive: the baseline's real ray entry (canonical key, stable
    # version) validates as-is.
    cand = _clone_candidate(synthetic_template, tmp_path / "canonical_ray")
    shutil.rmtree(cand / ".git")
    vc_mod.validate_candidate(cand)

    # Negative: a distribution alias is not a canonical key.
    cand = _clone_candidate(synthetic_template, tmp_path / "alias_name")
    shutil.rmtree(cand / ".git")
    _write(cand, "ray-core", SYNTH_RAY_VERSION)
    with pytest.raises(vc_mod.ValidationError, match=r"unknown package name"):
        vc_mod.validate_candidate(cand)

    # Negative: a prerelease ray version is never whitelisted in
    # pack/prereleases.yaml.
    cand = _clone_candidate(synthetic_template, tmp_path / "prerelease_version")
    shutil.rmtree(cand / ".git")
    _write(cand, "ray", "2.62.0rc0")
    with pytest.raises(
        vc_mod.ValidationError,
        match=r"prerelease .* is not whitelisted",
    ):
        vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "rel_dockerfile",
    [
        "pack/cuda/Dockerfile.vllm",
        "pack/rocm/Dockerfile.vllm",
        "pack/cann/Dockerfile.vllm",
        "pack/cann/Dockerfile.vllm.openeuler",
    ],
)
def test_vllm_fastokens_lockstep_rejects_drift_across_all_four_dockerfiles(
    synthetic_template: Path,
    tmp_path: Path,
    rel_dockerfile: str,
) -> None:
    cand = _clone_candidate(synthetic_template, tmp_path)
    shutil.rmtree(cand / ".git")
    dockerfile = cand / rel_dockerfile
    text = dockerfile.read_text(encoding="utf-8")
    dockerfile.write_text(
        _replace_once(
            text,
            f"fastokens=={SYNTH_FASTOKENS_VERSION}",
            "fastokens==0.3.5",
        ),
        encoding="utf-8",
    )

    with pytest.raises(vc_mod.ValidationError, match=r"fastokens"):
        vc_mod.validate_candidate(cand)


@pytest.mark.parametrize(
    "old_text, new_text, expected_match",
    [
        (
            "ARG CANN_ARCHS=950",
            "ARG CANN_ARCHS=910b",
            r"CANN_ARCHS.*950",
        ),
        (
            f"ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a5-openeuler",
            f"ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a5",
            r"-openeuler",
        ),
        (
            "dnf clean all",
            "apt-get update && dnf clean all",
            r"apt-get|dpkg",
        ),
        (
            "dnf clean all",
            "dpkg-reconfigure tzdata && dnf clean all",
            r"apt-get|dpkg",
        ),
        (
            "dnf clean all",
            "apt install -y curl && dnf clean all",
            r"apt|dpkg|update-alternatives",
        ),
        (
            "dnf clean all",
            "update-alternatives --list python && dnf clean all",
            r"apt|dpkg|update-alternatives",
        ),
        (
            f"ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a5-openeuler",
            f"ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-openeuler",
            r"-a5-openeuler|-950-openeuler",
        ),
        (
            "export LD_PRELOAD=/usr/lib64/libjemalloc.so.2:\\${LD_PRELOAD}",
            "export LD_PRELOAD=/usr/lib/$(uname -m)-linux-gnu/libjemalloc.so.2:\\${LD_PRELOAD}",
            r"LD_PRELOAD|jemalloc",
        ),
    ],
)
def test_cann_openeuler_dockerfile_sanity_rejects_bad_defaults_and_debian_tools(
    synthetic_template: Path,
    tmp_path: Path,
    old_text: str,
    new_text: str,
    expected_match: str,
) -> None:
    cand = _clone_candidate(synthetic_template, tmp_path)
    shutil.rmtree(cand / ".git")
    dockerfile = cand / "pack" / "cann" / "Dockerfile.vllm.openeuler"
    text = dockerfile.read_text(encoding="utf-8")
    dockerfile.write_text(_replace_once(text, old_text, new_text), encoding="utf-8")

    with pytest.raises(vc_mod.ValidationError, match=expected_match):
        vc_mod.validate_candidate(cand)


def test_cann_openeuler_comment_and_bypass_hardening(
    synthetic_template: Path,
    tmp_path: Path,
) -> None:
    cand = _clone_candidate(synthetic_template, tmp_path)
    shutil.rmtree(cand / ".git")
    ubuntu_df = cand / "pack" / "cann" / "Dockerfile.vllm"
    oe_df = cand / "pack" / "cann" / "Dockerfile.vllm.openeuler"
    orig_ubuntu = ubuntu_df.read_text(encoding="utf-8")
    orig_oe = oe_df.read_text(encoding="utf-8")

    # Positive: a `#` comment mentioning apt-get must NOT trigger false rejection.
    oe_df.write_text(
        _replace_once(
            orig_oe,
            "# Tools",
            "# Tools: openEuler uses dnf instead of apt-get or dpkg",
        ),
        encoding="utf-8",
    )
    vc_mod.validate_candidate(cand)

    # Commented-out HIXL mismatch line must be rejected.
    oe_df.write_text(
        _replace_once(
            orig_oe,
            'echo "HIXL_DATADIST_MISMATCH:',
            '# echo "HIXL_DATADIST_MISMATCH:',
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"symbol-pairing gate"):
        vc_mod.validate_candidate(cand)

    # Commented-out patch hook must be rejected.
    oe_df.write_text(
        _replace_once(
            orig_oe,
            "&& for f in /workspace/patches/vllm_omni/*.patch;",
            "# && for f in /workspace/patches/vllm_omni/*.patch;",
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"patch"):
        vc_mod.validate_candidate(cand)

    # Trailing inline comment bypass on fastokens must be rejected.
    oe_df.write_text(
        _replace_once(
            orig_oe,
            f"fastokens=={SYNTH_FASTOKENS_VERSION}",
            f"fastokens>=0.1.0 # fastokens=={SYNTH_FASTOKENS_VERSION}",
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"fastokens"):
        vc_mod.validate_candidate(cand)

    # Quoted RAY_VERSION drift across CANN recipes must be rejected.
    ubuntu_df.write_text(
        _replace_once(
            orig_ubuntu,
            f"ray[client]{SYNTH_CANN_RAY_SPEC}\nray[default]{SYNTH_CANN_RAY_SPEC}",
            'RAY_VERSION="2.54.0"\nray[client]==${RAY_VERSION}\nray[default]==${RAY_VERSION}',
        ),
        encoding="utf-8",
    )
    oe_df.write_text(
        _replace_once(
            orig_oe,
            f"ray[client]{SYNTH_CANN_RAY_SPEC}\nray[default]{SYNTH_CANN_RAY_SPEC}",
            'RAY_VERSION="2.48.0"\nray[client]==${RAY_VERSION}\nray[default]==${RAY_VERSION}',
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"ray"):
        vc_mod.validate_candidate(cand)
    ubuntu_df.write_text(orig_ubuntu, encoding="utf-8")

    # Deleting vllm-router install step while keeping ARG VLLM_ROUTER_VERSION must be rejected.
    oe_df.write_text(
        _replace_once(
            orig_oe,
            "vllm-router==${VLLM_ROUTER_VERSION}",
            "true",
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"vllm-router"):
        vc_mod.validate_candidate(cand)

    # Non-ready CANN_BASE_IMAGE plugin version drift between CANN recipes must be rejected.
    oe_df.write_text(
        _replace_once(
            orig_oe,
            f"ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v{SYNTH_VLLM_ASCEND_VERSION}-a5-openeuler",
            "ARG CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.9.0.post2-a5-openeuler",
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"plugin version parity"):
        vc_mod.validate_candidate(cand)

    # Post-FROM stage ARG override must be rejected.
    oe_df.write_text(
        _replace_once(
            orig_oe,
            "ARG VLLM_HIXL_COMMIT\n",
            "ARG VLLM_HIXL_COMMIT=1111111111111111111111111111111111111111\n",
        ),
        encoding="utf-8",
    )
    with pytest.raises(vc_mod.ValidationError, match=r"after FROM"):
        vc_mod.validate_candidate(cand)
    oe_df.write_text(orig_oe, encoding="utf-8")

    # Positive: flavored rule omitting CANN_ARCHS/CANN_BASE_IMAGE falls back to Dockerfile.vllm.openeuler defaults.
    matrix_path = cand / "pack" / "matrix.yaml"
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    matrix["rules"][0]["args"] = [
        a
        for a in matrix["rules"][0]["args"]
        if not a.startswith(("CANN_ARCHS=", "CANN_BASE_IMAGE="))
    ]
    matrix_path.write_text(
        yaml.safe_dump(matrix, sort_keys=False),
        encoding="utf-8",
    )
    vc_mod.validate_candidate(cand)
