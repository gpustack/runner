"""Verify the ray split-container fallback patch and its recipe wiring.

The recipes install ray from upstream wheels, then patch the installed
`ray/_private/services.py` through the same `patch -p1` step the vLLM
patches use. These tests stay at the logic level: they reconstruct the
patch's declared pre-image from its own hunks, apply it with GNU patch,
and assert the declared post-image, without any network or image build.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

# Subprocess calls invoke a fixed patch binary on temporary directories.
# ruff: noqa: S603

ROOT = Path(__file__).resolve().parents[2]
PATCH_NAME = "0001-restore-split-container-driver-fallback.patch"
PATCH_PATHS = {
    "pack/cuda/patches/ray/" + PATCH_NAME,
    "pack/rocm/patches/ray/" + PATCH_NAME,
}
RAY_VERSION = "2.56.1"


def _parse_hunks(text: str) -> list[tuple[str, ...]]:
    """Return per-hunk line tuples: (' ', context) ('-', pre) ('+', post)."""
    hunks: list[tuple[str, ...]] = []
    current: list[tuple[str, ...]] = []
    for line in text.splitlines():
        if line.startswith(("--- ", "+++ ")):
            continue
        if line.startswith("@@"):
            if current:
                hunks.append(tuple(current))
            current = []
            continue
        if line[:1] in {" ", "-", "+"}:
            current.append((line[:1], line[1:]))
    if current:
        hunks.append(tuple(current))
    assert hunks, "patch carries no hunks"
    return hunks


def _image(hunks: list[tuple[str, ...]], keep: str) -> list[str]:
    """Reconstruct one side of the diff: keep in {'-', '+'}."""
    lines: list[str] = []
    for hunk in hunks:
        for kind, content in hunk:
            if kind in (" ", keep):
                lines.append(content)
    return lines


def test_ray_patch_applies_to_its_declared_pre_image(tmp_path: Path) -> None:
    patch_file = ROOT / "pack/cuda/patches/ray" / PATCH_NAME
    text = patch_file.read_text(encoding="utf-8")
    hunks = _parse_hunks(text)
    pre = _image(hunks, "-")
    post = _image(hunks, "+")

    services = tmp_path / "ray/_private"
    services.mkdir(parents=True)
    (services / "services.py").write_text("\n".join(pre) + "\n", encoding="utf-8")

    patch_bin = shutil.which("patch")
    assert patch_bin is not None
    result = subprocess.run(
        [patch_bin, "-p1", "--batch", "-i", str(patch_file)],
        check=False,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    patched = (services / "services.py").read_text(encoding="utf-8").splitlines()
    assert patched == post
    # The recipe's Patch step greps this marker to fail the build loudly.
    assert "ray-project/ray#61029" in "\n".join(patched)


def test_ray_patch_restores_fallback_only_without_explicit_filters() -> None:
    """The patch keeps #61029's strict filtering for explicit requests.

    Both restored paths are gated on `explicit_filters`, so a driver that
    passes a node_ip_address, node_name, or temp_dir keeps the strict
    behavior ray >= 2.55 introduced.
    """
    text = (ROOT / "pack/cuda/patches/ray" / PATCH_NAME).read_text(encoding="utf-8")
    assert "explicit_filters = any((node_ip_address, node_name, temp_dir))" in text
    assert "if not explicit_filters" in text
    # The no-raylet wait stays bounded before the fallback fires.
    assert "time.time() - start_time > 5" in text


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_vllm_recipes_wire_the_ray_patch(backend: str) -> None:
    dockerfile = (ROOT / f"pack/{backend}/Dockerfile.vllm").read_text(encoding="utf-8")

    # The pin moves off 2.54.0: Python 3.14 wheels require ray >= 2.55.
    assert f"RAY_VERSION={RAY_VERSION}" in dockerfile

    # The Patch step applies the ray patch and fails the build without the
    # restored fallback marker.
    patch_section = dockerfile.split("## Patch", 1)[1].split("\n## ", 1)[0]
    assert "/workspace/patches/ray/*.patch" in patch_section
    assert 'grep -q "ray-project/ray#61029" ray/_private/services.py' in patch_section

    # The patch file exists for this backend's build context.
    patch_file = ROOT / f"pack/{backend}/patches/ray" / PATCH_NAME
    assert patch_file.is_file()
    assert patch_file.read_text(encoding="utf-8").strip()


def test_ray_patch_copies_are_identical_across_backends() -> None:
    contents = {path: (ROOT / path).read_bytes() for path in sorted(PATCH_PATHS)}
    assert len(contents) == len(PATCH_PATHS)
    assert len(set(contents.values())) == 1, "backends must carry the same ray patch"
