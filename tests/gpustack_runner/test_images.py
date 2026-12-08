from __future__ import annotations

import argparse
import json
import subprocess

import pytest

from gpustack_runner import list_routers as _real_list_routers
from gpustack_runner.cmds.images import (
    _AVAILABLE_BACKENDS,
    _AVAILABLE_SERVICES,
    CopyImagesSubCommand,
    ListImagesSubCommand,
    ListRoutersSubCommand,
    SaveImagesSubCommand,
    _resolve_source_image,
    list_images,
)

_SAMPLE_ROUTER_CATALOG = [
    {
        "service": "mindie-motor",
        "service_version": "3.3.0b1",
        "variant": "vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12",
        "platform": "linux/arm64",
        "docker_image": (
            "gpustack/mirrored-mindie-motor:"
            "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
        ),
        "image_index_digest": "sha256:" + "1" * 64,
        "image_manifest_digest": "sha256:" + "2" * 64,
        "deprecated": False,
        "role_image": {
            "motor": {
                "engine": "vllm-ascend",
                "engine_version": "0.32.0rc1",
                "chip": "a2",
                "os": "ubuntu22.04",
                "python": "3.12",
            },
            "programs": [
                {
                    "name": "MindIE-Motor",
                    "version": "3.3.0",
                    "entrypoint": ["python3", "-m", "motor.coordinator.main"],
                },
                {
                    "name": "KV Conductor",
                    "version": "0.1.0",
                    "entrypoint": ["python3", "-m", "motor.kv_conductor"],
                },
            ],
        },
    },
    {
        "service": "sgl-router",
        "service_version": "0.1.0",
        "variant": "",
        "platform": "linux/amd64",
        "docker_image": "gpustack/mirrored-sgl-router:v0.1.0",
        "image_index_digest": "sha256:" + "3" * 64,
        "image_manifest_digest": "sha256:" + "4" * 64,
        "deprecated": False,
        "role_image": {
            "programs": [
                {
                    "name": "sgl-router",
                    "version": "0.1.0",
                    "entrypoint": ["/usr/local/bin/sgl-router"],
                },
            ],
        },
    },
    {
        "service": "sgl-router",
        "service_version": "0.1.0",
        "variant": "",
        "platform": "linux/arm64",
        "docker_image": "gpustack/mirrored-sgl-router:v0.1.0",
        "image_index_digest": "sha256:" + "3" * 64,
        "image_manifest_digest": "sha256:" + "5" * 64,
        "deprecated": False,
        "role_image": {
            "programs": [
                {
                    "name": "sgl-router",
                    "version": "0.1.0",
                    "entrypoint": ["/usr/local/bin/sgl-router"],
                },
            ],
        },
    },
    {
        "service": "vllm-router",
        "service_version": "0.1.17",
        "variant": "",
        "platform": "linux/amd64",
        "docker_image": "gpustack/mirrored-vllm-router:v0.1.17",
        "image_index_digest": "sha256:" + "6" * 64,
        "image_manifest_digest": "sha256:" + "7" * 64,
        "deprecated": False,
        "role_image": {
            "programs": [
                {
                    "name": "vLLM Router",
                    "version": "0.1.17",
                    "entrypoint": ["/usr/local/bin/vllm-router"],
                },
            ],
        },
    },
    {
        "service": "vllm-router",
        "service_version": "0.1.17",
        "variant": "",
        "platform": "linux/arm64",
        "docker_image": "gpustack/mirrored-vllm-router:v0.1.17",
        "image_index_digest": "sha256:" + "6" * 64,
        "image_manifest_digest": "sha256:" + "8" * 64,
        "deprecated": False,
        "role_image": {
            "programs": [
                {
                    "name": "vLLM Router",
                    "version": "0.1.17",
                    "entrypoint": ["/usr/local/bin/vllm-router"],
                },
            ],
        },
    },
]


@pytest.fixture
def sample_router_catalog(tmp_path, monkeypatch):
    catalog_path = tmp_path / "router.py.json"
    catalog_path.write_text(json.dumps(_SAMPLE_ROUTER_CATALOG), encoding="utf-8")

    def _list_routers_with_fixture(**kwargs):
        kwargs.setdefault("data_path", catalog_path)
        return _real_list_routers(**kwargs)

    monkeypatch.setattr(
        "gpustack_runner.cmds.images.list_routers",
        _list_routers_with_fixture,
    )
    return catalog_path


def test_available_backends_and_services_exclude_cpu_and_routers():
    assert "cpu" not in _AVAILABLE_BACKENDS
    assert "vllm-router" not in _AVAILABLE_SERVICES
    assert "sgl-router" not in _AVAILABLE_SERVICES
    assert "mindie-motor" not in _AVAILABLE_SERVICES

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    ListImagesSubCommand.register(subparsers)
    with pytest.raises(SystemExit):
        parser.parse_args(["list-images", "--backend", "cpu"])
    with pytest.raises(SystemExit):
        parser.parse_args(["list-images", "--service", "vllm-router"])


@pytest.mark.usefixtures("sample_router_catalog")
def test_list_images_default_excludes_routers_and_with_routers_includes_them():
    default_names = {img.name for img in list_images()}
    assert default_names
    assert not any(
        n.startswith("gpustack/mirrored-vllm-router:") for n in default_names
    )
    assert not any(n.startswith("gpustack/mirrored-sgl-router:") for n in default_names)
    assert not any(
        n.startswith("gpustack/mirrored-mindie-motor:") for n in default_names
    )

    images = list_images(with_routers=True)
    by_name = {img.name: img for img in images}

    vllm_router = next(
        name for name in by_name if name.startswith("gpustack/mirrored-vllm-router:")
    )
    sgl_router = next(
        name for name in by_name if name.startswith("gpustack/mirrored-sgl-router:")
    )
    mindie_motor = next(
        name for name in by_name if name.startswith("gpustack/mirrored-mindie-motor:")
    )

    assert set(by_name[vllm_router].platforms) == {"linux/amd64", "linux/arm64"}
    assert set(by_name[sgl_router].platforms) == {"linux/amd64", "linux/arm64"}
    assert by_name[mindie_motor].platforms == ["linux/arm64"]

    # Platform filtering keeps only routers supporting that platform.
    amd64_names = {
        img.name for img in list_images(platform="linux/amd64", with_routers=True)
    }
    assert vllm_router in amd64_names
    assert sgl_router in amd64_names
    assert mindie_motor not in amd64_names

    arm64_names = {
        img.name for img in list_images(platform="linux/arm64", with_routers=True)
    }
    assert {vllm_router, sgl_router, mindie_motor}.issubset(arm64_names)


@pytest.mark.usefixtures("sample_router_catalog")
def test_list_images_with_routers_companion_filtering():
    all_names = {img.name for img in list_images(with_routers=True)}
    vllm_router = next(
        name for name in all_names if name.startswith("gpustack/mirrored-vllm-router:")
    )
    sgl_router = next(
        name for name in all_names if name.startswith("gpustack/mirrored-sgl-router:")
    )
    mindie_motor = next(
        name for name in all_names if name.startswith("gpustack/mirrored-mindie-motor:")
    )

    # CUDA backend + with_routers includes vllm-router & sgl-router, excludes mindie-motor.
    cuda_names = {img.name for img in list_images(backend="cuda", with_routers=True)}
    assert vllm_router in cuda_names
    assert sgl_router in cuda_names
    assert mindie_motor not in cuda_names

    # Without with_routers, CUDA excludes routers.
    cuda_only = {img.name for img in list_images(backend="cuda")}
    assert cuda_only
    assert vllm_router not in cuda_only
    assert sgl_router not in cuda_only
    assert mindie_motor not in cuda_only

    # CUDA + backend_version still includes companion routers.
    cuda_129_names = {
        img.name
        for img in list_images(
            backend="cuda",
            backend_version="12.9",
            with_routers=True,
        )
    }
    assert vllm_router in cuda_129_names
    assert sgl_router in cuda_129_names
    assert mindie_motor not in cuda_129_names

    # CUDA + service=vllm includes only vllm-router.
    cuda_vllm_names = {
        img.name
        for img in list_images(backend="cuda", service="vllm", with_routers=True)
    }
    assert vllm_router in cuda_vllm_names
    assert sgl_router not in cuda_vllm_names
    assert mindie_motor not in cuda_vllm_names

    # CUDA + service=sglang includes only sgl-router.
    cuda_sglang_names = {
        img.name
        for img in list_images(backend="cuda", service="sglang", with_routers=True)
    }
    assert sgl_router in cuda_sglang_names
    assert vllm_router not in cuda_sglang_names
    assert mindie_motor not in cuda_sglang_names

    # CUDA + service=voxbox has no companion routers.
    cuda_voxbox_names = {
        img.name
        for img in list_images(backend="cuda", service="voxbox", with_routers=True)
    }
    assert cuda_voxbox_names
    assert vllm_router not in cuda_voxbox_names
    assert sgl_router not in cuda_voxbox_names
    assert mindie_motor not in cuda_voxbox_names

    # CANN + arm64 includes vllm-router, sgl-router, and mindie-motor.
    cann_arm64_names = {
        img.name
        for img in list_images(
            backend="cann",
            platform="linux/arm64",
            with_routers=True,
        )
    }
    assert {vllm_router, sgl_router, mindie_motor}.issubset(cann_arm64_names)

    # CANN + amd64 includes routers, excludes arm64-only mindie-motor.
    cann_amd64_names = {
        img.name
        for img in list_images(
            backend="cann",
            platform="linux/amd64",
            with_routers=True,
        )
    }
    assert vllm_router in cann_amd64_names
    assert sgl_router in cann_amd64_names
    assert mindie_motor not in cann_amd64_names

    # CANN + service=mindie + arm64 includes only mindie-motor.
    cann_mindie_arm64 = {
        img.name
        for img in list_images(
            backend="cann",
            service="mindie",
            platform="linux/arm64",
            with_routers=True,
        )
    }
    assert mindie_motor in cann_mindie_arm64
    assert vllm_router not in cann_mindie_arm64
    assert sgl_router not in cann_mindie_arm64

    # Non-existent backend version returns empty list (no spurious routers).
    assert list_images(backend="cuda", backend_version="99.9", with_routers=True) == []
    assert list_images(backend_version_prefix="99", with_routers=True) == []
    assert list_images(backend="rocm", platform="linux/arm64", with_routers=True) == []


def test_resolve_source_image_preserves_explicit_registry():
    custom_motor = "swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor:3.3.0b1"
    mirrored_router = "gpustack/mirrored-vllm-router:v0.1.17"
    runner = "gpustack/runner:cuda13.0-vllm0.29.0"

    assert (
        _resolve_source_image(custom_motor, source="docker.io", source_namespace=None)
        == custom_motor
    )
    assert (
        _resolve_source_image(
            mirrored_router,
            source="docker.io",
            source_namespace=None,
        )
        == f"docker.io/{mirrored_router}"
    )
    assert (
        _resolve_source_image(
            mirrored_router,
            source="quay.io",
            source_namespace=None,
        )
        == f"quay.io/{mirrored_router}"
    )
    assert (
        _resolve_source_image(runner, source="docker.io", source_namespace=None)
        == f"docker.io/{runner}"
    )
    assert (
        _resolve_source_image(
            custom_motor,
            source="mirror.internal",
            source_namespace="airgap",
        )
        == "mirror.internal/airgap/mindie-motor:3.3.0b1"
    )


@pytest.mark.usefixtures("sample_router_catalog")
def test_cli_list_routers_command(capsys):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    ListRoutersSubCommand.register(subparsers)

    args = parser.parse_args(["list-routers", "--format", "json"])
    ListRoutersSubCommand(args).run()
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 5
    services = {item["service"] for item in payload}
    assert services == {"vllm-router", "sgl-router", "mindie-motor"}

    # Text output deduplicates multi-platform image names.
    text_args = parser.parse_args(["list-routers", "--service", "vllm-router"])
    ListRoutersSubCommand(text_args).run()
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == ["gpustack/mirrored-vllm-router:v0.1.17"]

    # Platform filter excludes arm64-only mindie-motor on amd64.
    amd64_args = parser.parse_args(
        ["list-routers", "--platform", "linux/amd64", "--format", "json"],
    )
    ListRoutersSubCommand(amd64_args).run()
    amd64_services = {item["service"] for item in json.loads(capsys.readouterr().out)}
    assert amd64_services == {"vllm-router", "sgl-router"}

    # --with-deprecated flag accepted.
    depr_args = parser.parse_args(
        ["list-routers", "--service", "sgl-router", "--with-deprecated"],
    )
    ListRoutersSubCommand(depr_args).run()
    assert capsys.readouterr().out.strip() == "gpustack/mirrored-sgl-router:v0.1.0"


@pytest.mark.usefixtures("sample_router_catalog")
def test_cli_list_images_with_routers_flag(capsys):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    ListImagesSubCommand.register(subparsers)

    without_args = parser.parse_args(
        ["list-images", "--backend", "cuda", "--service", "vllm", "--format", "json"],
    )
    ListImagesSubCommand(without_args).run()
    without_names = {item["name"] for item in json.loads(capsys.readouterr().out)}
    assert not any(
        n.startswith("gpustack/mirrored-vllm-router:") for n in without_names
    )

    with_args = parser.parse_args(
        [
            "list-images",
            "--backend",
            "cuda",
            "--service",
            "vllm",
            "--with-routers",
            "--format",
            "json",
        ],
    )
    ListImagesSubCommand(with_args).run()
    with_names = {item["name"] for item in json.loads(capsys.readouterr().out)}
    assert any(n.startswith("gpustack/mirrored-vllm-router:") for n in with_names)
    assert not any(n.startswith("gpustack/mirrored-sgl-router:") for n in with_names)


@pytest.mark.usefixtures("sample_router_catalog")
def test_cli_save_and_copy_images_with_routers(
    monkeypatch,
    tmp_path,
):
    commands: list[list[str]] = []

    def fake_execute(*, command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(args=command, returncode=0)

    monkeypatch.setattr(
        "gpustack_runner.cmds.images._ensure_required_tools",
        lambda: None,
    )
    monkeypatch.setattr("gpustack_runner.cmds.images._execute_command", fake_execute)
    monkeypatch.setattr("gpustack_runner.cmds.images.time.sleep", lambda _: None)

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    SaveImagesSubCommand.register(subparsers)
    CopyImagesSubCommand.register(subparsers)

    cuda_vllm_args = parser.parse_args(
        [
            "save-images",
            "--backend",
            "cuda",
            "--service",
            "vllm",
            "--with-routers",
            str(tmp_path / "cuda-vllm"),
        ],
    )
    SaveImagesSubCommand(cuda_vllm_args).run()

    cuda_sources = [cmd[-2] for cmd in commands]
    assert any(
        src.startswith("docker://docker.io/gpustack/runner:cuda") and "-vllm" in src
        for src in cuda_sources
    )
    assert any(
        src.startswith("docker://docker.io/gpustack/mirrored-vllm-router:")
        for src in cuda_sources
    )
    assert not any(
        src.startswith("docker://docker.io/gpustack/mirrored-sgl-router:")
        for src in cuda_sources
    )
    assert not any(
        src.startswith("docker://docker.io/gpustack/mirrored-mindie-motor:")
        for src in cuda_sources
    )

    commands.clear()
    copy_args = parser.parse_args(
        [
            "copy-images",
            "--backend",
            "cann",
            "--platform",
            "linux/arm64",
            "--with-routers",
            "--source",
            "quay.io",
            "--destination",
            "registry.local:5000",
            "--destination-namespace",
            "airgap",
        ],
    )
    CopyImagesSubCommand(copy_args).run()

    copied_pairs = [(cmd[-2], cmd[-1]) for cmd in commands]
    assert any(
        src.startswith("docker://quay.io/gpustack/runner:cann")
        and dst.startswith("docker://registry.local:5000/airgap/runner:cann")
        for src, dst in copied_pairs
    )
    assert any(
        src.startswith("docker://quay.io/gpustack/mirrored-vllm-router:")
        and dst.startswith(
            "docker://registry.local:5000/airgap/mirrored-vllm-router:",
        )
        for src, dst in copied_pairs
    )
    assert any(
        src.startswith("docker://quay.io/gpustack/mirrored-sgl-router:")
        and dst.startswith(
            "docker://registry.local:5000/airgap/mirrored-sgl-router:",
        )
        for src, dst in copied_pairs
    )
    assert any(
        src.startswith("docker://quay.io/gpustack/mirrored-mindie-motor:")
        and dst.startswith(
            "docker://registry.local:5000/airgap/mirrored-mindie-motor:",
        )
        for src, dst in copied_pairs
    )


@pytest.mark.usefixtures("sample_router_catalog")
def test_cli_copy_images_preserves_multi_segment_source_namespace(
    monkeypatch,
):
    commands: list[list[str]] = []

    def fake_execute(*, command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(args=command, returncode=0)

    monkeypatch.setattr(
        "gpustack_runner.cmds.images._ensure_required_tools",
        lambda: None,
    )
    monkeypatch.setattr("gpustack_runner.cmds.images._execute_command", fake_execute)
    monkeypatch.setattr("gpustack_runner.cmds.images.time.sleep", lambda _: None)

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    CopyImagesSubCommand.register(subparsers)

    # Without --destination-namespace, multi-segment --source-namespace a/b is
    # preserved intact on the destination for both runner and router images.
    copy_args = parser.parse_args(
        [
            "copy-images",
            "--backend",
            "cuda",
            "--service",
            "vllm",
            "--with-routers",
            "--source",
            "quay.io",
            "--source-namespace",
            "a/b",
            "--destination",
            "reg.local",
        ],
    )
    CopyImagesSubCommand(copy_args).run()

    copied_pairs = [(cmd[-2], cmd[-1]) for cmd in commands]
    assert copied_pairs
    assert any(
        src.startswith("docker://quay.io/a/b/runner:cuda")
        and dst.startswith("docker://reg.local/a/b/runner:cuda")
        for src, dst in copied_pairs
    )
    assert any(
        src.startswith("docker://quay.io/a/b/mirrored-vllm-router:")
        and dst.startswith("docker://reg.local/a/b/mirrored-vllm-router:")
        for src, dst in copied_pairs
    )
    assert not any(
        "/b/runner:" in dst and "/a/b/runner:" not in dst for _, dst in copied_pairs
    )

    # With an explicit --destination-namespace, the destination uses it cleanly.
    commands.clear()
    override_args = parser.parse_args(
        [
            "copy-images",
            "--backend",
            "cuda",
            "--service",
            "vllm",
            "--with-routers",
            "--source",
            "quay.io",
            "--source-namespace",
            "a/b",
            "--destination",
            "reg.local",
            "--destination-namespace",
            "c/d",
        ],
    )
    CopyImagesSubCommand(override_args).run()

    override_pairs = [(cmd[-2], cmd[-1]) for cmd in commands]
    assert any(
        src.startswith("docker://quay.io/a/b/runner:cuda")
        and dst.startswith("docker://reg.local/c/d/runner:cuda")
        for src, dst in override_pairs
    )
    assert any(
        src.startswith("docker://quay.io/a/b/mirrored-vllm-router:")
        and dst.startswith("docker://reg.local/c/d/mirrored-vllm-router:")
        for src, dst in override_pairs
    )


def test_empty_router_catalog_works_cleanly(tmp_path, monkeypatch, capsys):
    # Bundled router.py.json (clean-slate empty list) works without error.
    default_images = {img.name for img in list_images()}
    bundled_with_routers = {img.name for img in list_images(with_routers=True)}
    assert default_images.issubset(bundled_with_routers)

    empty_catalog = tmp_path / "empty-router.py.json"
    empty_catalog.write_text("[]\n", encoding="utf-8")
    assert {
        img.name
        for img in list_images(with_routers=True, router_data_path=empty_catalog)
    } == default_images

    monkeypatch.setattr(
        "gpustack_runner.cmds.images.list_routers",
        lambda **kw: _real_list_routers(data_path=empty_catalog, **kw),
    )
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    ListRoutersSubCommand.register(subparsers)

    ListRoutersSubCommand(parser.parse_args(["list-routers"])).run()
    assert capsys.readouterr().out.strip() == "No matching routers found."

    ListRoutersSubCommand(
        parser.parse_args(["list-routers", "--format", "json"]),
    ).run()
    assert capsys.readouterr().out.strip() == "No matching routers found."
