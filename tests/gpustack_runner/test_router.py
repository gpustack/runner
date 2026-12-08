from __future__ import annotations

import json
from pathlib import Path

import pytest

from gpustack_runner import (
    Router,
    list_routers,
    list_service_routers,
)
from gpustack_runner.router import build_service_routers


def test_bundled_router_catalog_schema_and_entries():
    raw_path = (
        Path(__file__).resolve().parents[2] / "gpustack_runner" / "router.py.json"
    )
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    assert isinstance(raw, list)

    forbidden_keys = {
        "backend",
        "backend_version",
        "original_backend_version",
        "backend_variant",
    }
    seen_keys: set[tuple[str, str, str, str]] = set()
    for row in raw:
        assert not (forbidden_keys & set(row.keys()))
        key = (
            row["service"],
            row["service_version"],
            row["variant"],
            row["platform"],
        )
        assert key not in seen_keys
        seen_keys.add(key)
        assert row["role_image"]["programs"]

    list_routers.cache_clear()
    list_service_routers.cache_clear()
    routers = list_routers()
    assert len(routers) == len(raw)
    service_routers = list_service_routers()
    assert {sr.service for sr in service_routers} == {r.service for r in routers}


def test_router_catalog_fixture_schema_and_queries(tmp_path):
    fixture_rows = [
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
    catalog = tmp_path / "router.py.json"
    catalog.write_text(json.dumps(fixture_rows), encoding="utf-8")

    routers = list_routers(data_path=catalog)
    assert len(routers) == 5
    services = {r.service for r in routers}
    assert services == {"vllm-router", "sgl-router", "mindie-motor"}

    motor = next(r for r in routers if r.service == "mindie-motor")
    assert motor.variant == "vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    assert motor.platform == "linux/arm64"
    assert motor.role_image is not None
    assert motor.role_image["motor"]["engine"] == "vllm-ascend"
    assert [p["name"] for p in motor.role_image["programs"]] == [
        "MindIE-Motor",
        "KV Conductor",
    ]

    grouped = list_service_routers(data_path=catalog)
    assert [sr.service for sr in grouped] == [
        "mindie-motor",
        "sgl-router",
        "vllm-router",
    ]


def test_router_optional_fields_omitted_when_none():
    minimal = {
        "service": "vllm-router",
        "service_version": "0.1.17",
        "platform": "linux/amd64",
        "docker_image": "gpustack/mirrored-vllm-router:v0.1.17",
    }
    router = Router.from_dict(minimal)
    assert router.variant == ""
    assert router.deprecated is False
    assert router.image_index_digest is None
    assert router.image_manifest_digest is None
    assert router.role_image is None
    serialized = router.to_dict()
    assert "image_index_digest" not in serialized
    assert "image_manifest_digest" not in serialized
    assert "role_image" not in serialized


def test_list_routers_filtering_and_validation(tmp_path):
    vllm_17 = {
        "service": "vllm-router",
        "service_version": "0.1.17",
        "variant": "",
        "platform": "linux/amd64",
        "docker_image": "gpustack/mirrored-vllm-router:v0.1.17",
        "deprecated": False,
        "image_manifest_digest": "sha256:" + "a" * 64,
        "role_image": {
            "programs": [
                {
                    "name": "vLLM Router",
                    "version": "0.1.17",
                    "entrypoint": ["/usr/local/bin/vllm-router"],
                },
            ],
        },
    }
    vllm_16_depr = {
        **vllm_17,
        "service_version": "0.1.16",
        "docker_image": "gpustack/mirrored-vllm-router:v0.1.16",
        "deprecated": True,
    }
    motor_a2 = {
        "service": "mindie-motor",
        "service_version": "3.3.0b1",
        "variant": "vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12",
        "platform": "linux/arm64",
        "docker_image": "gpustack/mirrored-mindie-motor:3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12",
        "deprecated": False,
        "image_manifest_digest": "sha256:" + "b" * 64,
        "role_image": {
            "motor": {"engine": "vllm-ascend", "chip": "a2"},
            "programs": [
                {
                    "name": "MindIE-Motor",
                    "version": "3.3.0",
                    "entrypoint": ["python3", "-m", "motor.coordinator.main"],
                },
            ],
        },
    }
    catalog = tmp_path / "router.py.json"
    catalog.write_text(
        json.dumps([vllm_17, vllm_16_depr, motor_a2]),
        encoding="utf-8",
    )

    assert len(list_routers(data_path=catalog)) == 3
    assert [
        r["service_version"]
        for r in list_routers(data_path=catalog, with_deprecated=False, todict=True)
    ] == ["0.1.17", "3.3.0b1"]
    assert list_routers(
        data_path=catalog,
        service="vllm-router",
        service_version="0.1.17",
        todict=True,
    ) == [vllm_17]
    assert (
        len(
            list_routers(
                data_path=catalog,
                service="vllm-router",
                service_version_prefix="0.1",
            ),
        )
        == 2
    )
    assert list_routers(
        data_path=catalog,
        variant="vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12",
        todict=True,
    ) == [motor_a2]
    assert list_routers(data_path=catalog, platform="linux/arm64", todict=True) == [
        motor_a2,
    ]
    with pytest.raises(ValueError, match="Invalid keys in kwargs"):
        list_routers(data_path=catalog, backend="cpu")


def test_list_service_routers_groups_and_sorts(tmp_path):
    rows = [
        {
            "service": "vllm-router",
            "service_version": "0.1.9",
            "variant": "",
            "platform": "linux/arm64",
            "docker_image": "gpustack/mirrored-vllm-router:v0.1.9",
            "deprecated": False,
        },
        {
            "service": "vllm-router",
            "service_version": "0.1.17",
            "variant": "",
            "platform": "linux/arm64",
            "docker_image": "gpustack/mirrored-vllm-router:v0.1.17",
            "deprecated": False,
        },
        {
            "service": "vllm-router",
            "service_version": "0.1.17",
            "variant": "",
            "platform": "linux/amd64",
            "docker_image": "gpustack/mirrored-vllm-router:v0.1.17",
            "deprecated": False,
        },
        {
            "service": "mindie-motor",
            "service_version": "3.3.0b1",
            "variant": "b-variant",
            "platform": "linux/arm64",
            "docker_image": "gpustack/mirrored-mindie-motor:3.3.0b1-b-variant",
            "deprecated": False,
        },
        {
            "service": "mindie-motor",
            "service_version": "3.3.0b1",
            "variant": "a-variant",
            "platform": "linux/arm64",
            "docker_image": "gpustack/mirrored-mindie-motor:3.3.0b1-a-variant",
            "deprecated": False,
        },
    ]
    catalog = tmp_path / "router.py.json"
    catalog.write_text(json.dumps(rows), encoding="utf-8")

    grouped = list_service_routers(data_path=catalog)
    assert [s.service for s in grouped] == ["mindie-motor", "vllm-router"]
    assert [v.variant for v in grouped[0].versions[0].variants] == [
        "a-variant",
        "b-variant",
    ]
    assert [v.version for v in grouped[1].versions] == ["0.1.17", "0.1.9"]
    assert [p.platform for p in grouped[1].versions[0].variants[0].platforms] == [
        "linux/amd64",
        "linux/arm64",
    ]

    as_dicts = build_service_routers(list_routers(data_path=catalog), todict=True)
    assert as_dicts == list_service_routers(data_path=catalog, todict=True)
