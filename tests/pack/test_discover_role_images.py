"""Exercise registry discovery without downloading images or reaching the network."""

from __future__ import annotations

import json
import runpy
import subprocess
from pathlib import Path

import pytest

DISCOVERY = Path(__file__).resolve().parents[2] / "pack" / "discover_role_images.py"
VLLM = "vllm/vllm-router"
SGLANG = "lmsysorg/sgl-router"
MOTOR = "swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor"
IMAGE_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
INDEX = "application/vnd.oci.image.index.v1+json"
AMD64 = "sha256:" + "a" * 64
ARM64 = "sha256:" + "b" * 64
INDEX_DIGEST = "sha256:" + "c" * 64
ATTESTATION = "sha256:" + "d" * 64


def _discover(*, tags, objects, configs=None, source=None):
    commands = {
        **{
            ("ls", repository): "\n".join(values) for repository, values in tags.items()
        },
        **{
            ("digest", f"{repository}:{tag}"): digest
            for repository, tag, digest, _ in objects
        },
        **{
            ("manifest", f"{repository}@{digest}"): json.dumps(manifest)
            for repository, _, digest, manifest in objects
        },
        **{
            ("config", f"{repository}@{digest}"): json.dumps(config)
            for (repository, digest), config in (configs or {}).items()
        },
    }

    def crane(*command):
        return commands[command]

    return runpy.run_path(str(DISCOVERY))["discover"](crane, source=source)


def _index(*platforms):
    return {
        "schemaVersion": 2,
        "mediaType": INDEX,
        "manifests": [
            {
                "mediaType": IMAGE_MANIFEST,
                "platform": {"os": os, "architecture": architecture},
                "digest": digest,
            }
            for os, architecture, digest in platforms
        ],
    }


def _single():
    return {"schemaVersion": 2, "mediaType": IMAGE_MANIFEST}


def _candidate(version, arch, digest, repository=VLLM):
    return {
        "image": f"{repository}:v{version}",
        "release": version,
        "platform": f"linux/{arch}",
        "manifest_digest": digest,
        "index_digest": INDEX_DIGEST,
    }


def _catalog_row(source, version, arch, digest, repository=VLLM):
    return {
        "backend": "cpu",
        "backend_version": "",
        "original_backend_version": "",
        "backend_variant": "",
        "service": source,
        "service_version": version,
        "platform": f"linux/{arch}",
        "docker_image": f"{repository}:v{version}",
        "deprecated": False,
        "image_manifest_digest": digest,
        "image_index_digest": INDEX_DIGEST,
    }


def test_select_newest_verified_release_for_each_platform():
    select = runpy.run_path(str(DISCOVERY))["find_verified_routers"]
    candidates = [
        _candidate("0.1.17", "amd64", AMD64),
        _candidate("0.1.17", "arm64", ARM64),
        _candidate("0.1.18", "amd64", AMD64),
        _candidate("0.1.19rc1", "arm64", ARM64),
    ]
    for arch, expected in (("amd64", "0.1.18"), ("arm64", "0.1.17")):
        assert select(
            candidates,
            [],
            source="vllm-router",
            platform=f"linux/{arch}",
            verify=lambda candidate: {"version": candidate["release"]},
        ) == [{"version": expected}]

    assert (
        select(
            candidates,
            [_catalog_row("vllm-router", "0.1.18", "amd64", AMD64)],
            source="vllm-router",
            platform="linux/amd64",
            verify=lambda _: pytest.fail("a published version should not be rechecked"),
        )
        == []
    )


def test_vllm_waits_for_the_unsuffixed_release_tag():
    select = runpy.run_path(str(DISCOVERY))["find_verified_routers"]
    release = _candidate("0.1.18", "amd64", AMD64)
    alias = {**release, "image": f"{VLLM}:v0.1.18-x86_64"}
    existing = [_catalog_row("vllm-router", "0.1.17", "amd64", AMD64)]
    kwargs = {"source": "vllm-router", "platform": "linux/amd64"}

    def verify(candidate):
        assert candidate == release
        return {"image": candidate["image"]}

    assert select([alias], existing, verify=verify, **kwargs) == []
    with pytest.raises(ValueError, match=r"No verified vllm-router 0\.1\.18"):
        select([alias], existing, verify=verify, exact_version="0.1.18", **kwargs)
    assert select([alias, release], existing, verify=verify, **kwargs) == [
        {"image": f"{VLLM}:v0.1.18"},
    ]


def test_rejected_platform_keeps_older_verified_release(capsys):
    select = runpy.run_path(str(DISCOVERY))["find_verified_routers"]
    candidates = [
        _candidate("0.1.18", "arm64", ARM64),
        _candidate("0.1.17", "arm64", ARM64),
    ]

    def verify(candidate):
        if candidate["release"] == "0.1.18":
            msg = "missing --epd-config"
            raise ValueError(msg)
        return {"version": candidate["release"]}

    kwargs = {"source": "vllm-router", "platform": "linux/arm64", "verify": verify}
    assert select(candidates, [], **kwargs) == [{"version": "0.1.17"}]
    assert "missing --epd-config" in capsys.readouterr().err
    with pytest.raises(ValueError, match=r"No verified vllm-router 0\.1\.18"):
        select(candidates, [], exact_version="0.1.18", **kwargs)


def test_merge_preserves_other_catalog_rows_and_is_idempotent(tmp_path):
    merge = runpy.run_path(str(DISCOVERY))["merge_catalog"]
    target = tmp_path / "runner.py.json"
    engine = {
        "backend": "cuda",
        "service": "vllm",
        "bundles": [{"name": "vllm-router"}],
    }
    manual = _catalog_row("vllm-router", "0.1.17", "arm64", ARM64)
    manual["role_image"] = {
        "programs": [
            {
                "name": "vLLM Router",
                "version": "0.1.17",
                "entrypoint": ["/usr/local/bin/vllm-router"],
            },
        ],
    }
    sglang = _catalog_row("sgl-router", "0.1.0", "amd64", AMD64, SGLANG)
    target.write_text(json.dumps([engine, manual, sglang]))
    amd64 = _catalog_row("vllm-router", "0.1.18", "amd64", AMD64)
    overwritten = _catalog_row("vllm-router", "0.1.17", "arm64", INDEX_DIGEST)

    assert merge(target, "vllm-router", [amd64, overwritten]) == 1
    assert json.loads(target.read_text()) == [engine, manual, amd64, sglang]
    merged = target.read_bytes()
    assert merge(target, "vllm-router", [amd64]) == 0
    assert target.read_bytes() == merged
    with pytest.raises(ValueError, match="Invalid vllm-router"):
        merge(target, "vllm-router", [sglang])
    alias = {**amd64, "docker_image": f"{VLLM}:v0.1.18-x86_64"}
    with pytest.raises(ValueError, match="Invalid vllm-router"):
        merge(target, "vllm-router", [alias])
    assert target.read_bytes() == merged


@pytest.mark.parametrize(
    "source, repository, version, missing",
    [
        ("vllm-router", VLLM, "0.1.18", "--epd-config"),
        ("sgl-router", SGLANG, "0.1.0", "--tokenizer-path"),
    ],
)
def test_native_router_verification_runs_exact_digest_without_network(
    monkeypatch,
    source,
    repository,
    version,
    missing,
):
    module = runpy.run_path(str(DISCOVERY))
    verify = module["verify_router"]
    flags = sorted(module["ROUTER_FLAGS"][source])
    reference = f"{repository}@{ARM64}"
    calls = []
    platform = "linux/arm64"

    def run(command, **_):
        calls.append(command)
        if command[-1] == "--version":
            output = f"{source} {version}\n"
        elif command[-1] == "--help":
            output = "\n".join(flags)
        elif command[1:3] == ["image", "inspect"]:
            output = f"{platform}\n"
        else:
            output = ""
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    candidate = _candidate(version, "arm64", ARM64, repository)

    assert verify("docker", source, candidate) == _catalog_row(
        source,
        version,
        "arm64",
        ARM64,
        repository,
    )
    assert calls[0] == ["docker", "pull", "--platform", "linux/arm64", reference]
    for command in calls[2:]:
        assert reference in command
        assert "--network=none" in command
        assert "--read-only" in command
        assert "--cap-drop=ALL" in command
    help_prefix = (
        ["--prefill", "http://127.0.0.1:19001"] if source == "vllm-router" else []
    )
    assert calls[3][calls[3].index(reference) + 1 :] == [*help_prefix, "--help"]

    flags.remove(missing)
    with pytest.raises(ValueError, match=missing):
        verify("docker", source, candidate)

    platform = "linux/amd64"
    with pytest.raises(ValueError, match="expected linux/arm64"):
        verify("docker", source, candidate)


@pytest.mark.parametrize(
    "source, repository, tag",
    [
        ("vllm-router", VLLM, "v0.1.18"),
        ("sgl-router", SGLANG, "v0.1.0"),
        ("mindie-motor", MOTOR, "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"),
    ],
)
def test_each_source_is_discovered_without_access_to_other_registries(
    source,
    repository,
    tag,
):
    result = _discover(
        tags={repository: [tag]},
        objects=[(repository, tag, INDEX_DIGEST, _index(("linux", "arm64", ARM64)))],
        source=source,
    )

    [candidate] = result["candidates"]
    assert candidate["image"] == f"{repository}:{tag}"
    assert candidate["manifest_digest"] == ARM64


def test_architecture_aliases_share_one_release_without_inventing_an_architecture():
    result = _discover(
        tags={VLLM: ["v0.1.18-x86_64", "latest"], SGLANG: [], MOTOR: []},
        objects=[(VLLM, "v0.1.18-x86_64", AMD64, _single())],
        configs={(VLLM, AMD64): {"os": "linux", "architecture": "amd64"}},
    )

    assert result == {
        "schema_version": 1,
        "candidates": [
            {
                "image": f"{VLLM}:v0.1.18-x86_64",
                "release": "0.1.18",
                "platform": "linux/amd64",
                "manifest_digest": AMD64,
            },
        ],
    }


def test_later_architecture_is_recorded_for_the_same_router_release():
    result = _discover(
        tags={VLLM: ["v0.1.18-x86_64", "v0.1.18-aarch64"], SGLANG: [], MOTOR: []},
        objects=[
            (VLLM, "v0.1.18-x86_64", AMD64, _single()),
            (VLLM, "v0.1.18-aarch64", ARM64, _single()),
        ],
        configs={
            (VLLM, AMD64): {"os": "linux", "architecture": "amd64"},
            (VLLM, ARM64): {"os": "linux", "architecture": "arm64"},
        },
    )

    assert {
        (entry["release"], entry["platform"], entry["manifest_digest"])
        for entry in result["candidates"]
    } == {("0.1.18", "linux/amd64", AMD64), ("0.1.18", "linux/arm64", ARM64)}


def test_duplicate_aliases_keep_the_index_and_skip_attestations():
    objects = [
        (SGLANG, "v0.1.0-arm64", ARM64, _single()),
        (
            SGLANG,
            "v0.1.0",
            INDEX_DIGEST,
            _index(
                ("linux", "amd64", AMD64),
                ("linux", "arm64", ARM64),
                ("unknown", "unknown", ATTESTATION),
            ),
        ),
    ]
    tags = ["v0.1.0-arm64", "nightly", "v0.1.0", "v0.1.0"]
    configs = {(SGLANG, ARM64): {"os": "linux", "architecture": "arm64"}}
    result = _discover(
        tags={SGLANG: tags, VLLM: [], MOTOR: []},
        objects=objects,
        configs=configs,
    )

    assert [
        (
            entry["image"],
            entry["platform"],
            entry["manifest_digest"],
            entry["index_digest"],
        )
        for entry in result["candidates"]
    ] == [
        (f"{SGLANG}:v0.1.0", "linux/amd64", AMD64, INDEX_DIGEST),
        (f"{SGLANG}:v0.1.0", "linux/arm64", ARM64, INDEX_DIGEST),
    ]
    assert result == _discover(
        tags={SGLANG: list(reversed(tags)), VLLM: [], MOTOR: []},
        objects=objects,
        configs=configs,
    )


def test_motor_variants_keep_the_complete_tag_and_packaging_metadata():
    vllm = "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    sglang = "3.3.0b1-sglang0.5.21-a3-openeuler24.03-py3.12"
    result = _discover(
        tags={
            VLLM: [],
            SGLANG: [],
            MOTOR: [
                vllm,
                "",
                sglang,
                "vllm_ascend_deepseek_v4.1_flash-a2-ubuntu22.04-py3.12",
            ],
        },
        objects=[
            (MOTOR, tag, INDEX_DIGEST, _index(("linux", "arm64", ARM64)))
            for tag in (vllm, sglang)
        ],
    )

    assert [
        (entry["image"], entry["release"], entry["motor"])
        for entry in result["candidates"]
    ] == [
        (
            f"{MOTOR}:{sglang}",
            "3.3.0b1",
            {
                "engine": "sglang",
                "engine_version": "0.5.21",
                "chip": "a3",
                "os": "openeuler24.03",
                "python": "3.12",
            },
        ),
        (
            f"{MOTOR}:{vllm}",
            "3.3.0b1",
            {
                "engine": "vllm-ascend",
                "engine_version": "0.32.0rc1",
                "chip": "a2",
                "os": "ubuntu22.04",
                "python": "3.12",
            },
        ),
    ]


def test_architecture_suffix_conflicting_with_image_platform_fails_discovery():
    with pytest.raises(ValueError, match="architecture suffix"):
        _discover(
            tags={VLLM: ["v0.1.18-arm64"], SGLANG: [], MOTOR: []},
            objects=[(VLLM, "v0.1.18-arm64", AMD64, _single())],
            configs={(VLLM, AMD64): {"os": "linux", "architecture": "amd64"}},
        )
