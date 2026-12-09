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
MIRROR_VLLM = "gpustack/mirrored-vllm-router"
MIRROR_SGLANG = "gpustack/mirrored-sgl-router"
MIRROR_MOTOR = "gpustack/mirrored-mindie-motor"
IMAGE_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
INDEX = "application/vnd.oci.image.index.v1+json"
AMD64 = "sha256:" + "a" * 64
ARM64 = "sha256:" + "b" * 64
INDEX_DIGEST = "sha256:" + "c" * 64
ATTESTATION = "sha256:" + "d" * 64


def _registry(*, tags, objects, configs=None, failures=()):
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
        if command in failures:
            raise subprocess.CalledProcessError(1, command)
        return commands[command]

    return crane


def _discover(*, source=None, **registry):
    crane = _registry(**registry)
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


def _catalog_row(source, version, arch, digest, repository=MIRROR_VLLM):
    program_name = "vLLM Router" if source == "vllm-router" else "sgl-router"
    return {
        "service": source,
        "service_version": version,
        "variant": "",
        "platform": f"linux/{arch}",
        "docker_image": f"{repository}:v{version}",
        "deprecated": False,
        "image_manifest_digest": digest,
        "image_index_digest": INDEX_DIGEST,
        "role_image": {
            "programs": [
                {
                    "name": program_name,
                    "version": version,
                    "entrypoint": [f"/usr/local/bin/{source}"],
                },
            ],
        },
    }


def test_select_newest_verified_release_for_each_platform():
    select = runpy.run_path(str(DISCOVERY))["find_verified_routers"]
    crane = _registry(
        tags={VLLM: ["v0.1.16", "v0.1.17", "v0.1.18", "v0.1.19rc1"]},
        objects=[
            (VLLM, "v0.1.17", ARM64, _index(("linux", "arm64", ARM64))),
            (VLLM, "v0.1.18", AMD64, _index(("linux", "amd64", AMD64))),
        ],
    )
    for arch, expected in (("amd64", "0.1.18"), ("arm64", "0.1.17")):
        assert select(
            crane,
            [],
            source="vllm-router",
            platform=f"linux/{arch}",
            verify=lambda candidate: {"version": candidate["release"]},
        )["verified"] == [{"version": expected}]

    # All tags are already covered; only the registry tag list is needed.
    assert (
        select(
            _registry(tags={VLLM: ["v0.1.16", "v0.1.17", "v0.1.18"]}, objects=[]),
            [_catalog_row("vllm-router", "0.1.18", "amd64", AMD64)],
            source="vllm-router",
            platform="linux/amd64",
            verify=lambda _: pytest.fail("a published version should not be rechecked"),
        )["verified"]
        == []
    )


def test_vllm_waits_for_the_unsuffixed_release_tag():
    select = runpy.run_path(str(DISCOVERY))["find_verified_routers"]
    existing = [_catalog_row("vllm-router", "0.1.17", "amd64", AMD64)]
    kwargs = {"source": "vllm-router", "platform": "linux/amd64"}

    def verify(candidate):
        assert candidate["image"] == f"{VLLM}:v0.1.18"
        return {"image": candidate["image"]}

    alias_only = _registry(tags={VLLM: ["v0.1.18-x86_64"]}, objects=[])
    assert select(alias_only, existing, verify=verify, **kwargs)["verified"] == []
    with pytest.raises(ValueError, match=r"No verified vllm-router 0\.1\.18"):
        select(alias_only, existing, verify=verify, exact_version="0.1.18", **kwargs)
    canonical = _registry(
        tags={VLLM: ["0.1.18", "v0.1.18-x86_64", "v0.1.18"]},
        objects=[(VLLM, "v0.1.18", INDEX_DIGEST, _index(("linux", "amd64", AMD64)))],
    )
    assert select(canonical, existing, verify=verify, **kwargs)["verified"] == [
        {"image": f"{VLLM}:v0.1.18"},
    ]


def test_rejected_platform_keeps_older_verified_release(capsys):
    select = runpy.run_path(str(DISCOVERY))["find_verified_routers"]
    crane = _registry(
        tags={VLLM: ["v0.1.16", "v0.1.17", "v0.1.18", "v0.1.19"]},
        objects=[
            (VLLM, "v0.1.19", ATTESTATION, {"schemaVersion": 1}),
            *[
                (VLLM, tag, INDEX_DIGEST, _index(("linux", "arm64", ARM64)))
                for tag in ("v0.1.17", "v0.1.18")
            ],
        ],
    )

    def verify(candidate):
        if candidate["release"] == "0.1.18":
            msg = "missing --epd-config"
            raise ValueError(msg)
        return {"version": candidate["release"]}

    kwargs = {"source": "vllm-router", "platform": "linux/arm64", "verify": verify}
    assert select(crane, [], **kwargs)["verified"] == [{"version": "0.1.17"}]
    errors = capsys.readouterr().err
    assert f"{VLLM}:v0.1.19" in errors
    assert "missing --epd-config" in errors
    with pytest.raises(ValueError, match=r"No verified vllm-router 0\.1\.18"):
        select(crane, [], exact_version="0.1.18", **kwargs)


def test_merge_preserves_other_catalog_rows_and_is_idempotent(tmp_path):
    merge = runpy.run_path(str(DISCOVERY))["merge_catalog"]
    target = tmp_path / "router.py.json"
    manual = _catalog_row("vllm-router", "0.1.17", "arm64", ARM64)
    sglang = _catalog_row("sgl-router", "0.1.0", "amd64", AMD64, MIRROR_SGLANG)
    target.write_text(json.dumps([sglang, manual]))
    amd64 = _catalog_row("vllm-router", "0.1.18", "amd64", AMD64)
    overwritten = _catalog_row("vllm-router", "0.1.17", "arm64", INDEX_DIGEST)

    assert merge(target, "vllm-router", [amd64, overwritten]) == 1
    assert json.loads(target.read_text()) == [sglang, amd64, manual]
    merged = target.read_bytes()
    assert merge(target, "vllm-router", [amd64]) == 0
    assert target.read_bytes() == merged
    with pytest.raises(ValueError, match="Invalid vllm-router"):
        merge(target, "vllm-router", [sglang])
    upstream = {**amd64, "docker_image": f"{VLLM}:v0.1.18"}
    with pytest.raises(ValueError, match="Invalid vllm-router"):
        merge(target, "vllm-router", [upstream])
    alias = {**amd64, "docker_image": f"{MIRROR_VLLM}:v0.1.18-x86_64"}
    with pytest.raises(ValueError, match="Invalid vllm-router"):
        merge(target, "vllm-router", [alias])
    with_backend = {**amd64, "backend": "cpu"}
    with pytest.raises(ValueError, match="unexpected runner backend fields"):
        merge(target, "vllm-router", [with_backend])
    assert target.read_bytes() == merged


@pytest.mark.parametrize(
    "source, repository, mirror_repository, version, missing",
    [
        ("vllm-router", VLLM, MIRROR_VLLM, "0.1.18", "--epd-config"),
        ("sgl-router", SGLANG, MIRROR_SGLANG, "0.1.0", "--tokenizer-path"),
    ],
)
def test_native_router_verification_runs_exact_digest_without_network(
    monkeypatch,
    source,
    repository,
    mirror_repository,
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
        mirror_repository,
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
    index = _index(
        ("linux", "amd64", AMD64),
        ("linux", "arm64", ARM64),
        ("linux", "amd64", ATTESTATION),
    )
    index["manifests"][-1]["annotations"] = {
        "vnd.docker.reference.type": "attestation-manifest",
    }
    objects = [
        (SGLANG, "v0.1.0-arm64", ARM64, _single()),
        (SGLANG, "v0.1.0", INDEX_DIGEST, index),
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


def test_canonical_tag_takes_precedence_over_the_unprefixed_alias():
    manifest = _index(("linux", "amd64", AMD64))
    result = _discover(
        tags={VLLM: ["0.1.18", "v0.1.18"]},
        objects=[(VLLM, tag, INDEX_DIGEST, manifest) for tag in ("0.1.18", "v0.1.18")],
        source="vllm-router",
    )

    assert [row["image"] for row in result["candidates"]] == [f"{VLLM}:v0.1.18"]


def test_discovery_skips_broken_tags_and_reads_oci_manifest_without_media_type(
    capsys,
):
    manifest = _index(("linux", "amd64", AMD64))
    del manifest["mediaType"]
    result = _discover(
        tags={VLLM: ["v0.1.17", "v0.1.18"]},
        objects=[
            (VLLM, "v0.1.17", ARM64, {"schemaVersion": 2, "mediaType": "bad/type"}),
            (VLLM, "v0.1.18", INDEX_DIGEST, manifest),
        ],
        source="vllm-router",
    )

    assert [row["image"] for row in result["candidates"]] == [f"{VLLM}:v0.1.18"]
    assert f"{VLLM}:v0.1.17" in capsys.readouterr().err


def test_oci_platform_manifest_does_not_require_media_type():
    result = _discover(
        tags={VLLM: ["v0.1.18"]},
        objects=[
            (VLLM, "v0.1.18", AMD64, {"schemaVersion": 2, "config": {}, "layers": []}),
        ],
        configs={(VLLM, AMD64): {"os": "linux", "architecture": "amd64"}},
        source="vllm-router",
    )
    assert result["candidates"] == [
        {
            "image": f"{VLLM}:v0.1.18",
            "release": "0.1.18",
            "platform": "linux/amd64",
            "manifest_digest": AMD64,
        },
    ]


def test_motor_variants_keep_the_complete_tag_and_packaging_metadata():
    vllm = "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    sglang = "3.3.0b1-sglang0.5.21-a3-ubuntu22.04-py3.12"
    a5 = "3.3.0b1-vllm_ascend0.32.0rc1-a5-ubuntu22.04-py3.12"
    openeuler = "3.3.0b1-vllm_ascend0.32.0rc1-a2-openeuler24.03-py3.12"
    unsupported_chip = "3.3.0b1-vllm_ascend0.32.0rc1-a1-ubuntu22.04-py3.12"
    result = _discover(
        tags={
            VLLM: [],
            SGLANG: [],
            MOTOR: [
                vllm,
                "",
                sglang,
                a5,
                openeuler,
                unsupported_chip,
                "vllm_ascend_deepseek_v4.1_flash-a2-ubuntu22.04-py3.12",
            ],
        },
        objects=[
            (MOTOR, tag, INDEX_DIGEST, _index(("linux", "arm64", ARM64)))
            for tag in (vllm, sglang, a5, openeuler, unsupported_chip)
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
                "os": "ubuntu22.04",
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
        (
            f"{MOTOR}:{a5}",
            "3.3.0b1",
            {
                "engine": "vllm-ascend",
                "engine_version": "0.32.0rc1",
                "chip": "a5",
                "os": "ubuntu22.04",
                "python": "3.12",
            },
        ),
    ]


def test_architecture_suffix_conflicting_with_image_platform_is_skipped(capsys):
    result = _discover(
        tags={VLLM: ["v0.1.18-arm64"], SGLANG: [], MOTOR: []},
        objects=[(VLLM, "v0.1.18-arm64", AMD64, _single())],
        configs={(VLLM, AMD64): {"os": "linux", "architecture": "amd64"}},
    )

    assert result["candidates"] == []
    assert "architecture suffix" in capsys.readouterr().err


def test_oci_platform_variants_normalize_only_defaults_and_skip_non_defaults():
    v3_digest = "sha256:" + "e" * 64
    v7_digest = "sha256:" + "f" * 64
    index = {
        "schemaVersion": 2,
        "mediaType": INDEX,
        "manifests": [
            {
                "mediaType": IMAGE_MANIFEST,
                "platform": {"os": "linux", "architecture": "amd64", "variant": "v1"},
                "digest": AMD64,
            },
            {
                "mediaType": IMAGE_MANIFEST,
                "platform": {"os": "linux", "architecture": "amd64", "variant": "v3"},
                "digest": v3_digest,
            },
            {
                "mediaType": IMAGE_MANIFEST,
                "platform": {"os": "linux", "architecture": "arm64", "variant": "v8"},
                "digest": ARM64,
            },
            {
                "mediaType": IMAGE_MANIFEST,
                "platform": {"os": "linux", "architecture": "arm", "variant": "v7"},
                "digest": v7_digest,
            },
        ],
    }
    result = _discover(
        tags={VLLM: ["v0.1.18", "v0.1.17"]},
        objects=[
            (VLLM, "v0.1.18", INDEX_DIGEST, index),
            (VLLM, "v0.1.17", v3_digest, _single()),
        ],
        configs={
            (VLLM, v3_digest): {
                "os": "linux",
                "architecture": "amd64",
                "variant": "v3",
            },
        },
        source="vllm-router",
    )

    assert [
        (entry["image"], entry["platform"], entry["manifest_digest"])
        for entry in result["candidates"]
    ] == [
        (f"{VLLM}:v0.1.18", "linux/amd64", AMD64),
        (f"{VLLM}:v0.1.18", "linux/arm64", ARM64),
    ]


@pytest.mark.parametrize(
    "expected_arch, inspect_output, accepted",
    [
        ("arm64", "linux/arm64/v8", True),
        ("amd64", "linux/amd64/v1", True),
        ("amd64", "linux/amd64/v3", False),
        ("arm64", "linux/arm/v7", False),
    ],
)
def test_verify_router_normalizes_default_variants_and_rejects_others(
    monkeypatch,
    expected_arch,
    inspect_output,
    accepted,
):
    module = runpy.run_path(str(DISCOVERY))
    verify = module["verify_router"]
    flags = sorted(module["ROUTER_FLAGS"]["vllm-router"])
    digest = ARM64 if expected_arch == "arm64" else AMD64

    def run(command, **_):
        if command[-1] == "--version":
            output = "vllm-router 0.1.18\n"
        elif command[-1] == "--help":
            output = "\n".join(flags)
        elif command[1:3] == ["image", "inspect"]:
            assert "{{if .Variant}}/{{.Variant}}{{end}}" in command[4]
            output = f"{inspect_output}\n"
        else:
            output = ""
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    candidate = _candidate("0.1.18", expected_arch, digest, VLLM)

    if accepted:
        row = verify("docker", "vllm-router", candidate)
        assert row["platform"] == f"linux/{expected_arch}"
    else:
        with pytest.raises(ValueError, match=inspect_output):
            verify("docker", "vllm-router", candidate)


def test_transient_registry_errors_fail_instead_of_returning_empty():
    module = runpy.run_path(str(DISCOVERY))
    motor_tag = "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    crane = _registry(
        tags={MOTOR: [motor_tag]},
        objects=[],
        failures={("digest", f"{MOTOR}:{motor_tag}")},
    )
    with pytest.raises(subprocess.CalledProcessError):
        module["discover"](crane, source="mindie-motor")

    router_crane = _registry(
        tags={VLLM: ["v0.1.17", "v0.1.18"]},
        objects=[],
        failures={("digest", f"{VLLM}:v0.1.17"), ("digest", f"{VLLM}:v0.1.18")},
    )
    with pytest.raises(subprocess.CalledProcessError):
        module["find_verified_routers"](
            router_crane,
            [],
            source="vllm-router",
            platform="linux/amd64",
            verify=lambda candidate: {"version": candidate["release"]},
        )


def test_single_tag_failure_does_not_abort_other_candidates(capsys):
    module = runpy.run_path(str(DISCOVERY))
    router_crane = _registry(
        tags={VLLM: ["v0.1.17", "v0.1.18"]},
        objects=[(VLLM, "v0.1.17", INDEX_DIGEST, _index(("linux", "amd64", AMD64)))],
        failures={("digest", f"{VLLM}:v0.1.18")},
    )
    discovered = module["discover"](router_crane, source="vllm-router")
    assert [row["release"] for row in discovered["candidates"]] == ["0.1.17"]
    assert f"{VLLM}:v0.1.18" in capsys.readouterr().err

    verified = module["find_verified_routers"](
        router_crane,
        [],
        source="vllm-router",
        platform="linux/amd64",
        verify=lambda candidate: {"version": candidate["release"]},
    )
    assert verified["verified"] == [{"version": "0.1.17"}]

    # A single-tag verify timeout/subprocess error also leaves older candidates eligible.
    both_crane = _registry(
        tags={VLLM: ["v0.1.17", "v0.1.18"]},
        objects=[
            (VLLM, tag, INDEX_DIGEST, _index(("linux", "amd64", AMD64)))
            for tag in ("v0.1.17", "v0.1.18")
        ],
    )

    def flaky_verify(candidate):
        if candidate["release"] == "0.1.18":
            raise subprocess.TimeoutExpired(["docker", "pull"], 120)
        return {"version": candidate["release"]}

    result = module["find_verified_routers"](
        both_crane,
        [],
        source="vllm-router",
        platform="linux/amd64",
        verify=flaky_verify,
    )
    assert result["verified"] == [{"version": "0.1.17"}]
    assert f"{VLLM}:v0.1.18" in capsys.readouterr().err


def test_find_verified_routers_captures_intermediate_and_backport_releases():
    select = runpy.run_path(str(DISCOVERY))["find_verified_routers"]
    existing = [
        _catalog_row("vllm-router", "0.1.17", "amd64", AMD64),
        _catalog_row("vllm-router", "0.2.0", "amd64", AMD64),
    ]
    crane = _registry(
        tags={
            VLLM: [
                "v0.1.16",
                "v0.1.17",
                "v0.1.18",
                "v0.2.0",
                "v0.2.1",
                "v0.2.2",
            ],
        },
        objects=[
            (VLLM, tag, INDEX_DIGEST, _index(("linux", "amd64", AMD64)))
            for tag in ("v0.1.16", "v0.1.18", "v0.2.1", "v0.2.2")
        ],
    )
    verified = select(
        crane,
        existing,
        source="vllm-router",
        platform="linux/amd64",
        verify=lambda candidate: {"version": candidate["release"]},
    )["verified"]
    assert verified == [
        {"version": "0.2.2"},
        {"version": "0.2.1"},
        {"version": "0.1.18"},
    ]

    # Exact version can still explicitly backfill a release below the baseline.
    backfilled = select(
        crane,
        existing,
        source="vllm-router",
        platform="linux/amd64",
        verify=lambda candidate: {"version": candidate["release"]},
        exact_version="0.1.16",
    )["verified"]
    assert backfilled == [{"version": "0.1.16"}]


def test_verify_router_distinguishes_pull_and_daemon_errors_from_incompatible_images(
    monkeypatch,
):
    module = runpy.run_path(str(DISCOVERY))
    verify = module["verify_router"]
    select = module["find_verified_routers"]
    candidate = _candidate("0.1.18", "amd64", AMD64, VLLM)

    # Transient docker pull failure propagates out of find_verified_routers.
    def fail_pull(command, **_):
        if command[1] == "pull":
            raise subprocess.CalledProcessError(
                1,
                command,
                stderr="429 Too Many Requests",
            )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fail_pull)
    crane = _registry(
        tags={VLLM: ["v0.1.17", "v0.1.18"]},
        objects=[
            (VLLM, tag, INDEX_DIGEST, _index(("linux", "amd64", AMD64)))
            for tag in ("v0.1.17", "v0.1.18")
        ],
    )
    with pytest.raises(subprocess.CalledProcessError):
        select(
            crane,
            [],
            source="vllm-router",
            platform="linux/amd64",
            verify=lambda c: verify("docker", "vllm-router", c),
        )

    # Docker daemon error (exit 125) also propagates as transient.
    def fail_daemon(command, **_):
        if command[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout="linux/amd64\n",
                stderr="",
            )
        if command[1] == "run":
            raise subprocess.CalledProcessError(125, command, stderr="daemon error")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fail_daemon)
    with pytest.raises(subprocess.CalledProcessError):
        verify("docker", "vllm-router", candidate)

    # Missing entrypoint in image (exit 127) is an incompatible-image rejection (ValueError).
    def missing_binary(command, **_):
        if command[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout="linux/amd64\n",
                stderr="",
            )
        if command[1] == "run":
            raise subprocess.CalledProcessError(127, command, stderr="not found")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", missing_binary)
    with pytest.raises(ValueError, match="exit 127"):
        verify("docker", "vllm-router", candidate)


def test_cli_help_regex_matches_equals_syntax_and_rejects_prefix_false_matches(
    monkeypatch,
):
    module = runpy.run_path(str(DISCOVERY))
    verify = module["verify_router"]
    candidate = _candidate("0.1.18", "amd64", AMD64, VLLM)

    help_lines = [
        "  --host=<HOST>",
        "  -p, --port=<PORT>",
        "  --prometheus-host=<HOST>",
        "  --prometheus-port=<PORT>",
        "  --vllm-pd-disaggregation",
        "  --kv-connector=<CONN>",
        "  --decode=<URL>",
        "  --prefill-policy=<POLICY>",
        "  --decode-policy=<POLICY>",
        "  --epd-config=<PATH>",
        "  --enable-igw",
        "  --pd-kv-events",
    ]

    def run(command, **_):
        if command[-1] == "--version":
            output = "vllm-router 0.1.18\n"
        elif command[-1] == "--help":
            output = "\n".join(help_lines)
        elif command[1:3] == ["image", "inspect"]:
            output = "linux/amd64\n"
        else:
            output = ""
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert verify("docker", "vllm-router", candidate)["service_version"] == "0.1.18"

    # Removing --decode while keeping --decode-policy must fail (no prefix false-match).
    help_lines.remove("  --decode=<URL>")
    with pytest.raises(ValueError, match="--decode"):
        verify("docker", "vllm-router", candidate)


def test_merge_catalog_sorts_additions_newest_first_then_platform(tmp_path):
    merge = runpy.run_path(str(DISCOVERY))["merge_catalog"]
    target = tmp_path / "runner.py.json"
    target.write_text("[]", encoding="utf-8")

    rows = [
        _catalog_row("vllm-router", "0.1.9", "arm64", ARM64),
        _catalog_row("vllm-router", "0.1.10", "arm64", ARM64),
        _catalog_row("vllm-router", "0.1.9", "amd64", AMD64),
        _catalog_row("vllm-router", "0.1.10", "amd64", AMD64),
        _catalog_row("vllm-router", "0.1.18", "arm64", ARM64),
        _catalog_row("vllm-router", "0.1.18", "amd64", AMD64),
    ]
    assert merge(target, "vllm-router", rows) == 6
    merged = json.loads(target.read_text(encoding="utf-8"))
    assert [(r["service_version"], r["platform"]) for r in merged] == [
        ("0.1.18", "linux/amd64"),
        ("0.1.18", "linux/arm64"),
        ("0.1.10", "linux/amd64"),
        ("0.1.10", "linux/arm64"),
        ("0.1.9", "linux/amd64"),
        ("0.1.9", "linux/arm64"),
    ]


def test_validate_args_allows_prerelease_version_only_in_discovery_mode():
    module = runpy.run_path(str(DISCOVERY))

    def parse(argv):
        parser = module["_build_parser"]()
        args = parser.parse_args(argv)
        module["_validate_args"](parser, args)
        return args

    # Discovery-only allows prereleases (e.g. MindIE-Motor beta, Router rc).
    assert (
        parse(["--source", "mindie-motor", "--version", "3.3.0b1"]).version == "3.3.0b1"
    )
    assert (
        parse(["--source", "vllm-router", "--version", "0.1.19rc1"]).version
        == "0.1.19rc1"
    )
    assert parse(["--source", "vllm-router", "--version", "0.1.18"]).version == "0.1.18"

    # Invalid version rejected even in discovery-only mode.
    with pytest.raises(SystemExit):
        parse(["--source", "vllm-router", "--version", "latest"])

    # Removed --merge-catalog CLI flag is rejected.
    with pytest.raises(SystemExit):
        parse(["--source", "vllm-router", "--merge-catalog", "receipt.json"])

    # Empty registries rejected when checking missing mirrors.
    with pytest.raises(SystemExit):
        parse(["--missing-mirror-sources", "--registries", " , "])
    assert (
        parse(["--missing-mirror-sources"]).registries
        == "docker.io,quay.io,swr.cn-south-1.myhuaweicloud.com"
    )

    # Verify still requires a stable release.
    with pytest.raises(SystemExit):
        parse(
            [
                "--source",
                "vllm-router",
                "--platform",
                "linux/amd64",
                "--verify",
                "--version",
                "0.1.19rc1",
            ],
        )
    assert (
        parse(
            [
                "--source",
                "vllm-router",
                "--platform",
                "linux/amd64",
                "--verify",
                "--version",
                "0.1.18",
            ],
        ).version
        == "0.1.18"
    )

    # --min-version validates against VERSION in discovery mode and STABLE_VERSION in verify mode.
    assert (
        parse(["--source", "mindie-motor", "--min-version", "3.3.0b1"]).min_version
        == "3.3.0b1"
    )
    assert (
        parse(["--source", "vllm-router", "--min-version", "0.1.19rc1"]).min_version
        == "0.1.19rc1"
    )
    with pytest.raises(SystemExit):
        parse(["--source", "vllm-router", "--min-version", "latest"])
    with pytest.raises(SystemExit):
        parse(
            [
                "--source",
                "vllm-router",
                "--platform",
                "linux/amd64",
                "--verify",
                "--min-version",
                "0.1.19rc1",
            ],
        )
    parsed_both = parse(
        [
            "--source",
            "vllm-router",
            "--platform",
            "linux/amd64",
            "--verify",
            "--version",
            "0.1.18",
            "--min-version",
            "0.1.17",
        ],
    )
    assert parsed_both.version == "0.1.18"
    assert parsed_both.min_version == "0.1.17"


def test_min_versions_defaults_and_clean_slate_bootstrap():
    module = runpy.run_path(str(DISCOVERY))
    assert module["MIN_VERSIONS"] == {
        "vllm-router": "0.1.17",
        "sgl-router": "0.1.0",
        "mindie-motor": "3.3.0b1",
    }
    select = module["find_verified_routers"]
    discover_fn = module["discover"]

    # Clean-slate vllm-router bootstrap discovers all stable releases >= 0.1.17
    # newest-first and skips < 0.1.17 without inspecting them.
    vllm_crane = _registry(
        tags={VLLM: ["v0.1.15", "v0.1.16", "v0.1.17", "v0.1.18"]},
        objects=[
            (VLLM, tag, INDEX_DIGEST, _index(("linux", "amd64", AMD64)))
            for tag in ("v0.1.17", "v0.1.18")
        ],
    )
    verified_vllm = select(
        vllm_crane,
        [],
        source="vllm-router",
        platform="linux/amd64",
        verify=lambda candidate: {"version": candidate["release"]},
    )["verified"]
    assert verified_vllm == [{"version": "0.1.18"}, {"version": "0.1.17"}]

    # Explicitly disabling the floor via min_version="" preserves single-release bootstrap.
    stop_on_first = select(
        vllm_crane,
        [],
        source="vllm-router",
        platform="linux/amd64",
        verify=lambda candidate: {"version": candidate["release"]},
        min_version="",
    )["verified"]
    assert stop_on_first == [{"version": "0.1.18"}]

    # Clean-slate sgl-router bootstrap discovers all stable releases >= 0.1.0 and skips 0.0.x.
    sgl_crane = _registry(
        tags={SGLANG: ["v0.0.9", "v0.1.0", "v0.1.1"]},
        objects=[
            (SGLANG, tag, INDEX_DIGEST, _index(("linux", "amd64", AMD64)))
            for tag in ("v0.1.0", "v0.1.1")
        ],
    )
    verified_sgl = select(
        sgl_crane,
        [],
        source="sgl-router",
        platform="linux/amd64",
        verify=lambda candidate: {"version": candidate["release"]},
    )["verified"]
    assert verified_sgl == [{"version": "0.1.1"}, {"version": "0.1.0"}]

    # Clean-slate mindie-motor discovery prefers final releases when any exist
    # at or above MIN_VERSIONS (3.3.0b1), excluding prereleases.
    motor_tags = [
        "3.2.0-vllm_ascend0.31.0-a2-ubuntu22.04-py3.12",
        "3.3.0a1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12",
        "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12",
        "3.3.0b2-vllm_ascend0.34.0rc1-a2-ubuntu22.04-py3.12",
        "3.3.0-vllm_ascend0.33.0-a2-ubuntu22.04-py3.12",
    ]
    motor_crane = _registry(
        tags={MOTOR: motor_tags},
        objects=[
            (MOTOR, tag, INDEX_DIGEST, _index(("linux", "arm64", ARM64)))
            for tag in motor_tags[2:]
        ],
    )
    discovered_motor = discover_fn(motor_crane, source="mindie-motor")
    assert [entry["release"] for entry in discovered_motor["candidates"]] == ["3.3.0"]

    # Explicit version still discovers a prerelease even when final releases exist.
    pinned_prerelease = discover_fn(
        motor_crane,
        source="mindie-motor",
        version="3.3.0b2",
    )
    assert [entry["release"] for entry in pinned_prerelease["candidates"]] == [
        "3.3.0b2",
    ]

    # When no final release exists >= MIN_VERSIONS, discovery falls back to prereleases.
    prerelease_only_tags = motor_tags[:4]
    prerelease_only_crane = _registry(
        tags={MOTOR: prerelease_only_tags},
        objects=[
            (MOTOR, tag, INDEX_DIGEST, _index(("linux", "arm64", ARM64)))
            for tag in prerelease_only_tags[2:]
        ],
    )
    discovered_prerelease = discover_fn(prerelease_only_crane, source="mindie-motor")
    assert [entry["release"] for entry in discovered_prerelease["candidates"]] == [
        "3.3.0b1",
        "3.3.0b2",
    ]


def test_min_version_override_and_exact_version_precedence():
    module = runpy.run_path(str(DISCOVERY))
    select = module["find_verified_routers"]
    discover_fn = module["discover"]

    vllm_crane = _registry(
        tags={VLLM: ["v0.1.15", "v0.1.16", "v0.1.17", "v0.1.18"]},
        objects=[
            (VLLM, tag, INDEX_DIGEST, _index(("linux", "amd64", AMD64)))
            for tag in ("v0.1.15", "v0.1.16", "v0.1.17", "v0.1.18")
        ],
    )
    # Explicit min_version overrides the catalog baseline to backfill older unrecorded versions.
    backfilled = select(
        vllm_crane,
        [_catalog_row("vllm-router", "0.1.18", "amd64", AMD64)],
        source="vllm-router",
        platform="linux/amd64",
        verify=lambda candidate: {"version": candidate["release"]},
        min_version="0.1.16",
    )["verified"]
    assert backfilled == [{"version": "0.1.17"}, {"version": "0.1.16"}]

    # Raising min_version restricts clean-slate discovery to >= 0.1.18.
    raised = select(
        vllm_crane,
        [],
        source="vllm-router",
        platform="linux/amd64",
        verify=lambda candidate: {"version": candidate["release"]},
        min_version="0.1.18",
    )["verified"]
    assert raised == [{"version": "0.1.18"}]

    # exact_version takes precedence over min_version and MIN_VERSIONS.
    exact = select(
        vllm_crane,
        [],
        source="vllm-router",
        platform="linux/amd64",
        verify=lambda candidate: {"version": candidate["release"]},
        exact_version="0.1.16",
        min_version="0.1.18",
    )["verified"]
    assert exact == [{"version": "0.1.16"}]

    # discover() respects min_version override and lets exact version take precedence.
    motor_tags = [
        "3.3.0a1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12",
        "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12",
        "3.3.0-vllm_ascend0.33.0-a2-ubuntu22.04-py3.12",
    ]
    motor_crane = _registry(
        tags={MOTOR: motor_tags},
        objects=[
            (MOTOR, tag, INDEX_DIGEST, _index(("linux", "arm64", ARM64)))
            for tag in motor_tags
        ],
    )
    only_stable = discover_fn(
        motor_crane,
        source="mindie-motor",
        min_version="3.3.0",
    )
    assert [entry["release"] for entry in only_stable["candidates"]] == ["3.3.0"]

    exact_alpha = discover_fn(
        motor_crane,
        source="mindie-motor",
        version="3.3.0a1",
        min_version="3.3.0b1",
    )
    assert [entry["release"] for entry in exact_alpha["candidates"]] == ["3.3.0a1"]


def _support_template(rows: str = "") -> str:
    return (
        "# Router support records\n\n"
        "<!-- router-support-records:start -->\n"
        "| Service | Version | Variant | Platforms | Status |\n"
        "| --- | --- | --- | --- | --- |\n"
        f"{rows}"
        "<!-- router-support-records:end -->\n"
    )


def test_stage1_prepare_candidates_writes_prepared_only_and_never_touches_router_catalog(
    tmp_path,
):
    module = runpy.run_path(str(DISCOVERY))
    prepare = module["prepare_candidates"]
    parse_records = module["parse_router_support_records"]

    catalog_path = tmp_path / "router.py.json"
    catalog_path.write_text("[]\n", encoding="utf-8")
    catalog_before = catalog_path.read_bytes()

    candidates_path = tmp_path / "router-candidates.json"
    support_path = tmp_path / "router-support-records.md"
    support_path.write_text(_support_template(), encoding="utf-8")
    supported_doc_path = tmp_path / "supported-routers.md"

    # Partial platform receipt (amd64 only) records prepared without touching router.py.json.
    amd64_receipt = {
        "schema_version": 1,
        "verified": [_catalog_row("vllm-router", "0.1.18", "amd64", AMD64)],
    }
    res1 = prepare(
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
        catalog_path=catalog_path,
        receipts=[amd64_receipt],
        source="vllm-router",
    )
    assert res1["prepared"] == ["vllm-router:0.1.18"]
    assert catalog_path.read_bytes() == catalog_before

    records = parse_records(support_path.read_text(encoding="utf-8"))
    assert records == [
        {
            "service": "vllm-router",
            "service_version": "0.1.18",
            "variant": "",
            "platforms": ["linux/amd64"],
            "status": "prepared",
        },
    ]

    # Second platform (arm64) merges into the same prepared candidate and support row.
    arm64_receipt = {
        "schema_version": 1,
        "verified": [_catalog_row("vllm-router", "0.1.18", "arm64", ARM64)],
    }
    res2 = prepare(
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
        catalog_path=catalog_path,
        receipts=[arm64_receipt],
        source="vllm-router",
    )
    assert res2["prepared"] == ["vllm-router:0.1.18"]
    assert catalog_path.read_bytes() == catalog_before

    records = parse_records(support_path.read_text(encoding="utf-8"))
    assert records[0]["platforms"] == ["linux/amd64", "linux/arm64"]
    assert records[0]["status"] == "prepared"

    candidates = json.loads(candidates_path.read_text(encoding="utf-8"))["candidates"]
    assert len(candidates) == 1
    assert candidates[0]["upstream_image"] == f"{VLLM}:v0.1.18"
    assert candidates[0]["docker_image"] == f"{MIRROR_VLLM}:v0.1.18"
    assert candidates[0]["image_index_digest"] == INDEX_DIGEST
    assert candidates[0]["platforms"] == {"linux/amd64": AMD64, "linux/arm64": ARM64}
    assert candidates[0]["role_image"]["programs"][0]["name"] == "vLLM Router"
    assert "0.1.18" in supported_doc_path.read_text(encoding="utf-8")
    assert "prepared" in supported_doc_path.read_text(encoding="utf-8")


def test_stage1_prepare_motor_preserves_curated_programs_and_clears_on_digest_change(
    tmp_path,
    capsys,
):
    module = runpy.run_path(str(DISCOVERY))
    prepare = module["prepare_candidates"]

    motor_tag = "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    variant = "vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    new_arm64 = "sha256:" + "d" * 64
    new_index = "sha256:" + "e" * 64
    catalog_path = tmp_path / "router.py.json"
    catalog_path.write_text("[]\n", encoding="utf-8")
    candidates_path = tmp_path / "router-candidates.json"
    support_path = tmp_path / "router-support-records.md"
    support_path.write_text(_support_template(), encoding="utf-8")
    supported_doc_path = tmp_path / "supported-routers.md"

    def _motor_receipt(manifest_digest: str, index_digest: str) -> dict:
        return {
            "schema_version": 1,
            "candidates": [
                {
                    "image": f"{MOTOR}:{motor_tag}",
                    "release": "3.3.0b1",
                    "platform": "linux/arm64",
                    "manifest_digest": manifest_digest,
                    "index_digest": index_digest,
                    "motor": {
                        "engine": "vllm-ascend",
                        "engine_version": "0.32.0rc1",
                        "chip": "a2",
                        "os": "ubuntu22.04",
                        "python": "3.12",
                    },
                },
            ],
        }

    prepare(
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
        catalog_path=catalog_path,
        receipts=[_motor_receipt(ARM64, INDEX_DIGEST)],
        source="mindie-motor",
    )
    data = json.loads(candidates_path.read_text(encoding="utf-8"))
    stored = data["candidates"][0]
    assert stored["variant"] == variant
    assert stored["role_image"]["motor"]["chip"] == "a2"
    default_programs = stored["role_image"]["programs"]
    assert [p["name"] for p in default_programs] == ["MindIE-Motor", "KV Conductor"]
    assert default_programs[0]["version"] == "3.3.0b1"
    assert default_programs[1]["version"] == "3.3.0b1"
    assert default_programs[0]["entrypoint"] == [
        "python3",
        "-m",
        "motor.coordinator.main",
    ]
    assert default_programs[1]["entrypoint"] == ["python3", "-m", "motor.kv_conductor"]

    # Maintainer may still override role_image.programs when needed.
    curated_programs = [
        {
            "name": "MindIE-Motor",
            "version": "3.3.0",
            "entrypoint": ["python3", "-m", "motor.coordinator.custom"],
        },
    ]
    stored["role_image"]["programs"] = curated_programs
    candidates_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    # Re-running Stage 1 with the same digest preserves curated programs.
    prepare(
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
        catalog_path=catalog_path,
        receipts=[_motor_receipt(ARM64, INDEX_DIGEST)],
        source="mindie-motor",
    )
    unchanged = json.loads(candidates_path.read_text(encoding="utf-8"))["candidates"][0]
    assert unchanged["role_image"]["programs"] == curated_programs

    # When the unpublished candidate's upstream digest changes, stale curated
    # programs are cleared and reset to the default MindIE-Motor programs.
    capsys.readouterr()
    res = prepare(
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
        catalog_path=catalog_path,
        receipts=[_motor_receipt(new_arm64, new_index)],
        source="mindie-motor",
    )
    assert res["prepared"] == [f"mindie-motor:3.3.0b1 ({variant})"]
    stderr = capsys.readouterr().err
    assert "Cleared role_image.programs" in stderr
    updated = json.loads(candidates_path.read_text(encoding="utf-8"))["candidates"][0]
    assert updated["platforms"] == {"linux/arm64": new_arm64}
    assert updated["image_index_digest"] == new_index
    assert updated["role_image"]["programs"] == default_programs


def test_stage1_prepare_motor_skips_repushed_published_tag_and_prepares_new_tags(
    tmp_path,
    capsys,
):
    module = runpy.run_path(str(DISCOVERY))
    prepare = module["prepare_candidates"]
    parse_records = module["parse_router_support_records"]

    pub_variant = "vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    pub_tag = f"3.3.0b1-{pub_variant}"
    new_variant = "vllm_ascend0.33.0rc1-a3-ubuntu22.04-py3.12"
    new_tag = f"3.3.0-{new_variant}"
    repushed_arm64 = "sha256:" + "c" * 64
    new_arm64 = "sha256:" + "d" * 64
    new_index = "sha256:" + "e" * 64

    catalog_path = tmp_path / "router.py.json"
    catalog_path.write_text(
        json.dumps(
            [
                {
                    "service": "mindie-motor",
                    "service_version": "3.3.0b1",
                    "variant": pub_variant,
                    "platform": "linux/arm64",
                    "docker_image": f"{MIRROR_MOTOR}:{pub_tag}",
                    "deprecated": False,
                    "image_manifest_digest": ARM64,
                    "image_index_digest": INDEX_DIGEST,
                    "role_image": {"programs": [{"name": "MindIE-Motor"}]},
                },
            ],
        )
        + "\n",
        encoding="utf-8",
    )
    candidates_path = tmp_path / "router-candidates.json"
    candidates_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "candidates": [
                    {
                        "service": "mindie-motor",
                        "service_version": "3.3.0b1",
                        "variant": pub_variant,
                        "upstream_image": f"{MOTOR}:{pub_tag}",
                        "docker_image": f"{MIRROR_MOTOR}:{pub_tag}",
                        "image_index_digest": INDEX_DIGEST,
                        "platforms": {"linux/arm64": ARM64},
                        "role_image": {
                            "motor": {
                                "engine": "vllm-ascend",
                                "engine_version": "0.32.0rc1",
                                "chip": "a2",
                                "os": "ubuntu22.04",
                                "python": "3.12",
                            },
                            "programs": [{"name": "MindIE-Motor"}],
                        },
                    },
                ],
            },
        )
        + "\n",
        encoding="utf-8",
    )
    support_path = tmp_path / "router-support-records.md"
    support_path.write_text(
        _support_template(
            f"| mindie-motor | 3.3.0b1 | {pub_variant} | linux/arm64 | published |\n",
        ),
        encoding="utf-8",
    )
    supported_doc_path = tmp_path / "supported-routers.md"

    receipt = {
        "schema_version": 1,
        "candidates": [
            {
                "image": f"{MOTOR}:{pub_tag}",
                "release": "3.3.0b1",
                "platform": "linux/arm64",
                "manifest_digest": repushed_arm64,
                "index_digest": new_index,
                "motor": {
                    "engine": "vllm-ascend",
                    "engine_version": "0.32.0rc1",
                    "chip": "a2",
                    "os": "ubuntu22.04",
                    "python": "3.12",
                },
            },
            {
                "image": f"{MOTOR}:{new_tag}",
                "release": "3.3.0",
                "platform": "linux/arm64",
                "manifest_digest": new_arm64,
                "index_digest": new_index,
                "motor": {
                    "engine": "vllm-ascend",
                    "engine_version": "0.33.0rc1",
                    "chip": "a3",
                    "os": "ubuntu22.04",
                    "python": "3.12",
                },
            },
        ],
    }

    res = prepare(
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
        catalog_path=catalog_path,
        receipts=[receipt],
        source="mindie-motor",
    )
    stderr = capsys.readouterr().err
    assert "Skipping re-pushed published coordinate" in stderr
    assert res["prepared"] == [f"mindie-motor:3.3.0 ({new_variant})"]

    stored = {
        c["service_version"]: c
        for c in json.loads(candidates_path.read_text(encoding="utf-8"))["candidates"]
    }
    # Published coordinate keeps its original digest and programs intact.
    assert stored["3.3.0b1"]["platforms"] == {"linux/arm64": ARM64}
    assert stored["3.3.0b1"]["image_index_digest"] == INDEX_DIGEST
    assert stored["3.3.0b1"]["role_image"]["programs"] == [{"name": "MindIE-Motor"}]
    # New tag in the same batch is prepared cleanly.
    assert stored["3.3.0"]["platforms"] == {"linux/arm64": new_arm64}

    records = {
        r["service_version"]: r["status"]
        for r in parse_records(support_path.read_text(encoding="utf-8"))
    }
    assert records == {"3.3.0b1": "published", "3.3.0": "prepared"}


def test_stage2_promote_verifies_digests_across_all_mirrors_including_swr_for_motor(
    tmp_path,
):
    module = runpy.run_path(str(DISCOVERY))
    missing_mirrors = module["missing_candidate_mirrors"]
    promote = module["promote_candidates"]
    parse_records = module["parse_router_support_records"]

    swr = "swr.cn-south-1.myhuaweicloud.com"
    motor_tag = "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    motor_variant = "vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    motor_index = "sha256:" + "2" * 64
    other_digest = "sha256:" + "9" * 64

    candidates = [
        {
            "service": "vllm-router",
            "service_version": "0.1.18",
            "variant": "",
            "upstream_image": f"{VLLM}:v0.1.18",
            "docker_image": f"{MIRROR_VLLM}:v0.1.18",
            "image_index_digest": INDEX_DIGEST,
            "platforms": {"linux/amd64": AMD64, "linux/arm64": ARM64},
            "role_image": {
                "programs": [
                    {
                        "name": "vLLM Router",
                        "version": "0.1.18",
                        "entrypoint": ["/usr/local/bin/vllm-router"],
                    },
                ],
            },
        },
        {
            "service": "mindie-motor",
            "service_version": "3.3.0b1",
            "variant": motor_variant,
            "upstream_image": f"{MOTOR}:{motor_tag}",
            "docker_image": f"{MIRROR_MOTOR}:{motor_tag}",
            "image_index_digest": motor_index,
            "platforms": {"linux/arm64": ARM64},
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
                ],
            },
        },
    ]
    support_rows = (
        f"| mindie-motor | 3.3.0b1 | {motor_variant} | linux/arm64 | prepared |\n"
        "| vllm-router | 0.1.18 | - | linux/amd64, linux/arm64 | prepared |\n"
    )
    catalog_path = tmp_path / "router.py.json"
    catalog_path.write_text("[]\n", encoding="utf-8")
    candidates_path = tmp_path / "router-candidates.json"
    candidates_path.write_text(
        json.dumps({"schema_version": 1, "candidates": candidates}),
        encoding="utf-8",
    )
    support_path = tmp_path / "router-support-records.md"
    support_path.write_text(_support_template(support_rows), encoding="utf-8")
    supported_doc_path = tmp_path / "supported-routers.md"

    records = parse_records(support_path.read_text(encoding="utf-8"))

    # Drifted digest on quay.io MUST be detected as missing/mismatched (not tag-only!).
    drifted_registry = _registry(
        tags={},
        objects=[
            (f"docker.io/{MIRROR_VLLM}", "v0.1.18", INDEX_DIGEST, _index()),
            (
                f"quay.io/{MIRROR_VLLM}",
                "v0.1.18",
                other_digest,
                _index(("linux", "amd64", other_digest)),
            ),
            (f"{swr}/{MIRROR_VLLM}", "v0.1.18", INDEX_DIGEST, _index()),
        ],
    )
    assert missing_mirrors(
        drifted_registry,
        candidates,
        records,
        include_motor=False,
    ) == [
        f"{VLLM}:v0.1.18@{INDEX_DIGEST}",
    ]
    blocked = promote(
        drifted_registry,
        catalog_path=catalog_path,
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
        include_motor=False,
    )
    assert blocked["promoted"] == []
    assert blocked["pending_mirrors"] == [f"{VLLM}:v0.1.18@{INDEX_DIGEST}"]
    # The drifted tag exists, so a non-overwriting sync can never repair it.
    assert blocked["mirror_conflicts"] == [f"quay.io/{MIRROR_VLLM}:v0.1.18"]
    assert json.loads(catalog_path.read_text(encoding="utf-8")) == []

    # Matching digests on all 3 registries for vllm-router, while mindie-motor is
    # still missing its gpustack/mirrored-mindie-motor mirror on SWR.
    motor_missing_swr_registry = _registry(
        tags={},
        objects=[
            (f"docker.io/{MIRROR_VLLM}", "v0.1.18", INDEX_DIGEST, _index()),
            (f"quay.io/{MIRROR_VLLM}", "v0.1.18", INDEX_DIGEST, _index()),
            (f"{swr}/{MIRROR_VLLM}", "v0.1.18", INDEX_DIGEST, _index()),
            (f"docker.io/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
            (f"quay.io/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
        ],
        failures={("digest", f"{swr}/{MIRROR_MOTOR}:{motor_tag}")},
    )
    # Default promote (include_motor=True) promotes vllm-router and reports
    # MindIE-Motor's missing SWR mirror as pending in the same run.
    res_router = promote(
        motor_missing_swr_registry,
        catalog_path=catalog_path,
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
    )
    assert res_router == {
        "promoted": ["vllm-router:0.1.18"],
        "pending_mirrors": [f"{MOTOR}:{motor_tag}@{motor_index}"],
        "mirror_conflicts": [],
        "incomplete_platforms": [],
    }
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert len(catalog) == 2
    assert {r["platform"] for r in catalog} == {"linux/amd64", "linux/arm64"}
    assert all("backend" not in r for r in catalog)

    updated_records = {
        r["service"]: r["status"]
        for r in parse_records(support_path.read_text(encoding="utf-8"))
    }
    assert updated_records == {"vllm-router": "published", "mindie-motor": "prepared"}

    # Missing SWR mirror for gpustack/mirrored-mindie-motor is reported by default
    # missing_mirrors and blocks Motor promotion until synced.
    assert missing_mirrors(
        motor_missing_swr_registry,
        candidates,
        parse_records(support_path.read_text(encoding="utf-8")),
    ) == [f"{MOTOR}:{motor_tag}@{motor_index}"]

    # Default promote promotes MindIE-Motor automatically once Docker Hub, Quay.io,
    # and SWR all match.
    mirrored_registry = _registry(
        tags={},
        objects=[
            (f"docker.io/{MIRROR_VLLM}", "v0.1.18", INDEX_DIGEST, _index()),
            (f"quay.io/{MIRROR_VLLM}", "v0.1.18", INDEX_DIGEST, _index()),
            (f"{swr}/{MIRROR_VLLM}", "v0.1.18", INDEX_DIGEST, _index()),
            (f"docker.io/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
            (f"quay.io/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
            (f"{swr}/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
        ],
    )
    res_motor = promote(
        mirrored_registry,
        catalog_path=catalog_path,
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
    )
    assert res_motor == {
        "promoted": [f"mindie-motor:3.3.0b1 ({motor_variant})"],
        "pending_mirrors": [],
        "mirror_conflicts": [],
        "incomplete_platforms": [],
    }
    final_catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert len(final_catalog) == 3
    final_records = {
        r["service"]: r["status"]
        for r in parse_records(support_path.read_text(encoding="utf-8"))
    }
    assert final_records == {"vllm-router": "published", "mindie-motor": "published"}


def test_verify_mirrored_catalog_checks_digests_and_omits_repacked_index_on_promote(
    monkeypatch,
    tmp_path,
    capsys,
):
    module = runpy.run_path(str(DISCOVERY))
    verify_catalog = module["verify_mirrored_catalog"]
    promote = module["promote_candidates"]
    swr = "swr.cn-south-1.myhuaweicloud.com"
    repacked_index = "sha256:" + "7" * 64
    wrong_manifest = "sha256:" + "8" * 64
    motor_tag = "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    motor_index = "sha256:" + "2" * 64

    catalog = [
        _catalog_row("vllm-router", "0.1.17", "amd64", AMD64, MIRROR_VLLM),
        _catalog_row("vllm-router", "0.1.17", "arm64", ARM64, MIRROR_VLLM),
        {
            "service": "mindie-motor",
            "service_version": "3.3.0b1",
            "variant": "vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12",
            "platform": "linux/arm64",
            "docker_image": f"{MIRROR_MOTOR}:{motor_tag}",
            "deprecated": False,
            "image_manifest_digest": ARM64,
            "image_index_digest": motor_index,
            "role_image": {"programs": [{"name": "MindIE-Motor"}]},
        },
    ]

    # Repacked index on quay.io with identical child platform digests passes verification.
    vllm_index = _index(("linux", "amd64", AMD64), ("linux", "arm64", ARM64))
    ok_crane = _registry(
        tags={},
        objects=[
            (f"docker.io/{MIRROR_VLLM}", "v0.1.17", INDEX_DIGEST, vllm_index),
            (f"quay.io/{MIRROR_VLLM}", "v0.1.17", repacked_index, vllm_index),
            (f"{swr}/{MIRROR_VLLM}", "v0.1.17", INDEX_DIGEST, vllm_index),
            (f"docker.io/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
            (f"quay.io/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
            (f"{swr}/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
        ],
    )
    assert verify_catalog(ok_crane, catalog) == []

    missing_motor_swr = _registry(
        tags={},
        objects=[
            (f"docker.io/{MIRROR_VLLM}", "v0.1.17", INDEX_DIGEST, vllm_index),
            (f"quay.io/{MIRROR_VLLM}", "v0.1.17", repacked_index, vllm_index),
            (f"{swr}/{MIRROR_VLLM}", "v0.1.17", INDEX_DIGEST, vllm_index),
            (f"docker.io/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
            (f"quay.io/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
        ],
        failures={("digest", f"{swr}/{MIRROR_MOTOR}:{motor_tag}")},
    )
    assert verify_catalog(missing_motor_swr, catalog) == [
        f"{swr}/{MIRROR_MOTOR}:{motor_tag}",
    ]

    # Promoting a candidate when a mirror repacked the manifest list succeeds,
    # omits image_index_digest from router.py.json, and keeps per-platform
    # image_manifest_digest.
    promote_catalog_path = tmp_path / "promoted-router.py.json"
    promote_catalog_path.write_text("[]\n", encoding="utf-8")
    candidates_path = tmp_path / "router-candidates.json"
    candidates_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "candidates": [
                    {
                        "service": "vllm-router",
                        "service_version": "0.1.17",
                        "variant": "",
                        "upstream_image": f"{VLLM}:v0.1.17",
                        "docker_image": f"{MIRROR_VLLM}:v0.1.17",
                        "image_index_digest": INDEX_DIGEST,
                        "platforms": {"linux/amd64": AMD64, "linux/arm64": ARM64},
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
                ],
            },
        ),
        encoding="utf-8",
    )
    support_path = tmp_path / "router-support-records.md"
    support_path.write_text(
        _support_template(
            "| vllm-router | 0.1.17 | - | linux/amd64, linux/arm64 | prepared |\n",
        ),
        encoding="utf-8",
    )
    supported_doc_path = tmp_path / "supported-routers.md"

    res = promote(
        ok_crane,
        catalog_path=promote_catalog_path,
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
    )
    assert res == {
        "promoted": ["vllm-router:0.1.17"],
        "pending_mirrors": [],
        "mirror_conflicts": [],
        "incomplete_platforms": [],
    }
    assert "omitting image_index_digest" in capsys.readouterr().err
    promoted_rows = json.loads(promote_catalog_path.read_text(encoding="utf-8"))
    assert len(promoted_rows) == 2
    assert all("image_index_digest" not in row for row in promoted_rows)
    assert {row["platform"]: row["image_manifest_digest"] for row in promoted_rows} == {
        "linux/amd64": AMD64,
        "linux/arm64": ARM64,
    }
    assert verify_catalog(ok_crane, promoted_rows) == []

    # Tampered child platform digest on quay.io fails verification!
    bad_crane = _registry(
        tags={},
        objects=[
            (f"docker.io/{MIRROR_VLLM}", "v0.1.17", INDEX_DIGEST, vllm_index),
            (
                f"quay.io/{MIRROR_VLLM}",
                "v0.1.17",
                repacked_index,
                _index(("linux", "amd64", wrong_manifest), ("linux", "arm64", ARM64)),
            ),
            (f"{swr}/{MIRROR_VLLM}", "v0.1.17", INDEX_DIGEST, vllm_index),
            (f"docker.io/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
            (f"quay.io/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
            (f"{swr}/{MIRROR_MOTOR}", motor_tag, motor_index, _index()),
        ],
    )
    assert verify_catalog(bad_crane, catalog) == [f"quay.io/{MIRROR_VLLM}:v0.1.17"]
    assert verify_catalog(bad_crane, promoted_rows) == [
        f"quay.io/{MIRROR_VLLM}:v0.1.17",
    ]

    # CLI --verify-mirrored-catalog returns 0 on match and 1 on mismatch.
    catalog_path = tmp_path / "router.py.json"
    catalog_path.write_text(json.dumps(catalog[:2]), encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_: subprocess.CompletedProcess(
            cmd,
            0,
            stdout=f"{INDEX_DIGEST}\n",
            stderr="",
        ),
    )
    assert (
        module["main"](["--verify-mirrored-catalog", "--catalog", str(catalog_path)])
        == 0
    )

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_: subprocess.CompletedProcess(
            cmd,
            0,
            stdout=f"{wrong_manifest}\n" if cmd[1] == "digest" else "{}",
            stderr="",
        ),
    )
    assert (
        module["main"](["--verify-mirrored-catalog", "--catalog", str(catalog_path)])
        == 1
    )

    # Empty clean-slate catalog passes --verify-mirrored-catalog without network calls.
    empty_catalog_path = tmp_path / "empty-router.py.json"
    empty_catalog_path.write_text("[]\n", encoding="utf-8")
    assert (
        verify_catalog(
            lambda *_: pytest.fail("empty catalog should not call crane"),
            [],
        )
        == []
    )
    assert (
        module["main"](
            ["--verify-mirrored-catalog", "--catalog", str(empty_catalog_path)],
        )
        == 0
    )


def test_repo_router_catalog_candidates_docs_and_crane_action_are_consistent():
    module = runpy.run_path(str(DISCOVERY))
    root = Path(__file__).resolve().parents[2]

    catalog = json.loads(
        (root / "gpustack_runner" / "router.py.json").read_text(encoding="utf-8"),
    )
    candidates = module["load_candidates"](root / "pack" / "router-candidates.json")
    support_text = (root / "docs" / "router-support-records.md").read_text(
        encoding="utf-8",
    )
    records = module["parse_router_support_records"](support_text)
    assert support_text == module["render_router_support_records"](
        support_text,
        records,
    )
    supported_doc = (root / "docs" / "supported-routers.md").read_text(encoding="utf-8")
    rendered = module["render_supported_routers_doc"](
        records,
        candidates,
        existing_text=supported_doc,
    )
    assert supported_doc == rendered

    # Every support record matches router-candidates.json, and every published
    # record (plus any already-published platform of a prepared record) matches
    # router.py.json platforms and digests.
    by_coord = {
        (r["service"], r["service_version"], r["variant"], r["platform"]): r
        for r in catalog
    }
    by_candidate = {
        (c["service"], c["service_version"], c["variant"]): c for c in candidates
    }
    for record in records:
        assert record["status"] in {"prepared", "published"}
        key = (record["service"], record["service_version"], record["variant"])
        candidate = by_candidate[key]
        for plat in record["platforms"]:
            assert plat in candidate["platforms"]
            if record["status"] == "published" or (*key, plat) in by_coord:
                row = by_coord[(*key, plat)]
                assert row["image_manifest_digest"] == candidate["platforms"][plat]
                assert row["docker_image"] == candidate["docker_image"]

    # Composite action pins the exact official crane v0.21.9 SHA-256 digests.
    action_text = (
        root / ".github" / "actions" / "install-crane" / "action.yml"
    ).read_text(encoding="utf-8")
    assert "v0.21.9" in action_text
    assert (
        "5c16d8ddb971cb1d5e6ed8b1e743da8224414eeba2c2762d8f1a61b2f095699e"
        in action_text
    )
    assert (
        "1f4c647b7bb260ab5435661df5b526cf59950ebf95201790db7183ac189cbcbd"
        in action_text
    )
    assert "eeba2d27" not in action_text


def test_four_component_releases_are_discovered_and_grammar_misses_are_logged(capsys):
    module = runpy.run_path(str(DISCOVERY))
    patch_digest = "sha256:" + "e" * 64
    crane = _registry(
        tags={
            VLLM: [
                "v0.1.16.1",
                "v0.1.16.1-x86_64",
                "v0.1.17",
                "v0.1.17.post1",
                "v0.1.18-preview",
                "nightly-20261121-e8ce7ea",
                "latest",
            ],
        },
        objects=[],
    )
    tags = module["release_tags"](crane, VLLM)
    assert {(tag.name, tag.release) for tag in tags} == {
        ("v0.1.16.1", "0.1.16.1"),
        ("v0.1.16.1-x86_64", "0.1.16.1"),
        ("v0.1.17", "0.1.17"),
        ("v0.1.17.post1", "0.1.17.post1"),
    }
    stderr = capsys.readouterr().err
    # A release-like miss is reported; nightly and floating tags stay quiet.
    assert "v0.1.18-preview" in stderr
    assert "nightly" not in stderr
    assert "latest" not in stderr

    # A four-component patch above the floor is verified like any other release.
    select = module["find_verified_routers"]
    verified = select(
        _registry(
            tags={VLLM: ["v0.1.17", "v0.1.17.1"]},
            objects=[
                (
                    VLLM,
                    "v0.1.17.1",
                    patch_digest,
                    _index(("linux", "amd64", patch_digest)),
                ),
            ],
        ),
        [_catalog_row("vllm-router", "0.1.17", "amd64", AMD64)],
        source="vllm-router",
        platform="linux/amd64",
        verify=lambda candidate: {"version": candidate["release"]},
    )["verified"]
    assert verified == [{"version": "0.1.17.1"}]


def test_validate_args_accepts_four_component_stable_versions():
    module = runpy.run_path(str(DISCOVERY))

    def parse(argv):
        parser = module["_build_parser"]()
        args = parser.parse_args(argv)
        module["_validate_args"](parser, args)
        return args

    verify = ["--source", "vllm-router", "--platform", "linux/amd64", "--verify"]
    assert parse([*verify, "--version", "0.1.18.1"]).version == "0.1.18.1"
    assert parse([*verify, "--min-version", "0.1.18.1"]).min_version == "0.1.18.1"
    # Verification still refuses prereleases and two-component versions.
    with pytest.raises(SystemExit):
        parse([*verify, "--version", "0.1.19rc1"])
    with pytest.raises(SystemExit):
        parse([*verify, "--version", "0.1"])


def test_router_catalog_row_accepts_four_component_release():
    validate = runpy.run_path(str(DISCOVERY))["_validate_router_row"]
    row = _catalog_row("vllm-router", "0.1.18.1", "amd64", AMD64)
    row["role_image"] = {"programs": [{"name": "vLLM Router"}]}
    assert validate("vllm-router", row)["service_version"] == "0.1.18.1"


def test_promote_reports_absent_mirrors_as_pending_but_not_conflicting(tmp_path):
    module = runpy.run_path(str(DISCOVERY))
    promote = module["promote_candidates"]
    swr = "swr.cn-south-1.myhuaweicloud.com"
    candidates = [
        {
            "service": "vllm-router",
            "service_version": "0.1.18",
            "variant": "",
            "upstream_image": f"{VLLM}:v0.1.18",
            "docker_image": f"{MIRROR_VLLM}:v0.1.18",
            "image_index_digest": INDEX_DIGEST,
            "platforms": {"linux/amd64": AMD64, "linux/arm64": ARM64},
            "role_image": {"programs": [{"name": "vLLM Router"}]},
        },
    ]
    catalog_path = tmp_path / "router.py.json"
    catalog_path.write_text("[]\n", encoding="utf-8")
    candidates_path = tmp_path / "router-candidates.json"
    candidates_path.write_text(
        json.dumps({"schema_version": 1, "candidates": candidates}),
        encoding="utf-8",
    )
    support_path = tmp_path / "router-support-records.md"
    support_path.write_text(
        _support_template(
            "| vllm-router | 0.1.18 | - | linux/amd64, linux/arm64 | prepared |\n",
        ),
        encoding="utf-8",
    )
    # Docker Hub has the tag; Quay has not received it yet.
    registry = _registry(
        tags={},
        objects=[
            (f"docker.io/{MIRROR_VLLM}", "v0.1.18", INDEX_DIGEST, _index()),
            (f"{swr}/{MIRROR_VLLM}", "v0.1.18", INDEX_DIGEST, _index()),
        ],
        failures={("digest", f"quay.io/{MIRROR_VLLM}:v0.1.18")},
    )
    result = promote(
        registry,
        catalog_path=catalog_path,
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=tmp_path / "supported-routers.md",
    )
    assert result == {
        "promoted": [],
        "pending_mirrors": [f"{VLLM}:v0.1.18@{INDEX_DIGEST}"],
        "mirror_conflicts": [],
        "incomplete_platforms": [],
    }
    assert json.loads(catalog_path.read_text(encoding="utf-8")) == []


def test_stage1_prepare_motor_clears_programs_when_a_platform_is_added(
    tmp_path,
    capsys,
):
    module = runpy.run_path(str(DISCOVERY))
    prepare = module["prepare_candidates"]
    motor_tag = "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    catalog_path = tmp_path / "router.py.json"
    catalog_path.write_text("[]\n", encoding="utf-8")
    candidates_path = tmp_path / "router-candidates.json"
    support_path = tmp_path / "router-support-records.md"
    support_path.write_text(_support_template(), encoding="utf-8")
    supported_doc_path = tmp_path / "supported-routers.md"

    def receipt(*platform_digests, index_digest):
        return {
            "schema_version": 1,
            "candidates": [
                {
                    "image": f"{MOTOR}:{motor_tag}",
                    "release": "3.3.0b1",
                    "platform": platform,
                    "manifest_digest": digest,
                    "index_digest": index_digest,
                    "motor": {
                        "engine": "vllm-ascend",
                        "engine_version": "0.32.0rc1",
                        "chip": "a2",
                        "os": "ubuntu22.04",
                        "python": "3.12",
                    },
                }
                for platform, digest in platform_digests
            ],
        }

    def run(payload):
        return prepare(
            candidates_path=candidates_path,
            support_records_path=support_path,
            supported_doc_path=supported_doc_path,
            catalog_path=catalog_path,
            receipts=[payload],
            source="mindie-motor",
        )

    # A single-platform image has no index digest.
    run(receipt(("linux/arm64", ARM64), index_digest=None))
    data = json.loads(candidates_path.read_text(encoding="utf-8"))
    data["candidates"][0]["role_image"]["programs"] = [{"name": "MindIE-Motor"}]
    candidates_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    # Upstream re-pushes the tag as multi-arch; arm64 keeps its digest.
    capsys.readouterr()
    run(
        receipt(
            ("linux/arm64", ARM64),
            ("linux/amd64", AMD64),
            index_digest=INDEX_DIGEST,
        ),
    )
    assert "Cleared role_image.programs" in capsys.readouterr().err
    updated = json.loads(candidates_path.read_text(encoding="utf-8"))["candidates"][0]
    assert updated["platforms"] == {"linux/amd64": AMD64, "linux/arm64": ARM64}
    # Stale custom programs are reset to the default MindIE-Motor programs.
    assert [p["name"] for p in updated["role_image"]["programs"]] == [
        "MindIE-Motor",
        "KV Conductor",
    ]


def test_router_waits_for_every_platform_before_mirroring_or_publishing(tmp_path):
    module = runpy.run_path(str(DISCOVERY))
    missing_mirrors = module["missing_candidate_mirrors"]
    promote = module["promote_candidates"]
    parse_records = module["parse_router_support_records"]
    swr = "swr.cn-south-1.myhuaweicloud.com"
    candidate = {
        "service": "vllm-router",
        "service_version": "0.1.18",
        "variant": "",
        "upstream_image": f"{VLLM}:v0.1.18",
        "docker_image": f"{MIRROR_VLLM}:v0.1.18",
        "image_index_digest": INDEX_DIGEST,
        "platforms": {"linux/amd64": AMD64},
        "role_image": {"programs": [{"name": "vLLM Router"}]},
    }
    catalog_path = tmp_path / "router.py.json"
    catalog_path.write_text("[]\n", encoding="utf-8")
    candidates_path = tmp_path / "router-candidates.json"
    support_path = tmp_path / "router-support-records.md"
    supported_doc_path = tmp_path / "supported-routers.md"

    def write(platforms):
        candidates_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "candidates": [{**candidate, "platforms": platforms}],
                },
            ),
            encoding="utf-8",
        )
        support_path.write_text(
            _support_template(
                f"| vllm-router | 0.1.18 | - | {', '.join(platforms)} | prepared |\n",
            ),
            encoding="utf-8",
        )

    # Every mirror already serves the image, so only platform coverage decides.
    mirrored = _registry(
        tags={},
        objects=[
            (f"{registry}/{MIRROR_VLLM}", "v0.1.18", INDEX_DIGEST, _index())
            for registry in ("docker.io", "quay.io", swr)
        ],
    )

    # Only amd64 verified: neither mirrored nor published.
    write({"linux/amd64": AMD64})
    records = parse_records(support_path.read_text(encoding="utf-8"))
    assert missing_mirrors(_registry(tags={}, objects=[]), [candidate], records) == []
    held = promote(
        mirrored,
        catalog_path=catalog_path,
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
    )
    assert held["promoted"] == []
    assert held["incomplete_platforms"] == ["vllm-router:0.1.18 (linux/arm64)"]
    assert json.loads(catalog_path.read_text(encoding="utf-8")) == []
    assert [
        r["status"] for r in parse_records(support_path.read_text(encoding="utf-8"))
    ] == ["prepared"]

    # Both platforms verified: published together.
    write({"linux/amd64": AMD64, "linux/arm64": ARM64})
    published = promote(
        mirrored,
        catalog_path=catalog_path,
        candidates_path=candidates_path,
        support_records_path=support_path,
        supported_doc_path=supported_doc_path,
    )
    assert published["promoted"] == ["vllm-router:0.1.18"]
    assert published["incomplete_platforms"] == []
    assert {
        row["platform"] for row in json.loads(catalog_path.read_text(encoding="utf-8"))
    } == {"linux/amd64", "linux/arm64"}
