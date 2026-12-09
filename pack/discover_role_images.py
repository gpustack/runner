"""Discover upstream router images, prepare candidates, and promote verified mirrors."""

from __future__ import annotations

import argparse
import json
import platform as host_platform
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

SOURCES = {
    "vllm-router": "vllm/vllm-router",
    "sgl-router": "lmsysorg/sgl-router",
    "mindie-motor": "swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor",
}
MIN_VERSIONS = {
    "vllm-router": "0.1.17",
    "sgl-router": "0.1.0",
    "mindie-motor": "3.3.0b1",
}
MIRROR_REPOSITORIES = {
    "vllm-router": "gpustack/mirrored-vllm-router",
    "sgl-router": "gpustack/mirrored-sgl-router",
    "mindie-motor": "gpustack/mirrored-mindie-motor",
}
SWR_REGISTRY = "swr.cn-south-1.myhuaweicloud.com"
DEFAULT_MIRROR_REGISTRIES = (
    "docker.io",
    "quay.io",
    SWR_REGISTRY,
)
MOTOR_REPOSITORY = SOURCES["mindie-motor"]
# Prune MindIE-Motor discovery to Ubuntu 22.04 images for supported Ascend chips
# (910B = a2, A3 = a3, 950 = a5) so automated discovery/mirroring avoids
# duplicating openEuler variants.
MOTOR_ALLOWED_OS = frozenset({"ubuntu22.04"})
MOTOR_ALLOWED_CHIPS = frozenset({"a2", "a3", "a5"})
ROUTER_PROGRAM_NAMES = {
    "vllm-router": "vLLM Router",
    "sgl-router": "sgl-router",
}
SERVICE_DISPLAY_NAMES = {
    "vllm-router": "vLLM Router",
    "sgl-router": "SGLang Router",
    "mindie-motor": "MindIE-Motor",
}
ROUTER_FLAGS = {
    "vllm-router": {
        "--host",
        "--port",
        "--prometheus-host",
        "--prometheus-port",
        "--vllm-pd-disaggregation",
        "--kv-connector",
        "--decode",
        "--prefill-policy",
        "--decode-policy",
        "--epd-config",
        "--enable-igw",
        "--pd-kv-events",
    },
    "sgl-router": {
        "--host",
        "--port",
        "--model-id",
        "--worker-urls",
        "--no-tokenizer",
        "--tokenizer-path",
        "--chat-routing",
        "--policy",
        "--cache-affinity-min-matched-tokens",
    },
}
ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURES = {
    "amd64": "amd64",
    "x86_64": "amd64",
    "arm64": "arm64",
    "aarch64": "arm64",
}
PLATFORMS = {f"linux/{architecture}" for architecture in ARCHITECTURES.values()}
# Standalone Routers run on CPU workers of either architecture, so a release is
# mirrored and published only after every platform verifies. MindIE-Motor is
# validated on Ascend hardware per published platform instead.
REQUIRED_PLATFORMS = {
    "vllm-router": frozenset(PLATFORMS),
    "sgl-router": frozenset(PLATFORMS),
}
DEFAULT_PLATFORM_VARIANTS = {
    "linux/arm64/v8": "linux/arm64",
    "linux/amd64/v1": "linux/amd64",
}
# Upstream also publishes four-component patch releases such as v0.1.16.1.
STABLE_VERSION = r"[0-9]+(?:\.[0-9]+){2,}"
VERSION = rf"{STABLE_VERSION}(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?"
ROUTER_TAG = re.compile(
    rf"v?(?P<release>{VERSION})(?:-(?P<arch>{'|'.join(ARCHITECTURES)}))?",
)
RELEASE_LIKE_TAG = re.compile(r"v[0-9]")
MOTOR_TAG = re.compile(
    rf"(?P<release>{VERSION})-(?P<engine>vllm_ascend|sglang)(?P<engine_version>{VERSION})"
    r"-(?P<chip>a[0-9]+)-(?P<os>[a-z]+[0-9]+\.[0-9]+)-py(?P<python>[0-9]+\.[0-9]+)",
)
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
INDEX_TYPES = {
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
}
IMAGE_TYPES = {
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
}

ROUTER_SUPPORT_START = "<!-- router-support-records:start -->"
ROUTER_SUPPORT_END = "<!-- router-support-records:end -->"
ROUTER_SUPPORT_COLUMNS = ("Service", "Version", "Variant", "Platforms", "Status")
SUPPORTED_ROUTERS_START = "<!-- supported-routers:start -->"
SUPPORTED_ROUTERS_END = "<!-- supported-routers:end -->"

Crane = Callable[..., str]
Candidate = dict[str, Any]


class IncompatibleImageError(ValueError):
    """The inspected or probed image is incompatible with this catalog."""


@dataclass(frozen=True)
class ReleaseTag:
    name: str
    release: str
    architecture: str | None = None
    motor: dict[str, str] | None = None


def _version_sort_key(
    version: str,
) -> tuple[int, Version | list[tuple[int, int | str]]]:
    try:
        return (1, Version(version))
    except InvalidVersion:
        return (
            0,
            [(0, int(x)) if x.isdigit() else (1, x) for x in version.split(".")],
        )


def default_router_role_image(source: str, release: str) -> dict[str, Any]:
    """Build explicit role_image.programs metadata for official single-program routers."""
    return {
        "programs": [
            {
                "name": ROUTER_PROGRAM_NAMES[source],
                "version": release,
                "entrypoint": [f"/usr/local/bin/{source}"],
            },
        ],
    }


def default_motor_role_image(
    release: str,
    motor: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build default MindIE-Motor Coordinator and KV Conductor program metadata."""
    program_version = release
    role_image: dict[str, Any] = {
        "programs": [
            {
                "name": "MindIE-Motor",
                "version": program_version,
                "entrypoint": ["python3", "-m", "motor.coordinator.main"],
                "health_path": "/v1/models",
                "capabilities": ["conductor_query"],
                "ports": [
                    {"name": "management", "inject_to": "files"},
                    {"name": "prometheus", "inject_to": "files"},
                ],
            },
            {
                "name": "KV Conductor",
                "version": program_version,
                "entrypoint": ["python3", "-m", "motor.kv_conductor"],
                "health_path": "/health",
                "capabilities": ["kv_index"],
            },
        ],
    }
    if motor:
        role_image["motor"] = motor
    return role_image


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = (path.stat().st_mode & 0o777) if path.exists() else 0o644
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as temporary:
        temporary.write(content)
    temporary_path = Path(temporary.name)
    try:
        temporary_path.chmod(mode)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: object) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def release_tags(crane: Crane, repository: str) -> list[ReleaseTag]:
    tags = set(crane("ls", repository).splitlines())
    pattern = MOTOR_TAG if repository == MOTOR_REPOSITORY else ROUTER_TAG
    releases = []
    for tag in sorted(tags):
        match = pattern.fullmatch(tag)
        if match is None:
            # Surface grammar misses instead of silently skipping a release.
            if repository != MOTOR_REPOSITORY and RELEASE_LIKE_TAG.match(tag):
                sys.stderr.write(
                    f"Ignoring {repository}:{tag}: release-like tag does not match "
                    "the supported version grammar.\n",
                )
            continue
        fields = match.groupdict()
        release = fields.pop("release")
        if repository == MOTOR_REPOSITORY:
            fields["engine"] = fields["engine"].replace("_", "-")
            if (
                fields["os"] not in MOTOR_ALLOWED_OS
                or fields["chip"] not in MOTOR_ALLOWED_CHIPS
            ):
                continue
            releases.append(ReleaseTag(tag, release, motor=fields))
        else:
            releases.append(ReleaseTag(tag, release, ARCHITECTURES.get(fields["arch"])))
    return sorted(
        releases,
        key=lambda tag: (
            tag.name != f"v{tag.release}",
            tag.architecture is not None,
            tag.name,
        ),
    )


def image_digest(value: object, reference: str) -> str:
    if not isinstance(value, str) or DIGEST.fullmatch(value) is None:
        msg = f"{reference} did not return a valid image digest"
        raise ValueError(msg)
    return value


def _normalize_platform(platform: str) -> str:
    return DEFAULT_PLATFORM_VARIANTS.get(platform, platform)


def _platform(data: object) -> str:
    if not isinstance(data, dict):
        return ""
    os_name = data.get("os")
    architecture = data.get("architecture")
    if not isinstance(os_name, str) or not isinstance(architecture, str):
        return ""
    variant = data.get("variant")
    if variant not in (None, "") and not isinstance(variant, str):
        return ""
    raw = f"{os_name}/{architecture}" + (f"/{variant}" if variant else "")
    return _normalize_platform(raw)


def platforms(crane: Crane, reference: str, digest: str) -> tuple[bool, dict[str, str]]:
    manifest = json.loads(crane("manifest", reference))
    if not isinstance(manifest, dict) or manifest.get("schemaVersion") != 2:
        msg = f"{reference} did not return a schema 2 manifest"
        raise ValueError(msg)
    media_type = manifest.get("mediaType")
    if media_type is not None and not isinstance(media_type, str):
        msg = f"{reference} returned an invalid manifest media type"
        raise ValueError(msg)
    descriptors = manifest.get("manifests")
    is_image = media_type in IMAGE_TYPES or (
        media_type is None
        and isinstance(manifest.get("config"), dict)
        and isinstance(manifest.get("layers"), list)
    )
    if is_image:
        if manifest.get("artifactType"):
            return False, {}
        platform = _platform(json.loads(crane("config", reference)))
        return False, {platform: digest} if platform in PLATFORMS else {}
    if not isinstance(descriptors, list) or (
        media_type is not None and media_type not in INDEX_TYPES
    ):
        msg = f"{reference} returned an unsupported manifest media type"
        raise ValueError(msg)

    children: dict[str, str] = {}
    for descriptor in descriptors:
        if not isinstance(descriptor, dict):
            msg = f"{reference} returned a malformed manifest descriptor"
            raise TypeError(msg)
        annotations = descriptor.get("annotations")
        if descriptor.get("artifactType") or (
            isinstance(annotations, dict)
            and annotations.get("vnd.docker.reference.type") == "attestation-manifest"
        ):
            continue
        platform = _platform(descriptor.get("platform"))
        child_type = descriptor.get("mediaType")
        if (
            platform not in PLATFORMS
            or not isinstance(child_type, str)
            or child_type not in IMAGE_TYPES
        ):
            continue
        child_digest = image_digest(descriptor.get("digest"), reference)
        if children.setdefault(platform, child_digest) != child_digest:
            msg = f"{reference} has conflicting manifests for {platform}"
            raise ValueError(msg)
    return True, children


def image_candidates(
    crane: Crane,
    repository: str,
    tag: ReleaseTag,
) -> Iterator[Candidate]:
    image = f"{repository}:{tag.name}"
    digest = image_digest(crane("digest", image).strip(), image)
    # Resolve a mutable tag once. All subsequent reads use the immutable digest.
    is_index, children = platforms(crane, f"{repository}@{digest}", digest)
    if tag.architecture is not None:
        expected = f"linux/{tag.architecture}"
        if expected not in children:
            msg = f"{image} architecture suffix does not match any image platform"
            raise ValueError(msg)
        children = {expected: children[expected]}
    for platform, manifest_digest in sorted(children.items()):
        candidate: Candidate = {
            "image": image,
            "release": tag.release,
            "platform": platform,
            "manifest_digest": manifest_digest,
        }
        if is_index:
            candidate["index_digest"] = digest
        if tag.motor is not None:
            candidate["motor"] = tag.motor
        yield candidate


def _tag_candidates(
    crane: Crane,
    repository: str,
    tag: ReleaseTag,
    *,
    transient_errors: list[Exception] | None = None,
) -> Iterator[Candidate]:
    try:
        yield from image_candidates(crane, repository, tag)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        sys.stderr.write(f"Could not inspect {repository}:{tag.name}: {error}\n")
        if transient_errors is not None:
            transient_errors.append(error)
    except (TypeError, ValueError) as error:
        sys.stderr.write(f"Could not inspect {repository}:{tag.name}: {error}\n")


def discover(
    crane: Crane,
    *,
    source: str | None = None,
    platform: str | None = None,
    version: str | None = None,
    min_version: str | None = None,
) -> dict:
    candidates = {}
    transient_errors: list[Exception] = []
    source_items = ((source, SOURCES[source]),) if source else tuple(SOURCES.items())
    for source_name, repository in source_items:
        configured_min = (
            min_version if min_version is not None else MIN_VERSIONS.get(source_name)
        )
        min_floor = Version(configured_min) if configured_min else None
        eligible_tags = [
            tag
            for tag in release_tags(crane, repository)
            if (
                tag.release == version
                if version is not None
                else (min_floor is None or Version(tag.release) >= min_floor)
            )
        ]
        if version is None and any(
            not Version(tag.release).is_prerelease for tag in eligible_tags
        ):
            eligible_tags = [
                tag for tag in eligible_tags if not Version(tag.release).is_prerelease
            ]
        for tag in eligible_tags:
            if (
                platform
                and tag.architecture
                and platform != f"linux/{tag.architecture}"
            ):
                continue
            for candidate in _tag_candidates(
                crane,
                repository,
                tag,
                transient_errors=transient_errors,
            ):
                if platform and candidate["platform"] != platform:
                    continue
                # Keep Motor tags because they carry distinct packaging variants.
                variant = tag.name if tag.motor is not None else tag.release
                key = (
                    repository,
                    variant,
                    candidate["platform"],
                    candidate["manifest_digest"],
                )
                candidates.setdefault(key, candidate)
    if not candidates and transient_errors:
        raise transient_errors[0]
    return {
        "schema_version": 1,
        "candidates": sorted(
            candidates.values(),
            key=lambda entry: (entry["image"], entry["platform"]),
        ),
    }


def run_crane(executable: str, *args: str) -> str:
    result = subprocess.run(  # noqa: S603 - executable resolved from PATH; arguments are data.
        [executable, *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout


def _mirrored_image(source: str, upstream_image: str) -> str:
    prefix = f"{SOURCES[source]}:"
    if not upstream_image.startswith(prefix) or not upstream_image[len(prefix) :]:
        msg = f"{upstream_image} does not belong to {SOURCES[source]}"
        raise ValueError(msg)
    tag = upstream_image[len(prefix) :]
    return f"{MIRROR_REPOSITORIES[source]}:{tag}"


def _upstream_image(source: str, docker_image: str) -> str:
    prefix = f"{MIRROR_REPOSITORIES[source]}:"
    if not docker_image.startswith(prefix) or not docker_image[len(prefix) :]:
        msg = f"{docker_image} does not belong to {MIRROR_REPOSITORIES[source]}"
        raise ValueError(msg)
    tag = docker_image[len(prefix) :]
    return f"{SOURCES[source]}:{tag}"


def verify_router(docker: str, source: str, candidate: Candidate) -> dict:
    """Check the native CLI with an isolated container at the platform digest."""
    repository = SOURCES[source]
    platform = candidate["platform"]
    release = candidate["release"]
    digest = image_digest(candidate.get("manifest_digest"), str(candidate.get("image")))
    reference = f"{repository}@{digest}"
    executable = f"/usr/local/bin/{source}"
    subprocess.run(  # noqa: S603 - Fixed options with registry-derived image identity.
        [docker, "pull", "--platform", platform, reference],
        capture_output=True,
        check=True,
        text=True,
        timeout=120,
    )
    image_platform = _normalize_platform(
        subprocess.run(  # noqa: S603 - Examine the selected digest.
            [
                docker,
                "image",
                "inspect",
                "--format",
                "{{.Os}}/{{.Architecture}}{{if .Variant}}/{{.Variant}}{{end}}",
                reference,
            ],
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        ).stdout.strip(),
    )
    if image_platform != platform:
        msg = f"{reference} has platform {image_platform}, expected {platform}"
        raise IncompatibleImageError(msg)

    def run(*args: str) -> str:
        name = "runner-router-probe-" + uuid.uuid4().hex
        command = [
            docker,
            "run",
            "--rm",
            "--name",
            name,
            "--pull=never",
            "--platform",
            platform,
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65532:65532",
            "--memory=512m",
            "--cpus=1",
            "--pids-limit=128",
            "--entrypoint",
            executable,
            reference,
            *args,
        ]
        try:
            result = subprocess.run(  # noqa: S603 - Fixed digest and executable.
                command,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
        except subprocess.TimeoutExpired as error:
            subprocess.run(  # noqa: S603 - Remove the current timed-out probe.
                [docker, "rm", "-f", name],
                capture_output=True,
                check=False,
                timeout=15,
            )
            msg = f"{reference} timed out running {executable}"
            raise IncompatibleImageError(msg) from error
        except subprocess.CalledProcessError as error:
            if error.returncode == 125:
                raise
            detail = (error.stderr or error.stdout or "").strip()
            msg = f"{reference} failed running {executable} (exit {error.returncode})"
            if detail:
                msg = f"{msg}: {detail}"
            raise IncompatibleImageError(msg) from error
        return result.stdout + "\n" + result.stderr

    reported_version = run("--version")
    if f"{source} {release}" not in reported_version.splitlines():
        msg = f"{reference} did not report {source} {release}"
        raise IncompatibleImageError(msg)
    # The vLLM binary handles --prefill before its main argument parser.
    help_prefix = (
        ("--prefill", "http://127.0.0.1:19001") if source == "vllm-router" else ()
    )
    help_output = run(*help_prefix, "--help")
    advertised = set(
        re.findall(
            r"^\s*(?:-\w,?\s+)?(--[\w-]+)(?=\s|,|=|$)",
            help_output,
            re.MULTILINE,
        ),
    )
    if missing := ROUTER_FLAGS[source] - advertised:
        msg = (
            f"{reference} does not support required flags: {', '.join(sorted(missing))}"
        )
        raise IncompatibleImageError(msg)

    docker_image = _mirrored_image(source, str(candidate["image"]))
    row: dict[str, Any] = {
        "service": source,
        "service_version": release,
        "variant": "",
        "platform": platform,
        "docker_image": docker_image,
        "deprecated": False,
        "image_manifest_digest": digest,
        "role_image": default_router_role_image(source, release),
    }
    if index_digest := candidate.get("index_digest"):
        row["image_index_digest"] = image_digest(index_digest, docker_image)
    sys.stderr.write(f"Verified {candidate['image']} ({platform}, {digest}).\n")
    return row


def _coordinate(row: dict) -> tuple:
    return (
        row.get("service"),
        row.get("service_version"),
        row.get("variant", ""),
        row.get("platform"),
    )


def publishable_router_tag(source: str, image: object, release: str) -> bool:
    if source == "mindie-motor":
        return isinstance(image, str) and image.startswith(
            f"{MIRROR_REPOSITORIES[source]}:{release}-",
        )
    return image == f"{MIRROR_REPOSITORIES[source]}:v{release}"


def find_verified_routers(
    crane: Crane,
    published: list[dict],
    *,
    source: str,
    platform: str,
    verify: Callable[[Candidate], dict],
    exact_version: str | None = None,
    min_version: str | None = None,
) -> dict:
    existing = {
        version
        for row in published
        if row.get("service") == source
        and row.get("platform") == platform
        and isinstance(version := row.get("service_version"), str)
        and re.fullmatch(STABLE_VERSION, version)
    }
    output = {"schema_version": 1, "candidates": [], "verified": []}
    if exact_version in existing:
        return output
    explicit_min = min_version if min_version else None
    configured_min = (
        explicit_min if min_version is not None else MIN_VERSIONS.get(source)
    )
    min_floor = Version(configured_min) if configured_min is not None else None
    baseline = min(map(Version, existing), default=None)

    def _eligible(release: str) -> bool:
        if exact_version is not None:
            return release == exact_version
        if release in existing:
            return False
        parsed = Version(release)
        if explicit_min is not None:
            return parsed >= Version(explicit_min)
        if baseline is not None:
            if min_floor is not None and parsed < min_floor:
                return False
            return parsed > baseline
        if min_floor is not None:
            return parsed >= min_floor
        return True

    repository = SOURCES[source]
    releases = (
        tag
        for tag in release_tags(crane, repository)
        if tag.name == f"v{tag.release}"
        and re.fullmatch(STABLE_VERSION, tag.release)
        and _eligible(tag.release)
    )
    transient_errors: list[Exception] = []
    # When verifying a single exact version (or bootstrapping an empty catalog
    # without a configured minimum floor), stop after the first verified
    # release. With a floor or existing baseline, verify all eligible
    # unrecorded releases newest-first so bootstrap releases, intermediate
    # releases, and patch backports are not skipped.
    stop_on_first = exact_version is not None or (not existing and min_floor is None)
    for tag in sorted(
        releases,
        key=lambda tag: Version(tag.release),
        reverse=True,
    ):
        for candidate in _tag_candidates(
            crane,
            repository,
            tag,
            transient_errors=transient_errors,
        ):
            if candidate["platform"] != platform:
                continue
            output["candidates"].append(candidate)
            try:
                output["verified"].append(verify(candidate))
            except (
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
                OSError,
            ) as error:
                sys.stderr.write(
                    f"Could not verify {candidate['image']} ({platform}): {error}\n",
                )
                transient_errors.append(error)
            except ValueError as error:
                sys.stderr.write(
                    f"Could not verify {candidate['image']} ({platform}): {error}\n",
                )
            else:
                if stop_on_first:
                    return output
                break
    if not output["verified"] and transient_errors:
        raise transient_errors[0]
    if exact_version:
        msg = f"No verified {source} {exact_version} image for {platform}"
        raise ValueError(msg)
    return output


def _sort_router_catalog(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = list(rows)
    ordered.sort(key=lambda row: row.get("platform") or "")
    ordered.sort(key=lambda row: row.get("variant") or "")
    ordered.sort(
        key=lambda row: _version_sort_key(row.get("service_version") or ""),
        reverse=True,
    )
    ordered.sort(key=lambda row: row.get("service") or "")
    return ordered


def _validate_router_row(source: str, row: dict[str, Any]) -> dict[str, Any]:
    coordinate = _coordinate(row)
    service, version, variant, platform = coordinate
    forbidden = {
        "backend",
        "backend_version",
        "original_backend_version",
        "backend_variant",
    }
    if forbidden & set(row.keys()):
        msg = f"Invalid {source} catalog row: unexpected runner backend fields"
        raise ValueError(msg)
    version_pattern = VERSION if source == "mindie-motor" else STABLE_VERSION
    if (
        service != source
        or platform not in PLATFORMS
        or not isinstance(version, str)
        or re.fullmatch(version_pattern, version) is None
        or not isinstance(variant, str)
        or not publishable_router_tag(source, row.get("docker_image"), version)
    ):
        msg = f"Invalid {source} catalog entry: {coordinate}"
        raise ValueError(msg)
    if source == "mindie-motor" and not variant:
        msg = f"Invalid {source} catalog entry: variant is required"
        raise ValueError(msg)
    if source != "mindie-motor" and variant != "":
        msg = f"Invalid {source} catalog entry: unexpected variant {variant!r}"
        raise ValueError(msg)
    manifest_digest = image_digest(
        row.get("image_manifest_digest"),
        row["docker_image"],
    )
    role_image = row.get("role_image")
    if (
        not isinstance(role_image, dict)
        or not isinstance(role_image.get("programs"), list)
        or not role_image["programs"]
    ):
        msg = f"Invalid {source} catalog entry: role_image.programs is required"
        raise ValueError(msg)
    normalized: dict[str, Any] = {
        "service": service,
        "service_version": version,
        "variant": variant,
        "platform": platform,
        "docker_image": row["docker_image"],
    }
    if "image_index_digest" in row and row["image_index_digest"] is not None:
        normalized["image_index_digest"] = image_digest(
            row["image_index_digest"],
            row["docker_image"],
        )
    normalized["image_manifest_digest"] = manifest_digest
    normalized["deprecated"] = bool(row.get("deprecated", False))
    normalized["role_image"] = role_image
    return normalized


def merge_catalog(path: Path, source: str, rows: list[dict[str, Any]]) -> int:
    """Merge verified router rows into router.py.json without replacing existing rows."""
    catalog = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    occupied = {_coordinate(row) for row in catalog}
    additions = []
    for row in rows:
        normalized = _validate_router_row(source, row)
        coordinate = _coordinate(normalized)
        if coordinate not in occupied:
            additions.append(normalized)
            occupied.add(coordinate)
    if additions:
        merged = _sort_router_catalog([*catalog, *additions])
        _atomic_write_json(path, merged)
    return len(additions)


def _candidate_key(entry: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(entry["service"]),
        str(entry["service_version"]),
        str(entry.get("variant", "")),
    )


def _sort_candidates(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = list(entries)
    ordered.sort(key=lambda entry: entry.get("variant") or "")
    ordered.sort(
        key=lambda entry: _version_sort_key(entry.get("service_version") or ""),
        reverse=True,
    )
    ordered.sort(key=lambda entry: entry.get("service") or "")
    return ordered


def load_candidates(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("candidates"), list):
        return list(payload["candidates"])
    msg = f"{path} must be a JSON object with a 'candidates' list"
    raise ValueError(msg)


def save_candidates(path: Path, entries: list[dict[str, Any]]) -> None:
    _atomic_write_json(
        path,
        {
            "schema_version": 1,
            "candidates": _sort_candidates(entries),
        },
    )


def parse_router_support_records(text: str) -> list[dict[str, Any]]:
    """Parse machine-managed router support records from docs/router-support-records.md."""
    if text.count(ROUTER_SUPPORT_START) != 1 or text.count(ROUTER_SUPPORT_END) != 1:
        msg = "router-support-records.md missing or duplicate markers"
        raise ValueError(msg)
    start = text.index(ROUTER_SUPPORT_START) + len(ROUTER_SUPPORT_START)
    end = text.index(ROUTER_SUPPORT_END)
    if end < start:
        msg = "router-support-records.md markers are out of order"
        raise ValueError(msg)
    lines = [line.strip() for line in text[start:end].splitlines() if line.strip()]
    if len(lines) < 2:
        msg = "router-support-records.md missing table header"
        raise ValueError(msg)
    header = tuple(cell.strip() for cell in lines[0].strip("|").split("|"))
    if header != ROUTER_SUPPORT_COLUMNS:
        msg = f"router-support-records.md unexpected columns: {header}"
        raise ValueError(msg)
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for line in lines[2:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != len(ROUTER_SUPPORT_COLUMNS):
            msg = f"router-support-records.md row column mismatch: {line}"
            raise ValueError(msg)
        service, version, raw_variant, raw_platforms, status = cells
        if service not in SOURCES:
            msg = f"router-support-records.md unknown service: {service!r}"
            raise ValueError(msg)
        if status not in {"prepared", "published"}:
            msg = f"router-support-records.md invalid status: {status!r}"
            raise ValueError(msg)
        variant = "" if raw_variant == "-" else raw_variant
        parsed_platforms = [
            item.strip() for item in raw_platforms.split(",") if item.strip()
        ]
        if not parsed_platforms or any(p not in PLATFORMS for p in parsed_platforms):
            msg = f"router-support-records.md invalid platforms: {raw_platforms!r}"
            raise ValueError(msg)
        key = (service, version, variant)
        if key in seen:
            msg = f"router-support-records.md duplicate identity: {key}"
            raise ValueError(msg)
        seen.add(key)
        records.append(
            {
                "service": service,
                "service_version": version,
                "variant": variant,
                "platforms": sorted(set(parsed_platforms)),
                "status": status,
            },
        )
    return records


def render_router_support_records(
    template_text: str,
    records: list[dict[str, Any]],
) -> str:
    """Render sorted router support records between markers."""
    if (
        template_text.count(ROUTER_SUPPORT_START) != 1
        or template_text.count(ROUTER_SUPPORT_END) != 1
    ):
        msg = "router-support-records.md missing or duplicate markers"
        raise ValueError(msg)
    ordered = _sort_candidates(records)
    table_lines = [
        "| Service | Version | Variant | Platforms | Status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for record in ordered:
        variant = record["variant"] or "-"
        platforms_str = ", ".join(sorted(set(record["platforms"])))
        table_lines.append(
            f"| {record['service']} | {record['service_version']} | {variant} | {platforms_str} | {record['status']} |",
        )
    start_idx = template_text.index(ROUTER_SUPPORT_START) + len(ROUTER_SUPPORT_START)
    end_idx = template_text.index(ROUTER_SUPPORT_END)
    body = "\n" + "\n".join(table_lines) + "\n"
    return template_text[:start_idx] + body + template_text[end_idx:]


def render_supported_routers_doc(
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    existing_text: str | None = None,
) -> str:
    """Render docs/supported-routers.md from router support records and candidates."""
    by_key = {_candidate_key(entry): entry for entry in candidates}
    sections: list[str] = []
    for service in ("vllm-router", "sgl-router", "mindie-motor"):
        service_records = _sort_candidates(
            [record for record in records if record["service"] == service],
        )
        sections.append(f"### {SERVICE_DISPLAY_NAMES[service]}")
        sections.append("")
        if service == "mindie-motor":
            sections.append(
                "| Version | Variant | Engine Pairing | Platforms | Image | Status |",
            )
            sections.append("| --- | --- | --- | --- | --- | --- |")
            for record in service_records:
                candidate = by_key.get(_candidate_key(record), {})
                motor = (candidate.get("role_image") or {}).get("motor") or {}
                pairing = (
                    f"`{motor['engine']}` `{motor['engine_version']}` ({motor['chip']}, {motor['os']}, py{motor['python']})"
                    if motor
                    else "-"
                )
                image = candidate.get("docker_image") or "-"
                platforms_str = ", ".join(sorted(set(record["platforms"])))
                sections.append(
                    f"| `{record['service_version']}` | `{record['variant']}` | {pairing} | {platforms_str} | `{image}` | {record['status']} |",
                )
        else:
            sections.append("| Version | Platforms | Image | Status |")
            sections.append("| --- | --- | --- | --- |")
            for record in service_records:
                candidate = by_key.get(_candidate_key(record), {})
                image = candidate.get("docker_image") or (
                    f"{MIRROR_REPOSITORIES[service]}:v{record['service_version']}"
                )
                platforms_str = ", ".join(sorted(set(record["platforms"])))
                sections.append(
                    f"| `{record['service_version']}` | {platforms_str} | `{image}` | {record['status']} |",
                )
        sections.append("")

    rendered_block = "\n" + "\n".join(sections).rstrip() + "\n"
    if (
        existing_text
        and existing_text.count(SUPPORTED_ROUTERS_START) == 1
        and existing_text.count(SUPPORTED_ROUTERS_END) == 1
    ):
        start_idx = existing_text.index(SUPPORTED_ROUTERS_START) + len(
            SUPPORTED_ROUTERS_START,
        )
        end_idx = existing_text.index(SUPPORTED_ROUTERS_END)
        return existing_text[:start_idx] + rendered_block + existing_text[end_idx:]

    return (
        "# Supported routers\n\n"
        "Standalone CPU router and MindIE-Motor images are cataloged separately from "
        "accelerated inference runners in `gpustack_runner/router.py.json`.\n"
        "See [Router support records](router-support-records.md) for the machine-managed "
        "lifecycle state (`prepared` -> `published`) and "
        "[Release automation](release-automation.md#standalone-router-images) for how "
        "discovery and mirror promotion work.\n\n"
        f"{SUPPORTED_ROUTERS_START}"
        f"{rendered_block}"
        f"{SUPPORTED_ROUTERS_END}\n"
    )


def _extract_prepared_entries(
    receipts: list[dict[str, Any]],
    source: str | None = None,
) -> list[dict[str, Any]]:
    """Convert verification receipts or Motor discovery receipts into candidate records."""
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _upsert(
        *,
        service: str,
        service_version: str,
        variant: str,
        upstream_image: str,
        docker_image: str,
        platform: str,
        manifest_digest: str,
        index_digest: str | None,
        role_image: dict[str, Any],
    ) -> None:
        key = (service, service_version, variant)
        entry = grouped.get(key)
        if entry is None:
            entry = {
                "service": service,
                "service_version": service_version,
                "variant": variant,
                "upstream_image": upstream_image,
                "docker_image": docker_image,
                "platforms": {},
                "role_image": role_image,
            }
            if index_digest is not None:
                entry["image_index_digest"] = index_digest
            grouped[key] = entry
        elif index_digest is not None:
            existing_index = entry.get("image_index_digest")
            if existing_index and existing_index != index_digest:
                msg = (
                    f"Conflicting index digests for {key}: "
                    f"{existing_index} vs {index_digest}"
                )
                raise ValueError(msg)
            entry["image_index_digest"] = index_digest
        existing_manifest = entry["platforms"].get(platform)
        if existing_manifest and existing_manifest != manifest_digest:
            msg = (
                f"Conflicting manifest digests for {key} ({platform}): "
                f"{existing_manifest} vs {manifest_digest}"
            )
            raise ValueError(msg)
        entry["platforms"][platform] = manifest_digest

    for receipt in receipts:
        if "verified" in receipt:
            for row in receipt["verified"]:
                service = str(row["service"])
                if source and service != source:
                    continue
                normalized = _validate_router_row(service, row)
                _upsert(
                    service=service,
                    service_version=normalized["service_version"],
                    variant=normalized["variant"],
                    upstream_image=_upstream_image(service, normalized["docker_image"]),
                    docker_image=normalized["docker_image"],
                    platform=normalized["platform"],
                    manifest_digest=normalized["image_manifest_digest"],
                    index_digest=normalized.get("image_index_digest"),
                    role_image=normalized["role_image"],
                )
        elif "candidates" in receipt:
            for candidate in receipt["candidates"]:
                image = str(candidate["image"])
                matched_source = next(
                    (
                        name
                        for name, repo in SOURCES.items()
                        if image.startswith(f"{repo}:")
                    ),
                    None,
                )
                if matched_source is None:
                    msg = f"Unknown upstream image repository in candidate: {image}"
                    raise ValueError(msg)
                if source and matched_source != source:
                    continue
                if matched_source != "mindie-motor":
                    msg = (
                        f"Unverified candidate for {matched_source} cannot be prepared "
                        "without native CLI verification"
                    )
                    raise ValueError(msg)
                release = str(candidate["release"])
                tag = image[len(f"{SOURCES[matched_source]}:") :]
                prefix = f"{release}-"
                if not tag.startswith(prefix) or not tag[len(prefix) :]:
                    msg = f"Invalid mindie-motor tag {tag!r} for release {release!r}"
                    raise ValueError(msg)
                variant = tag[len(prefix) :]
                platform = str(candidate["platform"])
                if platform not in PLATFORMS:
                    msg = f"Unsupported platform {platform!r} in candidate {image}"
                    raise ValueError(msg)
                manifest_digest = image_digest(
                    candidate.get("manifest_digest"),
                    image,
                )
                index_digest = (
                    image_digest(candidate["index_digest"], image)
                    if candidate.get("index_digest")
                    else None
                )
                role_image = default_motor_role_image(
                    release,
                    candidate["motor"]
                    if isinstance(candidate.get("motor"), dict)
                    else None,
                )
                _upsert(
                    service=matched_source,
                    service_version=release,
                    variant=variant,
                    upstream_image=image,
                    docker_image=_mirrored_image(matched_source, image),
                    platform=platform,
                    manifest_digest=manifest_digest,
                    index_digest=index_digest,
                    role_image=role_image,
                )
    return _sort_candidates(list(grouped.values()))


def prepare_candidates(
    *,
    candidates_path: Path,
    support_records_path: Path,
    supported_doc_path: Path,
    catalog_path: Path,
    receipts: list[dict[str, Any]],
    source: str | None = None,
) -> dict[str, Any]:
    """
    Stage 1: merge verified candidates into router-candidates.json and prepared records.

    Never modifies gpustack_runner/router.py.json or marks new entries as published.
    """
    incoming = _extract_prepared_entries(receipts, source=source)
    existing_candidates = load_candidates(candidates_path)
    candidates_by_key = {_candidate_key(entry): entry for entry in existing_candidates}
    catalog_rows = (
        json.loads(catalog_path.read_text(encoding="utf-8"))
        if catalog_path.exists()
        else []
    )
    published_coords = {_coordinate(row): row for row in catalog_rows}

    support_text = support_records_path.read_text(encoding="utf-8")
    records = parse_router_support_records(support_text)
    records_by_key = {_candidate_key(record): record for record in records}

    prepared_keys: list[str] = []
    for entry in incoming:
        key = _candidate_key(entry)
        existing = candidates_by_key.get(key)
        if existing is None:
            filtered_platforms: dict[str, str] = {}
            for plat, digest in entry["platforms"].items():
                published_row = published_coords.get((*key, plat))
                if (
                    published_row is not None
                    and published_row.get("image_manifest_digest") != digest
                ):
                    sys.stderr.write(
                        f"Skipping re-pushed published coordinate {key} ({plat}): "
                        f"published digest {published_row.get('image_manifest_digest')} "
                        f"!= incoming digest {digest}\n",
                    )
                    continue
                filtered_platforms[plat] = digest
            if not filtered_platforms:
                continue
            candidates_by_key[key] = {
                **entry,
                "platforms": dict(sorted(filtered_platforms.items())),
            }
            changed_candidate = True
        else:
            changed_candidate = False
            digest_changed = False
            for plat, digest in entry["platforms"].items():
                published_row = published_coords.get((*key, plat))
                if (
                    published_row is not None
                    and published_row.get("image_manifest_digest") != digest
                ):
                    sys.stderr.write(
                        f"Skipping re-pushed published coordinate {key} ({plat}): "
                        f"published digest {published_row.get('image_manifest_digest')} "
                        f"!= incoming digest {digest}\n",
                    )
                    continue
                prev_digest = existing["platforms"].get(plat)
                if prev_digest != digest:
                    # A changed or newly added platform invalidates programs
                    # verified against the previous platform set.
                    digest_changed = True
                    existing["platforms"][plat] = digest
                    changed_candidate = True
            if (
                entry.get("image_index_digest")
                and existing.get("image_index_digest") != entry["image_index_digest"]
            ):
                if any(
                    (*key, plat) in published_coords for plat in existing["platforms"]
                ):
                    # Keep existing published index digest intact.
                    pass
                else:
                    if existing.get("image_index_digest") is not None:
                        digest_changed = True
                    existing["image_index_digest"] = entry["image_index_digest"]
                    changed_candidate = True
            existing_role = existing.setdefault("role_image", {})
            if digest_changed and "programs" in existing_role:
                existing_role.pop("programs", None)
                sys.stderr.write(
                    f"Cleared role_image.programs for {key} after upstream digest change; "
                    "fresh verification is required before promotion.\n",
                )
                changed_candidate = True
            # Preserve curated programs on existing entries when digests are unchanged
            # (especially MindIE-Motor).
            for role_k, role_v in (entry.get("role_image") or {}).items():
                if role_k not in existing_role:
                    existing_role[role_k] = role_v
                    changed_candidate = True
            existing["platforms"] = dict(sorted(existing["platforms"].items()))

        current_platforms = sorted(candidates_by_key[key]["platforms"].keys())
        record = records_by_key.get(key)
        if record is None:
            records_by_key[key] = {
                "service": entry["service"],
                "service_version": entry["service_version"],
                "variant": entry["variant"],
                "platforms": current_platforms,
                "status": "prepared",
            }
            changed_record = True
        else:
            merged_platforms = sorted(set(record["platforms"]) | set(current_platforms))
            unpub = [
                plat
                for plat in merged_platforms
                if (*key, plat) not in published_coords
            ]
            changed_record = merged_platforms != record["platforms"]
            record["platforms"] = merged_platforms
            if unpub and record["status"] == "published":
                record["status"] = "prepared"
                changed_record = True

        if changed_candidate or changed_record:
            label = f"{key[0]}:{key[1]}" + (f" ({key[2]})" if key[2] else "")
            prepared_keys.append(label)

    if prepared_keys:
        final_candidates = _sort_candidates(list(candidates_by_key.values()))
        final_records = _sort_candidates(list(records_by_key.values()))
        save_candidates(candidates_path, final_candidates)
        _atomic_write_text(
            support_records_path,
            render_router_support_records(support_text, final_records),
        )
        existing_supported = (
            supported_doc_path.read_text(encoding="utf-8")
            if supported_doc_path.exists()
            else None
        )
        _atomic_write_text(
            supported_doc_path,
            render_supported_routers_doc(
                final_records,
                final_candidates,
                existing_text=existing_supported,
            ),
        )

    return {"prepared": prepared_keys}


def _parse_registries(value: str) -> tuple[str, ...]:
    return tuple(
        registry for item in value.split(",") if (registry := item.strip().rstrip("/"))
    )


def _registry_digest_match(
    crane: Crane,
    reference: str,
    *,
    expected_index_digest: str | None,
    expected_platforms: dict[str, str],
) -> tuple[bool, bool, bool]:
    """
    Verify a mirrored registry tag matches the verified index or platform digests.

    Returns ``(matched, exact_index, conflict)``. ``exact_index`` is True only
    when ``expected_index_digest`` was supplied and the mirror serves that exact
    manifest list digest (rather than a repacked index with matching children).
    ``conflict`` is True only when the tag resolved and its content provably
    differs, which a non-overwriting mirror sync cannot repair. Lookup errors
    stay pending because they may be transient.
    """
    try:
        actual_digest = image_digest(crane("digest", reference).strip(), reference)
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        ValueError,
    ) as error:
        sys.stderr.write(f"Mirror image check failed for {reference}: {error}\n")
        return False, False, False

    if expected_index_digest and actual_digest == expected_index_digest:
        return True, True, False
    if (
        not expected_index_digest
        and len(expected_platforms) == 1
        and actual_digest == next(iter(expected_platforms.values()))
    ):
        return True, False, False

    # Fall back to inspecting child platform manifests by immutable digest in case
    # a mirror registry stripped attestations or repacked the manifest list.
    repo = reference.rsplit(":", 1)[0]
    try:
        _, actual_platforms = platforms(crane, f"{repo}@{actual_digest}", actual_digest)
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        TypeError,
        ValueError,
        KeyError,
    ) as error:
        sys.stderr.write(
            f"Mirror digest mismatch for {reference} "
            f"(got {actual_digest}, expected index {expected_index_digest or 'none'}; "
            f"manifest inspection failed: {error})\n",
        )
        return False, False, False

    if expected_platforms and all(
        actual_platforms.get(plat) == digest
        for plat, digest in expected_platforms.items()
    ):
        return True, False, False

    sys.stderr.write(
        f"Mirror digest mismatch for {reference}: "
        f"got {actual_digest} with platforms {actual_platforms}, "
        f"expected index={expected_index_digest} platforms={expected_platforms}\n",
    )
    return False, False, True


def _registry_matches_digests(
    crane: Crane,
    reference: str,
    *,
    expected_index_digest: str | None,
    expected_platforms: dict[str, str],
) -> bool:
    """Verify a mirrored registry tag matches the verified index or platform digests."""
    matched, _, _ = _registry_digest_match(
        crane,
        reference,
        expected_index_digest=expected_index_digest,
        expected_platforms=expected_platforms,
    )
    return matched


def _pinned_upstream_reference(
    upstream_image: str,
    *,
    index_digest: str | None,
    platform_digests: dict[str, str],
) -> str:
    if index_digest:
        return f"{upstream_image}@{index_digest}"
    if len(platform_digests) == 1:
        return f"{upstream_image}@{next(iter(platform_digests.values()))}"
    msg = f"Cannot pin multi-platform image {upstream_image} without image_index_digest"
    raise ValueError(msg)


def _has_verified_programs(candidate: dict[str, Any]) -> bool:
    role_image = candidate.get("role_image")
    return (
        isinstance(role_image, dict)
        and isinstance(role_image.get("programs"), list)
        and bool(role_image["programs"])
    )


def _missing_required_platforms(
    record: dict[str, Any],
    candidate: dict[str, Any],
) -> list[str]:
    verified = set(record["platforms"]) & set(candidate.get("platforms") or {})
    return sorted(REQUIRED_PLATFORMS.get(record["service"], frozenset()) - verified)


def _selected_prepared_candidates(
    candidates: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    source: str | None = None,
    include_motor: bool = True,
    incomplete: list[str] | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    by_key = {_candidate_key(entry): entry for entry in candidates}
    selected: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for record in _sort_candidates(records):
        if record["status"] != "prepared":
            continue
        service = record["service"]
        if source is not None and service != source:
            continue
        if source is None and service == "mindie-motor" and not include_motor:
            continue
        candidate = by_key.get(_candidate_key(record))
        if candidate is None:
            msg = f"Prepared record {_candidate_key(record)} missing from router-candidates.json"
            raise ValueError(msg)
        if not _has_verified_programs(candidate):
            sys.stderr.write(
                f"Skipping {_candidate_key(record)}: role_image.programs not yet verified.\n",
            )
            continue
        if missing := _missing_required_platforms(record, candidate):
            # Neither mirror nor publish a partial release.
            sys.stderr.write(
                f"Waiting for {_candidate_key(record)}: "
                f"unverified platforms {', '.join(missing)}.\n",
            )
            if incomplete is not None:
                key = _candidate_key(record)
                incomplete.append(f"{key[0]}:{key[1]} ({', '.join(missing)})")
            continue
        selected.append((record, candidate))
    return selected


def missing_candidate_mirrors(
    crane: Crane,
    candidates: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    source: str | None = None,
    include_motor: bool = True,
    registries: tuple[str, ...] = DEFAULT_MIRROR_REGISTRIES,
) -> list[str]:
    """Return sorted upstream:tag@digest references for prepared candidates missing or mismatched on mirror registries."""
    missing: set[str] = set()
    for record, candidate in _selected_prepared_candidates(
        candidates,
        records,
        source=source,
        include_motor=include_motor,
    ):
        docker_image = candidate["docker_image"]
        expected_platforms = {
            plat: candidate["platforms"][plat]
            for plat in record["platforms"]
            if plat in candidate.get("platforms", {})
        }
        if len(expected_platforms) != len(record["platforms"]):
            continue
        expected_index = candidate.get("image_index_digest")
        for registry in registries:
            reference = f"{registry}/{docker_image}"
            if not _registry_matches_digests(
                crane,
                reference,
                expected_index_digest=expected_index,
                expected_platforms=expected_platforms,
            ):
                missing.add(
                    _pinned_upstream_reference(
                        candidate["upstream_image"],
                        index_digest=expected_index,
                        platform_digests=expected_platforms,
                    ),
                )
                break
    return sorted(missing)


def promote_candidates(
    crane: Crane,
    *,
    catalog_path: Path,
    candidates_path: Path,
    support_records_path: Path,
    supported_doc_path: Path,
    source: str | None = None,
    include_motor: bool = True,
    registries: tuple[str, ...] = DEFAULT_MIRROR_REGISTRIES,
) -> dict[str, Any]:
    """Stage 2: verify mirrored digests for prepared candidates and promote to router.py.json."""
    candidates = load_candidates(candidates_path)
    support_text = support_records_path.read_text(encoding="utf-8")
    records = parse_router_support_records(support_text)

    incomplete_platforms: list[str] = []
    selected = _selected_prepared_candidates(
        candidates,
        records,
        source=source,
        include_motor=include_motor,
        incomplete=incomplete_platforms,
    )
    promoted: list[str] = []
    pending_mirrors: set[str] = set()
    mirror_conflicts: set[str] = set()
    rows_to_merge: dict[str, list[dict[str, Any]]] = {}

    for record, candidate in selected:
        service = record["service"]
        declared_platforms = sorted(set(record["platforms"]))
        candidate_platforms = candidate.get("platforms") or {}
        if any(plat not in candidate_platforms for plat in declared_platforms):
            sys.stderr.write(
                f"Cannot promote {_candidate_key(record)}: incomplete platform digests.\n",
            )
            continue
        expected_platforms = {
            plat: candidate_platforms[plat] for plat in declared_platforms
        }
        expected_index = candidate.get("image_index_digest")
        docker_image = candidate["docker_image"]

        all_mirrored = True
        all_exact_index = bool(expected_index)
        for registry in registries:
            reference = f"{registry}/{docker_image}"
            matched, exact_index, conflict = _registry_digest_match(
                crane,
                reference,
                expected_index_digest=expected_index,
                expected_platforms=expected_platforms,
            )
            if not matched:
                all_mirrored = False
                pending_mirrors.add(
                    _pinned_upstream_reference(
                        candidate["upstream_image"],
                        index_digest=expected_index,
                        platform_digests=expected_platforms,
                    ),
                )
                if conflict:
                    # Mirror sync never overwrites a differing tag, so retrying
                    # cannot converge; a maintainer has to resolve the tag.
                    mirror_conflicts.add(reference)
                break
            all_exact_index = all_exact_index and exact_index

        if not all_mirrored:
            continue

        if expected_index and not all_exact_index:
            sys.stderr.write(
                f"Mirror index repacked for {docker_image}; omitting image_index_digest "
                "from promoted catalog entry while keeping per-platform image_manifest_digest.\n",
            )

        for plat in declared_platforms:
            row: dict[str, Any] = {
                "service": service,
                "service_version": record["service_version"],
                "variant": record["variant"],
                "platform": plat,
                "docker_image": docker_image,
                "image_manifest_digest": expected_platforms[plat],
                "deprecated": bool(candidate.get("deprecated", False)),
                "role_image": candidate["role_image"],
            }
            if expected_index and all_exact_index:
                row["image_index_digest"] = expected_index
            rows_to_merge.setdefault(service, []).append(row)

        record["status"] = "published"
        key = _candidate_key(record)
        promoted.append(f"{key[0]}:{key[1]}" + (f" ({key[2]})" if key[2] else ""))

    if promoted:
        for svc, svc_rows in rows_to_merge.items():
            merge_catalog(catalog_path, svc, svc_rows)
        _atomic_write_text(
            support_records_path,
            render_router_support_records(support_text, records),
        )
        existing_supported = (
            supported_doc_path.read_text(encoding="utf-8")
            if supported_doc_path.exists()
            else None
        )
        _atomic_write_text(
            supported_doc_path,
            render_supported_routers_doc(
                records,
                candidates,
                existing_text=existing_supported,
            ),
        )

    return {
        "promoted": promoted,
        "pending_mirrors": sorted(pending_mirrors),
        "mirror_conflicts": sorted(mirror_conflicts),
        "incomplete_platforms": incomplete_platforms,
    }


def verify_mirrored_catalog(
    crane: Crane,
    catalog: list[dict[str, Any]],
    *,
    registries: tuple[str, ...] = DEFAULT_MIRROR_REGISTRIES,
) -> list[str]:
    """Read-only verification that all router.py.json mirrored images match verified digests."""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in catalog:
        service = row.get("service")
        docker_image = row.get("docker_image")
        platform = row.get("platform")
        if (
            not isinstance(service, str)
            or service not in MIRROR_REPOSITORIES
            or not isinstance(docker_image, str)
            or not isinstance(platform, str)
        ):
            continue
        prefix = f"{MIRROR_REPOSITORIES[service]}:"
        if not docker_image.startswith(prefix) or not docker_image[len(prefix) :]:
            continue
        manifest_digest = row.get("image_manifest_digest")
        if (
            not isinstance(manifest_digest, str)
            or DIGEST.fullmatch(manifest_digest) is None
        ):
            msg = f"Catalog entry {docker_image} ({platform}) missing valid image_manifest_digest"
            raise ValueError(msg)
        entry = grouped.setdefault(
            (service, docker_image),
            {
                "index_digest": row.get("image_index_digest"),
                "platforms": {},
            },
        )
        entry["platforms"][platform] = manifest_digest

    failures: list[str] = []
    for (_, docker_image), info in sorted(grouped.items()):
        for registry in registries:
            reference = f"{registry}/{docker_image}"
            if not _registry_matches_digests(
                crane,
                reference,
                expected_index_digest=info["index_digest"],
                expected_platforms=info["platforms"],
            ):
                failures.append(reference)
    return failures


def _known_router_rows(
    catalog_path: Path,
    candidates_path: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if catalog_path.exists():
        rows.extend(json.loads(catalog_path.read_text(encoding="utf-8")))
    for candidate in load_candidates(candidates_path):
        for platform, digest in (candidate.get("platforms") or {}).items():
            rows.append(
                {
                    "service": candidate["service"],
                    "service_version": candidate["service_version"],
                    "variant": candidate.get("variant", ""),
                    "platform": platform,
                    "docker_image": candidate["docker_image"],
                    "image_manifest_digest": digest,
                },
            )
    return rows


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.verify and args.source not in ROUTER_FLAGS:
        parser.error(
            "a standalone Router source is required to verify images",
        )
    if args.verify and args.platform is None:
        parser.error("--platform is required to verify Router images")
    if args.version:
        if args.verify:
            if re.fullmatch(STABLE_VERSION, args.version) is None:
                parser.error("--version must be a stable release")
        elif re.fullmatch(VERSION, args.version) is None:
            parser.error("--version must be a valid release version")
    if args.min_version:
        if args.verify:
            if re.fullmatch(STABLE_VERSION, args.min_version) is None:
                parser.error("--min-version must be a stable release")
        elif re.fullmatch(VERSION, args.min_version) is None:
            parser.error("--min-version must be a valid release version")
    if args.require_native and (
        host_platform.system() != "Linux"
        or args.platform != f"linux/{ARCHITECTURES.get(host_platform.machine())}"
    ):
        parser.error("--require-native needs a Linux host matching --platform")
    needs_registries = (
        args.missing_mirror_sources
        or args.promote_candidates
        or args.verify_mirrored_catalog
    )
    if needs_registries and not _parse_registries(args.registries):
        parser.error("--registries must specify at least one registry")


def _run(args: argparse.Namespace) -> dict | str:
    catalog = args.catalog or (args.workspace / "gpustack_runner" / "router.py.json")
    candidates_path = args.candidates or (
        args.workspace / "pack" / "router-candidates.json"
    )
    support_records_path = args.support_records or (
        args.workspace / "docs" / "router-support-records.md"
    )
    supported_doc_path = args.supported_doc or (
        args.workspace / "docs" / "supported-routers.md"
    )

    if args.prepare_candidates is not None:
        receipts = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in args.prepare_candidates
        ]
        return prepare_candidates(
            candidates_path=candidates_path,
            support_records_path=support_records_path,
            supported_doc_path=supported_doc_path,
            catalog_path=catalog,
            receipts=receipts,
            source=args.source,
        )

    crane = shutil.which("crane")
    if crane is None:
        msg = "crane is required to inspect container images"
        raise ValueError(msg)
    registry = partial(run_crane, crane)
    registries = _parse_registries(args.registries)

    if args.verify_mirrored_catalog:
        failures = verify_mirrored_catalog(
            registry,
            json.loads(catalog.read_text(encoding="utf-8")),
            registries=registries,
        )
        if failures:
            msg = f"Mirrored router catalog verification failed for: {', '.join(failures)}"
            raise ValueError(msg)
        return {"verified": True}

    if args.missing_mirror_sources:
        candidates = load_candidates(candidates_path)
        records = parse_router_support_records(
            support_records_path.read_text(encoding="utf-8"),
        )
        return ",".join(
            missing_candidate_mirrors(
                registry,
                candidates,
                records,
                source=args.source,
                include_motor=args.include_motor,
                registries=registries,
            ),
        )

    if args.promote_candidates:
        return promote_candidates(
            registry,
            catalog_path=catalog,
            candidates_path=candidates_path,
            support_records_path=support_records_path,
            supported_doc_path=supported_doc_path,
            source=args.source,
            include_motor=args.include_motor,
            registries=registries,
        )

    if args.verify:
        docker = shutil.which("docker")
        if docker is None:
            msg = "docker is required to verify Router images"
            raise ValueError(msg)
        return find_verified_routers(
            registry,
            _known_router_rows(catalog, candidates_path),
            source=args.source,
            platform=args.platform,
            verify=partial(verify_router, docker, args.source),
            exact_version=args.version,
            min_version=args.min_version or None,
        )

    return discover(
        registry,
        source=args.source,
        platform=args.platform,
        version=args.version,
        min_version=args.min_version or None,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument("--platform", choices=sorted(PLATFORMS))
    parser.add_argument("--version", help="Filter or verify this specific release.")
    parser.add_argument(
        "--min-version",
        help="Minimum release version floor (inclusive); ignored when --version is set.",
    )
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument(
        "--catalog",
        type=Path,
        help="Path to router.py.json (default: <workspace>/gpustack_runner/router.py.json).",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        help="Path to router-candidates.json (default: <workspace>/pack/router-candidates.json).",
    )
    parser.add_argument(
        "--support-records",
        type=Path,
        help="Path to router-support-records.md (default: <workspace>/docs/router-support-records.md).",
    )
    parser.add_argument(
        "--supported-doc",
        type=Path,
        help="Path to supported-routers.md (default: <workspace>/docs/supported-routers.md).",
    )
    parser.add_argument(
        "--registries",
        default=",".join(DEFAULT_MIRROR_REGISTRIES),
        help="Comma-separated mirror registries to check.",
    )
    parser.add_argument(
        "--include-motor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include MindIE-Motor prepared candidates during mirror check or promotion (default: true).",
    )
    parser.add_argument("--require-native", action="store_true")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument(
        "--verify",
        action="store_true",
        help="Emit a native verification receipt without editing the catalog.",
    )
    operation.add_argument(
        "--prepare-candidates",
        nargs="+",
        type=Path,
        help="Stage 1: merge receipts into router-candidates.json and prepared support records.",
    )
    operation.add_argument(
        "--promote-candidates",
        action="store_true",
        help="Stage 2: verify mirror digests and promote prepared candidates into router.py.json.",
    )
    operation.add_argument(
        "--missing-mirror-sources",
        action="store_true",
        help="Print comma-separated upstream:tag@digest references for prepared candidates missing or mismatched on mirror registries.",
    )
    operation.add_argument(
        "--verify-mirrored-catalog",
        action="store_true",
        help="Read-only check verifying all router.py.json entries exist on target mirror registries with matching digests.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    try:
        output = _run(args)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        detail = (
            exc.stderr.strip()
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr
            else ""
        )
        suffix = f": {detail}" if detail else ""
        sys.stderr.write(f"Router image discovery failed: {exc}{suffix}\n")
        return 1
    if args.missing_mirror_sources:
        if output:
            sys.stdout.write(f"{output}\n")
        return 0
    json.dump(output, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
