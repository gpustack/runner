from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

from dataclasses_json import dataclass_json

from .runner import _remove_none_from_dict, version_sort_key


@dataclass_json
@dataclass
class Router:
    service: str
    """
    The router service name, e.g. "vllm-router", "sgl-router", "mindie-motor".
    """
    service_version: str
    """
    The router service version, e.g. "0.1.17", "0.1.0", "3.3.0b1".
    """
    platform: str
    """
    The platform, e.g. "linux/amd64", "linux/arm64".
    """
    docker_image: str
    """
    The Docker image name.
    """
    variant: str = ""
    """
    Optional packaging variant distinguishing multi-variant releases such as MindIE-Motor.
    """
    deprecated: bool = False
    """
    Deprecated router or not.
    """
    image_index_digest: str | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """The verified image index digest for the published tag."""
    image_manifest_digest: str | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """The verified manifest digest for this platform."""
    role_image: dict[str, Any] | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """
    Structured program identity and optional Motor pairing metadata.

    Do not mutate in place: `list_routers` is ``@lru_cache``-decorated and hands
    out the same ``Router`` instances on every call, so an edit corrupts the
    process-wide cache for every future caller.
    """


Routers = list[Router]
"""
```
[
    {
        "service": "vllm-router",
        "service_version": "0.1.17",
        "variant": "",
        "platform": "linux/amd64",
        "docker_image": "gpustack/mirrored-vllm-router:v0.1.17",
        "deprecated": false,
        "role_image": {
            "programs": [
                {
                    "name": "vLLM Router",
                    "version": "0.1.17",
                    "entrypoint": ["/usr/local/bin/vllm-router"]
                }
            ]
        }
    }
]
```
"""


def convert_routers_to_dict(routers: Routers) -> list[dict]:
    """
    Converts a list of Router objects to a list of dictionaries.

    Args:
        routers:
            A list of Router objects.

    Returns:
        A list of dictionaries created from the input Router objects.

    """
    return [asdict(r, dict_factory=_remove_none_from_dict) for r in routers]


@lru_cache
def list_routers(**kwargs) -> Routers | list[dict]:
    """
    Returns standalone router entries that match the specified criteria.

    Args:
        kwargs (dict[str, Any]):
            The criteria to filter routers, possible keys are:

            - `data_path`: The path to the JSON data file. If not provided, uses the default data file.
            - `todict`: If True, returns a list of dictionaries instead of Router objects.
            - `with_deprecated`: Whether to include deprecated routers, default is True.
            - `service`: The router service name, default is None.
            - `service_version`: The router service version, default is None.
            - `service_version_prefix`: The prefix of the router service version, default is None.
            - `variant`: The router packaging variant, default is None.
            - `platform`: The platform, default is None.

    Returns:
        A list of matching routers.

    """
    data_path = resources.files(__package__).joinpath(f"{Path(__file__).name}.json")
    if "data_path" in kwargs:
        _data_path: str | Path | None = kwargs.pop("data_path")
        if _data_path:
            data_path = Path(_data_path) if isinstance(_data_path, str) else _data_path
    with data_path.open("r", encoding="utf-8") as f:
        json_list = json.load(f)
        routers = [Router.from_dict(item) for item in json_list]

    todict = kwargs.pop("todict", False)
    if not kwargs:
        return convert_routers_to_dict(routers) if todict else routers

    with_deprecated = kwargs.pop("with_deprecated", True)
    if with_deprecated is None:
        with_deprecated = True

    allowed_keys = {
        "service",
        "service_version",
        "service_version_prefix",
        "variant",
        "platform",
    }
    given_keys = set(kwargs.keys())
    if not given_keys.issubset(allowed_keys):
        errmsg = f"Invalid keys in kwargs: {given_keys - allowed_keys}."
        raise ValueError(errmsg)

    results: Routers = []
    for item in routers:
        match = True
        for key, expected in kwargs.items():
            if expected is None:
                continue
            if key.endswith("_prefix"):
                actual = getattr(item, key[:-7])
                expected_parts = expected.split(".")
                actual_parts = actual.split(".")
                if len(actual_parts) == len(expected_parts) == 1:
                    if len(actual) < len(expected):
                        expected, actual = actual, expected  # noqa: PLW2901
                elif len(actual_parts) < len(expected_parts):
                    expected, actual = actual, expected  # noqa: PLW2901
                if not actual.startswith(expected):
                    match = False
                    break
            elif getattr(item, key) != expected:
                match = False
                break
        if match:
            if not with_deprecated and item.deprecated:
                continue
            results.append(item)

    return convert_routers_to_dict(results) if todict else results


@dataclass_json
@dataclass
class ServicePlatformedRouter:
    platform: str
    """
    The platform, e.g. "linux/amd64", "linux/arm64".
    """
    docker_image: str
    """
    The Docker image name.
    """
    image_index_digest: str | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """
    The verified image index digest for the published tag, or None if unknown.
    """
    image_manifest_digest: str | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """
    The verified manifest digest for this platform, or None if unknown.
    """
    role_image: dict[str, Any] | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """
    Structured program identity and optional Motor pairing metadata.
    """


@dataclass_json
@dataclass
class ServiceVariantRouter:
    variant: str
    """
    The router packaging variant, e.g. "" or "vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12".
    """
    deprecated: bool = False
    """
    Deprecated router variant or not.
    """
    platforms: list[ServicePlatformedRouter] = field(default_factory=list)
    """
    A list of ServicePlatformedRouter objects.
    """


@dataclass_json
@dataclass
class ServiceVersionedRouter:
    version: str
    """
    The router service version, e.g. "0.1.17".
    """
    variants: list[ServiceVariantRouter] = field(default_factory=list)
    """
    A list of ServiceVariantRouter objects.
    """


@dataclass_json
@dataclass
class ServiceRouter:
    service: str
    """
    The router service name, e.g. "vllm-router", "sgl-router", "mindie-motor".
    """
    versions: list[ServiceVersionedRouter] = field(default_factory=list)
    """
    A list of ServiceVersionedRouter objects.
    """


ServiceRouters = list[ServiceRouter]


def convert_service_routers_to_dict(
    service_routers: ServiceRouters,
) -> list[dict]:
    """
    Converts a list of ServiceRouter objects to a list of dictionaries.
    """
    return [asdict(sr, dict_factory=_remove_none_from_dict) for sr in service_routers]


def build_service_routers(
    routers: Routers,
    todict: bool = False,
) -> ServiceRouters | list[dict]:
    """
    Builds a structured representation of service routers from a list of Router objects.

    Args:
        routers:
            A list of Router objects.
        todict:
            If True, returns a list of dictionaries instead of ServiceRouter objects.

    Returns:
        A list of ServiceRouter objects structured by service, version, variant, and platform.

    """
    results: ServiceRouters = []

    for router in routers:
        service_entry = next(
            (s for s in results if s.service == router.service),
            None,
        )
        if not service_entry:
            service_entry = ServiceRouter(service=router.service, versions=[])
            results.append(service_entry)

        version_entry = next(
            (v for v in service_entry.versions if v.version == router.service_version),
            None,
        )
        if not version_entry:
            version_entry = ServiceVersionedRouter(
                version=router.service_version,
                variants=[],
            )
            service_entry.versions.append(version_entry)

        variant_entry = next(
            (v for v in version_entry.variants if v.variant == router.variant),
            None,
        )
        if not variant_entry:
            variant_entry = ServiceVariantRouter(
                variant=router.variant,
                deprecated=router.deprecated,
                platforms=[],
            )
            version_entry.variants.append(variant_entry)

        variant_entry.platforms.append(
            ServicePlatformedRouter(
                platform=router.platform,
                docker_image=router.docker_image,
                image_index_digest=router.image_index_digest,
                image_manifest_digest=router.image_manifest_digest,
                role_image=router.role_image,
            ),
        )

    results.sort(key=lambda sr: sr.service)
    for service in results:
        service.versions.sort(
            key=lambda sv: version_sort_key(sv.version),
            reverse=True,
        )
        for service_version in service.versions:
            service_version.variants.sort(key=lambda sv: sv.variant)
            for variant in service_version.variants:
                variant.platforms.sort(key=lambda p: p.platform)

    return convert_service_routers_to_dict(results) if todict else results


@lru_cache
def list_service_routers(**kwargs) -> ServiceRouters | list[dict]:
    """
    Returns service router list that match the specified criteria.

    Args:
        kwargs (dict[str, Any]):
            The criteria to filter service routers, accepting the same keys as :func:`list_routers`.

    Returns:
        A list of matching service routers.

    """
    todict = kwargs.pop("todict", False)
    routers = list_routers(**kwargs)
    return build_service_routers(routers, todict=todict)
