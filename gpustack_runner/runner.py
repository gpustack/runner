from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

from dataclasses_json import dataclass_json
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

_RE_DOCKER_IMAGE = re.compile(
    r"(?:(?P<prefix>[\w\\.\-]+(?:/[\w\\.\-]+)*)/)?runner:(?P<backend>(Host|cann|corex|cuda|dtk|hggc|maca|musa|rocm))(?P<backend_version>[XY\d\\.]+)(?:-(?P<backend_variant>\w+))?-(?P<service>(vllm|voxbox|mindie|sglang))(?P<service_version>[\w\\.]+)(?:-(?P<suffix>\w+))?",
)
"""
Regex for Docker image parsing,
which captures the following named groups:
    - `prefix`: The optional prefix before `runner`, e.g. a registry URL or namespace.
    - `backend`: The backend name, e.g. "cann", "cuda", "rocm", etc.
    - `backend_version`: The backend version, ignored patch version, e.g. "8.2", "12.4", "6.3", etc.
    - `backend_variant`: The optional backend variant, e.g. "910b", etc.
    - `service`: The service name, e.g. "vllm", "voxbox".
    - `service_version`: The service version, e.g. "0.10.0", "0.4.10", etc.
    - `suffix`: The optional suffix after the service version, e.g. "dev", etc.
"""


def set_re_docker_image(pattern: str):
    """
    Set the regex pattern for Docker image parsing.

    Args:
        pattern:
            The regex pattern to set. It should capture the following named groups:
            - `prefix`: The optional prefix before `runner`, e.g. a registry URL or namespace.
            - `backend`: The backend name, e.g. "cann", "cuda",
            - `backend_version`: The backend version, ignored patch version, e.g. "8.2", "12.4", "6.3", etc.
            - `backend_variant`: The optional backend variant, e.g. "910b", etc
            - `service`: The service name, e.g. "vllm", "voxbox".
            - `service_version`: The service version, e.g. "0.10.0
            - `suffix`: The optional suffix after the service version, e.g. "dev", etc.

    Raises:
        ValueError:
            If the provided pattern does not contain all required named groups.

    """
    global _RE_DOCKER_IMAGE

    _RE_DOCKER_IMAGE = re.compile(pattern)

    required_groups = {
        "prefix",
        "backend",
        "backend_version",
        "backend_variant",
        "service",
        "service_version",
        "suffix",
    }
    if not required_groups.issubset(_RE_DOCKER_IMAGE.groupindex.keys()):
        missing = required_groups - _RE_DOCKER_IMAGE.groupindex.keys()
        msg = f"The provided pattern is missing required named groups: {missing}"
        raise ValueError(msg)


def version_sort_key(
    version: str,
) -> tuple[int, Version | list[tuple[int, int | str]]]:
    """
    Build a total-order sort key for a version string.

    Well-formed versions are ordered by :class:`packaging.version.Version`, which
    follows PEP 440 semantics (e.g. ``0.5.10 > 0.5.9`` numerically, and a
    pre-release such as ``0.5.10rc0`` sorts *before* its final release
    ``0.5.10``). Strings that cannot be parsed as a version (e.g. ``"latest"``,
    ``"main"``) fall back to a per-segment ``(type_rank, value)`` tuple and are
    ranked below every well-formed version.

    Wrapping both cases behind a leading discriminator (``1`` for parsed
    versions, ``0`` for the fallback) guarantees the resulting keys are always
    comparable, avoiding
    ``TypeError: '<' not supported between instances of 'str' and 'int'`` that
    a naive ``[int(x) if x.isdigit() else x, ...]`` key raises whenever a
    numeric segment (``0.5.14`` -> ``14``) has to be compared against a mixed
    segment (``0.5.10rc0`` -> ``"10rc0"``) at the same position.

    Args:
        version:
            The version string, e.g. "0.10.0", "0.5.10rc0", "2.1.rc1", "latest".

    Returns:
        A comparable sort key. Larger keys correspond to newer versions, so
        ``sorted(..., reverse=True)`` yields newest-first ordering.

    """
    try:
        return (1, Version(version))
    except InvalidVersion:
        return (
            0,
            [(0, int(x)) if x.isdigit() else (1, x) for x in version.split(".")],
        )


@dataclass_json
@dataclass
class DockerImage:
    prefix: str
    backend: str
    backend_version: str
    backend_variant: str
    service: str
    service_version: str
    suffix: str

    @classmethod
    def from_string(cls, image: str) -> DockerImage | None:
        """
        Parse the Docker image string into a DockerImage object.

        The given image string must follow the below regex format:
        `[prefix/]runner:{backend}{backend_version}[-backend_variant]-{service}{service_version}[-suffix]`

        Args:
            image:
                The Docker image string to parse.

        Returns:
            A DockerImage object containing the structured components of the Docker image, or None if the format is invalid.

        """
        match = _RE_DOCKER_IMAGE.fullmatch(image)
        if not match:
            return None
        return cls(**{k: (v or "") for k, v in match.groupdict().items()})

    def __str__(self):
        parts = [
            "",
            "runner:",
            self.backend,
            self.backend_version,
        ]
        if self.prefix:
            parts[0] = f"{self.prefix}/"
        if self.backend_variant:
            parts.append(f"-{self.backend_variant}")
        parts.extend(
            [
                "-",
                self.service,
                self.service_version,
            ],
        )
        if self.suffix:
            parts.append(f"-{self.suffix}")
        return "".join(parts)


def _remove_none_from_dict(d: list[tuple[str, Any]]) -> dict:
    """
    Removes keys with None values from the dictionary.
    """
    return {k: v for k, v in d if v is not None}


@dataclass_json
@dataclass
class Runner:
    backend: str
    """
    The backend name, e.g. "cann", "cuda", "rocm", etc.
    """
    backend_version: str
    """
    The backend version, ignored patch version, e.g. "8.2", "12.4", "6.4", etc.
    """
    original_backend_version: str
    """
    The original backend version, e.g. "8.2.rc1", "12.4.1", "6.4.2", etc.
    """
    backend_variant: str
    """
    The backend variant, e.g. "910b", etc.
    """
    service: str
    """
    The service name, e.g. "vllm", "voxbox", etc.
    """
    service_version: str
    """
    The service version, e.g. "0.10.0", "0.4.10", etc.
    """
    platform: str
    """
    The platform, e.g. "linux/amd64", "linux/arm64", etc.
    """
    docker_image: str
    """
    The Docker image name.
    """
    deprecated: bool = False
    """
    Deprecated runner or not.
    """
    dependencies: dict[str, str] | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """
    The versions of whitelisted packages installed in the image, probed at build
    time rather than declared in the Dockerfile. Keyed by the dependency names of
    `pack/dependencies.json` and sorted; a name covering several accelerator
    variants is already resolved to the one that applies. An absent key means the
    mapping recorded nothing for that name: the package is absent, or installed
    under a name the mapping does not cover. The field being ``None`` means the
    image was never probed.

    Do not mutate in place: `list_runners` is ``@lru_cache``-decorated and hands
    out the same ``Runner`` instances on every call, so an edit corrupts the
    process-wide cache for every future caller.
    """
    image_manifest_digest: str | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """The verified manifest digest for this platform."""
    image_index_digest: str | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """The verified image index digest for the published tag."""
    bundles: list[dict[str, Any]] | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """Launch metadata for programs observed in the platform image."""


Runners = list[Runner]
"""
```
[
    {
        "backend": "cann",
        "backend_version": "8.2",
        "original_backend_version": "8.2.rc1",
        "backend_variant": "910b",
        "service": "vllm",
        "service_version": "0.10.0",
        "platform": "linux/amd64",
        "docker_image": "gpustack/runner:cann8.2-vllm0.10.0",
        "deprecated": false
    }
]
```
"""


def _resolve_dependency_conditions(
    conditions: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, SpecifierSet], ...]:
    """
    Validates dependency conditions and compiles their version specifiers.

    Compiling up front, rather than per runner entry, keeps an invalid specifier
    an error even when no entry would be evaluated against it.

    Args:
        conditions:
            A tuple of `(dependency name, PEP 440 specifier)` pairs.

    Returns:
        A tuple of `(dependency name, specifier set)` pairs.

    Raises:
        ValueError:
            If a pair is not a 2-item `(dependency name, specifier)` sequence,
            or if a specifier is invalid.

    """
    resolved: list[tuple[str, SpecifierSet]] = []
    for condition in conditions:
        if not isinstance(condition, (tuple, list)) or len(condition) != 2:
            errmsg = (
                f"Invalid dependency condition {condition!r}: expected a "
                f"(dependency name, PEP 440 specifier) pair."
            )
            raise ValueError(errmsg)
        name, specifier = condition
        # A missing specifier means "no version constraint", matching how every
        # other `list_runners` filter treats `None`. It is also how to ask
        # whether a package is installed at all, whatever its version.
        if specifier is None:
            specifier = ""
        try:
            # Pre-releases are the norm here (``vllm-ascend 0.20.2rc1``), and the
            # default would drop every image carrying one.
            specifier_set = SpecifierSet(specifier, prereleases=True)
        except InvalidSpecifier as e:
            errmsg = f"Invalid specifier {specifier!r} for dependency {name!r}."
            raise ValueError(errmsg) from e
        resolved.append((name, specifier_set))

    return tuple(resolved)


def _match_dependencies(
    dependencies: dict[str, str] | None,
    resolved_conditions: tuple[tuple[str, SpecifierSet], ...],
    with_unknown_dependencies: bool,
) -> bool:
    """
    Reports whether the probed dependencies of a runner satisfy all conditions.

    Args:
        dependencies:
            The probed dependency map of a runner, or None if the runner
            predates dependency probing.
        resolved_conditions:
            The conditions returned by `_resolve_dependency_conditions`.
        with_unknown_dependencies:
            Whether to keep runners that have never been probed.

    Returns:
        True if the runner satisfies every condition.

    """
    if not resolved_conditions:
        return True

    # An absent map means "never probed"; an empty one means "probed, nothing
    # whitelisted installed". Only the former is treated leniently, so this must
    # check None rather than emptiness.
    if dependencies is None:
        return with_unknown_dependencies

    for name, specifier_set in resolved_conditions:
        version = dependencies.get(name)
        if version is None:
            return False
        # An empty specifier only asks whether the package is installed, which
        # is already answered. Short-circuit before parsing, so a version string
        # that is not PEP 440 does not turn an existence check into a miss.
        if not specifier_set:
            continue
        try:
            matched = specifier_set.contains(version)
        except InvalidVersion:
            # A recorded version that cannot be parsed can never be shown to
            # satisfy a range, so it is a miss rather than a crash of the whole
            # query. `version_sort_key` makes the same call for the same reason.
            matched = False
        if not matched:
            return False

    return True


def convert_runners_to_dict(runners: Runners) -> list[dict]:
    """
    Converts a list of Runner objects to a list of dictionaries.

    Args:
        runners:
            A list of Runner objects.

    Returns:
         A list of dictionaries created from the input Runner objects.

    """
    return [asdict(r, dict_factory=_remove_none_from_dict) for r in runners]


@lru_cache
def list_runners(**kwargs) -> Runners | list[dict]:
    """
    Returns runner list that match the specified criteria.

    Args:
        kwargs (dict[str, Any]):
            The criteria to filter runners, possible keys are:

            - `data_path`: The path to the JSON data file. If not provided, uses the default data file.
            - `todict`: If True, returns a list of dictionaries instead of Runner objects.
            - `with_deprecated`: Whether to include deprecated runners, default is True.
            - `dependencies`: A tuple of `(dependency name, PEP 440 specifier)` pairs,
              e.g. `(("lmcache", ">=0.4.6"),)`, ANDed. Must be a tuple, not a list: it is
              hashed by `@lru_cache`. Names are the keys of a runner's `dependencies` map;
              an unknown one matches nothing rather than raising. An empty specifier asks
              only whether the package is installed. See the Dependency metadata guide,
              `docs/dependency-metadata.md`. Default is None.
            - `with_unknown_dependencies`: Whether to keep runners that were never
              dependency-probed, default is True. A no-op without `dependencies`.
            - `backend`: The backend name, default is None.
            - `backend_version`: The backend version, default is None.
            - `backend_version_prefix`: The prefix of the backend version, default is None.
            - `backend_variant`: The backend variant, default is None.
            - `service`: The service name, default is None.
            - `service_version`: The service version, default is None.
            - `service_version_prefix`: The prefix of the service version, default is None.
            - `platform`: The platform, default is None.

    Returns:
         A list of matching runner.

    """
    data_path = resources.files(__package__).joinpath(f"{Path(__file__).name}.json")
    if "data_path" in kwargs:
        _data_path: str | Path | None = kwargs.pop("data_path")
        if _data_path:
            data_path = Path(_data_path) if isinstance(_data_path, str) else _data_path
    with data_path.open("r", encoding="utf-8") as f:
        json_list = json.load(f)
        runners = [Runner.from_dict(item) for item in json_list]

    todict = kwargs.pop("todict", False)
    if not kwargs:
        return convert_runners_to_dict(runners) if todict else runners

    with_deprecated = kwargs.pop("with_deprecated", True)
    if with_deprecated is None:
        with_deprecated = True

    with_unknown_dependencies = kwargs.pop("with_unknown_dependencies", True)
    if with_unknown_dependencies is None:
        with_unknown_dependencies = True

    resolved_dependencies = _resolve_dependency_conditions(
        kwargs.pop("dependencies", None) or (),
    )

    allowed_keys = {
        "backend",
        "backend_version",
        "backend_version_prefix",
        "backend_variant",
        "service",
        "service_version",
        "service_version_prefix",
        "platform",
    }
    given_keys = set(kwargs.keys())
    if not given_keys.issubset(allowed_keys):
        errmsg = f"Invalid keys in kwargs: {given_keys - allowed_keys}."
        raise ValueError(errmsg)

    results: Runners = []
    for item in runners:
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
            if not _match_dependencies(
                item.dependencies,
                resolved_dependencies,
                with_unknown_dependencies,
            ):
                continue
            results.append(item)

    return convert_runners_to_dict(results) if todict else results


@dataclass_json
@dataclass
class ServicePlatformedRunner:
    platform: str
    """
    The platform, e.g. "linux/amd64", "linux/arm64", etc.
    """
    docker_image: str
    """
    The Docker image name.
    """

    dependencies: dict[str, str] | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """
    The measured package versions for this platform's image, or None if unknown.
    """
    image_manifest_digest: str | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """
    The verified manifest digest for this platform, or None if unknown.
    """
    image_index_digest: str | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """
    The verified image index digest for the published tag, or None if unknown.
    """
    bundles: list[dict[str, Any]] | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """
    Launch metadata for programs observed in the platform image, or None if unknown.
    """


@dataclass_json
@dataclass
class ServiceVersionedRunner:
    version: str
    """
    The service version, e.g. "0.10.0", "0.4.10", etc.
    """
    deprecated: bool | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """
    Deprecated runner or not.
    Valued only in `list_backend_runners` context.
    """
    platforms: list[ServicePlatformedRunner] | None = None
    """
    A list of ServicePlatformedRunner objects, each containing platform and docker_image.
    """
    backends: list[BackendRunner] | None = None
    """
    A list of BackendRunner objects, each containing backend and versions.
    """


@dataclass_json
@dataclass
class ServiceRunner:
    service: str
    """
    The service name, e.g. "vllm", "voxbox", etc.
    """
    versions: list[ServiceVersionedRunner]
    """
    A list of ServiceVersionedRunner objects, each containing version and platforms.
    """


@dataclass_json
@dataclass
class BackendVariantRunner:
    variant: str
    """
    The backend variant, e.g. "910b", etc.
    """
    services: list[ServiceRunner] | None = None
    """
    A list of ServicedRunner objects, each containing service and versions.
    """
    deprecated: bool | None = field(
        default=None,
        metadata={"dataclasses_json": {"exclude": lambda v: v is None}},
    )
    """
    Deprecated runner or not.
    Valued only in `list_service_runners` context.
    """
    platforms: list[ServicePlatformedRunner] | None = None
    """
    A list of ServicePlatformedRunner objects, each containing platform and docker_image.
    """


@dataclass_json
@dataclass
class BackendVersionedRunner:
    version: str
    """
    The backend version, e.g. "8.2", "12.4", "6.4", etc.
    """
    original_version: str
    """
    The original backend version, e.g. "8.2.rc1", "12.4.1", "6.4.2", etc.
    """
    variants: list[BackendVariantRunner]
    """
    A list of BackendVariantRunner objects, each containing variant and services.
    """


@dataclass_json
@dataclass
class BackendRunner:
    backend: str
    """
    The backend name, e.g. "cann", "cuda", "rocm", etc.
    """
    versions: list[BackendVersionedRunner]
    """
    A list of BackendVersionedRunner objects, each containing version and variants.
    """


BackendRunners = list[BackendRunner]
"""
```
[
    {
        "backend": "cann",
        "versions": [
            {
                "version": "8.2",
                "original_version": "8.2.rc1",
                "variants": [
                    {
                        "variant": "910b",
                        "services": [
                            {
                                "service": "vllm",
                                "versions": [
                                    {
                                        "version": "0.10.0",
                                        "deprecated": false,
                                        "platforms": [
                                            {
                                                "platform": "linux/amd64",
                                                "docker_image": "gpustack/runner:cann8.2-vllm0.10.0"
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                ]
            }
        ]
    }
]
```
"""

ServiceRunners = list[ServiceRunner]
"""
```
[
    {
        "service": "vllm",
        "versions": [
            {
                "version": "0.10.0",
                "backends": [
                    {
                        "backend": "cann",
                        "versions": [
                            {
                                "version": "8.2",
                                "original_version": "8.2.rc1",
                                "variants": [
                                    {
                                        "variant": "910b",
                                        "deprecated": false,
                                        "platforms": [
                                            {
                                                "platform": "linux/amd64",
                                                "docker_image": "gpustack/runner:cann8.2-vllm0.10.0"
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                ]
            }
        ]
    }
]
```
"""


def convert_backend_runners_to_dict(
    backend_runners: BackendRunners,
) -> list[dict]:
    """
    Converts a list of BackendRunner objects to a list of dictionaries.

    Args:
        backend_runners:
            A list of BackendRunner objects.

    Returns:
        A list of dictionaries created from the input BackendRunner objects.

    """
    return [asdict(br, dict_factory=_remove_none_from_dict) for br in backend_runners]


def build_backend_runners(
    runners: Runners,
    todict: bool = False,
) -> BackendRunners | list[dict]:
    """
    Builds a structured representation of backend runners from a list of Runner objects.

    Args:
        runners:
            A list of Runner objects.
        todict:
            If True, returns a list of dictionaries instead of BackendRunner objects.

    Returns:
        A list of BackendRunner objects structured by backend, version, variant, service, and platform.

    """
    results: BackendRunners = []

    for runner in runners:
        # Find or create the backend entry
        backend_entry = next(
            (br for br in results if br.backend == runner.backend),
            None,
        )
        if not backend_entry:
            backend_entry = BackendRunner(
                backend=runner.backend,
                versions=[],
            )
            results.append(backend_entry)

        # Find or create the version entry
        version_entry = next(
            (
                bv
                for bv in backend_entry.versions
                if bv.version == runner.backend_version
            ),
            None,
        )
        if not version_entry:
            version_entry = BackendVersionedRunner(
                version=runner.backend_version,
                original_version=runner.original_backend_version,
                variants=[],
            )
            backend_entry.versions.append(version_entry)

        # Find or create the variant entry
        variant_entry = next(
            (
                bv
                for bv in version_entry.variants
                if bv.variant == runner.backend_variant
            ),
            None,
        )
        if not variant_entry:
            variant_entry = BackendVariantRunner(
                variant=runner.backend_variant,
                services=[],
            )
            version_entry.variants.append(variant_entry)

        # Find or create the service entry
        service_entry = next(
            (s for s in variant_entry.services if s.service == runner.service),
            None,
        )
        if not service_entry:
            service_entry = ServiceRunner(
                service=runner.service,
                versions=[],
            )
            variant_entry.services.append(service_entry)

        # Find or create the service version entry
        service_version_entry = next(
            (
                sv
                for sv in service_entry.versions
                if sv.version == runner.service_version
            ),
            None,
        )
        if not service_version_entry:
            service_version_entry = ServiceVersionedRunner(
                version=runner.service_version,
                deprecated=runner.deprecated,
                platforms=[],
            )
            service_entry.versions.append(service_version_entry)

        # Add the platform and docker image
        platformed_runner = ServicePlatformedRunner(
            platform=runner.platform,
            docker_image=runner.docker_image,
            dependencies=runner.dependencies,
            image_manifest_digest=runner.image_manifest_digest,
            image_index_digest=runner.image_index_digest,
            bundles=runner.bundles,
        )
        service_version_entry.platforms.append(platformed_runner)

    # Sort the results for consistent ordering
    results.sort(key=lambda br: br.backend)
    for backend in results:
        backend.versions.sort(
            key=lambda bv: version_sort_key(bv.version),
            reverse=True,
        )
        for version in backend.versions:
            version.variants.sort(key=lambda bv: bv.variant)
            for variant in version.variants:
                variant.services.sort(key=lambda s: s.service)
                for service in variant.services:
                    service.versions.sort(
                        key=lambda sv: version_sort_key(sv.version),
                        reverse=True,
                    )
                    for service_version in service.versions:
                        service_version.platforms.sort(key=lambda p: p.platform)

    return convert_backend_runners_to_dict(results) if todict else results


@lru_cache
def list_backend_runners(**kwargs) -> BackendRunners | list[dict]:
    """
    Returns backend runner list that match the specified criteria.

    Args:
        kwargs (dict[str, Any]):
            The criteria to filter backend runners, possible keys are:

            - `data_path`: The path to the JSON data file. If not provided, uses the default data file.
            - `todict`: If True, returns a list of dictionaries instead of BackendRunner objects.
            - `with_deprecated`: Whether to include deprecated runners, default is True.
            - `dependencies`: A tuple of `(dependency name, PEP 440 specifier)` pairs,
              e.g. `(("lmcache", ">=0.4.6"),)`, ANDed. Must be a tuple, not a list: it is
              hashed by `@lru_cache`. Names are the keys of a runner's `dependencies` map;
              an unknown one matches nothing rather than raising. An empty specifier asks
              only whether the package is installed. See the Dependency metadata guide,
              `docs/dependency-metadata.md`. Default is None.
            - `with_unknown_dependencies`: Whether to keep runners that were never
              dependency-probed, default is True. A no-op without `dependencies`.
            - `backend`: The backend name, default is None.
            - `backend_version`: The backend version, default is None.
            - `backend_version_prefix`: The prefix of the backend version, default is None.
            - `backend_variant`: The backend variant, default is None.
            - `service`: The service name, default is None.
            - `service_version`: The service version, default is None.
            - `service_version_prefix`: The prefix of the service version, default is None.
            - `platform`: The platform, default is None.

    Returns:
         A list of matching backend runner.

    """
    todict = kwargs.pop("todict", False)
    runners = list_runners(**kwargs)
    return build_backend_runners(runners, todict=todict)


def convert_service_runners_to_dict(
    service_runners: ServiceRunners,
) -> list[dict]:
    """
    Converts a list of ServiceRunner objects to a list of dictionaries.

    Args:
        service_runners:
            A list of ServiceRunner objects.

    Returns:
        A list of dictionaries created from the input ServiceRunner objects.

    """
    return [asdict(sr, dict_factory=_remove_none_from_dict) for sr in service_runners]


def build_service_runners(
    runners: Runners,
    todict: bool = False,
) -> ServiceRunners | list[dict]:
    """
    Builds a structured representation of service runners from a list of Runner objects.

    Args:
        runners:
            A list of Runner objects.
        todict:
            If True, returns a list of dictionaries instead of ServiceRunner objects.

    Returns:
        A list of ServiceRunner objects structured by service, version, backend, and platform.

    """
    results: ServiceRunners = []

    for runner in runners:
        # Find or create the service entry
        service_entry = next(
            (s for s in results if s.service == runner.service),
            None,
        )
        if not service_entry:
            service_entry = ServiceRunner(
                service=runner.service,
                versions=[],
            )
            results.append(service_entry)

        # Find or create the service version entry
        service_version_entry = next(
            (
                sv
                for sv in service_entry.versions
                if sv.version == runner.service_version
            ),
            None,
        )
        if not service_version_entry:
            service_version_entry = ServiceVersionedRunner(
                version=runner.service_version,
                backends=[],
            )
            service_entry.versions.append(service_version_entry)

        # Find or create the backend entry
        backend_entry = next(
            (b for b in service_version_entry.backends if b.backend == runner.backend),
            None,
        )
        if not backend_entry:
            backend_entry = BackendRunner(
                backend=runner.backend,
                versions=[],
            )
            service_version_entry.backends.append(backend_entry)

        # Find or create the backend version entry
        backend_version_entry = next(
            (
                bv
                for bv in backend_entry.versions
                if bv.version == runner.backend_version
            ),
            None,
        )
        if not backend_version_entry:
            backend_version_entry = BackendVersionedRunner(
                version=runner.backend_version,
                original_version=runner.original_backend_version,
                variants=[],
            )
            backend_entry.versions.append(backend_version_entry)

        # Find or create the variant entry
        variant_entry = next(
            (
                bv
                for bv in backend_version_entry.variants
                if bv.variant == runner.backend_variant
            ),
            None,
        )
        if not variant_entry:
            variant_entry = BackendVariantRunner(
                variant=runner.backend_variant,
                deprecated=runner.deprecated,
                platforms=[],
            )
            backend_version_entry.variants.append(variant_entry)

        # Add the platform and docker image
        platformed_runner = ServicePlatformedRunner(
            platform=runner.platform,
            docker_image=runner.docker_image,
            dependencies=runner.dependencies,
            image_manifest_digest=runner.image_manifest_digest,
            image_index_digest=runner.image_index_digest,
            bundles=runner.bundles,
        )
        variant_entry.platforms.append(platformed_runner)

    # Sort the results for consistent ordering
    results.sort(key=lambda sr: sr.service)
    for service in results:
        service.versions.sort(
            key=lambda sv: version_sort_key(sv.version),
            reverse=True,
        )
        for service_version in service.versions:
            service_version.backends.sort(key=lambda b: b.backend)
            for backend in service_version.backends:
                backend.versions.sort(
                    key=lambda bv: version_sort_key(bv.version),
                    reverse=True,
                )
                for backend_version in backend.versions:
                    backend_version.variants.sort(key=lambda bv: bv.variant)
                    for variant in backend_version.variants:
                        variant.platforms.sort(key=lambda p: p.platform)

    return convert_service_runners_to_dict(results) if todict else results


@lru_cache
def list_service_runners(**kwargs) -> ServiceRunners | list[dict]:
    """
    Returns service runner list that match the specified criteria.

    Args:
        kwargs (dict[str, Any]):
            The criteria to filter service runners, possible keys are:

            - `data_path`: The path to the JSON data file. If not provided, uses the default data file.
            - `todict`: If True, returns a list of dictionaries instead of ServiceRunner objects.
            - `with_deprecated`: Whether to include deprecated runners, default is True.
            - `dependencies`: A tuple of `(dependency name, PEP 440 specifier)` pairs,
              e.g. `(("lmcache", ">=0.4.6"),)`, ANDed. Must be a tuple, not a list: it is
              hashed by `@lru_cache`. Names are the keys of a runner's `dependencies` map;
              an unknown one matches nothing rather than raising. An empty specifier asks
              only whether the package is installed. See the Dependency metadata guide,
              `docs/dependency-metadata.md`. Default is None.
            - `with_unknown_dependencies`: Whether to keep runners that were never
              dependency-probed, default is True. A no-op without `dependencies`.
            - `backend`: The backend name, default is None.
            - `backend_version`: The backend version, default is None.
            - `backend_version_prefix`: The prefix of the backend version, default is None.
            - `backend_variant`: The backend variant, default is None.
            - `service`: The service name, default is None.
            - `service_version`: The service version, default is None.
            - `service_version_prefix`: The prefix of the service version, default is None.
            - `platform`: The platform, default is None.

    Returns:
         A list of matching service runner.

    """
    todict = kwargs.pop("todict", False)
    runners = list_runners(**kwargs)
    return build_service_runners(runners, todict=todict)
