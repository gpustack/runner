"""
Collect final-image dependencies and validate their build receipts.

CLI: ``collect --invocation I --build B --mapping M --output R`` or
``validate --invocation I --builds B --mapping M --receipts R... --output V``.
All files are JSON. Invocation fields are workflow_run, source_revision,
matrix_digest and mapping_digest. Digests use content_digest on parsed JSON;
object key order is irrelevant, but list order (including aliases) is preserved.
Build fields are job, attempt, backend, service, image, platform and image_digest.
The caller supplies these records from trusted build output, never from receipts.

Pack uses ``freeze`` to bind the repository, build jobs and manifest jobs.
``record-build`` retains each Package output in builds-<job>/build.json.
``collect-record`` produces dependencies-<job>/receipt.json on the native runner.
``publish`` validates the complete artifact set before creating digest-based manifests.
``catalog`` rechecks the published manifests and folds only validated distributions.
With ``--facts-output`` it also writes the verified per-platform image facts.
Both commands read the frozen context and mapping, not an artifact-derived matrix.

Partial reruns retain the frozen invocation and select the authoritative attempt
for each build. Replace its old receipt before validation; duplicates are rejected.
Successful receipts contain raw distributions. Use fold_dependencies only after
validating the complete set. Explicitly disabled collection has status unknown
and carries no distributions. Failed collection writes a failure receipt and exits 1.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import platform as host_platform
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")

# Default collection budget in seconds: pull the built image, inspect it, run
# the probe. Shared by the collect/collect-record CLI defaults and collect()
# itself so the three cannot drift apart. Registry operations keep their own
# timeout; pack.yml raises this for large backends via --timeout.
COLLECTION_TIMEOUT = 300
PLATFORM_RE = re.compile(r"linux/(amd64|arm64)(/v[1-9][0-9]*)?\Z")
NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
# Pattern stems end with '-' so prefix matching stays component-aligned: a
# stem never matches the bare name and cannot capture dash-breaking lookalikes.
PATTERN_STEM_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*-\Z")
INVOCATION_FIELDS = {
    "workflow_run",
    "source_revision",
    "matrix_digest",
    "mapping_digest",
}
BUILD_FIELDS = {
    "job",
    "attempt",
    "backend",
    "service",
    "image",
    "platform",
    "image_digest",
}
BACKEND_EXCLUDED_DEPENDENCIES: dict[str, frozenset[str]] = {
    "cann": frozenset({"nixl", "nixl-cu12", "nixl-cu13"}),
}

# Compare Python environments, not executable realpaths: virtual environments
# commonly symlink the same binary while exposing different distribution metadata.
SELECT_INTERPRETER = r"""
set -eu
selected=
identity=
check_python() {
    candidate=$1
    if [ ! -x "$candidate" ]; then
        echo "service interpreter unavailable: $candidate" >&2
        exit 1
    fi
    found=$("$candidate" -B -c 'import json,sys,sysconfig; print(json.dumps([sys.prefix,sysconfig.get_path("purelib"),sysconfig.get_path("platlib")]))' </dev/null)
    if [ -n "$identity" ] && [ "$identity" != "$found" ]; then
        echo "ambiguous service Python environments: $selected and $candidate" >&2
        exit 1
    fi
    if [ -z "$selected" ]; then selected=$candidate; identity=$found; fi
}
if [ -n "${VIRTUAL_ENV:-}" ]; then check_python "$VIRTUAL_ENV/bin/python"; fi
if [ -n "$1" ]; then check_python "$1/bin/python"; fi
for name in python python3; do
    candidate=$(command -v "$name" || true)
    if [ -n "$candidate" ]; then check_python "$candidate"; fi
done
if [ -z "$selected" ]; then
    echo "service interpreter unavailable on PATH" >&2
    exit 1
fi
exec "$selected" -B -c "$2"
"""


def content_digest(value: object) -> str:
    serialized = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return "sha256:" + hashlib.sha256(serialized.encode()).hexdigest()


def _alias_anchor(alias: str) -> str | None:
    """A literal records its exact name; a pattern records names under its stem."""
    if alias.endswith("*"):
        stem = alias[:-1]
        return stem if PATTERN_STEM_RE.fullmatch(stem) else None
    return alias if NAME_RE.fullmatch(alias) else None


def validate_mapping(mapping: dict) -> None:
    """Aliases are literals or stems ending in '-' with one trailing star."""
    if not isinstance(mapping, dict) or not mapping:
        message = "dependency mapping must be a nonempty object"
        raise ValueError(message)
    anchors = []
    seen = set()
    for name, aliases in mapping.items():
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            message = "invalid dependency name in mapping"
            raise ValueError(message)
        if not isinstance(aliases, list) or not aliases:
            message = "dependency aliases must be nonempty ordered lists"
            raise ValueError(message)
        for alias in aliases:
            stem = _alias_anchor(alias) if isinstance(alias, str) else None
            if stem is None or alias in seen:
                message = (
                    "dependency mapping has invalid or duplicate distribution aliases"
                )
                raise ValueError(message)
            seen.add(alias)
            anchors.append((name, alias, stem, alias.endswith("*")))
    for name, alias, stem, pattern in anchors:
        for other_name, other_alias, other_stem, other_pattern in anchors:
            if other_name == name:
                continue  # Same-key overlap is resolved by alias order.
            if pattern and other_pattern:
                overlap = other_stem.startswith(stem) or stem.startswith(other_stem)
            elif pattern:
                overlap = other_stem.startswith(stem)
            elif other_pattern:
                overlap = stem.startswith(other_stem)
            else:
                continue  # Distinct literals collide only on equality, rejected above.
            if overlap:
                message = (
                    "dependency mapping aliases overlap across keys: "
                    f"{alias} ({name}) and {other_alias} ({other_name})"
                )
                raise ValueError(message)


def validate_invocation(invocation: dict, mapping: dict) -> None:
    validate_mapping(mapping)
    if not isinstance(invocation, dict) or set(invocation) != INVOCATION_FIELDS:
        message = "invalid invocation fields"
        raise ValueError(message)
    if any(
        not isinstance(value, str) or not value.strip() for value in invocation.values()
    ):
        message = "invocation identities must be nonempty strings"
        raise ValueError(message)
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", invocation["source_revision"]):
        message = "source_revision must be a full commit identity"
        raise ValueError(message)
    if not DIGEST_RE.fullmatch(invocation["matrix_digest"]):
        message = "invalid selected matrix digest"
        raise ValueError(message)
    if invocation["mapping_digest"] != content_digest(mapping):
        message = "dependency mapping digest mismatch"
        raise ValueError(message)


def validate_build(build: dict) -> None:
    if not isinstance(build, dict) or set(build) != BUILD_FIELDS:
        message = "invalid build fields"
        raise ValueError(message)
    if type(build["attempt"]) is not int or build["attempt"] < 1:
        message = "build attempt must be a positive integer"
        raise ValueError(message)
    for field in BUILD_FIELDS - {"attempt"}:
        if not isinstance(build[field], str) or not build[field].strip():
            message = f"invalid build {field}"
            raise ValueError(message)
    if not DIGEST_RE.fullmatch(build["image_digest"]):
        message = "invalid final image digest"
        raise ValueError(message)
    if not PLATFORM_RE.fullmatch(build["platform"]):
        message = "unsupported full Linux platform"
        raise ValueError(message)
    if not re.fullmatch(r"[a-z0-9][a-zA-Z0-9._:/-]*", build["image"]):
        message = "image must be a repository or tagged repository reference"
        raise ValueError(message)


def validate_distributions(distributions: dict, mapping: dict) -> None:
    aliases = [alias for values in mapping.values() for alias in values]
    if not isinstance(distributions, dict):
        message = "successful collection requires a distributions object"
        raise ValueError(message)  # noqa: TRY004 - Malformed JSON is a validation error.
    for name, version in distributions.items():
        recorded = any(
            name.startswith(alias[:-1]) if alias.endswith("*") else name == alias
            for alias in aliases
        )
        if not recorded or not isinstance(version, str) or not version.strip():
            message = "invalid collected distribution name or version"
            raise ValueError(message)


def mapping_for_backend(mapping: dict, backend: str) -> dict:
    """Exclude dependencies that do not apply to the target backend."""
    excluded = BACKEND_EXCLUDED_DEPENDENCIES.get(backend)
    if not excluded:
        return mapping
    return {name: aliases for name, aliases in mapping.items() if name not in excluded}


def fold_dependencies(
    distributions: dict,
    mapping: dict,
    *,
    backend: str | None = None,
) -> dict[str, str]:
    """First matching alias wins; a pattern requires exactly one installed match."""
    validate_mapping(mapping)
    effective = mapping_for_backend(mapping, backend) if backend else mapping
    validate_distributions(distributions, effective)
    folded = {}
    for name, aliases in effective.items():
        for alias in aliases:
            if alias.endswith("*"):
                matched = [key for key in distributions if key.startswith(alias[:-1])]
                if not matched:
                    continue
                if len(matched) > 1:
                    message = (
                        f"dependency alias {alias} matches multiple installed "
                        f"distributions: {', '.join(sorted(matched))}"
                    )
                    raise ValueError(message)
                folded[name] = distributions[matched[0]]
                break
            if alias in distributions:
                folded[name] = distributions[alias]
                break
    return folded


def probe_command(backend: str, service: str) -> list[str]:
    known_venv = "/opt/venv" if (backend, service) == ("rocm", "sglang") else ""
    source = (
        Path(__file__).with_name("probe_dependencies.py").read_text(encoding="utf-8")
    )
    return ["/bin/sh", "-c", SELECT_INTERPRETER, "probe", known_venv, source]


def run_command(
    command: list[str],
    *,
    timeout: float,
    input_text=None,
    env=None,
    binary=False,
) -> str | bytes:
    process = subprocess.Popen(  # noqa: S603 - Fixed programs use argument arrays, never shell input.
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=not binary,
        start_new_session=True,
        env=env,
    )
    try:
        try:
            stdout, stderr = process.communicate(input_text, timeout=timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            # Escaped descendants can hold pipes open. Reap only the direct child
            # with a finite wait, preserving the original timeout and its output.
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=1)
            raise
        if process.returncode:
            raise subprocess.CalledProcessError(
                process.returncode,
                command,
                stdout,
                stderr,
            )
        return stdout
    finally:
        for stream in (process.stdin, process.stdout, process.stderr):
            with contextlib.suppress(BrokenPipeError):
                stream.close()


def execution_error(error: Exception) -> str:
    if isinstance(error, subprocess.CalledProcessError):
        return f"command failed (exit {error.returncode}): {error.stderr}"
    if isinstance(error, subprocess.TimeoutExpired):
        return "collection timeout exceeded"
    return str(error)


def run_image(image_ref, platform, backend, service, mapping, timeout) -> dict:
    architecture = {"x86_64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(
        host_platform.machine().lower(),
    )
    if host_platform.system() != "Linux" or platform.split("/")[1] != architecture:
        message = "collection requires a native Linux runner for the target platform"
        raise ValueError(message)
    deadline = time.monotonic() + timeout

    def execute(command, input_text=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, timeout)
        return run_command(command, input_text=input_text, timeout=remaining)

    execute(["docker", "pull", "--platform", platform, image_ref])
    images = json.loads(execute(["docker", "image", "inspect", image_ref]))
    if (
        not isinstance(images, list)
        or len(images) != 1
        or not isinstance(images[0], dict)
    ):
        message = "image inspection did not return exactly one image"
        raise ValueError(message)
    image = images[0]
    actual = "/".join(str(image.get(key, "")) for key in ("Os", "Architecture"))
    if image.get("Variant"):
        actual += "/" + image["Variant"]
    default_variants = {
        "linux/arm64/v8": "linux/arm64",
        "linux/amd64/v1": "linux/amd64",
    }
    if default_variants.get(actual, actual) != default_variants.get(platform, platform):
        message = f"image platform mismatch: expected {platform}, got {actual}"
        raise ValueError(message)
    name = "runner-dependencies-" + uuid.uuid4().hex
    probe = probe_command(backend, service)
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--platform",
        platform,
        "--network",
        "none",
        "--entrypoint",
        probe[0],
        "-i",
        image_ref,
        *probe[1:],
    ]
    try:
        stdout = execute(command, json.dumps(mapping))
    except (OSError, subprocess.SubprocessError) as error:
        # Killing the Docker client does not stop its daemon-owned container.
        # Force removal has a separate finite budget, including on timeout.
        try:
            run_command(["docker", "rm", "--force", name], timeout=15)
        except (OSError, subprocess.SubprocessError) as cleanup_error:
            message = f"{execution_error(error)}; container cleanup failed: {execution_error(cleanup_error)}"
            raise RuntimeError(message) from cleanup_error
        raise
    result = json.loads(stdout)
    if not isinstance(result, dict):
        message = "invalid dependency probe output"
        raise TypeError(message)
    return result


def collect(
    invocation,
    build,
    mapping,
    *,
    timeout=COLLECTION_TIMEOUT,
    disabled=False,
) -> dict:
    validate_invocation(invocation, mapping)
    validate_build(build)
    if (
        not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        message = "collection timeout must be finite and positive"
        raise ValueError(message)
    receipt = {
        "schema_version": 1,
        "invocation": copy.deepcopy(invocation),
        "build": copy.deepcopy(build),
        "status": "unknown",
    }
    if disabled:
        return receipt
    # Strip only the final component's tag, preserving registry port numbers.
    repository = build["image"]
    if ":" in repository.rsplit("/", 1)[-1]:
        repository = repository.rsplit(":", 1)[0]
    try:
        result = run_image(
            repository + "@" + build["image_digest"],
            build["platform"],
            build["backend"],
            build["service"],
            mapping_for_backend(mapping, build["backend"]),
            timeout,
        )
        candidate = {**receipt, "status": "succeeded", **result}
        validate_receipts(invocation, [build], mapping, [candidate])
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        return {**receipt, "status": "failed", "error": execution_error(error)}
    else:
        return candidate


def validate_receipts(
    invocation,
    builds,
    mapping,
    receipts,
    *,
    allow_unknown=False,
) -> list[dict]:
    """Validate against independently retained build outputs, in matrix order."""
    validate_invocation(invocation, mapping)
    if not isinstance(builds, list) or not builds:
        message = "expected builds must be a nonempty list"
        raise ValueError(message)
    expected = {}
    for build in builds:
        validate_build(build)
        if build["job"] in expected:
            message = "duplicate expected build job"
            raise ValueError(message)
        expected[build["job"]] = build
    if not isinstance(receipts, list):
        message = "receipts must be a list"
        raise ValueError(message)  # noqa: TRY004 - Malformed JSON is a validation error.
    found = {}
    for receipt in receipts:
        if (
            not isinstance(receipt, dict)
            or type(receipt.get("schema_version")) is not int
            or receipt["schema_version"] != 1
        ):
            message = "invalid receipt schema"
            raise ValueError(message)
        if receipt.get("invocation") != invocation:
            message = "stale receipt invocation"
            raise ValueError(message)
        build = receipt.get("build")
        validate_build(build)
        job = build["job"]
        if job not in expected or expected[job] != build:
            message = "unexpected or stale receipt build identity"
            raise ValueError(message)
        if job in found:
            message = "duplicate collection receipt"
            raise ValueError(message)
        status = receipt.get("status")
        if status == "succeeded":
            validate_distributions(
                receipt.get("distributions"),
                mapping_for_backend(mapping, build["backend"]),
            )
            for field in ("interpreter", "prefix"):
                if not isinstance(receipt.get(field), str) or not receipt[
                    field
                ].startswith("/"):
                    message = f"missing service {field} in receipt"
                    raise ValueError(message)
            if "error" in receipt:
                message = "successful receipt contains a failure"
                raise ValueError(message)
        elif (
            status != "unknown"
            or not allow_unknown
            or "distributions" in receipt
            or "error" in receipt
        ):
            message = f"collection is {status}; no valid dependency result"
            raise ValueError(message)
        found[job] = receipt
    if set(found) != set(expected):
        message = "missing collection receipts"
        raise ValueError(message)
    return [found[build["job"]] for build in builds]


def write_json(path: Path, value: object) -> None:
    """Replace a complete JSON result only after validation."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(value, output, sort_keys=True)
            output.write("\n")
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_context(context, mapping) -> dict:
    """Derive expected jobs from the frozen selection, never from arrived artifacts."""
    validate_invocation(context["invocation"], mapping)
    matrix = context["matrix"]
    if context["invocation"]["matrix_digest"] != content_digest(matrix):
        message = "selected matrix digest mismatch"
        raise ValueError(message)
    jobs = matrix["build_jobs"]
    if not isinstance(jobs, list) or not jobs:
        message = "selected matrix must contain build jobs"
        raise ValueError(message)
    expected, manifests = {}, {}
    for job in jobs:
        key = job["platform_tag"]
        if not isinstance(key, str) or not re.fullmatch(r"[\w][\w.-]{0,127}", key):
            message = "invalid matrix platform tag"
            raise ValueError(message)
        if key in expected:
            message = "duplicate selected matrix job"
            raise ValueError(message)
        expected[key] = {
            "job": key,
            "backend": job["backend"],
            "service": job["service"],
            "platform": job["platform"],
            "image": f"{matrix['repository']}:{key}",
        }
        # Reuse the build field validation without inventing digest authority.
        validate_build(
            {**expected[key], "attempt": 1, "image_digest": "sha256:" + "0" * 64},
        )
        tag = job["tag"]
        if not isinstance(tag, str) or not re.fullmatch(r"[\w][\w.-]{0,127}", tag):
            message = "invalid matrix manifest tag"
            raise ValueError(message)
        manifests.setdefault(tag, []).append(key)
    if {tag: sorted(keys) for tag, keys in matrix["manifest_jobs"].items()} != {
        tag: sorted(keys) for tag, keys in manifests.items()
    }:
        message = "manifest jobs do not match the selected build matrix"
        raise ValueError(message)
    for keys in manifests.values():
        platforms = [expected[key]["platform"] for key in keys]
        if len(set(platforms)) != len(platforms):
            message = "duplicate manifest platform in selected matrix"
            raise ValueError(message)
    return expected


def record_build(context, mapping, job, attempt, digest) -> dict:
    expected = validate_context(context, mapping)
    if job not in expected:
        message = "Package output is outside the expected matrix"
        raise ValueError(message)
    build = {**expected[job], "attempt": attempt, "image_digest": digest}
    validate_build(build)
    return {"invocation": context["invocation"], "build": build}


def validate_record(context, expected, record) -> dict:
    if record["invocation"] != context["invocation"]:
        message = "stale Package output invocation"
        raise ValueError(message)
    build = record["build"]
    validate_build(build)
    identity = {key: build[key] for key in BUILD_FIELDS - {"attempt", "image_digest"}}
    if expected.get(build["job"]) != identity:
        message = "Package output does not match the expected matrix"
        raise ValueError(message)
    return build


def validate_artifacts(
    context,
    mapping,
    directory,
    *,
    allow_unknown=False,
) -> list[dict]:
    expected = validate_context(context, mapping)
    builds, receipts = [], []
    only_key = next(iter(expected)) if len(expected) == 1 else None
    paths_by_prefix: dict[str, dict[str, Path]] = {}
    used_flat = False
    for prefix, filename in (
        ("builds", "build.json"),
        ("dependencies", "receipt.json"),
    ):
        found = {path.name for path in directory.glob(f"{prefix}-*")}
        flat_file = directory / filename
        if found == {f"{prefix}-{key}" for key in expected}:
            if flat_file.exists():
                message = f"ambiguous flat and nested {prefix} artifacts"
                raise ValueError(message)
            for name in found:
                if {path.name for path in (directory / name).iterdir()} != {filename}:
                    message = f"missing or unexpected artifact files: {name}"
                    raise ValueError(message)
            paths_by_prefix[prefix] = {
                key: directory / f"{prefix}-{key}" / filename for key in expected
            }
        elif not found and only_key is not None and flat_file.is_file():
            # actions/download-artifact@v8 extracts single-match pattern downloads
            # directly into path without an artifact-name subdirectory.
            used_flat = True
            paths_by_prefix[prefix] = {only_key: flat_file}
        else:
            message = f"{prefix} artifacts do not cover exactly the expected matrix"
            raise ValueError(message)
    if used_flat and only_key is not None:
        allowed_top = {
            "build.json",
            "receipt.json",
            f"builds-{only_key}",
            f"dependencies-{only_key}",
        }
        unexpected = {path.name for path in directory.iterdir()} - allowed_top
        if unexpected:
            message = (
                f"missing or unexpected artifact files: {', '.join(sorted(unexpected))}"
            )
            raise ValueError(message)
    for key in expected:
        record = read_json(paths_by_prefix["builds"][key])
        build = validate_record(context, expected, record)
        if build["job"] != key:
            message = "Package artifact name does not match its job"
            raise ValueError(message)
        builds.append(build)
        receipt = read_json(paths_by_prefix["dependencies"][key])
        if receipt["build"]["job"] != key:
            message = "receipt artifact name does not match its job"
            raise ValueError(message)
        receipts.append(receipt)
    return validate_receipts(
        context["invocation"],
        builds,
        mapping,
        receipts,
        allow_unknown=allow_unknown,
    )


def verify_manifest(manifest, builds) -> None:
    if (
        not isinstance(manifest, dict)
        or manifest.get("schemaVersion") != 2
        or manifest.get("mediaType")
        not in {
            "application/vnd.oci.image.index.v1+json",
            "application/vnd.docker.distribution.manifest.list.v2+json",
        }
        or not isinstance(manifest.get("manifests"), list)
    ):
        message = "published manifest must be an image index"
        raise ValueError(message)
    actual = []
    for descriptor in manifest["manifests"]:
        platform = descriptor.get("platform") if isinstance(descriptor, dict) else None
        if (
            not isinstance(platform, dict)
            or any(
                not isinstance(platform.get(key), str) or not platform[key]
                for key in ("os", "architecture")
            )
            or ("variant" in platform and not isinstance(platform["variant"], str))
            or not isinstance(descriptor.get("digest"), str)
            or not DIGEST_RE.fullmatch(descriptor["digest"])
        ):
            message = "published manifest descriptor has invalid platform or digest"
            raise ValueError(message)
        full = "/".join(platform.get(key, "") for key in ("os", "architecture"))
        if platform.get("variant"):
            full += "/" + platform["variant"]
        # OCI descriptors may omit the architecture's default variant.
        full = {"linux/arm64/v8": "linux/arm64", "linux/amd64/v1": "linux/amd64"}.get(
            full,
            full,
        )
        actual.append((full, descriptor.get("digest")))
    expected = [
        (
            {"linux/arm64/v8": "linux/arm64", "linux/amd64/v1": "linux/amd64"}.get(
                b["platform"],
                b["platform"],
            ),
            b["image_digest"],
        )
        for b in builds
    ]
    if len(actual) != len(expected) or set(actual) != set(expected):
        message = "published manifest descriptors differ from verified Package outputs"
        raise ValueError(message)


def inspect_manifest(reference, builds) -> str:
    # Buildx --raw writes the original bytes without a trailing newline.
    raw = run_command(
        ["docker", "buildx", "imagetools", "inspect", "--raw", reference],
        timeout=300,
        binary=True,
    )
    verify_manifest(json.loads(raw), builds)
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def publish_manifests(context, mapping, directory) -> dict:
    receipts = validate_artifacts(context, mapping, directory)
    builds = {receipt["build"]["job"]: receipt["build"] for receipt in receipts}
    matrix = context["matrix"]
    published = {}
    for tag, jobs in matrix["manifest_jobs"].items():
        selected = [builds[job] for job in jobs]
        reference = f"{matrix['repository']}:{tag}"
        run_command(
            [
                "docker",
                "buildx",
                "imagetools",
                "create",
                "--prefer-index=true",
                "--tag",
                reference,
                *(
                    f"{matrix['repository']}@{build['image_digest']}"
                    for build in selected
                ),
            ],
            timeout=300,
        )
        published[tag] = inspect_manifest(reference, selected)
    return {"invocation": context["invocation"], "manifests": published}


def catalog_dependencies(
    context,
    mapping,
    directory,
    published,
    *,
    allow_unknown=False,
    facts: dict[str, dict] | None = None,
) -> dict:
    receipts = validate_artifacts(
        context,
        mapping,
        directory,
        allow_unknown=allow_unknown,
    )
    matrix = context["matrix"]
    if published["invocation"] != context["invocation"] or set(
        published["manifests"],
    ) != set(matrix["manifest_jobs"]):
        message = "stale or incomplete published manifests"
        raise ValueError(message)
    builds = {receipt["build"]["job"]: receipt["build"] for receipt in receipts}
    for tag, jobs in matrix["manifest_jobs"].items():
        actual = inspect_manifest(
            f"{matrix['repository']}:{tag}",
            [builds[job] for job in jobs],
        )
        if actual != published["manifests"][tag]:
            message = f"published tag changed before catalog replacement: {tag}"
            raise ValueError(message)
    dependencies = {
        receipt["build"]["job"]: fold_dependencies(
            receipt["distributions"],
            mapping,
            backend=receipt["build"]["backend"],
        )
        for receipt in receipts
        if receipt["status"] == "succeeded"
    }
    if facts is not None:
        identities: dict[str, dict] = {job: {} for job in builds}
        for job, packages in dependencies.items():
            if {"vllm-router-native", "sgl-router"} & packages.keys():
                # An installed version alone is not verified launch evidence.
                identities[job]["bundles"] = []
        facts.update(identities)
    return dependencies


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect_parser = commands.add_parser("collect")
    collect_parser.add_argument("--build", type=Path, required=True)
    collect_parser.add_argument("--timeout", type=float, default=COLLECTION_TIMEOUT)
    collect_parser.add_argument("--disabled", action="store_true")
    validate_parser = commands.add_parser("validate")
    validate_parser.add_argument("--builds", type=Path, required=True)
    validate_parser.add_argument("--receipts", type=Path, nargs="+", required=True)
    validate_parser.add_argument("--allow-unknown", action="store_true")
    for subparser in (collect_parser, validate_parser):
        subparser.add_argument("--invocation", type=Path, required=True)
    freeze_parser = commands.add_parser("freeze")
    freeze_parser.add_argument("--matrix", type=Path, required=True)
    freeze_parser.add_argument("--workflow-run", required=True)
    freeze_parser.add_argument("--source-revision", required=True)
    freeze_parser.add_argument("--previous", type=Path)
    record_parser = commands.add_parser("record-build")
    record_parser.add_argument("--job", required=True)
    record_parser.add_argument("--attempt", type=int, required=True)
    record_parser.add_argument("--digest", required=True)
    job_parser = commands.add_parser("collect-record")
    job_parser.add_argument("--build", type=Path, required=True)
    job_parser.add_argument("--timeout", type=float, default=COLLECTION_TIMEOUT)
    publish_parser = commands.add_parser("publish")
    catalog_parser = commands.add_parser("catalog")
    catalog_parser.add_argument("--manifests", type=Path, required=True)
    catalog_parser.add_argument("--allow-unknown", action="store_true")
    catalog_parser.add_argument("--facts-output", type=Path)
    for subparser in (publish_parser, catalog_parser):
        subparser.add_argument("--artifacts", type=Path, required=True)
    for subparser in (record_parser, job_parser, publish_parser, catalog_parser):
        subparser.add_argument("--context", type=Path, required=True)
    for subparser in (
        collect_parser,
        validate_parser,
        freeze_parser,
        record_parser,
        job_parser,
        publish_parser,
        catalog_parser,
    ):
        subparser.add_argument("--mapping", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    try:
        if args.command not in {"collect", "validate"}:
            result = publication_command(args)
            write_json(args.output, result)
            return int(result.get("status") == "failed")
        invocation, mapping = read(args.invocation), read(args.mapping)
        if args.command == "collect":
            result = collect(
                invocation,
                read(args.build),
                mapping,
                timeout=args.timeout,
                disabled=args.disabled,
            )
            write_json(args.output, result)
            return int(result["status"] == "failed")
        result = validate_receipts(
            invocation,
            read(args.builds),
            mapping,
            [read(path) for path in args.receipts],
            allow_unknown=args.allow_unknown,
        )
        write_json(args.output, result)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        print(execution_error(error), file=sys.stderr)
        return 1
    else:
        return 0


def publication_command(args) -> dict:
    mapping = read_json(args.mapping)
    if args.command == "freeze":
        matrix = read_json(args.matrix)
        context = {
            "invocation": {
                "workflow_run": args.workflow_run,
                "source_revision": args.source_revision,
                "matrix_digest": content_digest(matrix),
                "mapping_digest": content_digest(mapping),
            },
            "matrix": matrix,
        }
        validate_context(context, mapping)
        if args.previous is not None and read_json(args.previous) != context:
            message = "rerun differs from the frozen invocation"
            raise ValueError(message)
        return context
    context = read_json(args.context)
    if args.command == "record-build":
        return record_build(context, mapping, args.job, args.attempt, args.digest)
    if args.command == "collect-record":
        expected = validate_context(context, mapping)
        build = validate_record(context, expected, read_json(args.build))
        return collect(
            context["invocation"],
            build,
            mapping,
            timeout=args.timeout,
        )
    if args.command == "publish":
        return publish_manifests(context, mapping, args.artifacts)
    facts = {} if args.facts_output is not None else None
    dependencies = catalog_dependencies(
        context,
        mapping,
        args.artifacts,
        read_json(args.manifests),
        allow_unknown=args.allow_unknown,
        facts=facts,
    )
    if args.facts_output is not None:
        write_json(args.facts_output, facts)
    return dependencies


if __name__ == "__main__":
    sys.exit(main())
