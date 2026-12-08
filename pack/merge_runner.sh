#!/usr/bin/env bash

set -eo pipefail

INPUT_NAMESPACE="${INPUT_NAMESPACE:-"gpustack"}"
INPUT_REPOSITORY="${INPUT_REPOSITORY:-"runner"}"
INPUT_WORKSPACE="${INPUT_WORKSPACE:-"$(dirname "${BASH_SOURCE[0]}")"}"
INPUT_TEMPDIR="${INPUT_TEMPDIR:-"/tmp"}"
INPUT_DEPENDENCIES_DIR="${INPUT_DEPENDENCIES_DIR:-""}"
INPUT_POST_OPERATION="${INPUT_POST_OPERATION:-""}"
INPUT_CATALOG_REFRESH="${INPUT_CATALOG_REFRESH:-"false"}"

if [[ "${INPUT_CATALOG_REFRESH}" == "true" ]]; then
    # Prune and discard only refresh existing rows. Reject build inputs so this
    # mode cannot bypass validation of changed images.
    for INPUT_NAME in INPUT_CONTEXT INPUT_BUILD_JOBS INPUT_DEPENDENCIES_DIR \
        INPUT_DEPENDENCIES_FILE INPUT_MANIFESTS_FILE INPUT_POST_OPERATION INPUT_ALLOW_UNKNOWN; do
        if [[ -n "${!INPUT_NAME}" ]]; then
            echo "[ERROR] Catalog refresh cannot use ${INPUT_NAME}." >&2
            exit 1
        fi
    done
else
    : "${INPUT_CONTEXT:?Frozen Pack context is required}"
    : "${INPUT_DEPENDENCIES_DIR:?Package outputs and receipts are required}"
    : "${INPUT_MANIFESTS_FILE:?Published manifest identities are required}"
    INPUT_DEPENDENCIES_FILE="${INPUT_DEPENDENCIES_FILE:-"$(dirname "${BASH_SOURCE[0]}")/dependencies.json"}"
fi

#
# Merge new runners with existing runners.
#

OUTPUT_DIR="${INPUT_WORKSPACE}/../gpustack_runner"
mkdir -p "${OUTPUT_DIR}"

OUTPUT_FILE="${OUTPUT_DIR}/runner.py.json"

WORK_DIR="$(mktemp -d "${INPUT_TEMPDIR}/runner-merge.XXXXXX")"
CATALOG_CANDIDATE=""
FIXTURES_CANDIDATE=""
SUPPORT_CANDIDATE=""
trap 'rm -rf "${WORK_DIR}"; rm -f "${CATALOG_CANDIDATE}" "${FIXTURES_CANDIDATE}" "${SUPPORT_CANDIDATE}"' EXIT
if [[ "${INPUT_CATALOG_REFRESH}" != "true" ]]; then
    # Validate the full frozen matrix, Package outputs, receipts and current registry
    # descriptors before rendering either output. Missing data never means reuse.
    printf '%s\n' "${INPUT_CONTEXT}" >"${WORK_DIR}/context.json"
    INPUT_BUILD_JOBS="$(jq -ce '.matrix.build_jobs' "${WORK_DIR}/context.json")"
    EXPECTED_REPOSITORY="$(jq -er '.matrix.repository' "${WORK_DIR}/context.json")"
    if [[ "${EXPECTED_REPOSITORY}" != "${INPUT_NAMESPACE}/${INPUT_REPOSITORY}" ]]; then
        echo "[ERROR] Catalog repository differs from the frozen Pack context." >&2
        exit 1
    fi
    COLLECTION_OPTIONS=()
    if [[ "${INPUT_ALLOW_UNKNOWN:-false}" == "true" ]]; then
        COLLECTION_OPTIONS+=(--allow-unknown)
    fi
    python3 "$(dirname "${BASH_SOURCE[0]}")/collect_dependencies.py" catalog \
        --context "${WORK_DIR}/context.json" \
        --mapping "${INPUT_DEPENDENCIES_FILE}" \
        --artifacts "${INPUT_DEPENDENCIES_DIR}" \
        --manifests "${INPUT_MANIFESTS_FILE}" \
        "${COLLECTION_OPTIONS[@]}" \
        --facts-output "${WORK_DIR}/image-facts.json" \
        --output "${WORK_DIR}/dependencies.json"

    PROBED_METADATA="${WORK_DIR}/metadata.json"
    jq -ce \
        --slurpfile facts "${WORK_DIR}/image-facts.json" \
        --slurpfile dependencies "${WORK_DIR}/dependencies.json" \
        'map(.platform_tag as $tag
             | $facts[0][$tag] as $image
             | $dependencies[0][$tag] as $packages
             | if $image == null then error("Missing verified image facts: " + $tag)
               else {key: $tag,
                     value: ($image + (if $packages == null then {} else {dependencies: $packages} end))}
               end)
         | from_entries' <<<"${INPUT_BUILD_JOBS}" >"${PROBED_METADATA}"

    # Review the probed dependencies.
    echo "[INFO] Probed Dependencies:"
    jq -r '.' "${WORK_DIR}/dependencies.json"
fi

# Keep the catalog in a file. A compact catalog can exceed Linux's limit for a
# single command argument once image facts accumulate across releases.
ORIGINAL_RUNNERS="${WORK_DIR}/original.json"
if [[ -f "${OUTPUT_FILE}" ]]; then
    cp "${OUTPUT_FILE}" "${ORIGINAL_RUNNERS}"
else
    printf '[]\n' >"${ORIGINAL_RUNNERS}"
fi

if [[ "${INPUT_CATALOG_REFRESH}" == "true" ]]; then
    MERGED_RUNNERS="$(jq -c '.' "${ORIGINAL_RUNNERS}")"
elif [[ -n "${INPUT_POST_OPERATION}" ]]; then
    # Post operation mode: update in place, never add.
    #
    # An operation mutates already released tags. Refresh their measured facts
    # in place and preserve their catalog coordinates and unrelated fields.

    # Relate each probe result back to the entry it belongs to.
    PROBED_ENTRIES="${WORK_DIR}/probed.json"
    jq -c \
        --arg namespace "${INPUT_NAMESPACE}" \
        --arg repository "${INPUT_REPOSITORY}" \
        --slurpfile metadata "${PROBED_METADATA}" \
        '[.[]
          | {
              platform_tag: .platform_tag,
              platform: .platform,
              docker_image: ($namespace + "/" + $repository + ":" + .tag),
              metadata: $metadata[0][.platform_tag],
            }]' <<<"${INPUT_BUILD_JOBS}" >"${PROBED_ENTRIES}"

    # Every changed image must address exactly one existing entry, including
    # explicit unknown results. Unknown removes stale metadata for that image.
    UNLOCATABLE="$(jq -c \
        --slurpfile probed "${PROBED_ENTRIES}" \
        '. as $original | [$probed[0][]
          | . as $p
          | . + {matched: ([$original[]
                            | select(.platform == $p.platform and .docker_image == $p.docker_image)] | length)}
          | select(.matched != 1)]' "${ORIGINAL_RUNNERS}")"
    if [[ "$(echo "${UNLOCATABLE}" | jq -r 'length')" -ne 0 ]]; then
        echo "[ERROR] Post operation '${INPUT_POST_OPERATION}': $(echo "${UNLOCATABLE}" | jq -r 'length') probed image(s) do not address exactly one existing entry of '${OUTPUT_FILE}'." >&2
        echo "${UNLOCATABLE}" | jq -r '.[] | "[ERROR]   platform_tag=\"\(.platform_tag)\" platform=\"\(.platform)\" docker_image=\"\(.docker_image)\" matched=\(.matched)"' >&2
        echo "[ERROR] A post operation may only address already released tags. Check the tags of the operation's matrix.yaml, and make sure the workflow ran with for_release=true: otherwise the tags carry the '-dev' suffix and can never address a released entry." >&2
        exit 1
    fi

    # Drop old measurements before applying the verified replacement. A probe
    # with no bundle evidence or unknown dependencies must not retain old facts.
    MERGED_RUNNERS="$(jq -c \
        --slurpfile probed "${PROBED_ENTRIES}" \
        '($probed[0] | INDEX([.platform, .docker_image] | tostring)) as $index
         | map(($index[[.platform, .docker_image] | tostring]) as $p
               | if $p == null then .
                 else del(.dependencies, .image_manifest_digest, .image_index_digest, .bundles) + $p.metadata
                 end)' "${ORIGINAL_RUNNERS}")"

    echo "[INFO] Updated Runners: $(jq -r 'length' "${PROBED_ENTRIES}") of $(jq -r 'length' "${ORIGINAL_RUNNERS}")"
else
    # Construct new runners from the input build jobs.
    NEW_RUNNERS="${WORK_DIR}/new.json"
    jq -c \
        --arg namespace "${INPUT_NAMESPACE}" \
        --arg repository "${INPUT_REPOSITORY}" \
        --slurpfile metadata "${PROBED_METADATA}" \
        'map({
            backend: .backend,
            backend_version: .backend_version,
            original_backend_version: .original_backend_version,
            backend_variant: .backend_variant,
            service: .service,
            service_version: .service_version,
            platform: .platform,
            docker_image: ($namespace + "/" + $repository + ":" + .tag),
            deprecated: (.deprecated // false),
        } + $metadata[0][.platform_tag])' <<<"${INPUT_BUILD_JOBS}" >"${NEW_RUNNERS}"

    # Replace selected identities; preserve every untouched historical row.
    MERGED_RUNNERS="$(jq -c \
        --slurpfile new "${NEW_RUNNERS}" \
        '($new[0] | INDEX([.platform, .docker_image] | tostring)) as $index
         | $new[0] + [.[] | select($index[[.platform, .docker_image] | tostring] == null)]' "${ORIGINAL_RUNNERS}")"
fi

if [[ -z "${INPUT_POST_OPERATION}" ]]; then
    # Sort engine images newest backend and service release first, then by
    # platform. Both backend_version and service_version use PEP 440 ordering
    # via packaging.version.Version (matching gpustack_runner.runner.version_sort_key),
    # with unparseable versions falling back below every parsed version.
    MERGED_RUNNERS="$(python3 -c '
import json
import sys
from packaging.version import InvalidVersion, Version


def version_sort_key(version: str):
    try:
        return (1, Version(version))
    except InvalidVersion:
        return (
            0,
            [(0, int(x)) if x.isdigit() else (1, x) for x in version.split(".")],
        )


rows = json.load(sys.stdin)
rows.sort(key=lambda row: row.get("platform") or "")
rows.sort(
    key=lambda row: version_sort_key(row.get("service_version") or ""),
    reverse=True,
)
rows.sort(key=lambda row: row.get("service") or "")
rows.sort(
    key=lambda row: version_sort_key(row.get("backend_version") or ""),
    reverse=True,
)
rows.sort(key=lambda row: row.get("backend_variant") or "", reverse=True)
rows.sort(key=lambda row: row.get("backend") or "")
json.dump(rows, sys.stdout, separators=(",", ":"))
' <<<"${MERGED_RUNNERS}")"
fi

# Review the merged runners.
echo "[INFO] Merged Runners:"
jq -r '.' <<<"${MERGED_RUNNERS}"

#
# Create fixtures for the merged runners.
#

OUTPUT_FIXTURES_DIR="${INPUT_WORKSPACE}/../tests/gpustack_runner/fixtures"
mkdir -p "${OUTPUT_FIXTURES_DIR}"

RULES="$(yq '.[]' \
    --output-format json \
    --indent 0 \
    "${INPUT_WORKSPACE}/matrix.yaml")"
BACKENDS="$(echo "${RULES}" | jq -r '.[] | .backend' | sort -u | jq -R . | jq -cs .)"

OUTPUT_FIXTURES_FILE="${OUTPUT_FIXTURES_DIR}/test_list_runners_by_backend.json"
OUTPUT_FIXTURES="[]"

for backend in $(echo "${BACKENDS}" | jq -r '.[]'); do
    KWARGS="{\"backend\": \"${backend}\"}"
    EXPECTED="$(echo "${MERGED_RUNNERS}" | jq -cr \
        --arg backend "${backend}" \
        '[.[] | select(.backend == $backend)]')"
    OUTPUT_FIXTURES="$(echo "${OUTPUT_FIXTURES}" "[[\"${backend}\",${KWARGS},${EXPECTED}]]" | jq -cs 'add')"
done

# Review the fixtures.
echo "[INFO] Merged Fixtures:"
jq -r '.' <<<"${OUTPUT_FIXTURES}"

# Render all complete files before any replacement. Each rename is atomic
# because its candidate lives in the destination directory.
if [[ "${INPUT_CATALOG_REFRESH}" != "true" ]]; then
    # Only this invocation's validated measurements can confirm prepared support.
    # Prune/discard have no collection evidence and must preserve support state.
    SUPPORT_FILE="${INPUT_WORKSPACE}/../docs/support-records.md"
    SUPPORT_CANDIDATE="$(mktemp "$(dirname "${SUPPORT_FILE}")/.support.XXXXXX")"
    python3 "$(dirname "${BASH_SOURCE[0]}")/promote_support.py" promote \
        --support "${SUPPORT_FILE}" \
        --context "${WORK_DIR}/context.json" \
        --dependencies "${WORK_DIR}/dependencies.json" \
        --output "${SUPPORT_CANDIDATE}"
    chmod 644 "${SUPPORT_CANDIDATE}"
fi
CATALOG_CANDIDATE="$(mktemp "${OUTPUT_DIR}/.runner.XXXXXX")"
FIXTURES_CANDIDATE="$(mktemp "${OUTPUT_FIXTURES_DIR}/.runners.XXXXXX")"
jq '.' <<<"${MERGED_RUNNERS}" >"${CATALOG_CANDIDATE}"
jq '.' <<<"${OUTPUT_FIXTURES}" >"${FIXTURES_CANDIDATE}"
chmod 644 "${CATALOG_CANDIDATE}" "${FIXTURES_CANDIDATE}"
mv -f "${FIXTURES_CANDIDATE}" "${OUTPUT_FIXTURES_FILE}"
mv -f "${CATALOG_CANDIDATE}" "${OUTPUT_FILE}"
if [[ -n "${SUPPORT_CANDIDATE}" ]]; then
    mv -f "${SUPPORT_CANDIDATE}" "${SUPPORT_FILE}"
fi
