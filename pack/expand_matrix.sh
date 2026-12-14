#!/usr/bin/env bash

set -eo pipefail

INPUT_POST_OPERATION=${INPUT_POST_OPERATION:-""}
INPUT_BACKEND="${INPUT_BACKEND:-"all"}"
INPUT_TARGET=${INPUT_TARGET:-""}
INPUT_FOR_RELEASE=${INPUT_FOR_RELEASE:-"false"}
INPUT_RUNNER_PROFILE=${INPUT_RUNNER_PROFILE:-"normal"}
INPUT_WORKSPACE="${INPUT_WORKSPACE:-"$(dirname "${BASH_SOURCE[0]}")"}"
INPUT_TEMPDIR="${INPUT_TEMPDIR:-"/tmp"}"

if [[ -z "${INPUT_TARGET}" ]]; then
    echo "[ERROR] No target specified. Please set the INPUT_TARGET input."
    exit 1
fi

MATRIX_WORKSPACE="${INPUT_WORKSPACE}"
if [[ -n "${INPUT_POST_OPERATION}" ]]; then
    MATRIX_WORKSPACE="${MATRIX_WORKSPACE}/.post_operation/${INPUT_POST_OPERATION}"
fi
echo "[INFO] Using workspace: ${MATRIX_WORKSPACE}"
echo "[INFO] Using tempdir: ${INPUT_TEMPDIR}"
echo "[INFO] Expanding matrix for backend: ${INPUT_BACKEND}, target: ${INPUT_TARGET}, for_release: ${INPUT_FOR_RELEASE}, runner_profile: ${INPUT_RUNNER_PROFILE}"

# Filter the rules based on the backend input.
RULES="$(yq '.[]' \
    --output-format json \
    --indent 0 \
    "${MATRIX_WORKSPACE}/matrix.yaml")"
if [[ "${INPUT_BACKEND}" != "all" ]]; then
    RULES="$(printf '%s' "${RULES}" | jq -cr \
        --arg backend "${INPUT_BACKEND}" \
        '[.[] | select(.backend == $backend)]')"
fi

# Skip unsupported pairs before reading Dockerfile defaults.
RULES="$(printf '%s' "${RULES}" | jq -cr \
    --arg target "${INPUT_TARGET}" \
    'map(select((.services // []) | index($target)))')"

# Parse INPUT_ARGS once before iterating rules to avoid mutating it in the loop.
EXTRA_ARGS_JSON="[]"
if [[ -n "${INPUT_ARGS:-}" ]]; then
    EXTRA_ARGS_JSON="$(printf '%s' "${INPUT_ARGS}" | jq -Rcs \
        'split("\n") | map(split(" ")) | add | map(select(. != null and . != "null" and . != ""))')"
fi

# Resolve each rule's Dockerfile (honoring optional flavor) and merge its ARG defaults.
RULE_COUNT="$(printf '%s' "${RULES}" | jq -r 'length')"
for ((RULE_IDX = 0; RULE_IDX < RULE_COUNT; RULE_IDX++)); do
    BACKEND="$(printf '%s' "${RULES}" | jq -r --argjson idx "${RULE_IDX}" '.[$idx].backend')"
    FLAVOR="$(printf '%s' "${RULES}" | jq -r --argjson idx "${RULE_IDX}" '
        .[$idx].flavor as $f
        | if $f == null then ""
          elif ($f | type) == "string" and ($f | test("\\A[a-z0-9][a-z0-9_-]*\\z")) then $f
          else error("Invalid Dockerfile flavor for rule " + ($idx | tostring))
          end
    ')"
    DOCKERFILE="$("$(dirname "${BASH_SOURCE[0]}")/resolve_dockerfile.sh" \
        "${INPUT_WORKSPACE}" "${BACKEND}" "${INPUT_TARGET}" "${INPUT_POST_OPERATION}" "${FLAVOR}")"

    FULL_ARGS="$({ grep -E '^ARG[[:space:]]+[A-Za-z0-9_]+=.*' "${DOCKERFILE}" || true; } \
        | sed -E 's/^ARG[[:space:]]+//;s/[[:space:]]+$//;s/="/=/;s/"$//' \
        | jq -R 'select(length > 0)' | jq -cs .)"

    RULES="$(printf '%s' "${RULES}" | jq -cr \
        --argjson idx "${RULE_IDX}" \
        --arg flavor "${FLAVOR}" \
        --argjson extra_args "${EXTRA_ARGS_JSON}" \
        --argjson full_args "${FULL_ARGS}" \
        '.[$idx] |= (
            {full_args: $full_args} + . + {
                flavor: $flavor,
                args: ((.args // []) + $extra_args)
            }
        )')"
done

# Iterate all items of rules to generate the matrix.
MANIFEST_JOBS="{}"
BUILD_JOBS="[]"
for ((RULE_IDX = 0; RULE_IDX < RULE_COUNT; RULE_IDX++)); do
    RULE="$(printf '%s' "${RULES}" | jq -c --argjson idx "${RULE_IDX}" '.[$idx]')"

    # Prepare shell-safe export statements in memory (no temp files on disk).
    # Literal segments are quoted with jq @sh; only strict ${IDENT} references expand.
    SHARED_ENV_EXPORTS="$(printf '%s' "${RULE}" | jq -r '
        def shell_arg_value:
            if . == "" then @sh
            else
                [
                    while(length > 0;
                        if test("\\A\\$\\{[A-Za-z_][A-Za-z0-9_]*\\}") then
                            sub("\\A\\$\\{[A-Za-z_][A-Za-z0-9_]*\\}"; "")
                        elif test("\\$\\{[A-Za-z_][A-Za-z0-9_]*\\}") then
                            .[(match("\\$\\{[A-Za-z_][A-Za-z0-9_]*\\}").offset):]
                        else
                            ""
                        end
                    )
                    | if test("\\A\\$\\{[A-Za-z_][A-Za-z0-9_]*\\}") then
                        "\"\(match("\\A\\$\\{[A-Za-z_][A-Za-z0-9_]*\\}").string)\""
                      elif test("\\$\\{[A-Za-z_][A-Za-z0-9_]*\\}") then
                        .[:(match("\\$\\{[A-Za-z_][A-Za-z0-9_]*\\}").offset)] | @sh
                      else
                        @sh
                      end
                ] | join("")
            end;
        (.full_args + .args)
        | map(
            if test("\\A[A-Za-z_][A-Za-z0-9_]*=.*\\z"; "m") then
                capture("\\A(?<k>[A-Za-z_][A-Za-z0-9_]*)=(?<v>.*)\\z"; "m")
                | "export \(.k)=\(.v | shell_arg_value)"
            else
                error("Invalid build arg assignment: " + .)
            end
          )
        | .[]
    ')"

    # Extract backend and flavor.
    BACKEND="$(printf '%s' "${RULE}" | jq -cr '.backend')"
    BACKEND_UPPER="$(printf '%s' "${BACKEND}" | tr '[:lower:]' '[:upper:]')"
    FLAVOR="$(printf '%s' "${RULE}" | jq -r '.flavor // ""')"
    BACKEND_VARIANT_EXPORT=""
    if [[ "${BACKEND}" == "cann" ]]; then
        BACKEND_VARIANT_EXPORT="export BACKEND_VARIANT=\"\${${BACKEND_UPPER}_ARCHS:-}\""
    fi
    # Extract args.
    ARGS="$(printf '%s' "${RULE}" | jq -cr '.args')"

    # Prepare tag prefix/suffix.
    TAG_PREFIX="${BACKEND}\${BACKEND_VERSION}-"
    if [[ "${BACKEND}" == "cann" ]]; then
        TAG_PREFIX="${TAG_PREFIX}\${${BACKEND_UPPER}_ARCHS}-"
    fi
    TAG_SUFFIX="-dev"
    if [[ "${INPUT_FOR_RELEASE}" == "true" ]]; then
        TAG_SUFFIX=""
    fi

    # For service packing.

    # Iterate all services of the item.
    SERVICES=($(printf '%s' "${RULE}" | jq -cr '(.services[])?'))
    if [[ "${#SERVICES[@]}" -eq 0 ]]; then
        echo "[WARN] No services defined for backend '${BACKEND}', skipping..."
        continue
    fi
    for SERVICE in "${SERVICES[@]}"; do
        SERVICE_UPPER="$(printf '%s' "${SERVICE}" | tr '[:lower:]' '[:upper:]')"
        if [[ "${INPUT_TARGET}" != "${SERVICE}" ]]; then
            echo "[INFO] Skipping build service '${SERVICE}' for backend '${BACKEND}' as input target '${INPUT_TARGET}'..."
            continue
        fi
        # Evaluate per-rule env in an isolated bash -eo pipefail subprocess (stdin, no temp files).
        DEDICATED_ENV_SCRIPT="$(
            cat <<EOT
set -eo pipefail
unset ORIGINAL_BACKEND_VERSION BACKEND_VERSION BACKEND_VARIANT SERVICE_VERSION TAG TAG_X TAG_XY
BACKEND_VARIANT=""
${SHARED_ENV_EXPORTS}
export ORIGINAL_BACKEND_VERSION="\${${BACKEND_UPPER}_VERSION:-}"
IFS="." read -r BV_MAJOR BV_MINOR BV_PATCH BV_POST <<<"\${ORIGINAL_BACKEND_VERSION}"
export BACKEND_VERSION="\${BV_MAJOR}.\${BV_MINOR}"
${BACKEND_VARIANT_EXPORT}
export SERVICE_VERSION="\${${SERVICE_UPPER}_VERSION:-}"
IFS="." read -r SV_MAJOR SV_MINOR SV_PATCH SV_POST_RELEASE <<<"\${SERVICE_VERSION}"
if [[ -z "\${SV_PATCH}" ]]; then
    SV_PATCH=0
fi
export SERVICE_VERSION_MAJOR="\${SV_MAJOR}"
export SERVICE_VERSION_MINOR="\${SV_MINOR}"
export SERVICE_VERSION_PATCH="\${SV_PATCH}"
export SERVICE_VERSION_POST_RELEASE="\${SV_POST_RELEASE}"
export TAG="${TAG_PREFIX}${SERVICE}\${SERVICE_VERSION}"
export TAG_X="${TAG_PREFIX}${SERVICE}\${SERVICE_VERSION_MAJOR}"
export TAG_XY="${TAG_PREFIX}${SERVICE}\${SERVICE_VERSION_MAJOR}.\${SERVICE_VERSION_MINOR}"
jq -cn \
    --arg original_backend_version "\${ORIGINAL_BACKEND_VERSION}" \
    --arg backend_version "\${BACKEND_VERSION}" \
    --arg backend_variant "\${BACKEND_VARIANT}" \
    --arg service_version "\${SERVICE_VERSION}" \
    --arg tag "\${TAG}" \
    --arg tag_x "\${TAG_X}" \
    --arg tag_xy "\${TAG_XY}" \
    '{
        original_backend_version: \$original_backend_version,
        backend_version: \$backend_version,
        backend_variant: \$backend_variant,
        service_version: \$service_version,
        tag: \$tag,
        tag_x: \$tag_x,
        tag_xy: \$tag_xy
    }'
EOT
        )"
        RESOLVED_ENV="$(printf '%s\n' "${DEDICATED_ENV_SCRIPT}" | bash -eo pipefail -s)"
        ORIGINAL_BACKEND_VERSION="$(printf '%s' "${RESOLVED_ENV}" | jq -r '.original_backend_version')"
        BACKEND_VERSION="$(printf '%s' "${RESOLVED_ENV}" | jq -r '.backend_version')"
        BACKEND_VARIANT="$(printf '%s' "${RESOLVED_ENV}" | jq -r '.backend_variant')"
        SERVICE_VERSION="$(printf '%s' "${RESOLVED_ENV}" | jq -r '.service_version')"
        TAG="$(printf '%s' "${RESOLVED_ENV}" | jq -r '.tag' | tr '[:upper:]' '[:lower:]')"
        if [[ -n "${INPUT_TAG:-}" ]] && [[ "${INPUT_TAG}" != "${TAG}"* ]]; then
            echo "[INFO] Skipping build tag '${TAG}${TAG_SUFFIX}' for backend '${BACKEND}' service '${SERVICE}' as input tag '${INPUT_TAG}'..."
            continue
        fi
        TAG_X="$(printf '%s' "${RESOLVED_ENV}" | jq -r '.tag_x' | tr '[:upper:]' '[:lower:]')"
        TAG_XY="$(printf '%s' "${RESOLVED_ENV}" | jq -r '.tag_xy' | tr '[:upper:]' '[:lower:]')"
        # Generate.
        MANIFEST_JOBS="$(printf '%s' "${MANIFEST_JOBS}" | jq -cr \
            --arg tag "${TAG}${TAG_SUFFIX}" \
            '{($tag): []} + .')"
        # Iterate all platforms of the item.
        PLATFORMS=($(printf '%s' "${RULE}" | jq -cr '(.platforms[])?'))
        if [[ "${#PLATFORMS[@]}" -eq 0 ]]; then
            PLATFORMS=("linux/amd64" "linux/arm64")
        fi
        for PLATFORM in "${PLATFORMS[@]}"; do
            IFS="/" read -r OS ARCH VARIANT <<<"${PLATFORM}"
            PLATFORM_TAG="${TAG}-${OS}-${ARCH}"
            if [[ -n "${INPUT_TAG:-}" ]] && [[ "${PLATFORM_TAG}" != "${INPUT_TAG}"* ]]; then
                echo "[INFO] Skipping build tag '${PLATFORM_TAG}' for backend '${BACKEND}' service '${SERVICE}' as input tag '${INPUT_TAG}'..."
                continue
            fi
            PLATFORM_TAG_X="${TAG_X}-${OS}-${ARCH}"
            PLATFORM_TAG_XY="${TAG_XY}-${OS}-${ARCH}"
            RUNNER="ubuntu-24.04"
            if [[ "${PLATFORM}" == "linux/arm64" ]]; then
                RUNNER="ubuntu-24.04-arm"
            fi
            if [[ "${INPUT_RUNNER_PROFILE}" != "normal" ]]; then
                RUNNER="${RUNNER}-${INPUT_RUNNER_PROFILE}"
            fi
            # Generate.
            MANIFEST_JOBS="$(printf '%s' "${MANIFEST_JOBS}" | jq -cr \
                --arg tag "${TAG}${TAG_SUFFIX}" \
                --arg platform_tag "${PLATFORM_TAG}" \
                '.[$tag] += [$platform_tag]')"
            BUILD_JOBS="$(printf '%s' "${BUILD_JOBS}" | jq -cr \
                --arg backend "${BACKEND}" \
                --arg backend_version "${BACKEND_VERSION}" \
                --arg backend_variant "${BACKEND_VARIANT}" \
                --arg service "${SERVICE}" \
                --arg service_version "${SERVICE_VERSION}" \
                --arg platform "${PLATFORM}" \
                --arg platform_tag "${PLATFORM_TAG}" \
                --arg tag "${TAG}${TAG_SUFFIX}" \
                --arg flavor "${FLAVOR}" \
                --argjson args "${ARGS}" \
                --arg runner "${RUNNER}" \
                --argjson platform_tag_cache "[\"${PLATFORM_TAG}\",\"${PLATFORM_TAG_XY}\",\"${PLATFORM_TAG_X}\"]" \
                --arg original_backend_version "${ORIGINAL_BACKEND_VERSION}" \
                '[{
                    backend: $backend,
                    backend_version: $backend_version,
                    backend_variant: $backend_variant,
                    service: $service,
                    service_version: $service_version,
                    platform: $platform,
                    platform_tag: $platform_tag,
                    tag: $tag,
                    flavor: $flavor,
                    args: $args,
                    runner: $runner,
                    platform_tag_cache: $platform_tag_cache,
                    original_backend_version: $original_backend_version,
                    deprecated: false,
                  }] + .')"
        done
    done
done

# Export variables.
export RULES
export BUILD_JOBS
export MANIFEST_JOBS

# Review the generated matrix.
echo "[INFO]: Generated Matrix:"
echo "build_jobs="
# Example
# [
#  {
#    "backend": "cuda",
#    "backend_version": "12.6",
#    "backend_variant": "",
#    "service": "vllm",
#    "service_version": "0.9.2",
#    "platform": "linux/arm64",
#    "platform_tag": "cuda12.6-vllm0.9.2-linux-arm64",
#    "tag": "cuda12.6-vllm0.9.2",
#    "flavor": "",
#    "args": [
#      "CUDA_VERSION=12.6.3"
#    ],
#    "runner": "ubuntu-24.04-arm",
#    "platform_tag_cache": [
#      "cuda12.6-vllm0.9.2-linux-arm64",
#      "cuda12.6-vllm0.9-linux-arm64",
#      "cuda12.6-vllm0-linux-arm64",
#    ],
#    "original_backend_version": "12.6.3",
#    "deprecated": false
#  },
#  {
#    "backend": "cuda",
#    "backend_version": "12.6",
#    "backend_variant": "",
#    "service": "vllm",
#    "service_version": "0.9.2",
#    "platform": "linux/amd64",
#    "platform_tag": "cuda12.6-vllm0.9.2-linux-amd64",
#    "tag": "cuda12.6-vllm0.9.2",
#    "flavor": "",
#    "args": [
#      "CUDA_VERSION=12.6.3"
#    ],
#    "runner": "ubuntu-24.04",
#    "platform_tag_cache": [
#      "cuda12.6-vllm0.9.2-linux-amd64",
#      "cuda12.6-vllm0.9-linux-amd64",
#      "cuda12.6-vllm0-linux-amd64",
#    ],
#    "original_backend_version": "12.6.3",
#    "deprecated": false
#  }
# ]
echo "${BUILD_JOBS}" | jq -r '.'
echo "manifest_jobs="
# Example
# {
#  "cuda12.6-vllm0.9.2-dev": [
#    "cuda12.6-vllm0.9.2-linux-amd64",
#    "cuda12.6-vllm0.9.2-linux-arm64"
#  ]
# }
echo "${MANIFEST_JOBS}" | jq -r '.'

# Export the build_jobs/manifest_jobs to GH output.
echo "build_jobs=${BUILD_JOBS}" >>"$GITHUB_OUTPUT" || true
echo "manifest_jobs=${MANIFEST_JOBS}" >>"$GITHUB_OUTPUT" || true
