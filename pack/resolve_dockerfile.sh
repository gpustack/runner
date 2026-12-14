#!/usr/bin/env bash

set -eo pipefail

# Usage: resolve_dockerfile.sh <pack directory> <backend> <service> [post operation] [flavor]
WORKSPACE="${1:?Pack directory is required}"
BACKEND="${2:?Backend is required}"
SERVICE="${3:?Service is required}"
POST_OPERATION="${4:-}"
FLAVOR="${5:-}"

if [[ -n "${FLAVOR}" ]]; then
    if ! (export LC_ALL=C; [[ "${FLAVOR}" =~ ^[a-z0-9][a-z0-9_-]*$ ]]); then
        echo "[ERROR]: Invalid Dockerfile flavor '${FLAVOR}'; must match ^[a-z0-9][a-z0-9_-]*$" >&2
        exit 1
    fi
fi

if [[ -n "${POST_OPERATION}" ]]; then
    WORKSPACE="${WORKSPACE}/.post_operation/${POST_OPERATION}"
fi

DOCKERFILE="${WORKSPACE}/${BACKEND}/Dockerfile.${SERVICE}"
if [[ -n "${FLAVOR}" ]]; then
    DOCKERFILE="${DOCKERFILE}.${FLAVOR}"
fi

if [[ -f "${DOCKERFILE}" ]]; then
    printf '%s\n' "${DOCKERFILE}"
elif [[ -n "${POST_OPERATION}" && -z "${FLAVOR}" && -f "${WORKSPACE}/${BACKEND}/Dockerfile" ]]; then
    # Only explicit historical operations without a flavor retain combined filenames.
    printf '%s\n' "${WORKSPACE}/${BACKEND}/Dockerfile"
else
    if [[ -n "${FLAVOR}" ]]; then
        echo "[ERROR]: Dockerfile not found for backend '${BACKEND}', service '${SERVICE}', flavor '${FLAVOR}': ${DOCKERFILE}" >&2
    else
        echo "[ERROR]: Dockerfile not found for backend '${BACKEND}', service '${SERVICE}': ${DOCKERFILE}" >&2
    fi
    exit 1
fi
