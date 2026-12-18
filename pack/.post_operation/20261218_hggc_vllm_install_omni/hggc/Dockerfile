# Post operation on the released image, following pack/.post_operation/README.md:
# only the runtime service target, patching the released image in place.
ARG HGGC_VERSION=13.0
ARG VLLM_VERSION=0.33.0
## The vendor meta-sdist re-matches the prebuilt PPU wheel at install time from
## the released image's own CUDA_SDK_VER and Python, so the pin must stay aligned
## with the image's vllm+v0.1.0.ppu build and PPU SDK line.
ARG VLLM_OMNI_VERSION=0.33.0+v0.1.0.ppu2.2.1
ARG HGGC_PYPI_INDEX=https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple

FROM gpustack/runner:hggc${HGGC_VERSION}-vllm${VLLM_VERSION} AS vllm
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

ARG TARGETPLATFORM
ARG TARGETOS
ARG TARGETARCH

## Install Omni

ARG VLLM_OMNI_VERSION
ARG HGGC_PYPI_INDEX

ENV VLLM_OMNI_VERSION=${VLLM_OMNI_VERSION}

RUN <<EOF
    # Omni

    # Record the base's headless OpenCV before the install may pull the GUI
    # opencv-python over the same site-packages/cv2/ tree.
    CV2_HEADLESS_VER="$(pip show opencv-python-headless 2>/dev/null | awk '/^Version:/{print $2}' || true)"

    # Install the T-Head PPU vLLM Omni from the vendor index. Its sdist matches
    # the prebuilt PPU wheel from the image's own environment (CUDA_SDK_VER,
    # Python, Ubuntu release), so the vendor index also serves the wheel's
    # dependency closure. Build without isolation against the venv's own
    # setuptools/wheel, which the image already ships.
    pip install --no-build-isolation \
        --index-url "${HGGC_PYPI_INDEX}" \
        "vllm_omni==${VLLM_OMNI_VERSION}"

    # Deduplicate OpenCV:
    # vllm_omni's cosmos-guardrail pulls GUI opencv-python (Qt5/libGL.so.1)
    # into the same site-packages/cv2/ directory owned by vLLM's
    # opencv-python-headless. Purge GUI OpenCV and restore the base's
    # headless wheel in this same layer so Qt5 libs never land in the image.
    if pip show opencv-python >/dev/null 2>&1 || pip show opencv-contrib-python >/dev/null 2>&1; then
        if [[ -z "${CV2_HEADLESS_VER}" ]]; then
            echo "[ERROR]: opencv-python-headless not found in base image; refusing to install unpinned opencv-python-headless" >&2
            exit 1
        fi
        CV2_LOCATIONS=()
        while IFS= read -r cv2_loc; do
            if [[ -n "${cv2_loc}" ]]; then
                CV2_LOCATIONS+=("${cv2_loc}")
            fi
        done < <(
            pip show opencv-python opencv-contrib-python opencv-python-headless 2>/dev/null \
                | sed -n 's/^Location:[[:space:]]*//p' \
                | sort -u
        )
        if [[ "${#CV2_LOCATIONS[@]}" -eq 0 ]]; then
            echo "[ERROR]: Failed to resolve OpenCV install location for deduplication" >&2
            exit 1
        fi
        pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless || true
        for cv2_loc in "${CV2_LOCATIONS[@]}"; do
            rm -rf "${cv2_loc}"/cv2 "${cv2_loc}"/opencv_python*.libs "${cv2_loc}"/opencv_contrib_python*.libs
        done
        pip install --no-deps \
            --index-url "${HGGC_PYPI_INDEX}" \
            "opencv-python-headless==${CV2_HEADLESS_VER}"
    fi

    # Review
    pip show vllm_omni
    # Fail the build if the GUI OpenCV variant still shadows the headless one.
    if pip show opencv-python >/dev/null 2>&1 || pip show opencv-contrib-python >/dev/null 2>&1; then
        echo "[ERROR]: GUI OpenCV distribution detected; expected opencv-python-headless only" >&2
        exit 1
    fi

    # Cleanup
    rm -rf /var/tmp/* \
        && rm -rf /tmp/*
EOF

## Patch

RUN --mount=type=bind,target=/workspace,rw <<EOF
    # Patch

    tree -hs /workspace/patches
    # The omni guard patch keeps one image serving both plain vllm and omni
    # mode: upstream vllm_omni monkey-patches every loaded vllm module at
    # import time through its vllm.general_plugins entry point, which breaks
    # non-omni serving unless the patch gates it on --omni in argv.
    SITE_PACKAGES="$(pip show vllm_omni | sed -n 's/^Location:[[:space:]]*//p')"
    (cd "${SITE_PACKAGES}" \
        && for f in /workspace/patches/vllm_omni/*.patch; do patch -p1 < "$f" || exit 1; done)
    # Fail the build rather than ship an image whose ray still refuses
    # split-container drivers: patch exit status plus the marker grep cover
    # application and the restored fallback in one step.
    SITE_PACKAGES="$(pip show ray | sed -n 's/^Location:[[:space:]]*//p')"
    (cd "${SITE_PACKAGES}" \
        && for f in /workspace/patches/ray/*.patch; do patch -p1 < "$f" || exit 1; done \
        && grep -q "ray-project/ray#61029" ray/_private/services.py)
EOF

## Postprocess

RUN <<EOF
    # Postprocess

    # Review
    # vLLM lives in the /opt/vllm/.venv virtual environment ahead of the
    # system Python on PATH.
    uv pip tree \
        --python "$(command -v python3)" \
        --package vllm \
        --package vllm-omni \
        --package ray \
        --package flash-attn \
        --package torch
EOF

## Entrypoint

WORKDIR /
ENTRYPOINT [ "tini", "--" ]
