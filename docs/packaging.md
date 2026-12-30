# Packaging

This guide describes how GPUStack runner images are built: which file defines a service, how the
build matrix expands, how single-platform images are promoted to a multi-platform tag, and where
the recorded evidence for each image comes from.

Most steps below run in the `Pack` workflow (`.github/workflows/pack.yml`). `make package` covers
local image builds only.

## Service file ownership

Each accelerated backend owns its own directory under `pack/`, for example `pack/cuda/` or
`pack/cann/`. A service is defined by a file named `Dockerfile.{service}` (or
`Dockerfile.{service}.{flavor}` when a backend variant requires an OS-specific recipe, such as
`pack/cann/Dockerfile.vllm.openeuler`):

```text
pack/{backend}/Dockerfile.{service}[.{flavor}]
```

`pack/resolve_dockerfile.sh` resolves a `(backend, service)` pair and optional `flavor`
(`^[a-z0-9][a-z0-9_-]*$`) to exactly one file. It fails with an error when the flavor is
invalid or the resolved path does not exist — a build never silently falls back to an unrelated
service or unsuffixed recipe.

### Selected stage and historical exception

The build target is the service name, so `pack/{backend}/Dockerfile.{service}[.{flavor}]` must
define a stage of that name. That stage is the final image for the service, and `make package`
passes it to `docker buildx build --target`.

There is one historical exception. For an explicitly requested post operation without a `flavor`,
the resolver first looks under `pack/.post_operation/<operation>/`. If
`pack/.post_operation/<operation>/<backend>/Dockerfile.<service>` is absent, the combined filename
`pack/.post_operation/<operation>/<backend>/Dockerfile` is accepted as a fallback. When a
`flavor` is set, the historical combined `Dockerfile` fallback never applies: the matching
`Dockerfile.{service}.{flavor}` must exist or resolution fails.

The rule lives in one place — the resolver — so both the matrix expansion and the build read
the same decision:

```sh
pack/resolve_dockerfile.sh <pack directory> <backend> <service> [post operation] [flavor]
```

## Build matrix

`pack/matrix.yaml` is the source of the build matrix. Each rule names a `backend`, the
`services` it supports, and optional `flavor`, per-platform `platforms`, and build `args`.
CUDA/VoxBox and CANN/MindIE have explicit rules for their existing published runtime and platform combinations.

`pack/expand_matrix.sh` turns those rules into concrete build jobs:

1. Rules are filtered by backend and by the requested target service.
2. Each rule resolves its own Dockerfile (passing its `flavor` when set) and merges that file's
   `ARG` defaults under the rule `args` (and any `INPUT_ARGS`) without leaking across rules.
3. Rule-level vendor policies (`preserve_base_layers` and `squash`) and `base_image` are
   derived from the rule's `backend`, `args`, and `post_operation`.
4. Backend and service versions are split into major/minor components for tag construction.
5. Each surviving rule becomes one job per requested platform, carrying `flavor` (`""` when unset),
   `preserve_base_layers`, `squash`, and `base_image` so both `Pack` and `make package` pass
   consistent settings to `pack/resolve_dockerfile.sh` and the build steps.

The tag is assembled from those parts, following the naming convention: a backend version with
its patch dropped, an optional backend variant, and the service with its full version. A `-dev`
suffix is appended unless the expansion is for a release. Everything is lowercased.

`make package` consumes the expanded jobs directly. Each job builds with
`--platform {platform}` and tags `{namespace}/{repository}:{platform_tag}`, with a buildx
builder named `gpustack` that supports emulation for foreign platforms.

When switching an existing tag's base OS (such as migrating CANN `950` tags from Ubuntu to
openEuler), dispatch `Pack` with `with_cache=false` so stale Ubuntu build-cache layers in
`runner-build-cache` are not reused on the first openEuler build.

### Matrix vendor policy (5-key schema)

`pack/matrix.yaml` retains a strict 5-key rule schema (`backend`, `services`, `flavor`,
`platforms`, `args`) so primary `.auto-sync/` validation remains isolated from external vendor
extensions. External vendor services (`hggc`, `dtk`, `musa`) use separate per-service rules
(`vllm` and `sglang`) referencing public upstream `*_BASE_IMAGE` tags or digests; `-vanilla`
intermediate tags are retired from active external vendor rules.

`pack/expand_matrix.sh` derives two boolean policy fields and `base_image` for every job:

- **Defaults**: `preserve_base_layers=false` and `squash=false` for primary backends (`cuda`,
  `rocm`, `cann`) and for any `post_operation` run; `preserve_base_layers=true` and
  `squash=true` for active external vendors on standard builds.
- **Control overrides in `args:`**: `PACK_PRESERVE_BASE_LAYERS=true|false` and
  `PACK_SQUASH=true|false` (strict lowercase `true` or `false` only). `squash` defaults to
  the resolved `preserve_base_layers` value, and `PACK_SQUASH=true` requires
  `preserve_base_layers=true`. Unknown `PACK_*` keys fail expansion, and all `PACK_*` keys
  are stripped from Docker `--build-arg` inputs before invoking BuildKit.
- **Base image resolution**: `base_image` resolves from `${SERVICE_UPPER}_BASE_IMAGE` or
  `${BACKEND_UPPER}_BASE_IMAGE` (failing if both are set to different values, or if
  `base_image` is empty or unsafe when `preserve_base_layers=true`).
- **Base-layer upload vs. selective squash criteria**:
  - **Mandatory base & foreign-layer upload (`PACK_PRESERVE_BASE_LAYERS=true`)**: never disable
    `preserve_base_layers` for external vendor rules. Even when `PACK_SQUASH=false`, `Pack` still
    materializes all upstream base/foreign/URL layers into standard distributable OCI layers,
    pushes them to Docker Hub, and enforces zero foreign layers via `verify-manifest`.
  - **Keep default squash (`PACK_SQUASH=true`)**: use when compressed base size is `< 15 GiB` and
    the upstream image is fragmented (`layer_count >= 20`) or carries foreign/URL layers
    (`foreign_layer_count > 0` or `url_layer_count > 0`).
  - **Opt out with `PACK_SQUASH=false`**: set explicitly in the rule's `args:` when compressed
    base size is `>= 15 GiB` (or uncompressed `> 60 GB`), when the base is already lean
    (`layer_count <= 10` with zero foreign/URL layers), when the base depends on `setcap` /
    `xattr` / hardlink deduplication or shared-base layer reuse, or when `squash-oci` fails or
    increases final size.

## Standalone and bundled Routers

New vLLM Router and native SGLang Router versions are validated per platform
directly against their upstream container image digests. Router discovery records
verified candidates in `pack/router-candidates.json` and promotes digest-verified
mirrors into the standalone router catalog `gpustack_runner/router.py.json`.
GPUStack prefers a standalone image that matches the worker platform and PD recipe.
See [Supported routers](supported-routers.md) and
[release automation](release-automation.md#standalone-router-images).

CUDA and CANN vLLM recipes install their existing bundled `vllm-router` wheel.
SGLang recipes can inherit the older `sglang-router` package from their base
images. Pack records the installed versions for each platform. Standalone
Router releases are discovered independently of these engine builds.

To use the old Gateway, select a published image whose dependency metadata
includes `sglang-router`. For example, use `gpustack/runner:cuda13.0-sglang0.5.22`
with `python3 -m sglang_router.launch_router` in a custom Router backend.

## Native per-platform final-image collection by digest

Dependency metadata is collected on the native runner of each platform, from the final image,
addressed by digest. The receipt is recorded outside the image; it is not embedded in it.

- Each build job records its output with `record-build`, retaining the job identity, the
  attempt, the backend, the service, the platform, and the resulting `image_digest`.
- `collect-record` then runs on the native runner for that platform and produces one receipt
  per platform. Because collection happens natively, the probe reads the real service
  interpreter for that platform rather than emulating it.
- The digest, not the mutable tag, is what the receipt and the later manifest reference. A
  receipt therefore cannot be satisfied by a different image that happens to carry the same
  tag.

A partial rerun keeps the frozen invocation and selects the authoritative attempt per build.
The old receipt for a replaced attempt must be replaced too; duplicates are rejected, and a
stale receipt cannot validate against a replacement digest or attempt.

Collection is deliberately strict about evidence:

- A distribution without `Name` or `Version` metadata fails the probe.
- Two installed distributions normalizing to the same name with different versions fail.
- Enumerating zero distributions fails, because an empty environment is not evidence that a
  service lacks the selected packages.
- Explicitly disabled collection produces status `unknown` and carries no distributions.

## Correct Python environment

The collector must interrogate the interpreter that actually installed the service, not
whatever `python` happens to resolve to. Interpreter selection compares Python *environments*
rather than executable realpaths, because virtual environments commonly symlink one binary
while exposing different distribution metadata:

```text
sys.prefix, sysconfig.get_path("purelib"), sysconfig.get_path("platlib")
```

Candidates are checked in a fixed order: the active `VIRTUAL_ENV`, a known service virtual
environment (`/opt/venv` for ROCm SGLang, which must exist and be executable), then `python` and
`python3` from `PATH`. There is no way to pass an arbitrary interpreter; the known ROCm SGLang
environment is the only fixed one. If two candidates resolve to different identities, collection
fails as ambiguous rather than guessing. If a required environment is missing or no candidate is
usable, it fails as unavailable.

The probe itself reads distribution metadata through `importlib.metadata` without importing
service packages, so measurement cannot trigger package side effects or fail because a service
module is not importable outside its runtime context.

## Prepared and published promotion

This flow runs in `.github/workflows/pack.yml`. `make package` only performs local image builds: it
does not collect receipts or update the catalog, so a local build does not exercise centralized
collection.

Pack changes a support row from `prepared` to `published` only when measured results match its
engine, plugin, runtime, variant, and all declared platforms. This does not verify GPU runtime
compatibility.

1. Freeze. `freeze` binds the repository, the build jobs and the manifest jobs into a context,
   including digests over the parsed context and the mapping. Every later step reads this frozen
   context instead of re-deriving a matrix from artifacts.
2. Build and record. Each platform job retains its own Package output via `record-build`, then
   produces one receipt via `collect-record`.
3. Publish. `publish` validates the complete artifact set against the frozen context before
   creating digest-based manifests. It does not emit a manifest for an image whose evidence is
   missing or inconsistent.
4. Catalog. `catalog` rechecks the published manifests and folds only validated distributions
   into the catalog entry. A mapping alias may be a literal name or a stem pattern ending in
   `-` with one trailing `*`; a pattern matching more than one installed distribution fails the
   fold instead of picking one.
5. Merge. `pack/merge_runner.sh` merges the new entries into `gpustack_runner/runner.py.json` and
   promotes matching rows in the support document. Pack opens a pull request with those changes.

Missing data never means reuse. The merge path refuses to render output from an incomplete set
and refuses a catalog repository that differs from the frozen Pack context. A dedicated
catalog-refresh mode only prunes and discards existing rows and explicitly rejects build
inputs, so it cannot be used to bypass validation of changed images.

Support status is documented separately, including what `prepared` and `published` mean. See
[Support records](support-records.md).

Related: [Dependency metadata](dependency-metadata.md) covers how validated receipts become the
`dependencies` map of a runner entry.

## Unified Pack vendor execution

Primary backends (`cuda`, `rocm`, `cann`) keep direct `FROM` builds in `.github/workflows/pack.yml`
unchanged, with no extra pre-pull, OCI layout rewriting, or squashing.

When `dry_run` is `false` and `matrix.preserve_base_layers` is `true`, `Pack` runs the unified
external vendor pipeline inside the `build` job using `pack/vendor_image.py` and pinned `crane`
(`.github/actions/install-crane`):

1. **Runner disk and cache hygiene**: runs `Maximize Docker Build Space` (including on `8x`
   runners) and leaves `cache_to` empty to avoid multi-GB registry cache writes.
2. **Materialize (`pack/vendor_image.py materialize`)**: pulls the upstream platform base image
   anonymously with retries via `crane pull --format=oci --allow-nondistributable-artifacts`
   (under an empty temporary `DOCKER_CONFIG`), downloads and SHA-256-verifies any missing
   foreign-layer `urls`, rewrites `.foreign.` and `.nondistributable.` mediaTypes to standard
   distributable OCI/Docker mediaTypes, strips `urls`, and exports
   `<base_image>=oci-layout://<dir>@<digest>` to `docker/build-push-action@v7` `build-contexts:`.
3. **Build and pre-record squash (`pack/vendor_image.py squash-oci`)**: when `matrix.squash`
   is `true`, `Package` exports locally (`push: false`, `outputs: type=oci,tar=false,dest=...`)
   instead of pushing directly. `squash-oci` flattens the image to a single layer via Buildx
   `FROM scratch` + `COPY --from`, copies exact OCI runtime `config` JSON fields (`Env`,
   filtered `Labels`, `User`, `WorkingDir`, `Volumes`, `StopSignal`, `Entrypoint`, and standalone
   `Cmd`), pushes once via `crane push`, and outputs the final digest. When `squash` is `false`,
   `Package` pushes directly and supplies its own digest.
4. **Zero-foreign-layer gate (`pack/vendor_image.py verify-manifest`)**: inspects the pushed
   Docker Hub digest via `crane manifest` **before** `Record Package Output`, rejecting any
   manifest layer with `.foreign.`, `.nondistributable.`, or non-empty `urls` (and asserting a
   single layer via `--expected-layers 1` when squashed). `pack/vendor_image.py` reports machine-readable
   failures across exit codes `2` (`invalid_input`), `3` (`auth_denied`), `4`
   (`upstream_unavailable`), `5` (`integrity_violation`), `6` (`foreign_layer_violation`), and
   `7` (`build_or_push_failed`).
5. **Cleanup and digest handoff**: removes temporary OCI directories (`always()`) before
   `Collect Dependencies`, then passes the exact final pushed digest through `record-build` →
   `collect-record` → `publish` → `merge-runner`.

The legacy `.github/workflows/copy.yml` and `.github/workflows/squash.yml` workflows remain intact
as standalone manual utilities outside this automated vendor pipeline.

## Recipe conventions

Start a new recipe with comments describing its packaging steps and build arguments.
Use `ARG` for required and optional build inputs. Mark an intentionally unused required argument as `(PLACEHOLDER)`.
Keep defaults visible to matrix expansion, and redeclare arguments in stages that use them.
Use heredoc syntax for multiline `RUN` commands, following the surrounding recipes.
State compatibility reasons beside the relevant version or patch.

The file is `pack/<backend>/Dockerfile.<service>[.<flavor>]`, with the backend directory as its build context.
For example, CANN `950` (`A5`) vLLM rules set `flavor: "openeuler"` and build from
`pack/cann/Dockerfile.vllm.openeuler`, while `a3`, `910b`, and `310p` stay on Ubuntu
`pack/cann/Dockerfile.vllm`.
Define the service's named final target and preserve its runtime ancestry, platform branches, and entrypoint.
Active recipes do not require dependency-probe arguments, shared mounts, embedded metadata, or export stages.
Pack collects dependencies from the final image through the central collector.

### Thin external vendor recipes

Active external vendor recipes (`pack/hggc/Dockerfile.{vllm,sglang}`,
`pack/dtk/Dockerfile.{vllm,sglang}`, and `pack/musa/Dockerfile.{vllm,sglang}`) follow a minimal
contract without the legacy `runtime` apt/GCC/CMake/Python-buildkit stages, `uv`, or `tree`:

- **Syntax and static `tini`**: start with `# syntax=docker/dockerfile:1`, fetch `tini-static-{amd64,arm64}`
  (`v0.19.0`) in a pinned `FROM --platform=$BUILDPLATFORM alpine:3.21 AS tini-fetch` stage with
  SHA-256 verification (failing closed on checksum mismatch or unsupported `TARGETARCH`), copy
  `/tini` to `/usr/local/bin/tini`, and set `ENTRYPOINT [ "tini", "--" ]`.
- **Python alignment**: ensure `python` exists on `PATH` (symlinking `python3` if needed) and
  verify `python` and `python3` report identical `[sys.prefix, purelib, platlib]` identities so
  `pack/collect_dependencies.py` (`SELECT_INTERPRETER`) never fails with ambiguous environments.
- **Passthrough services** (`hggc/sglang`, `dtk/sglang`, `musa/vllm`, `musa/sglang`): add only
  static `tini`, Python alignment, and required runtime `ENV` variables over the public vendor base.
- **Thin Python 3 overlays**:
  - `pack/hggc/Dockerfile.vllm`: installs PPU `vllm_omni` (`VLLM_OMNI_VERSION`) and `cache-dit`
    (`VLLM_CACHE_DIT_VERSION`) from `HGGC_PYPI_INDEX`, verifies `vllm_omni` `METADATA` declares
    `cache-dit==` before filtering it out in favor of the PPU `cache-dit` pin, deduplicates GUI
    OpenCV packages back to the base image's `opencv-python-headless` version, and applies patches
    under `pack/hggc/patches/{vllm_omni,ray}/`.
  - `pack/dtk/Dockerfile.vllm`: removes internal-only vendor `/root/.pip/pip.conf` and
    `/etc/pip.conf` if present without mutating preinstalled DTK Python wheels.

### ROCm vLLM runtime lines

The vLLM matrix includes ROCm 7.2.3 and ROCm 10.0.0 on `linux/amd64`.
The latter selects `vllm/vllm-openai-rocm:v0.33.0-rocm100`.

ROCm 10 uses the TheRock pip SDK. Preserve the base image's `ROCM_PATH`,
`HIP_PATH`, compiler path, and library paths; derive `ROCM_HOME` from that SDK
instead of forcing `/opt/rocm`. Unless `ROCM_ARCHS` overrides it, LMCache and
Omni use the base image's `PYTORCH_ROCM_ARCH`. The legacy runtime retains its
existing compiler targets. These choices follow the
[vLLM 0.33.0 base recipe](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/docker/Dockerfile.rocm_base).

LMCache remains at 0.5.6 to preserve the cross-image protocol, and Omni keeps
the vLLM 0.33.0-aligned source pin. The Mooncake 0.3.13.post1 wheel requires
`libamdhip64.so.7` and `libhsa-runtime64.so.1`; TheRock 10.0 provides those
library names. CuPy and ONNX Runtime also reference legacy ROCm library names.
Matching names do not prove ABI compatibility.

Inspect the published ROCm 10 image by digest on a Linux amd64 Docker host.
Verify actual dependency versions and native library loading before testing
inference or transfers on the target hardware. ONNX Runtime's ROCm provider
initialization and Omni's platform detection require a visible AMD GPU;
a container without GPU access cannot validate those paths. Pack's dependency
collection records installed package metadata; it does not establish GPU
runtime compatibility.

## Adding a backend or service

For a new backend, create its directory under `pack/` and one `Dockerfile.<service>` per supported service.
For a new service on an existing backend, add its own service file in that backend directory.
Do not extend a combined active Dockerfile.

1. Add supported combinations, platform coverage, variants, and argument overrides to `pack/matrix.yaml`.
2. Review backend choices in `.github/workflows/pack.yml`, `prune.yml`, and `discard.yml`.
   Add new backend choices where needed. Add new service target choices to Pack.
3. Update `_RE_DOCKER_IMAGE` in `gpustack_runner/runner.py` when the new backend or service needs parser support.
4. Review `pack/dependencies.json` for packages that determine engine startup or compatibility.
   Keep separate keys for packages that coexist or use incomparable versions; see [Dependency metadata](dependency-metadata.md).
5. Add explicit `prepared` support records with the intended platforms in [Support records](support-records.md).
6. Add behavior tests for image parsing, recipe selection, matrix expansion, and relevant dependency behavior.
   Run `uv run pytest tests/gpustack_runner tests/pack` and `uv run mkdocs build --strict`.

### Behavior test conventions

Behavior tests assert the rule, not the wording or the live state.

- Build or pin the precondition state a rule needs inside the test. Do not read the live
  catalog, proposal statuses, or support-record versions as a fixture: auto-sync rewrites
  that state on every sync, and a test that tracks it fails on a legitimate update.
- Match assertions on a short, stable phrase that names the rule — for example
  `requires at least one 'prepared' or 'published' row` — never a full sentence that
  embeds versions, backend names, or other values a sync legitimately changes.
- Smoke checks that validate the current tree stay allowed: they stay green across
  legitimate syncs and fail only on a real inconsistency.

Maintainers review the source changes before Pack builds and collects the new images.
Local build success alone does not establish catalog measurement, published support, or GPU runtime compatibility.
