# Spec: Thin Vendor Runners, Auto Sync Unsure, and Unified Auto Gate

Status: Shipped
Type: Feature

## Summary

Replace the manual multi-workflow vendor image pipeline (`Copy` to `-vanilla`, manual `Squash`, and heavy `runtime` Dockerfiles) with one unified downstream `Auto Gate` + `Pack` flow and an independent `Auto Sync Unsure` discovery workflow. This addresses [gpustack/gpustack#6666](https://github.com/gpustack/gpustack/issues/6666) for T-Head PPU (`hggc`) and Hygon DTK (`dtk`), and extends the same model to Moore Threads MUSA (`musa`) and future public vendor backends. Both `Auto Sync` and `Auto Sync Unsure` only update `pack/` declarations and `prepared` support records without writing to Docker Hub. After human merge, `Auto Gate` dispatches `Pack` according to `pack/` policy (applying local OCI foreign-layer materialization and opt-out squashing for external vendors while leaving `cuda`/`rocm`/`cann` unchanged) and runs bounded build-repair loops on failures.

## Motivation

### Goals

- Keep non-primary vendor runner versions current through automated, reviewable pull requests from public vendor sources (`hggc` PPU, `dtk` Hygon, `musa` Moore Threads).
- Separate repository proposal generation (`Auto Sync` and `Auto Sync Unsure`) from post-merge execution (`Auto Gate` + `Pack`), so discovery workflows never hold Docker Hub write credentials.
- Unify downstream build, base-layer preservation, dependency measurement, catalog promotion, and bounded failure repair across primary backends (`cuda`, `rocm`, `cann`) and active external vendor backends (`hggc`, `dtk`, `musa`).
- Eliminate `-vanilla` intermediate images and the duplicated 250-line `runtime` stage from active vendor Dockerfiles, installing only a SHA-256-verified static `tini`, Python interpreter alignment, and optional service-specific overlays.
- Guarantee every published external vendor image retains all base layers on Docker Hub with zero foreign or non-distributable layer references, so user clusters never call back to vendor registries at deployment time.
- Measure success by concrete checks:
  - `Auto Sync Unsure` discovers public releases from configured vendor sources (including `hggc/vllm` companion verification against `pkg.flytiger-eco.com`), verifies anonymous reachability, platform, and digest via `crane`, and opens per-backend review PRs updating `pack/` and `prepared` rows in [docs/support-records.md](../docs/support-records.md).
  - Merging an `auto-sync-unsure/*` PR triggers [auto-gate.yml](../.github/workflows/auto-gate.yml) (`dispatch-pack`), which extracts affected `(backend, target)` slices and dispatches [pack.yml](../.github/workflows/pack.yml) with `loopwright_chain:`.
  - Unified `Pack` applies local OCI base-layer materialization (`crane pull --format=oci --allow-nondistributable-artifacts` + `oci-layout://` Buildx context), pre-record opt-out squashing with exact OCI config preservation, static `tini`, optional thin overlays, and a zero-foreign-layer manifest gate before `record-build` for external vendor rules, while keeping `cuda`/`rocm`/`cann` base handling unchanged.
  - Failed `loopwright_chain:` vendor `Pack` runs trigger bounded `Auto Gate` repair (up to `maxRepairIterations: 3`) for editable recipe/matrix issues and settle cleanly as `blocked` on unfixable external or protected-file failures.
  - Offline test suites (`tests/gpustack_runner`, `tests/pack`), both static validators (`.auto-sync/checks/validate_candidate.sh` and `.auto-gate/checks/validate_repair.sh`), workflow lint, and `mkdocs build --strict` pass.

### Non-Goals

- No changes to the primary `Auto Sync` workflow ([auto-sync.yml](../.github/workflows/auto-sync.yml)), its Loopwright strict offline sandbox ([.auto-sync/taskpack.yaml](../.auto-sync/taskpack.yaml)), `.auto-sync/checks/validate_candidate.py`, or `cuda`/`rocm`/`cann` base-image handling.
- No onboarding of Kunlunxin (`baidu/vLLM-Kunlun` / `xre`) in this iteration. Upstream currently publishes source releases and a community base build image rather than official prebuilt inference images; defer `xre` until official public engine images exist.
- No automated downloading, mirroring, or redistribution of non-public or credential-gated vendor images (such as private MetaX MACA or Iluvatar CoreX portals).
- No removal of legacy utility workflows ([copy.yml](../.github/workflows/copy.yml) and [squash.yml](../.github/workflows/squash.yml)); retain both as manual utilities outside the automated vendor pipeline.
- No modification or deletion of existing published vendor entries in [gpustack_runner/runner.py.json](../gpustack_runner/runner.py.json) or historical rows in [docs/support-records.md](../docs/support-records.md).
- No automatic PR merging, unattended image publication before human merge, or GPU runtime verification in CI.

## Proposal

Adopt a **four-stage unified architecture**:

1. **Git-only upstream proposals (`Auto Sync` and `Auto Sync Unsure`)**:
   - Keep [auto-sync.yml](../.github/workflows/auto-sync.yml) unchanged for `cuda`, `rocm`, and `cann`.
   - Add an independent workflow `.github/workflows/auto-sync-unsure.yml` (display name `Auto Sync Unsure`) backed by a declarative vendor source catalog (`pack/unsure_sources.yaml`).
   - `Auto Sync Unsure` fetches public vendor release sources, extracts candidate images, verifies `hggc/vllm` companion packages (`vllm-omni` and `cache-dit`) against `https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple/` safely as read-only data, verifies anonymous pullability, `linux/amd64` platform, immutable `@sha256:...` digest, layer count, and foreign-layer presence via `crane` (using an empty temporary `DOCKER_CONFIG`), and opens per-backend `auto-sync-unsure/<backend>` PRs updating `pack/` declarations and `prepared` rows in [docs/support-records.md](../docs/support-records.md).
   - Neither `Auto Sync` nor `Auto Sync Unsure` pushes images or holds Docker Hub write credentials.

2. **Thin vendor recipes and 5-key matrix policy (`pack/matrix.yaml`, `pack/<backend>/Dockerfile.<service>`)**:
   - Split `dtk` and `hggc` rules in [pack/matrix.yaml](../pack/matrix.yaml) into separate per-service rules (`vllm` and `sglang`) so a `vllm`-only bump never triggers an unnecessary `sglang` rebuild.
   - Keep [pack/matrix.yaml](../pack/matrix.yaml) strictly within its existing five rule keys (`backend`, `services`, `flavor`, `platforms`, `args`) so primary [.auto-sync/checks/validate_candidate.py](../.auto-sync/checks/validate_candidate.py) passes untouched. Derive `preserve_base_layers` and `squash` defaults in [pack/expand_matrix.sh](../pack/expand_matrix.sh) (`false` for `cuda`/`rocm`/`cann`, `true` for external vendors) and honor explicit boolean `PACK_SQUASH=true|false` and `PACK_PRESERVE_BASE_LAYERS=true|false` entries inside `args:`.
   - Remove the ~250-line `runtime` stage (apt toolsets, GCC, CMake, C/Python buildkits) and all `uv`/`tree` invocations from active `hggc`, `dtk`, and `musa` Dockerfiles.
   - Standardize every active vendor image on a minimal contract: copy a SHA-256-verified static `tini` binary from a pinned BuildKit helper stage (no `apt-get` or `curl` inside vendor rootfs) with `ENTRYPOINT ["tini", "--"]`, align `python` and `python3` to the same environment for [pack/collect_dependencies.py](../pack/collect_dependencies.py) `SELECT_INTERPRETER`, and keep only verified service-specific `ENV` variables or thin overlays (`hggc/vllm` for `vllm_omni`, `cache-dit`, OpenCV dedup, and `vllm_omni`/`ray` patches; `dtk/vllm` for `pip.conf` cleanup, conditional DTK `lmcache`, `numpy==1.26.4`, and `nixl*` cleanup via `python3 -m pip`).
   - Declare public upstream `*_BASE_IMAGE` references directly in [pack/matrix.yaml](../pack/matrix.yaml), retiring `-vanilla` tags from all active public vendor rules.

3. **Unified post-merge orchestration and bounded repair (`Auto Gate`)**:
   - Extend [auto-gate.yml](../.github/workflows/auto-gate.yml) (`dispatch-pack` and `repair-pack`), [.auto-gate/taskpack.yaml](../.auto-gate/taskpack.yaml), [.auto-gate/checks/validate_repair.py](../.auto-gate/checks/validate_repair.py), and [.auto-gate/instructions.md](../.auto-gate/instructions.md) to cover merged `auto-sync-unsure/*` PRs and active vendor paths (`pack/hggc/**`, `pack/dtk/**`, `pack/musa/**`).
   - On PR merge, `Auto Gate` derives affected `(backend, target)` slices via [.auto-gate/scripts/extract_pack_slices.py](../.auto-gate/scripts/extract_pack_slices.py) and dispatches `Pack` with `loopwright_chain:`. Both `Auto Gate`-dispatched and manual `Pack` runs expand the same per-rule policy from `pack/matrix.yaml` via `expand_matrix.sh` so behavior never diverges.
   - On failed or timed-out `loopwright_chain:` `Pack` runs, `Auto Gate` (`repair-pack`) inspects staged logs and opens bounded `loopwright/repair/*` PRs (up to `maxRepairIterations: 3`, `maxRepairPrsPer24h: 6`) for editable recipe/matrix/patch defects, settling immediately as `blocked` for external registry outages, auth errors, unverified vendor PyPI pins, or protected-file failures.

4. **Unified execution, OCI base-layer materialization, pre-record squash, and catalog promotion (`Pack`)**:
   - Primary backends (`cuda`, `rocm`, `cann`): keep direct `FROM` builds unchanged, with zero extra pre-pull, materialization, or squashing.
   - External vendor backends (`hggc`, `dtk`, `musa`):
     1. Run disk cleanup (`Maximize Docker Build Space`) and disable `cache_to` to avoid 3×30 GB registry cache bloat on `8x` runners.
     2. Pull the upstream platform image anonymously with retries via `crane pull --format=oci --allow-nondistributable-artifacts` into a local OCI layout (`pack/vendor_image.py materialize`), fetch any missing foreign-layer `urls` with SHA-256 verification, rewrite `.foreign.`/`.nondistributable.` descriptors to standard distributable OCI layer mediaTypes and strip `urls`, and feed that layout into BuildKit (`docker/build-push-action@v7`) via `build-contexts: <base-ref>=oci-layout://...`.
     3. When `squash: true`, export the thin build to a local OCI archive (`push: false`), flatten via Buildx `FROM scratch` + `COPY --from` and copy exact OCI `config` JSON fields (`Env`, safe `Labels`, `User`, `WorkingDir`, `Volumes`, `StopSignal`, `Entrypoint`, and standalone `Cmd`) onto the squashed OCI layout (`pack/vendor_image.py squash-oci`), then push once via `crane push` and capture the final digest.
     4. Run the mandatory `crane manifest` zero-foreign-layer self-containment gate (`pack/vendor_image.py verify-manifest`) on the pushed Docker Hub digest **before** `Record Package Output`, clean up temporary OCI directories before `Collect Dependencies`, and pass that exact final digest through `record-build` → `collect-record` → `publish` → `merge-runner`.
   - Retain the existing digest-bound [pack/collect_dependencies.py](../pack/collect_dependencies.py) probe, [pack/promote_support.py](../pack/promote_support.py) promotion (extended for vendor local versions and consistent `major.minor` runtime matching), and [pack/merge_runner.sh](../pack/merge_runner.sh) catalog update.

### User Stories

#### Story 1

As a runner maintainer, I want `Auto Sync Unsure` to monitor public PPU, DTK, and MUSA sources (including PPU `vllm-omni` and `cache-dit` compatibility on `pkg.flytiger-eco.com`) and open verified `auto-sync-unsure/<backend>` PRs updating `pack/` and `prepared` support records, so that I stop tracking vendor docs manually while keeping sync workflows free of Docker Hub write credentials.

#### Story 2

As a runner maintainer, I want `Auto Gate` to dispatch unified `Pack` automatically after I merge an `auto-sync-unsure/*` PR and run bounded repair on editable build failures, so that vendor builds follow the same automated post-merge lifecycle as `cuda`, `rocm`, and `cann`.

#### Story 3

As a runner maintainer, I want unified `Pack` to materialize external base layers (including foreign layers) into `docker.io/gpustack/runner:<tag>` with pre-record opt-out squashing for external vendors while leaving `cuda`/`rocm`/`cann` base handling untouched, so that I stop running manual `-vanilla` copy and squash workflows without adding overhead to primary backends.

#### Story 4

As a runner maintainer, I want passthrough vendor services (such as most SGLang and MUSA images) to add only static `tini`, Python interpreter alignment, and minimal `ENV` settings while services like PPU vLLM and DTK vLLM keep only a thin overlay, so that vendor OS or Python changes stop breaking 250-line `runtime` buildkit stages.

#### Story 5

As a GPUStack operator deploying on PPU, DTK, or MUSA nodes, I want cataloged runner images in `gpustack_runner/runner.py.json` to carry measured dependency metadata, reliable `tini` signal handling, and self-contained Docker Hub layers, so that clusters start reliably without calling external vendor registries.

### Core Features & Acceptance Criteria

1. **Thin vendor recipe contract (static `tini`, Python alignment, and optional overlay).**
   - Remove the `runtime` apt/GCC/CMake/Python-buildkit stages and all `uv`/`tree` invocations from active vendor recipes ([pack/hggc/Dockerfile.vllm](../pack/hggc/Dockerfile.vllm), [pack/hggc/Dockerfile.sglang](../pack/hggc/Dockerfile.sglang), [pack/dtk/Dockerfile.vllm](../pack/dtk/Dockerfile.vllm), [pack/dtk/Dockerfile.sglang](../pack/dtk/Dockerfile.sglang), [pack/musa/Dockerfile.vllm](../pack/musa/Dockerfile.vllm), [pack/musa/Dockerfile.sglang](../pack/musa/Dockerfile.sglang)).
   - Supply SHA-256-verified static `tini` from a pinned BuildKit helper stage (same SHA-256 verification principle as [pack/cann/Dockerfile.vllm.openeuler](../pack/cann/Dockerfile.vllm.openeuler), requiring neither `apt-get` nor `curl` inside the vendor rootfs) with `ENTRYPOINT ["tini", "--"]`.
   - Align `python` and `python3` environments using the `pack/cann/Dockerfile.vllm.openeuler` check so [pack/collect_dependencies.py](../pack/collect_dependencies.py) `SELECT_INTERPRETER` never fails with ambiguous environments.
   - Preserve required service-specific overlays and patches:
     - `hggc/vllm`: `vllm_omni`, `cache-dit`, OpenCV deduplication, and `vllm_omni`/`ray` patches (replacing `tree` with pure shell and applying unified diffs without relying on `apt-get`).
     - `dtk/vllm`: `/root/.pip/pip.conf` and `/etc/pip.conf` removal, pre-`FROM` `ARG DTK_PYPI_INDEX=""` with guarded `lmcache` install, `numpy==1.26.4` ABI pin, and `nixl*` cleanup via `python3 -m pip`.
     - Passthrough services (`hggc/sglang`, `dtk/sglang`, `musa/vllm`, `musa/sglang`): base image + static `tini` + Python alignment + minimal required runtime `ENV` only.
   - **Acceptance**:
     - Recipe stage tests confirm passthrough vendor recipes verify static `tini` SHA-256, align `python`/`python3`, and invoke neither `apt-get`, `gcc`, `cmake`, `uv`, nor `tree`.
     - Overlay tests confirm `hggc/vllm` and `dtk/vllm` retain their required install, deduplication, `pip.conf` cleanup, and patch assertions without `uv`.
     - A corrupted `tini` checksum or unsupported `TARGETARCH` fails the build stage.

2. **Unified `Pack` OCI base-layer materialization, pre-record opt-out squash, and zero-foreign-layer gate.**
   - Split `dtk` and `hggc` in [pack/matrix.yaml](../pack/matrix.yaml) into per-service rules (`vllm` and `sglang`) and remove `-vanilla` tag references from active public vendor rules. Keep the existing 5-key rule schema (`backend`, `services`, `flavor`, `platforms`, `args`).
   - In [pack/expand_matrix.sh](../pack/expand_matrix.sh), derive `preserve_base_layers` (`false` for `cuda`/`rocm`/`cann`, `true` for external vendors) and `squash` (defaulting to `preserve_base_layers`), honor strict boolean `PACK_SQUASH=true|false` and `PACK_PRESERVE_BASE_LAYERS=true|false` inside `args:`, strip `PACK_*` control args from Docker `--build-arg`, and emit `preserve_base_layers`, `squash`, and resolved `base_image` on each `build_jobs` entry.
   - In [pack.yml](../.github/workflows/pack.yml), when `dry_run == false` and `matrix.preserve_base_layers == true`:
     1. Run `Maximize Docker Build Space` (including on `8x` runners) and disable `cache_to`.
     2. Run `pack/vendor_image.py materialize` using pinned `crane` ([install-crane](../.github/actions/install-crane/action.yml)) with retries and an empty temporary `DOCKER_CONFIG` to pull `--format=oci --allow-nondistributable-artifacts`, fetch and SHA-256-verify any missing foreign-layer `urls`, rewrite `.foreign.`/`.nondistributable.` mediaTypes to distributable and strip `urls`, and pass `${BASE_IMAGE}=oci-layout://<dir>@<digest>` in `build-contexts:`.
     3. When `matrix.squash == true`, export `Package` locally (`push: false`, `outputs: type=oci,dest=...`), run `pack/vendor_image.py squash-oci` to flatten via Buildx `FROM scratch` + `COPY --from` and copy exact OCI `config` JSON (`Env`, safe `Labels`, `User`, `WorkingDir`, `Volumes`, `StopSignal`, `Entrypoint`, and standalone `Cmd`), push once via `crane push`, and record the final pushed digest.
     4. Run `pack/vendor_image.py verify-manifest` via `crane manifest` on the final pushed digest **before** `Record Package Output`, rejecting any layer carrying `.foreign.`, `.nondistributable.`, or non-empty `urls`.
     5. Delete temporary OCI directories before `Collect Dependencies`, then pass that exact final digest into `record-build` → `collect-record` → `publish` → `merge-runner`.
   - For `cuda`, `rocm`, and `cann`, `Pack` skips materialization and squashing and preserves existing build behavior unchanged.
   - **Acceptance**:
     - Matrix expansion tests verify `cuda`/`rocm`/`cann` jobs default to `preserve_base_layers=false` and `squash=false`, external vendor jobs default to `preserve_base_layers=true` and `squash=true`, explicit `PACK_SQUASH=false` opt-out is honored, invalid booleans fail closed, and `@sha256:...` / `:5443` quoting passes `expand_matrix.sh` and `collect_dependencies.py freeze`.
     - Offline `pack/vendor_image.py` tests pass with local HTTP foreign-layer blobs, verify exact OCI config fidelity across special `Env`/`Label`/`StopSignal`/`Cmd` cases, and reject manifests containing `.foreign.`, `.nondistributable.`, or non-empty `urls`.
     - End-to-end digest continuity tests confirm `record-build` binds the final post-squash pushed digest and passes `collect_dependencies.py publish` and `catalog`.

3. **Public-only policy, `-vanilla` retirement, and retention of manual `copy.yml` and `squash.yml`.**
   - Active vendor recipes and `Auto Sync Unsure` accept only publicly pullable images without authentication credentials.
   - Retire `-vanilla` tags from all active public vendor pipelines. Retain [copy.yml](../.github/workflows/copy.yml) and [squash.yml](../.github/workflows/squash.yml) unchanged as manual utilities outside the automated flow.
   - **Acceptance**:
     - Validation rejects any `Auto Sync Unsure` proposal or `Auto Gate` repair referencing `-vanilla` tags, private registry credentials, or an image that fails anonymous `crane` verification.
     - Existing published `maca` and `corex` entries in [gpustack_runner/runner.py.json](../gpustack_runner/runner.py.json) remain intact and readable by `gpustack_runner.list_runners()`.

4. **Independent `Auto Sync Unsure` workflow, initial public vendor sources, and PPU PyPI companion verification.**
   - Add `.github/workflows/auto-sync-unsure.yml` (`name: Auto Sync Unsure`) with `schedule` and `workflow_dispatch` (including `dry-run` and optional `backend` filter), opening per-backend PRs on `auto-sync-unsure/<backend>` branches so filtered runs never overwrite other pending vendor PRs.
   - Configure initial public vendor sources declaratively in `pack/unsure_sources.yaml` with per-vendor allowed registry host/namespace regexes:
     - **T-Head PPU (`hggc`)**: Alibaba Cloud Lingjun PPU image release notes (`https://help.aliyun.com/en/document_detail/3172891.html`) -> public ACR images (`egslingjun-registry...`), deterministic `HGGC_VERSION` resolution from `crane config` env / explicit PPU-SDK mapping (failing closed to `blocked` on unknown SDK lines), plus read-only PEP 503 verification against `https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple/` for `hggc/vllm`.
     - **Hygon DTK (`dtk`)**: `HYGON-AI/inference-cookbook-das` `docs/model-deployment/docker_images.md` (`https://github.com/HYGON-AI/inference-cookbook-das/blob/main/docs/model-deployment/docker_images.md`) -> public SourceFind Harbor images (`harbor.sourcefind.cn:5443/hcu/admin/base/...`). When `dtk/vllm` has no configured public `DTK_PYPI_INDEX` to verify `lmcache`, mark `dtk/vllm` `blocked` for human pin confirmation while allowing `dtk/sglang` to proceed.
     - **Moore Threads MUSA vLLM (`musa/vllm`)**: `MooreThreads/vllm-musa` GitHub Releases (`https://github.com/MooreThreads/vllm-musa`) -> public MThreads registry images (`registry.mthreads.com/mcconline/inference/vllm/...`).
     - **Moore Threads MUSA SGLang (`musa/sglang`)**: MThreads SGLang-MUSA Release Notes (`https://docs.mthreads.com/sglang-musa/sglang-musa-doc-online/releasenotes`) -> public MThreads registry images filtered strictly to the **`Intel/AMD`** CPU platform row (excluding `Hygon` CPU rows and model-specific side tags unless explicitly enabled).
   - For `hggc/vllm` companion verification on `pkg.flytiger-eco.com`:
     - Parse PEP 503 simple index HTML (`vllm-omni` and `cache-dit`) strictly as data via stdlib `html.parser` (HTTPS-only, timeout/size-capped; **never** invoke `pip` or execute sdist `setup.py`).
     - Match `vllm-omni` on **both** `Version(ver).public == candidate_vllm_version` and the candidate image's PPU SDK suffix (`ppu<X.Y.Z>`), match `cache-dit` on the same `ppu<X.Y.Z>` line, and inspect archive `PKG-INFO`/`METADATA` read-only with strict member-size caps to verify companion compatibility (modeling the intentional `cache-dit==` override in `pack/hggc/Dockerfile.vllm`).
     - Settle `hggc/vllm` as `blocked` with the exact missing/mismatched companion reason if alignment fails, without blocking `hggc/sglang`.
   - Enforce a deterministic `crane` verification stage on every extracted candidate before writing files:
     - Validate candidate ref against strict allowlist and anchored regex (no leading `-`, no `--insecure`).
     - Confirm anonymous reachability with an empty temporary `DOCKER_CONFIG`, confirm `linux/amd64` platform, and resolve immutable `@sha256:...` digest.
     - Inspect layer count and layer mediaTypes.
     - Deduplicate by `(backend, runtime_major_minor, service, engine_version)` against [docs/support-records.md](../docs/support-records.md) (always writing `major.minor` in `Runtime`) and [gpustack_runner/runner.py.json](../gpustack_runner/runner.py.json), skipping patch-only runtime bumps (e.g. `4.3.2` -> `4.3.3` on unchanged engine version) that would silently overwrite an already-published `major.minor` tag.
   - **Acceptance**:
     - Offline fixture tests cover all four initial vendor source formats, verifying `musa/sglang` selects `Intel/AMD` and rejects `Hygon` CPU entries, and verifying `pkg.flytiger-eco.com` PEP 503 + `METADATA` positive and negative cases without executing untrusted code.
     - Security and verification gate tests reject non-allowlisted registries, flag-injection refs, auth-required (`401`/`403`) images, wrong-architecture manifests, and duplicate/patch-collision candidates, while isolating per-vendor failures.

5. **Unified `Auto Gate` dispatch and bounded repair for vendor slices.**
   - Extend [auto-gate.yml](../.github/workflows/auto-gate.yml) (`dispatch-pack`) and [.auto-gate/taskpack.yaml](../.auto-gate/taskpack.yaml) triggers/scopes to accept merged `auto-sync-unsure/*` PRs and writable paths `pack/hggc/**`, `pack/dtk/**`, `pack/musa/**` (keeping `pack/{corex,maca}/**` and `.github/**` protected).
   - Ensure [.auto-gate/scripts/extract_pack_slices.py](../.auto-gate/scripts/extract_pack_slices.py) emits deterministic `(backend, target)` slices for merged vendor PRs (including `PACK_SQUASH=false` diffs in `args:` and vendor patch paths) and refresh `.auto-gate/digests.lock.json`.
   - Extend [.auto-gate/checks/validate_repair.py](../.auto-gate/checks/validate_repair.py) to validate `pack/{hggc,dtk,musa}/patches/**`, reject `-vanilla` tags and invalid `PACK_*` control args, and preserve immutable `published` rows.
   - Update `.auto-gate/instructions.md` so `repair-pack` repairs editable vendor recipe/matrix/patch failures up to `maxRepairIterations: 3` and settles immediately as `blocked` on external registry outages, auth errors, unverified vendor PyPI dependencies, or protected-file failures.
   - **Acceptance**:
     - [tests/pack/test_auto_gate.py](../tests/pack/test_auto_gate.py) verifies slice extraction for `hggc`, `dtk`, and `musa` without spurious sibling-service rebuilds, verifies `validate_repair.py` positive/negative vendor cases, verifies `.auto-gate/digests.lock.json` SHA-256 parity, and passes workflow lint across all modified workflows.

6. **Support promotion compatibility for vendor PEP 440 local versions and `major.minor` runtimes.**
   - Extend [pack/promote_support.py](../pack/promote_support.py) `_runtime_version` to normalize `major.minor` consistently across backends and extend `_installed_engine_matches` with explicit backend-scoped PEP 440 local-version patterns for `dtk` and `musa` alongside `hggc`.
   - Remove `("musa", "vllm")` and `("musa", "sglang")` from `test_service_matrix_matches_the_existing_runtime` in [tests/pack/test_dockerfile_selection.py](../tests/pack/test_dockerfile_selection.py) so `Auto Sync Unsure` MUSA PRs adding `prepared` rows pass CI before `Pack` publishes.
   - **Acceptance**:
     - [tests/pack/test_promote_support.py](../tests/pack/test_promote_support.py) verifies matching and mismatched public/local versions and `major.minor` runtime matching for `hggc`, `dtk`, and `musa`, and confirms `cuda` cannot match vendor local suffixes.

### Notes / Constraints / Caveats

- **Primary vs. unsure discovery isolation**: Existing [auto-sync.yml](../.github/workflows/auto-sync.yml) runs Loopwright in `strict` mode with an offline `bash` sandbox, a 24 KB instructions budget, and a 3,167-line validator ([validate_candidate.py](../.auto-sync/checks/validate_candidate.py)) enforcing a strict 5-key rule schema (`backend`, `services`, `flavor`, `platforms`, `args`) on every rule in `pack/matrix.yaml`. Encoding vendor policy overrides via `PACK_SQUASH` / `PACK_PRESERVE_BASE_LAYERS` inside `args:` with backend defaults in `pack/expand_matrix.sh` keeps `.auto-sync/**` completely untouched.
- **CLI and BuildKit container-store realities**: Verified locally against `skopeo 1.24.1` and `crane 0.22.1`: neither tool has a `--download-foreign-layers` flag, and `docker/setup-buildx-action@v4` in `pack.yml` runs an isolated `docker-container` BuildKit worker that cannot read images pulled into host `dockerd`. Using `crane pull --format=oci --allow-nondistributable-artifacts` + local OCI layout rewriting (`pack/vendor_image.py`) + `build-contexts: <ref>=oci-layout://...` cleanly bridges foreign-layer materialization into BuildKit with zero extra CLI installs.
- **Exact OCI config preservation during squash**: Legacy [pack/squash_image.sh](../pack/squash_image.sh) drops `STOPSIGNAL`, nests `CMD` inside `ENTRYPOINT`, and double-quotes `ENV`/`LABEL` without escaping `$VAR` or quotes. `pack/vendor_image.py squash-oci` copies the OCI `config` JSON fields directly onto the squashed OCI layout before a single `crane push`, eliminating shell/Dockerfile escaping defects and delivering the exact final digest to `Record Package Output`.
- **Unstructured web docs and vendor PyPI safety**: Aliyun PPU docs (`help.aliyun.com`), MThreads docs (`docs.mthreads.com`), and `pkg.flytiger-eco.com` are untrusted external inputs. Never execute `pip` on vendor sdists or run extracted strings in a shell; inspect PEP 503 HTML and archive `PKG-INFO`/`METADATA` read-only with strict timeouts and size limits, and pass every image candidate through per-vendor host allowlists and the deterministic anonymous `crane` verification gate.
- **Offline boundary of `Auto Gate` repair**: `Auto Gate` (`repair-pack`) runs in `strict` offline mode (`sandbox.networkMode: none`, `github` and `deepwiki` MCP only) with `maxRepairIterations: 3`. It can repair Dockerfile logic, `PACK_SQUASH` overrides, and GitHub-verifiable patches, but it cannot probe external vendor registries or private PyPI indexes; those failures settle cleanly as `blocked`.
- **Disk and cache hygiene on `8x` runners**: `Auto Gate` dispatches `Pack` with `runner_profile: 8x` ([.auto-gate/suite.yaml](../.auto-gate/suite.yaml)), which previously skipped `Maximize Docker Build Space`. Vendor jobs (`preserve_base_layers == true`) must enable disk cleanup, remove temporary OCI layout directories before `Collect Dependencies`, and skip `mode=max` `cache_to` pushes.
- **Dependency probing contract**: [pack/collect_dependencies.py](../pack/collect_dependencies.py) overrides `--entrypoint` and checks `$VIRTUAL_ENV/bin/python`, `python`, and `python3` via `SELECT_INTERPRETER`. Thin vendor Dockerfiles must align `python` and `python3` to the same environment during build to avoid post-push collection failures.

### Boundaries

- **Always:**
  - Verify every candidate image anonymously with `crane` (empty `DOCKER_CONFIG`, allowlisted registry host, `linux/amd64` platform, immutable digest) before proposing it.
  - Install SHA-256-verified static `tini` via a pinned helper stage, set `ENTRYPOINT ["tini", "--"]`, and verify `python`/`python3` alignment on every active vendor image.
  - Run `pack/vendor_image.py verify-manifest` on every pushed external vendor digest before `Record Package Output`, manifest-list publication, or catalog update.
  - Treat all fetched vendor HTML, Markdown, release notes, PyPI archives, workflow logs, and LLM output as untrusted data; serialize JSON/YAML as data and pass subprocess arguments as arrays.
  - Keep `cuda`, `rocm`, and `cann` base-image handling and `.auto-sync/**` untouched.
  - Keep [copy.yml](../.github/workflows/copy.yml) and [squash.yml](../.github/workflows/squash.yml) intact as manual workflows.
- **Ask first:**
  - Onboarding a new vendor backend (such as Kunlunxin `xre`) or adding a new vendor registry domain to `pack/unsure_sources.yaml`.
  - Enabling a new overlay package (such as `vllm-omni` or `lmcache`) on a vendor service that did not previously carry it, or adding a public `DTK_PYPI_INDEX` URL for automated `dtk/vllm` `lmcache` discovery.
  - Changing patch-only runtime bump policy from skip-on-same-`major.minor` to tag overwrite.
  - Raising `Auto Gate`'s `maxRepairIterations` beyond `3` or granting `Auto Sync Unsure` Docker Hub write credentials.
- **Never:**
  - Download, mirror, or redistribute non-public or credential-gated vendor images onto `docker.io/gpustack/runner`.
  - Publish an external vendor image whose Docker Hub manifest retains `foreign` or `nondistributable` layers or external layer `urls`.
  - Push images to Docker Hub from `Auto Sync` or `Auto Sync Unsure` before human PR merge.
  - Execute `pip` or vendor sdist `setup.py` code inside `Auto Sync Unsure`.
  - Invent catalog dependency versions from vendor docs or build arguments; only digest-bound final-image probing populates `dependencies` in `gpustack_runner/runner.py.json`.
  - Auto-merge `Auto Sync Unsure` or `loopwright/repair/*` PRs, or edit `gpustack_runner/runner.py.json` / mark support rows `published` outside `Pack`'s `merge-runner`.

### Risks and Mitigations

- **Risk:** Vendor documentation pages (Aliyun PPU, MThreads SGLang) change layout or render via JavaScript, breaking scraping → **Mitigation:** Isolate source adapters per vendor with offline HTML fixtures, allow bounded structured extraction fallback, and fail closed to per-vendor `blocked` status without affecting other vendors.
- **Risk:** Cross-ocean pulls from vendor registries (`harbor.sourcefind.cn:5443`, ACR, `registry.mthreads.com`) time out during `Pack` → **Mitigation:** Run retry-hardened anonymous `crane pull --format=oci` inside `pack/vendor_image.py materialize` before BuildKit starts, and keep per-backend isolation in `Pack`.
- **Risk:** Peak disk usage (local OCI layout + BuildKit worker + squashed tar + `dockerd` pull for `collect-record`) exhausts `8x` runners → **Mitigation:** Enable `Maximize Docker Build Space` whenever `preserve_base_layers == true`, delete temporary OCI directories before `Collect Dependencies`, and disable `mode=max` `cache_to` on thin vendor jobs.
- **Risk:** Single-branch `create-pull-request` overwrites another backend's pending PR or human review commits on filtered `workflow_dispatch` runs → **Mitigation:** Use per-backend PR branches (`auto-sync-unsure/<backend>`), matching `startsWith(..., 'auto-sync-unsure/')` in `Auto Gate`.
- **Risk:** Vendor base image removes a tag between PR creation and `Pack` execution → **Mitigation:** Pin candidates by immutable `@sha256:...` digest in `pack/matrix.yaml` when supported; if the blob disappears, `Pack` fails loudly and `Auto Gate` settles as `blocked` rather than publishing partial output.
- **Risk:** `Auto Gate` repair loops waste budget on unfixable vendor registry or vendor PyPI failures → **Mitigation:** Enforce explicit `blocked` classification in `.auto-gate/instructions.md` for network/registry/auth/unverified-PyPI errors, backed by Loopwright's hard `maxRepairIterations: 3` and `maxRepairPrsPer24h: 6` caps.
- **Risk:** Vendor vLLM base updates break thin overlays (`vllm_omni`/`ray` patches on `hggc`, `lmcache`/`numpy`/`nixl` on `dtk`) or ship mismatched `python`/`python3` paths → **Mitigation:** Verify `vllm-omni` + `cache-dit` alignment on `pkg.flytiger-eco.com` before proposing `hggc/vllm`, block unverified `dtk/vllm` `lmcache` bumps, retain build-time overlay assertions, and enforce `python`/`python3` `SELECT_INTERPRETER` alignment in every thin vendor Dockerfile.

## Design Details

### Commands

**Execution environment**:
- **Local development & verification (local macOS repository checkout)**: Run all offline unit tests, integration tests, static validators, workflow linting (`actionlint` + `shellcheck`), pre-commit hooks, and strict MkDocs builds locally. Smoke-verified green against base revision `18414bb1d6793a4c8e359997fdebaffbb78b2064`.
- **CI / Remote image production (GitHub Actions Linux runners)**: Real multi-GB vendor pulls, BuildKit builds, OCI squashing, Docker Hub pushes, and native digest-bound dependency collection run exclusively on GitHub Actions Linux runners (`Pack` on `ubuntu-24.04-8x`; `Auto Sync Unsure` and `Auto Gate` on `ubuntu-24.04`). Do not run `make package` or push images during local development.

Run from the repository root:

```sh
make prepare
uv sync --locked --all-packages
LOOPWRIGHT_CANDIDATE_DIR="$PWD" uv run bash .auto-sync/checks/validate_candidate.sh
LOOPWRIGHT_CANDIDATE_DIR="$PWD" uv run bash .auto-gate/checks/validate_repair.sh
uv run pytest tests/gpustack_runner
uv run pytest tests/pack
uv run python -B .auto-sync/checks/lint_workflows.py \
  .github/workflows/auto-sync.yml \
  .github/workflows/auto-sync-unsure.yml \
  .github/workflows/auto-gate.yml \
  .github/workflows/pack.yml \
  .github/workflows/ci.yml
uv run pre-commit run --all-files --show-diff-on-failure
uv run mkdocs build --strict
```

When `.auto-gate/instructions.md`, `.auto-gate/scripts/extract_pack_slices.py`, or `.auto-gate/checks/` change, refresh `.auto-gate/digests.lock.json` (either via `loopwright digest sync --taskpack .auto-gate/taskpack.yaml --repo .` when `loopwright` is installed, or via the deterministic `loopwright.dev/digests/tree/v1` SHA-256 algorithm verified by `tests/pack/test_auto_gate.py`).

### Project Structure

```text
.github/workflows/
  pack.yml                   # Unified Pack: vendor OCI materialize, pre-record squash-oci, verify-manifest gate, disk/cache hygiene
  auto-sync.yml              # Unchanged primary Loopwright sync (cuda, rocm, cann)
  auto-sync-unsure.yml       # Proposed: independent public vendor discovery workflow (hggc, dtk, musa)
  auto-gate.yml              # Extended: post-merge Pack dispatch and bounded repair for auto-sync/* and auto-sync-unsure/*
  copy.yml                   # Retained manual copy workflow (outside automated vendor pipeline)
  squash.yml                 # Retained manual squash workflow (outside automated vendor pipeline)

.auto-gate/
  taskpack.yaml              # Extended writable scope and triggers for hggc, dtk, musa and auto-sync-unsure/*
  instructions.md            # Extended repair scope and vendor fixable-vs-blocked rules
  digests.lock.json          # Refreshed SHA-256 lockfile for .auto-gate/
  scripts/extract_pack_slices.py  # Extracts (backend, target) slices across primary and vendor changes
  checks/validate_repair.py  # Validates vendor patches, -vanilla absence, PACK_* control args, and published-row immutability

pack/
  matrix.yaml                # Unified 5-key matrix; per-service hggc/dtk/musa rules with public *_BASE_IMAGE and optional PACK_SQUASH
  expand_matrix.sh           # Derives preserve_base_layers/squash defaults, honors PACK_* overrides, emits base_image per job
  vendor_image.py            # Proposed: materialize (crane OCI + foreign-layer rewrite), squash-oci (exact JSON config copy), verify-manifest
  collect_dependencies.py    # Unchanged digest-bound final-image probe and manifest publisher
  promote_support.py         # Consistent major.minor runtime normalization and backend-scoped PEP 440 local-suffix matching
  unsure_sources.yaml        # Proposed: declarative public sources, registry host allowlists, and PPU SDK/PyPI rules
  sync_unsure.py             # Proposed: source fetch, parsing, read-only PPU PyPI verifier, anonymous crane gate, PR generator
  hggc/Dockerfile.vllm       # Thin overlay: helper-stage static tini + Python alignment + vllm_omni + cache-dit + patches
  hggc/Dockerfile.sglang     # Thin passthrough: helper-stage static tini + Python alignment + minimal ENV
  dtk/Dockerfile.vllm        # Thin overlay: helper-stage static tini + Python alignment + pip.conf cleanup + lmcache + numpy/nixl fixes
  dtk/Dockerfile.sglang      # Thin passthrough: helper-stage static tini + Python alignment + minimal ENV
  musa/Dockerfile.vllm       # Thin passthrough: helper-stage static tini + Python alignment + minimal ENV
  musa/Dockerfile.sglang     # Thin passthrough: helper-stage static tini + Python alignment + minimal ENV

docs/
  support-records.md         # Unified prepared -> published records (major.minor Runtime) across primary and vendor backends
  packaging.md               # Documents thin vendor recipe contract, OCI materialization, opt-out PACK_SQUASH, and manifest gate
  release-automation.md      # Documents Auto Sync Unsure and expanded Auto Gate scope
  dependency-metadata.md     # Notes vendor Python alignment and PEP 440 local version promotion

tests/pack/
  fixtures/unsure/           # Proposed: offline HTML, Markdown, GitHub Release JSON, and PEP 503 PyPI fixtures
  test_vendor_image.py       # Proposed: offline OCI foreign-layer materialization, squash config fidelity, and manifest gate tests
  test_vendor_recipes.py     # Proposed: thin recipe heredoc execution tests for hggc, dtk, musa (positive + negative)
  test_pack_vendor_flow.py   # Proposed: pack.yml vendor step wiring and post-squash digest continuity tests
  test_sync_unsure.py        # Proposed: source parsers, Intel/AMD filter, PPU PyPI verifier, security & crane gate tests
  test_dockerfile_selection.py  # Updated: removes musa from static runtime check; adds PACK_* expansion tests
  test_promote_support.py    # Extended: hggc, dtk, musa PEP 440 local suffixes and major.minor runtime matching
  test_auto_gate.py          # Extended: vendor slice extraction, repair validation, digests.lock.json, workflow lint
```

### Code Style

Follow repository conventions: Python 3.10+ with type annotations and small functions; Bash with quoted expansions and array arguments; heredoc `RUN` blocks and SHA-256 checksum verification for static binaries.

Reference pattern from [pack/cann/Dockerfile.vllm.openeuler](../pack/cann/Dockerfile.vllm.openeuler) for keeping `python` and `python3` bound to one environment so `collect_dependencies.py`'s `SELECT_INTERPRETER` succeeds on thin vendor bases:

```dockerfile
RUN <<EOF
    # Python
    # Keep python and python3 bound to the same environment so dependency collection
    # (SELECT_INTERPRETER) never sees ambiguous interpreters on PATH.

    py3_bin="$(command -v python3 || true)"
    if [[ -z "${py3_bin}" ]]; then
        echo "[ERROR]: python3 not found on PATH" >&2
        exit 1
    fi
    py3_dir="$(dirname "${py3_bin}")"
    if [[ ! -e "${py3_dir}/python" && ! -L "${py3_dir}/python" ]]; then
        ln -s python3 "${py3_dir}/python"
        hash -r
    fi

    py_bin="$(command -v python || true)"
    py_id="$("${py_bin}" -B -c 'import json, sys, sysconfig; print(json.dumps([sys.prefix, sysconfig.get_path("purelib"), sysconfig.get_path("platlib")]))')"
    py3_id="$("${py3_bin}" -B -c 'import json, sys, sysconfig; print(json.dumps([sys.prefix, sysconfig.get_path("purelib"), sysconfig.get_path("platlib")]))')"
    if [[ "${py_id}" != "${py3_id}" ]]; then
        echo "[ERROR]: Python interpreter mismatch between ${py_bin} (${py_id}) and ${py3_bin} (${py3_id})" >&2
        exit 1
    fi
EOF
```

### Implementation Plan

Execution waves: Wave 1 (`T1`, `T2` in parallel) → Wave 2 (`T3`, `T4`, `T5` in parallel once prerequisites land) → Wave 3 (`T6` once `T3` lands, concurrent with `T4`/`T5`) → Wave 4 (`T7` docs and full integration checkpoint). All tasks own disjoint paths.

- [x] **T1 · Vendor OCI base materializer, config-preserving squash, and manifest gate**
      Blocked by: None
      Owns: `pack/vendor_image.py`, `tests/pack/test_vendor_image.py`
      Gate: review
      Acceptance: `pack/vendor_image.py` provides `materialize` (retry-hardened anonymous `crane pull --format=oci --allow-nondistributable-artifacts` with empty `DOCKER_CONFIG`, HTTPS fetch + SHA-256 verification of missing foreign layer `urls`, rewriting `.foreign.`/`.nondistributable.` mediaTypes to distributable and stripping `urls`), `squash-oci` (single-layer `FROM scratch` flatten via Buildx OCI export, exact JSON OCI config preservation covering `Env` with `$VAR`/quotes/backslashes, safe `Labels`, `User`, `WorkingDir`, `Volumes`, `StopSignal`, `Entrypoint`, and standalone `Cmd`, single `crane push`, and digest output), and `verify-manifest` (rejecting any `.foreign.`, `.nondistributable.`, or non-empty `urls` layer on `docker.io/gpustack/runner@<digest>`). Offline local-HTTP-registry and fake-CLI tests cover all positive and negative paths.
      Verify: `uv run pytest tests/pack/test_vendor_image.py`

- [x] **T2 · Matrix vendor policy expansion and support promotion alignment**
      Blocked by: None
      Owns: `pack/expand_matrix.sh`, `pack/promote_support.py`, `tests/pack/test_promote_support.py`, `tests/pack/test_dockerfile_selection.py`
      Gate: review
      Acceptance: `pack/expand_matrix.sh` derives `preserve_base_layers` (`false` for `cuda`/`rocm`/`cann`, `true` for external vendors) and `squash` (defaulting to `preserve_base_layers`), honors strict boolean `PACK_SQUASH` / `PACK_PRESERVE_BASE_LAYERS` in `args:` (failing closed on invalid values), strips `PACK_*` control args from Docker build args, preserves `@sha256:...` and `:5443` quoting, and emits `preserve_base_layers`, `squash`, and `base_image` in `build_jobs` without adding non-standard `pack/matrix.yaml` keys. `pack/promote_support.py` normalizes `major.minor` runtime versions consistently and supports backend-scoped PEP 440 local-version patterns for `hggc`, `dtk`, and `musa`. `tests/pack/test_dockerfile_selection.py` removes `musa/vllm` and `musa/sglang` from `test_service_matrix_matches_the_existing_runtime` and adds matrix policy expansion coverage.
      Verify: `uv run pytest tests/pack/test_dockerfile_selection.py tests/pack/test_promote_support.py`

- [x] **T3 · Thin vendor Dockerfiles and per-service `pack/matrix.yaml` split (`hggc`, `dtk`, `musa`)**
      Blocked by: T2
      Owns: `pack/matrix.yaml`, `pack/hggc/Dockerfile.vllm`, `pack/hggc/Dockerfile.sglang`, `pack/dtk/Dockerfile.vllm`, `pack/dtk/Dockerfile.sglang`, `pack/musa/Dockerfile.vllm`, `pack/musa/Dockerfile.sglang`, `tests/pack/test_vendor_recipes.py`
      Acceptance: `pack/matrix.yaml` splits `dtk` and `hggc` into separate `vllm` and `sglang` rules, removes `-vanilla` references from active public vendor rules, and keeps primary `.auto-sync/checks/validate_candidate.sh` green. All 6 active vendor Dockerfiles drop the 250-line `runtime` stage, install SHA-256-verified static `tini` via a pinned helper stage with `ENTRYPOINT ["tini", "--"]`, align `python`/`python3` for `SELECT_INTERPRETER`, and drop `uv`/`tree` invocations. `hggc/vllm` preserves `vllm_omni`, `cache-dit`, OpenCV dedup, and `vllm_omni`/`ray` patch checks; `dtk/vllm` preserves `pip.conf` cleanup, pre-`FROM` `DTK_PYPI_INDEX` + conditional `lmcache` guard, `numpy==1.26.4`, and `nixl*` cleanup via `python3 -m pip`.
      Verify: `uv run pytest tests/pack/test_vendor_recipes.py tests/pack/test_dockerfile_selection.py && LOOPWRIGHT_CANDIDATE_DIR="$PWD" uv run bash .auto-sync/checks/validate_candidate.sh`

- [x] **T4 · Unified `Pack` workflow integration for vendor materialization, squash, and manifest gate**
      Blocked by: T1, T2
      Owns: `.github/workflows/pack.yml`, `tests/pack/test_pack_vendor_flow.py`
      Gate: review
      Acceptance: `.github/workflows/pack.yml` installs pinned `crane`, runs disk cleanup when `matrix.preserve_base_layers == true`, disables `cache_to` on thin vendor jobs, runs `pack/vendor_image.py materialize` and wires `build-contexts` (`oci-layout://`) when `dry_run == false && preserve_base_layers == true`, runs `squash-oci` pre-record when `squash == true`, enforces `verify-manifest` before `Record Package Output`, cleans temporary OCI directories before `Collect Dependencies`, passes the final pushed digest into `record-build` -> `collect-record` -> `publish`, and keeps `cuda`/`rocm`/`cann` execution untouched.
      Verify: `uv run pytest tests/pack/test_pack_vendor_flow.py && uv run python -B .auto-sync/checks/lint_workflows.py .github/workflows/pack.yml`

- [x] **T5 · `Auto Sync Unsure` discovery engine, PPU PyPI verifier, and workflow**
      Blocked by: T2
      Owns: `pack/unsure_sources.yaml`, `pack/sync_unsure.py`, `.github/workflows/auto-sync-unsure.yml`, `tests/pack/test_sync_unsure.py`, `tests/pack/fixtures/unsure/**`
      Gate: review
      Acceptance: `pack/unsure_sources.yaml` declares all 4 public vendor sources (`hggc` Aliyun PPU + `pkg.flytiger-eco.com` PyPI + deterministic `HGGC_VERSION` mapping, `dtk` `HYGON-AI/inference-cookbook-das`, `musa/vllm` `MooreThreads/vllm-musa`, `musa/sglang` `docs.mthreads.com` strictly filtered to `Intel/AMD` CPU rows) with per-vendor registry host allowlists. `pack/sync_unsure.py` parses sources without executing untrusted code, verifies `hggc/vllm` `vllm-omni` + `cache-dit` alignment via read-only PEP 503 HTML and safe `PKG-INFO`/`METADATA` inspection (marking `blocked` when misaligned), runs anonymous `crane` verification (`linux/amd64`, `@sha256:...` digest, layer/foreign-layer check, empty `DOCKER_CONFIG`), deduplicates against `docs/support-records.md` (`major.minor`) and `gpustack_runner/runner.py.json`, and isolates per-vendor failures. `.github/workflows/auto-sync-unsure.yml` (`Auto Sync Unsure`) holds zero Docker Hub write credentials and opens per-backend `auto-sync-unsure/<backend>` PRs.
      Verify: `uv run pytest tests/pack/test_sync_unsure.py && uv run python -B .auto-sync/checks/lint_workflows.py .github/workflows/auto-sync-unsure.yml`

- [x] **T6 · Unified `Auto Gate` dispatch and bounded repair for `auto-sync-unsure/*` and vendor slices**
      Blocked by: T3
      Owns: `.github/workflows/auto-gate.yml`, `.auto-gate/taskpack.yaml`, `.auto-gate/instructions.md`, `.auto-gate/scripts/extract_pack_slices.py`, `.auto-gate/checks/validate_repair.py`, `.auto-gate/digests.lock.json`, `tests/pack/test_auto_gate.py`
      Gate: review
      Acceptance: `.github/workflows/auto-gate.yml` and `.auto-gate/taskpack.yaml` trigger on merged `auto-sync-unsure/*` PRs and allow writable vendor paths `pack/{hggc,dtk,musa}/**` (keeping `pack/{corex,maca}/**` and `.github/**` protected). `.auto-gate/checks/validate_repair.py` validates `pack/{hggc,dtk,musa}/patches/**`, rejects `-vanilla` and invalid `PACK_*` args, and guards `published` rows. `.auto-gate/instructions.md` documents vendor fixable-vs-`blocked` rules (bounded by `maxRepairIterations: 3`). `.auto-gate/digests.lock.json` hashes match live files and `tests/pack/test_auto_gate.py` covers vendor slice extraction (`PACK_SQUASH=false` diffs, vendor Dockerfiles/patches) and repair checks.
      Verify: `uv run pytest tests/pack/test_auto_gate.py && LOOPWRIGHT_CANDIDATE_DIR="$PWD" uv run bash .auto-gate/checks/validate_repair.sh && uv run python -B .auto-sync/checks/lint_workflows.py .github/workflows/auto-gate.yml`

- [x] **T7 · Documentation and full integration verification checkpoint**
      Blocked by: T3, T4, T5, T6
      Owns: `docs/packaging.md`, `docs/release-automation.md`, `docs/dependency-metadata.md`
      Acceptance: Guides document the thin vendor recipe contract, unified `Pack` vendor OCI materialization and opt-out `PACK_SQUASH` policy, zero-foreign-layer manifest gate, retained `copy.yml`/`squash.yml`, `Auto Sync Unsure` source catalog and PPU PyPI check, and expanded `Auto Gate` scope. Full pytest suite, static validators, workflow lint, pre-commit hooks, and `mkdocs build --strict` pass.
      Verify: `uv run pytest && LOOPWRIGHT_CANDIDATE_DIR="$PWD" uv run bash .auto-sync/checks/validate_candidate.sh && LOOPWRIGHT_CANDIDATE_DIR="$PWD" uv run bash .auto-gate/checks/validate_repair.sh && uv run python -B .auto-sync/checks/lint_workflows.py .github/workflows/auto-sync.yml .github/workflows/auto-sync-unsure.yml .github/workflows/auto-gate.yml .github/workflows/pack.yml .github/workflows/ci.yml && uv run mkdocs build --strict`

### Test Plan

[ ] I/we understand the owners of the involved components may require updates to existing tests to make this
code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates

- Remove `("musa", "vllm")` and `("musa", "sglang")` from `test_service_matrix_matches_the_existing_runtime` in [tests/pack/test_dockerfile_selection.py](../tests/pack/test_dockerfile_selection.py) (keeping static `cuda/voxbox` and `cann/mindie`) so `Auto Sync Unsure` MUSA PRs adding `prepared` rows pass CI before `Pack` publishes to `gpustack_runner/runner.py.json`.
- Add offline vendor fixture files under `tests/pack/fixtures/unsure/` (Aliyun PPU HTML, Hygon `docker_images.md`, MUSA GitHub Release JSON, MUSA Docusaurus HTML table with `Intel/AMD` + `Hygon` rows, and PEP 503 `pkg.flytiger-eco.com` simple index + `METADATA` fixtures).

#### Unit tests

All new and updated modules carry offline deterministic pytest coverage (local HTTP fixtures, fake CLIs, no network/GPU/paid LLM calls):

- `pack/vendor_image.py` (`tests/pack/test_vendor_image.py`): `2026-12-30` - target >= 90% branch coverage (foreign/non-distributable layer fetch and SHA-256 verification, descriptor rewrite, `urls` stripping, squash OCI config fidelity across `Env` with `$VAR`/quotes/backslashes, `Labels`, `User`, `WorkingDir`, `Volumes`, `StopSignal`, `Entrypoint`, standalone `Cmd`, and `verify-manifest` pass/reject cases).
- `pack/expand_matrix.sh` ([tests/pack/test_dockerfile_selection.py](../tests/pack/test_dockerfile_selection.py)): `2026-12-30` - target 100% policy path coverage (`cuda`/`rocm`/`cann` defaults `false`, vendor defaults `true`, `PACK_SQUASH=false` override, invalid boolean rejection, `@sha256:...` and `:5443` quoting, `collect_dependencies.py freeze` parity).
- `pack/promote_support.py` ([tests/pack/test_promote_support.py](../tests/pack/test_promote_support.py)): `2026-12-30` - target >= 95% coverage (`hggc`, `dtk`, `musa` PEP 440 local-suffix matching and negative cross-backend/mismatch rejections; `major.minor` runtime alignment).
- `pack/{hggc,dtk,musa}/Dockerfile.*` (`tests/pack/test_vendor_recipes.py`): `2026-12-30` - target 100% active vendor recipe heredoc execution (static `tini` SHA-256 check pass/fail, `SELECT_INTERPRETER` `python`/`python3` alignment, zero `apt-get`/`uv`/`tree` calls, `hggc/vllm` `vllm_omni`+`cache-dit`+OpenCV dedup+patches, `dtk/vllm` `pip.conf` cleanup + `lmcache` + `numpy==1.26.4` + `nixl*` removal).
- `pack/sync_unsure.py` (`tests/pack/test_sync_unsure.py`): `2026-12-30` - target >= 90% coverage (all 4 vendor parsers, `musa/sglang` `Intel/AMD`-only filter, `pkg.flytiger-eco.com` PEP 503 + `METADATA` matching and `blocked` isolation, allowlist and flag-injection rejection, anonymous `crane` `401`/`403`/wrong-arch/dedup gates, per-vendor failure isolation).
- `.auto-gate/` ([tests/pack/test_auto_gate.py](../tests/pack/test_auto_gate.py)): `2026-12-30` - target >= 90% coverage (`extract_pack_slices.py` on merged `auto-sync-unsure/*` diffs including `PACK_SQUASH=false` and `pack/hggc/patches/**`, `validate_repair.py` on vendor patches/`-vanilla`/protected paths, `.auto-gate/digests.lock.json` parity, workflow lint across all 5 workflows).

#### Integration tests

- **Cross-validator matrix parity**: Run both `.auto-sync/checks/validate_candidate.sh` and `.auto-gate/checks/validate_repair.sh` against the updated repository to confirm primary `Auto Sync` and unified `Auto Gate` both pass without schema conflicts.
- **Pre-record squash digest continuity** (`tests/pack/test_pack_vendor_flow.py`): Exercise `expand_matrix.sh` -> `collect_dependencies.py freeze` -> `vendor_image.py` (fake OCI) -> `verify-manifest` -> `record-build` -> `collect-record` -> `publish` -> `catalog` -> `promote_support.py`, asserting the post-squash digest binds end-to-end.
- **Workflow static lint and docs build**: Run `.auto-sync/checks/lint_workflows.py` (with `actionlint` + `shellcheck`) on `auto-sync.yml`, `auto-sync-unsure.yml`, `auto-gate.yml`, `pack.yml`, and `ci.yml`, plus `uv run mkdocs build --strict`.

#### e2e tests

- Live multi-GB image builds, cross-ocean vendor registry pulls, and GPU runtime execution are out of scope for offline CI (`pytest`) and require explicit maintainer authorization to dispatch GitHub Actions `Auto Sync Unsure` (`dry-run=true`, then `dry-run=false`) and `Pack` (`for_release=false` first, then `for_release=true` on a real `ubuntu-24.04-8x` runner).
- Manual post-merge smoke verification on first vendor rollout: inspect the pushed `docker.io/gpustack/runner:<tag>-dev` manifest via `crane manifest` (confirming single squashed layer or zero foreign/URL layers) and verify `dependencies` populated in `merge-runner`'s PR.

## Alternatives

1. **Add top-level `preserve_base_layers` / `squash` keys directly to `pack/matrix.yaml` rules.**
   - Rejected. [.auto-sync/checks/validate_candidate.py](../.auto-sync/checks/validate_candidate.py) enforces an exact 5-key allowlist (`backend`, `services`, `flavor`, `platforms`, `args`) across every rule in `pack/matrix.yaml`. Adding new top-level keys would require modifying `.auto-sync/` and refreshing `.auto-sync/digests.lock.json`, violating primary `Auto Sync` isolation. Using backend defaults in `pack/expand_matrix.sh` plus optional `PACK_SQUASH` / `PACK_PRESERVE_BASE_LAYERS` in `args:` preserves zero `.auto-sync/` churn while keeping `extract_pack_slices.py` diff detection automatic.
2. **Copy vendor base layers to Docker Hub during `Auto Sync Unsure` before PR merge.**
   - Rejected. Giving a public web-scraping workflow Docker Hub write credentials (`CI_DOCKERHUB_PASSWORD`) violates the repository rule that human review and merge precede image production, and risks pushing 15–30 GB unreviewed or rejected blobs to Docker Hub. Running OCI foreign-layer materialization and pre-record squashing post-merge via `Auto Gate` → `Pack` gives the same zero-vendor-registry guarantee at deployment time with zero pre-merge credential exposure.
3. **Fold external vendors into existing Loopwright `Auto Sync` (`.auto-sync/taskpack.yaml`).**
   - Rejected. Primary `Auto Sync` enforces a strict offline `bash` sandbox (`github` and `deepwiki` MCP only), a 24 KB instructions budget, and deep cross-backend invariants for `cuda`/`rocm`/`cann`. Adding public HTML scraping and arbitrary vendor registry probing would weaken the primary sandbox, inflate [validate_candidate.py](../.auto-sync/checks/validate_candidate.py), and couple weekly primary releases to third-party doc site outages.
4. **Pure catalog mirroring without any vendor Dockerfiles (like `router.py.json`).**
   - Rejected. Vendor images do not consistently ship `tini` or aligned `python`/`python3` paths for `SELECT_INTERPRETER`, and two key services require functional fixes before GPUStack can serve them (`hggc/vllm` needs `vllm_omni`, `cache-dit`, OpenCV deduplication, and `ray`/`omni` patches; `dtk/vllm` needs `pip.conf` cleanup, DTK `lmcache`, `numpy==1.26.4`, and `nixl*` cleanup).
5. **Retain automated `-vanilla` mirroring on Docker Hub before `Pack`.**
   - Rejected. Keeping `-vanilla` doubles Docker Hub storage for 15–30 GB images, adds an extra orchestration step, and is unnecessary once `Auto Gate` → `Pack` performs retry-hardened `crane` OCI materialization, pre-record squashing, and a zero-foreign-layer manifest check in one workflow.

## Open Questions

None. All planning decisions (retaining `copy.yml` and `squash.yml`, read-only PEP 503 verification on `pkg.flytiger-eco.com` for `hggc/vllm`, blocking unverified `dtk/vllm` `lmcache` bumps when `DTK_PYPI_INDEX` is unset, keeping `.auto-sync/**` untouched via `PACK_*` `args:`, and deduplicating patch-only runtime bumps on the same `major.minor` tag) are resolved and recorded above.
