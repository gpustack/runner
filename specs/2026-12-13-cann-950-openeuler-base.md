# Spec: CANN 950 (A5) openEuler Base Image Migration

Status: Building
Type: Feature

## Summary

Switch all Ascend CANN 950 (A5) vLLM runner images from Ubuntu base images to upstream openEuler 24.03 base images (`quay.io/ascend/vllm-ascend:*-a5-openeuler`), starting from `v0.30.0.post2` and covering `v0.32.0rc1` and `v0.34.0rc1`. Introduce a dedicated `pack/cann/Dockerfile.vllm.openeuler` recipe alongside Ubuntu's `pack/cann/Dockerfile.vllm`, extend matrix expansion and Dockerfile resolution to select OS-specific recipes cleanly, rebuild the released `0.30.0.post2` and `0.32.0rc1` 950 tags in place via one parameterized post operation, and enforce the 950 openEuler policy and cross-Dockerfile parity in `.auto-sync`.

## Motivation

Upstream `vllm-project/vllm-ascend` publishes dual-architecture (`linux/amd64`, `linux/arm64`) openEuler 24.03 images for Ascend 950 (A5) across all target lines:

- `quay.io/ascend/vllm-ascend:v0.30.0.post2-a5-openeuler` (CANN 9.2.1, openEuler 24.03, Python 3.12; see [Dockerfile.a5.openEuler at v0.30.0.post2](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/Dockerfile.a5.openEuler)).
- `quay.io/ascend/vllm-ascend:v0.32.0rc1-a5-openeuler` (CANN 9.2.1, openEuler 24.03, Python 3.12; see [Dockerfile.a5.openEuler at v0.32.0rc1](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/Dockerfile.a5.openEuler)).
- `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler` (CANN 9.3.0, openEuler 24.03, Python 3.12; see [Dockerfile.a5.openEuler at v0.34.0rc1](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/Dockerfile.a5.openEuler)).

Today this repository cannot build or maintain openEuler 950 images:

1. [pack/cann/Dockerfile.vllm](../pack/cann/Dockerfile.vllm) assumes Ubuntu (`apt-get`, `dpkg-reconfigure`, `update-alternatives`, and `/usr/lib/$(uname -m)-linux-gnu/libjemalloc.so.2`). It fails on openEuler 24.03 (`dnf`/`yum` and `/usr/lib64/libjemalloc.so.2`).
2. [pack/resolve_dockerfile.sh](../pack/resolve_dockerfile.sh), [pack/expand_matrix.sh](../pack/expand_matrix.sh), [.github/workflows/pack.yml](../.github/workflows/pack.yml), and [Makefile](../Makefile) resolve only one `Dockerfile.<service>` per `(backend, service)` pair.
3. The released CANN 9.2 950 tags (`cann9.2-950-vllm0.30.0` and `cann9.2-950-vllm0.32.0`) have left [pack/matrix.yaml](../pack/matrix.yaml). The earlier `20261209_cann_vllm_ascend_0300_post2` operation skipped 950 ([matrix.yaml](../pack/.post_operation/20261209_cann_vllm_ascend_0300_post2/matrix.yaml)), so `cann9.2-950-vllm0.30.0` still ships `vllm-ascend 0.30.0` on Ubuntu.
4. [.auto-sync/instructions.md](../.auto-sync/instructions.md) and [.auto-sync/checks/validate_candidate.py](../.auto-sync/checks/validate_candidate.py) neither require `-openeuler` for 950 rules nor validate a second `cann/vllm` Dockerfile. Future syncs can revert 950 to Ubuntu or update only one Dockerfile.

### Goals

- **Target users**: GPUStack operators deploying vLLM on Ascend 950 (A5) hardware, and maintainers running Pack and auto-sync.
- **Active 0.34.0 line**: Build `cann9.3-950-vllm0.34.0` from `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler` via `pack/cann/Dockerfile.vllm.openeuler`, while `a3`, `910b`, and `310p` continue to build from Ubuntu via [pack/cann/Dockerfile.vllm](../pack/cann/Dockerfile.vllm).
- **Released 0.30.0.post2 and 0.32.0 lines**: Rebuild `cann9.2-950-vllm0.30.0` (upgraded to `v0.30.0.post2-a5-openeuler`) and `cann9.2-950-vllm0.32.0` (`v0.32.0rc1-a5-openeuler`) in place under their existing tags through one parameterized post operation, and stage the `prepared` support record for `cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0.post2`.
- **Auto-sync safety**: Document and mechanically enforce the 950 openEuler policy, non-950 Ubuntu retention, and lockstep parity between `Dockerfile.vllm` and `Dockerfile.vllm.openeuler`, with synced `.auto-sync/digests.lock.json` and passing offline checks.

### Non-Goals

- **`cann9.1-950-vllm0.30.0`**: Upstream `v0.30.0.post2-a5-openeuler` bundles CANN 9.2.1. Rebuilding a `cann9.1` tag from it would mislabel the CANN runtime.
- **Older 950 lines (`0.27.1`, `0.23.0`)**: Out of scope by policy (migration starts at `v0.30.0.post2`).
- **Non-950 CANN vLLM variants (`a3`, `910b`, `310p`)**: Stay on Ubuntu base images and [pack/cann/Dockerfile.vllm](../pack/cann/Dockerfile.vllm).
- **Other CANN services (`cann/sglang`, `cann/mindie`)**: Upstream `quay.io/ascend/sglang` publishes no openEuler tags for 950, and [pack/cann/Dockerfile.mindie](../pack/cann/Dockerfile.mindie) has no 950 rules.
- **Standalone MindIE-Motor router images**: [pack/discover_role_images.py](../pack/discover_role_images.py) and [gpustack_runner/router.py.json](../gpustack_runner/router.py.json) stay pinned to `ubuntu22.04`.
- **Running Pack or mutating `gpustack_runner/runner.py.json` directly**: Pack owns image builds, registry publication, digest-bound dependency collection, and catalog updates.

## Proposal

Split CANN vLLM recipes by base OS, following upstream `vllm-project/vllm-ascend`'s `Dockerfile.*.openEuler` separation:

- Keep [pack/cann/Dockerfile.vllm](../pack/cann/Dockerfile.vllm) for Ubuntu-based variants (`a3`, `910b`, `310p`).
- Add `pack/cann/Dockerfile.vllm.openeuler` for openEuler 24.03-based variants (`950`), keeping all shared runtime layers, patches, HIXL host-library rebuild, symbol-pairing gate, `vllm-router`, and Python extras aligned with `Dockerfile.vllm`.
- Extend matrix rules, Dockerfile resolution, and build workflows so a rule can opt into an OS-specific Dockerfile suffix while default rules keep existing behavior unchanged.
- Update the active `cann/vllm` 950 rule in [pack/matrix.yaml](../pack/matrix.yaml) to `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler` using the openEuler recipe.
- Stage one parameterized post operation under `pack/.post_operation/` to rebuild `cann9.2-950-vllm0.30.0` (from `v0.30.0.post2-a5-openeuler`) and `cann9.2-950-vllm0.32.0` (from `v0.32.0rc1-a5-openeuler`) in place, and add the missing `0.30.0.post2` `prepared` row for 950 in [docs/support-records.md](../docs/support-records.md).
- Update [.auto-sync/instructions.md](../.auto-sync/instructions.md), [.auto-sync/checks/validate_candidate.py](../.auto-sync/checks/validate_candidate.py), [.auto-sync/digests.lock.json](../.auto-sync/digests.lock.json), and packaging guides to enforce the policy automatically.

### User Stories

#### Story 1
As a GPUStack operator deploying vLLM on Ascend 950 (A5), I want `cann/vllm` 950 images to build from upstream openEuler base images (`quay.io/ascend/vllm-ascend:*-a5-openeuler`) using a clean openEuler recipe while non-950 variants (`a3`, `910b`, `310p`) keep Ubuntu, so that Ascend 950 deployments run on openEuler without cluttering Ubuntu Dockerfiles.

#### Story 2
As a GPUStack maintainer, I want already-published CANN 9.2 950 vLLM images (`cann9.2-950-vllm0.30.0` at `v0.30.0.post2` and `cann9.2-950-vllm0.32.0` at `v0.32.0rc1`) rebuilt from their upstream `-a5-openeuler` base images while keeping their existing image tags, so that every supported 950 vLLM line from `v0.30.0.post2` onward runs on openEuler.

#### Story 3
As a GPUStack maintainer running automated release syncs, I want `.auto-sync` instructions and static validation gates to require `-openeuler` and `Dockerfile.vllm.openeuler` for CANN 950 `vllm` rules and enforce lockstep parity between both CANN vLLM Dockerfiles, so that future upgrades never revert 950 to Ubuntu or drift between the two recipes.

### Core Features & Acceptance Criteria

#### 1. Dedicated openEuler CANN vLLM Recipe (`pack/cann/Dockerfile.vllm.openeuler`)
- Uses `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler` as default `CANN_BASE_IMAGE` and `950` as default `CANN_ARCHS`.
- Installs system tools, locale (`en_US.UTF-8`), timezone (`Asia/Shanghai`), C build tools, `jemalloc`, and SHA-256-verified `tini` (`v0.19.0`, `amd64`/`arm64`) using openEuler 24.03 mechanisms (`dnf`/`yum`, `pkgconf`, `glibc-all-langpacks`, and openEuler paths), with no `apt-get` or `dpkg` calls.
- Asserts at build time that `python` and `python3` resolve to the same `(sys.prefix, purelib, platlib)` environment (preventing `collect_dependencies.py` interpreter-ambiguity failures), that `/usr/lib64/libjemalloc.so.2` exists, and that both `libcann_hixl.so` and `libllm_datadist.so` exist for non-`310p` builds before running the `HIXL_DATADIST_MISMATCH` symbol-pairing check.
- Preloads `libjemalloc.so.2` from `/usr/lib64/libjemalloc.so.2` (not `/usr/lib/$(uname -m)-linux-gnu/libjemalloc.so.2`) in the hijacked `vllm` wrapper script.
- Preserves HIXL host-library rebuild, `HIXL_DATADIST_MISMATCH` symbol-pairing gate, `vllm-router`, Ray, conditional LMCache, Mooncake, conditional Omni, patch application, Python extras (`librosa`, `soundfile`, `mistral_common[audio]`, `fastokens`), runtime `ENV` variables, and `ENTRYPOINT [ "tini", "--" ]`.
- Keeps shared build-argument defaults and runtime pins identical to [pack/cann/Dockerfile.vllm](../pack/cann/Dockerfile.vllm) (`PYTHON_VERSION`, `CANN_VERSION`, `VLLM_VERSION`, `VLLM_TORCH_VERSION`, `VLLM_LMCACHE_VERSION`, `VLLM_LMCACHE_ASCEND_VERSION`, `VLLM_MOONCAKE_VERSION`, `VLLM_ROUTER_VERSION`, `VLLM_HIXL_COMMIT`, `VLLM_OMNI_COMMIT`, `ray[client]`/`ray[default]`, and `fastokens`).

#### 2. OS-Specific Dockerfile Selection in Matrix Expansion and Pack Plumbing
- [pack/resolve_dockerfile.sh](../pack/resolve_dockerfile.sh) supports an optional constrained 5th argument `[flavor]` (`^[a-z0-9][a-z0-9_-]*$`), resolving `Dockerfile.<service>.<flavor>` when requested, never falling back to historical combined `Dockerfile` when a flavor is set, and failing closed when the file is missing or the flavor contains invalid path characters.
- [pack/expand_matrix.sh](../pack/expand_matrix.sh) parses `INPUT_ARGS` once before the loop, resolves `ARG` defaults per rule from that rule's resolved Dockerfile without cross-rule shell env leakage, and emits the workspace-independent `flavor` field (`""` or `"openeuler"`) on each build job.
- [.github/workflows/pack.yml](../.github/workflows/pack.yml) (via `env: INPUT_DOCKERFILE_FLAVOR`) and [Makefile](../Makefile) pass the per-job `flavor` to `resolve_dockerfile.sh` before `docker buildx build`.
- Existing rules without `flavor` resolve `pack/<backend>/Dockerfile.<service>` identically to today, and historical post-operation fallback remains intact.
- [pack/matrix.yaml](../pack/matrix.yaml) updates the `cann/vllm` 950 rule to `flavor: "openeuler"` and `CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler`, leaving `a3`, `910b`, and `310p` unchanged.

#### 3. Parameterized Post Operation for Released `0.30.0.post2` and `0.32.0rc1` 950 Lines
- Adds one post operation under `pack/.post_operation/` with two CANN 9.2 950 rules covering `linux/amd64` and `linux/arm64`:
  - `cann9.2-950-vllm0.30.0` rebuilt from `quay.io/ascend/vllm-ascend:v0.30.0.post2-a5-openeuler` (`VLLM_VERSION=0.30.0`).
  - `cann9.2-950-vllm0.32.0` rebuilt from `quay.io/ascend/vllm-ascend:v0.32.0rc1-a5-openeuler` (`VLLM_VERSION=0.32.0`).
- Preserves existing image tags so `pack/merge_runner.sh` updates the existing `gpustack_runner/runner.py.json` entries in place when Pack runs with `for_release=true`.
- Includes `vllm-router==0.1.17`, the CANN 9.2 HIXL rebuild + symbol-pairing gate, openEuler `libjemalloc.so.2` preload, and applicable version-matched patches.
- Adds `| cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | prepared |` to [docs/support-records.md](../docs/support-records.md) and logs the pending operation in [pack/.post_operation/README.md](../pack/.post_operation/README.md).
- Matrix expansion for this post operation succeeds offline for both tags across `linux/amd64` and `linux/arm64`.

#### 4. Auto-Sync Policy, Validator Gates, and Documentation
- [.auto-sync/instructions.md](../.auto-sync/instructions.md) adds `pack/cann/Dockerfile.vllm.openeuler` to `cann/vllm` ownership and writable paths, documents the `950 -> -a5-openeuler` rule, requires lockstep updates across both `cann/vllm` Dockerfiles, stays within the 24,576-byte instruction size budget, and requires `cann/vllm` to settle as `"blocked"` if an upstream release lacks a verified multi-arch `-a5-openeuler` image.
- [.auto-sync/checks/validate_candidate.py](../.auto-sync/checks/validate_candidate.py) enforces:
  - `pack/cann/Dockerfile.vllm.openeuler` is allowlisted in `allowed_dockerfiles` for `cann`.
  - Matrix rule schema accepts optional constrained `flavor` with strict validation.
  - Every `cann/vllm` matrix rule with `CANN_ARCHS=950` uses `flavor: "openeuler"` and a `-openeuler` `CANN_BASE_IMAGE` tag (falling back to the resolved Dockerfile's defaults when omitted from synthetic rule args).
  - Every non-950 `cann/vllm` matrix rule uses the default Ubuntu recipe (`flavor` unset) and a non-`-openeuler` `CANN_BASE_IMAGE` tag.
  - Both `pack/cann/Dockerfile.vllm` and `pack/cann/Dockerfile.vllm.openeuler` pass required-ARG, engine/plugin version, companion pin, patch reference, HIXL symbol-pairing, and `_validate_pack_scripts` flavored resolution checks.
  - Shared pins (`PYTHON_VERSION`, `CANN_VERSION`, `VLLM_VERSION`, `VLLM_TORCH_VERSION`, `VLLM_LMCACHE_VERSION`, `VLLM_LMCACHE_ASCEND_VERSION`, `VLLM_MOONCAKE_VERSION`, `VLLM_ROUTER_VERSION`, `VLLM_HIXL_COMMIT`, `VLLM_OMNI_COMMIT`, `ray[client]`/`ray[default]`), shared patch references, and HIXL pairing stay identical between `pack/cann/Dockerfile.vllm` and `pack/cann/Dockerfile.vllm.openeuler`; drift fails validation.
  - `fastokens==...` stays identical across all 4 vLLM Dockerfiles (`cuda`, `rocm`, `cann`, `cann.openeuler`).
- [.auto-sync/digests.lock.json](../.auto-sync/digests.lock.json) is refreshed to match the updated `.auto-sync/instructions.md` and `.auto-sync/checks/validate_candidate.py` under the `loopwright.dev/digests/tree/v1` hash format verified by `tests/pack/test_validate_candidate.py`.
- [docs/packaging.md](../docs/packaging.md), [docs/release-automation.md](../docs/release-automation.md), and [AGENTS.md](../AGENTS.md) document the optional recipe `flavor` suffix and 950 openEuler rule.
- Offline test suites (`tests/gpustack_runner`, `tests/pack`), workflow lint, `mkdocs build --strict`, and pre-commit hooks pass, including positive and negative behavior tests for every new gate.

### Notes / Constraints / Caveats

- **Image tag stability**: The released tags (`cann9.2-950-vllm0.30.0`, `cann9.2-950-vllm0.32.0`, `cann9.3-950-vllm0.34.0`) do not carry an OS suffix and MUST NOT change.
- **Writable auto-sync scope**: [.auto-sync/taskpack.yaml](../.auto-sync/taskpack.yaml) already grants `pack/cann/**` writable scope, so `pack/cann/Dockerfile.vllm.openeuler` requires no scope expansion in `taskpack.yaml`.
- **Two-file parity maintenance**: Splitting into `Dockerfile.vllm` and `Dockerfile.vllm.openeuler` doubles the file count for `cann/vllm` updates; the validator cross-file parity gate is the required control against silent drift.
- **Upstream base image differences**: Upstream `Dockerfile.a5.openEuler` images install Python under `/usr/local/python3.12.x/bin` (on `PATH`), set `ASCEND_TOOLKIT_HOME` to `/usr/local/Ascend/cann-9.2.1` (`0.30.0.post2`/`0.32.0rc1`) or `/usr/local/Ascend/cann-9.3.0` (`0.34.0rc1`), and install `vllm` and `vllm-ascend` editable under `/vllm-workspace/`. Verified against `repo.openeuler.org/openEuler-24.03-LTS` (`OS`, `everything`, `EPOL/main`): `jemalloc`, `pkgconf`, `glibc-all-langpacks`, `glibc-locale-source`, `ffmpeg`, `rdma-core`, `librdmacm-utils`, `infiniband-diags`, `ninja-build`, `ccache`, and `htop` exist as RPMs, while `tini`, `aria2`, `git-lfs`, and `ifstat` do not (`tini` is installed as a SHA-256-verified v0.19.0 binary; unused diagnostic tools are omitted with comments).
- **Initial Pack cache hygiene**: Existing `gpustack/runner-build-cache` entries for `cann9.2-950-vllm0.30.0`, `cann9.2-950-vllm0.32.0`, and `cann9.3-950-vllm0.34.0` hold Ubuntu layers. Dispatch the first migration Pack runs with `with_cache=false` to avoid pulling stale Ubuntu cache metadata.
- **Offline verification boundary**: Local tests and static checks verify matrix expansion, recipe resolution, validator gates, digest lock integrity, and syntax. They do not prove container build success, catalog measurement, or NPU runtime execution until Pack runs and images are tested on Ascend 950 hardware.

### Boundaries

- **Always:**
  - Keep existing `cann9.2-950-vllm0.30.0`, `cann9.2-950-vllm0.32.0`, and `cann9.3-950-vllm0.34.0` image tags unchanged.
  - Preserve Ubuntu builds for `a3`, `910b`, and `310p` without regressions.
  - Keep the HIXL symbol-pairing gate (`HIXL_DATADIST_MISMATCH`) and `vllm-router` presence check in all rebuilt 950 images.
  - Refresh [.auto-sync/digests.lock.json](../.auto-sync/digests.lock.json) whenever `.auto-sync/instructions.md` or `.auto-sync/checks/` changes.
  - Quote shell expansions and pass subprocess arguments as arrays in Bash scripts.
- **Ask first:**
  - Running `make package` or dispatching the Pack workflow (image production and registry pushes).
  - Switching any non-950 CANN variant, `cann/sglang`, or `mindie-motor` to openEuler.
  - Changing `cann9.1-950-vllm0.30.0` or deprecating historical published rows.
- **Never:**
  - Silently fall back a 950 `cann/vllm` rule to an Ubuntu `-a5` base image when `-a5-openeuler` is missing or unverified.
  - Fabricate or hand-edit dependency versions in [gpustack_runner/runner.py.json](../gpustack_runner/runner.py.json).
  - Mark a new [docs/support-records.md](../docs/support-records.md) row `published` manually (only Pack promotes `prepared` to `published`).
  - Modify protected or out-of-scope backend recipes (`cuda`, `rocm`, `mindie`, `sglang`).

### Risks and Mitigations

- **openEuler 24.03 package-name or repo gaps** (`tini`, `aria2`, `git-lfs`, and `ifstat` are absent from openEuler 24.03-LTS repos) → Install `tini` v0.19.0 as a SHA-256-verified binary for `amd64`/`arm64`, use verified openEuler RPM equivalents (`pkgconf`, `glibc-all-langpacks`, `jemalloc`, `librdmacm-utils`, `bind-utils`, `procps-ng`), and omit unused Ubuntu diagnostic packages with inline comments.
- **Python interpreter ambiguity in `pack/collect_dependencies.py`** (`SELECT_INTERPRETER` fails if `python` and `python3` on `PATH` resolve to different Python environments, such as `/usr/local/python3.12.x/bin` vs system `/usr/bin/python3`) → Create `python` next to `$(command -v python3)` only when absent, and assert identical `(sys.prefix, purelib, platlib)` for `python` and `python3` at build time.
- **Silent HIXL symbol-pairing gate skip on CANN path drift** (`if [[ -f "${hixl_host}" && -n "${datadist}" ]]` skips silently if `ASCEND_HOME_PATH` is unset or mismatched) → Assert that both `hixl_host` and `datadist` are non-empty existing files for non-`310p` builds before running `comm -23`, failing closed on any missing library.
- **`pack/expand_matrix.sh` `INPUT_ARGS` loop-mutation bug and cross-rule env leakage** (existing loop mutates `INPUT_ARGS` from string to JSON on iteration 1 and sources `envs_dedicated` into the top-level shell) → Parse `INPUT_ARGS` once before the per-rule loop, isolate rule env evaluation, emit workspace-independent `flavor`, and lock both behaviors with unit tests.
- **Two-Dockerfile pin or patch drift during future auto-sync runs** → Enforce strict cross-file parity (shared ARGs including `VLLM_OMNI_COMMIT`, `ray`, `fastokens` across all 4 vLLM Dockerfiles, patch hooks, and HIXL pairing) in [.auto-sync/checks/validate_candidate.py](../.auto-sync/checks/validate_candidate.py) with negative behavior tests so any one-sided edit fails CI.
- **Post-operation vLLM patch version mismatch** (`HEAD`'s `001_wrong_dp_ray.patch` applies cleanly to `v0.32.0`/`v0.34.0` under `--fuzz=0`, whereas `v0.30.0` requires the historical `20ced93` patch) → Vendor both `patches/vllm/0.30.0/001_wrong_dp_ray.patch` and `patches/vllm/0.32.0/001_wrong_dp_ray.patch` inside the post-op context and select by `${VLLM_VERSION}`.
- **Breaking existing `resolve_dockerfile.sh`, `expand_matrix.sh`, or `test_probe_wiring.py` callers** → Keep `[flavor]` optional, guard historical combined-`Dockerfile` fallback with `-z "${FLAVOR}"`, pass `INPUT_DOCKERFILE_FLAVOR` via `env:` in `pack.yml`, and update `test_probe_wiring.py` service-name parsing alongside regression tests.
- **Exceeding `.auto-sync/instructions.md` 24 KiB budget or leaving `.auto-sync/digests.lock.json` stale** (`instructions.md` has 3,775 bytes of headroom) → Keep new instructions concise, update `digests.lock.json` using the exact `loopwright.dev/digests/tree/v1` hash format, and verify both with `tests/pack/test_validate_candidate.py`.

## Design Details

### Commands

**Build & test environment:** Local macOS workspace (repository root) for offline unit/behavior tests, workflow linting, strict docs build, pre-commit hooks, and `digests.lock.json` verification (`uv`, `pytest`, `yq`, `jq`, `bash`, and `docker` confirmed available; read-only smoke check passed 102/102 tests). Actual container builds and registry publication run later via GitHub Actions Pack (`for_release=true`, recommended `with_cache=false` on the first migration run).

```sh
make prepare
uv sync --locked --all-packages
uv run pytest tests/gpustack_runner
uv run pytest tests/pack
uv run python .auto-sync/checks/lint_workflows.py
uv run mkdocs build --strict
uv run pre-commit run --all-files --show-diff-on-failure
```

### Project Structure

```text
pack/
├── matrix.yaml                               # Active build rules (950 rule selects openEuler recipe)
├── resolve_dockerfile.sh                     # Resolves Dockerfile.<service>[.<flavor>] per job
├── expand_matrix.sh                          # Per-rule Dockerfile ARG merge and job matrix expansion
├── cann/
│   ├── Dockerfile.vllm                       # Ubuntu recipe for a3, 910b, 310p
│   ├── Dockerfile.vllm.openeuler             # New openEuler 24.03 recipe for 950 (A5)
│   └── patches/                              # Shared vllm, vllm_ascend, vllm_omni, hixl patches
└── .post_operation/
    ├── README.md                             # Post-operation ledger
    └── 20261213_cann_950_openeuler/          # Parameterized rebuild for 0.30.0.post2 & 0.32.0rc1
.auto-sync/
├── instructions.md                           # Updated cann/vllm ownership and 950 openEuler policy
├── digests.lock.json                         # Synced SHA-256 digests for instructions and checks
└── checks/validate_candidate.py              # 950 openEuler gate + dual-Dockerfile parity gate
.github/workflows/pack.yml                    # Passes per-job resolved Dockerfile to buildx
Makefile                                      # Passes per-job resolved Dockerfile in local package target
docs/
├── support-records.md                        # Adds prepared row for cann 9.2 950 0.30.0.post2
├── packaging.md                              # Documents optional Dockerfile.<service>.<flavor> rule
└── release-automation.md                     # Documents 950 openEuler auto-sync policy
tests/pack/                                   # Offline unit & behavior tests for resolution, matrix, validator
```

### Code Style

Real snippet from [pack/resolve_dockerfile.sh](../pack/resolve_dockerfile.sh) showing the repository's Bash and fail-closed conventions:

```bash
#!/usr/bin/env bash

set -eo pipefail

# Usage: resolve_dockerfile.sh <pack directory> <backend> <service> [post operation]
WORKSPACE="${1:?Pack directory is required}"
BACKEND="${2:?Backend is required}"
SERVICE="${3:?Service is required}"
POST_OPERATION="${4:-}"

if [[ -n "${POST_OPERATION}" ]]; then
    WORKSPACE="${WORKSPACE}/.post_operation/${POST_OPERATION}"
fi

DOCKERFILE="${WORKSPACE}/${BACKEND}/Dockerfile.${SERVICE}"
if [[ -f "${DOCKERFILE}" ]]; then
    printf '%s\n' "${DOCKERFILE}"
elif [[ -n "${POST_OPERATION}" && -f "${WORKSPACE}/${BACKEND}/Dockerfile" ]]; then
    # Only explicit historical operations retain combined filenames.
    printf '%s\n' "${WORKSPACE}/${BACKEND}/Dockerfile"
else
    echo "[ERROR]: Dockerfile not found for backend '${BACKEND}', service '${SERVICE}': ${DOCKERFILE}" >&2
    exit 1
fi
```

Key conventions:
- Bash scripts use `set -eo pipefail`, quoted expansions, and fail closed with `[ERROR]: ... >&2`.
- Python automation uses Python 3.10+, `from __future__ import annotations`, typed data, small functions, and offline behavior tests asserting observable rules rather than live catalog fixtures.
- Dockerfiles place compatibility reasons in comments beside their owning `ARG` or `RUN` blocks and use heredoc syntax for multiline `RUN` steps.

### Implementation Plan

- [x] **T1 · Flavored Dockerfile resolution and matrix expansion plumbing**
      Blocked by: None
      Owns: `pack/resolve_dockerfile.sh`, `pack/expand_matrix.sh`, `.github/workflows/pack.yml`, `Makefile`, `tests/pack/test_dockerfile_selection.py`, `tests/pack/test_probe_wiring.py`
      Gate: review
      Acceptance: `pack/resolve_dockerfile.sh` accepts an optional validated 5th argument `[flavor]` (`^[a-z0-9][a-z0-9_-]*$`), resolves `Dockerfile.<service>.<flavor>`, never falls back to combined `Dockerfile` when a flavor is specified, and preserves 3/4-arg behavior. `pack/expand_matrix.sh` parses `INPUT_ARGS` once outside the loop, merges `full_args` per rule from each rule's resolved Dockerfile without cross-rule env leakage, and emits workspace-independent `flavor` on every `build_jobs` entry. `.github/workflows/pack.yml` (via `env: INPUT_DOCKERFILE_FLAVOR`) and `Makefile` pass `flavor` to `resolve_dockerfile.sh`. `test_probe_wiring.py` extracts service names from `Dockerfile.<service>[.<flavor>]`, and both test suites cover positive/negative flavored resolution and expansion.
      Verify: `uv run pytest tests/pack/test_dockerfile_selection.py tests/pack/test_probe_wiring.py tests/pack/test_collect_dependencies.py`

- [ ] **T2 · Active CANN 950 openEuler recipe and matrix rule (v0.34.0rc1)**
      Blocked by: T1
      Owns: `pack/cann/Dockerfile.vllm.openeuler`, `pack/matrix.yaml`
      Gate: review
      Acceptance: `pack/cann/Dockerfile.vllm.openeuler` builds on `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler` (`CANN_ARCHS=950`) using openEuler 24.03 RPMs (`dnf`/`yum`, `pkgconf`, `glibc-all-langpacks`, `jemalloc`, etc.), installs SHA-256-verified `tini` v0.19.0 for `amd64`/`arm64`, asserts identical `python`/`python3` environments (`sys.prefix`, `purelib`, `platlib`), fails closed on HIXL/datadist presence and `HIXL_DATADIST_MISMATCH`, asserts and preloads `/usr/lib64/libjemalloc.so.2`, and matches all shared ARGs (`VLLM_OMNI_COMMIT` included), `ray`, `fastokens==0.3.6`, and patches with `pack/cann/Dockerfile.vllm`. `pack/matrix.yaml` updates only the `cann/vllm` 950 rule to `flavor: "openeuler"` and `CANN_BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler`, leaving `a3`, `910b`, and `310p` unchanged.
      Verify: `uv run pytest tests/pack/test_dockerfile_selection.py tests/pack/test_probe_wiring.py`

- [ ] **T3 · Parameterized CANN 9.2 950 openEuler post operation (v0.30.0.post2 & v0.32.0rc1)**
      Blocked by: T1
      Owns: `pack/.post_operation/20261213_cann_950_openeuler/**`, `pack/.post_operation/README.md`, `docs/support-records.md`, `tests/pack/test_cann_950_openeuler_post_op.py`
      Gate: review
      Acceptance: Adds `pack/.post_operation/20261213_cann_950_openeuler/` with `matrix.yaml`, openEuler `cann/Dockerfile.vllm`, and vendored patches (`hixl/001_channel_generation.patch`, `vllm_ascend/001_remote_host_port.patch`, `vllm/0.30.0/001_wrong_dp_ray.patch`, `vllm/0.32.0/001_wrong_dp_ray.patch`). Rebuilds `cann9.2-950-vllm0.30.0` (from `v0.30.0.post2-a5-openeuler`, `lmcache 0.4.4`, `lmcache-ascend 0.5.6`, `mooncake 0.3.11.post1`) and `cann9.2-950-vllm0.32.0` (from `v0.32.0rc1-a5-openeuler`, LMCache disabled, `mooncake 0.3.14`), both with CANN 9.2 HIXL (`60dbe9d1d7d9a7eef04bc3dbf84edbad2188230a`), fail-closed HIXL pairing gate, `vllm-router==0.1.17`, `fastokens==0.2.0`, same-env Python assertion, and `/usr/lib64/libjemalloc.so.2`. Adds `prepared` support row `cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64` in `docs/support-records.md` and pending entry in `pack/.post_operation/README.md`. Sandbox test proves matrix expansion (4 jobs), `merge_runner.sh` in-place update without leaking `flavor`, and `promote_support.py` promotion.
      Verify: `uv run pytest tests/pack/test_cann_950_openeuler_post_op.py tests/pack/test_merge_runner.py tests/pack/test_promote_support.py`

- [ ] **T4 · Auto-sync validator gates, instructions, and digest lock**
      Blocked by: T1, T2, T3
      Owns: `.auto-sync/checks/validate_candidate.py`, `.auto-sync/instructions.md`, `.auto-sync/digests.lock.json`, `tests/pack/test_validate_candidate.py`
      Gate: review
      Acceptance: `validate_candidate.py` allowlists `pack/cann/Dockerfile.vllm.openeuler`, validates constrained `flavor` in `pack/matrix.yaml`, enforces `CANN_ARCHS=950` -> `flavor: "openeuler"` + `-openeuler` base tag and non-950 -> no `flavor` + non-`-openeuler` base tag (falling back to resolved Dockerfile defaults when omitted from rule args), enforces cross-file parity (shared ARGs including `VLLM_OMNI_COMMIT`, `ray`, patch hooks, HIXL symbol-pairing gate) between `Dockerfile.vllm` and `Dockerfile.vllm.openeuler`, enforces `fastokens` lockstep across all 4 vLLM Dockerfiles, resolves flavored rules in `_validate_pack_scripts`, and handles dual CANN Dockerfiles cleanly in `_validate_router_reconciliation`. `.auto-sync/instructions.md` documents the new file and 950 openEuler / blocked policy while staying `<= 24576` bytes. `.auto-sync/digests.lock.json` matches updated SHA-256 digests. Positive and negative behavior tests cover every new rejection gate.
      Verify: `uv run pytest tests/pack/test_validate_candidate.py`

- [ ] **T5 · Documentation alignment and full integration verification**
      Blocked by: T1, T2, T3, T4
      Owns: `docs/packaging.md`, `docs/release-automation.md`, `AGENTS.md`
      Acceptance: Documents `flavor` (`Dockerfile.<service>.<flavor>`), the CANN 950 openEuler policy, and the `with_cache=false` guidance for base-OS swaps. Full offline test suite, workflow lint, strict MkDocs build, and all-file pre-commit hooks pass cleanly.
      Verify: `uv run pytest tests/gpustack_runner tests/pack && uv run python .auto-sync/checks/lint_workflows.py && uv run mkdocs build --strict && uv run pre-commit run --all-files --show-diff-on-failure`

### Test Plan
[ ] I/we understand the owners of the involved components may require updates to existing tests to make this
code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Update `tests/pack/test_probe_wiring.py` to parse service names from `Dockerfile.<service>[.<flavor>]` (`path.name.split(".", 2)[1]`) instead of `path.suffix[1:]`, and pass `INPUT_DOCKERFILE_FLAVOR` when exercising `pack.yml`'s `Get Metadata` step.
- Update `tests/pack/test_dockerfile_selection.py` (`test_build_entry_point_selection`) so both `make` and `workflow` entry-point checks cover default (`flavor=""`) and flavored (`flavor="openeuler"`) selection.

#### Unit tests
- `tests/pack/test_dockerfile_selection.py`: `2026-12-13` - cover flavored `resolve_dockerfile.sh` positive resolution (active & post-op), fail-closed missing flavored recipe (confirming no fallback to combined `Dockerfile` or unsuffixed recipe), invalid/path-traversal flavor rejection, multi-flavor per-rule `full_args` isolation, non-empty `INPUT_ARGS` across multiple rules, and `Dockerfile.vllm.openeuler` HIXL/router assertions.
- `tests/pack/test_probe_wiring.py`: `2026-12-13` - verify `pack/cann/Dockerfile.vllm.openeuler` terminates at `AS vllm`, carries `ENTRYPOINT`, and has no legacy probe instrumentation.
- `tests/pack/test_validate_candidate.py`: `2026-12-13` - positive baseline pass (`instructions.md <= 24576` bytes, synced `digests.lock.json`, existing router-reconciliation test preserved) plus individual negative rejection tests for invalid `flavor`, 950 missing `flavor` or `-openeuler` tag, non-950 using `flavor` or `-openeuler`, shared-ARG drift (including `VLLM_OMNI_COMMIT`), `ray` drift, `fastokens` drift across all 4 vLLM Dockerfiles, patch-hook drift, missing HIXL pairing gate in `Dockerfile.vllm.openeuler`, and invalid `Dockerfile.vllm.openeuler` defaults.
- `tests/pack/test_cann_950_openeuler_post_op.py`: `2026-12-13` - verify vendored patches apply cleanly (`--fuzz=0`) against pinned pre-image hunks and post-op matrix expands to all 4 `cann9.2-950` platform jobs.

#### Integration tests
- `tests/pack/test_collect_dependencies.py`: verify `expand_matrix.sh` output with `flavor` passes `collect_dependencies.py freeze` and rerun `--previous` equality checks with deterministic `matrix_digest`.
- `tests/pack/test_cann_950_openeuler_post_op.py`: sandbox `merge_runner.sh` + `promote_support.py` run in post-operation mode for `cann9.2-950-vllm0.30.0` (`0.30.0.post2`) and `cann9.2-950-vllm0.32.0` (`0.32.0rc1`) across `linux/amd64` and `linux/arm64`, confirming in-place catalog updates without leaking `flavor`, `original_backend_version == "9.2.1"`, promotion of `0.30.0.post2` to `published`, and non-promotion on partial single-platform receipts.
- Repository-wide checks: `uv run pytest tests/gpustack_runner tests/pack`, `uv run python .auto-sync/checks/lint_workflows.py`, `uv run mkdocs build --strict`, `uv run pre-commit run --all-files --show-diff-on-failure`.

#### e2e tests
- Offline CI cannot build multi-GB CANN images or run Ascend 950 hardware. End-to-end validation runs after PR merge via two authorized GitHub Actions Pack dispatches (`for_release=true`, `with_cache=false`):
  1. Active matrix: `backend=cann`, `target=vllm`, `tag=cann9.3-950-vllm0.34.0`.
  2. Post operation: `post_operation=20261213_cann_950_openeuler`, `backend=cann`, `target=vllm`.
- Pack verifies native-runner image build, digest-bound `collect-record` (single unambiguous Python 3.12 environment, measured `vllm-ascend` versions), manifest publication, catalog PR, and `docs/support-records.md` promotion; GPU inference and PD transfers are subsequently verified on Ascend 950 (A5) hardware.

## Alternatives

1. **Single unified `pack/cann/Dockerfile.vllm` with runtime OS detection (`apt-get` vs `dnf`/`yum`)**
   - Pros: Zero changes to `resolve_dockerfile.sh`, `expand_matrix.sh`, `pack.yml`, and `Makefile`; only one file to update during auto-sync.
   - Why not: Mixing Debian and RPM package lists, repo handling, and library paths inside one Dockerfile reduces readability and diverges from upstream `vllm-project/vllm-ascend`'s `Dockerfile.*.openEuler` layout. Separating `Dockerfile.vllm.openeuler` keeps each OS recipe clear, while the validator parity gate controls drift.
2. **Two separate post operations for `0.30.0.post2` and `0.32.0rc1` (or including `0.34.0rc1` in a post operation)**
   - Pros: Isolates each historical line in its own folder.
   - Why not: `0.30.0.post2` and `0.32.0rc1` share CANN 9.2.1 openEuler 24.03, the same HIXL 9.2 pin, the same `vllm` port patch, and disabled Omni. Splitting them duplicates the post-op Dockerfile and requires two Pack runs and two catalog PRs. Putting `0.34.0rc1` in a post operation would leave the active `pack/cann/Dockerfile.vllm.openeuler` unexercised by Pack.
3. **Document the 950 openEuler rule in `.auto-sync/instructions.md` without validator gates**
   - Pros: Smaller initial diff in `.auto-sync/checks/validate_candidate.py`.
   - Why not: Instruction-only rules have historically drifted in unattended auto-sync runs (for example HIXL pairing and router reconciliation before commit `51564af`). Splitting into two Dockerfiles increases one-sided edit risk unless validated statically.

## Open Questions

1. **LMCache-Ascend 0.5.6 build on openEuler 24.03 (`0.30.0.post2`)**: Confirm during the first Pack build of `20261213_cann_950_openeuler` that `lmcache==0.4.4` + `lmcache-ascend==0.5.6` compiles cleanly on `v0.30.0.post2-a5-openeuler` (parameterized via `VLLM_LMCACHE_VERSION` / `VLLM_LMCACHE_ASCEND_VERSION` in the post-op `matrix.yaml` if an adjustment is needed).
2. **Ascend 950 (A5) hardware runtime verification**: Confirm after Pack publishes the rebuilt openEuler images that inference, `vllm-router`, Mooncake KV transfers, and HIXL peer-restart recovery run cleanly on Ascend 950 (A5) hardware across `0.30.0.post2`, `0.32.0rc1`, and `0.34.0rc1`.
