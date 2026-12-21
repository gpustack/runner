# Spec: CANN vLLM LMCache Pairing

Status: Shipped
Type: Feature

## Summary

Enable the LMCache and LMCache-Ascend pair on the CANN vLLM 0.34 recipe line for the
910B and A3 variants, and give auto-sync a `lmcache-ascend` input source so future plugin
releases re-evaluate the pair. [gpustack/gpustack#7344](https://github.com/gpustack/gpustack/issues/7344)
asks for shared LMCache services for vLLM on Ascend; today the recipe pins are empty and the
engine image lacks the `lmcache` module its connector imports.

## Motivation

### Goals

- CANN vLLM runner images carry a working LMCache MP stack, so a GPUStack model on Ascend
  910B/A3 binds a shared LMCache service through `LMCacheMPConnector` without a custom image.
- Auto-sync watches `LMCache/LMCache-Ascend` releases and keeps the pair current, or records
  why it holds, with no manual research per release.
- Success is testable: recipe pins set, stage tests green, sync rules updated, static checker
  accepts the new upstream, digests refreshed.

### Non-Goals

- No LMCache server or GPUStack provider changes; that work lives in gpustack/gpustack.
- No 950 or 310p enablement while upstream lists them unsupported.
- No CUDA/ROCm LMCache pin changes; their lockstep rule is separate.
- No CANN engine or plugin line bump; the recipe stays on vLLM 0.34.0 with vllm-ascend
  v0.34.0rc1.

## Proposal

Pin the same-number pair `lmcache==0.5.9` + `LMCache-Ascend v0.5.9` on the CANN vLLM recipes,
enabled for a3 and 910b, disabled with recorded reasons for 950 and 310p. Teach auto-sync to
drive the pair from a new `lmcache-ascend` upstream.

### User Stories

#### Story 1

As a GPUStack operator with Ascend 910B/A3 workers, I want the CANN vLLM runner image to ship
a compatible LMCache pair, so that a vLLM model binds a shared LMCache service through
`LMCacheMPConnector` without a custom image.

#### Story 2

As the runner maintainer, I want auto-sync to check LMCache-Ascend releases each run, so that
a new plugin release upgrades or re-evaluates the pair without manual research.

#### Story 3

As a recipe consumer building a default image, I want unsupported variants (950, 310p) to skip
LMCache installation with a stated reason, so that default builds stay valid as upstream
support evolves.

### Core Features & Acceptance Criteria

1. **Recipe pins.** `pack/cann/Dockerfile.vllm` and `pack/cann/Dockerfile.vllm.openeuler`
   declare `VLLM_LMCACHE_VERSION=0.5.9` and `VLLM_LMCACHE_ASCEND_VERSION=0.5.9`;
   `pack/matrix.yaml` passes the pair on the a3 and 910b rules and keeps explicit empty
   overrides on 950 and 310p.
   Acceptance: `uv run pytest tests/pack/test_cann_vllm.py` passes install, disable, and
   skip cases for both recipes.
2. **Stage behavior.** The install stage skips 950 and 310p with a reason, skips when either
   pin is empty, installs the lmcache wheel, clones the plugin at its tag with submodules, and
   installs it with `uv pip install --no-build-isolation`. The image ships
   `ENV LMCACHE_TRACK_USAGE=false`.
   Acceptance: stage tests assert the pip/git/uv invocations and `SOC_VERSION` per variant.
3. **Auto-sync input source.** The taskpack subscribes `lmcache-ascend` (github-release,
   `allowPrerelease: true`); the instructions select the newest stable plugin release that
   supports the line, take a prerelease only when whitelisted and required, treat
   `LMCACHE_UPSTREAM_TAG` as a hint verified against the release's actual code, keep the
   hcomm submodule tag-pinned, and keep 950/310p disabled while upstream lists them
   unsupported. `versions` gains the `lmcache-ascend` key.
   Acceptance: `uv run pytest tests/pack/test_validate_candidate.py` passes;
   `docs/release-automation.md` documents the input.
4. **Regression guards.** The checker accepts the new upstream id and still rejects unknown
   ids; recipe stage behavior is under test.
   Acceptance: scoped pytest runs green; the full suite runs at the integration checkpoint.

### Notes / Constraints / Caveats

- Pairing evidence: vLLM v0.34.0's `requirements/kv_connectors.txt` locks `lmcache >= 0.5.6`;
  the same-number pair 0.5.9 + 0.5.9 is measured with vLLM-Ascend v0.34.0rc1
  (gpustack/gpustack#7344); LMCache's current NPU prerequisites declare vLLM/vLLM-Ascend
  >= 0.23.0, PyTorch >= 2.10.0, CANN >= 9.1.0.
- The plugin's `LMCACHE_UPSTREAM_TAG` anchor is stale: v0.5.9 anchors `v0.5.6` while importing
  `lmcache.v1.common.logging`, which only exists since lmcache v0.5.9. Never pin by the constant
  without checking the release's code.
- Upstream CI does not cover this pair (it tests an older stack or dev); the measured report
  is the runtime evidence. Pack measures final images before publishing.
- The hcomm submodule stays tag-pinned (v9.1.0 across all plugin tags): runtime symbols resolve
  from the container's own `libhccl.so`, and the previously published image shipped the tag pin.
- Runtime caveats from the measured report (grpc transport, `lmcache.mp.use_vmm_api=false`)
  are provider-side settings, not image content.
- The instructions size budget rises 24,576 -> 26,624 bytes for the new input source and its
  pairing rule; `tests/pack/test_validate_candidate.py` enforces it.

### Boundaries

- **Always:** keep both CANN Dockerfiles in lockstep; keep the pair satisfying the engine's
  connector lock; keep 950 and 310p disabled with explicit overrides while upstream lists them
  unsupported.
- **Ask first:** enabling the pair on new hardware variants; taking an LMCache-Ascend
  prerelease when a stable release supports the line.
- **Never:** pin lmcache by the `LMCACHE_UPSTREAM_TAG` constant without code-level verification;
  mix LMCache lines across an engine bump; narrow matrix platforms without evidence.

### Risks and Mitigations

- Risk: no upstream CI covers the (0.5.9, 0.5.9) pair → Mitigation: the measured report,
  stage fail paths, and Pack's pre-publish measurement; every sync re-evaluates on releases.
- Risk: hcomm v9.1.0 headers on a CANN 9.3.0 build are unmeasured upstream → Mitigation: the
  plugin's CMake include shim adapts across hcomm layouts; re-evaluate at the next plugin
  release.
- Risk: anchor rot recurs (the plugin tracks newer lmcache APIs) → Mitigation: the sync rule
  requires code-level pairing verification.
- Risk: published 0.34 rows measure images without lmcache → Mitigation: accepted precedent;
  published rows describe their own builds, and the recipe change rides future builds.

## Design Details

### Commands

Run from the repository root, local environment:

    uv run pytest tests/pack
    uv run pytest tests/gpustack_runner
    uv run mkdocs build --strict
    uv run pre-commit run --files <changed-files> --show-diff-on-failure
    node <loopwright>/packages/cli/dist/main.js digest sync \
        --taskpack .auto-sync/taskpack.yaml --repo .

### Project Structure

- `pack/cann/Dockerfile.vllm`, `pack/cann/Dockerfile.vllm.openeuler` — recipes, kept in
  lockstep.
- `pack/matrix.yaml` — build rules per CANN variant.
- `.auto-sync/taskpack.yaml`, `.auto-sync/instructions.md`,
  `.auto-sync/checks/validate_candidate.py`, `.auto-sync/digests.lock.json` — sync input,
  policy, checker, digests.
- `tests/pack/test_cann_vllm.py`, `tests/pack/test_validate_candidate.py` — behavior tests.
- `docs/release-automation.md` — human documentation of the sync.

### Code Style

Recipe comments state the rule and its reason beside the owning ARG. Stage tests extract the
heredoc, rewrite sandbox paths, and assert only observable behavior. Follow both existing
patterns.

### Implementation Plan

- [x] **T1 · Recipe pins and stage behavior**
      Blocked by: None
      Owns: `pack/cann/Dockerfile.vllm`, `pack/cann/Dockerfile.vllm.openeuler`,
      `pack/matrix.yaml`, `tests/pack/test_cann_vllm.py`
      Gate: review
      Acceptance: pins 0.5.9/0.5.9 on both recipes and the a3/910b matrix rules; 950 and 310p
      skip in-stage and stay empty in the matrix; telemetry env set.
      Verify: `uv run pytest tests/pack/test_cann_vllm.py -q`
- [x] **T2 · Auto-sync input source and policy**
      Blocked by: None
      Owns: `.auto-sync/taskpack.yaml`, `.auto-sync/instructions.md`,
      `.auto-sync/checks/validate_candidate.py`, `tests/pack/test_validate_candidate.py`,
      `docs/release-automation.md`
      Gate: review
      Acceptance: taskpack subscribes lmcache-ascend; instructions carry the verified-pairing
      rule; checker accepts the key; docs table updated.
      Verify: `uv run pytest tests/pack/test_validate_candidate.py -q`
- [x] **T3 · Pairing verification (adversarial)**
      Blocked by: None
      Owns: read-only
      Gate: review
      Acceptance: the pairing decision survives a refutation attempt or is corrected; the
      correction folds into T1/T2.
      Verify: findings recorded against the upstream sources.
- [x] **T4 · Integration checkpoint**
      Blocked by: T1, T2, T3
      Owns: `.auto-sync/digests.lock.json`
      Gate: review
      Acceptance: full suite, strict mkdocs, scoped pre-commit green; digests refreshed
      against the final instructions and checks.
      Verify: the Commands block above.

### Test Plan

[ ] I/we understand the owners of the involved components may require updates to existing
tests to make this code solid enough prior to committing the changes necessary to implement
this enhancement.

#### Prerequisite testing updates

None. The existing harness in `tests/pack/test_cann_vllm.py` already runs recipe heredocs
against fakes; the new cases extend it.

#### Unit tests

- `tests/pack`: `2026-12-21` — stage behavior (skip 950/310p, disable on empty pins, install
  the pinned pair per variant) and checker acceptance of the `lmcache-ascend` versions key
  with unknown-key rejection.

#### Integration tests

- `uv run pytest tests/pack` and `uv run pytest tests/gpustack_runner` at the checkpoint;
  `uv run mkdocs build --strict` for the docs graph.

#### e2e tests

None locally. Image execution and GPU compatibility are proven by Pack's measured builds,
which this repository's offline rules forbid running here. The first built image on 910B or
A3 hardware with a shared LMCache service closes the loop measured by
gpustack/gpustack#7344.

## Alternatives

- Follow the anchor constant (`lmcache 0.5.6`): refuted — plugin v0.5.9 imports
  `lmcache.v1.common.logging`, which only exists since lmcache v0.5.9; the pair fails at
  import.
- Take plugin `v0.6.0rc1`: rejected — it differs from v0.5.9 by one CI-bump commit, same
  anchor, no functional change; stable-first.
- Wait for upstream CI coverage: rejected — a measured report exists, and repo precedent
  permits evidence-based enablement.
- Check out hcomm at a CANN-matched tag: rejected — no stable v9.3.0 hcomm tag exists today,
  and upstream ships tag pins across CANN minors.

## Open Questions

None blocking. The 950 (A5) enablement waits on upstream's hardware matrix; the next sync
picks it up when upstream validates it.
