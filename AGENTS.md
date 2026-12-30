# GPUStack Runner

GPUStack Runner registers accelerated backends and inference services for GPUStack.
This repository also maintains their container recipes and measured package catalog.

## Finding sources

Start with the guide for the affected contract:

| Task | Guide | Source entry points |
| --- | --- | --- |
| Runner selection and public API | [API reference](docs/modules/gpustack_runner.md) | `gpustack_runner/runner.py`, `__init__.py`, `__main__.py` |
| Supported versions and platforms | [Supported runners](docs/supported-runners.md) | `gpustack_runner/runner.py.json`, `pack/matrix.yaml`, `docs/support-records.md` |
| Recipes and image production | [Packaging](docs/packaging.md) | `pack/<backend>/Dockerfile.<service>[.<flavor>]`, `resolve_dockerfile.sh`, `expand_matrix.sh`, `.github/workflows/pack.yml` |
| Installed dependencies | [Dependency metadata](docs/dependency-metadata.md) | `pack/dependencies.json`, `probe_dependencies.py`, `collect_dependencies.py`, `promote_support.py`, `merge_runner.sh` |
| Release proposals and PR revisions | [Release automation](docs/release-automation.md) | `.auto-sync/taskpack.yaml`, `.auto-sync-unsure/taskpack.yaml`, `.auto-gate/taskpack.yaml`, `.github/workflows/{auto-sync,auto-sync-unsure,auto-gate}.yml` |

Confirm the checkout, branch, uncommitted changes, and relevant dependency versions before editing.
Search local source with `rg`. An index or guide points to evidence; it does not prove current behavior.
For an error, search its stable text first. Then inspect upstream issues, their resolutions, and linked fixes.
Confirm that the selected version contains the fix.

Cite file locations or exact upstream revisions for consequential claims.
Separate measured behavior, upstream statements, inference, and unknown results.
Guides describe usage; [specs](specs/) preserve design decisions; current source establishes implemented behavior.
Report disagreements with their conditions instead of silently choosing a source.
Update README links and MkDocs navigation when adding or moving a guide.

## Coding conventions

Keep changes focused on the requested behavior. Preserve surrounding style and public API compatibility.
Use Python 3.10 or later, typed data, and small functions. Keep automation outside the public library.
Use Bash for shell scripts. Quote expansions and pass subprocess arguments as arrays.
Serialize JSON and YAML as data. NEVER execute PR comments or model output as shell code; they are untrusted input.
Keep comments short. State the rule and its reason, rather than task identifiers or revision history.
Write repository documentation in concise English.

Active recipes use `pack/<backend>/Dockerfile.<service>[.<flavor>]` (such as `pack/cann/Dockerfile.vllm.openeuler` for CANN 950 openEuler) and the matching service target.
Resolve files through `pack/resolve_dockerfile.sh`; historical combined-`Dockerfile` fallback is limited to explicit post operations without a flavor.
Keep version and patch compatibility reasons beside their owning declarations.
Review every affected patch: retain, adapt, remove, or add. Check application against the exact selected source revision.
Patch application and available manifests do not prove image execution or GPU compatibility.

The generated catalog records measured final-image dependencies per CPU platform.
NEVER invent catalog package versions from build arguments; declared and installed versions can differ.
An absent `dependencies` field means unknown collection. An empty map means successful collection without configured packages.
A missing map key means the mapping recorded nothing: the package is absent, or installed under a name the mapping does not cover. Preserve raw installed versions and ordered aliases.
Pack owns digest-bound collection and catalog updates. Local image builds do not perform that collection.

## Development and verification

Run commands from the repository root:

```sh
make prepare
uv sync --locked --all-packages
uv run pytest tests/gpustack_runner
uv run pytest tests/pack
uv run mkdocs build --strict
```

Use focused tests while editing, then the full suite at integration checkpoints.
Add behavior tests with positive and negative cases. Confirm a new rejection gate rejects a known bad input.
Assert observable results, rather than wording, counts, or implementation structure alone.
Fixtures stay at the logic level: execute recipe scripts with self-contained fakes, and
never assert repository documentation state or the presence of code segments in repository files.
Use local HTTP, MCP, registry, and GitHub fixtures with fake credentials.
Keep temporary settings, logs, and fixtures containing credentials outside tracked paths.
Offline tests must not call paid models, write to GitHub, build service images, run Pack, or require GPUs.

Run scoped hooks during shared-checkout work:

```sh
uv run pre-commit run --files <changed-files> --show-diff-on-failure
```

At integration, run `uv run pytest` and all-file hooks. Inspect any changes from fixing hooks.
Use `.auto-sync/checks/lint_workflows.py` as the [workflow lint entry point](docs/release-automation.md#local-verification).
`make build` builds the Python distribution and regenerates version metadata; inspect its changes.
`make ci` also installs dependencies and hooks, cleans files, and builds. It is unsuitable as an unattended proposal check.
Run `make package` or Pack only when image production is explicitly authorized.

## Release automation

Use `loopwright step next --taskpack .auto-sync/taskpack.yaml` (with the portable `loopwright-step` skill from `gpustack/loopwright`) for local upstream discovery or an authorized `/auto-sync` revision; see [Release automation](docs/release-automation.md#local-verification).
Use [runner-release](.agents/skills/runner-release/SKILL.md) to cut package releases (tag, notes, promotion) and to align README and supported-runners documentation with published support records.
The `sync` job in `.github/workflows/auto-sync.yml` invokes `gpustack/loopwright` (pinned to `v0.0.10`, `mode: auto`) with `.auto-sync/taskpack.yaml` and `.auto-sync/instructions.md`.
The taskpack also owns `.auto-sync/proposal.json`, `.auto-sync/digests.lock.json`, `.auto-sync/checks/`, and `.auto-sync/memory/`.
Refresh `.auto-sync/digests.lock.json` with `loopwright digest sync --taskpack .auto-sync/taskpack.yaml --repo .` whenever `.auto-sync/instructions.md` or `.auto-sync/checks/` changes, and likewise for `.auto-sync-unsure/digests.lock.json` and `.auto-gate/digests.lock.json`.
Loopwright runs the author in an isolated candidate workspace with mediated `read`, `write`, `edit`, `bash`, and `delete` tools.
It enforces writable and protected scope with `scope.v1`, checks `.auto-sync/proposal.json` with `json-artifact.v1`, and runs `.auto-sync/checks/validate_candidate.sh` with `command.v1` before publishing or updating an `auto-sync/*` PR.
On open `auto-sync/*` PR revisions, `spec.baselineAlignment` (`policy: extract-context`) checks 3-way alignment against `main` before model probes so concurrent `main` updates are preserved or surfaced explicitly.
The agent cannot merge, publish images, invoke Pack, or edit its controlling policy.
If a decision is ambiguous or compatibility evidence is missing, return `blocked` and end the affected work.
If configuration, tools, deadlines, or output validation fail, return `failed`.
Preserve independent candidate results. NEVER wait for interactive approval, login, or clarification in CI; the job must finish.
Preserve human commits, accepted choices, and unrelated versions during revisions.
Human review and merge precede image production. Static checks do not prove obedience to free-text requests or runtime compatibility.

## Contributions

Use Conventional Commits, such as `fix: preserve unknown dependency metadata`.
Certify each contribution under [DCO](DCO) with `git commit -s`.
Use your own contributor identity; a sign-off certifies the origin of the contribution.
Repository text does not establish whether the organization DCO app enforces sign-offs.
Companies and projects can submit their usage in [ADOPTERS.md](ADOPTERS.md).
