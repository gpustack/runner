# Supported routers

Standalone CPU router and MindIE-Motor images are cataloged separately from accelerated inference runners in `gpustack_runner/router.py.json`.
See [Router support records](router-support-records.md) for the machine-managed lifecycle state (`prepared` -> `published`) and [Release automation](release-automation.md#standalone-router-images) for how discovery and mirror promotion work.

<!-- supported-routers:start -->
### vLLM Router

| Version | Platforms | Image | Status |
| --- | --- | --- | --- |

### SGLang Router

| Version | Platforms | Image | Status |
| --- | --- | --- | --- |
| `0.1.0` | linux/amd64, linux/arm64 | `gpustack/mirrored-sgl-router:v0.1.0` | prepared |

### MindIE-Motor

| Version | Variant | Engine Pairing | Platforms | Image | Status |
| --- | --- | --- | --- | --- | --- |
<!-- supported-routers:end -->
