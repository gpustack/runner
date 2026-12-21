# Supported routers

Standalone CPU router and MindIE-Motor images are cataloged separately from accelerated inference runners in `gpustack_runner/router.py.json`.
See [Router support records](router-support-records.md) for the machine-managed lifecycle state (`prepared` -> `published`) and [Release automation](release-automation.md#standalone-router-images) for how discovery and mirror promotion work.

<!-- supported-routers:start -->
### vLLM Router

| Version | Platforms | Image | Status |
| --- | --- | --- | --- |
| `0.1.18` | linux/amd64, linux/arm64 | `gpustack/mirrored-vllm-router:v0.1.18` | published |
| `0.1.17` | linux/amd64, linux/arm64 | `gpustack/mirrored-vllm-router:v0.1.17` | published |

### SGLang Router

| Version | Platforms | Image | Status |
| --- | --- | --- | --- |
| `0.1.0` | linux/amd64, linux/arm64 | `gpustack/mirrored-sgl-router:v0.1.0` | published |

### MindIE-Motor

| Version | Variant | Engine Pairing | Platforms | Image | Status |
| --- | --- | --- | --- | --- | --- |
| `3.3.0` | `vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12` | `vllm-ascend` `0.32.0rc1` (a2, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12` | published |
| `3.3.0` | `vllm_ascend0.32.0rc1-a3-ubuntu22.04-py3.12` | `vllm-ascend` `0.32.0rc1` (a3, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0-vllm_ascend0.32.0rc1-a3-ubuntu22.04-py3.12` | published |
| `3.3.0` | `vllm_ascend0.32.0rc1-a5-ubuntu22.04-py3.12` | `vllm-ascend` `0.32.0rc1` (a5, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0-vllm_ascend0.32.0rc1-a5-ubuntu22.04-py3.12` | published |
<!-- supported-routers:end -->
