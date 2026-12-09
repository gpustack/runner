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

### MindIE-Motor

| Version | Variant | Engine Pairing | Platforms | Image | Status |
| --- | --- | --- | --- | --- | --- |
| `3.3.0` | `vllm_ascend0.32.0rc1-a2-openeuler24.03-py3.12` | `vllm-ascend` `0.32.0rc1` (a2, openeuler24.03, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0-vllm_ascend0.32.0rc1-a2-openeuler24.03-py3.12` | prepared |
| `3.3.0` | `vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12` | `vllm-ascend` `0.32.0rc1` (a2, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12` | prepared |
| `3.3.0` | `vllm_ascend0.32.0rc1-a3-openeuler24.03-py3.12` | `vllm-ascend` `0.32.0rc1` (a3, openeuler24.03, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0-vllm_ascend0.32.0rc1-a3-openeuler24.03-py3.12` | prepared |
| `3.3.0` | `vllm_ascend0.32.0rc1-a3-ubuntu22.04-py3.12` | `vllm-ascend` `0.32.0rc1` (a3, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0-vllm_ascend0.32.0rc1-a3-ubuntu22.04-py3.12` | prepared |
| `3.3.0` | `vllm_ascend0.32.0rc1-a5-openeuler24.03-py3.12` | `vllm-ascend` `0.32.0rc1` (a5, openeuler24.03, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0-vllm_ascend0.32.0rc1-a5-openeuler24.03-py3.12` | prepared |
| `3.3.0` | `vllm_ascend0.32.0rc1-a5-ubuntu22.04-py3.12` | `vllm-ascend` `0.32.0rc1` (a5, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0-vllm_ascend0.32.0rc1-a5-ubuntu22.04-py3.12` | prepared |
| `3.3.0b2` | `vllm_ascend0.34.0rc1-a2-openeuler24.03-py3.12` | `vllm-ascend` `0.34.0rc1` (a2, openeuler24.03, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b2-vllm_ascend0.34.0rc1-a2-openeuler24.03-py3.12` | prepared |
| `3.3.0b2` | `vllm_ascend0.34.0rc1-a2-ubuntu22.04-py3.12` | `vllm-ascend` `0.34.0rc1` (a2, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b2-vllm_ascend0.34.0rc1-a2-ubuntu22.04-py3.12` | prepared |
| `3.3.0b2` | `vllm_ascend0.34.0rc1-a3-openeuler24.03-py3.12` | `vllm-ascend` `0.34.0rc1` (a3, openeuler24.03, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b2-vllm_ascend0.34.0rc1-a3-openeuler24.03-py3.12` | prepared |
| `3.3.0b2` | `vllm_ascend0.34.0rc1-a3-ubuntu22.04-py3.12` | `vllm-ascend` `0.34.0rc1` (a3, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b2-vllm_ascend0.34.0rc1-a3-ubuntu22.04-py3.12` | prepared |
| `3.3.0b2` | `vllm_ascend0.34.0rc1-a5-openeuler24.03-py3.12` | `vllm-ascend` `0.34.0rc1` (a5, openeuler24.03, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b2-vllm_ascend0.34.0rc1-a5-openeuler24.03-py3.12` | prepared |
| `3.3.0b2` | `vllm_ascend0.34.0rc1-a5-ubuntu22.04-py3.12` | `vllm-ascend` `0.34.0rc1` (a5, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b2-vllm_ascend0.34.0rc1-a5-ubuntu22.04-py3.12` | prepared |
| `3.3.0b1` | `vllm_ascend0.32.0rc1-a2-openeuler24.03-py3.12` | `vllm-ascend` `0.32.0rc1` (a2, openeuler24.03, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b1-vllm_ascend0.32.0rc1-a2-openeuler24.03-py3.12` | prepared |
| `3.3.0b1` | `vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12` | `vllm-ascend` `0.32.0rc1` (a2, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12` | prepared |
| `3.3.0b1` | `vllm_ascend0.32.0rc1-a3-openeuler24.03-py3.12` | `vllm-ascend` `0.32.0rc1` (a3, openeuler24.03, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b1-vllm_ascend0.32.0rc1-a3-openeuler24.03-py3.12` | prepared |
| `3.3.0b1` | `vllm_ascend0.32.0rc1-a3-ubuntu22.04-py3.12` | `vllm-ascend` `0.32.0rc1` (a3, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b1-vllm_ascend0.32.0rc1-a3-ubuntu22.04-py3.12` | prepared |
| `3.3.0b1` | `vllm_ascend0.32.0rc1-a5-openeuler24.03-py3.12` | `vllm-ascend` `0.32.0rc1` (a5, openeuler24.03, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b1-vllm_ascend0.32.0rc1-a5-openeuler24.03-py3.12` | prepared |
| `3.3.0b1` | `vllm_ascend0.32.0rc1-a5-ubuntu22.04-py3.12` | `vllm-ascend` `0.32.0rc1` (a5, ubuntu22.04, py3.12) | linux/amd64, linux/arm64 | `gpustack/mirrored-mindie-motor:3.3.0b1-vllm_ascend0.32.0rc1-a5-ubuntu22.04-py3.12` | prepared |
<!-- supported-routers:end -->
