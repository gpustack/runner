# Support records

A `prepared` row records a merged configuration proposal. It does not claim an image exists.
A `published` row records complete platform coverage verified by Pack.
Pack checks build outputs, measured dependencies, and registry manifests before changing this status.
Its measured `vllm` or `sglang` version must match the declared engine version on every listed platform.
For CANN vLLM, the measured `vllm-ascend` version must also match the declared plugin version.
Missing collection results, different versions, and partial platform coverage leave the record `prepared`.
Catalog maintenance does not change support status.
Retiring a matrix variant does not change or remove its published rows.

Add new support as one row per backend, runtime line, service, accelerator variant, and engine/plugin pair.
List the intended Linux CPU platforms explicitly. Use `-` for an absent variant or plugin.
CANN vLLM rows require the actual `vllm-ascend` version, including its prerelease suffix.
Other rows use `-` for Plugin. Runtime is the catalog runtime line, such as `9.1`, rather than its patch version.
Rows with the same identity and platform set must be unique.

<!-- runner-support-records:start -->
| Backend | Runtime | Service | Variant | Engine | Plugin | Platforms | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cuda | 12.9 | vllm | - | 0.31.0 | - | linux/amd64, linux/arm64 | published |
| cuda | 12.9 | vllm | - | 0.32.0 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.0 | vllm | - | 0.30.0 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.0 | vllm | - | 0.31.0 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.0 | vllm | - | 0.32.0 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.0 | vllm | - | 0.33.0 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.0 | vllm | - | 0.34.0 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.2 | vllm | - | 0.35.0 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.2 | vllm | - | 0.36.0 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.0 | sglang | - | 0.5.21 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.0 | sglang | - | 0.5.22 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.0 | sglang | - | 0.5.23 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.0 | sglang | - | 1.0.0 | - | linux/amd64, linux/arm64 | published |
| cuda | 13.4 | sglang | - | 1.0.1 | - | linux/amd64, linux/arm64 | published |
| rocm | 7.2 | vllm | - | 0.30.0 | - | linux/amd64 | published |
| rocm | 7.2 | vllm | - | 0.31.0 | - | linux/amd64 | published |
| rocm | 7.2 | vllm | - | 0.32.0 | - | linux/amd64 | published |
| rocm | 7.2 | vllm | - | 0.33.0 | - | linux/amd64 | published |
| rocm | 10.0 | vllm | - | 0.33.0 | - | linux/amd64 | published |
| rocm | 10.0 | vllm | - | 0.34.0 | - | linux/amd64 | published |
| rocm | 10.1 | vllm | - | 0.35.0 | - | linux/amd64 | published |
| rocm | 10.1 | vllm | - | 0.36.0 | - | linux/amd64 | published |
| rocm | 7.2 | sglang | - | 0.5.21 | - | linux/amd64 | published |
| rocm | 7.2 | sglang | - | 0.5.22 | - | linux/amd64 | published |
| rocm | 7.2 | sglang | - | 0.5.23 | - | linux/amd64 | published |
| rocm | 10.0 | sglang | - | 1.0.0 | - | linux/amd64 | published |
| rocm | 10.0 | sglang | - | 1.0.1 | - | linux/amd64 | published |
| cann | 9.1 | vllm | 950 | 0.27.1 | 0.27.1rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.1 | vllm | a3 | 0.27.1 | 0.27.1rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.1 | vllm | 910b | 0.27.1 | 0.27.1rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.1 | vllm | 310p | 0.27.1 | 0.27.1rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.1 | vllm | 950 | 0.30.0 | 0.30.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.1 | vllm | a3 | 0.30.0 | 0.30.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.1 | vllm | 910b | 0.30.0 | 0.30.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.1 | vllm | 310p | 0.30.0 | 0.30.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0rc2 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | a3 | 0.30.0 | 0.30.0rc2 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 910b | 0.30.0 | 0.30.0rc2 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 310p | 0.30.0 | 0.30.0rc2 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | a3 | 0.30.0 | 0.30.0 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 910b | 0.30.0 | 0.30.0 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 310p | 0.30.0 | 0.30.0 | linux/amd64, linux/arm64 | published |
| cann | 9.1 | vllm | a3 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | published |
| cann | 9.1 | vllm | 910b | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | published |
| cann | 9.1 | vllm | 310p | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 950 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | a3 | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 910b | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 310p | 0.30.0 | 0.30.0.post2 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 950 | 0.32.0 | 0.32.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | a3 | 0.32.0 | 0.32.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 910b | 0.32.0 | 0.32.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.2 | vllm | 310p | 0.32.0 | 0.32.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | 950 | 0.34.0 | 0.34.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | a3 | 0.34.0 | 0.34.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | 910b | 0.34.0 | 0.34.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | 310p | 0.34.0 | 0.34.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | 950 | 0.35.0 | 0.35.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | a3 | 0.35.0 | 0.35.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | 910b | 0.35.0 | 0.35.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.3 | vllm | 310p | 0.35.0 | 0.35.0rc1 | linux/amd64, linux/arm64 | published |
| cann | 9.0 | sglang | a3 | 0.5.20 | - | linux/amd64, linux/arm64 | published |
| cann | 9.0 | sglang | 910b | 0.5.20 | - | linux/amd64, linux/arm64 | published |
| cann | 9.1 | sglang | a3 | 0.5.22 | - | linux/amd64, linux/arm64 | published |
| cann | 9.1 | sglang | 950 | 0.5.22 | - | linux/amd64, linux/arm64 | published |
| cann | 9.1 | sglang | a3 | 0.5.23 | - | linux/amd64, linux/arm64 | published |
| cann | 9.1 | sglang | 950 | 0.5.23 | - | linux/amd64, linux/arm64 | published |
| cann | 9.1 | sglang | a3 | 1.0.0 | - | linux/amd64, linux/arm64 | published |
| cann | 9.1 | sglang | 950 | 1.0.0 | - | linux/amd64, linux/arm64 | published |
| cann | 9.2 | sglang | a3 | 1.0.1 | - | linux/amd64, linux/arm64 | published |
| cann | 9.2 | sglang | 950 | 1.0.1 | - | linux/amd64, linux/arm64 | published |
| hggc | 13.0 | vllm | - | 0.33.0 | - | linux/amd64 | published |
| hggc | 13.0 | sglang | - | 0.5.23 | - | linux/amd64 | published |
| hggc | 13.0 | sglang | - | 1.0.0 | - | linux/amd64 | published |
| dtk | 26.10 | vllm | - | 0.28.1 | - | linux/amd64 | published |
| dtk | 26.04 | sglang | - | 0.5.18 | - | linux/amd64 | published |
| musa | 5.2 | vllm | - | 0.28.0 | - | linux/amd64 | published |
| musa | 4.3 | sglang | - | 0.5.16 | - | linux/amd64 | prepared |
<!-- runner-support-records:end -->
