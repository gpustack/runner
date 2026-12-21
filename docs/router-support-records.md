# Router support records

A `prepared` row records a discovered router candidate in `pack/router-candidates.json`.
For `vllm-router` and `sgl-router`, Stage 1 discovery verifies the native executable, reported version, and required CLI flags at the upstream platform digest before writing a `prepared` row.
For `mindie-motor`, Stage 1 records discovered Ubuntu 22.04 SWR tags for supported Ascend chips (`a2`, `a3`, `a5`) as `prepared` with default `MindIE-Motor` Coordinator and `KV Conductor` `role_image.programs` metadata; maintainers may still override `role_image.programs` in `pack/router-candidates.json` when an upstream release changes entrypoints or capabilities.

A `published` row records that every platform listed on the row is mirrored to the target registries with verified digests matching `pack/router-candidates.json` and registered in `gpustack_runner/router.py.json`.
Missing mirrors or digest mismatches leave the record `prepared`.
`vllm-router` and `sgl-router` publish only from their canonical `v<version>` tag and only after both `linux/amd64` and `linux/arm64` verify; until then the row stays `prepared` and no mirror sync is dispatched.
Architecture-suffixed upstream tags such as `v0.1.18-x86_64` are never published on their own.
`mindie-motor` publishes the mirrored platforms declared on the `prepared` record.

Use `-` for an absent variant. Rows with the same `(Service, Version, Variant)` identity must be unique.

<!-- router-support-records:start -->
| Service | Version | Variant | Platforms | Status |
| --- | --- | --- | --- | --- |
| mindie-motor | 3.3.0 | vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | published |
| mindie-motor | 3.3.0 | vllm_ascend0.32.0rc1-a3-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | published |
| mindie-motor | 3.3.0 | vllm_ascend0.32.0rc1-a5-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | published |
| sgl-router | 0.1.0 | - | linux/amd64, linux/arm64 | published |
| vllm-router | 0.1.18 | - | linux/amd64, linux/arm64 | published |
| vllm-router | 0.1.17 | - | linux/amd64, linux/arm64 | published |
<!-- router-support-records:end -->
