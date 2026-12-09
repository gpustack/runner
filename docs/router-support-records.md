# Router support records

A `prepared` row records a discovered router candidate in `pack/router-candidates.json`.
For `vllm-router` and `sgl-router`, Stage 1 discovery verifies the native executable, reported version, and required CLI flags at the upstream platform digest before writing a `prepared` row.
For `mindie-motor`, Stage 1 records discovered upstream SWR tags as `prepared`; maintainers validate Coordinator and KV Conductor compatibility and populate `role_image.programs` before triggering promotion.

A `published` row records that every platform listed on the row is mirrored to the target registries with verified digests matching `pack/router-candidates.json` and registered in `gpustack_runner/router.py.json`.
Missing mirrors or digest mismatches leave the record `prepared`.
`vllm-router` and `sgl-router` publish only from their canonical `v<version>` tag and only after both `linux/amd64` and `linux/arm64` verify; until then the row stays `prepared` and no mirror sync is dispatched.
Architecture-suffixed upstream tags such as `v0.1.18-x86_64` are never published on their own.
`mindie-motor` publishes the platforms validated on Ascend hardware.

Use `-` for an absent variant. Rows with the same `(Service, Version, Variant)` identity must be unique.

<!-- router-support-records:start -->
| Service | Version | Variant | Platforms | Status |
| --- | --- | --- | --- | --- |
| mindie-motor | 3.3.0 | vllm_ascend0.32.0rc1-a2-openeuler24.03-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0 | vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0 | vllm_ascend0.32.0rc1-a3-openeuler24.03-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0 | vllm_ascend0.32.0rc1-a3-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0 | vllm_ascend0.32.0rc1-a5-openeuler24.03-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0 | vllm_ascend0.32.0rc1-a5-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b2 | vllm_ascend0.34.0rc1-a2-openeuler24.03-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b2 | vllm_ascend0.34.0rc1-a2-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b2 | vllm_ascend0.34.0rc1-a3-openeuler24.03-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b2 | vllm_ascend0.34.0rc1-a3-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b2 | vllm_ascend0.34.0rc1-a5-openeuler24.03-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b2 | vllm_ascend0.34.0rc1-a5-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b1 | vllm_ascend0.32.0rc1-a2-openeuler24.03-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b1 | vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b1 | vllm_ascend0.32.0rc1-a3-openeuler24.03-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b1 | vllm_ascend0.32.0rc1-a3-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b1 | vllm_ascend0.32.0rc1-a5-openeuler24.03-py3.12 | linux/amd64, linux/arm64 | prepared |
| mindie-motor | 3.3.0b1 | vllm_ascend0.32.0rc1-a5-ubuntu22.04-py3.12 | linux/amd64, linux/arm64 | prepared |
<!-- router-support-records:end -->
