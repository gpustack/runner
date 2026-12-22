"""Shared offline test helpers for pack recipe heredoc tests."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def extract_run_heredoc(dockerfile_path: Path, anchor: str) -> str:
    text = dockerfile_path.read_text(encoding="utf-8")
    return text.split(anchor, 1)[1].split("<<EOF\n", 1)[1].split("\nEOF", 1)[0]


def install_fake_otel(
    site_dir: Path,
    *,
    api_version: str = "1.40.0",
    sdk_version: str = "1.40.0",
    broken_metrics: bool = False,
    broken_trace: bool = False,
    with_prometheus: bool = True,
    with_lmcache: bool = False,
) -> None:
    for stale in (
        site_dir / "opentelemetry",
        site_dir / "lmcache",
        *site_dir.glob("opentelemetry_*.dist-info"),
    ):
        if stale.exists():
            shutil.rmtree(stale)

    for dist, ver in (
        ("opentelemetry-api", api_version),
        ("opentelemetry-sdk", sdk_version),
    ):
        dist_dir = site_dir / f"{dist.replace('-', '_')}-{ver}.dist-info"
        dist_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {dist}\nVersion: {ver}\n",
            encoding="utf-8",
        )

    otel = site_dir / "opentelemetry"
    for pkg in (
        otel,
        otel / "trace",
        otel / "sdk",
        otel / "sdk" / "metrics",
        otel / "sdk" / "trace",
        otel / "exporter",
        otel / "exporter" / "otlp",
        otel / "exporter" / "otlp" / "proto",
        otel / "exporter" / "otlp" / "proto" / "grpc",
        otel / "exporter" / "otlp" / "proto" / "http",
    ):
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")

    (otel / "trace" / "__init__.py").write_text(
        "class SpanKind:\n    SERVER = 'SERVER'\n",
        encoding="utf-8",
    )
    metrics_body = (
        "raise ImportError(\"cannot import name '_MetricsHistogramAdvisory' from "
        "'opentelemetry.metrics._internal.instrument'\")\n"
        if broken_metrics
        else "class MeterProvider:\n    pass\n"
    )
    (otel / "sdk" / "metrics" / "__init__.py").write_text(
        metrics_body,
        encoding="utf-8",
    )
    trace_body = (
        "raise ImportError(\"cannot import name '_ExtendedAttributes' from "
        "'opentelemetry.util.types'\")\n"
        if broken_trace
        else "class TracerProvider:\n    pass\n"
    )
    (otel / "sdk" / "trace" / "__init__.py").write_text(
        trace_body,
        encoding="utf-8",
    )
    for proto in ("grpc", "http"):
        (otel / "exporter" / "otlp" / "proto" / proto / "trace_exporter.py").write_text(
            "class OTLPSpanExporter:\n    pass\n",
            encoding="utf-8",
        )

    if with_prometheus:
        prom = otel / "exporter" / "prometheus"
        prom.mkdir(parents=True, exist_ok=True)
        (prom / "__init__.py").write_text(
            "class PrometheusMetricReader:\n    pass\n",
            encoding="utf-8",
        )

    if with_lmcache:
        lmcache_dir = site_dir / "lmcache"
        lmcache_dir.mkdir(parents=True, exist_ok=True)
        (lmcache_dir / "__init__.py").write_text("", encoding="utf-8")
