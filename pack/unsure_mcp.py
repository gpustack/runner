#!/usr/bin/env python3
"""
Read-only stdio MCP server for Loopwright Auto Sync Unsure verification.

Exposes four bounded, allowlist-guarded, SSRF-protected tools over newline-delimited
JSON-RPC 2.0 (matching Loopwright's ``StdioTransport``):

- ``probe_vendor_sources``: Run deterministic discovery adapters over
  ``pack/unsure_sources.yaml`` as a read-only starting hint.
- ``inspect_oci_image``: Validate an image reference against the vendor allowlist,
  inspect it anonymously via ``crane``, resolve canonical runtime/SDK/Python metadata,
  and emit a host-side verified receipt when ``UNSURE_EVIDENCE_DIR`` is set.
- ``verify_flytiger_overlay``: Perform two-tier read-only FlyTiger PEP 503 + wheel/sdist
  METADATA verification for ``hggc/vllm`` (``vllm-omni`` + ``cache-dit``) and emit a
  host-side verified receipt on success.
- ``verify_dtk_lmcache``: Verify ``dtk/vllm`` companion ``lmcache`` wheels against a
  configured public HTTPS PyPI index (or return structured ``blocked`` when unconfigured)
  and emit a host-side verified receipt on success.

This server never mutates repository files or pushes images.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "gpustack-unsure-mcp"
SERVER_VERSION = "1"
MAX_LINE_BYTES = 1024 * 1024
DIGEST_SUFFIX_RE = re.compile(r"@sha256:[0-9a-f]{64}\Z")


def _load_sync_unsure_module() -> Any:
    module_path = Path(__file__).resolve().parent / "sync_unsure.py"
    spec = importlib.util.spec_from_file_location(
        "gpustack_sync_unsure_mcp_backend",
        module_path,
    )
    if spec is None or spec.loader is None:
        msg = f"unable to load sync_unsure module from {module_path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev
    return module


SYNC = _load_sync_unsure_module()

TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "probe_vendor_sources",
        "description": (
            "Read-only deterministic discovery over pack/unsure_sources.yaml for "
            "external vendor backends (hggc, dtk, musa). Returns parsed candidates, "
            "adapter notes, and security rejections without mutating files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "backend": {
                    "type": "string",
                    "enum": ["all", "hggc", "dtk", "musa"],
                    "description": "Vendor backend to probe (default: all).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_oci_image",
        "description": (
            "Validate a vendor OCI image reference against pack/unsure_sources.yaml "
            "allowlists (banning -vanilla and private registries), inspect it "
            "anonymously via crane for linux/amd64, resolve canonical runtime/SDK/Python "
            "versions, and record a verified host receipt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "backend": {
                    "type": "string",
                    "enum": ["hggc", "dtk", "musa"],
                    "description": "External vendor backend.",
                },
                "service": {
                    "type": "string",
                    "enum": ["vllm", "sglang"],
                    "description": "Inference service target.",
                },
                "image_ref": {
                    "type": "string",
                    "description": "Public OCI image reference (repo:tag or repo:tag@sha256:...).",
                },
                "platform": {
                    "type": "string",
                    "enum": ["linux/amd64"],
                    "description": "Target OCI platform (default: linux/amd64).",
                },
                "runtime_hint": {
                    "type": "string",
                    "description": "Optional runtime version hint parsed from release notes.",
                },
                "ppu_sdk_hint": {
                    "type": "string",
                    "description": "Optional PPU SDK version hint for hggc (e.g. 2.2.2).",
                },
                "python_hint": {
                    "type": "string",
                    "description": "Optional Python major.minor hint (e.g. 3.12).",
                },
                "provenance_url": {
                    "type": "string",
                    "description": "Optional HTTPS release-notes URL for provenance tracking.",
                },
            },
            "required": ["backend", "service", "image_ref"],
            "additionalProperties": False,
        },
    },
    {
        "name": "verify_flytiger_overlay",
        "description": (
            "Perform two-tier read-only FlyTiger PEP 503 and pypi_generic wheel/sdist "
            "METADATA verification for hggc/vllm (vllm-omni aligned with engine_version "
            "and PPU cache-dit), and record a verified host receipt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "engine_version": {
                    "type": "string",
                    "description": "Bare PEP 440 vLLM engine version (e.g. 0.33.0).",
                },
                "ppu_sdk": {
                    "type": "string",
                    "description": "PPU SDK version from OCI config or release notes (e.g. 2.2.2).",
                },
                "python_version": {
                    "type": "string",
                    "description": "Container Python major.minor version (e.g. 3.12).",
                },
                "cuda_version": {
                    "type": "string",
                    "description": "HGGC/CUDA major.minor version (default: 13.0).",
                },
            },
            "required": ["engine_version", "ppu_sdk"],
            "additionalProperties": False,
        },
    },
    {
        "name": "verify_dtk_lmcache",
        "description": (
            "Verify dtk/vllm companion lmcache package availability and metadata "
            "against a public HTTPS PEP 503 PyPI index, or settle blocked when "
            "unconfigured, and record a verified host receipt on success."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pypi_index_url": {
                    "type": "string",
                    "description": "Optional public HTTPS PEP 503 PyPI index URL override.",
                },
                "python_version": {
                    "type": "string",
                    "description": "Container Python major.minor version (e.g. 3.12).",
                },
            },
            "additionalProperties": False,
        },
    },
)


def _strip_optional_digest(image_ref: str) -> tuple[str, str | None]:
    match = DIGEST_SUFFIX_RE.search(image_ref)
    if match:
        return image_ref[: match.start()], match.group(0)[1:]
    return image_ref, None


class UnsureMcpServer:
    """Stateless read-only MCP tool dispatcher backed by pack/sync_unsure.py."""

    def __init__(
        self,
        *,
        sources_path: Path,
        crane_bin: str = "crane",
        evidence_dir: Path | None = None,
        url_policy: Any = None,
        fetcher: Any = None,
        crane_verifier: Any = None,
    ) -> None:
        self.url_policy = url_policy or SYNC.DEFAULT_URL_POLICY
        self.sources_path = sources_path.resolve()
        self.config = SYNC.load_sources_config(
            self.sources_path,
            url_policy=self.url_policy,
        )
        self.evidence_dir = evidence_dir.resolve() if evidence_dir is not None else None
        self.fetcher = fetcher or SYNC.HttpFetcher(
            url_policy=self.url_policy,
            github_token=os.environ.get("GITHUB_TOKEN"),
        )
        self.crane = crane_verifier or SYNC.CraneVerifier(
            crane_bin=crane_bin,
            timeout=float(self.config.defaults.crane_timeout_seconds),
        )
        self._source_by_pair: dict[tuple[str, str], Any] = {}
        for src in self.config.sources:
            for svc in src.services:
                self._source_by_pair[(src.backend, svc)] = src

    def _record_receipt(self, receipt: dict[str, Any]) -> None:
        if self.evidence_dir is None:
            return
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        receipt_path = self.evidence_dir / "verified.jsonl"
        payload = {
            **receipt,
            "recorded_at_unix": int(time.time()),
        }
        line = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
        fd = os.open(
            receipt_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o644,
        )
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)

    def _tool_probe_vendor_sources(self, args: dict[str, Any]) -> dict[str, Any]:
        backend = str(args.get("backend") or "all")
        if backend != "all" and backend not in SYNC.EXTERNAL_VENDOR_BACKENDS:
            return {"status": "error", "reason": f"unsupported backend: {backend!r}"}

        active_sources = [
            src for src in self.config.sources if backend in ("all", src.backend)
        ]
        results: list[dict[str, Any]] = []
        for source in active_sources:
            adapter_cls = SYNC.ADAPTER_REGISTRY[source.adapter]
            try:
                adapted = adapter_cls().extract(
                    source,
                    self.config.defaults,
                    self.fetcher,
                )
            except (SYNC.SyncUnsureError, OSError, TimeoutError) as exc:
                results.append(
                    {
                        "source_id": source.id,
                        "backend": source.backend,
                        "services": list(source.services),
                        "status": "error",
                        "error": str(exc),
                        "candidates": [],
                        "notes": [],
                        "security_rejections": [],
                    },
                )
                continue

            valid_by_service: dict[str, list[Any]] = {s: [] for s in source.services}
            rejections: list[dict[str, str]] = []
            for cand in adapted.candidates:
                ok, rej_code, rej_msg = SYNC.validate_candidate_ref(
                    cand.image_ref,
                    source.allowed_image_regexes,
                )
                if not ok:
                    rejections.append(
                        {
                            "service": cand.service,
                            "image_ref": cand.image_ref,
                            "reason_code": rej_code or "rejected",
                            "reason": rej_msg or "candidate rejected",
                        },
                    )
                    continue
                if not cand.unparsed:
                    valid_by_service.setdefault(cand.service, []).append(cand)

            serialized: dict[str, list[dict[str, Any]]] = {}
            for svc, cands in valid_by_service.items():
                ordered = sorted(
                    cands,
                    key=lambda c: (
                        SYNC._safe_version(c.engine_version),  # noqa: SLF001
                        SYNC._safe_version(c.runtime_hint),  # noqa: SLF001
                        SYNC._safe_version(c.ppu_sdk_hint),  # noqa: SLF001
                        c.date_hint,
                        c.priority,
                        c.image_ref,
                    ),
                    reverse=True,
                )
                serialized[svc] = [
                    {
                        "image_ref": c.image_ref,
                        "engine_version": c.engine_version,
                        "runtime_hint": c.runtime_hint,
                        "ppu_sdk_hint": c.ppu_sdk_hint,
                        "python_hint": c.python_hint,
                        "date_hint": c.date_hint,
                        "provenance_url": c.provenance_url,
                    }
                    for c in ordered[:10]
                ]

            results.append(
                {
                    "source_id": source.id,
                    "backend": source.backend,
                    "services": list(source.services),
                    "status": "ok",
                    "candidates_by_service": serialized,
                    "notes": adapted.notes[:32],
                    "security_rejections": rejections[:32],
                },
            )
        return {"status": "ok", "backend": backend, "sources": results}

    def _tool_inspect_oci_image(self, args: dict[str, Any]) -> dict[str, Any]:
        backend = str(args.get("backend") or "")
        service = str(args.get("service") or "")
        image_ref = str(args.get("image_ref") or "")
        platform = str(args.get("platform") or self.config.defaults.platform)

        source = self._source_by_pair.get((backend, service))
        if source is None:
            return {
                "status": "blocked",
                "reason_code": "unknown_vendor_subscription",
                "reason": f"no configured vendor source for {backend}/{service}",
            }
        if platform not in SYNC.ALLOWED_PLATFORMS:
            return {
                "status": "blocked",
                "reason_code": "unsupported_platform",
                "reason": f"unsupported platform: {platform!r}",
            }

        base_ref, requested_digest = _strip_optional_digest(image_ref)
        ok, rej_code, rej_msg = SYNC.validate_candidate_ref(
            base_ref,
            source.allowed_image_regexes,
        )
        if not ok:
            return {
                "status": "blocked",
                "reason_code": rej_code or "rejected",
                "reason": rej_msg or "image reference rejected",
            }
        if "@" in base_ref:
            return {
                "status": "blocked",
                "reason_code": "invalid_digest_ref",
                "reason": f"malformed digest suffix in image reference: {image_ref!r}",
            }

        crane_status, crane_code, crane_reason, crane_res = self.crane.verify(
            image_ref,
            platform=platform,
        )
        if crane_status != "ok" or crane_res is None:
            return {
                "status": crane_status,
                "reason_code": crane_code,
                "reason": crane_reason,
                "image_ref": image_ref,
            }
        if requested_digest is not None and crane_res.digest != requested_digest:
            return {
                "status": "blocked",
                "reason_code": "digest_mismatch",
                "reason": (
                    f"requested digest {requested_digest} != observed {crane_res.digest}"
                ),
            }

        raw_candidate = SYNC.RawCandidate(
            source_id=source.id,
            backend=backend,
            service=service,
            image_ref=base_ref,
            engine_version="",
            runtime_hint=(
                str(args["runtime_hint"]).strip() if args.get("runtime_hint") else None
            ),
            ppu_sdk_hint=(
                str(args["ppu_sdk_hint"]).strip() if args.get("ppu_sdk_hint") else None
            ),
            python_hint=(
                str(args["python_hint"]).strip() if args.get("python_hint") else None
            ),
            provenance_url=str(args.get("provenance_url") or ""),
        )
        rt_status, rt_code, rt_reason, runtime = SYNC.resolve_runtime_and_python(
            source,
            raw_candidate,
            crane_res,
        )
        if rt_status != "ok" or runtime is None:
            return {
                "status": rt_status,
                "reason_code": rt_code,
                "reason": rt_reason,
                "pinned_image_ref": crane_res.pinned_image_ref,
                "digest": crane_res.digest,
                "env_keys_present": sorted(crane_res.env_map),
            }

        result = {
            "status": "ok",
            "backend": backend,
            "service": service,
            "platform": crane_res.platform,
            "input_image_ref": base_ref,
            "pinned_image_ref": crane_res.pinned_image_ref,
            "digest": crane_res.digest,
            "runtime_major_minor": runtime.runtime_major_minor,
            "original_backend_version": runtime.original_backend_version,
            "ppu_sdk": runtime.ppu_sdk,
            "python_version": runtime.python_mm,
            "cuda_version": runtime.cuda_mm,
            "layer_count": crane_res.layer_count,
            "foreign_layer_count": crane_res.foreign_layer_count,
            "url_layer_count": crane_res.url_layer_count,
        }
        self._record_receipt({"kind": "oci_image", **result})
        return result

    def _tool_verify_flytiger_overlay(self, args: dict[str, Any]) -> dict[str, Any]:
        source = self._source_by_pair.get(("hggc", "vllm"))
        if source is None:
            return {
                "status": "error",
                "reason_code": "missing_hggc_source",
                "reason": "hggc/vllm source is not configured in unsure_sources.yaml",
            }
        policy = (source.service_policies.get("vllm") or {}).get("overlay_verifier")
        if not isinstance(policy, dict) or policy.get("kind") != "flytiger_pep503":
            return {
                "status": "error",
                "reason_code": "missing_flytiger_policy",
                "reason": "hggc/vllm flytiger_pep503 overlay policy is not configured",
            }
        engine_version = str(args.get("engine_version") or "").strip()
        ppu_sdk = str(args.get("ppu_sdk") or "").strip()
        python_mm = (
            str(args["python_version"]).strip() if args.get("python_version") else None
        )
        cuda_mm = str(args.get("cuda_version") or "13.0").strip()
        if not engine_version or not ppu_sdk:
            return {
                "status": "blocked",
                "reason_code": "missing_required_arguments",
                "reason": "engine_version and ppu_sdk are required",
            }

        runtime = SYNC.ResolvedRuntime(
            runtime_major_minor=cuda_mm,
            original_backend_version=cuda_mm,
            ppu_sdk=ppu_sdk,
            python_mm=python_mm,
            cuda_mm=cuda_mm,
        )
        try:
            outcome = SYNC.FlytigerPypiVerifier(
                self.config.defaults,
                self.fetcher,
            ).verify(
                policy=policy,
                engine_version=engine_version,
                runtime=runtime,
            )
        except (SYNC.SyncUnsureError, OSError, TimeoutError) as exc:
            return {
                "status": "error",
                "reason_code": "flytiger_fetch_error",
                "reason": str(exc),
            }

        result: dict[str, Any] = {
            "status": outcome.status,
            "reason_code": outcome.reason_code,
            "reason": outcome.reason,
            "backend": "hggc",
            "service": "vllm",
            "engine_version": engine_version,
            "ppu_sdk": ppu_sdk,
            "python_version": python_mm,
            "extra_build_args": dict(outcome.extra_build_args),
            "details": dict(outcome.details),
        }
        if outcome.status == "ok":
            self._record_receipt({"kind": "flytiger_overlay", **result})
        return result

    def _tool_verify_dtk_lmcache(self, args: dict[str, Any]) -> dict[str, Any]:
        source = self._source_by_pair.get(("dtk", "vllm"))
        if source is None:
            return {
                "status": "error",
                "reason_code": "missing_dtk_source",
                "reason": "dtk/vllm source is not configured in unsure_sources.yaml",
            }
        base_policy = dict(
            (source.service_policies.get("vllm") or {}).get("overlay_verifier") or {},
        )
        override_url = args.get("pypi_index_url")
        if isinstance(override_url, str) and override_url.strip():
            candidate_url = override_url.strip()
            try:
                parsed = SYNC.validate_fetch_url(candidate_url, self.url_policy)
            except SYNC.SecurityError as exc:
                return {
                    "status": "blocked",
                    "reason_code": "invalid_dtk_pypi_index",
                    "reason": f"invalid pypi_index_url rejected: {exc}",
                }
            if parsed.scheme.lower() == "http" and (
                parsed.hostname or ""
            ).lower() not in {
                "127.0.0.1",
                "localhost",
                "::1",
            }:
                return {
                    "status": "blocked",
                    "reason_code": "invalid_dtk_pypi_index",
                    "reason": "DTK_PYPI_INDEX must use https://",
                }
            base_policy["pypi_index_url"] = candidate_url

        python_mm = (
            str(args["python_version"]).strip() if args.get("python_version") else None
        )
        runtime = (
            SYNC.ResolvedRuntime(
                runtime_major_minor="0.0",
                original_backend_version="0.0",
                ppu_sdk=None,
                python_mm=python_mm,
                cuda_mm=None,
            )
            if python_mm
            else None
        )
        try:
            outcome = SYNC.DtkLmcacheGate(
                self.config.defaults,
                self.fetcher,
            ).verify(
                policy=base_policy,
                runtime=runtime,
            )
        except (SYNC.SyncUnsureError, OSError, TimeoutError) as exc:
            return {
                "status": "error",
                "reason_code": "dtk_pypi_fetch_error",
                "reason": str(exc),
            }

        result: dict[str, Any] = {
            "status": outcome.status,
            "reason_code": outcome.reason_code,
            "reason": outcome.reason,
            "backend": "dtk",
            "service": "vllm",
            "python_version": python_mm,
            "extra_build_args": dict(outcome.extra_build_args),
            "details": dict(outcome.details),
        }
        if outcome.status == "ok":
            self._record_receipt({"kind": "dtk_lmcache", **result})
        return result

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request and return a response (or None for notifications)."""
        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params")

        if not isinstance(method, str):
            if req_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request"},
            }

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            }

        if method == "notifications/initialized":
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": list(TOOL_DEFINITIONS)},
            }

        if method == "tools/call":
            if not isinstance(params, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [
                            {
                                "type": "text",
                                "text": "tools/call params must be an object",
                            },
                        ],
                    },
                }
            tool_name = params.get("name")
            raw_args = params.get("arguments")
            if raw_args is None:
                tool_args: dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                tool_args = raw_args
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [
                            {
                                "type": "text",
                                "text": "tools/call arguments must be a JSON object",
                            },
                        ],
                    },
                }

            handlers = {
                "probe_vendor_sources": self._tool_probe_vendor_sources,
                "inspect_oci_image": self._tool_inspect_oci_image,
                "verify_flytiger_overlay": self._tool_verify_flytiger_overlay,
                "verify_dtk_lmcache": self._tool_verify_dtk_lmcache,
            }
            handler = handlers.get(str(tool_name))
            if handler is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [
                            {
                                "type": "text",
                                "text": f"unknown tool: {tool_name!r}",
                            },
                        ],
                    },
                }
            try:
                payload = handler(tool_args)
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {"status": "error", "reason": str(exc)},
                                    sort_keys=True,
                                ),
                            },
                        ],
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(payload, sort_keys=True),
                        },
                    ],
                },
            }

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> int:
        """Serve newline-delimited JSON-RPC 2.0 requests from stdin until EOF."""
        for raw_line in sys.stdin.buffer:
            if not raw_line.strip():
                continue
            if len(raw_line) > MAX_LINE_BYTES:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": "request frame exceeds size cap",
                    },
                }
                sys.stdout.write(json.dumps(err_resp, separators=(",", ":")) + "\n")
                sys.stdout.flush()
                continue
            try:
                msg = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err_resp, separators=(",", ":")) + "\n")
                sys.stdout.flush()
                continue
            if not isinstance(msg, dict):
                continue
            response = self.handle_request(msg)
            if response is not None:
                sys.stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
                sys.stdout.flush()
        return 0


def _build_parser() -> argparse.ArgumentParser:
    default_sources = Path(
        os.environ.get(
            "UNSURE_SOURCES_PATH",
            str(Path(__file__).resolve().parent / "unsure_sources.yaml"),
        ),
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=Path,
        default=default_sources,
        help="Path to pack/unsure_sources.yaml.",
    )
    parser.add_argument(
        "--crane-bin",
        default=os.environ.get("UNSURE_CRANE_BIN", "crane"),
        help="Path or name of crane executable.",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=(
            Path(os.environ["UNSURE_EVIDENCE_DIR"])
            if os.environ.get("UNSURE_EVIDENCE_DIR")
            else None
        ),
        help="Optional host directory for appending verified JSONL receipts.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    server = UnsureMcpServer(
        sources_path=args.sources,
        crane_bin=args.crane_bin,
        evidence_dir=args.evidence_dir,
    )
    return server.serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
