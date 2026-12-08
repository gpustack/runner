"""
Read installed distribution metadata without importing service packages.

The collector sends this program to the service interpreter with ``-c``.
Standard input contains the dependency mapping; standard output is one JSON object.
"""

from __future__ import annotations

import importlib.metadata
import json
import re
import subprocess
import sys
from pathlib import Path

NATIVE_VLLM_ROUTER = "/usr/local/bin/vllm-router"


def _native_vllm_router_version() -> str | None:
    try:
        with Path(NATIVE_VLLM_ROUTER).open("rb") as executable:
            if executable.read(4) != b"\x7fELF":
                return None
        result = subprocess.run(  # noqa: S603 - fixed executable path in the image.
            [NATIVE_VLLM_ROUTER, "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    version = re.search(r"^vllm-router[ \t]+(\S+)$", result.stdout, re.MULTILINE)
    return version[1] if version else None


def probe(mapping: dict[str, list[str]]) -> dict:
    literals = set()
    stems = []
    for aliases in mapping.values():
        for alias in aliases:
            if alias.endswith("*"):
                stems.append(alias[:-1])
            else:
                literals.add(alias)
    if not literals and not stems:
        message = "dependency mapping is empty"
        raise ValueError(message)

    def wanted(name: str) -> bool:
        return name in literals or any(name.startswith(stem) for stem in stems)

    installed = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        version = distribution.metadata.get("Version")
        if not name or not version:
            message = "installed distribution has missing Name or Version metadata"
            raise ValueError(message)
        name = re.sub(r"[-_.]+", "-", name).lower()
        # A conflict is unrecordable only for a mapped name. Unmapped duplicates
        # never enter the catalog, so a toolkit-bundled distribution shadowing
        # another path (CANN images ship these) must not fail collection.
        if wanted(name) and name in installed and installed[name] != version:
            message = f"conflicting installed distribution versions: {name}"
            raise ValueError(message)
        installed[name] = version
    # An empty environment is not evidence that a service lacks selected packages.
    if not installed:
        message = "enumerated 0 installed distributions in the service environment"
        raise ValueError(message)
    # There is no Python distribution for this Runner's native executable.
    if wanted("vllm-router-native"):
        installed.pop("vllm-router-native", None)
        if version := _native_vllm_router_version():
            installed["vllm-router-native"] = version
    return {
        "interpreter": sys.executable,
        "prefix": sys.prefix,
        "distributions": {
            name: installed[name] for name in sorted(installed) if wanted(name)
        },
    }


if __name__ == "__main__":
    try:
        print(json.dumps(probe(json.load(sys.stdin))))
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
