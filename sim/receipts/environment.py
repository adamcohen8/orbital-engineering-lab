"""Capture and compare the execution environment for reproducible receipts.

The receipt intentionally records identities rather than locations.  It can
therefore be copied to a different checkout or host without retaining a
source-tree path, a virtual-environment path, credentials, or the process
environment at large.  ``capture`` does not inspect Git, contact the network,
or invoke a subprocess.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import sys
import threading
from collections.abc import Mapping
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

from sim.project_version import (
    OEL_DISTRIBUTION_NAME,
    installed_project_version,
    source_project_version,
)

SCHEMA = "oel.execution-environment.v1"
SCHEMA_VERSION = 1
COMPATIBILITY_VALUES = ("exact", "compatible", "unsupported")

_THREAD_ENVIRONMENT_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
)

# Keep this inventory deliberately small.  A receipt should identify the
# numerical and native ABI rather than accidentally becoming a package dump.
_DEPENDENCY_DISTRIBUTIONS = (
    "numpy",
    "scipy",
    "pyerfa",
    "numba",
    "oel-rust-orbit",
    "oel-rust-game",
)
_NATIVE_MODULES = {
    "oel-rust-orbit": "oel_rust_orbit",
    "oel-rust-game": "oel_rust_game",
}
_PRIVATE_SOURCE_PREFIXES = (
    "tests/",
    "community/",
    "frontier_evaluation/",
    "pro_",
    "agent_operations/",
    "data_generation/",
    "intent_hypothesis/",
    "licensing/",
    "hosted_study/",
)


_DEFAULT_VERSION = importlib.metadata.version
_PATH_DISTRIBUTION = type(importlib.metadata.Distribution.at(Path()))


class _MetadataSnapshot(importlib.metadata.Distribution):
    """Let the installed Python version parse a single already-read METADATA file."""

    def __init__(self, text: str | None, fallback=None):
        self._text, self._fallback = text, fallback

    def read_text(self, filename: str) -> str | None:
        if filename == "METADATA":
            return self._text
        return None if self._fallback is None else self._fallback.read_text(filename)

    @cached_property
    def metadata(self):
        return super().metadata

    def locate_file(self, path):
        raise NotImplementedError


@lru_cache(maxsize=16)
def _parsed_metadata(text: str) -> _MetadataSnapshot:
    return _MetadataSnapshot(text)


def _current_version(name: str) -> str:
    # Short OD sessions can capture the environment hundreds of times. Always
    # rediscover the selected distribution and read its current file. Only
    # reuse the stdlib parser's result for identical, bounded metadata text.
    metadata = importlib.metadata
    if (
        metadata.version is not _DEFAULT_VERSION
        or getattr(metadata.version, "__module__", None) != metadata.__name__
    ):
        return metadata.version(name)
    dist = metadata.distribution(name)
    if type(dist) is not _PATH_DISTRIBUTION:
        return dist.version
    text = dist.read_text("METADATA")
    if type(text) is not str or not 0 < len(text) <= 131072:
        return _MetadataSnapshot(text, dist).version
    # Keep the stdlib header lookup on every call. Some supported Pythons
    # warn on a missing Version header, even after a successful parse.
    value = _parsed_metadata(text).version
    return (" " + value)[1:] if type(value) is str else value


def _distribution_version(name: str) -> str | None:
    try:
        value = _current_version(name)
    except (
        importlib.metadata.PackageNotFoundError,
        TypeError,
        KeyError,
        AttributeError,
        ValueError,
    ):
        return None
    value = str(value).strip()
    return value or None


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, AttributeError, ValueError, ModuleNotFoundError):
        # A module already loaded without a spec is still safe to treat as
        # unavailable for this lightweight discovery surface.  The selected
        # runtime backend remains responsible for proving that it can execute.
        return False


def _source_root() -> Path:
    """Return the installed ``sim`` package root without exposing it."""

    return Path(__file__).resolve().parents[1]


def _source_file_is_public_science_or_execution(relative: str) -> bool:
    if relative.endswith("/__init__.py") or relative.endswith(".py"):
        return not any(
            relative == prefix.rstrip("/") or relative.startswith(prefix) for prefix in _PRIVATE_SOURCE_PREFIXES
        )
    return False


@lru_cache(maxsize=1)
def _source_identity() -> dict[str, Any]:
    """Hash relevant installed Python source once per process.

    The digest binds content and package-relative names only.  It never runs
    Git, records an absolute path, or includes tests/private-only modules.
    ``lru_cache`` keeps receipt capture inexpensive in long-running workers.
    """

    root = _source_root()
    digest = hashlib.sha256()
    count = 0
    try:
        candidates = sorted(root.rglob("*.py"), key=lambda path: path.as_posix())
    except OSError:
        candidates = []
    for path in candidates:
        try:
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
        except (OSError, ValueError):
            continue
        if not _source_file_is_public_science_or_execution(relative):
            continue
        try:
            content = path.read_bytes()
        except OSError:
            return {"algorithm": "sha256", "fingerprint": None, "file_count": 0, "status": "unavailable"}
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\0")
        count += 1
    if count == 0:
        return {"algorithm": "sha256", "fingerprint": None, "file_count": 0, "status": "unavailable"}
    return {"algorithm": "sha256", "fingerprint": digest.hexdigest(), "file_count": count, "status": "verified"}


def _safe_config_value(value: Any) -> str | int | float | bool | None:
    """Return only scalar, path-free values suitable for a public receipt."""

    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"unknown", "none", "n/a"}:
            return None
        # Do not retain paths even if a future NumPy configuration exposes
        # one under an otherwise innocuous-looking key.
        if "/" in text or "\\" in text or re.match(r"^[A-Za-z]:", text):
            return None
        return text[:160]
    return None


def _blas_entry(config: Any, key: str) -> dict[str, Any]:
    """Extract the stable provider fields from NumPy's versioned config."""

    result: dict[str, Any] = {
        "provider": None,
        "name": None,
        "version": None,
        "found": None,
        "detection": None,
    }
    if not isinstance(config, Mapping):
        return result
    build = config.get("Build Dependencies") or config.get("build dependencies")
    if not isinstance(build, Mapping):
        return result
    raw = build.get(key) or build.get(key.lower())
    if not isinstance(raw, Mapping):
        return result
    name = _safe_config_value(raw.get("name"))
    version = _safe_config_value(raw.get("version"))
    found = raw.get("found")
    result.update(
        provider=name,
        name=name,
        version=version,
        found=found if isinstance(found, bool) else None,
        detection=_safe_config_value(raw.get("detection method")),
    )
    return result


def _numeric_environment() -> dict[str, Any]:
    versions = {name: _distribution_version(name) for name in _DEPENDENCY_DISTRIBUTIONS}
    blas = {"blas": {}, "lapack": {}}
    try:
        import numpy as np

        config = getattr(getattr(np, "__config__", None), "CONFIG", {})
        blas = {"blas": _blas_entry(config, "blas"), "lapack": _blas_entry(config, "lapack")}
    except Exception:
        # NumPy's configuration API is optional at bootstrap time.  The
        # dependency version and ``None`` provider fields remain useful.
        pass
    return {
        "dependencies": versions,
        "numpy": versions.get("numpy"),
        "scipy": versions.get("scipy"),
        "blas": blas["blas"],
        "lapack": blas["lapack"],
    }


def _thread_pools() -> list[dict[str, Any]]:
    """Return stable thread-pool facts when threadpoolctl is installed."""

    try:
        import threadpoolctl  # type: ignore[import-not-found]

        raw_info = threadpoolctl.threadpool_info()
    except Exception:
        return []
    if not isinstance(raw_info, list):
        return []
    pools: list[dict[str, Any]] = []
    for raw in raw_info:
        if not isinstance(raw, Mapping):
            continue
        entry: dict[str, Any] = {}
        for key in ("user_api", "internal_api", "prefix", "version", "num_threads"):
            value = raw.get(key)
            cleaned = _safe_config_value(value)
            if cleaned is not None:
                entry[key] = cleaned
        if entry:
            pools.append(entry)
    return pools


def _threads() -> dict[str, Any]:
    configured: dict[str, int] = {}
    for key in _THREAD_ENVIRONMENT_KEYS:
        raw = os.environ.get(key, "").strip()
        if raw.isdigit():
            value = int(raw)
            if value > 0:
                configured[key] = value
    return {
        "configured": configured,
        "active": int(threading.active_count()),
        "cpu_count": os.cpu_count(),
        "pools": _thread_pools(),
    }


def _backend(numeric: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    dependencies = numeric.get("dependencies", {})
    if not isinstance(dependencies, Mapping):
        dependencies = {}
    native: dict[str, Any] = {}
    for distribution, module in _NATIVE_MODULES.items():
        native[distribution] = {
            "version": dependencies.get(distribution),
            "available": bool(_module_available(module)),
        }
    numeric_backend = "rust" if native["oel-rust-orbit"]["available"] else "python"
    numba_available = bool(dependencies.get("numba")) and _module_available("numba")
    backend = {
        "numeric": numeric_backend,
        "acceleration": "numba" if numba_available else "python",
        "native": "available" if any(item["available"] for item in native.values()) else "unavailable",
    }
    return backend, native


def _version_alignment(source: str | None, installed: str | None) -> str:
    if source and installed:
        if source == installed:
            return "exact"
        if _release_family(source) == _release_family(installed):
            return "compatible"
        return "mismatch"
    return "unknown"


def _release_family(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, str):
        return None
    match = re.match(r"^\s*(\d+)\.(\d+)", value)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _stable_payload(receipt: Mapping[str, Any]) -> dict[str, Any]:
    oel = receipt.get("oel", {})
    python = receipt.get("python", {})
    numeric = receipt.get("numeric", {})
    backend = receipt.get("backend", {})
    native = receipt.get("native", {})
    platform_info = receipt.get("platform", {})
    threads = receipt.get("threads", {})
    return {
        "schema": receipt.get("schema"),
        "schema_version": receipt.get("schema_version"),
        "oel": {
            key: oel.get(key)
            for key in (
                "distribution",
                "version",
                "source_version",
                "installed_version",
                "version_alignment",
                "source_identity",
            )
        }
        if isinstance(oel, Mapping)
        else {},
        "python": {key: python.get(key) for key in ("implementation", "major", "minor", "abi", "byteorder")}
        if isinstance(python, Mapping)
        else {},
        "numeric": {
            "dependencies": dict(numeric.get("dependencies", {}))
            if isinstance(numeric, Mapping) and isinstance(numeric.get("dependencies", {}), Mapping)
            else {},
            "blas": dict(numeric.get("blas", {})) if isinstance(numeric, Mapping) else {},
            "lapack": dict(numeric.get("lapack", {})) if isinstance(numeric, Mapping) else {},
        },
        "backend": dict(backend) if isinstance(backend, Mapping) else {},
        "native": dict(native) if isinstance(native, Mapping) else {},
        "platform": {key: platform_info.get(key) for key in ("system", "machine", "release")}
        if isinstance(platform_info, Mapping)
        else {},
        "threads": {
            "configured": dict(threads.get("configured", {}))
            if isinstance(threads, Mapping) and isinstance(threads.get("configured", {}), Mapping)
            else {},
        },
    }


def _digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _stable_fingerprint(receipt: Mapping[str, Any]) -> tuple[str | None, bool]:
    """Return the stable build identity and whether its record is well formed."""

    top = receipt.get("build_fingerprint")
    nested = _field(receipt, "build", "fingerprint")
    values = [value for value in (top, nested) if value is not None]
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in values):
        return None, False
    if top is not None and nested is not None and top != nested:
        return None, False
    return (top or nested), True


def capture() -> dict[str, Any]:
    """Capture a JSON-serializable, path-free execution environment record."""

    source_version = source_project_version()
    installed_version = installed_project_version()
    source_identity = _source_identity()
    numeric = _numeric_environment()
    backend, native = _backend(numeric)
    python = {
        "implementation": platform.python_implementation(),
        "version": platform.python_version(),
        "major": int(sys.version_info.major),
        "minor": int(sys.version_info.minor),
        "micro": int(sys.version_info.micro),
        "abi": f"cp{sys.version_info.major}{sys.version_info.minor}"
        if platform.python_implementation() == "CPython"
        else platform.python_implementation().lower(),
        "byteorder": sys.byteorder,
    }
    oel = {
        "distribution": OEL_DISTRIBUTION_NAME,
        "version": source_version or installed_version,
        "source_version": source_version,
        "installed_version": installed_version,
        "version_alignment": _version_alignment(source_version, installed_version),
        "source_identity": source_identity.get("fingerprint"),
        "source_file_count": source_identity.get("file_count", 0),
    }
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "oel": oel,
        "oel_version": oel["version"],
        "source_identity": source_identity,
        "python": python,
        "numeric": numeric,
        "dependencies": numeric["dependencies"],
        "native": native,
        "backend": backend,
        "numeric_backend": backend["numeric"],
        "acceleration_backend": backend["acceleration"],
        "threads": _threads(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
    }
    fingerprint = _digest(_stable_payload(receipt))
    receipt["build"] = {"fingerprint": fingerprint, "algorithm": "sha256"}
    receipt["build_fingerprint"] = fingerprint
    return receipt


def _field(mapping: Mapping[str, Any], *path: str) -> Any:
    current: Any = mapping
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return None
        current = current[key]
    return current


def _versions_compatible(expected: Any, actual: Any) -> str:
    if expected is None:
        return "equal"
    if actual is None:
        return "unsupported"
    if str(expected) == str(actual):
        return "equal"
    left = _release_family(expected)
    right = _release_family(actual)
    if left is not None and left == right:
        return "compatible"
    return "unsupported"


def _compare_expected_fields(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> str:
    statuses: list[str] = []

    expected_schema = expected.get("schema")
    actual_schema = actual.get("schema")
    if expected_schema is not None and expected_schema != actual_schema:
        return "unsupported"
    expected_schema_version = expected.get("schema_version")
    if expected_schema_version is not None and expected_schema_version != actual.get("schema_version"):
        return "unsupported"
    if _field(actual, "oel", "version_alignment") == "mismatch":
        return "unsupported"
    if _field(expected, "oel", "version_alignment") == "mismatch":
        return "unsupported"

    for path in (
        ("oel", "version"),
        ("oel", "source_version"),
        ("oel", "installed_version"),
        ("python", "implementation"),
        ("python", "abi"),
        ("python", "byteorder"),
        ("platform", "system"),
        ("platform", "machine"),
    ):
        value = _field(expected, *path)
        if value is None:
            continue
        actual_value = _field(actual, *path)
        if path[-1] in {"implementation", "abi", "byteorder", "system", "machine"}:
            if value != actual_value:
                return "unsupported"
        else:
            status = _versions_compatible(value, actual_value)
            if status == "unsupported":
                return "unsupported"
            statuses.append(status)

    expected_source_identity = _field(expected, "oel", "source_identity")
    if expected_source_identity is not None and expected_source_identity != _field(actual, "oel", "source_identity"):
        return "unsupported"

    expected_major = _field(expected, "python", "major")
    expected_minor = _field(expected, "python", "minor")
    actual_major = _field(actual, "python", "major")
    actual_minor = _field(actual, "python", "minor")
    if expected_major is not None and expected_major != actual_major:
        return "unsupported"
    if expected_minor is not None:
        if expected_minor != actual_minor:
            return "unsupported"

    expected_dependencies = _field(expected, "numeric", "dependencies")
    actual_dependencies = _field(actual, "numeric", "dependencies")
    if isinstance(expected_dependencies, Mapping):
        if not isinstance(actual_dependencies, Mapping):
            return "unsupported"
        for name, value in expected_dependencies.items():
            if value is None:
                continue
            status = _versions_compatible(value, actual_dependencies.get(name))
            if status == "unsupported":
                return "unsupported"
            statuses.append(status)

    for key in ("blas", "lapack"):
        expected_entry = _field(expected, "numeric", key)
        actual_entry = _field(actual, "numeric", key)
        if not isinstance(expected_entry, Mapping):
            continue
        if not isinstance(actual_entry, Mapping):
            return "unsupported"
        provider = expected_entry.get("provider", expected_entry.get("name"))
        actual_provider = actual_entry.get("provider", actual_entry.get("name"))
        if provider is not None and provider != actual_provider:
            return "unsupported"
        status = _versions_compatible(expected_entry.get("version"), actual_entry.get("version"))
        if status == "unsupported":
            return "unsupported"
        statuses.append(status)

    expected_backend = _field(expected, "backend")
    actual_backend = _field(actual, "backend")
    if isinstance(expected_backend, Mapping):
        if not isinstance(actual_backend, Mapping):
            return "unsupported"
        if expected_backend.get("numeric") is not None and expected_backend.get("numeric") != actual_backend.get(
            "numeric"
        ):
            return "unsupported"
        if expected_backend.get("acceleration") is not None:
            if expected_backend.get("acceleration") != actual_backend.get("acceleration"):
                statuses.append("compatible")

    expected_native = _field(expected, "native")
    actual_native = _field(actual, "native")
    if isinstance(expected_native, Mapping):
        if not isinstance(actual_native, Mapping):
            return "unsupported"
        for name, expected_entry in expected_native.items():
            if not isinstance(expected_entry, Mapping):
                continue
            actual_entry = actual_native.get(name)
            if not isinstance(actual_entry, Mapping):
                return "unsupported"
            if expected_entry.get("available") is True and actual_entry.get("available") is not True:
                return "unsupported"
            status = _versions_compatible(expected_entry.get("version"), actual_entry.get("version"))
            if status == "unsupported":
                return "unsupported"
            statuses.append(status)

    expected_threads = _field(expected, "threads", "configured")
    actual_threads = _field(actual, "threads", "configured")
    if (
        isinstance(expected_threads, Mapping)
        and isinstance(actual_threads, Mapping)
        and expected_threads != actual_threads
    ):
        statuses.append("compatible")

    return "compatible" if "compatible" in statuses else "exact"


def compatibility(expected: dict[str, Any], actual: dict[str, Any]) -> str:
    """Classify an expected receipt against an actual environment.

    ``exact`` means the stable receipt identity and all supplied fields agree.
    ``compatible`` permits patch-level dependency changes and benign runtime
    differences such as thread counts.  A critical identity, ABI, backend,
    major/minor version, or BLAS-provider mismatch is ``unsupported``.
    """

    if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
        return "unsupported"
    if expected.get("schema") not in (None, SCHEMA) or actual.get("schema") != SCHEMA:
        return "unsupported"
    if expected.get("schema_version") not in (None, SCHEMA_VERSION) or actual.get("schema_version") != SCHEMA_VERSION:
        return "unsupported"

    result = _compare_expected_fields(expected, actual)
    if result == "unsupported":
        return result

    expected_fingerprint, expected_fingerprint_valid = _stable_fingerprint(expected)
    actual_fingerprint, actual_fingerprint_valid = _stable_fingerprint(actual)
    if not expected_fingerprint_valid or not actual_fingerprint_valid:
        return "unsupported"
    if expected_fingerprint is not None and actual_fingerprint is None:
        return "unsupported"
    if (
        expected_fingerprint is not None
        and actual_fingerprint is not None
        and expected_fingerprint == actual_fingerprint
    ):
        # A matching digest is only exact after the explicit critical-field
        # checks above.  Never allow a copied or forged fingerprint to hide a
        # backend or ABI mismatch.
        return "exact" if result == "exact" else "compatible"
    if (
        expected_fingerprint is not None
        and actual_fingerprint is not None
        and expected_fingerprint != actual_fingerprint
    ):
        # A stable-build mismatch is unsupported unless the explicit checks
        # already identified a benign runtime difference (for example thread
        # settings).  This keeps a forged or stale fingerprint fail-closed.
        return "compatible" if result == "compatible" else "unsupported"
    return result


__all__ = [
    "COMPATIBILITY_VALUES",
    "SCHEMA",
    "SCHEMA_VERSION",
    "capture",
    "compatibility",
]
