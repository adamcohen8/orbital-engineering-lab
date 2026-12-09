"""Bounded discovery adapters for standalone public analysis products.

The analysis producers own their manifests and replay contracts.  Discovery
only reads those producer-owned manifests, returns a small identity/route
descriptor, and deliberately does not read normalized inputs, CSV histories,
or result payloads.  A descriptor is therefore *declared* evidence; callers
must use the typed replay route before treating it as verified evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from sim.security.input_reads import SecureReadError

ANALYSIS_PRODUCT_DISCOVERY_SCHEMA = "oel.review.analysis_product_discovery.v1"
MAX_MANIFEST_BYTES = 1 * 1024 * 1024
# Discovery reads only the manifest. Typed replay applies the file-read limit.
MAX_DECLARED_ARTIFACT_BYTES = (1 << 63) - 1
MAX_ARTIFACT_RECEIPTS = 32
_DIGEST_CHARACTERS = frozenset("0123456789abcdef")


class ProductReader(Protocol):
    """Descriptor-bound reader surface shared with protected discovery."""

    def read_bytes(self, relative: str | Path, *, max_bytes: int | None = None) -> bytes: ...

    def entry_stat(self, relative: str | Path) -> os.stat_result: ...


@dataclass(frozen=True)
class _ProductSpec:
    manifest_name: str
    product_kind: str
    schema: str
    identity_fields: tuple[str, ...]
    disposition_fields: tuple[str, ...]
    digest_fields: tuple[str, ...]
    python_api: str
    mcp_tool: str
    cli_command: str
    variant: str | None = None


_PRODUCT_SPECS: tuple[_ProductSpec, ...] = (
    _ProductSpec(
        manifest_name="mission_schedule_manifest.json",
        product_kind="mission_scheduling",
        schema="oel.mission_scheduling_evidence.v1",
        identity_fields=("analysis_id",),
        disposition_fields=("status",),
        digest_fields=("input_semantic_sha256", "schedule_semantic_sha256"),
        python_api="sim.mission_scheduling.verify_mission_scheduling_artifacts",
        mcp_tool="oel.replay_mission_scheduling.v1",
        cli_command="python -m sim.mission_scheduling replay",
    ),
    _ProductSpec(
        manifest_name="constellation_design_manifest.json",
        product_kind="constellation_design",
        schema="oel.constellation_design_evidence.v1",
        identity_fields=("analysis_id",),
        disposition_fields=("status", "recommended_design_id"),
        digest_fields=("input_semantic_sha256", "result_semantic_sha256"),
        python_api="sim.constellation_design.verify_constellation_design_artifacts",
        mcp_tool="oel.replay_constellation_design.v1",
        cli_command="python -m sim.constellation_design replay",
    ),
    _ProductSpec(
        manifest_name="orbit_lifetime_manifest.json",
        product_kind="orbit_lifetime",
        schema="oel.orbit_lifetime_manifest.v1",
        identity_fields=("analysis_id", "asset_id"),
        disposition_fields=("status", "outcome"),
        digest_fields=("problem_semantic_sha256", "result_semantic_sha256"),
        python_api="sim.orbit_lifetime.verify_orbit_lifetime_artifacts",
        mcp_tool="oel.replay_orbit_lifetime.v1",
        cli_command="python -m sim.orbit_lifetime replay",
        variant="single",
    ),
    _ProductSpec(
        manifest_name="orbit_lifetime_comparison_manifest.json",
        product_kind="orbit_lifetime_comparison",
        schema="oel.orbit_lifetime_comparison_manifest.v1",
        identity_fields=("comparison_id",),
        disposition_fields=("status",),
        digest_fields=("comparison_semantic_sha256", "result_semantic_sha256"),
        python_api="sim.orbit_lifetime.verify_orbit_lifetime_comparison_artifacts",
        mcp_tool="oel.replay_orbit_lifetime_comparison.v1",
        cli_command="python -m sim.orbit_lifetime replay-comparison",
        variant="comparison",
    ),
    _ProductSpec(
        manifest_name="spacecraft_power_manifest.json",
        product_kind="spacecraft_power",
        schema="oel.spacecraft_power_manifest.v1",
        identity_fields=("analysis_id", "asset_id"),
        disposition_fields=("status", "feasibility"),
        digest_fields=("problem_semantic_sha256", "history_semantic_sha256", "result_semantic_sha256"),
        python_api="sim.spacecraft_power.verify_spacecraft_power_artifacts",
        mcp_tool="oel.replay_spacecraft_power.v1",
        cli_command="python -m sim.spacecraft_power replay",
    ),
)


def _relative(root: Path, path: Path) -> str:
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError("Analysis product path is outside the output directory.") from exc
    return relative.as_posix()


def _entry_kind(root: Path, path: Path, *, reader: ProductReader | None) -> str | None:
    """Check one fixed manifest entry without enumerating its parent."""

    try:
        if reader is not None:
            mode = reader.entry_stat(_relative(root, path)).st_mode
            if stat.S_ISREG(mode):
                return "file"
            if stat.S_ISDIR(mode):
                return "directory"
            return None
        if path.is_symlink():
            return None
        if path.is_file():
            return "file"
        if path.is_dir():
            return "directory"
    except (FileNotFoundError, NotADirectoryError, OSError, SecureReadError, ValueError):
        return None
    return None


def _read_manifest(root: Path, path: Path, *, reader: ProductReader | None) -> tuple[dict[str, Any], dict[str, Any]] | None:
    relative = _relative(root, path)
    try:
        if reader is not None:
            content = reader.read_bytes(relative, max_bytes=MAX_MANIFEST_BYTES)
        else:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_MANIFEST_BYTES:
                return None
            with path.open("rb") as stream:
                content = stream.read(MAX_MANIFEST_BYTES + 1)
            if len(content) > MAX_MANIFEST_BYTES:
                return None
        # Hash the exact bounded bytes parsed below.  A second path-based
        # metadata/read pass could attribute a replacement manifest's digest
        # to the first manifest's contents.
        record = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
        value = json.loads(content.decode("utf-8"))
    except (
        FileNotFoundError,
        NotADirectoryError,
        OSError,
        SecureReadError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
    ):
        return None
    if not isinstance(value, Mapping):
        return None
    return dict(value), record


def _digest(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip().lower()
    if len(candidate) != 64 or any(character not in _DIGEST_CHARACTERS for character in candidate):
        return None
    return candidate


def _text(value: Any, *, maximum: int = 256) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate or len(candidate) > maximum:
        return None
    return candidate


def _receipt_rows(value: Any) -> list[dict[str, Any]] | None:
    # These are parser/read-safety bounds on producer-declared receipt values.
    # They do not verify the referenced files; typed replay owns that claim.
    if not isinstance(value, list) or not value or len(value) > MAX_ARTIFACT_RECEIPTS:
        return None
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping) or set(item) != {"path", "bytes", "sha256"}:
            return None
        path = _text(item.get("path"))
        if path is None or path in seen:
            return None
        relative = Path(path)
        if relative.is_absolute() or not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
            return None
        size = item.get("bytes")
        digest = _digest(item.get("sha256"))
        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or not 0 <= size <= MAX_DECLARED_ARTIFACT_BYTES
            or digest is None
        ):
            return None
        seen.add(path)
        rows.append({"path": path, "bytes": int(size), "sha256": digest})
    return rows


def _product_record(
    source_root: Path,
    product_root: Path,
    manifest_path: Path,
    spec: _ProductSpec,
    *,
    reader: ProductReader | None,
) -> dict[str, Any] | None:
    loaded = _read_manifest(source_root, manifest_path, reader=reader)
    if loaded is None:
        return None
    manifest, manifest_file = loaded
    if manifest.get("schema_version") != spec.schema:
        return None
    identity: dict[str, str] = {}
    for field in spec.identity_fields:
        value = _text(manifest.get(field))
        if value is None:
            return None
        identity[field] = value
    dispositions: dict[str, Any] = {}
    for field in spec.disposition_fields:
        raw_value = manifest.get(field)
        # Constellation producers intentionally emit null when every retained
        # candidate is infeasible; preserve that declared disposition instead
        # of treating a valid producer manifest as malformed.
        if field == "recommended_design_id" and raw_value is None:
            dispositions[field] = None
            continue
        value = _text(raw_value)
        if value is None:
            return None
        dispositions[field] = value
    digests: dict[str, str] = {}
    for field in spec.digest_fields:
        value = _digest(manifest.get(field))
        if value is None:
            return None
        digests[field] = value
    receipts = _receipt_rows(manifest.get("artifacts"))
    if receipts is None:
        return None
    relative_manifest = _relative(source_root, manifest_path)
    relative_dir = _relative(source_root, product_root) or "."
    return {
        "product_kind": spec.product_kind,
        "product_variant": spec.variant,
        "product_dir": relative_dir,
        "manifest_path": relative_manifest,
        "manifest_schema": spec.schema,
        "manifest_file_sha256": _digest(manifest_file.get("sha256")),
        "manifest_bytes": int(manifest_file.get("bytes", 0) or 0),
        "declared_identity": identity,
        "declared_disposition": dispositions,
        "declared_digests": digests,
        "artifact_count": len(receipts),
        "artifact_bytes": sum(item["bytes"] for item in receipts),
        "discovery_limits": {
            "manifest_max_bytes": MAX_MANIFEST_BYTES,
            "artifact_receipt_count_max": MAX_ARTIFACT_RECEIPTS,
            "declared_artifact_bytes_each_max": MAX_DECLARED_ARTIFACT_BYTES,
            "semantics": "parser_bounds_only; typed replay verifies artifact receipts",
        },
        "artifact_receipts_disposition": "declared",
        "evidence_status": "declared",
        "integrity_disposition": "declared",
        "verification_route": {
            "python_api": spec.python_api,
            "mcp_tool": spec.mcp_tool,
            "cli": f"{spec.cli_command} <evidence_dir>",
            "note": "Discovery reads the producer-owned manifest only; typed replay is required for verified evidence.",
        },
    }


def discover_analysis_product(
    output_dir: str | Path,
    product_kind: str,
    *,
    reader: ProductReader | None = None,
    reader_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Discover one bounded standalone product at its producer output path.

    The caller supplies the exact producer output directory.  This avoids
    recursive scans and keeps a normal run inspection from enumerating
    unrelated or private descendants.  Discovery never opens a normalized
    problem/history, executes a solver, or claims that a producer's declared
    status is an authoritative replay result.
    """

    requested = Path(output_dir).expanduser()
    if requested.is_symlink() or not requested.is_dir():
        raise ValueError("Analysis product discovery requires a real output directory.")
    product_root = Path(os.path.abspath(requested))
    if reader_root is not None:
        source_root = Path(os.path.abspath(Path(reader_root).expanduser()))
    elif reader is not None and hasattr(reader, "path"):
        source_root = Path(os.path.abspath(Path(reader.path)))  # type: ignore[attr-defined]
    else:
        source_root = product_root
    try:
        product_root.relative_to(source_root)
    except ValueError as exc:
        raise ValueError("Analysis product output must be inside the protected reader root.") from exc
    spec = next((item for item in _PRODUCT_SPECS if item.product_kind == product_kind), None)
    if spec is None:
        raise ValueError(f"Unknown standalone analysis product kind: {product_kind!r}.")
    manifest_path = product_root / spec.manifest_name
    if _entry_kind(source_root, manifest_path, reader=reader) != "file":
        return None
    return _product_record(source_root, product_root, manifest_path, spec, reader=reader)


__all__ = [
    "ANALYSIS_PRODUCT_DISCOVERY_SCHEMA",
    "ProductReader",
    "discover_analysis_product",
]
