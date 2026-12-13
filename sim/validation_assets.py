"""Content-addressed validation assets with offline verification and restore.

The asset store records the bytes used by a validation reference separately
from the source URL that supplied them.  A source can change or disappear
without changing an existing asset identity.  New bytes therefore require a
new digest and a new record.

This module deliberately contains no validation-domain policy.  Owners such
as ``validation.phase4_assets`` decide which assets are required and consume
the store for acquisition and inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = "oel.validation_asset_store"
SCHEMA_VERSION = 1
_ASSET_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_REDISTRIBUTION = {"allowed", "restricted", "prohibited"}
_STORE_KEYS = {"schema", "schema_version"}
_RECORD_KEYS = {
    "schema",
    "schema_version",
    "asset_id",
    "sha256",
    "size_bytes",
    "source",
    "license",
    "redistribution",
    "transformations",
    "parent_sha256",
    "consumers",
}
_SOURCE_KEYS = {"path", "url", "provider", "version", "retrieved_utc"}


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a regular file."""

    source = Path(path)
    if not source.is_file() or source.is_symlink():
        raise FileNotFoundError(f"Expected a regular asset file: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_id(asset_id: str) -> str:
    value = str(asset_id)
    if not _ASSET_ID.fullmatch(value):
        raise ValueError("asset_id must contain only letters, numbers, '.', '_' or '-'.")
    return value


def _digest(value: str, *, field: str = "sha256") -> str:
    result = str(value).lower()
    if not _DIGEST.fullmatch(result):
        raise ValueError(f"{field} must be a lowercase 64-character SHA-256 digest.")
    return result


def _copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{destination.name}.", suffix=".partial", dir=destination.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            with source.open("rb") as input_stream:
                shutil.copyfileobj(input_stream, stream, length=1024 * 1024)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _assert_no_symlink_tree(root: Path, path: Path) -> None:
    """Reject links at any existing component of ``path`` below ``root``."""

    root = Path(root)
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"Validation asset path must not be a symlink: {path}")
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Validation asset path escapes its root: {path}") from exc
    current = root
    for component in relative.parts:
        current /= component
        if current.is_symlink():
            raise ValueError(f"Validation asset path must not contain a symlink: {current}")


@contextmanager
def _store_lock(root: Path) -> Iterator[None]:
    """Serialize metadata commits while allowing concurrent reads."""

    lock_path = root / ".lock"
    root.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+")
    try:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass
        yield
    finally:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except (ImportError, OSError):
            pass
        handle.close()


class AssetStore:
    """A filesystem-backed immutable, content-addressed asset store."""

    def __init__(self, root: str | Path):
        requested = Path(root).expanduser()
        if requested.exists() and requested.is_symlink():
            raise ValueError(f"Validation asset store root must not be a symlink: {requested}")
        self.root = requested.resolve()
        self.objects = self.root / "objects" / "sha256"
        self.records = self.root / "records"

    def _assert_no_symlink(self, path: Path) -> None:
        """Reject links anywhere below the selected store root."""
        _assert_no_symlink_tree(self.root, path)

    def initialize(self) -> AssetStore:
        self._assert_no_symlink(self.root)
        self.objects.mkdir(parents=True, exist_ok=True)
        self.records.mkdir(parents=True, exist_ok=True)
        store = self.root / "store.json"
        self._assert_no_symlink(self.objects)
        self._assert_no_symlink(self.records)
        self._assert_no_symlink(store)
        if not store.exists():
            _write_json_atomic(store, {"schema": SCHEMA, "schema_version": SCHEMA_VERSION})
        else:
            payload = json.loads(store.read_text(encoding="utf-8"))
            if set(payload) != _STORE_KEYS or payload != {"schema": SCHEMA, "schema_version": SCHEMA_VERSION}:
                raise ValueError("Unsupported validation asset store schema.")
        return self

    def _require(self) -> None:
        self.initialize()

    def object_path(self, digest: str) -> Path:
        value = _digest(digest)
        return self.objects / value[:2] / value[2:]

    def record_path(self, asset_id: str) -> Path:
        return self.records / f"{_safe_id(asset_id)}.json"

    def _read_record(self, asset_id: str) -> dict[str, Any]:
        path = self.record_path(asset_id)
        self._assert_no_symlink(path)
        if not path.is_file():
            raise FileNotFoundError(f"Validation asset record is missing: {asset_id}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        _validate_record(payload)
        return payload

    def import_file(
        self,
        source: str | Path,
        *,
        asset_id: str | None = None,
        expected_sha256: str | None = None,
        source_url: str | None = None,
        provider: str | None = None,
        version: str | None = None,
        license: str = "unspecified",
        redistribution: str = "allowed",
        transformations: list[str] | tuple[str, ...] = (),
        parent_sha256: list[str] | tuple[str, ...] = (),
        consumers: list[str] | tuple[str, ...] = (),
        retrieved_utc: str | None = None,
        source_path: str | None = None,
    ) -> dict[str, Any]:
        """Import verified bytes and atomically commit their immutable record."""

        self._require()
        source_requested = Path(source).expanduser()
        if source_requested.is_symlink():
            raise ValueError(f"Validation asset source must not be a symlink: {source_requested}")
        source_path_obj = source_requested.resolve()
        digest = sha256_file(source_path_obj)
        if expected_sha256 is not None and digest != _digest(expected_sha256, field="expected_sha256"):
            raise ValueError(f"Asset digest mismatch: expected {expected_sha256}, received {digest}.")
        identifier = _safe_id(asset_id or digest)
        mode = str(redistribution)
        if mode not in _REDISTRIBUTION:
            raise ValueError(f"redistribution must be one of {sorted(_REDISTRIBUTION)}.")
        parents = [_digest(item, field="parent_sha256") for item in parent_sha256]
        record = {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "asset_id": identifier,
            "sha256": digest,
            "size_bytes": source_path_obj.stat().st_size,
            "source": {
                "path": str(source_path if source_path is not None else source_path_obj),
                "url": None if source_url is None else str(source_url),
                "provider": None if provider is None else str(provider),
                "version": None if version is None else str(version),
                "retrieved_utc": retrieved_utc or _now(),
            },
            "license": str(license),
            "redistribution": mode,
            "transformations": [str(item) for item in transformations],
            "parent_sha256": parents,
            "consumers": [str(item) for item in consumers],
        }
        with _store_lock(self.root):
            for parent in parents:
                try:
                    self.resolve_digest(parent)
                except (FileNotFoundError, ValueError) as exc:
                    raise ValueError(f"Parent validation asset is unavailable: {parent}") from exc
            object_path = self.object_path(digest)
            self._assert_no_symlink(object_path)
            if object_path.exists():
                if not object_path.is_file() or sha256_file(object_path) != digest:
                    raise ValueError(f"Content-addressed object is corrupt: {object_path}")
            else:
                _copy_atomic(source_path_obj, object_path)
            record_path = self.record_path(identifier)
            self._assert_no_symlink(record_path)
            if record_path.exists():
                existing = self._read_record(identifier)
                if existing["sha256"] != digest or _canonical(existing) != _canonical(record):
                    raise ValueError(f"Immutable asset record already exists with different metadata: {identifier}")
                return existing
            _write_json_atomic(record_path, record)
        return record

    def fetch(self, source_url: str, *, expected_sha256: str, **metadata: Any) -> dict[str, Any]:
        """Fetch to a temporary file and import only after checksum verification."""

        self._require()
        temporary: Path | None = None
        try:
            with urllib.request.urlopen(str(source_url), timeout=120) as response:
                with tempfile.NamedTemporaryFile(mode="wb", prefix="asset-", suffix=".partial", delete=False) as stream:
                    temporary = Path(stream.name)
                    while block := response.read(1024 * 1024):
                        stream.write(block)
            return self.import_file(
                temporary,
                expected_sha256=expected_sha256,
                source_url=source_url,
                retrieved_utc=metadata.pop("retrieved_utc", None),
                **metadata,
            )
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def verify(self, asset_id: str) -> dict[str, Any]:
        self._require()
        record = self._read_record(asset_id)
        path = self.object_path(record["sha256"])
        self._assert_no_symlink(path)
        exists = path.is_file() and not path.is_symlink()
        actual = sha256_file(path) if exists else None
        size_ok = exists and path.stat().st_size == record["size_bytes"]
        return {
            "asset_id": record["asset_id"],
            "expected_sha256": record["sha256"],
            "actual_sha256": actual,
            "exists": exists,
            "size_ok": size_ok,
            "checksum_ok": size_ok and actual == record["sha256"],
            "redistribution": record["redistribution"],
        }

    def resolve(self, asset_id: str) -> Path:
        record = self._read_record(asset_id)
        result = self.verify(asset_id)
        if not result["checksum_ok"]:
            raise ValueError(f"Validation asset is unavailable or corrupt: {asset_id}")
        return self.object_path(record["sha256"])

    def resolve_digest(self, digest: str) -> Path:
        value = _digest(digest)
        path = self.object_path(value)
        self._assert_no_symlink(path)
        if not path.is_file() or sha256_file(path) != value:
            raise FileNotFoundError(f"Validation asset digest is unavailable: {value}")
        return path

    def inventory(self) -> list[dict[str, Any]]:
        self._require()
        rows = []
        for path in sorted(self.records.glob("*.json")):
            rows.append(self._read_record(path.stem))
        return rows

    def estimate_space(self, asset_ids: list[str] | tuple[str, ...] | None = None) -> dict[str, int]:
        rows = self.inventory()
        selected = set(asset_ids) if asset_ids is not None else None
        rows = [row for row in rows if selected is None or row["asset_id"] in selected]
        unique = {row["sha256"]: int(row["size_bytes"]) for row in rows}
        return {"assets": len(rows), "unique_objects": len(unique), "bytes": sum(unique.values())}

    def export_bundle(
        self,
        destination: str | Path,
        *,
        asset_ids: list[str] | tuple[str, ...] | None = None,
        include_restricted: bool = False,
    ) -> Path:
        """Export a portable bundle, refusing prohibited or restricted bytes by default."""

        rows = self.inventory()
        selected = set(asset_ids) if asset_ids is not None else None
        rows = [row for row in rows if selected is None or row["asset_id"] in selected]
        prohibited = [row["asset_id"] for row in rows if row["redistribution"] == "prohibited"]
        restricted = [row["asset_id"] for row in rows if row["redistribution"] == "restricted"]
        if prohibited or (restricted and not include_restricted):
            refused = prohibited + restricted
            raise PermissionError(f"Assets are not redistributable: {refused}")
        row_digests = {row["sha256"] for row in rows}
        missing_parents = sorted(
            {parent for row in rows for parent in row["parent_sha256"] if parent not in row_digests}
        )
        if missing_parents:
            raise ValueError(f"Bundle selection is missing parent validation assets: {missing_parents}")
        target = Path(destination).expanduser().resolve()
        if target.exists() and target.is_symlink():
            raise ValueError(f"Bundle destination must not be a symlink: {target}")
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(f"Bundle destination must be empty: {target}")
        target.mkdir(parents=True, exist_ok=True)
        copied = []
        for row in rows:
            source = self.resolve(row["asset_id"])
            destination_path = target / "objects" / "sha256" / source.relative_to(self.objects)
            if destination_path.exists() and destination_path.is_symlink():
                raise ValueError(f"Bundle destination must not contain a symlink: {destination_path}")
            _copy_atomic(source, destination_path)
            copied.append(row)
        _write_json_atomic(
            target / "manifest.json",
            {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "assets": copied},
        )
        return target

    @classmethod
    def restore_bundle(cls, bundle: str | Path, destination: str | Path) -> AssetStore:
        """Restore a portable bundle after validating every object digest."""

        source_requested = Path(bundle).expanduser()
        if source_requested.exists() and source_requested.is_symlink():
            raise ValueError(f"Validation asset bundle must not be a symlink: {source_requested}")
        source = source_requested.resolve()
        manifest_path = source / "manifest.json"
        if manifest_path.is_symlink():
            raise ValueError(f"Validation asset bundle manifest must not be a symlink: {manifest_path}")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or set(payload) != {"schema", "schema_version", "assets"}
            or payload.get("schema") != SCHEMA
            or payload.get("schema_version") != SCHEMA_VERSION
            or not isinstance(payload.get("assets"), list)
        ):
            raise ValueError("Unsupported validation asset bundle schema.")
        rows = payload["assets"]
        seen_ids: set[str] = set()
        seen_digests: set[str] = set()
        for row in rows:
            _validate_record(row)
            if row["asset_id"] in seen_ids:
                raise ValueError(f"Bundle contains duplicate asset ID: {row['asset_id']}")
            seen_ids.add(row["asset_id"])
            seen_digests.add(row["sha256"])
        for row in rows:
            for parent in row["parent_sha256"]:
                if parent not in seen_digests:
                    raise ValueError(f"Bundle is missing parent validation asset: {parent}")
        object_paths: list[tuple[dict[str, Any], Path]] = []
        for row in rows:
            object_path = source / "objects" / "sha256" / row["sha256"][:2] / row["sha256"][2:]
            _assert_no_symlink_tree(source, object_path)
            if object_path.is_symlink() or not object_path.is_file() or sha256_file(object_path) != row["sha256"]:
                raise ValueError(f"Bundle object is missing or corrupt: {row['asset_id']}")
            if object_path.stat().st_size != row["size_bytes"]:
                raise ValueError(f"Bundle object size does not match its record: {row['asset_id']}")
            object_paths.append((row, object_path))
        store = cls(destination).initialize()
        for row, object_path in object_paths:
            target = store.object_path(row["sha256"])
            store._assert_no_symlink(target)
            with _store_lock(store.root):
                if target.exists() and sha256_file(target) != row["sha256"]:
                    raise ValueError(f"Destination object is corrupt: {target}")
                if not target.exists():
                    _copy_atomic(object_path, target)
                record_path = store.record_path(row["asset_id"])
                if record_path.exists() and _canonical(store._read_record(row["asset_id"])) != _canonical(row):
                    raise ValueError(f"Destination record conflicts: {row['asset_id']}")
                if not record_path.exists():
                    _write_json_atomic(record_path, row)
        return store

    def propose_replacement(
        self,
        asset_id: str,
        candidate_source: str | Path,
        *,
        source_url: str | None = None,
        provider: str | None = None,
        version: str | None = None,
        reason: str = "Source bytes changed or became unavailable.",
    ) -> dict[str, Any]:
        """Describe a new reference without altering the existing identity."""

        original = self._read_record(asset_id)
        candidate_requested = Path(candidate_source).expanduser()
        if candidate_requested.is_symlink():
            raise ValueError(f"Replacement source must not be a symlink: {candidate_requested}")
        candidate_path = candidate_requested.resolve()
        candidate_digest = sha256_file(candidate_path)
        candidate_size = candidate_path.stat().st_size
        changed = candidate_digest != original["sha256"]
        proposed = f"{asset_id}-replacement-{candidate_digest[:12]}"
        proposed = proposed[:128]
        consumers = sorted(set(original["consumers"]))
        return {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "action": "retain_original" if not changed else "import_new_identity_and_requalify",
            "reason": str(reason),
            "original": {
                "asset_id": original["asset_id"],
                "sha256": original["sha256"],
                "size_bytes": original["size_bytes"],
            },
            "candidate": {
                "asset_id": proposed,
                "sha256": candidate_digest,
                "size_bytes": candidate_size,
                "source_path": str(candidate_path),
                "source_url": source_url,
                "provider": provider,
                "version": version,
                "parent_sha256": [original["sha256"]],
            },
            "affected_consumers": consumers,
            "requalification": [
                {"consumer": consumer, "required": bool(changed), "reason": "Reference input identity changed."}
                for consumer in consumers
            ],
        }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_record(payload: dict[str, Any]) -> None:
    if not isinstance(payload, dict) or set(payload) != _RECORD_KEYS:
        raise ValueError("Validation asset record fields are not trusted.")
    if payload.get("schema") != SCHEMA or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported validation asset record schema.")
    _safe_id(str(payload.get("asset_id", "")))
    _digest(str(payload.get("sha256", "")))
    if type(payload.get("size_bytes")) is not int or payload["size_bytes"] < 0:
        raise ValueError("Validation asset size_bytes must be non-negative.")
    source = payload.get("source")
    if not isinstance(source, dict) or set(source) != _SOURCE_KEYS:
        raise ValueError("Validation asset source provenance fields are not trusted.")
    for key, value in source.items():
        if value is not None and not isinstance(value, str):
            raise ValueError(f"Validation asset source field {key!r} must be text or null.")
    if not isinstance(payload.get("license"), str) or not payload["license"].strip():
        raise ValueError("Validation asset license must be non-empty text.")
    if payload.get("redistribution") not in _REDISTRIBUTION:
        raise ValueError("Validation asset redistribution policy is invalid.")
    if not isinstance(payload.get("transformations"), list) or not all(
        isinstance(value, str) for value in payload["transformations"]
    ):
        raise ValueError("Validation asset transformations must be text entries.")
    if not isinstance(payload.get("parent_sha256"), list):
        raise ValueError("Validation asset record has invalid provenance fields.")
    for value in payload["parent_sha256"]:
        _digest(str(value), field="parent_sha256")
    if not isinstance(payload.get("consumers"), list) or not all(
        isinstance(value, str) and value.strip() for value in payload["consumers"]
    ):
        raise ValueError("Validation asset consumers must be non-empty text entries.")


def main(argv: list[str] | None = None) -> int:
    """Inspect and move validation assets without importing the simulator."""

    parser = argparse.ArgumentParser(description="Manage OEL content-addressed validation assets.")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init")
    init.add_argument("root")

    inventory = sub.add_parser("inventory")
    inventory.add_argument("root")

    verify = sub.add_parser("verify")
    verify.add_argument("root")
    verify.add_argument("asset_id")

    estimate = sub.add_parser("estimate")
    estimate.add_argument("root")

    replacement = sub.add_parser("replacement")
    replacement.add_argument("root")
    replacement.add_argument("asset_id")
    replacement.add_argument("candidate_source")
    replacement.add_argument("--source-url")
    replacement.add_argument("--provider")
    replacement.add_argument("--version")
    replacement.add_argument("--reason", default="Source bytes changed or became unavailable.")

    import_parser = sub.add_parser("import")
    import_parser.add_argument("root")
    import_parser.add_argument("source")
    import_parser.add_argument("--asset-id")
    import_parser.add_argument("--expected-sha256")
    import_parser.add_argument("--source-url")
    import_parser.add_argument("--provider")
    import_parser.add_argument("--version")
    import_parser.add_argument("--license", default="unspecified")
    import_parser.add_argument("--redistribution", choices=sorted(_REDISTRIBUTION), default="allowed")

    fetch = sub.add_parser("fetch")
    fetch.add_argument("root")
    fetch.add_argument("source_url")
    fetch.add_argument("--expected-sha256", required=True)
    fetch.add_argument("--asset-id")
    fetch.add_argument("--provider")
    fetch.add_argument("--version")
    fetch.add_argument("--license", default="unspecified")
    fetch.add_argument("--redistribution", choices=sorted(_REDISTRIBUTION), default="allowed")

    export = sub.add_parser("export")
    export.add_argument("root")
    export.add_argument("destination")
    export.add_argument("--asset-id", action="append", dest="asset_ids")
    export.add_argument("--include-restricted", action="store_true")

    restore = sub.add_parser("restore")
    restore.add_argument("bundle")
    restore.add_argument("destination")
    args = parser.parse_args(argv)
    if args.command == "restore":
        result: Any = {"root": str(AssetStore.restore_bundle(args.bundle, args.destination).root)}
    else:
        store = AssetStore(args.root)
        if args.command == "init":
            result = {"root": str(store.initialize().root)}
        elif args.command == "inventory":
            result = store.inventory()
        elif args.command == "verify":
            result = store.verify(args.asset_id)
        elif args.command == "estimate":
            result = store.estimate_space()
        elif args.command == "replacement":
            result = store.propose_replacement(
                args.asset_id,
                args.candidate_source,
                source_url=args.source_url,
                provider=args.provider,
                version=args.version,
                reason=args.reason,
            )
        elif args.command == "import":
            result = store.import_file(
                args.source,
                asset_id=args.asset_id,
                expected_sha256=args.expected_sha256,
                source_url=args.source_url,
                provider=args.provider,
                version=args.version,
                license=args.license,
                redistribution=args.redistribution,
            )
        elif args.command == "fetch":
            result = store.fetch(
                args.source_url,
                expected_sha256=args.expected_sha256,
                asset_id=args.asset_id,
                provider=args.provider,
                version=args.version,
                license=args.license,
                redistribution=args.redistribution,
            )
        elif args.command == "export":
            result = {
                "root": str(
                    store.export_bundle(
                        args.destination, asset_ids=args.asset_ids, include_restricted=args.include_restricted
                    )
                )
            }
        else:
            raise AssertionError(args.command)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


__all__ = ["AssetStore", "SCHEMA", "SCHEMA_VERSION", "sha256_file", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
