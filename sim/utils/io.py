from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from json.encoder import encode_basestring_ascii
from numbers import Integral, Real
from pathlib import Path
from typing import Any

from sim.platform_compat import canonicalize_platform_compatibility_root as _canonicalize_platform_compatibility_root
from sim.security.output_writes import (
    SecureWriteConflict,
    current_output_writer,
    update_output_text,
    write_output_text,
)

_JSON_SCALAR_TYPES = frozenset((str, int, float, bool, type(None)))
_JSON_LEAF_BATCH_LIMIT = 2048


class SafeReadError(OSError):
    """Raised when a bounded no-follow read cannot be completed safely."""


class SafeReadLimitError(SafeReadError):
    """Raised when the verified input exceeds the maximum read size."""


def read_regular_file_nofollow(
    path: str | Path,
    *,
    max_bytes: int,
    min_bytes: int = 0,
) -> bytes:
    """Read one stable regular file without following path-component symlinks."""

    maximum = int(max_bytes)
    minimum = int(min_bytes)
    if maximum < 0 or minimum < 0 or minimum > maximum:
        raise ValueError("read bounds must satisfy 0 <= min_bytes <= max_bytes.")
    lexical = Path(os.path.abspath(os.fspath(Path(path).expanduser())))
    lexical = _canonicalize_platform_compatibility_root(lexical)
    try:
        if os.name == "posix" and os.open in os.supports_dir_fd:
            return _read_posix_nofollow(lexical, minimum=minimum, maximum=maximum)
        return _read_portable_nofollow(lexical, minimum=minimum, maximum=maximum)
    except SafeReadError:
        raise
    except OSError as exc:
        raise SafeReadError(f"Could not safely read regular file {lexical}: {exc}") from exc


def sha256_regular_file_nofollow(
    path: str | Path,
    *,
    max_bytes: int,
    min_bytes: int = 0,
) -> tuple[str, int]:
    """Stream one stable regular file and return its SHA-256 and byte count.

    This is the bounded, memory-efficient companion to
    :func:`read_regular_file_nofollow`. Path components and the final file are
    opened without following symlinks where the platform supports descriptor-
    relative ``O_NOFOLLOW`` traversal.
    """

    maximum = int(max_bytes)
    minimum = int(min_bytes)
    if maximum < 0 or minimum < 0 or minimum > maximum:
        raise ValueError("hash bounds must satisfy 0 <= min_bytes <= max_bytes.")
    lexical = Path(os.path.abspath(os.fspath(Path(path).expanduser())))
    lexical = _canonicalize_platform_compatibility_root(lexical)
    try:
        if os.name == "posix" and os.open in os.supports_dir_fd:
            return _hash_posix_nofollow(lexical, minimum=minimum, maximum=maximum)
        return _hash_portable_nofollow(lexical, minimum=minimum, maximum=maximum)
    except SafeReadError:
        raise
    except OSError as exc:
        raise SafeReadError(f"Could not safely hash regular file {lexical}: {exc}") from exc


def _read_posix_nofollow(path: Path, *, minimum: int, maximum: int) -> bytes:
    parts = path.parts
    if not parts or parts[0] != os.sep or len(parts) < 2:
        raise SafeReadError(f"Expected an absolute file path: {path}")
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    descriptors: list[int] = []
    try:
        current = os.open(os.sep, directory_flags)
        descriptors.append(current)
        for component in parts[1:-1]:
            if component in {"", ".", ".."}:
                raise SafeReadError(f"Unsafe path component in {path}")
            current = os.open(component, directory_flags | nofollow, dir_fd=current)
            descriptors.append(current)
        name = parts[-1]
        if name in {"", ".", ".."}:
            raise SafeReadError(f"Unsafe file name in {path}")
        descriptor = os.open(name, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | nofollow, dir_fd=current)
        descriptors.append(descriptor)
        return _read_stable_descriptor(descriptor, path=path, minimum=minimum, maximum=maximum)
    finally:
        for descriptor in reversed(descriptors):
            try:
                os.close(descriptor)
            except OSError:
                pass


def _read_portable_nofollow(path: Path, *, minimum: int, maximum: int) -> bytes:
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current = current / component
        if current.is_symlink():
            raise SafeReadError(f"Symbolic links are not permitted in evidence paths: {current}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        return _read_stable_descriptor(descriptor, path=path, minimum=minimum, maximum=maximum)
    finally:
        os.close(descriptor)


def _hash_posix_nofollow(path: Path, *, minimum: int, maximum: int) -> tuple[str, int]:
    parts = path.parts
    if not parts or parts[0] != os.sep or len(parts) < 2:
        raise SafeReadError(f"Expected an absolute file path: {path}")
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    descriptors: list[int] = []
    try:
        current = os.open(os.sep, directory_flags)
        descriptors.append(current)
        for component in parts[1:-1]:
            if component in {"", ".", ".."}:
                raise SafeReadError(f"Unsafe path component in {path}")
            current = os.open(component, directory_flags | nofollow, dir_fd=current)
            descriptors.append(current)
        name = parts[-1]
        if name in {"", ".", ".."}:
            raise SafeReadError(f"Unsafe file name in {path}")
        descriptor = os.open(name, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | nofollow, dir_fd=current)
        descriptors.append(descriptor)
        return _hash_stable_descriptor(descriptor, path=path, minimum=minimum, maximum=maximum)
    finally:
        for descriptor in reversed(descriptors):
            try:
                os.close(descriptor)
            except OSError:
                pass


def _hash_portable_nofollow(path: Path, *, minimum: int, maximum: int) -> tuple[str, int]:
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current = current / component
        if current.is_symlink():
            raise SafeReadError(f"Symbolic links are not permitted in evidence paths: {current}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        return _hash_stable_descriptor(descriptor, path=path, minimum=minimum, maximum=maximum)
    finally:
        os.close(descriptor)


def _hash_stable_descriptor(
    descriptor: int,
    *,
    path: Path,
    minimum: int,
    maximum: int,
) -> tuple[str, int]:
    before = os.fstat(descriptor)
    if not stat.S_ISREG(before.st_mode):
        raise SafeReadError(f"Evidence input must be a regular file: {path}")
    if before.st_size < minimum or before.st_size > maximum:
        raise SafeReadError(f"Evidence input must contain between {minimum} and {maximum} bytes: {path}")
    digest = hashlib.sha256()
    total = 0
    while True:
        chunk = os.read(descriptor, 1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > maximum:
            raise SafeReadError(f"Evidence input exceeds {maximum} bytes: {path}")
        digest.update(chunk)
    after = os.fstat(descriptor)
    identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
    if identity_after != identity_before or total != before.st_size:
        raise SafeReadError(f"Evidence input changed while it was being hashed: {path}")
    if total < minimum or total > maximum:
        raise SafeReadError(f"Evidence input must contain between {minimum} and {maximum} bytes: {path}")
    return digest.hexdigest(), total


def _read_stable_descriptor(descriptor: int, *, path: Path, minimum: int, maximum: int) -> bytes:
    before = os.fstat(descriptor)
    if not stat.S_ISREG(before.st_mode):
        raise SafeReadError(f"Evidence input must be a regular file: {path}")
    if before.st_size > maximum:
        raise SafeReadLimitError(f"Evidence input must contain between {minimum} and {maximum} bytes: {path}")
    if before.st_size < minimum:
        raise SafeReadError(f"Evidence input must contain between {minimum} and {maximum} bytes: {path}")
    chunks: list[bytes] = []
    remaining = maximum + 1
    while remaining > 0:
        chunk = os.read(descriptor, min(1024 * 1024, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    content = b"".join(chunks)
    after = os.fstat(descriptor)
    identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
    if identity_after != identity_before or len(content) != before.st_size:
        raise SafeReadError(f"Evidence input changed while it was being read: {path}")
    if len(content) < minimum or len(content) > maximum:
        raise SafeReadError(f"Evidence input must contain between {minimum} and {maximum} bytes: {path}")
    return content


def canonical_evidence_artifact_bytes(
    path: str | Path,
    *,
    root: str | Path,
    max_bytes: int,
) -> bytes:
    """Return deterministic comparison bytes for a retained evidence artifact.

    Ordinary artifacts retain exact byte semantics. JSON artifacts normalize
    only absolute references to their own evidence root, and SQLite artifacts
    are reduced to ordered schema/table content so harmless database-page
    layout differences do not defeat authoritative replay.
    """

    source = Path(path)
    content = read_regular_file_nofollow(source, max_bytes=max_bytes)
    suffix = source.suffix.lower()
    if suffix not in {".json", ".sqlite"}:
        return content
    if suffix == ".json":
        try:
            value = json.loads(
                content.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_json_fields,
                parse_constant=_reject_nonfinite_json_constant,
            )
        except (UnicodeDecodeError, ValueError):
            return content

    evidence_root = Path(root).absolute()
    artifact_paths = frozenset(
        item.relative_to(evidence_root).as_posix() for item in evidence_root.rglob("*") if item.is_file()
    )
    normalize = _evidence_root_normalizer(evidence_root, artifact_paths)
    if suffix == ".sqlite":
        return _canonical_sqlite_bytes(content, normalize)
    normalized = _normalize_nested_manifest_receipts(normalize(value))
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _canonical_sqlite_bytes(content: bytes, normalize: Callable[[Any], Any]) -> bytes:
    connection = sqlite3.connect(":memory:")
    try:
        connection.deserialize(content)
        schema_rows = connection.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
        ).fetchall()
        tables: dict[str, Any] = {}
        for kind, name, _table_name, _sql in schema_rows:
            if kind != "table":
                continue
            quoted = str(name).replace('"', '""')
            rows = connection.execute(f'SELECT * FROM "{quoted}"').fetchall()
            normalized_rows = [normalize(row) for row in rows]
            normalized_rows.sort(
                key=lambda row: json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            )
            tables[str(name)] = normalized_rows
        payload = {
            "schema": normalize(schema_rows),
            "tables": tables,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (sqlite3.DatabaseError, ValueError, TypeError) as exc:
        raise SafeReadError(f"Could not canonicalize SQLite evidence artifact: {exc}") from exc
    finally:
        connection.close()


def _reject_duplicate_json_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON field: {key}")
        value[key] = item
    return value


def _reject_nonfinite_json_constant(value: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {value}")


def _normalize_nested_manifest_receipts(value: Any) -> Any:
    """Remove unstable byte-layout receipts from an already-expanded nested manifest.

    The enclosing manifest still binds the retained nested manifest byte for
    byte, while canonical replay independently compares every artifact named
    by it.  Reducing a nested receipt to its path prevents SQLite page layout
    and atomic-build path text from making an otherwise identical replay fail.
    """

    if not isinstance(value, dict) or not str(value.get("schema_version", "")).endswith("manifest.v1"):
        return value
    files = value.get("files")
    if not isinstance(files, list) or not all(
        isinstance(item, dict) and set(item) == {"path", "bytes", "sha256"} for item in files
    ):
        return value
    return {**value, "files": [{"path": item["path"]} for item in files]}


_STAGED_EVIDENCE_DIR = re.compile(r"\.(.+)\.building-[a-z0-9_]{8}")


def _evidence_root_normalizer(root: Path, artifact_paths: frozenset[str]) -> Callable[[Any], Any]:
    prefix = str(root)
    descendant_prefix = prefix + os.sep
    atomic_prefix = str(root.parent / f".{root.name}.building-")
    parent_prefix = str(root.parent.parent / f".{root.parent.name}.building-")

    def staged_as(component: str, expected: str) -> bool:
        match = _STAGED_EVIDENCE_DIR.fullmatch(component)
        return match is not None and match[1] == expected

    def normalize(value: Any) -> Any:
        if isinstance(value, str):
            # Keep literal placeholders distinct from canonicalized paths.
            if value.startswith("$"):
                return "$" + value
            if value == prefix:
                return "$EVIDENCE_ROOT"
            is_root_path = value.startswith(descendant_prefix)
            if not (is_root_path or value.startswith((atomic_prefix, parent_prefix))):
                return value
            # Path would silently turn a trailing separator or '/.' into a file.
            if os.path.normpath(value) != value:
                return value
            # A campaign and its child runs publish independently via mkdtemp.
            # Match the full retained path, since sibling batches can write
            # identically named files. Never infer identity from a suffix.
            if value.startswith(parent_prefix) and not is_root_path:
                # The child can also be replayed after its parent is published.
                parent, *parts = Path(value).relative_to(root.parent.parent).parts
                if not staged_as(parent, root.parent.name):
                    return value
            else:
                parts = Path(value).relative_to(root.parent).parts
            if len(parts) < 2 or (parts[0] != root.name and not staged_as(parts[0], root.name)):
                return value
            relative = "/".join(parts[1:])
            if relative not in artifact_paths and ".building-" in relative:
                parents = [
                    match[1] if (match := _STAGED_EVIDENCE_DIR.fullmatch(part)) else part
                    for part in parts[1:-1]
                ]
                relative = "/".join([*parents, parts[-1]])
            if relative in artifact_paths:
                return "$EVIDENCE_ROOT/" + relative
            if is_root_path:
                return "$EVIDENCE_ROOT" + value[len(prefix) :]
            return value
        # Scientific SQLite rows usually contain numeric scalars and NULLs.
        # These pass through unchanged without testing each container type.
        value_type = type(value)
        if value_type is float or value_type is int or value is None:
            return value
        if isinstance(value, dict):
            return {str(key): normalize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        if isinstance(value, bytes):
            return {"$bytes_hex": value.hex()}
        return value

    return normalize


def json_safe(value: Any) -> Any:
    value_type = type(value)
    if value_type is float:
        return value if math.isfinite(value) else None
    if value is None or value_type is int or value_type is str or value_type is bool:
        return value
    if isinstance(value, (str, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    item = getattr(value, "item", None)
    if callable(item):
        try:
            scalar = item()
        except Exception:
            scalar = value
        if scalar is not value:
            return json_safe(scalar)
    return value


def write_json(path: str, payload: dict[str, Any]) -> None:
    if current_output_writer() is not None:
        encoder = _native_json_encoder()
        chunks = _iter_json_safe(payload, indent=2) if encoder is None else encoder(payload, _native_json_fallback)
        serialized = "".join(chunks)
        try:
            write_output_text(path, serialized)
        except SecureWriteConflict:
            update_output_text(path, serialized)
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            # Preserve the historical json_safe + json.dump byte contract while
            # sanitizing values as the encoder visits them. Large run logs no
            # longer require a second full-size Python list/dict tree.
            encoder = _native_json_encoder()
            chunks = _iter_json_safe(payload, indent=2) if encoder is None else encoder(payload, _native_json_fallback)
            for chunk in chunks:
                handle.write(chunk)
        tmp.replace(out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


@lru_cache(maxsize=1)
def _native_json_encoder():
    """Use the optional text encoder without requiring a numerical backend."""
    try:
        return getattr(import_module("oel_rust_orbit"), "json_safe_chunks", None)
    except ImportError:
        return None


def _native_json_fallback(value: Any, level: int):
    # The fallback owns uncommon Python types and established coercion/errors.
    # Rebase only actual formatting newlines; JSON string newlines are escaped.
    prefix = "  " * level
    for chunk in _iter_json_safe(value, indent=2):
        yield chunk.replace("\n", "\n" + prefix) if level else chunk


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file without allocating a full-size bytes object."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(int(chunk_size)), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_json_safe(value: Any, *, indent: int | str | None = None):
    """Yield the exact encoding of ``json.dump(json_safe(value))`` lazily."""

    indent_text = None if indent is None else indent if isinstance(indent, str) else " " * int(indent)
    markers: dict[int, Any] = {}

    def scalar(item: Any) -> Any:
        if item is None or isinstance(item, (str, bool, int, float, list, tuple, dict)):
            return item
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, Integral):
            return int(item)
        if isinstance(item, Real):
            numeric = float(item)
            return numeric if math.isfinite(numeric) else None
        convert = getattr(item, "item", None)
        if callable(convert):
            try:
                converted = convert()
            except Exception:
                converted = item
            if converted is not item:
                return scalar(converted)
        return item

    def float_text(item: float) -> str:
        return float.__repr__(item) if math.isfinite(item) else "null"

    @lru_cache(maxsize=32)
    def primitive_group_format(level: int) -> tuple[json.JSONEncoder, str, str]:
        prefix = "" if indent_text is None else "\n" + indent_text * (level + 1)
        separators = (",", ":") if indent_text is None else ("," + prefix, ": ")
        suffix = "" if indent_text is None else "\n" + indent_text * level
        return json.JSONEncoder(separators=separators, allow_nan=False), prefix, suffix

    def encode_primitive_group(item: list | dict, level: int) -> str:
        encoder, prefix, suffix = primitive_group_format(0 if indent_text is None else level)
        encoded = encoder.encode(item)
        if indent_text is None:
            return encoded
        return encoded[0] + prefix + encoded[1:-1] + suffix + encoded[-1]

    def encode(item: Any, level: int):
        item = scalar(item)
        if isinstance(item, str):
            yield encode_basestring_ascii(item)
        elif item is None:
            yield "null"
        elif item is True:
            yield "true"
        elif item is False:
            yield "false"
        elif isinstance(item, int):
            yield int.__repr__(item)
        elif isinstance(item, float):
            yield float_text(item)
        elif isinstance(item, (list, tuple)):
            if 0 < len(item) <= _JSON_LEAF_BATCH_LIMIT and all(type(child) in _JSON_SCALAR_TYPES for child in item):
                # Numeric histories and typed packet vectors have many short
                # primitive rows. Encode each bounded row in the C JSON
                # encoder instead of recursively yielding/writing each cell.
                clean = [
                    None if type(child) is float and not math.isfinite(child) else child
                    for child in item
                ]
                yield encode_primitive_group(clean, level)
                return
            marker = id(item)
            if marker in markers:
                raise ValueError("Circular reference detected")
            markers[marker] = item
            try:
                if not item:
                    yield "[]"
                    return
                yield "["
                child_level = level + 1
                separator = "," if indent_text is None else ",\n" + indent_text * child_level
                if indent_text is not None:
                    yield "\n" + indent_text * child_level
                for index, child in enumerate(item):
                    if index:
                        yield separator
                    yield from encode(child, child_level)
                if indent_text is not None:
                    yield "\n" + indent_text * level
                yield "]"
            finally:
                markers.pop(marker, None)
        elif isinstance(item, dict):
            marker = id(item)
            if marker in markers:
                raise ValueError("Circular reference detected")
            markers[marker] = item
            try:
                # json_safe historically constructs a new dict with string
                # keys. Preserve its last-value-wins collision behavior while
                # retaining the first key's insertion position.
                normalized_items: dict[str, Any] = {}
                for key, child in item.items():
                    normalized_items[str(key)] = child
                if not normalized_items:
                    yield "{}"
                    return
                if len(normalized_items) <= _JSON_LEAF_BATCH_LIMIT and all(
                    type(child) in _JSON_SCALAR_TYPES for child in normalized_items.values()
                ):
                    clean = {
                        key: None if type(child) is float and not math.isfinite(child) else child
                        for key, child in normalized_items.items()
                    }
                    yield encode_primitive_group(clean, level)
                    return
                yield "{"
                child_level = level + 1
                separator = "," if indent_text is None else ",\n" + indent_text * child_level
                if indent_text is not None:
                    yield "\n" + indent_text * child_level
                for index, (key, child) in enumerate(normalized_items.items()):
                    if index:
                        yield separator
                    yield encode_basestring_ascii(key)
                    yield ": " if indent_text is not None else ":"
                    yield from encode(child, child_level)
                if indent_text is not None:
                    yield "\n" + indent_text * level
                yield "}"
            finally:
                markers.pop(marker, None)
        else:
            raise TypeError(f"Object of type {item.__class__.__name__} is not JSON serializable")

    yield from encode(value, 0)
