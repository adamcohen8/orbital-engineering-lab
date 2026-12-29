"""Capture and export the file inputs of an executable study.

Capture is deliberately read-only.  It resolves resource paths relative to
the source YAML directory, binds file bytes and transitive structured-resource
references, and returns a copy of the study whose captured paths use logical
``inputs/...`` locators.  :func:`export_inputs` is the explicit copy operation;
ordinary runs do not copy any input into an output directory.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from sim.utils.io import SafeReadError, read_regular_file_nofollow, sha256_regular_file_nofollow

__all__ = [
    "INPUT_MANIFEST_SCHEMA",
    "InputCaptureError",
    "capture",
    "export_inputs",
    "relocate",
]

INPUT_MANIFEST_SCHEMA = "oel.input_manifest.v1"
_MAX_FILE_BYTES = 8 * 1024 * 1024 * 1024
_MAX_PARSE_BYTES = 8 * 1024 * 1024
_MAX_FILES = 100_000
_MAX_TRANSITIVE_DEPTH = 16
_INLINE_LIMIT = 64 * 1024

_PATH_KEYS = frozenset(
    {
        "path",
        "file",
        "filename",
        "filepath",
        "file_path",
        "source_path",
        "resource_path",
        "data_path",
        "coeff_path",
        "label_path",
        "eop_path",
        "ephemeris_path",
        "observation_path",
        "observations_path",
        "catalog",
        "catalog_path",
        "ephemeris",
        "eop",
        "eop_file",
        "leap_seconds",
        "leap_seconds_path",
        "gravity",
        "gravity_path",
        "atmosphere",
        "atmosphere_path",
        "terrain",
        "terrain_path",
        "station_catalog",
        "station_file",
        "observations",
        "measurement_file",
        "measurements",
        "table",
        "table_path",
        "kernel",
        "kernels",
        "include",
        "includes",
        "resource",
        "resources",
        "dependency",
        "dependencies",
        "input_file",
        "input_path",
        "calibration_file",
        "calibration_path",
        "spice_kernels",
        "summary_json",
        "baseline_summary_json",
        "reference_json",
    }
)
_INLINE_KEYS = frozenset({"inline", "inline_data", "payload", "records"})
_OUTPUT_KEYS = frozenset(
    {"output", "outputs", "output_dir", "output_path", "artifact", "artifacts", "receipt", "review"}
)
_NONPORTABLE_KEYS = frozenset(
    {"callback", "callbacks", "callable", "function", "provider", "stream", "live_stream", "service", "endpoint"}
)
_STRUCTURED_SUFFIXES = frozenset({".json", ".yaml", ".yml", ".toml", ".cfg", ".ini"})
_FORMAT_BY_SUFFIX = {
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".csv": "csv",
    ".tsv": "tsv",
    ".txt": "text",
    ".rinex": "rinex",
    ".rnx": "rinex",
    ".sp3": "sp3",
    ".eof": "eof",
    ".oem": "oem",
}
_URL_RE = re.compile(r"^(?:[a-z][a-z0-9+.-]*:)?//", re.IGNORECASE)
_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_NON_FILE_KEYS = frozenset(
    {
        "parameter_path",
        "metric_path",
        "object_path",
        "object_id",
        "object_reference",
        "reference_object",
        "source_id",
        "data_source",
        "source_config_path",
    }
)
_BROAD_PATH_KEYS = frozenset(
    {
        "catalog",
        "ephemeris",
        "eop",
        "eop_file",
        "leap_seconds",
        "gravity",
        "atmosphere",
        "terrain",
        "station_catalog",
        "station_file",
        "observations",
        "measurement_file",
        "measurements",
        "table",
        "kernel",
        "kernels",
        "include",
        "includes",
        "resource",
        "resources",
        "dependency",
        "dependencies",
        "spice_kernels",
    }
)


class InputCaptureError(ValueError):
    """Raised when an executable input cannot be bound safely."""


@dataclass
class _Record:
    source: Path | None
    identifier: str
    logical_path: str | None
    kind: str
    format: str
    sha256: str
    bytes: int
    roles: list[str] = field(default_factory=list)
    files: list[dict[str, Any]] = field(default_factory=list)
    inline: Any = None
    has_inline: bool = False

    def as_manifest(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "id": self.identifier,
            "kind": self.kind,
            "format": self.format,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "roles": list(self.roles),
            "role": self.roles[0] if self.roles else "",
        }
        if self.logical_path is not None:
            record.update(
                {
                    "logical_path": self.logical_path,
                    "path": self.logical_path,
                    "portable_locator": self.logical_path,
                }
            )
        if self.files:
            record["files"] = [dict(item) for item in self.files]
        if self.has_inline:
            record["value"] = copy.deepcopy(self.inline)
        return record


class _Capture:
    def __init__(self, base: Path, policy: Any | None = None) -> None:
        self.base = _checked_base(base)
        self.policy = policy
        self.path_base = _policy_input_base(self.base, policy)
        self.records: dict[str, _Record] = {}
        self._next_suffix: dict[str, int] = {}
        self.by_source: dict[Path, _Record] = {}
        self.by_inline: dict[str, _Record] = {}
        self.logical_sources: dict[str, Path] = {}
        self.reasons: list[str] = []
        self.missing: list[str] = []
        self.scanned_sources: set[Path] = set()
        self.file_count = 0

    def add_reason(self, reason: str) -> None:
        if reason not in self.reasons:
            self.reasons.append(reason)

    def finish(self) -> None:
        if self.missing:
            missing = "; ".join(dict.fromkeys(self.missing))
            raise FileNotFoundError(f"input capture missing required resource(s): {missing}")

    def allocate_id(self, preferred: str, source: Path | None = None) -> str:
        cleaned = _portable_id(preferred)
        used = self.records
        if cleaned not in used:
            return cleaned
        if source is not None:
            candidate = f"{cleaned}-{_source_token(source)}"
            if candidate not in used:
                return candidate
        # Records only accumulate during capture. Earlier suffixes remain
        # occupied, but another preferred ID may have taken the next one.
        index = self._next_suffix.get(cleaned, 2)
        while f"{cleaned}-{index}" in used:
            index += 1
        self._next_suffix[cleaned] = index + 1
        return f"{cleaned}-{index}"

    def allocate_logical(
        self,
        source: Path,
        *,
        is_directory: bool,
        sha256: str,
        hint: str | None = None,
    ) -> str:
        if hint is not None:
            path = PurePosixPath(hint)
        else:
            try:
                relative = source.relative_to(self.base)
                path = PurePosixPath("inputs") / PurePosixPath(relative.as_posix())
            except ValueError:
                path = PurePosixPath("inputs") / "external" / (source.name or "resource")
        candidate = _safe_logical_path(path)
        owner = self.logical_sources.get(candidate)
        if owner is None or owner == source:
            self.logical_sources[candidate] = source
            return candidate
        suffix = sha256[:12]
        candidate_path = path.with_name(f"{path.stem}-{suffix}{path.suffix}")
        candidate = _safe_logical_path(candidate_path)
        index = 2
        while candidate in self.logical_sources and self.logical_sources[candidate] != source:
            candidate = _safe_logical_path(path.with_name(f"{path.stem}-{suffix}-{index}{path.suffix}"))
            index += 1
        self.logical_sources[candidate] = source
        return candidate

    def add_file(self, raw: str | Path, *, root: Path, role: str, format_hint: str | None = None) -> _Record | None:
        source = self.resolve(raw, root=root, role=role)
        if source is None:
            return None
        if source in self.by_source:
            record = self.by_source[source]
            _add_role(record, role)
            return record
        is_directory = source.is_dir()
        hint = _logical_hint(raw)
        if is_directory:
            sha256, total_bytes, files = self.hash_directory(source, role=role, logical_hint=hint)
        else:
            try:
                sha256, total_bytes = sha256_regular_file_nofollow(source, max_bytes=_MAX_FILE_BYTES)
            except (OSError, SafeReadError) as exc:
                raise InputCaptureError(f"could not hash input {role} ({source.name}): {exc}") from exc
            files = []
        logical = self.allocate_logical(source, is_directory=is_directory, sha256=sha256, hint=hint)
        identifier = self.allocate_id(_identifier_for_role(role), source)
        record = _Record(
            source=source,
            identifier=identifier,
            logical_path=logical,
            kind="directory" if is_directory else "file",
            format=format_hint or _format_for(source),
            sha256=sha256,
            bytes=total_bytes,
            roles=[role],
            files=files,
        )
        self.records[record.identifier] = record
        self.by_source[source] = record
        self.file_count += len(files) if is_directory else 1
        if self.file_count > _MAX_FILES:
            raise InputCaptureError(f"input dependency set exceeds {_MAX_FILES} files")
        self.scan_transitive(record, role=role)
        return record

    def hash_directory(
        self,
        source: Path,
        *,
        role: str,
        logical_hint: str | None = None,
    ) -> tuple[str, int, list[dict[str, Any]]]:
        if source.is_symlink():
            raise InputCaptureError(f"unsafe symbolic-link directory for {role}: {source}")
        rows: list[tuple[str, str, int, Path]] = []
        for root, directories, filenames in os.walk(source, topdown=True, followlinks=False):
            root_path = Path(root)
            directories[:] = sorted(directories)
            filenames = sorted(filenames)
            for name in directories + filenames:
                candidate = root_path / name
                if candidate.is_symlink():
                    raise InputCaptureError(f"symbolic links are not permitted in input directory {source}")
            for name in filenames:
                candidate = root_path / name
                relative = candidate.relative_to(source).as_posix()
                try:
                    digest, size = sha256_regular_file_nofollow(candidate, max_bytes=_MAX_FILE_BYTES)
                except (OSError, SafeReadError) as exc:
                    raise InputCaptureError(f"could not hash input directory member {candidate}: {exc}") from exc
                rows.append((relative, digest, size, candidate))
        rows.sort(key=lambda row: row[0])
        root_digest = hashlib.sha256()
        total_bytes = 0
        logical_root = self.allocate_logical(
            source,
            is_directory=True,
            sha256="0" * 64,
            hint=logical_hint,
        )
        files: list[dict[str, Any]] = []
        for relative, digest, size, _candidate in rows:
            total_bytes += size
            root_digest.update(_canonical_json_bytes([relative, digest, size]))
            logical = f"{logical_root}/{PurePosixPath(relative).as_posix()}"
            files.append({"path": logical, "logical_path": logical, "bytes": size, "sha256": digest})
        root_hash = root_digest.hexdigest()
        owner = self.logical_sources.get(logical_root)
        if owner is not None and owner != source:
            old_root = PurePosixPath(logical_root)
            logical_root = self.allocate_logical(source, is_directory=True, sha256=root_hash)
            files = [
                {
                    **item,
                    "path": f"{logical_root}/{PurePosixPath(item['path']).relative_to(old_root).as_posix()}",
                    "logical_path": f"{logical_root}/{PurePosixPath(item['path']).relative_to(old_root).as_posix()}",
                }
                for item in files
            ]
        return root_hash, total_bytes, files

    def resolve(self, raw: str | Path, *, root: Path, role: str) -> Path | None:
        text = str(raw).strip() if not isinstance(raw, Path) else str(raw)
        if not text:
            return None
        if _URL_RE.match(text):
            self.add_reason(f"{role}: external locator is not captured ({text})")
            return None
        if text.startswith("data:"):
            self.add_reason(f"{role}: data URI is not captured")
            return None
        if _looks_like_module(text) and not _looks_like_file(text):
            self.add_reason(f"{role}: importable or provider locator requires a registered resource ({text})")
            return None
        path = Path(text).expanduser()
        if not path.is_absolute():
            if any(part == ".." for part in path.parts) and self.policy is None:
                candidate = (root / path).resolve(strict=False)
                if not _is_relative_to(candidate, self.base):
                    raise InputCaptureError(f"{role}: path traversal is not permitted: {text}")
            path = root / path
        lexical = Path(os.path.abspath(os.fspath(path)))
        if not lexical.exists():
            self.missing.append(f"{role}={text}")
            return None
        if lexical.is_symlink():
            raise InputCaptureError(f"{role}: symbolic-link inputs are not permitted: {text}")
        resolved = lexical.resolve(strict=True)
        _reject_symlink_components(lexical, role=role)
        if self.policy is not None:
            resolver_name = "resolve_input_directory" if resolved.is_dir() else "resolve_input_file"
            resolver = getattr(self.policy, resolver_name, None)
            try:
                if callable(resolver):
                    resolved = Path(resolver(text, purpose=role, base_dir=root, must_exist=True)).resolve(strict=True)
                elif resolved.is_dir():
                    # ConfigPathPolicy has a file resolver but also protects
                    # directory inputs through the same read-root policy.
                    roots = tuple(Path(item).resolve() for item in getattr(self.policy, "read_roots", ()))
                    ensure_allowed = getattr(self.policy, "_ensure_allowed", None)
                    if callable(ensure_allowed):
                        ensure_allowed(resolved, roots=roots, purpose=role, access="read")
                    elif not any(_is_relative_to(resolved, item) for item in roots):
                        raise ValueError(f"outside allowed input roots: {resolved}")
            except (OSError, ValueError) as exc:
                raise InputCaptureError(f"{role}: path policy rejected {text}: {exc}") from exc
        _reject_symlink_components(resolved, role=role)
        if not resolved.is_file() and not resolved.is_dir():
            raise InputCaptureError(f"{role}: input is not a regular file or directory: {text}")
        return resolved

    def add_inline(self, value: Any, *, role: str, format_hint: str | None = None) -> _Record:
        plain = _plain(value)
        encoded = _canonical_json_bytes(plain)
        digest = hashlib.sha256(encoded).hexdigest()
        key = digest + ":" + role
        if key in self.by_inline:
            record = self.by_inline[key]
            _add_role(record, role)
            return record
        identifier = self.allocate_id(_identifier_for_role(role) + "-inline")
        record = _Record(
            source=None,
            identifier=identifier,
            logical_path=None,
            kind="inline",
            format=format_hint or "typed",
            sha256=digest,
            bytes=len(encoded),
            roles=[role],
            inline=plain,
            has_inline=True,
        )
        self.records[record.identifier] = record
        self.by_inline[key] = record
        if record.bytes > _INLINE_LIMIT:
            self.add_reason(f"{role}: inline value exceeds {_INLINE_LIMIT} bytes; export it as a declared file")
        return record

    def record_for(self, raw: str | Path, *, root: Path, role: str) -> _Record | None:
        source = self.resolve(raw, root=root, role=role)
        return None if source is None else self.by_source.get(source)

    def scan_transitive(self, record: _Record, *, role: str) -> None:
        if record.source is None or record.kind == "inline":
            return
        if record.source in self.scanned_sources:
            return
        self.scanned_sources.add(record.source)
        if record.source.is_dir() or record.source.suffix.lower() not in _STRUCTURED_SUFFIXES:
            return
        try:
            if record.source.stat().st_size > _MAX_PARSE_BYTES:
                return
            payload = read_regular_file_nofollow(record.source, max_bytes=_MAX_PARSE_BYTES)
            parsed = yaml.safe_load(payload.decode("utf-8"))
        except (OSError, UnicodeDecodeError, SafeReadError, yaml.YAMLError):
            return
        self.scan_value(parsed, root=record.source.parent, location=f"{role}::resource", depth=1)

    def scan_value(self, value: Any, *, root: Path, location: str, depth: int = 0) -> None:
        if depth > _MAX_TRANSITIVE_DEPTH:
            self.add_reason(f"{location}: transitive resource nesting exceeds {_MAX_TRANSITIVE_DEPTH}")
            return
        if isinstance(value, Mapping):
            for key, item in value.items():
                key_text = str(key)
                role = f"{location}.{key_text}"
                if _is_nonportable_key(key_text):
                    self.add_reason(f"{role}: live/provider/callback dependency is nonportable")
                if _is_resource_key(key_text, location=role, value=item) and not isinstance(item, Mapping):
                    self.capture_candidate(item, root=root, role=role, context=value)
                elif _is_resource_key(key_text, location=role, value=item) and isinstance(item, Mapping):
                    child_root = (
                        self.base if location.lower() == "study" and key_text.lower() == "data_sources" else root
                    )
                    self.scan_value(item, root=child_root, location=role, depth=depth + 1)
                elif _is_inline_key(key_text) and _inline_context(location):
                    self.add_inline(item, role=role, format_hint=_format_from_mapping(value))
                else:
                    child_root = (
                        self.base if location.lower() == "study" and key_text.lower() == "data_sources" else root
                    )
                    self.scan_value(item, root=child_root, location=role, depth=depth + 1)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            for index, item in enumerate(value):
                self.scan_value(item, root=root, location=f"{location}[{index}]", depth=depth + 1)

    def capture_candidate(self, value: Any, *, root: Path, role: str, context: Mapping[str, Any] | None) -> None:
        format_hint = _format_from_mapping(context)
        for index, item in enumerate(_candidate_values(value)):
            item_role = role if index == 0 else f"{role}[{index}]"
            if isinstance(item, (str, Path)):
                self.add_file(item, root=root, role=item_role, format_hint=format_hint)
            else:
                self.scan_value(item, root=root, location=item_role, depth=1)


def capture(
    study: dict[str, Any],
    base: Path,
    *,
    policy: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Capture file and inline dependencies without writing or copying files.

    ``base`` is the directory containing the source YAML.  The returned study
    is a deep copy with captured path fields rewritten to logical
    ``inputs/...`` locators.  ``policy`` is an optional existing OEL config
    path policy; when supplied it is applied to each file and directory input
    after the local traversal checks.  Missing resources and unsafe path
    spellings raise before a manifest is returned.
    """

    if not isinstance(study, dict):
        raise TypeError("study must be a mapping")
    context = _Capture(base, policy=policy)
    source = copy.deepcopy(study)
    source.pop("receipt", None)
    context.scan_value(source, root=context.path_base, location="study")
    context.finish()
    portable = _rewrite_study(source, context=context, root=context.path_base, location="study")
    manifest = _manifest(context.records.values(), portable)
    return portable, manifest, list(context.reasons)


def export_inputs(
    study: dict[str, Any],
    base: Path,
    destination: Path,
    *,
    policy: Any | None = None,
) -> dict[str, Any]:
    """Copy captured inputs into ``destination`` and return the rewritten study.

    ``destination`` may already contain run outputs.  Existing input files are
    accepted only when their hash and size match; conflicting files fail
    closed.  Only logical input paths are written.  Nonportable references
    remain in the returned mapping, so callers that require a self-contained
    bundle should inspect the third result of :func:`capture` first.
    """

    portable, manifest, _reasons = capture(study, base, policy=policy)
    target_root = _prepare_destination(destination)
    for record in manifest.get("entries", {}).values():
        if record.get("kind") == "inline":
            continue
        logical = record.get("logical_path")
        if not isinstance(logical, str):
            continue
        source = _find_source_for_logical(study, base=Path(base), logical=logical, policy=policy)
        if source is None:
            raise InputCaptureError(f"could not resolve source for exported input {logical}")
        if record.get("kind") == "directory":
            directory_target = target_root / Path(logical)
            _ensure_directory_target(directory_target)
            for member in record.get("files", []):
                member_logical = member.get("logical_path")
                if not isinstance(member_logical, str):
                    continue
                relative = PurePosixPath(member_logical).relative_to(PurePosixPath(logical))
                _copy_verified(source / Path(str(relative)), target_root / Path(member_logical), member)
        else:
            _copy_verified(source, target_root / Path(logical), record)
    return portable


def relocate(
    portable: dict[str, Any],
    base: Path,
    destination_dir: Path,
    *,
    study: Mapping[str, Any] | None = None,
    policy: Any | None = None,
) -> dict[str, Any]:
    """Point logical input locators at the original files from a new output dir.

    This is the no-copy route for an ordinary run that writes
    ``resolved_study.yaml`` next to results.  It returns a deep copy whose
    captured ``inputs/...`` values become relative paths from
    ``destination_dir`` back to the source tree.  The source bytes are not
    touched or copied.  If a locator cannot be resolved from ``base`` it is
    left unchanged so the caller can report the normal missing-input error.
    """

    source_root = _checked_base(base)
    destination = Path(destination_dir).expanduser().resolve()
    result = copy.deepcopy(portable)

    def rewrite(value: Any, location: str) -> Any:
        if isinstance(value, Mapping):
            return {
                key: rewrite_path_value(item, location=f"{location}.{key}", parent=value, key=str(key))
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [rewrite(item, f"{location}[{index}]") for index, item in enumerate(value)]
        return value

    def rewrite_path_value(value: Any, *, location: str, parent: Mapping[str, Any], key: str) -> Any:
        if _is_resource_key(key, location=location, value=value) and not _skip_context(location):
            if isinstance(value, str):
                source = _source_for_locator(value, source_root)
                if source is None and study is not None:
                    source = _find_source_for_logical(study, base=source_root, logical=value, policy=policy)
                if source is not None:
                    return _relative_locator(source, destination)
            if isinstance(value, list):
                return [
                    rewrite_path_value(item, location=f"{location}[{index}]", parent=parent, key=key)
                    for index, item in enumerate(value)
                ]
        return rewrite(value, location)

    return rewrite(result, "study")


def _manifest(records: Iterable[_Record], portable: dict[str, Any]) -> dict[str, Any]:
    ordered = sorted(records, key=lambda record: record.identifier)
    entries = {record.identifier: record.as_manifest() for record in ordered}
    return {
        "schema": INPUT_MANIFEST_SCHEMA,
        "version": 1,
        "portable_root": ".",
        "study_sha256": _digest(portable),
        "entry_count": len(entries),
        "entries": entries,
        "inputs": list(entries.values()),
    }


def _rewrite_study(value: Any, *, context: _Capture, root: Path, location: str) -> Any:
    if isinstance(value, Mapping):
        rewritten: dict[Any, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            role = f"{location}.{key_text}"
            if location.lower() == "study.metadata" and key_text.lower() == "source_config_path":
                continue
            if _is_resource_key(key_text, location=location, value=item) and not _skip_context(location):
                rewritten[key] = _rewrite_candidate(item, context=context, root=root, role=role, mapping=value)
            else:
                child_root = (
                    context.base if location.lower() == "study" and key_text.lower() == "data_sources" else root
                )
                rewritten[key] = _rewrite_study(item, context=context, root=child_root, location=role)
        return rewritten
    if isinstance(value, list):
        return [
            _rewrite_study(item, context=context, root=root, location=f"{location}[{index}]")
            for index, item in enumerate(value)
        ]
    return value


def _rewrite_candidate(
    value: Any,
    *,
    context: _Capture,
    root: Path,
    role: str,
    mapping: Mapping[str, Any],
) -> Any:
    del mapping
    if isinstance(value, (str, Path)):
        record = context.record_for(value, root=root, role=role)
        return record.logical_path if record is not None and record.logical_path is not None else value
    if isinstance(value, list):
        return [
            _rewrite_candidate(item, context=context, root=root, role=f"{role}[{index}]", mapping={})
            for index, item in enumerate(value)
        ]
    if isinstance(value, dict):
        return _rewrite_study(value, context=context, root=root, location=role)
    return value


def _prepare_destination(destination: Path) -> Path:
    target = Path(destination).expanduser()
    if target.exists() and target.is_symlink():
        raise InputCaptureError(f"export destination must not be a symbolic link: {target}")
    target.mkdir(parents=True, exist_ok=True)
    if not target.is_dir():
        raise InputCaptureError(f"export destination is not a directory: {target}")
    target = target.resolve()
    _reject_symlink_components(target, role="export destination")
    return target


def _copy_verified(source: Path, target: Path, expected: Mapping[str, Any]) -> None:
    _reject_symlink_components(source, role="export source")
    if not source.is_file():
        raise InputCaptureError(f"export source is not a regular file: {source}")
    _ensure_target(target)
    expected_hash = str(expected.get("sha256", ""))
    expected_bytes = int(expected.get("bytes", -1))
    if target.exists():
        actual_hash, actual_bytes = sha256_regular_file_nofollow(target, max_bytes=_MAX_FILE_BYTES)
        if actual_hash != expected_hash or actual_bytes != expected_bytes:
            raise FileExistsError(f"export destination contains a conflicting input: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    actual_hash, actual_bytes = sha256_regular_file_nofollow(target, max_bytes=_MAX_FILE_BYTES)
    if actual_hash != expected_hash or actual_bytes != expected_bytes:
        raise InputCaptureError(f"exported input failed hash verification: {target}")


def _ensure_target(target: Path) -> None:
    if target.exists() and target.is_symlink():
        raise InputCaptureError(f"export target must not be a symbolic link: {target}")
    for parent in target.parents:
        if parent == Path(parent.anchor):
            break
        if parent.exists() and parent.is_symlink():
            raise InputCaptureError(f"export target contains a symbolic link: {target}")


def _ensure_directory_target(target: Path) -> None:
    """Create one captured directory without following a destination link."""

    _ensure_target(target)
    if target.exists():
        if not target.is_dir():
            raise InputCaptureError(f"export target is not a directory: {target}")
        return
    target.mkdir(parents=True, exist_ok=True)
    _reject_symlink_components(target, role="export target")


def _find_source_for_logical(
    study: Mapping[str, Any],
    *,
    base: Path,
    logical: str,
    policy: Any | None,
) -> Path | None:
    context = _Capture(base, policy=policy)
    source = copy.deepcopy(dict(study))
    source.pop("receipt", None)
    context.scan_value(source, root=context.path_base, location="study")
    context.finish()
    for record in context.records.values():
        if record.logical_path == logical and record.source is not None:
            return record.source
    return None


def _source_for_locator(locator: str, source_root: Path) -> Path | None:
    if not isinstance(locator, str) or not locator.startswith("inputs/"):
        return None
    relative = PurePosixPath(locator).relative_to(PurePosixPath("inputs"))
    candidates = [source_root / Path(str(relative)), source_root / Path(locator)]
    for candidate in candidates:
        if candidate.exists() and not candidate.is_symlink():
            return candidate.resolve()
    return None


def _relative_locator(source: Path, destination: Path) -> str:
    relative = os.path.relpath(source, destination)
    return PurePosixPath(relative).as_posix()


def _is_path_key(key: str) -> bool:
    lowered = key.strip().lower()
    if lowered in _PATH_KEYS:
        return True
    return lowered.endswith(("_path", "_file", "_filename", "_filepath"))


def _is_resource_key(key: str, *, location: str, value: Any) -> bool:
    """Return whether a field is a file locator rather than a semantic ID."""

    lowered = key.strip().lower()
    if lowered in _NON_FILE_KEYS:
        return False
    # The authored YAML path is provenance about the document, not a study
    # input.  Reopening it would bind the producer's checkout accidentally.
    if lowered == "source_config_path" or ".metadata." in f".{location.lower()}.":
        return False
    if not _is_path_key(lowered):
        return False
    if lowered in _BROAD_PATH_KEYS:
        if isinstance(value, Mapping):
            return True
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return any(_looks_like_file(str(item)) for item in value if isinstance(item, (str, Path)))
        return isinstance(value, (str, Path)) and _looks_like_file(str(value))
    return True


def _is_inline_key(key: str) -> bool:
    return key.strip().lower() in _INLINE_KEYS


def _is_nonportable_key(key: str) -> bool:
    lowered = key.strip().lower()
    return lowered in _NONPORTABLE_KEYS or lowered.endswith(("_callback", "_provider", "_stream"))


def _skip_context(location: str) -> bool:
    parts = {part.lower() for part in location.replace("[", ".").replace("]", "").split(".")}
    return bool(parts & _OUTPUT_KEYS)


def _inline_context(location: str) -> bool:
    parts = {part.lower() for part in location.replace("[", ".").replace("]", "").split(".")}
    return "data_sources" in parts or "datasources" in parts


def _candidate_values(value: Any) -> list[Any]:
    if isinstance(value, (str, Path)):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        return list(value)
    if isinstance(value, Mapping):
        output: list[Any] = []
        for key, item in value.items():
            if _is_resource_key(str(key), location="resource", value=item):
                output.extend(_candidate_values(item))
        return output
    return [value]


def _format_from_mapping(mapping: Mapping[str, Any] | None) -> str | None:
    if not isinstance(mapping, Mapping):
        return None
    value = mapping.get("format")
    return str(value) if isinstance(value, (str, int, float)) else None


def _format_for(path: Path) -> str:
    return _FORMAT_BY_SUFFIX.get(path.suffix.lower(), path.suffix.lower().lstrip(".") or "binary")


def _identifier_for_role(role: str) -> str:
    parts = role.split(".")
    if (
        len(parts) >= 3
        and parts[0].lower() in {"study", "resource"}
        and parts[1].lower() in {"data_sources", "datasources"}
    ):
        return parts[2].split("[")[0]
    if len(parts) >= 2 and parts[0].lower() == "data_sources":
        return parts[1].split("[")[0]
    return parts[-1].split("[")[0] or "input"


def _portable_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")
    return cleaned or "input"


def _safe_logical_path(path: PurePosixPath) -> str:
    parts = [part for part in path.parts if part not in {"", "."}]
    if not parts or parts[0] != "inputs" or any(part == ".." for part in parts):
        raise InputCaptureError(f"unsafe portable input locator: {path}")
    return "/".join(parts)


def _logical_hint(raw: str | Path) -> str | None:
    text = str(raw).replace("\\", "/")
    if text.startswith("inputs/") and not text.startswith("inputs/../"):
        try:
            return _safe_logical_path(PurePosixPath(text))
        except InputCaptureError:
            return None
    return None


def _source_token(source: Path) -> str:
    return hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:12]


def _looks_like_module(text: str) -> bool:
    return bool(_MODULE_RE.fullmatch(text))


def _looks_like_file(text: str) -> bool:
    return "/" in text or "\\" in text or Path(text).suffix != "" or text.startswith((".", "~"))


def _checked_base(base: Path) -> Path:
    root = Path(base).expanduser()
    if not root.exists() or not root.is_dir():
        raise InputCaptureError(f"input base must be an existing directory: {base}")
    root = root.resolve()
    _reject_symlink_components(root, role="input base")
    return root


def _policy_input_base(base: Path, policy: Any | None) -> Path:
    """Match the scenario loader's workspace-root fallback when applicable."""

    if policy is None:
        return base
    config_dir = getattr(policy, "config_dir", None)
    workspace_root = getattr(policy, "workspace_root", None)
    if config_dir is None or workspace_root is None:
        return base
    try:
        config_dir = Path(config_dir).expanduser().resolve()
        workspace_root = Path(workspace_root).expanduser().resolve()
    except (OSError, TypeError, ValueError):
        return base
    if config_dir == base and _is_relative_to(config_dir, workspace_root):
        return workspace_root
    return base


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _reject_symlink_components(path: Path, *, role: str) -> None:
    current = path
    while current != Path(current.anchor):
        if current.is_symlink():
            resolved = current.resolve(strict=False)
            if (
                current.parent == Path(current.anchor)
                and current.name in {"tmp", "var"}
                and resolved.parent == Path("/private")
            ):
                current = current.parent
                continue
            raise InputCaptureError(f"{role} contains a symbolic link: {current}")
        current = current.parent


def _add_role(record: _Record, role: str) -> None:
    if role not in record.roles:
        record.roles.append(role)


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            raise InputCaptureError("non-finite value in inline input")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_plain(item) for item in value]
    raise InputCaptureError(f"unsupported inline input type: {type(value).__name__}")


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()
