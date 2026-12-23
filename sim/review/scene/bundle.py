"""Canonical, content-bound scene evidence. Never follow paths supplied by a manifest."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from jsonschema import Draft202012Validator

from sim.security.input_reads import SecureReadRoot, secure_read_primitives_available
from sim.security.output_writes import (
    current_output_writer,
    secure_write_primitives_available,
    staged_output,
    write_output_bytes,
)

from .codec import _LIMITS, _digest, _encode, decode
from .records import Selection
from .source import snapshot


def _validate(name, value, schema):
    err = next(Draft202012Validator(schema).iter_errors(value), None)
    if err:
        raise ValueError(f"Invalid {name} at {err.json_path}: {err.validator}")


def load_bundle(path: str | Path, *, expected_sha256: str | None = None) -> Selection:
    """Verify the two fixed data files offline. Pin the export digest to detect bundle replacement."""
    path = Path(path).resolve(strict=True)
    if secure_read_primitives_available():
        with SecureReadRoot.open(path, approved_roots=[path]) as reader:
            files = {name: reader.read_bytes(name, max_bytes=limit) for name, limit in _LIMITS.items()}
    else:
        files = {}
        for name, limit in _LIMITS.items():
            member = path / name
            if member.is_symlink() or not member.is_file():
                raise ValueError("Expected regular bundle members")
            with member.open("rb") as stream:
                files[name] = stream.read(limit + 1)
    if expected_sha256 is not None and _digest(files["manifest.json"]) != expected_sha256:
        raise ValueError("Unexpected scene manifest digest")
    return replace(decode(files, _validate), _identity=_digest(files["manifest.json"]))


def export(selection: Selection, destination: str | Path) -> str:
    root = selection._root
    if root is None:
        raise ValueError("Open the original run to create a fresh export")
    path = Path(destination).resolve()
    if path.is_relative_to(root.resolve()):
        raise ValueError("Export outside the completed run")
    if path.exists():
        raise FileExistsError("Choose a new scene directory")
    files = _encode(selection)
    if _digest(files["manifest.json"]) != selection._identity:
        raise ValueError("Selection changed. Select again from the run")
    if decode(files, _validate) != selection:
        raise ValueError("Scene failed round-trip verification")
    with snapshot(root, selection.source) as (w, _):
        if current_output_writer() is not None:
            for name, raw in files.items():
                write_output_bytes(path / name, raw)
        elif secure_write_primitives_available():
            parent = next(p for p in path.parents if p.exists())
            with staged_output(path, approved_roots=[parent]) as tx:
                for name, raw in files.items():
                    tx.staging.write_bytes(name, raw)
                w.assert_source_unchanged()
        else:
            # Trusted local hosts without descriptor staging. Publish the manifest last.
            path.mkdir(parents=True, exist_ok=False)
            for name, raw in files.items():
                w.assert_source_unchanged()
                write_output_bytes(path / name, raw)
    return _digest(files["manifest.json"])
