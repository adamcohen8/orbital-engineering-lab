"""Immutable investigation revisions. Reading and relocating never run a solver."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from sim.analysis.study_lifecycle import (
    _bytes_sha256,
    _canonical_bytes,
    _file_receipt,
    _identifier,
)
from sim.data_io.common import strict_json
from sim.utils.io import read_regular_file_nofollow

RECEIPT = "oel.orbint.investigation_receipt.v1"
MAX_FILE = 256 * 1024 * 1024
MAX_REVISIONS = 512


def _file(directory, name):
    return read_regular_file_nofollow(directory / name, max_bytes=MAX_FILE, min_bytes=1)


def _read_json(raw):
    value = strict_json(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _write(path, data):
    if len(data) > MAX_FILE:
        raise ValueError("Investigation file too large")
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _folder(root, branch):
    if _identifier(branch, "branch", step=True) != branch or re.fullmatch("con|aux|prn|nul|com[1-9]|lpt[1-9]", branch):
        raise ValueError("Invalid branch")
    path = root / branch
    if root.is_symlink() or path.is_symlink():
        raise ValueError("Investigation symlinks are unsupported")
    return path


def _revision(value):
    if type(value) is not int or not 0 <= value < MAX_REVISIONS:
        raise ValueError("Invalid revision")
    return f"{value:06d}"


def _pin(pin):
    if (
        not isinstance(pin, dict)
        or set(pin) != {"branch", "revision", "sha256"}
        or not isinstance(pin["sha256"], str)
        or not re.fullmatch("[0-9a-f]{64}", pin["sha256"])
    ):
        raise ValueError("Require branch, revision and receipt digest")
    _revision(pin["revision"])
    return pin


def _head(folder):
    if not folder.exists():
        return -1
    numbers = sorted(int(p.name) for p in folder.iterdir() if re.fullmatch("[0-9]{6}", p.name))
    if numbers != list(range(len(numbers))):
        raise ValueError("Broken revision sequence")
    return len(numbers) - 1


def locate(root, branch="main", revision=None, expected_sha256=None):
    folder = _folder(Path(root), branch)
    index = _head(folder) if revision is None else revision
    if index == -1:
        raise ValueError("No published investigation")
    raw = _file(folder / _revision(index), "receipt.json")
    pin = dict(branch=branch, revision=index, sha256=_bytes_sha256(raw))
    if expected_sha256 is not None and pin["sha256"] != expected_sha256:
        raise ValueError("Receipt digest mismatch")
    return pin


def _filename(product):
    if product in ("concepts", "trials"):
        return product + ".jsonl"
    if product == "assessment":
        return "assessment.md"
    return product + ".json"


def _encode(key, value):
    if key == "assessment":
        return value.encode("utf-8")
    if key in ("concepts", "trials"):
        return b"".join(_canonical_bytes(r) + b"\n" for r in value)
    return _canonical_bytes(value) + b"\n"


def _decode(key, raw):
    if key == "assessment":
        return raw.decode("utf-8")
    if key in ("concepts", "trials"):
        return [_read_json(line) for line in raw.splitlines()]
    return strict_json(raw.decode("utf-8"))


def _receipt(branch, index, parent, contents, inventory):
    return dict(
        schema=RECEIPT,
        branch=branch,
        revision=index,
        parent=parent,
        files=[_file_receipt(_filename(k), contents[k], _encode(k, contents[k])) for k in sorted(contents)],
        products=inventory,
    )


def _chain(root, pin):
    seen = set()
    while pin is not None:
        _pin(pin)
        branch, index = pin["branch"], pin["revision"]
        folder = _folder(root, branch) / _revision(index)
        if (branch, index) in seen or len(seen) >= MAX_REVISIONS:
            raise ValueError("Cyclic or excessive revision ancestry")
        seen.add((branch, index))
        raw = _file(folder, "receipt.json")
        if _bytes_sha256(raw) != pin["sha256"]:
            raise ValueError("Receipt or parent digest mismatch")
        receipt = _read_json(raw)
        if receipt["schema"] != RECEIPT or receipt["branch"] != branch or receipt["revision"] != index:
            raise ValueError("Receipt location mismatch")
        parent = receipt["parent"]
        if index:
            if parent is None or _pin(parent)["branch"] != branch or parent["revision"] != index - 1:
                raise ValueError("Missing previous revision")
        elif (branch == "main") != (parent is None) or (parent and parent["branch"] == branch):
            raise ValueError("Invalid fork")
        yield folder, receipt, pin
        pin = parent


def load(root, pin):
    """Rebuild the chain in order, including scientific and byte checks for inherited files."""
    from .investigation_contract import PRODUCTS, transition

    state = None
    for depth, (folder, receipt, current) in enumerate(reversed(list(_chain(Path(root), pin))), 1):
        contents = {}
        allowed = {_filename(k): k for k in (*PRODUCTS, "assessment", "investigation")}
        names = [r["path"] for r in receipt["files"]]
        if (
            set(names) - allowed.keys()
            or len(names) != len(set(names))
            or set(p.name for p in folder.iterdir()) != set(names) | {"receipt.json"}
        ):
            raise ValueError("Unexpected revision inventory")
        for r in receipt["files"]:
            key = allowed[r["path"]]
            raw = _file(folder, r["path"])
            if _bytes_sha256(raw) != r["sha256"]:
                raise ValueError(f"File digest mismatch: {key}")
            contents[key] = _decode(key, raw)
        updates = {k: v for k, v in contents.items() if k in PRODUCTS}
        state = transition(state, contents["investigation"], updates)
        if (
            contents.get("assessment") != state["assessment"]
            or _receipt(current["branch"], current["revision"], receipt["parent"], contents, state["inventory"])
            != receipt
        ):
            raise ValueError("Revision semantic mismatch")
        state["pin"] = current
        state["depth"] = depth
    if state is None:
        raise ValueError("Missing revision")
    return state


def publish(root, branch, parent, brief, updates):
    from .investigation_contract import transition

    root = Path(root)
    folder = _folder(root, branch)
    previous = None
    if parent is None:
        if branch != "main":
            raise ValueError("Forks require a parent")
        index = 0
    else:
        previous = load(root, _pin(parent))
        if previous["depth"] >= MAX_REVISIONS:
            raise ValueError("Excessive revision ancestry")
        index = parent["revision"] + 1 if branch == parent["branch"] else 0
        if index == 0 and branch == "main":
            raise ValueError("Cannot fork into main")
    if _head(folder) != index - 1:
        raise ValueError("Stale parent or duplicate completion")
    state = transition(previous, brief, updates)
    if previous:
        updates = {
            key: value for key, value in updates.items() if state["inventory"][key] != previous["inventory"][key]
        }
    contents = dict(updates, investigation=brief, assessment=state["assessment"])
    receipt = _receipt(branch, index, parent, contents, state["inventory"])
    raw = _encode("receipt", receipt)
    pin = dict(branch=branch, revision=index, sha256=_bytes_sha256(raw))
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / _revision(index)
    # A sibling directory rename is the only publication point. A competing
    # writer cannot replace a populated directory. No mutable HEAD is needed.
    with tempfile.TemporaryDirectory(dir=folder, prefix=".pending-") as tmp:
        for key, value in sorted(contents.items()):
            _write(Path(tmp) / _filename(key), _encode(key, value))
        _write(Path(tmp) / "receipt.json", raw)
        if _head(folder) != index - 1:
            raise ValueError("Stale parent or duplicate completion")
        os.rename(tmp, dest)
    return pin


def relocate(root, destination, pin):
    """Export the selected revision and its ancestors, excluding unrelated branches and later data."""
    base = Path(root)
    dest = Path(destination)
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(base.resolve()):
        raise ValueError("Choose a new destination outside this investigation")
    load(base, pin)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".relocate-") as tmp:
        for folder, receipt, current in _chain(base, pin):
            target = Path(tmp) / current["branch"] / _revision(current["revision"])
            target.mkdir(parents=True)
            for name in ["receipt.json", *[r["path"] for r in receipt["files"]]]:
                if Path(name).name != name or name in (".", ".."):
                    raise ValueError("Invalid receipt path")
                _write(target / name, _file(folder, name))
        load(tmp, pin)
        os.rename(tmp, dest)
    return pin
