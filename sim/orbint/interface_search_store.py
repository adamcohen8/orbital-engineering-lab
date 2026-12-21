"""Single-writer local search checkpoints. Readers only see committed generations."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from sim.data_io.common import json_bytes
from sim.data_io.contracts import MAX_BYTES

from .comparison_contract import digest
from .delivery import _open, _seal, read_document

STATE = "oel.orbint.search_state.v1"


def location(root, handle):
    folder = Path(root)
    if folder.is_symlink():
        raise ValueError("Supply an owned local search directory")
    return folder / (digest(handle) + ".json")


@contextmanager
def writer(path):
    """Use OS process locks so a dead writer never leaves a live lease."""
    path.parent.mkdir(exist_ok=True, parents=True)
    lock = path.with_suffix(".lock")
    if lock.is_symlink():
        raise ValueError("Refuse a linked lock")
    with lock.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def load(path):
    if path.is_symlink():
        raise ValueError("Refuse a linked search")
    packet = read_document(path)
    data = _open(packet, STATE, None)
    if data["plan"]["sha256"] != path.stem or _seal(data["plan"]["data"]) != data["plan"]:
        raise ValueError("Wrong search identity")
    return data


def commit(path, data):
    raw = json_bytes(_seal(data))
    if len(raw) > MAX_BYTES:
        raise ValueError("Checkpoint exceeds the local document limit")
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
