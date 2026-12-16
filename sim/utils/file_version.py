"""File change tokens for numeric resource caches on coarse timestamp clocks."""

from __future__ import annotations

import hashlib
import os
import stat
import time
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from threading import RLock

_stat = os.stat
_digests: OrderedDict[tuple, str] = OrderedDict()
_lock = RLock()


def file_version(path: str | os.PathLike[str]) -> tuple:
    """Disambiguate writes within a filesystem timestamp tick using content.

    Linux can give two same-size writes identical mtime and ctime values.
    Hash recently changed files rather than assuming nanosecond fields imply
    nanosecond resolution. Once a timestamp has settled, a later ordinary
    write changes metadata, retaining the cheap steady-state cache lookup.
    Future timestamps remain ambiguous and are hashed as well.
    """
    metadata = _stat(path)
    if not stat.S_ISREG(metadata.st_mode):
        raise OSError("Numeric resource must be a regular file.")
    # Inode numbers are unique only within a device. Use the identity from
    # stat (which follows symlinks) and resolve paths only on filesystems
    # that do not supply an inode number.
    identity = metadata.st_ino or os.path.realpath(path)
    key = (metadata.st_dev, identity, metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns)
    settled = time.time_ns() - max(metadata.st_mtime_ns, metadata.st_ctime_ns) > 2_000_000_000
    if settled:
        with _lock:
            digest = _digests.get(key)
    else:
        digest = None
    # A digest may have been evicted from the bounded recent-write cache while
    # the file itself remains unchanged. Rehashing that one settled miss keeps
    # the version stable across cache churn instead of turning it into a
    # different ``... + None`` version and falsely reporting resource drift.
    if not settled or digest is None:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OSError("Numeric resource must be a regular file.")
            hasher = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
            digest = hasher.hexdigest()
        with _lock:
            _digests[key] = digest
            _digests.move_to_end(key)
            while len(_digests) > 256:
                _digests.popitem(last=False)
    return (*key, digest)


@lru_cache(maxsize=64)
def version_sha256(path: str, version: tuple) -> str:
    """Hash each settled file version once. Recent writes already carry a digest."""
    if version[-1] is not None:
        return version[-1]
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if file_version(path) != version:
        raise RuntimeError(f"Numeric resource changed while hashing: {path}")
    return digest.hexdigest()


_stage_versions = ContextVar("onp_stage_versions", default=None)


@contextmanager
def stage_versions(versions):
    """Scope only opt-in numerical table readers to a synchronous ONP call."""
    token = _stage_versions.set(versions)
    try:
        yield
    finally:
        _stage_versions.reset(token)


def stage_file_version(path: str) -> tuple:
    """Use the caller's guarded version, lazily binding optional tables."""
    versions = _stage_versions.get()
    if versions is None or not os.path.isabs(path):
        return file_version(path)
    if path not in versions:
        versions[path] = file_version(path)
    return versions[path]


def check_loaded_version(path, version):
    """Never populate a shared parse cache across a concurrent file change."""
    if version and file_version(path) != version:
        raise RuntimeError(f"Numeric resource changed while loading: {path}")
