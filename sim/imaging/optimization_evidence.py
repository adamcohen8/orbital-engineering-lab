"""Immutable fleet score stores and exact review queries for constellation search."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

from sim.imaging.store import _read_only_authorizer
from sim.pro_constellation_optimization.core import _read_json_file, _semantic_sha256
from sim.security.input_reads import sqlite_connection_from_snapshot
from sim.utils.io import read_regular_file_nofollow, sha256_regular_file_nofollow

MAX_DATABASE = 1_000_000_000


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode())
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def receipt(path):
    digest, size = sha256_regular_file_nofollow(path, max_bytes=MAX_DATABASE, min_bytes=1)
    return {"sha256": digest, "bytes": size}


def checked_json(path, expected):
    data = read_regular_file_nofollow(path, min_bytes=1, max_bytes=64 * 1024**2)
    if hashlib.sha256(data).hexdigest() != expected["sha256"] or len(data) != expected["bytes"]:
        raise ValueError(f"Artifact receipt mismatch: {path.name}")
    return json.loads(data)


def write_score(path, score):
    """Publish one indexed geometry/time result atomically after the last cell."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with closing(sqlite3.connect(temporary)) as db, db:
            db.execute(
                "CREATE TABLE cells(id TEXT PRIMARY KEY,latitude_deg REAL,longitude_deg REAL,record TEXT NOT NULL)"
            )
            db.execute("CREATE INDEX by_coordinate ON cells(latitude_deg,longitude_deg)")
            db.execute("CREATE TABLE window_starts(lo REAL,hi REAL,lower REAL,upper REAL,ratio TEXT,PRIMARY KEY(lo,hi))")
            db.executemany(
                "INSERT INTO window_starts VALUES(?,?,?,?,?)",
                (
                    (*row["window_start_end_s"], row["lower_fraction"], row["upper_fraction"], json.dumps(row.get("area_ratio")))
                    for row in score.get("windows", [])
                ),
            )
            db.executemany(
                "INSERT INTO cells VALUES(?,?,?,?)",
                (
                    (
                        str(cell["id"]),
                        cell["latitude_deg"],
                        cell["longitude_deg"],
                        json.dumps(cell, sort_keys=True, allow_nan=False),
                    )
                    for cell in score["cells"]
                ),
            )
        result = receipt(temporary)
        temporary.replace(path)
        return result
    finally:
        temporary.unlink(missing_ok=True)


def get_score(cache, key, evaluate):
    """Keep the threshold-independent score and its database bound to the cache key."""
    cache.mkdir(exist_ok=True, parents=True)
    header = cache / f"{key}.json"
    database = cache / f"{key}.sqlite"
    if header.exists():
        entry = _read_json_file(header, "fleet cache")
        if entry.get("key") != key or entry.get("checksum") != _semantic_sha256(entry.get("record")):
            raise ValueError("Fleet cache identity or checksum mismatch")
        record = entry["record"]
        if receipt(database) != record["database"]:
            raise ValueError("Fleet cache database receipt mismatch")
        return record, database, True
    score = evaluate()
    record = {
        "score": {k: v for k, v in score.items() if k not in ("cells", "windows", "cell_ids")},
        "score_sha256": _semantic_sha256(score),
        "database": write_score(database, score),
    }
    atomic_json(header, {"key": key, "record": record, "checksum": _semantic_sha256(record)})
    return record, database, False


def read_cells(path, expected, grid, *, cell_id=None, latitude_deg=None, longitude_deg=None):
    if (latitude_deg is None) != (longitude_deg is None) or (cell_id is not None and latitude_deg is not None):
        raise ValueError("Select a cell id or a latitude and longitude together")
    with _snapshot(path, expected) as db:
        if cell_id is None and latitude_deg is None:
            return [json.loads(row[0]) for row in db.execute("SELECT record FROM cells ORDER BY id")]
        if cell_id is not None:
            row = db.execute("SELECT record FROM cells WHERE id=?", (str(cell_id),)).fetchone()
        else:
            lat, lon = float(latitude_deg), float(longitude_deg)
            if not math.isfinite(lat) or not math.isfinite(lon) or abs(lat) > 90 or abs(lon) > 180:
                raise ValueError("Coordinates must be finite WGS84 degrees")
            lon = -180.0 if lon == 180 else lon
            row = db.execute("SELECT record FROM cells WHERE latitude_deg=? AND longitude_deg=?", (lat, lon)).fetchone()
            if row is None and grid.get("order") is not None:
                from sim.analysis.healpix import wgs84_points_to_healpix_nested

                index = int(wgs84_points_to_healpix_nested(grid["order"], lat, lon))
                row = db.execute("SELECT record FROM cells WHERE id=?", (str(index),)).fetchone()
        return None if row is None else json.loads(row[0])


@contextmanager
def _snapshot(path, expected):
    data = read_regular_file_nofollow(path, min_bytes=1, max_bytes=MAX_DATABASE)
    if hashlib.sha256(data).hexdigest() != expected["sha256"] or len(data) != expected["bytes"]:
        raise ValueError("Fleet review database receipt mismatch")
    with closing(sqlite_connection_from_snapshot(data)) as db:
        db.execute("PRAGMA query_only=ON")
        db.set_authorizer(_read_only_authorizer)
        yield db


def read_window(path, expected, start_s):
    """Find the exact endpoint or open interval containing a rolling-window start."""
    start = float(start_s)
    if not math.isfinite(start):
        raise ValueError("The requested window start must be finite")
    with _snapshot(path, expected) as db:
        row = db.execute("SELECT lower,upper,ratio FROM window_starts WHERE lo=? AND hi=?", (start, start)).fetchone()
        if row is None:
            row = db.execute(
                "SELECT lower,upper,ratio FROM window_starts WHERE lo<? AND hi>? ORDER BY lo DESC LIMIT 1", (start, start)
            ).fetchone()
    return None if row is None else {"start_s": start, "lower_fraction": row[0], "upper_fraction": row[1], "area_ratio": json.loads(row[2])}
