"""Sealed local index for authorized scalar histories. Never open a live review database here."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from sim.review.od import _label, _number
from sim.review.visual_transforms import identifier, shape

KEY = ("family", "variant", "run", "sample")
BASE = (*KEY, "status", "time_s", "available_s", "weight", "event")
ORDER = ", ".join(KEY)
STATUSES = ("ok", "failed", "invalid", "deferred", "rejected")
SCHEMA = "oel.ensemble.index.v1"


def _text(s):
    _label(s)
    if len(s) > 96:
        raise ValueError("Use labels of at most 96 characters")
    return s


def _scalar(v):
    _number(v)
    if abs(v) > 1e100 or (type(v) is int and abs(v) > 2**53 - 1):
        raise ValueError("Use bounded binary64 values and exact integer identifiers as strings")
    return v


def validate(meta):
    shape(meta, "units provenance")
    _text(meta["provenance"])
    units = meta["units"]
    if not isinstance(units, dict) or len(units) > 32:
        raise ValueError("Declare up to 32 scalar fields with units")
    seen = set(BASE)
    for k, u in units.items():
        if identifier(k).lower() in seen or any(c in _text(u) for c in "$<>\\") or len(u) > 32:
            raise ValueError("Use distinct scalar names and short plain units")
        if k in ("simulation_time", "horizon_s") and u != "s":
            raise ValueError("Use seconds for time fields")
        seen.add(k.lower())


def _values(row, units, fields):
    if not isinstance(row, dict) or row.keys() != fields or row["status"] not in STATUSES:
        raise ValueError(f"Supply exactly {list(BASE) + list(units)} with status in {STATUSES}")
    for key in KEY:
        _text(row[key])
    if row["event"] is not None:
        _text(row["event"])
    for k in ("time_s", "available_s", "weight"):
        _scalar(row[k])
    if row["weight"] < 0:
        raise ValueError("Weight must be nonnegative")
    for k in units:
        if row[k] is not None:
            _scalar(row[k])
    return tuple(row[k] for k in (*BASE, *units))


def file_digest(path, cancel=None):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(1024 * 1024):
            check(cancel)
            h.update(data)
    return h.hexdigest()


def check(cancel):
    if cancel and cancel():
        raise InterruptedError("Cancelled ensemble operation")


def build(path, meta, rows, *, chunk=4096, cancel=None):
    """Validate and stream rows into a new immutable local artifact. No replace on publication."""
    validate(meta)
    if type(chunk) is not int or not 1 <= chunk <= 16384:
        raise ValueError("Use 1 to 16384 rows per chunk")
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise ValueError("Use a new evidence path")
    path.parent.mkdir(parents=True, exist_ok=True)
    units = meta["units"]
    fields = set(BASE) | set(units)
    columns = "".join(f', "{k}" real' for k in units)
    insert = "INSERT INTO evidence VALUES (" + ",".join("?" for _ in fields) + ")"
    with TemporaryDirectory(dir=path.parent, prefix=".ensemble-") as staging:
        temp = Path(staging) / "index"
        db = sqlite3.connect(temp)
        try:
            db.execute("PRAGMA cache_size=-16384")
            db.execute(f"""CREATE TABLE evidence (
                family TEXT, variant TEXT, run TEXT, sample TEXT, status TEXT,
                time_s REAL, available_s REAL, weight REAL, event TEXT {columns},
                PRIMARY KEY ({ORDER})) WITHOUT ROWID""")
            pending = []
            total = 0
            for row in rows:
                pending.append(_values(row, units, fields))
                total += 1
                if len(pending) == chunk:
                    check(cancel)
                    db.executemany(insert, pending)
                    pending.clear()
            if not total:
                raise ValueError("Empty ensemble")
            db.executemany(insert, pending)
            db.execute("CREATE TABLE description (payload TEXT)")
            db.execute("INSERT INTO description VALUES (?)", (json.dumps(dict(schema=SCHEMA, meta=meta, rows=total)),))
            db.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError("Duplicate family / variant / run / sample identity") from exc
        finally:
            db.close()
        digest = file_digest(temp, cancel)
        os.link(temp, path)
    return dict(sha256=digest, rows=total, bytes=path.stat().st_size)


@contextmanager
def source(path, expected_sha256, *, workers=1, cancel=None):
    """Require the digest retained at build time. Index files are local trusted inputs."""
    path = Path(path).resolve()
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("Use 1 to 4 SQLite sort workers")
    before = path.stat()
    if file_digest(path, cancel) != expected_sha256:
        raise ValueError("Changed ensemble index. Rebuild from authorized evidence")
    db = sqlite3.connect(path.as_uri() + "?immutable=1&mode=ro", uri=True)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA cache_size=-16384")
        db.execute("PRAGMA temp_store=FILE")
        db.execute(f"PRAGMA threads={workers - 1}")
        if cancel:
            db.set_progress_handler(lambda: int(bool(cancel())), 10000)
        info = json.loads(db.execute("SELECT payload FROM description").fetchone()[0])
        if info["schema"] != SCHEMA:
            raise ValueError("Unknown ensemble index")
        validate(info["meta"])
        yield db, info
        check(cancel)
        after = path.stat()
        if (
            not os.path.samestat(before, after)
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_size != after.st_size
        ):
            raise ValueError("Index changed during inspection")
    except sqlite3.OperationalError as e:
        if getattr(e, "sqlite_errorcode", None) == 9 or str(e) == "interrupted":
            raise InterruptedError("Cancelled ensemble operation") from e
        raise
    finally:
        db.close()


def predicate(where=None, through=None):
    if where is None:
        where = {}
    if not isinstance(where, dict) or not where.keys() <= set(KEY) | {"event", "status"}:
        raise ValueError("Use exact identity, event or status filters")
    params = [_text(v) for v in where.values()]
    terms = [f"{k}=?" for k in where]
    if through is not None:
        terms.append("available_s<=?")
        params.append(_scalar(through))
    return " AND ".join(terms) or "1", params


def inventory(db, *, where=None, through=None, level=None, offset=0, limit=50):
    """Page the hierarchy. Status counts always use observation rows as denominator."""
    condition, args = predicate(where, through)
    if type(limit) is not int or not 1 <= limit <= 250 or type(offset) is not int or offset < 0:
        raise ValueError("Use a nonnegative offset and 1 to 250 groups")
    if level is not None and level not in KEY:
        raise ValueError(f"Choose a level in {KEY}")
    keys = KEY[: KEY.index(level) + 1] if level else ()
    names = ", ".join(keys)
    projection = f"{names}, " if keys else ""
    if keys == KEY:
        # Each primary key is a singleton group. Skip aggregation over all preceding pages.
        order = f" ORDER BY {names}"
        counts = "1, " + ",".join(f"status IS '{s}'" for s in STATUSES)
    else:
        order = f" GROUP BY {names} ORDER BY {names}" if keys else ""
        counts = "COUNT(*), " + ",".join(f"COUNT(CASE WHEN status='{s}' THEN 1 END)" for s in STATUSES)
    sql = f"SELECT {projection}{counts} FROM evidence WHERE {condition}{order} LIMIT ? OFFSET ?"
    rows = [dict(zip((*keys, "rows", *STATUSES), r)) for r in db.execute(sql, (*args, limit + 1, offset))]
    return dict(groups=rows[:limit], next_offset=offset + limit if len(rows) > limit else None)


def _page(db, scope, args, *, offset=0, limit=50):
    """Page original measurements in stable run and acquisition order."""
    if type(limit) is not int or not 1 <= limit <= 250 or type(offset) is not int or offset < 0:
        raise ValueError("Use a nonnegative offset and 1 to 250 rows")
    cursor = db.execute(
        f"SELECT * FROM evidence WHERE {scope} ORDER BY family,variant,run,time_s,sample LIMIT ? OFFSET ?",
        (*args, limit + 1, offset),
    )
    keys = [d[0] for d in cursor.description]
    rows = [dict(zip(keys, r)) for r in cursor]
    return dict(offset=offset, next_offset=offset + limit if len(rows) > limit else None, rows=rows[:limit])
