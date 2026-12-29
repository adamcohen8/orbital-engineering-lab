"""Pinned, portable SatNOGS Optical station nights. No orbit estimation."""
from __future__ import annotations

import re
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from sim.security.sealed_mode import sealed_mode_enabled

from .contracts import AcquisitionError, canonical, digest, epoch, stamp, strict_json, utcnow
from .files import publish, publish_json, read_snapshot
from .providers import OPTICAL_HOST

BASE = f"https://{OPTICAL_HOST}/products/"
INDEX_LIMIT = 4 * 1024**2
MANIFEST_LIMIT = 8 * 1024**2
SESSION_LIMIT = 128 * 1024**2
SCOPE = "public-satnogs-optical"
# The index can span many dates. Keep the session as data so each night
# does not require compiling a separate regular expression.
_SHA256 = re.compile(r"[a-f0-9]{64}")
_MANIFEST = re.compile(
    r"products/session_date=(?P<session>[0-9]{4}-[0-9]{2}-[0-9]{2})/"
    r"generations/(?P<generation>[a-f0-9]{64})/manifest\.json"
)


def require(condition, message, code="OPTICAL_SCHEMA"):
    if not condition:
        raise AcquisitionError(code, message)


def _reader_available():
    try:
        return 21 <= int(version("pyarrow").split(".")[0]) < 27
    except (PackageNotFoundError, ValueError):
        return False


def _hash(value):
    require(isinstance(value, str) and _SHA256.fullmatch(value), "Expected a SHA-256 pin.")
    return value


def _entry(row):
    session = row["session"]
    require(date.fromisoformat(session).isoformat() == session, "Expected YYYY-MM-DD.")
    match = _MANIFEST.fullmatch(row["manifest"])
    require(match and match["session"] == session and row["url"] == BASE + row["manifest"][9:],
            "Unexpected generation URL.")
    require(type(row["bytes"]) is int and row["bytes"] > 0, "Invalid archive size.")
    return dict(session=session, generation=match["generation"], manifest_sha256=_hash(row["manifest_sha256"]),
                published_at=stamp(epoch(row["published_at"])), bytes=row["bytes"],
                correlation_run_id=row["correlation_run_id"], url=row["url"])


def _products(manifest, plan, manifest_bytes):
    require((manifest["date"], manifest["generation_id"], manifest["correlation_run_id"]) ==
            (plan["session"], plan["generation"], plan["correlation_run_id"]), "Generation mismatch.")
    epoch(manifest["generated_at"])
    stations = manifest["stations"]
    require(isinstance(stations, list) and len(set(stations)) == len(stations) <= 16
            and all(type(n) is int and n > 0 for n in stations), "Unsupported station list.")
    expected = {"measurements.parquet": "parquet-session", "tracks.parquet": "parquet-tracks"}
    for n in stations:
        expected[f"stations/station-{n}.json"] = "characterisation-station"
        for ext in ("iod", "tdm"):
            expected[f"{ext}/station-{n}-{plan['session']}.{ext}"] = f"{ext}-station-night"
    products = {}
    prefix = f"session_date={plan['session']}/generations/{plan['generation']}/"
    for item in manifest["products"]:
        path = item["path"]
        rel = path.removeprefix(prefix)
        require(path.startswith(prefix) and rel in expected and expected.pop(rel) == item["kind"],
                "Unexpected, duplicate or unsupported station product.")
        require(type(item["bytes"]) is int and item["bytes"] >= 0, "Invalid product size.")
        products[rel.split("/")[-1]] = (BASE + path, _hash(item["sha256"]), item["bytes"])
    require(not expected, "Incomplete station-night profile.")
    require(manifest_bytes + sum(x[2] for x in products.values()) == plan["bytes"], "Archive bytes disagree.")
    return products


class OpticalArchive:
    """One immutable inventory snapshot and one generation per directory."""

    def __init__(self, service, directory, *, offline=True):
        self.service = service
        self.root = Path(directory).expanduser().absolute()
        self.offline = offline
        self.sources = {}

    def _read(self, name, url, limit, sha=None, size=None, *, fetch=False):
        path = self.root / name
        cached = path.exists()
        received = None
        if cached:
            raw = read_snapshot(path, limit)
        else:
            if not fetch or self.offline or sealed_mode_enabled():
                raise AcquisitionError("OFFLINE_MISS", f"Missing pinned input {name}.")
            transport = self.service._transport("satnogs-optical", SCOPE, max_requests=3)
            try:
                response = transport.request(url, max_bytes=limit, product="optical")
                require(response.url == url, "Optical products must not redirect.", "REDIRECT_BLOCKED")
                raw = response.body
                received = stamp(utcnow())
            finally:
                transport.clear()
        actual = digest(raw)
        require(len(raw) <= limit and (size is None or size == len(raw)) and (sha is None or actual == sha),
                f"Size or SHA-256 mismatch for {name}.", "INTEGRITY_ERROR")
        receipt = path.with_name(name + ".receipt.json")
        if not cached:
            if name == "index.json":
                self._parse_index(raw)
            publish(path, raw)
            publish_json(receipt, dict(received_at=received, sha256=actual, url=url))
        elif receipt.exists():
            saved = strict_json(read_snapshot(receipt, 4096))
            require((saved["sha256"], saved["url"]) == (actual, url), "Receipt mismatch.", "INTEGRITY_ERROR")
            received = stamp(epoch(saved["received_at"]))
        self.sources[name] = dict(url=url, bytes=len(raw), sha256=actual, received_at=received)
        return raw

    def inventory(self, *, offset=0, limit=25, fetch=False):
        require(type(offset) is int and offset >= 0 and type(limit) is int and 1 <= limit <= 100,
                "Choose offset >= 0 and limit 1..100.", "INVALID_REQUEST")
        raw = self._read("index.json", BASE + "index.json", INDEX_LIMIT, fetch=fetch)
        index, licence, self.entries = self._parse_index(raw)
        return dict(index_sha256=digest(raw), generated_at=stamp(epoch(index["generated_at"])),
                    licence=licence, count=len(self.entries), sessions=self.entries[offset:offset + limit],
                    next_offset=offset + limit if offset + limit < len(self.entries) else None)

    @staticmethod
    def _parse_index(raw):
        index = strict_json(raw)
        epoch(index["generated_at"])
        require(isinstance(index["sessions"], list) and index["count"] == len(index["sessions"])
                and not index.get("next"), "Incomplete or paginated upstream index.")
        licence = index["licence"]
        require(licence["spdx"] == "CC-BY-SA-4.0" and licence["credit"], "Unknown optical licence.")
        return index, licence, [_entry(row) for row in index["sessions"]]

    def plan(self, session, pin=None, *, max_bytes=SESSION_LIMIT):
        self.sources.clear()
        inventory = self.inventory()
        matches = [e for e in self.entries if e["session"] == session and
                   (pin is None or _hash(pin) == e["manifest_sha256"])]
        require(len(matches) == 1, "Select one indexed session and generation.", "SESSION_UNAVAILABLE")
        require(type(max_bytes) is int and matches[0]["bytes"] <= max_bytes <= SESSION_LIMIT,
                "Session exceeds the requested or supported size.", "SIZE_LIMIT")
        return dict(**matches[0], index_sha256=inventory["index_sha256"], licence=inventory["licence"],
                    reader_available=_reader_available(), reader_profile="io",
                    first_known_available_at=None, as_issued_eligible=False)

    def load(self, session, pin, *, fetch=False, max_bytes=SESSION_LIMIT):
        plan = self.plan(session, _hash(pin), max_bytes=max_bytes)
        raw = self._read("manifest.json", plan["url"], min(plan["bytes"], MANIFEST_LIMIT), pin, fetch=fetch)
        manifest = strict_json(raw)
        products = _products(manifest, plan, len(raw))
        files = {name: self._read(name, url, size, sha, size, fetch=fetch)
                 for name, (url, sha, size) in products.items()}
        receipt = dict(plan, schema="oel.optical-archive.v1", sources=dict(self.sources),
                       generated_at=manifest["generated_at"], correlation_version=manifest["correlation_version"],
                       stations=manifest["stations"], binding_sha256=digest(canonical(
                           {name: source["sha256"] for name, source in self.sources.items()})))
        return receipt, manifest, files

    def acquire(self, session, pin, *, max_bytes=SESSION_LIMIT):
        with self.service.store.operation(SCOPE):
            return self.load(session, pin, fetch=True, max_bytes=max_bytes)[0]

    def inspect(self, session, pin, **selection):
        from .optical_rows import inspect_session
        return inspect_session(*self.load(session, pin), **selection)
