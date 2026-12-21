"""Local offline station handoffs. Public summaries never include site or file contents."""

from __future__ import annotations

import re
from pathlib import Path

from .contracts import AcquisitionError, canonical, digest, epoch, strict_json
from .files import read_snapshot

SCHEMA = "oel.station_contribution.v1"
ROLES = {"observations", "raw", "calibration", "clock", "instrument", "site", "reduction"}


def _check(value, reason):
    if not value:
        raise AcquisitionError(reason, "Station contribution requires review")


def _parse(root):
    if root.is_symlink():
        raise AcquisitionError("UNSAFE_PATH", "Station root must be a regular directory")
    raw = read_snapshot(root / "manifest.json", 256 * 1024)
    m = strict_json(raw)
    _check(m["schema"] == SCHEMA and m["sensor"] in ("radio", "optical"), "PROFILE")
    _check(
        m["disclosure"] in ("local_only", "share_with_permission")
        and all(isinstance(m[k], str) and m[k].strip() for k in ("rights", "credit", "station_id", "configuration")),
        "DISCLOSURE",
    )
    _check(set(m["files"]) == ROLES, "MISSING_ROLE")
    files, seen, size = {}, set(), 0
    for role, entry in m["files"].items():
        name = entry["name"]
        _check(
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}", name)
            and name.lower() not in seen
            and name.lower() != "manifest.json",
            "UNSAFE_PATH",
        )
        seen.add(name.lower())
        data = read_snapshot(root / name, min(64 * 1024**2, 128 * 1024**2 - size))
        _check(data and digest(data) == entry["sha256"], "HASH_MISMATCH")
        size += len(data)
        files[role] = data if role == "raw" else strict_json(data)
    first, last = epoch(m["start"]), epoch(m["stop"])
    _check(first <= last, "TIME_RANGE")
    site, clock, cal, instrument = (files[k] for k in ("site", "clock", "calibration", "instrument"))
    _check(
        site["station_id"] == m["station_id"]
        and site["moved"] is False
        and -90 <= site["lat_deg"] <= 90
        and -180 <= site["lon_deg"] <= 180
        and -500 <= site["height_m"] <= 10000
        and 0 < site["sigma_m"] < 1e5,
        "SITE",
    )
    _check(
        clock["locked"] is True
        and clock["source"]
        and 0 < clock["sigma_ms"] < 1e5
        and epoch(clock["first"]) <= first <= last <= epoch(clock["last"]),
        "CLOCK",
    )
    _check(
        cal["configuration"] == instrument["configuration"] == m["configuration"]
        and cal["site_sha256"] == m["files"]["site"]["sha256"]
        and epoch(cal["valid_from"]) <= first <= last <= epoch(cal["valid_to"]),
        "CALIBRATION",
    )
    if m["sensor"] == "optical":
        _check(
            0 < instrument["fov_deg"] <= 360
            and cal["plate_verified"] is True
            and 0 < cal["rms_arcsec"] <= cal["max_rms_arcsec"],
            "PLATE",
        )
    else:
        _check(instrument["antenna"] and cal["oscillator"] and cal["carrier_hz"] > 0, "RECEIVER")
    chain = files["reduction"]
    _check(
        chain["version"] and chain["inputs"] == {k: m["files"][k]["sha256"] for k in ROLES - {"reduction"}},
        "REDUCTION_CHAIN",
    )
    rows = files["observations"]
    _check(isinstance(rows, list) and 0 < len(rows) <= 100000, "ROW_COUNT")
    ids = set()
    for row in rows:
        _check(
            row["station_id"] == m["station_id"]
            and row["configuration"] == m["configuration"]
            and row["id"]
            and row["id"] not in ids
            and row["identity_version"] == m["identity_version"]
            and first <= epoch(row["utc"]) <= last,
            "ROW_IDENTITY",
        )
        if m["sensor"] == "optical":
            _check(0 <= row["ra_deg"] < 360 and -90 <= row["dec_deg"] <= 90 and row["frame"], "ANGLES")
        else:
            _check(row["kind"] in ("frequency", "integrated_doppler") and abs(row["hz"]) < 1e15, "RADIO_OBSERVABLE")
        ids.add(row["id"])
    return m, rows, digest(raw)


def inspect_contributions(directories):
    """One decision per input. Scope row IDs to contributors, never to epoch alone."""
    if not 1 <= len(directories) <= 64:
        raise ValueError("Select 1..64 contribution directories")
    accepted, sources, decisions = set(), set(), []
    for directory in directories:
        try:
            m, rows, pin = _parse(Path(directory).absolute())
            source = m["files"]["raw"]["sha256"]
            keys = {(m["station_id"], r["id"]) for r in rows}
            _check(source not in sources and not keys.intersection(accepted), "DUPLICATE_OR_REVISION")
            accepted.update(keys)
            sources.add(source)
            decisions.append(
                dict(
                    status="accepted_for_review",
                    manifest_sha256=pin,
                    count=len(rows),
                    sensor=m["sensor"],
                    fit_authorized=False,
                    disclosure=m["disclosure"],
                )
            )
        except (ValueError, TypeError, KeyError, AttributeError, OSError, OverflowError) as exc:
            decisions.append(dict(status="quarantined", reason=getattr(exc, "code", "INVALID_PROFILE"), count=0))
    return dict(
        schema=SCHEMA,
        decisions=decisions,
        count=len(accepted),
        binding_sha256=digest(canonical(decisions)),
        network_used=False,
    )


def load_contribution(directory, *, expected_sha256):
    """Authorized local replay, separate from the redacted inspection endpoint."""
    m, rows, pin = _parse(Path(directory).absolute())
    _check(pin == expected_sha256, "CHANGED_MANIFEST")
    return dict(
        rows=rows,
        rights=m["rights"],
        credit=m["credit"],
        sensor=m["sensor"],
        manifest_sha256=pin,
        disclosure=m["disclosure"],
        fit_authorized=False,
    )
