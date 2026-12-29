"""Versioned, cutoff-safe catalog estimates. Never interpret GP rows as measurements."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np

from sim.data_io.catalog import FIELDS, decode_catalog_deliveries, from_gp_fields
from sim.data_io.common import decode_text, digest, read_bytes
from sim.data_io.time import parse_time
from sim.dynamics.orbit.ogp import ogp_propagate_teme_batch_rust
from sim.dynamics.orbit.sgp4 import sgp4_orbital_period_min
from sim.estimation.augmented_dynamics import canonical_digest

from .delivery import _open, _seal, read_document
from .intake import seconds
from .reconstruction import _manifest, _visible
from .sources import CATALOG, _identity

HISTORY = "oel.orbint.catalog_history.v1"
BATCH = "oel.orbint.catalog_batch.v1"
CLOCKS = ("publication", "collection", "receipt")
DYNAMICS = (
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "BSTAR",
    "MEAN_MOTION_DOT",
    "MEAN_MOTION_DDOT",
)
METRICS = ("mean_height_m", "eccentricity", "inclination_deg")


def _epoch(fields, tle_epoch):
    # A TLE day tick is exactly 864 microseconds. Avoid a lossy Julian-date
    # round trip before joining records from different encodings.
    if tle_epoch is not None:
        year = int(tle_epoch[:2])
        start = datetime(year + (1900 if year >= 57 else 2000), 1, 1)
        ticks = int((Decimal(tle_epoch[2:]) - 1) * 86400000000)
        return (start + timedelta(microseconds=ticks)).isoformat(timespec="microseconds") + "Z"
    return fields["EPOCH"]


def _clock(spec, clocks, kind, cutoff_s):
    values = dict(clocks.get(spec["id"], {}))
    if set(values) - set(CLOCKS) - {"precision_s"}:
        raise ValueError("Unknown catalog clock")
    if "precision_s" in values:
        seconds(values["precision_s"], positive=True)
    if values.setdefault(kind, spec["available_s"]) != spec["available_s"]:
        raise ValueError("Selected clock must match available_s")
    known = [seconds(values[k]) for k in CLOCKS if values.get(k) is not None and seconds(values[k]) <= cutoff_s]
    if sorted(known) != known:
        raise ValueError("Catalog clocks out of order")
    return values


def catalog_batch(source, *, cutoff_s, clock="collection", clocks=None):
    """Decode a bounded source manifest. Store this packet for resumable merges."""
    seconds(cutoff_s)
    if clock not in CLOCKS:
        raise ValueError("Choose publication, collection or receipt")
    path = Path(source)
    doc = read_document(path)
    specs, anchor = _manifest(doc, visible_at=cutoff_s)
    deliveries = {}
    rows = []
    remaining = 128 * 1024 * 1024
    for name, spec in _visible(specs, cutoff_s):
        fmt = spec["format"]
        if fmt not in CATALOG:
            raise ValueError("Only catalog sources are accepted")
        p = path.parent / spec["file"]
        if p.is_symlink() or not p.is_file():
            raise ValueError("Expected a regular catalog file")
        remaining -= p.stat().st_size
        if remaining < 0:
            raise ValueError("Catalog batch exceeds byte limit")
        raw = read_bytes(p)
        if digest(raw) != spec["sha256"]:
            raise ValueError("Source digest changed")
        text = decode_text(raw)
        records = decode_catalog_deliveries(
            text, format=fmt, provider_profile="celestrak-gp" if fmt.startswith("gp-") else None
        )
        tle_lines = []
        if fmt == "tle":
            lines = [s.rstrip() for s in text.splitlines() if s.strip()]
            for i, line in enumerate(lines):
                if line.startswith("1 "):
                    tle_lines.extend((line, lines[i + 1]))
            if len(tle_lines) != 2 * len(records):
                raise ValueError("Ambiguous TLE pair boundaries")
        tle_epochs = [s[18:32] for s in tle_lines[::2]]
        visible_at = max(specs[k]["available_s"] for k in [name, *spec["ancestors"]])
        times = _clock(spec, clocks or {}, clock, cutoff_s)
        deliveries[name] = dict(
            **{
                k: spec[k]
                for k in (
                    "format",
                    "instrument",
                    "group",
                    "parents",
                    "sha256",
                    "native_id",
                    "role",
                    "errors",
                    "corrections",
                )
            },
            identity_basis=spec.get("identity_basis"),
            clock_precision_s=times.get("precision_s"),
            clocks={k: v for k, v in times.items() if v is not None and (k == "precision_s" or v <= cutoff_s)},
            available_s=spec["available_s"],
            support_s=visible_at,
        )
        for index, record in enumerate(records):
            f = record.fields
            _identity(spec, record.object_id, f["REF_FRAME"])
            stamp = _epoch(f, tle_epochs[index] if tle_epochs else None)
            # Match the interchange contract's microsecond precision even when
            # subtracting two large absolute TAI offsets at a cutoff boundary.
            elapsed = round(parse_time(stamp).tai_seconds - anchor.tai_seconds, 6)
            if elapsed > spec["available_s"] or (
                "CREATION_DATE" in f
                and round(parse_time(f["CREATION_DATE"]).tai_seconds - anchor.tai_seconds, 6) > spec["available_s"]
            ):
                raise ValueError("Catalog epoch or creation postdates availability")
            # Preserve the raw epoch string and the digest of its original bytes.
            params = {k: float(getattr(record.elements, FIELDS[k])) or 0.0 for k in DYNAMICS}
            rows.append(
                dict(
                    source=name,
                    row=index,
                    time_s=elapsed,
                    epoch=stamp,
                    text_pair_sha256=canonical_digest(tle_lines[2 * index : 2 * index + 2]) if tle_epochs else None,
                    native_epoch=tle_epochs[index] if tle_epochs else stamp,
                    parameters=params,
                )
            )
    return _seal(
        dict(
            schema=BATCH,
            object_id=doc["object_id"],
            epoch_utc=doc["epoch_utc"],
            cutoff_s=cutoff_s,
            clock=clock,
            deliveries=deliveries,
            rows=rows,
        )
    )


def elements(version):
    """Rehydrate the validated GP parameters in the sole supported convention."""
    return from_gp_fields(dict(**version["parameters"], EPOCH=version["epoch"], OBJECT_NAME="catalog")).elements


def _metrics(version):
    el = elements(version)
    half = sgp4_orbital_period_min(el) / 2
    result = ogp_propagate_teme_batch_rust([el], np.linspace(-half, half, 361))
    if not result.success.all():
        raise ValueError("Catalog revolution outside propagation domain")
    radius = np.linalg.norm(result.position_teme_km[0], axis=1)
    mean = (np.trapezoid(radius, dx=1 / 360) - 6378.135) * 1000
    return dict(
        position_teme_km=result.position_teme_km[0, 180].tolist(),
        mean_height_m=float(mean),
        eccentricity=el.eccentricity,
        inclination_deg=el.inclination_deg,
    )


def _version(items, deliveries):
    items.sort(key=lambda v: (deliveries[v["source"]]["support_s"], v["source"], v["row"]))
    first = items[0]
    version = dict(
        epoch=first["epoch"],
        parameters=first["parameters"],
        support_s=deliveries[first["source"]]["support_s"],
        first_available_s=min(deliveries[r["source"]]["available_s"] for r in items),
        references=[
            dict(
                source=r["source"], row=r["row"], native_epoch=r["native_epoch"], text_pair_sha256=r["text_pair_sha256"]
            )
            for r in items
        ],
    )
    version["metrics"] = _metrics(version)
    return version


def merge_catalog(batches, *, tolerances=None):
    """Merge sealed batches of one object and vintage. Input order has no meaning."""
    tolerances = {} if tolerances is None else dict(tolerances)
    if set(tolerances) - set(METRICS) - {"position_km"} or any(seconds(x) < 0 for x in tolerances.values()):
        raise ValueError("Expected nonnegative per-quantity tolerances")
    common = None
    sources = {}
    epochs = defaultdict(lambda: defaultdict(list))
    total = 0
    for packet in batches:
        data = _open(packet, BATCH, None)
        head = {k: data[k] for k in ("object_id", "epoch_utc", "cutoff_s", "clock")}
        if common is not None and head != common:
            raise ValueError("Mismatched object, epoch or vintage")
        common = head
        if sources.keys() & data["deliveries"].keys():
            raise ValueError("Delivery IDs must be unique across batches")
        sources.update(data["deliveries"])
        total += len(data["rows"])
        if total > 250000:
            raise ValueError("Catalog history exceeds row limit")
        for row in data["rows"]:
            epochs[row["time_s"]][canonical_digest(row["parameters"])].append(row)
    if common is None:
        raise ValueError("Supply at least one catalog batch")
    timeline = []
    usable = []
    for t, groups in sorted(epochs.items()):
        versions = [_version(groups[k], sources) for k in sorted(groups)]
        spread = {k: float(np.ptp([v["metrics"][k] for v in versions])) for k in METRICS}
        # Distance from the first version in canonical digest order, never an average.
        origin = np.array(versions[0]["metrics"]["position_teme_km"])
        for v in versions:
            v["offset_km"] = float(np.linalg.norm(origin - v["metrics"]["position_teme_km"]))
        spread["position_km"] = max(v["offset_km"] for v in versions)
        entry = dict(
            id=canonical_digest([common["object_id"], common["epoch_utc"], t]),
            time_s=t,
            status="usable" if len(versions) == 1 else "conflict",
            versions=versions,
            spread=spread,
            within_tolerance={k: spread[k] <= tol for k, tol in tolerances.items()},
        )
        timeline.append(entry)
        if len(versions) == 1:
            usable.append(entry)
    counts = dict(
        deliveries=len(sources),
        distinct_files=len({s["sha256"] for s in sources.values()}),
        records=total,
        epochs=len(epochs),
        versions=sum(len(v) for v in epochs.values()),
        conflicts=len(epochs) - len(usable),
        usable=len(usable),
    )
    return _seal(
        dict(
            schema=HISTORY,
            **common,
            counts=counts,
            deliveries=dict(sorted(sources.items())),
            distinct_tle_pairs=len(
                {
                    r["text_pair_sha256"]
                    for e in timeline
                    for v in e["versions"]
                    for r in v["references"]
                    if r["text_pair_sha256"]
                }
            ),
            convention="Earth TEME UTC SGP4 family, WGS72, centered 360-step revolution mean above 6378.135 km",
            limitations=[
                "Related catalog estimates only",
                "Availability follows the declared clock. Collection is a publication proxy only.",
            ],
            tolerances=tolerances,
            epochs=timeline,
            latest_age_s=common["cutoff_s"] - usable[-1]["time_s"] if usable else None,
        )
    )


def catalog_history(manifests, *, cutoff_s, clock="collection", clocks=None, tolerances=None):
    """Build the optional catalog view without changing reconstruction products."""
    return merge_catalog(
        (catalog_batch(p, cutoff_s=cutoff_s, clock=clock, clocks=clocks) for p in manifests), tolerances=tolerances
    )


def usable_rows(data):
    return [dict(id=e["id"], time_s=e["time_s"], **e["versions"][0]) for e in data["epochs"] if e["status"] == "usable"]


def _check_revision(a, b):
    """Require a common context and retain every delivery already visible at issue."""
    if any(a[k] != b[k] for k in ("object_id", "epoch_utc", "clock", "tolerances")) or a["cutoff_s"] >= b["cutoff_s"]:
        raise ValueError("Expected successive issues in the same context")
    for k, r in a["deliveries"].items():
        current = b["deliveries"].get(k)
        if (
            current is None
            or any(current[f] != v for f, v in r.items() if f != "clocks")
            or any(current["clocks"].get(f) != v for f, v in r["clocks"].items())
        ):
            raise ValueError("Previously issued delivery changed")
    next_clock = min((s["support_s"] for k, s in b["deliveries"].items() if k not in a["deliveries"]), default=None)
    if next_clock is not None and next_clock <= a["cutoff_s"]:
        raise ValueError("Backdated delivery in a later issue")
    return next_clock


def catalog_revision(earlier, later, *, earlier_sha256, later_sha256):
    """Explicit retrospective comparison. Never include this in a blind issue."""
    if not earlier_sha256 or not later_sha256:
        raise ValueError("Pin both revisions")
    a = _open(earlier, HISTORY, earlier_sha256)
    b = _open(later, HISTORY, later_sha256)
    next_clock = _check_revision(a, b)
    old = {e["id"]: e for e in a["epochs"]}
    changes = [
        dict(epoch_id=e["id"], time_s=e["time_s"], previous=old.get(e["id"], {}).get("status"), status=e["status"])
        for e in b["epochs"]
        if old.get(e["id"]) != e
    ]
    return _seal(
        dict(
            schema="oel.orbint.catalog_revision.v1",
            earlier=earlier_sha256,
            later=later_sha256,
            changes=changes,
            clock=a["clock"],
            first_later_receipt_s=next_clock,
            first_post_cutoff_epoch_available_s=min(
                (r["support_s"] for r in usable_rows(b) if r["time_s"] > a["cutoff_s"]), default=None
            ),
            retrospective=True,
        )
    )


def catalog_links(history, *, expected_sha256, projections, vintage=None, vintage_sha256=None):
    """Verify portable C crosswalks, optionally binding an H issue at the same instant."""
    from sim.frame_time import epoch_julian_date

    from .forecast_vintage import verify_forecast_vintage
    from .investigation_history import validate_projection

    if not expected_sha256 or (vintage is None) != (vintage_sha256 is None):
        raise ValueError("Pin each issue")
    data = _open(history, HISTORY, expected_sha256)
    receipts = {}
    for products in projections:
        validate_projection(**products)
        c = products["history"]
        if any(c[k] != data[k] for k in ("object_id", "epoch_utc", "cutoff_s")):
            raise ValueError("Different reconstruction context")
        for name, s in products["sources"]["items"].items():
            delivery = data["deliveries"].get(name)
            if (
                not delivery
                or name in receipts
                or any(
                    delivery[k] != s["source_digest" if k == "sha256" else k]
                    for k in ("sha256", "available_s", "format", "native_id", "parents", "group", "instrument", "role")
                )
            ):
                raise ValueError("Delivery mismatch")
            receipts[name] = c["receipt"]["projection_sha256"]
    if receipts.keys() != data["deliveries"].keys():
        raise ValueError("Incomplete projection coverage")
    if vintage is not None:
        v = verify_forecast_vintage(vintage, expected_sha256=vintage_sha256)
        if (
            v["object_id"] != data["object_id"]
            or v["cutoff_s"] != data["cutoff_s"]
            or v["epoch_jd_utc"] != epoch_julian_date(parse_time(data["epoch_utc"]), "UTC")
        ):
            raise ValueError("Forecast vintage context mismatch")
    return _seal(
        dict(
            schema="oel.orbint.catalog_links.v1",
            history_sha256=expected_sha256,
            projections=receipts,
            vintage_sha256=vintage_sha256,
            scope="Same object, origin and cutoff. No claim of independent tracking or forecast skill.",
        )
    )
