"""Synthetic catalog delivery, review, and forecast controls. No mission labels."""

import json
import random
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from sim.data_io.catalog import parse_catalog
from sim.data_io.common import digest
from sim.dynamics.orbit.tle import with_tle_checksum
from sim.orbint import reconstruct
from sim.orbint.__main__ import main
from sim.orbint.catalog_history import catalog_batch, catalog_history, catalog_links, catalog_revision, merge_catalog
from sim.orbint.catalog_trends import (
    catalog_changes_series,
    catalog_samples,
    catalog_trends,
)
from sim.orbint.evidence_claims import check_claims, evidence_series
from sim.orbint.interface import SCHEMA, execute
from sim.orbint.investigation_history import history_products

EPOCH = "2024-01-01T00:00:00Z"
DAY = 86400
STEP = 21600
OMM = Path(__file__).resolve().parents[1] / "interchange/examples/oel_sgp4_mean_elements_v3.omm"
TLE = "\n".join(
    with_tle_checksum(x)
    for x in (
        "1 99999U 24001A   24001.00000000  .00000000  00000-0  12000-4 0    1",
        "2 99999  51.6000  22.5000 0010000  10.0000  30.0000 15.25000000  100",
    )
)


def gp(i=0, **fields):
    epoch = (datetime(2024, 1, 1) + timedelta(seconds=i * STEP)).isoformat() + "Z"
    raw = dict(
        NORAD_CAT_ID=99999,
        EPOCH=epoch,
        MEAN_MOTION=15.25,
        ECCENTRICITY=0.001,
        INCLINATION=51.6,
        RA_OF_ASC_NODE=22.5,
        ARG_OF_PERICENTER=10.0,
        MEAN_ANOMALY=30.0,
        BSTAR=0.000012,
    )
    return dict(raw, **fields)


def delivery(root, name, payload, available=10, fmt="gp-json", **extra):
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    (root / name).write_bytes(raw)
    source = dict(
        id=name,
        file=name,
        format=fmt,
        frame="TEME",
        native_id="99999",
        identity_basis="fixture",
        instrument="sensor",
        group="shared",
        parents=[],
        available_s=available,
        role="fit",
        sha256=digest(raw),
        errors="unknown",
        corrections="none",
    )
    return dict(source, **extra)


def manifest(root, *items, name="batch", obj="test"):
    p = root / (name + ".json")
    p.write_text(
        json.dumps(dict(schema="oel.orbint.sources.v1", object_id=obj, epoch_utc=EPOCH, gap_s=DAY, sources=items))
    )
    return p


def pin(packet):
    return dict(expected_sha256=packet["sha256"])


def test_ch01_equivalent_rows_and_original_reader(tmp_path):
    a = delivery(tmp_path, "one", [gp(), gp(MEAN_MOTION_DOT=-0.0)])
    b = delivery(tmp_path, "two", (tmp_path / "one").read_bytes(), 5)
    c = delivery(tmp_path, "three", gp(), 3)
    h = catalog_history([manifest(tmp_path, a, b, c)], cutoff_s=10)["data"]
    assert h["counts"] == dict(deliveries=3, distinct_files=2, records=5, epochs=1, versions=1, conflicts=0, usable=1)
    v = h["epochs"][0]["versions"][0]
    assert v["support_s"] == 3 and [(x["source"], x["row"]) for x in v["references"]] == [
        ("three", 0),
        ("two", 0),
        ("two", 1),
        ("one", 0),
        ("one", 1),
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        parse_catalog((tmp_path / "one").read_text(), format="gp-json")


def test_ch02_omm_tle_restart(tmp_path):
    rows = [delivery(tmp_path, str(i), TLE.encode(), i + 1, "tle") for i in range(128)]
    rows.append(delivery(tmp_path, "omm", OMM.read_bytes(), 0, "omm-kvn"))
    with pytest.raises(ValueError, match="128"):
        catalog_batch(manifest(tmp_path, *rows), cutoff_s=150)

    def batches(size):
        for i in range(0, len(rows), size):
            yield catalog_batch(manifest(tmp_path, *rows[i : i + size]), cutoff_s=150)

    saved = json.loads(json.dumps(list(batches(128))))
    h = merge_catalog(saved)
    random.Random(170).shuffle(rows)
    assert h == merge_catalog(reversed(list(batches(21))))
    assert h["data"]["counts"]["versions"] == 1
    v = h["data"]["epochs"][0]["versions"][0]
    assert len(v["references"]) == 129 and v["first_available_s"] == 0
    assert {r["native_epoch"] for r in v["references"]} == {"24001.00000000", "2024-01-01T00:00:00"}


def test_native_tle_tick_cannot_pass_a_premature_delivery_cutoff(tmp_path):
    raw = "\n".join(
        with_tle_checksum(line) for line in TLE.replace("24001.00000000", "24001.00000001").splitlines()
    )
    assert parse_catalog(raw, format="tle")[0].fields["EPOCH"] == "2024-01-01T00:00:00.000864Z"
    path = manifest(tmp_path, delivery(tmp_path, "tle", raw.encode(), 0.000863, "tle"))
    with pytest.raises(ValueError, match="postdates"):
        reconstruct(path, cutoff_s=0.000863)


def test_ch03_conventions_and_conflicts(tmp_path):
    a = delivery(tmp_path, "a", gp())
    b = delivery(tmp_path, "b", gp(MEAN_ANOMALY=33))
    c = delivery(tmp_path, "c", gp(EPOCH="2024-01-01T00:00:00.000864Z"))
    h = catalog_history([manifest(tmp_path, a, b, c)], cutoff_s=10, tolerances={"position_km": 1, "eccentricity": 0})
    assert h["data"]["counts"]["usable"] == 1
    conflict = h["data"]["epochs"][0]
    assert conflict["status"] == "conflict" and conflict["within_tolerance"] == dict(
        position_km=False, eccentricity=True
    )
    for bad in (
        dict(a, identity_basis=None),
        dict(a, native_id="other"),
        dict(a, sha256="0" * 64),
        delivery(tmp_path, "z", gp(GM=398600.1)),
        delivery(tmp_path, "y", gp(REF_FRAME="GCRF")),
    ):
        with pytest.raises(ValueError):
            catalog_history([manifest(tmp_path, bad)], cutoff_s=10)
    with pytest.raises(ValueError):
        catalog_history([manifest(tmp_path, delivery(tmp_path, "d", TLE[:-1].encode() + b"X", 10, "tle"))], cutoff_s=10)


def test_ch04_inclusive_revision_and_ancestry(tmp_path):
    a = delivery(tmp_path, "a", gp(), 60)
    b = delivery(tmp_path, "b", gp(1), STEP)
    c = delivery(tmp_path, "c", gp(MEAN_MOTION=15.3), STEP + 10)
    d = delivery(tmp_path, "d", gp(), 20, parents=["a"])
    p = manifest(tmp_path, b, d, a, c)

    def issue(t):
        return catalog_history(
            [p], cutoff_s=t, clock="receipt", clocks={"a": dict(collection=50, receipt=60, precision_s=1)}
        )

    assert not issue(59)["data"]["deliveries"]
    assert issue(60)["data"]["deliveries"]["d"]["support_s"] == 60
    old, new = issue(STEP + 5), issue(STEP + 10)
    assert old["data"]["latest_age_s"] == 5 and old["data"]["counts"]["usable"] == 2
    revision = catalog_revision(old, new, earlier_sha256=old["sha256"], later_sha256=new["sha256"])
    assert revision["data"]["changes"][0]["status"] == "conflict"
    assert revision["data"]["first_later_receipt_s"] == STEP + 10 and old == issue(STEP + 5)


def trends(h, **options):
    args = dict(gap_s=DAY, windows_s=[2 * DAY, 5 * DAY], floor_m=1, threshold=5)
    return catalog_trends(h, **pin(h), **dict(args, **options))


def test_ch05_relocation_and_actions(tmp_path, capsys):
    p = manifest(tmp_path, delivery(tmp_path, "one", [gp(), gp(1)], DAY))
    h = catalog_history([p], cutoff_s=DAY)
    rec = reconstruct(p, cutoff_s=DAY)
    products = history_products(rec, **pin(rec))
    dest = tmp_path / "copy"
    dest.mkdir()
    for path in [p, tmp_path / "one"]:
        shutil.copy(path, dest)
    inputs = dict(manifests=[str(dest / p.name)], cutoff_s=DAY)
    assert execute("catalog_history", inputs=inputs, full=True)["result"] == h
    req = tmp_path / "request.json"
    req.write_text(json.dumps(dict(schema=SCHEMA, operation="catalog_history", inputs=inputs)))
    main(["call", str(req), "--full"])
    assert json.loads(capsys.readouterr().out)["result"] == h
    link = catalog_links(h, projections=[json.loads(json.dumps(products))], **pin(h))
    assert link["data"]["projections"]["one"] == products["history"]["receipt"]["projection_sha256"]
    t = trends(h)
    samples = catalog_samples(t, **pin(t))
    assert h["data"]["epochs"][1]["id"] in json.dumps(samples)
    assert execute("catalog_samples", inputs=dict(trends=t, **pin(t)), read_only=True, full=True)["result"] == samples


@pytest.mark.parametrize("field", ["EPOCH", "CREATION_DATE"])
def test_reconstruction_includes_exact_catalog_delivery_boundary(tmp_path, field):
    available = 0.100001
    record = gp(**{field: "2024-01-01T00:00:00.100001Z"})
    path = manifest(tmp_path, delivery(tmp_path, "gp", record, available))
    history = catalog_history([path], cutoff_s=available)
    rec = reconstruct(path, cutoff_s=available)
    assert rec["data"]["rows"][0]["time_s"] == history["data"]["epochs"][0]["time_s"]

    record[field] = "2024-01-01T00:00:00.100002Z"
    path = manifest(tmp_path, delivery(tmp_path, "gp", record, available))
    with pytest.raises(ValueError, match="delivery"):
        reconstruct(path, cutoff_s=available)


def test_ch06_opaque_future(tmp_path):
    a = delivery(tmp_path, "a", [gp(), gp(1)], STEP)

    def view(*items):
        h = catalog_history([manifest(tmp_path, a, *items)], cutoff_s=STEP)
        t = trends(h)
        return h, t, catalog_samples(t, **pin(t)), catalog_changes_series(t, **pin(t))

    b = delivery(tmp_path, "hidden", gp(2), DAY)
    (tmp_path / "hidden").unlink()
    assert view() == view(dict(b, file="../hidden", sha256="invalid", extra="unknown"))
    assert view() == view(b) == view(dict(b, available_s=None, sha256="f" * 64))
    with pytest.raises(ValueError):
        catalog_history([manifest(tmp_path, a, b)], cutoff_s=DAY)


def series(vals, unit="m"):
    rows = [
        dict(id=str(i), value=v, group=str(i // 2), time_s=i * DAY, available_s=i * DAY) for i, v in enumerate(vals)
    ]
    return evidence_series(
        rows,
        unit=unit,
        quantity="sample",
        frame="local",
        epoch_utc=EPOCH,
        revision="r1",
        group_independence=True,
        cutoff_s=10 * DAY,
    )


def claim(s, stat, value, unit="m", op="eq", **extra):
    c = dict(id="test", stat=stat, value=value, op=op, unit=unit, start_s=0, end_s=10 * DAY)
    return check_claims(s, [dict(c, **extra)], **pin(s))["data"]["results"][0]


def test_ch07_statistics():
    s = series([-500, 200, 1500])
    for stat, v, unit in [
        ("min", -0.5, "km"),
        ("max_abs", 1500, "m"),
        ("count", 3, "count"),
        ("difference", 2, "km"),
        ("rate", 1000, "m/day"),
        ("rate", 7_000, "m/week"),
    ]:
        assert claim(s, stat, v, unit)["status"] == "supported"
    assert claim(s, "rate", 1000, "m/week")["status"] == "contradicted"
    assert claim(s, "sign", 1, "sign")["violating_ids"] == ["0"]
    assert claim(s, "all", 1, "km", "lt", end_s=2 * DAY, right_closed=False)["status"] == "supported"


def test_batched_claims_match_single_reviews_with_ties_and_open_bounds():
    rows = [
        dict(id=str(i), value=None if i == 3 else i, group="g", time_s=t, available_s=4)
        for i, t in enumerate([-1, 0, 0.0, 1, 2, 2.0, 4])
    ]
    packet = evidence_series(
        rows[::-1], unit="m", quantity="sample", frame="local", epoch_utc=EPOCH, revision="r1", cutoff_s=4
    )
    claims = [
        dict(
            id=str(i),
            stat="max",
            op="eq",
            value=5,
            unit="m",
            start_s=start,
            end_s=end,
            left_closed=left,
            right_closed=right,
            ids=ids,
        )
        for i, (start, end, left, right, ids) in enumerate(
            [
                (0.0, 2, True, True, None),
                (0, 2, False, True, ["5", "4", "3"]),
                (0, 2, True, False, ["2", "1", "3"]),
                (0, 2, False, False, None),
                (2, 2.0, True, True, None),
                (2, 2, True, False, None),
                (2.5, 3, True, True, None),
                (0, 4, True, True, ["6", "missing"]),
            ]
        )
    ]
    expected = [check_claims(packet, [c], **pin(packet))["data"]["results"][0] for c in claims]
    assert check_claims(packet, claims, **pin(packet))["data"]["results"] == expected


def test_batched_claims_keep_unsorted_evidence_order_and_id_errors():
    from sim.orbint.delivery import _seal

    data = series([0, 1, 2, 3])["data"]
    data["rows"].reverse()
    claims = [
        dict(id="a", stat="max", op="eq", value=2, unit="m", start_s=DAY, end_s=2 * DAY),
        dict(id="b", stat="max", op="eq", value=1, unit="m", start_s=0, end_s=DAY, ids=["1"]),
    ]
    packet = _seal(data)
    results = check_claims(packet, claims, **pin(packet))["data"]["results"]
    assert [r["selected_ids"] for r in results] == [["2", "1"], ["1"]]
    data["rows"].reverse()
    del data["rows"][-1]["id"]
    packet = _seal(data)
    with pytest.raises(KeyError, match="id"):
        check_claims(packet, claims, **pin(packet))


def test_ch08_engineering_units_coverage():
    assert claim(series([1.005], "km"), "max", 1005, "m")["status"] == "supported"
    assert claim(series([0.1, 0.3]), "difference", 0.2)["status"] == "supported"
    s = series([1235, 1200, None], "W")
    r = claim(s, "max", 1.24, "kW", decimals=2, end_s=DAY)
    assert r["status"] == "supported" and r["independent_groups"] == 1 and r["denominator"] == 2
    assert claim(s, "all", 2, "kW", "lt")["status"] == "unverifiable"
    assert claim(s, "all", 2, "kW", "lt", scope="continuous")["status"] == "out_of_scope"
    with pytest.raises(ValueError):
        claim(s, "max", 1, "km")
    with pytest.raises(ValueError):
        check_claims(s, [{}], expected_sha256="0" * 64)


def test_ch09_hidden_exceptions():
    assert claim(series([1, 2]), "max", 2, expected_count=3)["status"] == "unverifiable"
    s = series([233, 0.72, 97.5], "km")
    assert claim(s, "all", 1, "km", "lt")["violating_ids"] == ["0", "2"]
    s = series([1, 125, -120, 0, 300, 110, -200])
    assert claim(s, "all_abs", 100, op="lt")["violating_ids"] == ["1", "2", "4", "5", "6"]
    assert claim(s, "all_abs", 100, op="lt", ids=["0", "3"])["status"] == "supported"
    with pytest.raises(ValueError):
        check_claims(s, [], **pin(s))


def pair_source(root, n, *, later=30, delay=2, extra=()):
    items = [
        delivery(
            root,
            f"sat{n}e{i}",
            gp(i, NORAD_CAT_ID=n, MEAN_ANOMALY=30 if i == 0 else later),
            i * STEP + delay,
            native_id=str(n),
        )
        for i in range(3)
    ]
    return manifest(root, *items, *extra, name=str(n), obj=str(n))


def test_pair_parity_and_held_epochs(tmp_path, capsys):
    from sim.orbint.catalog_pair import catalog_pair

    a = pair_source(tmp_path, 90001)
    b = pair_source(tmp_path, 90002)
    args = dict(first=str(a), second=str(b), start_s=3600.0, end_s=43200.0, cutoff_s=86400.0)
    pkt = catalog_pair(**args)
    assert execute("catalog_pair", inputs=args, full=True)["result"] == pkt
    assert main(["pair", str(a), str(b), "--start-s", "3600", "--end-s", "43200", "--cutoff-s", "86400"]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view.pop("full_sha256") == pkt["sha256"]
    assert view == pkt["data"]["summary"]
    assert view["hourly_range_by_block"][0]["median_km"] == [0, 0, 0]
    assert view["later_comparison"]["hours"] == 6
    assert view["later_comparison"]["distinct_fit_pairs"] == 1
    assert pkt["data"]["forecast"]["samples"][0]["time_s"] == STEP
    pair_source(tmp_path, 90001, later=31)
    changed = catalog_pair(**args)["data"]
    assert changed["forecast"]["pins"] == pkt["data"]["forecast"]["pins"]
    assert changed["history_sha256"] != pkt["data"]["history_sha256"]
    assert changed["samples"]["prior"][5]["range_km"] > 100
    assert changed["samples"]["prior"][5]["support_s"] == [STEP + 2] * 2
    assert changed["forecast"]["samples"][0]["error_km"][0] > 100
    assert changed["forecast"]["samples"][0]["error_km"][1] == pytest.approx(
        pkt["data"]["forecast"]["samples"][0]["error_km"][1]
    )


@pytest.mark.parametrize(
    "start,end,hours,steps",
    [
        (994.1, 4594.1, 1, 120),
        (496.4, 4096.4, 1, 120),
        (0.3 - 0.2, 3600.1, 1, 120),
        (0.1 + 0.2, 3600.3, 1, 120),
        (994.1, 4594.100001, 2, 121),
    ],
)
def test_pair_fractional_hour_boundaries(tmp_path, start, end, hours, steps):
    from sim.orbint.catalog_pair import catalog_pair

    a, b = [pair_source(tmp_path, n) for n in (90001, 90002)]
    data = catalog_pair(a, b, start_s=start, end_s=end, cutoff_s=DAY, screen_age_s=DAY, within_km=10)["data"]
    assert len(data["grid_s"]) == hours
    assert data["grid_s"][-1] < end
    assert data["summary"]["persistence"]["longest_consecutive_samples"] == hours
    assert data["summary"]["screen"]["requested"] == steps


def test_pair_reuses_only_same_request_hourly_fit_states(tmp_path, monkeypatch):
    from collections import Counter

    from sim.orbint import catalog_pair

    a, b = [pair_source(tmp_path, n, later=30 + i) for i, n in enumerate((90001, 90002))]
    calls = Counter()
    original = catalog_pair.states

    def observed(row, times):
        (t,) = times
        calls[row["id"], t] += 1
        return original(row, times)

    monkeypatch.setattr(catalog_pair, "states", observed)
    args = dict(start_s=3600.25, end_s=2 * STEP, cutoff_s=DAY)
    packet = catalog_pair.catalog_pair(a, b, **args)
    data = packet["data"]
    expected = {
        (fit, sample["time_s"])
        for group in data["samples"].values()
        for sample in group
        for fit in sample["ids"]
    }
    forecast = data["forecast"]
    assert forecast["samples"]
    for sample in forecast["samples"]:
        for fit in forecast["initial_ids"] + sample["ids"]:
            expected.add((fit, sample["time_s"]))
    assert calls == Counter(expected)
    calls.clear()
    assert catalog_pair.catalog_pair(a, b, **args) == packet
    assert calls == Counter(expected)


def test_pair_missing_coverage_and_identity(tmp_path):
    from sim.orbint.catalog_pair import catalog_pair

    a, b = [pair_source(tmp_path, n) for n in (90001, 90002)]
    args = dict(start_s=0, end_s=DAY, cutoff_s=DAY)
    view = catalog_pair(a, b, max_age_s=1, **args)["data"]["summary"]
    assert view["later_comparison"]["status"] == "missing_recent_initial_fit"
    assert view["hourly_range_by_block"][0]["median_km"] == [None] * 3
    assert view["hourly_range_by_block"][0]["supported_hours"] == [3] * 3
    with pytest.raises(ValueError, match="distinct"):
        catalog_pair(a, a, **args)
    with pytest.raises(ValueError, match="archive"):
        catalog_pair(a, b, start_s=0, end_s=DAY, cutoff_s=DAY - 1)
    with pytest.raises(ValueError, match="archive"):
        catalog_pair(a, b, start_s=0, end_s=DAY * 11, cutoff_s=DAY * 12)
    (tmp_path / "sat90002e1").write_text("changed")
    with pytest.raises(ValueError):
        catalog_pair(a, b, **args)


def test_pair_rejects_same_norad_number_with_different_padding(tmp_path):
    from sim.orbint.catalog_pair import catalog_pair

    a, b = [pair_source(tmp_path, n) for n in (5, "00005")]
    with pytest.raises(ValueError, match="distinct"):
        catalog_pair(a, b, start_s=3600, end_s=STEP, cutoff_s=DAY, within_km=10)


def test_pair_late_conflict_does_not_change_issue(tmp_path):
    from sim.orbint.catalog_pair import catalog_pair

    a, b = [pair_source(tmp_path, n) for n in (90001, 90002)]
    before = catalog_pair(a, b, start_s=3600, end_s=STEP, cutoff_s=STEP)
    late = delivery(tmp_path, "late", gp(0, NORAD_CAT_ID=90001, MEAN_ANOMALY=90), DAY, native_id="90001")
    pair_source(tmp_path, 90001, extra=[late])
    assert catalog_pair(a, b, start_s=3600, end_s=STEP, cutoff_s=STEP) == before
    after = catalog_pair(a, b, start_s=3600, end_s=STEP, cutoff_s=DAY)
    assert after["data"]["forecast"]["pins"] == before["data"]["forecast"]["pins"]
    assert after["data"]["summary"]["conflicts"] == [1, 0]
    assert after["data"]["forecast"]["status"] == "no_common_later_support"
    assert after["data"]["samples"]["prior"][0] is None


@pytest.mark.parametrize("replacement", ["object", "fit"])
def test_pair_rejects_changed_issue_during_manifest_refresh(tmp_path, monkeypatch, replacement):
    from sim.orbint import catalog_pair

    a, b = [pair_source(tmp_path, n) for n in (90001, 90002)]
    original = catalog_pair._issued

    def refresh(paths, cutoff, clock):
        packets = original(paths, cutoff, clock)
        if cutoff == 3600:
            if replacement == "object":
                a.write_text(pair_source(tmp_path, 90003).read_text())
            else:
                doc = json.loads(a.read_text())
                doc["sources"][0] = delivery(
                    tmp_path, "sat90001e0", gp(NORAD_CAT_ID=90001, MEAN_ANOMALY=50), 2, native_id="90001"
                )
                a.write_text(json.dumps(doc))
        return packets

    monkeypatch.setattr(catalog_pair, "_issued", refresh)
    with pytest.raises(ValueError, match="successive issues|issued delivery changed"):
        catalog_pair.catalog_pair(a, b, start_s=3600, end_s=STEP * 2, cutoff_s=DAY)


def test_readonly_catalog_import_without_temp_directory():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from unittest.mock import patch
with patch("tempfile.gettempdir",side_effect=FileNotFoundError("read-only")):
    from sim.orbint.__main__ import main
    from sim.runtime_environment import configure_runtime_caches
    assert configure_runtime_caches()[2]==("read-only",)
    assert main(["capabilities","catalog_pair"])==0
""",
        ],
        check=True,
    )


def test_hourly_fit_choice_bounds_epoch_reads_and_matches_full_scan():
    from sim.orbint.catalog_pair import MODES, _choice, select

    reads = 0

    class Fit(dict):
        def __getitem__(self, key):
            nonlocal reads
            reads += 1
            return super().__getitem__(key)

    rows = [Fit(time_s=i * 60) for i in range(256)]
    for mode in MODES:
        for t in (-60, 0, 30, 9001, 15300, 15360, 15361):
            try:
                expected = select(rows, t, mode)
            except ValueError:
                expected = None
            if expected is not None and abs(t - expected["time_s"]) > 60:
                expected = None
            reads = 0
            assert _choice(rows, t, mode, 60) is expected
            assert reads <= len(rows).bit_length() + 8


def test_pair_fractional_fit_midpoint_uses_earlier_epoch():
    import numpy as np

    from sim.orbint.catalog_pair import _choice, select
    from sim.orbint.catalog_screen import _indices

    rows = [dict(id="early", time_s=0.1), dict(id="late", time_s=7199.9)]
    grid = np.array([3599.999999, 3600.0, 3600.000001])
    for mode, expected in (("nearest", [0, 0, 1]), ("prior", [0, 0, 0]), ("following", [1, 1, 1])):
        assert _indices(rows, grid, mode, DAY).tolist() == expected
        for t, i in zip(grid, expected, strict=True):
            assert select(rows, t, mode)["id"] == rows[i]["id"]
            assert _choice(rows, t, mode, DAY)["id"] == rows[i]["id"]

    for limit, index in ((3599.9, 0), (3599.899999, -1)):
        assert _indices(rows, grid[1:2], "nearest", limit).tolist() == [index]
        assert _choice(rows, 3600.0, "nearest", limit) is (rows[0] if index == 0 else None)

    # A genuinely later off-grid request must not be rounded back onto the tie.
    later = np.nextafter(3600.0, np.inf)
    assert select(rows, later, "nearest")["id"] == "late"
    assert _indices(rows, np.array([later]), "nearest", DAY).tolist() == [1]

    # The earlier fit also wins when its binary age rounds just above the limit.
    rows = [dict(time_s=0.1), dict(time_s=0.7)]
    assert _choice(rows, 0.4, "nearest", 0.3) is rows[0]
    assert _indices(rows, np.array([0.4]), "nearest", 0.3).tolist() == [0]

    # Odd microsecond separations have an exact half-microsecond midpoint.
    rows = [dict(time_s=0.100019), dict(time_s=0.7)]
    midpoint, bound = 0.4000095, 0.2999905
    for limit, index in ((bound, 0), (np.nextafter(bound, 0.0), -1)):
        assert _choice(rows, midpoint, "nearest", limit) is (rows[0] if index == 0 else None)
        assert _indices(rows, np.array([midpoint]), "nearest", limit).tolist() == [index]
    later = np.nextafter(midpoint, np.inf)
    assert _choice(rows, later, "prior", bound) is None
    assert _indices(rows, np.array([later]), "prior", bound).tolist() == [-1]


def test_pair_midpoint_far_from_archive_origin_matches_screen():
    import numpy as np

    from sim.orbint.catalog_pair import _choice, select
    from sim.orbint.catalog_screen import _indices

    rows = [dict(time_s=1_350_000_000.0), dict(time_s=1_350_007_200.000039)]
    midpoint = 1_350_003_600.0000195
    grid = np.array([np.nextafter(midpoint, -np.inf), midpoint, np.nextafter(midpoint, np.inf)])
    assert _indices(rows, grid, "nearest", DAY).tolist() == [0, 0, 1]
    for t, expected in zip(grid, (rows[0], rows[0], rows[1]), strict=True):
        assert select(rows, float(t), "nearest") is expected
        assert _choice(rows, float(t), "nearest", DAY) is expected


def test_pair_screen_selection_parity():
    import numpy as np

    from sim.orbint.catalog_pair import MODES, select
    from sim.orbint.catalog_screen import _indices

    rows = [dict(time_s=t) for t in (30, 90, 300)]
    grid = np.arange(0, 390, 15)
    for mode in MODES:
        for t, i in zip(grid, _indices(rows, grid, mode, 60), strict=True):
            try:
                r = select(rows, t, mode)
            except ValueError:
                assert i == -1
            else:
                assert i == (rows.index(r) if abs(t - r["time_s"]) <= 60 else -1)


def test_pair_screen_groups_contiguous_views_across_switches_and_gaps(tmp_path, monkeypatch):
    import numpy as np

    from sim.data_io.time import parse_time
    from sim.orbint import catalog_screen
    from sim.orbint.catalog_history import usable_rows

    rows = []
    for switch in (120, 60):
        source = delivery(tmp_path, "series", [gp(t / STEP) for t in (0, switch, 300)], available=300)
        rows.append(usable_rows(catalog_history([manifest(tmp_path, source)], cutoff_s=300)["data"]))
    grid = np.arange(0, 360, 30, dtype=float)
    original = catalog_screen.states
    batches = []
    proposals = []

    def observed(row, times):
        if isinstance(times, np.ndarray):
            assert np.shares_memory(times, grid)
            batches.append(times.tolist())
        else:
            proposals.append(times)
        return original(row, times)

    monkeypatch.setattr(catalog_screen, "states", observed)
    anchor = parse_time(EPOCH)
    empty = catalog_screen._screen(rows, grid[:0], "prior", 90, anchor, 90)
    assert empty == dict(supported=0, candidate=None)
    result = catalog_screen._screen(rows, grid, "prior", 90, anchor, 90)
    assert batches == [block for block in ([0, 30], [60, 90], [120, 150], [300, 330]) for _ in rows]
    assert len(proposals) == len(batches)
    assert result["supported"] == 8
    assert result["candidate"]["time_s"] == 0
    assert result["candidate"]["edge"]


def test_pair_screen_flyby_and_age_gate(monkeypatch):
    import numpy as np

    from sim.data_io.time import parse_time
    from sim.orbint import catalog_screen

    def crossing(row, times):
        # Straight-line analytic fixture with a 2 km minimum between grid points.
        t = np.array(times)
        x = np.zeros((len(t), 6))
        x[:, 0] = 7000
        if row["moving"]:
            x[:, 1] = 2
            x[:, 2] = t - 101.25
            x[:, 5] = 1
        return x

    monkeypatch.setattr(catalog_screen, "states", crossing)
    rows = [[dict(time_s=-1000, moving=v)] for v in (True, False)]
    anchor = parse_time(EPOCH)
    assert catalog_screen.screen(rows, 0, 300, 900, anchor, 900)["nearest"]["candidate"] is None
    result = catalog_screen.screen(rows, 0, 300, 1500, anchor, 900)
    assert result["following"]["supported"] == 0
    a = result["prior"]["candidate"]
    assert a["time_s"] == pytest.approx(101.25)
    assert a["range_km"] == pytest.approx(2)
    assert a["beyond_review_age"] and not a["edge"]
    rows[0].append(dict(time_s=100, moving=True))
    assert catalog_screen.screen(rows, 0, 300, 1500, anchor, 900)["prior"]["candidate"]["edge"]


@pytest.mark.parametrize(
    "epoch, start, sample, bound",
    [(29.999, 0.577, 30.577, 0.578), (0.100019, 0.4000095, 0.4000095, 0.2999905)],
)
def test_pair_screen_review_age_includes_fractional_boundary(monkeypatch, epoch, start, sample, bound):
    import numpy as np

    from sim.data_io.time import parse_time
    from sim.orbint import catalog_screen

    # Each case has exactly one supported sample in the one-second screen.
    monkeypatch.setattr(catalog_screen, "states", lambda row, times: np.zeros((len(times), 6)))
    rows = [[dict(time_s=epoch)] for _ in range(2)]
    for limit, beyond in ((bound, False), (float(np.nextafter(bound, 0.0)), True)):
        result = catalog_screen.screen(rows, start, start + 3600, 1.0, parse_time(EPOCH), limit)
        candidate = result["prior"]["candidate"]
        assert candidate["time_s"] == sample
        assert candidate["beyond_review_age"] is beyond


def test_pair_screen_separate_age(tmp_path):
    from sim.orbint.catalog_pair import catalog_pair

    a, b = [pair_source(tmp_path, n) for n in (90001, 90002)]
    args = dict(first=str(a), second=str(b), start_s=3600, end_s=STEP, cutoff_s=DAY, max_age_s=600)
    base = catalog_pair(**args)["data"]
    packet = catalog_pair(**args, screen_age_s=DAY)
    assert execute("catalog_pair", inputs=dict(args, screen_age_s=DAY), full=True)["result"] == packet
    screened = packet["data"]
    assert screened["summary"].pop("screen")["prior"]["candidate"]["beyond_review_age"]
    assert screened["summary"].pop("persistence")["status"] == "not_requested"
    assert screened == base
    with pytest.raises(ValueError, match="96 hours"):
        catalog_pair(**args, screen_age_s=5 * DAY)


def test_persistence_missing_hours_and_first_tie():
    from sim.data_io.time import parse_time
    from sim.orbint.catalog_pair import MODES, _persistence

    anchor = parse_time(EPOCH)
    near = dict(range_km=10)
    samples = {mode: [near] * 6 for mode in MODES}
    grid = list(range(0, 21600, 3600))
    samples["prior"][2] = None
    samples["following"][5] = dict(range_km=10.01)
    span = _persistence(samples, grid, anchor, 10)
    assert (span["all_modes_supported"], span["all_modes_within"]) == (5, 4)
    assert (span["longest_consecutive_samples"], span["sampled_span_h"]) == (2, 1)
    assert span["hourly_sample_minima"]["nearest"]["range_km"] == 10
    assert span["first_utc"].startswith("2024-01-01T00:00:00")
    span = _persistence(samples, grid, anchor, 1)
    assert span["first_utc"] is span["last_utc"] is span["sampled_span_h"] is None
    samples["prior"] = [None] * len(grid)
    samples["nearest"][3] = dict(range_km=0.5)
    result = _persistence(samples, grid, anchor, 10)
    assert result["all_modes_supported"] == 0 and result["hourly_sample_minima"]["prior"] is None
    assert result["hourly_sample_minima"]["nearest"]["range_km"] == 0.5
    assert result["hourly_sample_minima"]["nearest"]["utc"].startswith("2024-01-01T03:00:00")


def test_persistence_is_independent_of_screen_age(tmp_path):
    from sim.orbint.catalog_pair import catalog_pair

    a, b = [pair_source(tmp_path, n) for n in (90001, 90002)]
    args = dict(first=str(a), second=str(b), start_s=3600, end_s=STEP, cutoff_s=DAY, max_age_s=600)
    pkt = catalog_pair(**args, screen_age_s=DAY, within_km=10)
    assert pkt["data"]["summary"]["persistence"]["all_modes_supported"] == 0
    assert execute("catalog_pair", inputs=dict(args, screen_age_s=DAY, within_km=10), full=True)["result"] == pkt
    for bad in (False, 0, -5, float("nan"), "10"):
        with pytest.raises(ValueError, match="positive distance"):
            catalog_pair(**args, within_km=bad)
