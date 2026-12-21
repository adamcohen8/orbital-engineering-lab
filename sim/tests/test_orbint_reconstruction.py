"""Open history controls. No external sources or network required."""

import json
import runpy
from pathlib import Path

import pytest

from sim.data_io.api import encode_data
from sim.data_io.common import digest
from sim.data_io.contracts import AttitudeHistory, Trajectory
from sim.data_io.time import parse_time
from sim.orbint import history, reconstruct
from sim.orbint.__main__ import main
from sim.pro_tracking_od.continuous import revise_continuous_tracking_od, run_continuous_tracking_od
from sim.tracking_data import prepare_reduced_tdm_rows

ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "examples/tracking_od"
IO = ROOT / "sim/interchange/examples"
TDM = (EX / "public_reduced_geometric_azel_range.tdm").read_text()
EPOCH = "2000-01-01T12:00:00Z"


def source(root, name, raw, fmt="tdm", frame="AZEL", instrument="OEL-STATION", **kwargs):
    path = root / name
    if isinstance(raw, str):
        raw = raw.encode()
    if raw is not None:
        path.write_bytes(raw)
    spec = dict(
        id=name,
        file=name,
        format=fmt,
        sha256=digest(raw or b""),
        frame=frame,
        instrument=instrument,
        parents=[],
        available_s=None,
        group=name,
        role="fit",
        errors="unknown",
        corrections="see source",
    )
    spec.update(kwargs)
    return spec


def write(root, *sources, obj="OEL-SAT", gap=60, epoch=EPOCH):
    path = root / "sources.json"
    path.write_text(
        json.dumps(dict(schema="oel.orbint.sources.v1", object_id=obj, epoch_utc=epoch, gap_s=gap, sources=sources))
    )
    return path


def station(root, name, **kw):
    return source(root, name, TDM.replace("OEL-STATION", name), instrument=name, role="check", **kw)


def test_native_crosswalk_and_cli(tmp_path, capsys):
    s = source(tmp_path, "a", TDM, available_s=900)
    path = write(tmp_path, s)
    packet = reconstruct(path, cutoff_s=900)
    main(["reconstruct", str(path), "--summary", "--cutoff-s", "900", "--sha256", packet["sha256"]])
    brief = json.loads(capsys.readouterr().out)
    assert brief["counts"] == {"unique": 39} and brief["sources"]["a"]["segment_count"] == 3
    result = prepare_reduced_tdm_rows(
        tmp_path / "a",
        stations=[dict(id="OEL-STATION", lat_deg=10, lon_deg=79.53938163, alt_km=0)],
        measurement_semantics="reduced_geometric",
        angle_sigma_deg=0.01,
        range_sigma_km=0.01,
        inertial_frame="GCRF",
        expected_object_id="OEL-SAT",
    )
    assert result["source"]["sha256"] == s["sha256"]
    by = {(r["stream"], r["time_s"]): r for r in packet["data"]["rows"]}
    assert len(by) == 39 == sum(len(r["source_record"]) for r in result["rows"])
    for row in result["rows"]:
        for value in row["source_record"]:
            sample = by[value["keyword"], row["time_s"]]
            assert sample["value"] == value["value"] and sample["units"] == value["units"]
            assert parse_time(sample["epoch"]) == parse_time(value["epoch_utc"])


def test_repeated_observable_and_conflict(tmp_path):
    a = source(tmp_path, "fit", TDM)
    b = source(tmp_path, "b", TDM, role="check")
    c = source(tmp_path, "c", TDM.replace("public validation", "other validation"), role="check")
    path = write(tmp_path, c, b, a)
    first = reconstruct(path)
    assert first["data"]["counts"] == dict(duplicate=78, unique=39)
    assert first["data"]["candidate_checks"] == []
    assert reconstruct(write(tmp_path, a, b, c)) == first
    c = source(tmp_path, "c", TDM.replace("180.000000000000", "181.000000000000"), role="check")
    d = reconstruct(write(tmp_path, a, b, c))["data"]
    assert d["counts"] == dict(unique=38, duplicate=76, conflict=3)
    assert all("segment" not in r for r in d["rows"] if r["status"] != "unique")
    with pytest.raises(ValueError, match="digest"):
        reconstruct(path, expected_sha256=first["sha256"])


def test_indirect_dependence_and_unknown_inputs(tmp_path):
    a = source(tmp_path, "a", TDM)
    b = station(tmp_path, "b", parents=["a"])
    c = station(tmp_path, "c", parents=["b"])
    d = station(tmp_path, "d", group=None)
    e = station(tmp_path, "e", group="same")
    f = station(tmp_path, "f", group="same")
    data = reconstruct(write(tmp_path, a, b, c, d, e, f))["data"]
    assert data["candidate_checks"] == ["e"]
    assert data["sources"]["c"]["ancestors"] == ["a", "b"]
    assert [data["sources"][k]["comparison"] for k in "bcdef"] == [
        "shared_input",
        "shared_input",
        "unknown_lineage",
        "candidate",
        "related_check",
    ]
    a["parents"] = None
    assert not reconstruct(write(tmp_path, a, e))["data"]["candidate_checks"]


def test_visibility_replay_and_gap(tmp_path):
    sparse = (
        "\n".join(
            line
            for line in TDM.splitlines()
            if not (
                line.startswith(("ANGLE_1 =", "ANGLE_2 =", "RANGE =")) and "12:03" <= line.split()[2][11:16] < "12:08"
            )
        )
        + "\n"
    )
    a = source(tmp_path, "a", sparse, available_s=901)
    before = reconstruct(write(tmp_path, a), cutoff_s=901)
    assert before["data"]["sources"]["a"]["coverage"]["gaps_s"] == [[120, 480]]
    weather = dict(
        schema="oel.orbint.context.v1",
        object_id="OEL-SAT",
        frame="Earth",
        instrument="wx",
        time_system="UTC",
        field="F10.7",
        unit="sfu",
        records=[dict(epoch=EPOCH, valid_until="2000-01-02T12:00:00Z", value=100)],
    )
    w = source(tmp_path, "weather", json.dumps(weather), "context", "Earth", "wx", available_s=1000, role="context")
    b = station(tmp_path, "b", parents=["weather"], available_s=901)
    u = station(tmp_path, "u")
    path = write(tmp_path, b, w, a, u)
    assert reconstruct(path, cutoff_s=901) == before
    later = reconstruct(path, cutoff_s=1000)["data"]
    assert set(later["sources"]) == {"a", "weather", "b"}
    assert next(r for r in later["rows"] if r["source"] == "weather")["valid_until_s"] == 86400
    (tmp_path / "weather").write_text("changed")
    assert reconstruct(path, cutoff_s=999)["data"]["sources"].keys() == {"a"}
    with pytest.raises(ValueError, match="digest"):
        reconstruct(path, cutoff_s=1000)


@pytest.mark.parametrize(
    "change",
    [
        dict(file="../bad"),
        dict(file=".."),
        dict(frame="EME2000"),
        dict(native_id="other"),
        dict(instrument="other"),
        dict(available_s=719),
        dict(available_s=True),
        dict(parents=["a"]),
        dict(parents=["missing"]),
        dict(sha256="a" * 64),
        dict(undocumented=True),
        dict(native_id="other", identity_basis="typed"),
    ],
)
def test_invalid_inputs(tmp_path, change):
    with pytest.raises(ValueError):
        reconstruct(write(tmp_path, source(tmp_path, "a", TDM, **change)))


def test_missing_clock_and_swapped_identity(tmp_path):
    with pytest.raises(ValueError):
        reconstruct(write(tmp_path, source(tmp_path, "a", TDM.replace("TIME_SYSTEM = UTC\n", ""))))
    with pytest.raises(ValueError):
        reconstruct(write(tmp_path, source(tmp_path, "a", TDM), obj="B"))


@pytest.mark.parametrize("motion,propagator", [("15.25", "OGP-SGP4"), ("1.01", "OGP-SDP4")])
def test_catalog_is_a_trend(tmp_path, motion, propagator):
    text = (IO / "oel_sgp4_mean_elements_v3.omm").read_text().replace("15.25", motion)
    s = source(tmp_path, "gp", text, "omm-kvn", "TEME", "catalog", role="check")
    data = reconstruct(write(tmp_path, s, obj="99999", epoch="2024-01-01T00:00:00Z"))["data"]
    (row,) = data["rows"]
    assert row["propagator"] == propagator and row["time_s"] == 0
    assert row["value"]["MEAN_ELEMENT_THEORY"] == "SGP4" and row["value"]["BSTAR"] == "1.2e-5"
    assert row["status"] == "separate" and data["candidate_checks"] == []


def test_crd_and_oem(tmp_path):
    s = source(tmp_path, "slr", (EX / "synthetic_crd_v2.np2").read_bytes(), "crd", "station", "WETL")
    rows = reconstruct(write(tmp_path, s, obj="TESTSAT", epoch="2024-01-01T00:00:00Z"))["data"]["rows"]
    assert len(rows) == 14 and rows[0]["time_s"] == 0 and rows[0]["value"] == 0.019691387594725
    assert all(r["units"] == "s" and r["value"] == r["point"]["time_of_flight_s"] for r in rows)
    ephem = source(tmp_path, "orbit", (IO / "oel_earth_eme2000_utc_v3.oem").read_bytes(), "oem-kvn", "EME2000", "OD")
    data = reconstruct(write(tmp_path, ephem, obj="2026-001A"))["data"]
    assert data["sources"]["orbit"]["metadata"]["segments"][0]["metadata"]["interpolation"] == "LAGRANGE"
    assert data["interpolation"] == "none" and data["rows"][0]["value"][:3] == [7000, 0, 0]


def test_attitude_event_and_delayed_ephemeris(tmp_path, monkeypatch):
    monkeypatch.setattr("sim.data_io.attitude.creation_time", lambda: "2000-01-01T12:01:00Z")
    epoch = parse_time(EPOCH)
    pre = [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]
    post = [7000.0, 0.0, 0.0, 0.0, 7.501, 0.0]
    event = dict(
        event_id="change",
        object_id="OEL-SAT",
        sample_index=1,
        time_s=60,
        frame="eci",
        kind="impulsive_maneuver",
        pre_state_eci=pre,
        post_state_eci=post,
        delta_v_eci_m_s=[0.0, 1.0, 0.0],
    )
    arc = Trajectory(
        "OEL-SAT",
        "EARTH",
        "EME2000",
        epoch,
        [0.0, 60.0],
        [pre, post],
        metadata=dict(discontinuity_sample_indices=[1], trajectory_events=[event]),
    )
    attitude = AttitudeHistory("OEL-SAT", "EME2000", "SC_BODY_1", epoch, [0.0, 60.0], [[1.0, 0.0, 0.0, 0.0]] * 2)
    a = source(
        tmp_path,
        "a",
        encode_data(arc, format="trajectory-json")[0],
        "trajectory-json",
        "EME2000",
        "OD",
        role="check",
        available_s=200,
    )
    b = source(
        tmp_path,
        "b",
        encode_data(attitude, format="aem-kvn")[0],
        "aem",
        "EME2000",
        "tracker",
        role="context",
        available_s=100,
    )
    path = write(tmp_path, a, b)
    assert set(reconstruct(path, cutoff_s=199)["data"]["sources"]) == {"b"}
    data = reconstruct(path, cutoff_s=200)["data"]
    assert [r["segment"] for r in data["rows"] if r["source"] == "a"] == [0, 1]
    assert data["sources"]["a"]["metadata"]["metadata"]["trajectory_events"] == [event]
    assert data["sources"]["a"]["comparison"] == "not_native"


def test_late_replay_od_vintage(tmp_path):
    problem = runpy.run_path(str(EX / "maneuver_tracking.py"))["maneuver_problem"](fault="quiet")
    old = dict(problem, measurements=[r for r in problem["measurements"] if r["measurement_id"] != "A-180"])
    root = tmp_path / "ledger"
    run_continuous_tracking_od(old, root)
    first = history(root, gap_s=30, detail=True)
    revise_continuous_tracking_od(problem, root, parent_sha256=first["source_sha256"], reason="late reading")
    run_continuous_tracking_od(problem, tmp_path / "chronological")
    last = history(root, gap_s=30, detail=True)
    compare = history(tmp_path / "chronological", gap_s=30, detail=True)
    for field in ("samples", "events", "measurements", "streams", "coverage", "segments", "model_sha256"):
        assert last[field] == compare[field]
    assert history(root, gap_s=30, detail=True, index=0) == first
    spec = source(
        tmp_path,
        "ledger",
        None,
        "od",
        last["frame"]["axes"],
        "OD",
        role="check",
        index=1,
        solution="smoothed",
        sha256=last["source_sha256"],
    )
    path = write(tmp_path, spec, obj=problem["object_id"])
    assert not reconstruct(path, cutoff_s=1e10)["data"]["rows"]
    data = reconstruct(path)["data"]
    assert data["sources"]["ledger"]["comparison"] == "not_native"
    assert [r["estimate"] for r in data["rows"]] == history(root, gap_s=60, solution="smoothed", detail=True)["samples"]
    with pytest.raises(ValueError, match="digest"):
        reconstruct(write(tmp_path, dict(spec, index=0), obj=problem["object_id"]))


def test_optical_and_radio(tmp_path):
    text = TDM.split("DATA_START")[0].replace("ANGLE_TYPE = AZEL", "ANGLE_TYPE = RADEC\nREFERENCE_FRAME = GCRF")
    text += (
        "DATA_START\nANGLE_1 = "
        + EPOCH
        + " 14\nANGLE_2 = "
        + EPOCH
        + " 22\nRECEIVE_FREQ = "
        + EPOCH
        + " 8500000000\nDATA_STOP\n"
    )
    spec = source(tmp_path, "rx", text, frame="GCRF")
    with pytest.raises(ValueError, match="units"):
        reconstruct(write(tmp_path, spec))
    spec["radio_units"] = dict(RECEIVE_FREQ="Hz")
    data = reconstruct(write(tmp_path, spec))["data"]
    assert [(r["value"], r["units"]) for r in data["rows"]] == [(14, "deg"), (22, "deg"), (8500000000, "Hz")]
    with pytest.raises(ValueError, match="creation"):
        reconstruct(write(tmp_path, dict(spec, available_s=800)))


def test_rinex_microseconds(tmp_path):
    lines = [
        f"{v:60}{k}"
        for v, k in [
            ("     3.05           O                   G", "RINEX VERSION / TYPE"),
            ("OEL-SAT", "MARKER NAME"),
            ("G    1 C1C", "SYS / # / OBS TYPES"),
            ("", "END OF HEADER"),
        ]
    ]
    for j in [1, 2]:
        lines.extend([f"> 2024 01 01 00 00  0.123456{j}  0  1", "G01" + f"{20000000.0 + j:14.3f}15"])
    spec = source(tmp_path, "rx", "\n".join(lines) + "\n", "rinex", "receiver", "GPS")
    data = reconstruct(write(tmp_path, spec, epoch="2023-12-31T23:59:42Z"))["data"]
    assert [r["time_s"] for r in data["rows"]] == [0.1234561, 0.1234562]
    assert data["counts"] == dict(unique=2)
    assert data["rows"][1]["value"]["C1C"]["value"] == 20000002


def test_no_check_against_catalog_or_empty_fit(tmp_path):
    candidate = station(tmp_path, "check")
    assert not reconstruct(write(tmp_path, candidate))["data"]["candidate_checks"]
    candidate["parents"] = None
    assert not reconstruct(write(tmp_path, candidate, source(tmp_path, "fit", TDM)))["data"]["candidate_checks"]


def test_sp3_clock_and_identity(tmp_path):
    from sim.data_io.precise import encode_sp3

    arc = Trajectory(
        "G01",
        "EARTH",
        "ITRF",
        parse_time("2024-01-01T00:00:00Z"),
        [0.0, 60.0],
        [[7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], [6990.0, 450.0, 0.0, -0.49, 7.49, 0.0]],
    )
    spec = source(tmp_path, "sp3", encode_sp3(arc, satellite_id="G01"), "sp3", "ITRF", "POD", role="reference")
    path = write(tmp_path, spec, obj="G01", epoch="2024-01-01T00:00:00Z")
    data = reconstruct(path)["data"]
    assert [r["time_s"] for r in data["rows"]] == [0, 60]
    assert data["rows"][0]["value"] == arc.states[0].tolist()
    with pytest.raises(ValueError, match="frame"):
        reconstruct(write(tmp_path, dict(spec, frame="GCRF"), obj="G01"))
