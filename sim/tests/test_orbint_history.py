"""Open controls for evidence indexing, reconstruction and revision-bound drill-down."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.data_io.common import digest
from sim.orbint import history, inventory, residual_samples
from sim.orbint.__main__ import main
from sim.pro_tracking_od.continuous import run_continuous_tracking_od
from sim.review import od
from sim.review.visualization import plan, verify_plan

ROOT = Path(__file__).resolve().parents[2]
problem = runpy.run_path(str(ROOT / "examples/tracking_od/maneuver_tracking.py"))["maneuver_problem"]


def put(path, value):
    path.write_text(json.dumps(value, allow_nan=False))


def test_inventory_ledger_and_read_only(tmp_path, monkeypatch):
    from sim.pro_tracking_od import continuous

    raw = problem()
    rows = raw["measurements"]
    extra = [rows[0], dict(rows[1], time_s=10)]
    src = tmp_path / "notes.txt"
    src.write_text("Unmapped weather history")
    raw["sources"] = [
        dict(path="/unresolved", sha256=digest(src.read_bytes()), bytes=src.stat().st_size, role="weather")
    ]
    put(tmp_path / "a.json", dict(raw, measurements=rows[::-1] + extra))
    put(tmp_path / "b.json", dict(raw, measurements=rows[::-1] + extra))
    put(tmp_path / "c.json", raw)
    (tmp_path / "bad.json").write_text('{"a":1,"a":2}')
    (tmp_path / "nested").mkdir()
    before = list(tmp_path.iterdir())
    monkeypatch.setattr(continuous, "validate_problem", lambda *a: pytest.fail("executed config"))
    inv = inventory(tmp_path, gap_s=30)
    assert list(tmp_path.iterdir()) == before and inv["mode"] == "retrospective"
    by = {r["name"]: r for r in inv["sources"]}
    item = by["a.json"]
    assert item["declared_inputs"] == ["notes.txt"]
    assert item["counts"] == dict(conflict=2, duplicate=1, unique=62)
    assert sorted(r["row"] for r in item["rows"]) == list(range(65))
    assert item["status"] == "blocked" and by["b.json"]["duplicate_of"] == "a.json"
    assert by["c.json"]["coverage"]["gaps_s"] == [[75, 150]]
    assert by["bad.json"]["status"] == by["notes.txt"]["status"] == "unavailable"
    assert by["nested"]["status"] == "skipped"


@pytest.mark.parametrize("change", [dict(object_id="other"), dict(inertial_frame="ECI"), dict(epoch_jd_utc=None)])
def test_unsupported_input(tmp_path, change):
    put(tmp_path / "bad.json", dict(problem(), **change))
    assert inventory(tmp_path, gap_s=30)["sources"][0]["status"] == "unavailable"


def test_interchange(tmp_path):
    base = ROOT / "sim/interchange/examples"
    for name in ("oel_sgp4_mean_elements_v3.omm", "oel_earth_eme2000_utc_v3.oem"):
        (tmp_path / name).write_bytes((base / name).read_bytes())
    (tmp_path / "tracking.tdm").write_text("""CCSDS_TDM_VERS = 2.0
CREATION_DATE = 2024-01-01T00:00:00
ORIGINATOR = OEL
META_START
TIME_SYSTEM = UTC
PARTICIPANT_1 = STATION
PARTICIPANT_2 = SAT
MODE = SEQUENTIAL
PATH = 2,1
ANGLE_TYPE = RADEC
META_STOP
DATA_START
ANGLE_1 = 2024-01-01T00:00:00 10
ANGLE_2 = 2024-01-01T00:00:00 20
DATA_STOP
""")
    by = {r["kind"]: r for r in inventory(tmp_path, gap_s=30)["sources"]}
    assert by["catalog"]["entries"][0]["theory"] == "SGP4"
    assert by["oem"]["segments"][0]["metadata"]["ref_frame"] == "EME2000"
    assert by["tdm"]["segments"][0]["observables"] == dict(ANGLE_1=1, ANGLE_2=1)


@pytest.fixture(scope="module")
def scheduled(tmp_path_factory):
    root = tmp_path_factory.mktemp("scheduled")
    raw = problem(periodic=True)
    return root, run_continuous_tracking_od(raw, root)


def test_history_matches_od_and_boundaries(scheduled):
    root, report = scheduled
    h = history(root, gap_s=30, detail=True)
    assert h["mode"] == "retrospective" and h["available_at"] is None
    assert h["coverage"]["gaps_s"] == [[75, 150]]
    assert [s["first_s"] for s in h["segments"]] == [0, 60, 150, 180, 300]
    assert [e["start_s"] for e in h["events"] if e["kind"] == "reported_command"] == [60, 180, 300]
    assert len(h["measurements"]) == 51
    for sample, direct in zip(h["samples"], report["records"], strict=True):
        assert sample["time_s"] == sample["conditioned_through_s"] == direct["time_s"]
        assert sample["state"] == direct["filtered_state"]
        assert sample["covariance"] == direct["filtered_covariance"]
    assert len(h["samples"][0]["covariance"]) == 15
    smooth = history(root, gap_s=30, solution="smoothed", end_s=0, detail=True)
    assert smooth["samples"][0]["conditioned_through_s"] == 300
    future = history(root, gap_s=30, solution="forecast", detail=True)
    assert len(future["samples"]) == 4 and len(future["measurements"]) == 12
    assert all(s["conditioned_through_s"] == 300 and s["decision"] == "withheld" for s in future["samples"])
    assert future["samples"][0]["covariance"] == report["holdout"][0]["covariance"]
    row = history(root, gap_s=30, start_s=60, end_s=60, station="A", detail=True)
    assert row["samples"][0]["segment"] == 1
    (obs,) = row["measurements"]
    assert obs["model"]["corrections"][0]["status"] == "applied"
    assert obs["raw"]["measurement_id"] == obs["audit"]["measurement_id"] == "A-60"
    assert obs["audit"]["residual"][0] == report["records"][4]["innovation"][0]


@pytest.mark.parametrize("case", ["quiet", "clock_offset", "range_bias", "impulse"])
def test_warning_is_not_a_maneuver(case, tmp_path):
    run_continuous_tracking_od(problem(fault=case), tmp_path)
    h = history(tmp_path, gap_s=30, start_s=180, end_s=180, detail=True)
    assert [e["kind"] for e in h["events"]] == ([] if case == "quiet" else ["residual_warning"])
    a, b, pv = [np.abs(r["audit"]["normalized"]) > 3 for r in h["measurements"]]
    if case == "impulse":
        assert a[1] and b[1] and pv[3:].all()
    else:
        assert not b.any() and not pv.any()
        assert a.tolist() == [case != "quiet", case == "clock_offset"]
    if case != "quiet":
        assert h["events"][0]["previous_sample_s"] == 165
        assert h["events"][0]["warning_time_s"] == h["first_warning_s"] == 180
        assert not history(tmp_path, gap_s=30, end_s=179)["events"]


def test_gap_warning_and_revision_pin(tmp_path):
    raw = problem(fault="impulse")
    raw["measurements"] = [r for r in raw["measurements"] if not 150 < r["time_s"] < 225]
    prefix = dict(raw, measurements=[r for r in raw["measurements"] if r["time_s"] <= 150], closed_through_s=150)
    run_continuous_tracking_od(prefix, tmp_path)
    old = history(tmp_path, gap_s=30, detail=True)
    run_continuous_tracking_od(raw, tmp_path, append=True)
    assert history(tmp_path, gap_s=30, detail=True, index=0) == old
    with pytest.raises(ValueError, match="digest"):
        history(tmp_path, gap_s=30, expected_sha256=old["source_sha256"])
    h = history(tmp_path, gap_s=30, detail=True)
    assert h["samples"][: len(old["samples"])] == old["samples"]
    assert (h["events"][0]["previous_sample_s"], h["events"][0]["warning_time_s"]) == (150, 225)
    assert h["duplicates_ignored"] == len(prefix["measurements"])
    (tmp_path / "revision-000001/result.json").write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        history(tmp_path, gap_s=30)


def test_samples_and_cli(scheduled, capsys):
    root, _ = scheduled
    assert main(["inspect", str(root), "--gap-s", "30"]) == 0
    sha = json.loads(capsys.readouterr().out)["source_sha256"]
    args = [str(root), "--gap-s", "30", "--sha256", sha, "--start-s", "45", "--end-s", "75"]
    assert main(["samples", *args, "--component", "range_km"]) == 0
    packet = json.loads(capsys.readouterr().out)
    assert len(packet["data"]["rows"]) == 6 and packet["data"]["fields"]["residual"]["unit"] == "km"
    spec = dict(
        schema="oel.visualization.v1",
        outputs=["png"],
        layout=dict(columns=1),
        sources=dict(arc=dict(sha256=packet["sha256"], table="samples")),
        panels=[
            dict(
                id="tracking",
                type="cartesian",
                layers=[dict(source="arc", mark="point", x="time_s", y="normalized", group="station")],
            )
        ],
    )
    planned = plan(spec, {"arc": packet})
    verify_plan(planned, {"arc": packet}, expected_sha256=planned["sha256"])
    with pytest.raises(ValueError):
        residual_samples(root, component="undefined", gap_s=30)
    with pytest.raises(SystemExit):
        main(["query", *args, "--station", "unknown"])
    assert not capsys.readouterr().out


def test_mars_transport(tmp_path):
    from sim.estimation import CartesianEstimate, EarthONP, PlanetaryONP
    from sim.estimation.od_dynamics import ODFrame
    from sim.tests.test_planetary_onp import scenario, scenario_config_from_dict

    model = PlanetaryONP(scenario_config_from_dict(scenario("mars")), "probe")
    state = np.array([4000.0, 100.0, 200.0, -0.1, 3.0, 0.2])
    p = np.diag([0.01] * 3 + [1e-8] * 3)
    initial = CartesianEstimate(model.frame(0), state, p)
    packet = od.make_packet(
        object_id="probe",
        solution="filtered",
        direction="none",
        reference="unavailable",
        command="Synthetic orbital estimate",
        assumptions="Synthetic Mars ONP",
        source_sha256=od._digest(model.metadata()),
        samples=[dict(estimate=initial.to_dict(), reference_position_km=None)],
    )
    path = tmp_path / "mars.json"
    put(path, packet)
    h = json.loads(json.dumps(history(path, gap_s=30, detail=True)))
    assert h["frame"]["origin"] == "NAIF:499"
    row = h["samples"][0]
    recovered = CartesianEstimate(ODFrame(**h["frame"], elapsed_s=row["time_s"]), row["state"], row["covariance"])
    direct = model.transition(state, 0, 60)
    (result,) = model.arc(recovered, [60])
    np.testing.assert_array_equal(result.state, direct.state)
    np.testing.assert_array_equal(result.stm @ recovered.covariance @ result.stm.T, direct.stm @ p @ direct.stm.T)
    with pytest.raises(ValueError):
        EarthONP("2015-01-01T00:00:00Z", 120).arc(recovered, [60])
    # Earth-fixed longitude cannot replace a Mars Cartesian component.
    invalid = json.loads(json.dumps(packet))
    estimate = invalid["data"]["samples"][0]["estimate"]
    estimate["components"][0] = "earth_fixed_longitude"
    estimate["units"][0] = "deg"
    invalid["sha256"] = od._digest(invalid["data"])
    put(path, invalid)
    with pytest.raises(ValueError, match="Cartesian"):
        history(path, gap_s=30)
    packet["data"]["samples"][0]["estimate"]["frame"]["axes"] = "EME2000"
    packet["sha256"] = od._digest(packet["data"])
    put(path, packet)
    with pytest.raises(ValueError, match="frame"):
        history(path, gap_s=30)


def test_original_binding_and_omitted_station_pass(tmp_path):
    raw = problem()
    raw["measurements"] = [
        r for r in reversed(raw["measurements"]) if not (r.get("station_id") == "B" and 150 <= r["time_s"] <= 195)
    ]
    raw["measurements"].append(raw["measurements"][0])
    original = tmp_path / "original.json"
    put(original, raw)
    root = tmp_path / "od"
    run_continuous_tracking_od(raw, root)
    h = history(root, gap_s=30, detail=True, original=original, solution="forecast")
    assert h["original"]["sha256"] == digest(original.read_bytes())
    assert h["original"]["duplicates"] == 1
    assert [0, len(raw["measurements"]) - 1] in [r["original_rows"] for r in h["measurements"]]
    h = history(root, gap_s=30, station="B")
    assert h["streams"][0]["coverage"]["gaps_s"] == [[75, 210]]
    assert h["coverage"]["gaps_s"] == [[75, 150]]
    put(original, dict(raw, object_id="other"))
    with pytest.raises(ValueError, match="match"):
        history(root, gap_s=30, original=original)


def test_plain_filter_without_command_schedule(tmp_path):
    raw = problem(fault="quiet")
    del raw["maneuver_control"]
    r = run_continuous_tracking_od(raw, tmp_path)
    h = history(tmp_path, solution="smoothed", detail=True, gap_s=30)
    assert h["samples"][0]["conditioned_through_s"] == r["records"][-1]["time_s"]
    assert h["samples"][0]["covariance"] == r["records"][0]["smoothed_covariance"]


def test_context_catalog_and_trajectory(tmp_path):
    from sim.data_io.api import encode_data
    from sim.data_io.catalog import encode_catalog, parse_catalog
    from sim.data_io.contracts import AttitudeHistory, Trajectory
    from sim.data_io.time import parse_time

    epoch = parse_time("2024-01-01T00:00:00")
    arc = Trajectory(
        "SAT",
        "EARTH",
        "EME2000",
        epoch,
        [0.0, 15.125],
        [[7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], [7000.0, 113.0, 0.0, 0.0, 7.5, 0.0]],
    )
    attitude = AttitudeHistory("SAT", "EME2000", "SC_BODY_1", epoch, [0.0, 15.125], [[1.0, 0.0, 0.0, 0.0]] * 2)
    for data, fmt in [(arc, "trajectory-json"), (attitude, "aem-kvn")]:
        (tmp_path / fmt).write_bytes(encode_data(data, format=fmt)[0])
    source = ROOT / "sim/interchange/examples/oel_sgp4_mean_elements_v3.omm"
    gp = parse_catalog(source.read_text(), format="omm-kvn")
    (tmp_path / "example.gp.json").write_bytes(encode_catalog(gp, format="gp-json"))
    (tmp_path / "example.gp.csv").write_bytes(encode_catalog(gp, format="gp-csv"))
    (tmp_path / "example.omm.xml").write_bytes(encode_data(gp, format="omm-xml")[0])
    by = {r["name"]: r for r in inventory(tmp_path, gap_s=15)["sources"]}
    assert by["trajectory-json"]["coverage"]["gaps_s"] == [[0.0, 15.125]]
    assert by["aem-kvn"]["coverage"]["last_s"] == 15.125
    for ext in ("gp.json", "gp.csv", "omm.xml"):
        assert by["example." + ext]["entries"][0]["theory"] == "SGP4"


def test_late_revision_and_inferred_event(tmp_path):
    from sim.pro_tracking_od.continuous import revise_continuous_tracking_od

    raw = problem(fault="impulse")
    old = dict(raw, measurements=[r for r in raw["measurements"] if r["measurement_id"] != "A-180"])
    run_continuous_tracking_od(old, tmp_path)
    first = history(tmp_path, gap_s=30, detail=True)
    raw["maneuver_control"]["commands"] = [
        dict(id="candidate", origin="inferred", time_s=180.0, delta_v_eci_km_s=[-0.002, 0.001, 0.001])
    ]
    revise_continuous_tracking_od(
        raw, tmp_path, parent_sha256=first["source_sha256"], reason="late reading and reviewed event"
    )
    last = history(tmp_path, gap_s=30, detail=True)
    assert last["parent"] == first["source_sha256"]
    assert [r["kind"] for r in last["events"]] == ["inferred_event"]
    assert len(last["measurements"]) == len(first["measurements"]) + 1
    assert last["samples"][:8] == first["samples"][:8]
    assert history(tmp_path, gap_s=30, index=0, detail=True) == first
