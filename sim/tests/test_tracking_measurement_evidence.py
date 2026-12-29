"""Open tracking examples and independent physical measurement checks."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from sim.estimation.augmented_dynamics import AugmentedParameter
from sim.estimation.tracking_measurements import TrackingMeasurementModel
from sim.pro_tracking_od.batch import fit_tracking_batch
from sim.pro_tracking_od.continuous import replay_continuous_tracking_od, run_continuous_tracking_od, validate_problem
from sim.pro_tracking_od.slr_inputs import prepare_slr_rows
from sim.tests.test_ccsds_tdm_tracking_od import PROBLEM, TDM, _station_mapping
from sim.tests.test_continuous_tracking_od import dynamics, problem, slr_row
from sim.tracking_data import prepare_reduced_tdm_rows

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"
C = 299792.458
STATE = np.array([7000.0, 3.0, 10.0, 0.1, 7.5, 0.0])


def reduced(path=TDM, **options):
    return prepare_reduced_tdm_rows(
        path,
        stations=_station_mapping(),
        measurement_semantics="reduced_geometric",
        inertial_frame="EME2000",
        angle_sigma_deg=0.005,
        range_sigma_km=0.01,
        **options,
    )


def migrated(kind):
    raw = problem()
    if kind == "ground":
        cfg = json.loads(PROBLEM.read_text())
        data = reduced(expected_object_id=cfg["object_id"])
        state = cfg["initial_state_eci_km_km_s"]
        fit = 420.0
    else:
        cfg = json.loads((EXAMPLES / "synthetic_problem.json").read_text())
        data = prepare_slr_rows(EXAMPLES / cfg["crd_path"], cfg["station_catalog"], sigma_floor_ps=667128.0)
        # Open fit-only state from the legacy laser example, with the 80-evaluation cap.
        state = [
            -3884.73748525282,
            1978.0509125163733,
            5200.080952115011,
            -4.741431495080642,
            -5.883592957013252,
            -1.2967477254792759,
        ]
        fit = 750.0
    rows = data["rows"]
    start = data["epoch_jd_utc"]
    raw["scenario"]["simulator"].update(initial_jd_utc=start, duration_s=1400.0)
    objects = raw["scenario"]["objects"]
    objects[cfg["object_id"]] = objects.pop("target")
    raw.update(
        initial_state=state,
        object_id=cfg["object_id"],
        epoch_jd_utc=start,
        initial_covariance=np.diag([1.0] * 3 + [1e-6] * 3).tolist(),
        fit_through_s=fit,
        closed_through_s=rows[-1]["time_s"],
        measurements=rows,
        sources=[data["source"]],
        acceleration_spectral_density=[0.0] * 3,
    )
    return raw


@pytest.mark.parametrize(
    "kind,prior,final_variance,nis",
    [
        ("ground", [180.0193099581491, 18.481523782034927, 1251.4049874977359], 0.00862336728, 0.01846022008088),
        # Relative station offsets retain the sub-JD rotation on both legs.
        ("slr", [2951.6612081555077], 1.31683844, 2.64622887063),
    ],
)
def test_open_tracking_migration(kind, prior, final_variance, nis, tmp_path):
    raw = migrated(kind)
    _, groups, _, model, _ = validate_problem(raw)
    state = np.array(raw["initial_state"])
    evidence = model.evaluate(groups[0], state)
    np.testing.assert_allclose(evidence["predicted"], prior, rtol=0, atol=1e-8)
    assert model.simulate(groups[0], state) == evidence["native_predicted"]
    json.dumps(evidence, allow_nan=False)
    row = evidence["records"][0]
    assert row["source_sha256"] == raw["sources"][0]["sha256"]
    assert row["record_sha256"] == raw["measurements"][0]["record_sha256"]
    if kind == "slr":
        assert row["signal"]["configuration_id"] == "std" and row["epoch"]["event"] == "bounce"
        assert row["source_record"]["time_of_flight_s"] == evidence["native_observed"][0]
        assert np.sqrt(evidence["native_covariance"][0][0]) == pytest.approx(667128e-12)
    else:
        assert row["participants"] == ["OEL-SAT", "OEL-STATION"]
        assert row["source_record_ids"] == [0, 1, 2]
        assert row["source_record"][-1]["value"] == row["native_observed"][-1]
        assert row["quality"]["quality_flags"]["data_quality"] == "VALIDATED"
        assert row["source_metadata"]["CORRECTIONS_APPLIED"] == "YES"
    filt = run_continuous_tracking_od(raw, tmp_path / "seq")
    assert replay_continuous_tracking_od(tmp_path / "seq", tmp_path / "fresh")["status"] == "replay_verified"
    assert [r["decision"] for r in filt["measurement_evidence"]["prior"]] == ["accepted"] * 8
    assert filt["records"][-1]["filtered_covariance"][0][0] == pytest.approx(final_variance, rel=2e-5)
    assert filt["holdout"][-1]["nis"] == pytest.approx(nis, rel=2e-4)
    for past, detail in zip(filt["holdout"], filt["measurement_evidence"]["holdout"], strict=True):
        assert detail["decision"] == "withheld" and detail["innovation"] == past["innovation"]
        assert not past["assimilated"]
    batch = fit_tracking_batch(raw, max_nfev=600)
    assert batch["success"]
    # Independently re-whiten post-fit innovations. The laser arc is poorly conditioned.
    values = batch["measurement_evidence"]
    assert len(values["fit"]) == 8 and len(values["holdout"]) == len(groups) - 8
    white = np.concatenate(
        [np.linalg.solve(np.linalg.cholesky(v["covariance"]), v["innovation"]) for v in values["fit"]]
    )
    np.testing.assert_allclose(white, batch["residual"][: len(white)], atol=1e-8)
    assert np.linalg.norm(white) < (0.001 if kind == "ground" else 0.1)


def test_direct_time_of_flight_sign_motion_and_units():
    row = slr_row()
    row["epoch_event"] = 1
    row["station_metadata"].update(
        reference_epoch_jd_utc=row["time_jd_utc"] - 365.25, velocity_ecef_km_year=[0.001, 0.003, 0.0]
    )
    row["corrections"]["instrument"] = dict(status="model", source_sha256="a" * 64, one_way_equivalent_km=-0.002)
    model = TrackingMeasurementModel(dynamics())
    result = model.evaluate(row, STATE)
    events = result["records"][0]["events"]
    assert events["transmit_s"] < events["bounce_s"] == 0 < events["receive_s"]
    # Simple GMST, independent rotating site positions. At a bounce tag the
    # known target position serves both legs with no orbit interpolation.
    t = (row["time_jd_utc"] - 2451545.0) / 36525
    theta = np.deg2rad(
        (280.46061837 + 360.98564736629 * (row["time_jd_utc"] - 2451545.0) + 0.000387933 * t * t - t**3 / 38710000)
        % 360
    )
    for name in ("transmit", "receive"):
        dt = events[name + "_s"]
        a = theta + dt * 7.2921158553e-5
        station = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ [6378.138, 0.003, 0.0]
        assert abs(dt) == pytest.approx(np.linalg.norm(STATE[:3] - station) / C, abs=1.0e-10)
    expected = events["receive_s"] - events["transmit_s"] - 0.004 / C
    assert result["native_predicted"][0] == pytest.approx(expected, abs=1e-13)
    assert result["native_innovation"][0] == pytest.approx(0.01 - expected, abs=1e-13)
    assert result["native_covariance"][0][0] == pytest.approx((0.002 / C) ** 2, rel=1e-12, abs=0.0)
    term = next(x for x in result["records"][0]["corrections"] if x["name"] == "instrument")
    assert term["sign"] == -1 and term["value"] == -0.002 and term["units"] == "km"


@pytest.mark.parametrize("kind", ["ground", "slr"])
def test_independent_directional_derivative_and_shared_slots(kind):
    row = migrated(kind)["measurements"][0]
    params = [
        AugmentedParameter(name, name, unit, step, station_id=row["station_id"])
        for name, unit, step in (("range_bias", "km", 1e-4), ("clock_offset", "s", 0.002))
    ]
    m = TrackingMeasurementModel(dynamics(params))
    x = np.r_[STATE, 0.003, 0.02]
    result = m.evaluate(row, x)
    assert set(result["records"][0]["dependencies"]) == {"range_bias", "clock_offset"}
    direction = np.array([0.4, 0.2, 0.3, 0.02, 0.04, 0.01, 0.25, 0.5])
    expected = np.array(result["native_jacobian"]) @ direction
    for h in (0.02, 0.01, 0.005):

        def observed(delta):
            return np.array(m.simulate(row, x + delta * direction))

        # Four-point stencil, independent of the componentwise two-point Jacobian.
        check = (observed(-2 * h) - 8 * observed(-h) + 8 * observed(h) - observed(2 * h)) / (12 * h)
        np.testing.assert_allclose(check, expected, rtol=2e-5, atol=1e-10)


def test_correlated_epoch_retains_order_and_native_cross_terms():
    m = TrackingMeasurementModel(dynamics())
    first = slr_row()
    second = copy.deepcopy(first)
    second.update(measurement_id="second", station_id="B", sigma_range_km=0.002)
    group = dict(time_s=0.0, epoch_rows=[first, second], epoch_covariance=[[1e-6, 4e-7], [4e-7, 4e-6]])
    result = m.evaluate(group, STATE)
    assert [r[0] for r in result["order"]] == ["slr-1", "second"]
    np.testing.assert_allclose(result["native_covariance"], np.array(group["epoch_covariance"]) * (2 / C) ** 2, atol=0)
    second["time_jd_utc"] += 1
    with pytest.raises(ValueError, match="absolute epoch"):
        m(group, STATE)
    second["time_jd_utc"] = first["time_jd_utc"]
    first["inertial_frame"] = "GCRF"
    second["inertial_frame"] = "EME2000"
    with pytest.raises(ValueError, match="frames"):
        m(group, STATE)
    second.update(inertial_frame="GCRF", time_s=0.5)
    with pytest.raises(ValueError, match="common epoch"):
        m(group, STATE)


def test_rejected_data_remains_inspectable():
    m = TrackingMeasurementModel(dynamics())
    for edit in ("status", "duplicate", "flags", "event", "terms", "raw", "interval"):
        row = slr_row()
        if edit == "status":
            row["corrections"]["instrument"]["status"] = "unknown"
        elif edit == "duplicate":
            row["corrections"]["instrument"]["one_way_equivalent_km"] = 0.001
        elif edit == "flags":
            row["correction_flags"]["station_system_delay_applied"] = True
            row["corrections"]["instrument"].update(status="model", one_way_equivalent_km=0.001)
        elif edit == "event":
            row["epoch_event"] = True
        elif edit == "terms":
            row["corrections"]["unknown"] = {"status": "model"}
        elif edit == "raw":
            row.update(kind="DOPPLER_COUNT", reference_frequency_hz=1e9, integration_interval_s=60.0)
        else:
            row["observed_time_of_flight_s"] = -1
        snapshot = copy.deepcopy(row)
        rejection = m.inspect(row, STATE)
        assert not rejection["valid"] and rejection["rejection_reason"] and rejection["input"] == snapshot
        with pytest.raises(ValueError):
            m(row, STATE)


def test_file_and_record_mutation(tmp_path):
    raw = migrated("ground")
    row = raw["measurements"][0]
    row["station"]["lat_deg"] += 1
    with pytest.raises(ValueError, match="digest"):
        validate_problem(raw)
    del row["record_sha256"]
    with pytest.raises(ValueError, match="digest"):
        validate_problem(raw)
    path = tmp_path / "copied.tdm"
    path.write_bytes(TDM.read_bytes())
    raw = migrated("ground")
    raw["sources"][0]["path"] = str(path)
    validate_problem(raw)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="receipt"):
        validate_problem(raw)


def test_angle_wrap_and_station_bias():
    row = dict(
        kind="optical",
        measurement_id="r",
        measurement_semantics="reduced_geometric",
        time_s=0.0,
        time_jd_utc=2459580.5,
        observer_eci_km=[0.0] * 3,
        ra_deg=359.999,
        dec_deg=0.0,
        angular_covariance_deg2=np.eye(2).tolist(),
    )
    m = TrackingMeasurementModel(dynamics())
    result = m.evaluate(row, np.array([7000.0, 0.0, 0.0, 0.0, 7.0, 0.0]))
    assert result["innovation"][0] == pytest.approx(-0.001)
    assert result["jacobian"][0][1] == pytest.approx(180 / np.pi / 7000.0, rel=1e-5)


def test_utc_rollover_and_leap_tag(tmp_path):
    # The normalized transport preserves TAI separation even across a leap.
    # The scalar-JD Earth frame must decline the leap itself.
    def arc(first, second):
        header = TDM.read_text().split("DATA_START")[0]
        header = header.replace("2000-01-01T12:00:00Z", first).replace("2000-01-01T12:12:00Z", second)
        path = tmp_path / "midnight.tdm"
        path.write_text(header + "DATA_START\n" + f"RANGE = {first} 1000\nRANGE = {second} 1001\nDATA_STOP\n")
        return reduced(path)["rows"]

    assert arc("2016-12-30T23:59:59Z", "2016-12-31T00:00:00Z")[1]["time_s"] == 1
    assert arc("2016-12-31T23:59:59Z", "2017-01-01T00:00:00Z")[1]["time_s"] == 2
    with pytest.raises(ValueError, match="leap"):
        arc("2016-12-31T23:59:60Z", "2017-01-01T00:00:00Z")


def test_event_crossing_and_nonconvergence(monkeypatch):
    from functools import partial

    from sim.estimation import tracking_measurements

    row = slr_row()
    row.update(epoch_event=2)
    m = TrackingMeasurementModel(dynamics(events=[dict(time_s=0.001, parameters={})]))
    with pytest.raises(ValueError, match="crosses"):
        m(row, STATE)
    original = tracking_measurements.predict_slr_two_way_time_of_flight_s
    monkeypatch.setattr(
        tracking_measurements, "predict_slr_two_way_time_of_flight_s", partial(original, max_iterations=1)
    )
    result = TrackingMeasurementModel(dynamics()).inspect(row, STATE)
    assert not result["valid"] and "did not converge" in result["rejection_reason"]


def test_raw_count_preserved_without_reduction():
    from sim.data_io.tracking import parse_tracking

    source = """CCSDS_TDM_VERS = 2.0
CREATION_DATE = 2024-01-01T00:00:00
ORIGINATOR = OEL
META_START
TIME_SYSTEM = UTC
PARTICIPANT_1 = STATION
PARTICIPANT_2 = SAT
MODE = SEQUENTIAL
PATH = 2,1
INTEGRATION_INTERVAL = 10
TIMETAG_REF = RECEIVE
META_STOP
DATA_START
DOPPLER_COUNT = 2024-01-01T00:00:00 -25.0
DATA_STOP
"""
    segment = parse_tracking(source).segments[0]
    assert not segment["instantaneous_od_ready"]
    result = TrackingMeasurementModel(dynamics()).inspect(segment, STATE)
    assert not result["valid"] and result["input"]["observations"][0]["value"] == -25.0
    assert result["input"]["metadata"]["INTEGRATION_INTERVAL"] == "10"
    assert "dedicated measurement model" in result["rejection_reason"]


def test_model_rejects_changed_epoch_or_invalid_units():
    row = slr_row()
    model = TrackingMeasurementModel(dynamics())
    for change in (
        dict(units=["m"]),
        dict(time_system="TT"),
        dict(clock_offset_s=0.001),
        dict(integration_interval_s=10.0),
        dict(observed_two_way_range_km=10.0),
    ):
        assert not model.inspect({**row, **change}, STATE)["valid"]


def test_measurement_edit_is_held_out_of_estimation(tmp_path):
    raw = migrated("ground")
    # Alter a withheld input in a separately normalized source.
    start = TDM.read_text()
    last = [s for s in start.splitlines() if s.startswith("RANGE =")][-1]
    changed = tmp_path / "changed.tdm"
    changed.write_text(start.replace(last, last.rsplit(" ", 1)[0] + " 8000.0"))
    replacement = reduced(changed)
    edited = dict(raw, measurements=replacement["rows"], sources=[replacement["source"]])
    before, after = [fit_tracking_batch(case) for case in (raw, edited)]
    assert before["values"] == after["values"] and before["covariance"] == after["covariance"]
    first, last = [x["measurement_evidence"]["holdout"][-1] for x in (before, after)]
    assert first["predicted"] == last["predicted"] and first["innovation"] != last["innovation"]
    # A contaminated fit epoch should be visible as a gate rejection.
    line = [s for s in start.splitlines() if s.startswith("RANGE =")][2]
    changed.write_text(start.replace(line, line.rsplit(" ", 1)[0] + " 8000.0"))
    bad = reduced(changed)
    report = run_continuous_tracking_od(dict(raw, measurements=bad["rows"], sources=[bad["source"]]), tmp_path / "gate")
    assert [v["decision"] for v in report["measurement_evidence"]["prior"]].count("rejected") == 1
    assert not report["records"][2]["measurement_accepted"]


def test_crd_leap_is_not_aliased_to_midnight(tmp_path):
    cfg = json.loads((EXAMPLES / "synthetic_problem.json").read_text())
    source = (EXAMPLES / cfg["crd_path"]).read_text()
    path = tmp_path / "leap.np2"
    for changed in (
        source.replace("11 0.0000000 ", "11 86400.0000000 "),
        source.replace("2024 01 01 00 00 0 2024 01 01", "2016 12 31 23 59 0 2017 01 01"),
    ):
        assert changed != source
        path.write_text(changed)
        with pytest.raises(ValueError, match="leap"):
            prepare_slr_rows(path, cfg["station_catalog"])


@pytest.mark.parametrize(
    "header, first, last, epoch",
    [
        ("2017 01 01 00 00 0 2017 01 01 00 21 40", "86399", "100", None),
        ("2017 01 01 00 00 0 2017 01 01 00 21 40", "86399.9999999", "100", None),
        ("2016 12 31 23 59 0 2016 12 31 23 59 59", "86395", "3", None),
        ("2016 12 31 23 59 0 2016 12 31 23 59 59", "86395", "86399.9999999", None),
        ("2017 01 01 00 00 0 2017 01 01 00 21 40", "0", "100", np.nextafter(2457754.5, -np.inf)),
        ("2016 12 31 23 59 0 2016 12 31 23 59 59", "86395", "86399", 2457754.5),
    ],
)
def test_crd_leap_outside_session_header(tmp_path, header, first, last, epoch):
    cfg = json.loads((EXAMPLES / "synthetic_problem.json").read_text())
    lines = (EXAMPLES / cfg["crd_path"]).read_text().splitlines()
    lines[3] = f"H4 1 {header} 0 1 1 1 1 1 2 0"
    lines[4] = lines[4].replace("11 0.0000000 ", f"11 {first} ")
    lines[5] = lines[5].replace("11 100.0000000 ", f"11 {last} ")
    path = tmp_path / "pair.np2"
    path.write_text("\n".join(lines[:6] + lines[-2:]) + "\n")
    with pytest.raises(ValueError, match="Split CRD estimation arcs at UTC leap seconds"):
        prepare_slr_rows(path, cfg["station_catalog"], epoch_jd_utc=epoch)

    # Move the same arc one year later, across ordinary midnight.
    path.write_text(path.read_text().replace("2016 12 31", "2017 12 31").replace("2017 01 01", "2018 01 01"))
    ordinary_epoch = None if epoch is None else epoch + 365
    rows = prepare_slr_rows(path, cfg["station_catalog"], epoch_jd_utc=ordinary_epoch)["rows"]
    assert len(rows) == 2
    if epoch is None:
        assert rows[0]["time_s"] == 0.0
    else:
        assert rows[0]["time_s"] == (rows[0]["time_jd_utc"] - ordinary_epoch) * 86400
    elapsed = (float(last) - float(first)) % 86400
    assert rows[1]["time_s"] - rows[0]["time_s"] == pytest.approx(elapsed, abs=5e-5)


@pytest.mark.parametrize("speed", [-7.5, 7.5])
def test_equatorial_range_rate_is_clock_derivative(speed):
    # A J2000 equatorial site on inertial +X. The baseline is 800 km up
    # and 600 km east, so the line-of-sight projection is known exactly.
    station = dict(id="equator", lat_deg=0.0, lon_deg=79.53938163, alt_km=0.0)
    row = dict(
        kind="ground",
        measurement_id="equator-0",
        measurement_semantics="reduced_geometric",
        station=station,
        station_id=station["id"],
        time_s=0.0,
        time_jd_utc=2451545.0,
        components=["range_km", "range_rate_km_s"],
        values=dict(range_km=1000.0, range_rate_km_s=0.0),
        uncertainty={"matrix": np.eye(2).tolist()},
    )
    clock = AugmentedParameter("clock_offset", "clock_offset", "s", 0.002, station_id=station["id"])
    model = TrackingMeasurementModel(dynamics([clock]))
    radius = 6378.137
    state = np.array([radius + 800.0, 600.0, 0.0, 0.0, speed, 0.0, 0.0])
    result = model.evaluate(row, state)
    expected = 0.6 * (speed - radius * np.deg2rad(360.98564736629) / 86400.0)
    np.testing.assert_allclose(result["predicted"], [1000.0, expected], atol=1e-8, rtol=0)
    assert result["innovation"][1] == pytest.approx(-expected, abs=1e-8)
    assert result["jacobian"][0][-1] == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("fault", [{"observer_eci_km": [100.0]}, {"dec_deg": 120.0}])
@pytest.mark.parametrize("backend", ["python", "rust"])
def test_invalid_optical_geometry_is_rejected_before_prediction(fault, backend):
    model = TrackingMeasurementModel(dynamics())
    model.dynamics.propagator.numeric_backend = backend
    row = dict(
        kind="optical",
        measurement_id="optical",
        time_s=0.0,
        measurement_semantics="reduced_geometric",
        observer_eci_km=[0.0, 0.0, 0.0],
        ra_deg=0.0,
        dec_deg=0.0,
        angular_covariance_deg2=np.eye(2).tolist(),
    )
    with pytest.raises(ValueError, match="observer_eci_km|declination"):
        model({**row, **fault}, STATE, with_jacobian=False)
