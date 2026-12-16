"""Explicit precision-force selection and forecast projection through the receipt owner."""

from types import SimpleNamespace

import numpy as np
import pytest

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.estimation.precision_forces import precision_earth_orbit, sample_native
from sim.receipts.od_precision import forecast_rows, settings_for_arc

CTX = OrbitContext(mu_km3_s2=398600.4415, mass_kg=470.0, area_m2=1.5, cd=2.2, cr=1.3)


def test_explicit_force_identity(tmp_path):
    gravity = tmp_path / "field.txt"
    gravity.write_text("2 0 -4.841693259705e-04 0 0 0\n2 1 0 0 0 0\n2 2 2.4393e-06 -1.4002e-06 0 0\n")
    eop = tmp_path / "orientation"
    de = tmp_path / "ephemeris"
    eop.write_bytes(b"orientation")
    de.write_bytes(b"ephemeris")
    kwargs = dict(gravity_path=gravity, eop_path=eop, de440_path=de, context=CTX, degree=2, step_s=15.0)
    orbit = precision_earth_orbit(2457000.0, **kwargs)
    assert "drag_plugin" not in orbit.identity()["model"]["forces"]
    idx = dict(nrlmsise00_f107=120.0, nrlmsise00_f107a=130.0, nrlmsise00_ap=6.0)
    with_drag = precision_earth_orbit(2457000.0, **kwargs, weather=idx)
    assert "drag_plugin" in with_drag.identity()["model"]["forces"]
    assert with_drag.environment["atmosphere_model"] == "nrlmsise00"
    eop.write_bytes(b"other")
    assert orbit.identity() != precision_earth_orbit(2457000.0, **kwargs).identity()
    for update in [dict(weather={}), dict(order=3), dict(degree=3), dict(step_s=0)]:
        with pytest.raises(ValueError):
            precision_earth_orbit(2457000.0, **(kwargs | update))
    with pytest.raises(FileNotFoundError):
        precision_earth_orbit(2457000.0, **kwargs, ocean_path=tmp_path / "missing")


def test_no_implicit_force_fallback_or_competing_owners():
    opt = dict(gravity="g", eop="e", rotation_eop="r", de440="d", degree=2, step_s=15.0)
    settings = dict(precision_earth=opt, orbit_context=vars(CTX))
    with pytest.raises(ValueError, match="Competing"):
        settings_for_arc(settings | {"rotation": True}, {}, [], CTX)
    with pytest.raises(ValueError, match="fields"):
        settings_for_arc({"precision_earth": opt | {"step": 50}}, {}, [], CTX)
    with pytest.raises(ValueError, match="matching GPS"):
        settings_for_arc(settings, {}, [{"tag": 0.0}], CTX)


@pytest.mark.parametrize("times", [[1], [0], [2, 2], [4, 2], [np.nan], []])
def test_native_sampling_rejects_invalid_grid(times):
    fixed = SimpleNamespace(parameters=(), events=(), schedule=None, step_s=2.0)
    with pytest.raises(ValueError):
        sample_native(fixed, np.ones(6), times, origin_s=0.0)


def test_review_forecasts_use_cartesian_marginal_and_keep_future_separate():
    f = dict(
        forecast_origin_s=30.0, times_s=[35.0, 40.0], states=[list(range(8))] * 2, covariances=[np.eye(8).tolist()] * 2
    )
    rows = forecast_rows(f, "craft")
    assert [row["horizon_s"] for row in rows] == [5, 10]
    assert all(not row["measurement_assimilated"] and row["partition"] == "forecast" for row in rows)
    assert rows[0]["state"] == list(range(6))
    np.testing.assert_array_equal(rows[0]["covariance"], np.eye(6))


def test_history_query_uses_absolute_receiver_gps_and_keeps_formal_prediction(monkeypatch, tmp_path):
    from sim.receipts import od_precision, od_receiver_calibration

    rows = [{"tag": 1_100_000_000.0}]
    fit = {"records": [{"time_s": 60.0, "filtered_state": [1.0] * 8}], "precision_gnss": {}}
    monkeypatch.setattr(od_precision, "recover_precision_gnss", lambda *a, **k: fit)
    monkeypatch.setattr(od_precision, "sample_native", lambda *a, **k: np.zeros((1, 6)))

    def attach(forecast, model, history, **kwargs):
        assert forecast == {"forecast_origin_s": 1_100_000_060.0, "times_s": [1_100_003_660.0]}
        assert history[0]["issue_time_s"] < forecast["forecast_origin_s"]
        return {"receiver_calibration": {"model_sha256": "abc"}}

    monkeypatch.setattr(od_receiver_calibration, "apply_receiver_calibration_forecast", attach)
    sources = {"profile": tmp_path / "profile.json", "past": tmp_path / "past.json"}
    sources["profile"].write_text("{}")
    sources["past"].write_text('[{"issue_time_s":1099913660.0}]')
    settings = dict(
        precision_earth=dict(
            forecast_leads_s=[3600],
            receiver_calibration=dict(
                model="profile", history="past", source="test", issue_id="today", finite_training=True
            ),
        )
    )
    result = od_precision.run_precision(
        rows, None, None, None, None, settings, dict(fit_count=12, prior_eci=None), sources
    )
    prediction = result["precision_gnss"]["forecast"]
    assert prediction["times_s"] == [3660.0]
    assert prediction["receiver_calibration"]["model_sha256"] == "abc"
    sources["past"].write_text('[{"issue_time":"2010-01-01"}]')
    with pytest.raises(ValueError, match="numeric GPS"):
        od_precision.run_precision(rows, None, None, None, None, settings, dict(fit_count=12, prior_eci=None), sources)


def test_receipt_retains_all_requested_leads_separately_from_code_holdout(monkeypatch, tmp_path):
    from sim.receipts import od_precision, od_sequential

    receiver = tmp_path / "receiver.json"
    receiver.write_text("[{}, {}, {}, {}]")
    monkeypatch.setattr(od_sequential, "_gnss_product", lambda *a: None)
    monkeypatch.setattr(od_precision, "settings_for_arc", lambda *a: (None, None, None))
    forecast = dict(times_s=[20.0, 30.0], forecast_origin_s=10.0, states=[[1.0] * 6, [2.0] * 6])
    sample = dict(records=[{"time_s": 10.0}], holdout=[{"time_s": 11.0}], precision_gnss={"forecast": forecast})
    monkeypatch.setattr(od_precision, "run_precision", lambda *a: sample)
    report = od_sequential._run_gnss("gnss_code", {"fit_count": 3, "precision_earth": {}}, {"receiver": receiver}, {})
    assert [row["horizon_s"] for row in report["forecasts"]] == [10.0, 20.0]
    assert report["holdout"]["records"] == [{"time_s": 11.0}]


def test_code_link_review_separates_state_only_forecast_from_withheld_covariance():
    from sim.receipts.od_sequential import _precision_code_observations
    from sim.review.od_engineer import build_engineer_review, verify_engineer_review

    state = [7000, 0, 0, 0, 7, 0]
    terms = [dict(sv="G05", code_m=101, predicted_m=100, code_residual_m=1)]
    direct = dict(
        records=[dict(time_s=1, measurement_accepted=True), dict(time_s=2, measurement_accepted=False)],
        measurements=[dict(time_s=1, terms=terms), dict(time_s=2, terms=terms)],
        holdout=[dict(time_s=3, terms=terms, state=state, covariance=np.eye(6).tolist())],
    )
    rows = _precision_code_observations(direct)
    packet = build_engineer_review(
        dict(method="gnss_code", solver_report=direct, observations=rows, forecasts=[dict(time_s=90, state=state)])
    )
    data = verify_engineer_review(packet)
    assert data["measurement"]["decisions"] == {"accepted": 1, "rejected": 1, "withheld": 1}
    assert data["measurement"]["station_count"] == data["measurement"]["pass_count"] == 0
    assert data["forecast_rows"]["rows"][0]["time_s"] == 90
    assert not data["covariance_growth"]["forecast"]
    assert len(data["covariance_growth"]["holdout"]) == 1
