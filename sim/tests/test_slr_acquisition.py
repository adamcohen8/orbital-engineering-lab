"""Visible cold-start laser arc and physical rejection controls."""

from __future__ import annotations

import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sim.dynamics.orbit.tle import parse_tle_lines, tle_to_rv_eci_ogp
from sim.estimation.batch_least_squares import solve_batch_least_squares
from sim.estimation.parameters import EstimatedParameter, ParameterSet
from sim.estimation.slr_od import _slr_residual_records
from sim.pro_tracking_od.batch import fit_tracking_batch
from sim.pro_tracking_od.continuous import (
    dynamics_from_scenario,
    replay_continuous_tracking_od,
    run_continuous_tracking_od,
    validate_problem,
)
from sim.pro_tracking_od.slr_inputs import prepare_slr_rows

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"
# The offline gate imports the installed runtime with only stdlib and site-packages.
visible_problem = runpy.run_path(str(EXAMPLES / "visible_laser.py"))["visible_problem"]


def truth_states(problem, groups):
    # Reconstruct the independently seeded, finer-step trajectory only for scoring.
    tle = parse_tle_lines(**problem["scenario"]["objects"][problem["object_id"]]["initial_state"]["tle"])
    perturbed = replace(tle, mean_anomaly_deg=tle.mean_anomaly_deg + 0.1)
    state = np.concatenate(tle_to_rv_eci_ogp(perturbed))
    truth = dynamics_from_scenario(problem["scenario"], problem["object_id"], step_s=1.0)
    t = 0.0
    for group in groups:
        state = truth.propagate_mean(state, t, group["time_s"] - t)
        t = group["time_s"]
        yield state


def test_visible_arc_from_template(tmp_path):
    raw = visible_problem()
    report = run_continuous_tracking_od(raw, tmp_path / "run")
    assert replay_continuous_tracking_od(tmp_path / "run", tmp_path / "replay")["status"] == "replay_verified"
    assert report["slr_visibility"]["normal_points"] == 28
    assert report["slr_visibility"]["below_horizon"] == 0
    acq = report["slr_acquisition"]
    batch = acq["batch"]
    assert batch["success"] and batch["nfev"] <= 40
    assert batch["observability"]["data_rank"] == 6
    assert batch["observability"]["data_condition_number"] < 40
    assert not batch["covariance_evidence"]["prior_information_included"]
    assert acq["degrees_of_freedom"] == 2 and acq["fit_chi_square"] < acq["threshold"]
    assert batch["measurement_evidence"]["holdout"] == []
    assert report["accepted_count"] == 4 and report["rejected_count"] == 0
    assert not any(r["assimilated"] for r in report["holdout"])
    fit = batch["measurement_evidence"]["fit"]
    updates = report["measurement_evidence"]["prior"]
    hold = report["measurement_evidence"]["holdout"]
    assert [len(part) for part in (fit, updates, hold)] == [4, 4, 6]
    records = [r for g in fit + updates + hold for r in g["records"]]
    assert [r["measurement_id"] for r in records] == [r["measurement_id"] for r in raw["measurements"]]
    assert min(r["events"][key] for r in records for key in ("transmit_elevation_deg", "receive_elevation_deg")) > 13
    _, groups, dynamics, model, _ = validate_problem(raw)
    truth = list(truth_states(raw, groups))
    assert np.linalg.norm((truth[0] - raw["initial_state"])[:3]) > 11.0
    # The frozen bounce-tag CRD uses independent 80 ps draws, ordered by site.
    rng = np.random.default_rng(160)
    # Reconstruct the original source with its historical station clock.
    # Production predictions above use continuous station offsets. Test their
    # timing separately against independent light cones, not this generator.
    from unittest.mock import patch

    from sim import slr_tracking

    rotation = slr_tracking.slr_station_rotation

    def fixture_clock(*args, **kwargs):
        kwargs["relative_time"] = False
        return rotation(*args, **kwargs)

    signals = {}
    with patch.object(slr_tracking, "slr_station_rotation", fixture_clock):
        for g, x in zip(groups, truth, strict=True):
            for row in g["epoch_rows"]:
                signals[row["measurement_id"]] = model.simulate(row, x)[0]
    for row in sorted(raw["measurements"], key=lambda r: r["measurement_id"]):
        expected = signals[row["measurement_id"]] + rng.normal() * 80e-12
        assert row["observed_time_of_flight_s"] == pytest.approx(expected, abs=2e-14)
        assert row["sigma_time_of_flight_s"] == pytest.approx(80e-12, abs=1e-20)
    # Propagate the full covariance through the gap in one call. No repeated
    # measurement update or reset to the nominal template covariance is needed.
    state, phi, _ = dynamics.predict(np.array(batch["values"]), 0.0, groups[4]["time_s"])
    first = report["records"][0]
    np.testing.assert_allclose(first["predicted_state"], state, atol=1e-7, rtol=0)
    np.testing.assert_allclose(
        first["predicted_covariance"], phi @ batch["data_covariance"] @ phi.T, rtol=2e-4, atol=1e-18
    )
    assert np.linalg.norm((np.array(batch["values"]) - truth[0])[:3]) < 0.0001
    for h, x in zip(report["holdout"], truth[8:], strict=True):
        np.linalg.cholesky(h["covariance"])
        assert np.linalg.norm((h["state"] - x)[:3]) < 0.0001
        assert h["nis"] < h["nis_threshold"]
    assert np.sqrt(np.mean(np.square([r["innovation"] for r in hold]))) < 0.00004
    # An independent all-fit batch from the same template is a comparator only.
    comparison = fit_tracking_batch(raw)
    assert comparison["success"]
    np.testing.assert_allclose(
        [r["predicted"] for r in hold],
        [r["predicted"] for r in comparison["measurement_evidence"]["holdout"]],
        atol=1e-6,
        rtol=0,
    )


def test_legacy_laser_template_is_below_horizon(tmp_path):
    cfg = json.loads((EXAMPLES / "synthetic_problem.json").read_text())
    data = prepare_slr_rows(EXAMPLES / cfg["crd_path"], cfg["station_catalog"], sigma_floor_ps=50.0)
    raw = visible_problem()
    raw.pop("slr_acquisition")
    raw.update(measurements=data["rows"], sources=[data["source"]], slr_min_elevation_deg=0.0)
    _, groups, _, model, _ = validate_problem(raw)
    with pytest.raises(ValueError, match="SLR elevation mask failed"):
        run_continuous_tracking_od(raw, tmp_path / "invalid")
    raw.pop("slr_min_elevation_deg")
    diagnostic = run_continuous_tracking_od(raw, tmp_path / "review")
    assert diagnostic["slr_visibility"]["below_horizon"] == 14
    assert diagnostic["quality_gates"]["evidence_status"] == "review_required"
    tle = parse_tle_lines(**cfg["template_tle"])
    for group in groups:
        tag = group["epoch_rows"][0]["time_jd_utc"]
        state = np.concatenate(tle_to_rv_eci_ogp(tle, target_jd_utc=tag))
        result = model.inspect(group, state)
        assert not result["valid"] and "elevation mask failed" in result["rejection_reason"]


def test_acquisition_rejects_weak_or_inconsistent_fit(tmp_path):
    raw = visible_problem()
    raw["slr_acquisition"]["max_condition_number"] = 2.0
    with pytest.raises(ValueError, match="condition limit"):
        run_continuous_tracking_od(raw, tmp_path / "weak")
    raw = visible_problem()
    raw["slr_acquisition"]["epochs"] = 6
    with pytest.raises(ValueError, match="three fit epochs"):
        validate_problem(raw)
    raw["slr_acquisition"]["epochs"] = 3
    with pytest.raises(ValueError, match="more than six"):
        validate_problem(raw)
    raw = visible_problem()
    raw.pop("slr_min_elevation_deg")
    with pytest.raises(ValueError, match="explicit"):
        validate_problem(raw)
    with pytest.raises(ValueError, match="acquisition residuals"):
        run_continuous_tracking_od(changed_case(tmp_path, 0), tmp_path / "corrupt")


def changed_case(tmp_path, index):
    lines = (EXAMPLES / "synthetic_visible.np2").read_text().splitlines()
    k = [i for i, line in enumerate(lines) if line.startswith("11 ")][index]
    fields = lines[k].split()
    fields[2] = str(float(fields[2]) + 1e-8)
    lines[k] = " ".join(fields)
    changed = tmp_path / "changed.np2"
    changed.write_text("\n".join(lines) + "\n")
    return visible_problem(changed)


def test_holdout_cannot_seed_acquisition(tmp_path):
    a = run_continuous_tracking_od(visible_problem(), tmp_path / "original")
    b = run_continuous_tracking_od(changed_case(tmp_path, -1), tmp_path / "edited")
    for field in ("first_filter_state", "first_filter_covariance"):
        assert a["slr_acquisition"][field] == b["slr_acquisition"][field]
    assert a["records"] == b["records"]
    final, edited = a["holdout"][-1], b["holdout"][-1]
    assert final["state"] == edited["state"] and final["covariance"] == edited["covariance"]
    assert final["innovation"] != edited["innovation"]


def test_legacy_phase_diagnostic_is_not_a_six_state_solution():
    """A fit-only scalar OGP correction isolates the old fixture's initialization error."""
    cfg = json.loads((EXAMPLES / "synthetic_problem.json").read_text())
    rows = prepare_slr_rows(EXAMPLES / cfg["crd_path"], cfg["station_catalog"], sigma_floor_ps=50.0)["rows"]
    tle = parse_tle_lines(**cfg["template_tle"])

    def residual(offset, observations, partition):
        candidate = replace(tle, mean_anomaly_deg=tle.mean_anomaly_deg + offset)
        records = _slr_residual_records(
            candidate,
            observations,
            parameter_values={},
            frame_transform="teme_to_eci_iau80",
            frame_model="simple",
            eop_path=None,
            partition=partition,
        )
        return np.array([r["residual_m"] for r in records])

    fit = solve_batch_least_squares(
        ParameterSet([EstimatedParameter("phase_offset", 0.0, unit="deg")]),
        lambda x: residual(x[0], rows[:8], "fit"),
        max_nfev=40,
    )
    assert fit.success and fit.x_native[0] == pytest.approx(0.1, abs=1e-6)
    for name, subset in (("fit", rows[:8]), ("validation", rows[8:11]), ("holdout", rows[11:])):
        assert np.sqrt(np.mean(residual(fit.x_native[0], subset, name) ** 2)) < 0.01


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_legacy_slr_residual_owner_retains_sub_jd_epoch_offset(monkeypatch, backend):
    from collections import OrderedDict

    import sim.estimation.slr_od as owner

    cfg = json.loads((EXAMPLES / "synthetic_problem.json").read_text())
    tle = parse_tle_lines(**cfg["template_tle"])
    epoch = tle.epoch_jd_utc
    cache = OrderedDict()
    at_epoch = owner._ogp_state_at_jd_factory(
        tle, frame_transform="teme_to_eci_iau80", state_cache=cache, numeric_backend=backend,
    )(epoch)
    captured = {}

    def predict(**kwargs):
        captured["epoch_offset_s"] = kwargs.get("epoch_offset_s")
        callback = kwargs.get("state_at_offset_s")
        if callback is not None:
            captured["position"] = callback(0.0)[:3]
        return {
            "predicted_two_way_range_km": 7000.0,
            "predicted_time_of_flight_s": 2.0 * 7000.0 / owner.C_LIGHT_KM_S,
            "outbound_light_time_s": 0.02,
            "inbound_light_time_s": 0.02,
        }

    monkeypatch.setattr(owner, "predict_slr_two_way_time_of_flight_s", predict)
    row = {
        "measurement_id": "slr:0",
        "station_id": "THTL",
        "time_jd_utc": epoch,
        "epoch_offset_s": 2.0e-6,
        "epoch_event": 2,
        "station_metadata": {"ecef_km": [6378.137, 0.0, 0.0]},
        "observed_time_of_flight_s": 2.0 * 7000.0 / owner.C_LIGHT_KM_S,
        "sigma_range_km": 0.001,
        "correction_flags": {},
    }
    records = owner._slr_residual_records(
        tle, [row], parameter_values={}, frame_transform="teme_to_eci_iau80", state_cache=cache,
        frame_model="simple", eop_path=None, partition="fit", numeric_backend=backend,
    )

    assert captured["epoch_offset_s"] == pytest.approx(2.0e-6)
    assert epoch + 2.0e-6 / 86400.0 == epoch
    np.testing.assert_allclose(captured["position"] - at_epoch[:3], at_epoch[3:] * 2.0e-6, rtol=0, atol=2e-8)
    assert records[0]["residual_km"] == pytest.approx(0.0)


def test_direct_template_filter_fails_acquisition_review(tmp_path):
    raw = visible_problem()
    raw.pop("slr_acquisition")
    control = run_continuous_tracking_od(raw, tmp_path / "direct")
    assert control["slr_visibility"]["below_horizon"] == 0
    assert control["accepted_count"] < 3
    assert control["quality_gates"]["evidence_status"] == "review_required"


def test_acquisition_survives_closed_epoch_append(tmp_path):
    raw = visible_problem()
    prefix = dict(raw, measurements=raw["measurements"][:16], closed_through_s=raw["measurements"][15]["time_s"])
    first = run_continuous_tracking_od(prefix, tmp_path / "ledger")
    appended = run_continuous_tracking_od(
        dict(raw, measurements=raw["measurements"][16:]), tmp_path / "ledger", append=True
    )
    assert first["slr_acquisition"] == appended["slr_acquisition"]
    assert first["records"] == appended["records"]
    assert len(appended["holdout"]) == 6
    assert replay_continuous_tracking_od(tmp_path / "ledger", tmp_path / "replay")["status"] == "replay_verified"
