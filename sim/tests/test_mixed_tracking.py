"""Frozen synthetic controls for tracking edits, correlated observations and attribution."""

import copy
import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import block_diag

from sim.estimation.augmented_dynamics import AugmentedParameter
from sim.estimation.tracking_measurements import TrackingMeasurementModel
from sim.pro_slr_od.measurement_noise import SlrSessionNoise
from sim.pro_tracking_od.batch import compare_tracking_refits, fit_tracking_batch
from sim.pro_tracking_od.continuous import replay_continuous_tracking_od, run_continuous_tracking_od, validate_problem
from sim.pro_tracking_od.slr_inputs import bind_slr_session_noise
from sim.tests.test_continuous_tracking_od import dynamics, problem
from sim.tests.test_tracking_measurement_evidence import migrated

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"
mixed = runpy.run_path(str(EXAMPLES / "mixed_tracking.py"))["mixed_problem"]
radio = runpy.run_path(str(EXAMPLES / "radio_pass.py"))["radio_problem"]


@pytest.mark.parametrize("mode", ["code", "position"])
def test_joint_recovery_and_lineage(mode, tmp_path):
    raw = mixed(mode)
    fit = fit_tracking_batch(raw)
    assert fit["success"] and fit["observability"]["data_full_rank"]
    truth = [0.025, 0.00008] + ([120.0, 0.05] if mode == "code" else [])
    sigma = np.sqrt(np.diag(fit["covariance"]))[6:]
    assert np.all(np.abs(np.asarray(fit["values"][6:]) - truth) < 3 * sigma)
    assert np.max(np.abs(fit["residual"])) < 0.01
    assert len(fit["tracking_audit"]["rows"]) == len(raw["measurements"])
    if mode == "code":
        report = run_continuous_tracking_od(raw, tmp_path / "joint")
        assert report["accepted_count"] == 12 and report["identifiability"]["data_rank"] == 10
        assert abs(report["records"][-1]["filtered_state"][6] - 0.0338) < 1e-5
        replay_continuous_tracking_od(tmp_path / "joint", tmp_path / "replay")
        changed = copy.deepcopy(raw)
        for row in changed["measurements"]:
            if row["time_s"] > 110 and row["kind"] == "ground":
                row["values"].update(range_km=9000.0, elevation_deg=2.0)
        again = fit_tracking_batch(changed)
        for k in ("values", "residual", "covariance", "whitened_component_weights", "observability"):
            assert again[k] == fit[k]
        assert again["tracking_audit"]["fit"] == fit["tracking_audit"]["fit"]
        assert again["tracking_audit"]["holdout"] != fit["tracking_audit"]["holdout"]
        rerun = run_continuous_tracking_od(changed, tmp_path / "changed")
        assert report["records"] == rerun["records"]
    raw["measurements"].append(
        dict(raw["measurements"][0], measurement_id="alias", mode="position" if mode == "code" else "code")
    )
    with pytest.raises(ValueError, match="reuse GNSS"):
        validate_problem(raw)


def test_joint_weight_and_principal_submatrix():
    raw = mixed()
    # A, B, C, RX. Correlated noise on the two cameras and the range.
    _, groups, _, _, _ = validate_problem(raw)
    joint = np.array(groups[0]["epoch_covariance"])
    sig = np.sqrt(np.diag(joint))
    corr = np.eye(len(sig))
    corr[0, 2] = corr[2, 0] = 0.35
    corr[0, 4] = corr[4, 0] = -0.25
    raw["epoch_covariances"] = {"0": (corr * np.outer(sig, sig)).tolist()}
    raw["editing"]["rules"] = [
        dict(id="drop", match=dict(station_id="C", stop_s=0), action="exclude", reason="camera outage"),
        dict(
            id="low",
            match=dict(station_id="B", pass_id="early", signal_id="optical"),
            action="downweight",
            weight=0.25,
            reason="scatter",
        ),
    ]
    _, groups, _, _, _ = validate_problem(raw)
    expected = np.array(raw["epoch_covariances"]["0"])
    expected[2:4] *= 2
    expected[:, 2:4] *= 2
    indices = [0, 1, 2, 3, *range(6, len(sig))]
    expected = expected[np.ix_(indices, indices)]
    np.testing.assert_allclose(
        np.linalg.inv(groups[0]["epoch_covariance"]), np.linalg.inv(expected), rtol=0.01, atol=1e-10
    )
    raw["independent_measurements"] = False
    with pytest.raises(ValueError, match="independence"):
        validate_problem(raw)


def test_optical_geometry_and_omitted_station():
    raw = mixed()
    raw.update(
        measurements=[r for r in raw["measurements"] if r["kind"] == "optical"],
        parameters=[],
        initial_state=raw["initial_state"][:6],
        initial_covariance=np.array(raw["initial_covariance"])[:6, :6].tolist(),
    )
    comparison = compare_tracking_refits(raw, withhold=["B", "C"])
    assert comparison["trials"]["baseline"]["identifiable"]
    for station in ("B", "C"):
        trial = comparison["trials"]["without/" + station]
        assert not trial["identifiable"]
        assert len(trial["withheld"]) == 12
        assert max(abs(z) for values in trial["withheld"].values() for z in values) < 3
    assert comparison["attribution"] == "withheld"


def test_weak_parameter_with_prior():
    raw = problem()
    raw.update(
        acceleration_spectral_density=[0.0] * 3,
        parameters=[dict(kind="range_bias", name="absent", unit="km", step=0.001, station_id="X")],
        initial_state=raw["initial_state"] + [0.0],
        initial_covariance=block_diag(raw["initial_covariance"], 0.01).tolist(),
        batch_policy=dict(use_initial_prior=True),
    )
    obs = fit_tracking_batch(raw)["observability"]
    assert obs["data_rank"] == 6 and obs["augmented_rank"] == 7 and obs["parameters"][-1]["prior_dominated"]
    trial = compare_tracking_refits(raw, toggle_prior=True)
    assert trial["attribution"] == "withheld"
    assert trial["trials"]["prior_toggle"]["data_rank"] == 6


def test_pass_gate_policy_and_replay(tmp_path):
    raw = problem()
    raw["fit_through_s"] = 300.0
    rows = raw["measurements"]
    for i, r in enumerate(rows):
        r.update(pass_id="bad" if i in (2, 3) else "good", quality="flagged" if i == 3 else "normal")
        if i in (2, 3):
            r["vector"][0] += 4.0
    raw["editing"] = dict(
        rules=[
            dict(id="qa", match=dict(quality="flagged"), action="reject", reason="flag"),
            dict(id="side", match=dict(start_s=0.0, stop_s=0.0), action="predict_only", reason="review"),
            dict(id="retain", match=dict(measurement_id="pv-4"), action="keep", reason="verified"),
        ]
    )
    r = run_continuous_tracking_od(raw, tmp_path / "edited")
    a = r["tracking_audit"]
    assert [d["decision"] for d in a["rows"]] == [
        "predict_only",
        "accepted",
        "rejected",
        "reject",
        "accepted",
        "accepted",
        "withheld",
    ]
    assert a["fit"]["pass_id"]["bad"]["rejection_fraction"] == 1
    assert a["fit"]["pass_id"]["good"]["rejection_fraction"] == 0
    assert a["fit"]["first_discrepancy"] == "pv-2"
    assert all(not any(d["resulting_weight"]) for d in a["rows"] if d["decision"] != "accepted")
    assert r["identifiability"]["accepted_epochs"] == 3
    replay_continuous_tracking_od(tmp_path / "edited", tmp_path / "replayed")
    raw["editing"]["rules"][0]["reason"] = "new"
    with pytest.raises(ValueError, match="append cannot change"):
        run_continuous_tracking_od(raw, tmp_path / "edited", append=True)


def test_rejected_updates_carry_no_information_and_robust_is_separate(tmp_path):
    raw = problem()
    for row in raw["measurements"]:
        row["vector"][0] += 2.0
    r = run_continuous_tracking_od(raw, tmp_path / "none")
    assert r["identifiability"]["data_rank"] == 0 and not r["identifiability"]["parameter_claim_gate_passed"]
    raw = problem()
    raw["measurements"][2]["vector"][0] += 2.0
    raw.update(acceleration_spectral_density=[0.0] * 3, batch_policy=dict(robust_loss="soft_l1"))
    fit = fit_tracking_batch(raw)
    assert min(fit["whitened_component_weights"]) < 0.01
    assert fit["tracking_audit"]["rows"][2]["prefit"] == "keep"


def test_clock_drift_noise_and_pointing_pass():
    pars = [
        AugmentedParameter("offset", "clock_offset", "s", 1e-6, station_id="A"),
        AugmentedParameter(
            "rate", "clock_drift", "s/s", 1e-8, station_id="A", model="random_walk", spectral_density=1e-14
        ),
        AugmentedParameter("east", "ra_bias", "deg", 1e-6, station_id="B", pass_id="a", estimate=False),
        AugmentedParameter(
            "west", "ra_bias", "deg", 1e-6, station_id="B", pass_id="b", model="gauss_markov", correlation_time_s=10.0
        ),
    ]
    d = dynamics(pars)
    x = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0, 0.0, 1e-6, 0.1, -0.1])
    end, phi, q = d.predict(x, 0.0, 10.0)
    assert end[6] == pytest.approx(1e-5) and phi[6, 7] == pytest.approx(10.0)
    np.testing.assert_allclose(q[6:8, 6:8], np.array([[1000 / 3, 50], [50, 10]]) * 1e-14, rtol=1e-8)
    assert end[9] == pytest.approx(-0.1 / np.e)
    row = dict(
        kind="optical",
        measurement_id="east",
        station_id="B",
        time_s=0.0,
        pass_id="a",
        ra_deg=0.0,
        dec_deg=0.0,
        observer_eci_km=[0.0, 0.0, 0.0],
        measurement_semantics="reduced_geometric",
        angular_covariance_deg2=np.eye(2).tolist(),
    )
    value = TrackingMeasurementModel(d).evaluate(row, x)
    assert value["predicted"][0] == pytest.approx(0.1)
    assert value["jacobian"][0][-2:] == pytest.approx([1.0, 0.0])
    assert not d.update_mask(0.0)[-2]


@pytest.mark.parametrize("fault", ["interval", "bias"])
def test_radio_fault_alternatives(fault):
    raw = radio()
    raw.update(
        parameters=[dict(name="bias", kind="range_bias", unit="km", step=1e-5, station_id="B")],
        initial_state=raw["initial_state"] + [0.0],
        initial_covariance=block_diag(raw["initial_covariance"], 0.01).tolist(),
    )
    for row in raw["measurements"]:
        if fault == "interval" and row["observable"] == "doppler":
            row["integration_interval_s"] += 1.0
        if fault == "bias" and row["station_id"] == "B" and row["observable"] == "range":
            row["observed"] += 0.03
    trials = compare_tracking_refits(raw, fix=["bias"], interval_offsets_s=[-1])["trials"]
    best, other = ("baseline", "interval/-1") if fault == "bias" else ("interval/-1", "baseline")
    assert trials[best]["reference_marginal_rms"] < 0.001
    assert trials[other]["reference_marginal_rms"] > 10 and trials["fixed/bias"]["reference_marginal_rms"] > 2
    assert trials[best]["values"]["bias"] == pytest.approx(0.03 if fault == "bias" else 0.0, abs=1e-6)


def test_station_location_and_unexplained_change(tmp_path):
    raw = mixed()
    for row in raw["measurements"]:
        if row["kind"] == "optical" and row["station_id"] == "C":
            row["observer_eci_km"][2] += 0.1
    trial = compare_tracking_refits(raw, withhold=["C"])["trials"]["without/C"]
    assert min(max(abs(z) for z in v) for v in trial["withheld"].values()) > 10
    raw = radio()
    raw["events"] = []
    r = run_continuous_tracking_od(raw, tmp_path / "omitted")
    first = r["tracking_audit"]["fit"]["first_discrepancy"]
    assert first and next(d["time_s"] for d in r["tracking_audit"]["rows"] if d["measurement_id"] == first) == 150.0


def test_crd_session_covariance():
    raw = migrated("slr")
    raw["batch_policy"] = dict(use_initial_prior=True)
    noise = SlrSessionNoise(0.005, 0.01)
    case = bind_slr_session_noise(raw, noise)
    _, groups, _, _, _ = validate_problem(case)
    rows = [dict(r, measurement_id=r["measurement_id"].split(":", 1)[1]) for r in raw["measurements"]]
    expected = noise.covariance_km2(rows)
    actual = np.diag([g["epoch_covariance"][0][0] for g in groups]) + case["initial_covariance"][-1][-1]
    np.testing.assert_allclose(actual, expected)


def test_affine_clock_corrections_change_both_count_endpoints():
    from sim.estimation.radiometric import predict_radio
    from sim.tests.test_radiometric import observation, site

    row = observation(30.0, site("R", 0.0), site("T", 1.0), count=True)
    row["signal"]["ramps"][0]["rate_hz_s"] = 0.0
    drifts = {"R": 3e-7, "T": 1e-7}
    measured, _ = predict_radio(row, lambda t: np.array([7000.0, 0.0, 0.0]), clock_drifts=drifts)
    expected = row["reference_frequency_hz"] * (drifts["R"] - drifts["T"]) / (1 + drifts["T"])
    assert measured == pytest.approx(expected, abs=1e-6)


def test_correlated_camera_noise_and_source_guards():
    raw = mixed()
    _, groups, _, _, _ = validate_problem(raw)
    joint = np.array(groups[0]["epoch_covariance"])
    joint[2, 4] = joint[4, 2] = 0.65 * np.sqrt(joint[2, 2] * joint[4, 4])
    raw["epoch_covariances"] = {"0.0": joint.tolist()}
    delta = np.linalg.cholesky(joint[np.ix_([2, 4], [2, 4])]) @ np.array([0.8, -0.4])
    for row in raw["measurements"]:
        if row["measurement_id"] in ("B-0", "C-0"):
            row["ra_deg"] += delta[int(row["station_id"] == "C")]
    report = fit_tracking_batch(raw)
    value = report["measurement_evidence"]["fit"][0]
    np.testing.assert_allclose(
        report["residual"][: len(joint)], np.linalg.solve(np.linalg.cholesky(joint), value["innovation"]), atol=1e-8
    )
    raw["measurements"].append(problem()["measurements"][0])
    with pytest.raises(ValueError, match="independent source"):
        validate_problem(raw)
    raw["measurements"].pop()
    raw["measurements"][0]["receiver_epoch"]["signals"][0]["weights"][0] += 1
    with pytest.raises(ValueError, match="frequency combination"):
        validate_problem(raw)


@pytest.mark.parametrize(
    "rule",
    [
        dict(id="x", match={"signal": "X"}, action="keep", reason="typo"),
        dict(id="x", match={"station_id": "X"}, action="downweight", reason="missing"),
        dict(id="x", match={"start_s": 2, "stop_s": 1}, action="reject", reason="reversed"),
        dict(id="x", match={"pass_id": "X"}, action="reject", reason=""),
    ],
)
def test_edit_policy_fails_closed(rule):
    with pytest.raises(ValueError):
        validate_problem(dict(problem(), editing=dict(rules=[rule])))


def test_station_and_pass_offsets_are_indistinguishable_even_with_prior():
    raw = mixed("position")
    for r in raw["measurements"]:
        if r["station_id"] == "A":
            r["pass_id"] = "same_pass"
    raw["parameters"].append(
        dict(name="pass_A", kind="range_bias", unit="km", step=2e-5, station_id="A", pass_id="same_pass")
    )
    raw["initial_state"].append(0.0)
    raw["initial_covariance"] = block_diag(raw["initial_covariance"], 0.01).tolist()
    raw["batch_policy"] = dict(use_initial_prior=True)
    fit = fit_tracking_batch(raw)
    obs = fit["observability"]
    assert obs["data_rank"] == 8 and obs["augmented_rank"] == 9
    assert fit["data_covariance"] is None and fit["covariance"] is not None
    assert fit["values"][6] + fit["values"][8] == pytest.approx(0.025, abs=1e-5)
    assert not obs["parameters"][6]["identifiable"] and not obs["parameters"][8]["identifiable"]
    trials = compare_tracking_refits(raw, toggle_prior=True, fix=["pass_A"])
    assert trials["attribution"] == "withheld"
    assert trials["trials"]["prior_toggle"]["data_rank"] == 8
    assert trials["trials"]["fixed/pass_A"]["identifiable"]
