"""Open synthetic controls, independent of any downloaded satellite data."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import sim.estimation.observation_fusion as observation_fusion
from sim.estimation.fusion_interface import main, review_samples
from sim.estimation.fusion_measurements import (
    angular_difference,
    calibrated_direction,
    fit_pointing,
    freeze_rows,
    joint_noise,
    reference_audit,
    sensor_prediction,
)
from sim.estimation.fusion_prediction import NativeModel, gauss_seeds
from sim.estimation.observation_fusion import (
    issue_fusion,
    linear_update,
    score_fusion,
    source_removal,
)
from sim.estimation.weighting import validate_covariance_block
from sim.orbint.fusion_trials import confirm_trials, inventory, issue_trials, select_trials

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"
example = runpy.run_path(str(EXAMPLES / "observation_fusion.py"))["example"]


def direction():
    raw = dict(
        status="accepted",
        frame="ICRS",
        epoch_refers_to="exposure-mid",
        timing_sync_state="locked",
        station_id=10,
        config_version=1,
        t_utc="2025-01-01T00:00:01Z",
        available_s=3.0,
        ra_deg=0.01,
        dec_deg=60.0,
        sigma_ra_arcsec=1.0,
        sigma_dec_arcsec=1.0,
        timing_sigma_ms=20.0,
        session="night",
        correlation_object_norad_id=2,
        measurement_client_uuid="m",
        parents=["frame"],
    )
    standard = dict(
        id="s",
        role="standard",
        time_s=-2.0,
        available_s=-1.0,
        observed=[0.01, 60.0],
        reference=[359.99, 60.0],
        covariance=np.eye(2).tolist(),
    )
    c = dict(
        input_frame="ICRS",
        output_frame="ECI",
        direction="reduced_geometric",
        station_id=10,
        config_version=1,
        site_verified=True,
        association="independent",
        refraction_applications=1,
        eop_sha256="3" * 64,
        correction_version="test",
        clock_offset_s=0.01,
        clock_drift=0.002,
        reference_s=0.0,
        available_s=2.0,
        valid_from_s=0.0,
        valid_to_s=5.0,
        standards_end_s=-1.0,
        frame_media_delta_deg=[0.0, 0.0],
        pointing=fit_pointing([standard], before_s=0.0),
        ra_sigma="ra_cos_dec",
        shared_clock_sigma_s=0.01,
        angular_rate_deg_s=[1.0, 0.0],
        site_error_modes_deg=[[0.0, 0.005]],
        pass_id="P",
        revision=1,
        observer_eci_km=[6370.0, 0.0, 0.0],
    )
    return raw, c


def reduce(raw, c):
    return calibrated_direction(raw, c, epoch_utc="2025-01-01T00:00:00Z", cutoff_s=4.0)


def test_covariance_shared_across_100_rows_and_ra_wrap():
    raw, c = direction()
    r = reduce(raw, c)
    assert r["values"] == pytest.approx([359.99, 60.0])
    assert r["time_s"] == pytest.approx(1.012)
    assert r["covariance"][0][0] == pytest.approx((2 / 3600) ** 2 + 0.02**2 - 0.01**2)
    block = joint_noise([r] * 100)
    assert block[::2, ::2].mean() == pytest.approx(1.0 + 0.01**2 + r["covariance"][0][0] / 100, abs=1e-10)
    assert angular_difference([0.01, 1.0], [359.99, 2.0]) == pytest.approx([0.02, -1.0])
    other = reduce(dict(raw, station_id=11), dict(c, station_id=11))
    assert joint_noise([r, other])[0, 2] == 0.0


def test_pointing_fit_uses_covariance_solves(monkeypatch):
    standard = dict(
        id="standard",
        role="standard",
        time_s=-2.0,
        available_s=-1.0,
        observed=[0.01, 60.0],
        reference=[359.99, 60.0],
        covariance=np.eye(2).tolist(),
    )

    def fail_explicit_inverse(*_args, **_kwargs):
        raise AssertionError("explicit inversion is not allowed")

    monkeypatch.setattr(np.linalg, "inv", fail_explicit_inverse)
    result = fit_pointing([standard], before_s=0.0)

    assert result["bias_deg"] == pytest.approx([0.02, 0.0])


@pytest.mark.parametrize(
    "key,value",
    [
        ("site_verified", False),
        ("valid_to_s", 0.0),
        ("eop_sha256", ""),
        ("refraction_applications", 2),
        ("association", "swapped"),
        ("ra_sigma", "unknown"),
        ("standards_end_s", 2.0),
    ],
)
def test_calibration_fails_closed(key, value):
    raw, c = direction()
    with pytest.raises(ValueError):
        reduce(raw, dict(c, **{key: value}))


def test_clock_jump_pole_and_missing_sigmas():
    raw, c = direction()
    for change in (dict(dec_deg=90.0), dict(sigma_ra_arcsec=None), dict(timing_sync_state="jump")):
        with pytest.raises(ValueError):
            reduce(dict(raw, **change), c)


def test_revision_visibility_and_simultaneous_stations():
    p, _ = example()
    row = p["measurements"][0]
    b = dict(row, station="B", id="second", parents=["another"])
    revision = dict(row, revision=2, available_s=400.0, object="changed")
    visible, exclude = freeze_rows([row, b, revision], cutoff_s=360.0)
    assert len(visible) == 2 and not exclude and all(x["object"] == "A" for x in visible)
    assert freeze_rows([row, revision], cutoff_s=401.0)[0] == [revision]
    assert freeze_rows([row, dict(row, object="B")], cutoff_s=360.0)[0] == []


def test_ancestry_and_drift():
    rows = [dict(role=k, parents=["same"], ancestry_complete=True, id=k) for k in ("measurement", "reference", "prior")]
    audit = reference_audit(rows)
    assert audit["shared_reference"] == audit["shared_prior"] == ["same"]
    radio = runpy.run_path(str(EXAMPLES / "radio_pass.py"))
    receiver = radio["station"]("A", [1.0, 0.16, 0.0])
    r = radio["observation"](30.0, receiver, receiver, count=True)
    c = dict(
        reduction="integrated_doppler",
        stable_transmitter=True,
        carrier=r["reference_frequency_hz"],
        oscillator="known",
        drift="measured",
        path=r["participants"],
    )

    def signal(meta):
        return sensor_prediction(
            "radio", r, meta, spacecraft_position_km=lambda t: np.array([7000.0, 0.0, 0.0]), epoch_jd_utc=radio["JD"]
        )

    assert signal(c)["values"][0]["units"] == "Hz"
    for change in (dict(carrier=0.0), dict(path=["other"]), dict(stable_transmitter=False)):
        with pytest.raises(ValueError):
            signal(dict(c, **change))


@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("shape", [(1, 2), (2, 1), (2,)])
def test_linear_update_rejects_design_broadcasting(sequential, shape):
    with pytest.raises(ValueError, match="design must have shape"):
        linear_update([1.0, 2.0], np.ones(shape), np.eye(2), np.eye(2), sequential=sequential)


def test_linear_update_matches_direct_conditioning():
    h = np.array([[1.0, 2.0], [-1.0, 1.0], [1.0, 3.0]])
    p = np.array([[1.0, 0.3], [0.3, 2.0]])
    r = np.eye(3) + np.ones((3, 3))
    y = [0.2, 0.5, -0.3]
    gain = p @ h.T @ np.linalg.inv(h @ p @ h.T + r)
    for seq in [True, False]:
        x, c = linear_update(y, h, r, p, sequential=seq)
        np.testing.assert_allclose(x, gain @ y, atol=1e-10)
        np.testing.assert_allclose(c, p - gain @ h @ p, atol=1e-10)


def test_linear_update_rust_matches_explicit_python_whitening():
    h = np.array([[1.0, 2.0], [-1.0, 1.0], [1.0, 3.0]])
    p = np.array([[1.0, 0.3], [0.3, 2.0]])
    r = np.eye(3) + np.ones((3, 3))
    y = [0.2, 0.5, -0.3]
    for seq in [True, False]:
        native = linear_update(y, h, r, p, sequential=seq, numeric_backend="rust")
        reference = linear_update(y, h, r, p, sequential=seq, numeric_backend="python")
        np.testing.assert_allclose(native[0], reference[0], rtol=1.0e-12, atol=1.0e-12)
        np.testing.assert_allclose(native[1], reference[1], rtol=1.0e-12, atol=1.0e-12)


def test_linear_update_batch_path_uses_solves_not_explicit_inverses(monkeypatch):
    h = np.array([[1.0, 2.0], [-1.0, 1.0], [1.0, 3.0]])
    p = np.array([[1.0, 0.3], [0.3, 2.0]])
    r = np.eye(3) + np.ones((3, 3))
    y = np.array([0.2, 0.5, -0.3])
    factor = np.linalg.cholesky(r)
    whitened_h = np.linalg.solve(factor, h)
    whitened_y = np.linalg.solve(factor, y)
    prior_factor = np.linalg.cholesky(p)
    prior_whitener = np.linalg.solve(prior_factor, np.eye(p.shape[0]))
    design_augmented = np.vstack((prior_whitener, whitened_h))
    rhs_augmented = np.concatenate((np.zeros(p.shape[0]), whitened_y))
    orthogonal, triangular = np.linalg.qr(design_augmented, mode="reduced")
    expected_state = np.linalg.solve(triangular, orthogonal.T @ rhs_augmented)
    inverse_triangular = np.linalg.solve(triangular, np.eye(p.shape[0]))
    expected_covariance = inverse_triangular @ inverse_triangular.T

    def fail_explicit_inverse(*_args, **_kwargs):
        raise AssertionError("explicit inversion is not allowed")

    monkeypatch.setattr(np.linalg, "inv", fail_explicit_inverse)
    state, covariance = linear_update(y, h, r, p, sequential=False)

    np.testing.assert_allclose(state, expected_state, atol=1e-12)
    np.testing.assert_allclose(covariance, expected_covariance, atol=1e-12)


def test_linear_update_batch_path_preserves_psd_for_ill_conditioned_prior():
    rng = np.random.default_rng(172)
    orthogonal, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    prior = orthogonal @ np.diag(np.geomspace(1.0, 1.0e-12, 6)) @ orthogonal.T
    design = rng.normal(size=(3, 6))
    factor = rng.normal(size=(3, 3))
    noise = factor @ factor.T + np.eye(3)
    innovation = rng.normal(size=3)

    _, covariance = linear_update(innovation, design, noise, prior, sequential=False)

    assert np.linalg.cond(prior) > 1.0e11
    assert np.linalg.eigvalsh(covariance)[0] > 0.0


def test_linear_update_batch_path_handles_large_prior_without_cancellation():
    prior = np.eye(6) * 1.0e16
    design = np.eye(6)
    noise = np.eye(6)
    innovation = np.arange(1.0, 7.0)

    state, covariance = linear_update(innovation, design, noise, prior, sequential=False)

    np.testing.assert_allclose(state, innovation, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(covariance, np.eye(6), rtol=0.0, atol=1.0e-12)


def test_linear_update_batch_path_handles_many_measurements_without_m_by_m_factor():
    rng = np.random.default_rng(21)
    prior = np.eye(6)
    design = rng.normal(size=(256, 6))
    noise = np.eye(256)
    innovation = rng.normal(size=256)

    state, covariance = linear_update(innovation, design, noise, prior, sequential=False)

    assert state.shape == (6,)
    assert covariance.shape == (6, 6)
    assert np.linalg.eigvalsh(covariance)[0] > 0.0


def test_linear_update_sequential_path_scales_extreme_prior_and_many_rows():
    rng = np.random.default_rng(71)
    prior = np.diag([1.0e300, 1.0e150, 1.0e-100])
    design = rng.normal(size=(30, 3))
    noise_factor = rng.normal(size=(30, 30))
    noise = noise_factor @ noise_factor.T + np.eye(30)
    innovation = rng.normal(size=30)

    sequential_state, sequential_covariance = linear_update(
        innovation, design, noise, prior, sequential=True
    )
    batch_state, batch_covariance = linear_update(
        innovation, design, noise, prior, sequential=False
    )

    assert np.isfinite(sequential_state).all()
    assert np.isfinite(sequential_covariance).all()
    assert np.max(np.abs(sequential_covariance - sequential_covariance.T)) == 0.0
    assert np.linalg.eigvalsh(sequential_covariance)[0] > 0.0
    np.testing.assert_allclose(sequential_state, batch_state, rtol=1e-12, atol=1e-110)
    np.testing.assert_allclose(
        sequential_covariance, batch_covariance, rtol=1e-12, atol=1e-110
    )


def test_linear_update_sequential_path_is_independent_of_batch_solver(monkeypatch):
    prior = np.diag([1.0e300, 1.0e150, 1.0e-100])
    design = np.array([[1.0, -2.0, 0.5], [0.2, 3.0, -1.0], [-1.0, 0.5, 2.0]])
    noise = np.array(
        [[2.0, 0.2, -0.1], [0.2, 1.5, 0.3], [-0.1, 0.3, 1.8]]
    )
    innovation = np.array([0.3, -0.4, 0.2])

    def fail_batch_solver(*_args, **_kwargs):
        raise AssertionError("sequential conditioning delegated to batch solver")

    monkeypatch.setattr(observation_fusion, "_state_space_update", fail_batch_solver)
    state, covariance = observation_fusion.linear_update(
        innovation, design, noise, prior, sequential=True
    )

    assert np.isfinite(state).all()
    assert np.isfinite(covariance).all()
    assert np.max(np.abs(covariance - covariance.T)) == 0.0
    assert np.linalg.eigvalsh(covariance)[0] > 0.0


def test_linear_update_unscales_covariance_factor_before_product():
    prior = np.array([[1.0e300]])
    design = np.array([[1.0e158]])
    noise = np.array([[1.0]])
    innovation = np.array([1.0])

    for sequential in (True, False):
        state, covariance = linear_update(
            innovation, design, noise, prior, sequential=sequential
        )

        assert covariance[0, 0] > 0.0
        np.testing.assert_allclose(state, [1.0e-158], rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(covariance, [[1.0e-316]], rtol=1e-6, atol=0.0)


def test_validate_covariance_block_does_not_overflow_at_float_scale():
    covariance = validate_covariance_block(np.eye(3) * 1.0e308, dimension=3)

    assert np.isfinite(covariance).all()
    np.testing.assert_array_equal(covariance, np.eye(3) * 1.0e308)
    mixed = validate_covariance_block(np.diag([1.0e300, 1.0e-100]), dimension=2)
    np.testing.assert_array_equal(mixed, np.diag([1.0e300, 1.0e-100]))


def test_pointing_fit_handles_float_scale_covariance():
    standard = dict(
        id="large-standard",
        role="standard",
        time_s=-2.0,
        available_s=-1.0,
        observed=[0.01, 60.0],
        reference=[359.99, 60.0],
        covariance=(np.eye(2) * 1.0e308).tolist(),
    )

    result = fit_pointing([standard], before_s=0.0)

    assert np.isfinite(result["covariance"]).all()
    np.testing.assert_allclose(result["bias_deg"], [0.02, 0.0], atol=1e-12)
    np.testing.assert_array_equal(result["covariance"], np.eye(2) * 1.0e308)


def test_pointing_fit_handles_anisotropic_float_scale_covariance():
    original_covariance = np.diag([1.0e308, 1.0e-100])
    standard = dict(
        id="anisotropic-standard",
        role="standard",
        time_s=-2.0,
        available_s=-1.0,
        observed=[0.01, 60.0],
        reference=[359.99, 60.0],
        covariance=original_covariance.tolist(),
    )

    result = fit_pointing([standard], before_s=0.0)

    np.testing.assert_allclose(result["bias_deg"], [0.02, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        result["covariance"], original_covariance, rtol=1e-12, atol=0.0
    )


def test_fusion_with_prior_uses_triangular_solves(monkeypatch):
    packet, _ = example()

    def fail_explicit_inverse(*_args, **_kwargs):
        raise AssertionError("explicit inversion is not allowed")

    monkeypatch.setattr(np.linalg, "inv", fail_explicit_inverse)
    issued = issue_fusion(packet)

    assert issued["data"]["arms"]["fused"]["status"] == "estimated"


@pytest.mark.parametrize("pair", [False, True])
def test_joint_fit_forecast_and_custody(pair):
    p, later = example(pair)
    q = issue_fusion(p)
    arm = q["data"]["arms"]["fused"]
    assert arm["rank"] == (12 if pair else 6)
    assert np.linalg.eigvalsh(arm["covariance"]).min() > 0
    if pair:
        assert "relative" in arm and np.linalg.norm(np.array(arm["covariance"])[:6, 6:]) > 0
    result = score_fusion(q, later, expected_sha256=q["sha256"])["data"]
    assert not result["gain_claim"] and result["arms"]["observations"]["coverage_95"] == 1.0
    assert all("values" not in row for row in q["data"]["schedule"])
    assert issue_fusion(dict(p, measurements=p["measurements"] + [dict(p["measurements"][0], available_s=999.0)])) == q
    q["data"]["arms"]["catalog"]["state"][0] += 1.0
    with pytest.raises(ValueError):
        score_fusion(q, later, expected_sha256=q["sha256"])


def test_fusion_reuses_covariance_for_interleaved_passes(monkeypatch):
    # Mixed component counts, noncontiguous pass Z and sorted pass output.
    schedule = [
        dict(id="1", sensor="radio", units=["Hz"], pass_id="Z", time_s=1.0),
        dict(id="2", sensor="position", units=["km"] * 3, pass_id="A", time_s=2.0),
        dict(id="3", sensor="optical", units=["deg"] * 2, pass_id="Z", time_s=3.0),
    ]
    actual = [
        dict(id="1", values=[0.25], available_s=1.0),
        dict(id="2", values=[2.0, 3.0, -1.0], available_s=2.0),
        dict(id="3", values=[0.5, 1.5], available_s=3.0),
    ]
    matrix = np.eye(6) + np.outer(np.arange(6) + 1, np.arange(6) + 1) / 16.0
    catalog = dict(predicted=[0.0] * 4 + [359.5, 0.0], forecast_covariance=matrix.tolist())
    fused = dict(predicted=[0.0] * 6, forecast_covariance=(2.0 * matrix).tolist())
    arms = dict(catalog=catalog, observations=dict(status="insufficient_geometry"), fused=fused)
    issue = observation_fusion.seal(dict(schedule=schedule, arms=arms, ogp=None))
    conversions = []
    original = np.asarray

    def track_conversion(value, *args, **kwargs):
        for name in ("catalog", "fused"):
            if value is arms[name]["forecast_covariance"]:
                conversions.append(name)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", track_conversion)
    result = score_fusion(issue, actual, expected_sha256=issue["sha256"])["data"]
    assert conversions == ["catalog", "fused"]
    assert list(result["by_pass"]) == ["A", "Z"]
    assert result["passes"] == {"Z": 2, "A": 1}
    assert result["arms"]["observations"] == arms["observations"]
    for key, indices in (("A", [1, 2, 3]), ("Z", [0, 4, 5])):
        expected = {}
        for name, scale, ra in (("catalog", 1.0, 1.0), ("fused", 2.0, 0.5)):
            residual = np.array([0.25, 2.0, 3.0, -1.0, ra, 1.5])[indices]
            cov = (scale * matrix)[np.ix_(indices, indices)]
            expected[name] = float(
                (residual @ np.linalg.solve(cov, residual) + np.linalg.slogdet(cov)[1] + 3 * np.log(2 * np.pi)) / 2
            )
        assert result["by_pass"][key] == dict(
            marginal_nll=expected,
            delta_from_catalog={name: value - expected["catalog"] for name, value in expected.items()},
        )


def test_weak_geometry_prior_dependence_and_revised_association():
    p, _ = example()
    p["catalog"]["parents"] = p["measurements"][0]["parents"]
    r = issue_fusion(p)["data"]
    assert r["shared_prior_parents"] and "state" not in r["arms"]["fused"]
    assert "state" in r["arms"]["initialization_only"]
    p["measurements"][0]["association"] = "catalog_assisted"
    assert "state" not in issue_fusion(p)["data"]["arms"]["observations"]
    p["measurements"] = p["measurements"][:1]
    assert gauss_seeds(p["measurements"]) == []
    assert issue_fusion(p)["data"]["arms"]["initialization_only"]["rank"] == 3
    assert source_removal(p)["sensor/position"]["status"] == "no_observations"


@pytest.mark.parametrize("key", ["parents", "night", "pass_id", "id", "shared"])
def test_holdout_cannot_share_fit_information(key):
    p, _ = example()
    p["schedule"][0][key] = p["measurements"][0][key]
    with pytest.raises(ValueError):
        issue_fusion(p)


def design(mode):
    return dict(
        mode=mode,
        controls=[dict(id="passive", family="passive")],
        candidates=[dict(id="impulse-0", family="impulse", body="A", time_s=450.0, delta_v_km_s=[0.0, 0.001, 0.0])],
        grid=dict(bodies=["A"], times_s=[450.0], vectors_km_s=[[0.0, 0.001, 0.0]]),
        budget=2,
        margin_nats=2.0,
        confirmation_passes=["confirmation"],
    )


def test_both_searches_preserve_fixed_choices_and_abstain_on_ties():
    p, later = example()
    assert inventory(design("targeted")) == inventory(design("exhaustive"))
    for mode in ["targeted", "exhaustive"]:
        issue = issue_trials(p, design(mode))
        assert issue["data"]["recommended_passes"][0][0] == "confirmation"
        pin = issue["sha256"]
        s = select_trials(issue, later[:2], expected_sha256=pin)
        r = confirm_trials(issue, s, later[2:], expected_sha256=pin, selection_sha256=s["sha256"])
        assert r["data"]["results"]["observations"]["confirmed"] == "passive"
        assert not r["data"]["command_attribution"]
        with pytest.raises(ValueError):
            select_trials(issue, later[2:], expected_sha256=pin)
    d = design("targeted")
    d["candidates"][0]["delta_v_km_s"] = [0.0, 0.0, 0.0]
    q = issue_trials(p, d)
    assert select_trials(q, later[:2], expected_sha256=q["sha256"])["data"]["selections"]["fused"]["supported"] is None


def test_feedback_clock_and_candidate_failure():
    p, _ = example(True)
    feedback = dict(mean_motion_rad_s=0.001, origin_s=360.0, max_accel_km_s2=1e-6)
    bias = dict(
        id="clock",
        family="clock_jump",
        jump_s=0.2,
        station="position",
        time_s=500.0,
        rates={r["id"]: [1.0, 0.0, 0.0] for r in p["schedule"] if r["sensor"] == "position"},
    )
    candidates = [
        dict(id="hold", family="feedback", feedback=feedback),
        bias,
        dict(id="swap", family="association", station="position"),
        dict(id="failed", family="absent"),
    ]
    issue = issue_trials(p, dict(design("targeted"), budget=5, candidates=candidates))
    assert issue["data"]["failures"] == {"failed": "ValueError"}
    assert issue["data"]["trials"] == 5
    assert issue["data"]["forecasts"]["hold"]["arms"]["observations"]["rank"] == 12


def test_cli_and_visible_projection(tmp_path, capsys):
    p, _ = example()
    file = tmp_path / "request.json"
    file.write_text(json.dumps(p))
    assert main(["issue", str(file)]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["schema"] == p["schema"]
    packet = review_samples(p, component=0, sensor="position")
    assert len(packet["data"]["rows"]) == 3
    assert not any(r["id"] in json.dumps(packet["data"]["rows"]) for r in p["schedule"])


def test_laser_reduction_matches_native_owner_and_blocks_reflector_error():
    p, _ = example()
    from sim.slr_tracking import predict_slr_two_way_time_of_flight_s

    request = dict(
        epoch_jd_utc=2460676.5,
        epoch_event=2,
        station_ecef_km=[6378.0, 0.0, 0.0],
        aggregate_one_way_range_correction_km=0.001,
        epoch_offset_s=60.0,
    )
    calibration = dict(reflector="pinned", station="site", range_corrections="bound", reflector_verified=True)
    row = dict(sensor="laser", time_s=60.0, object="A", request=request, calibration=calibration)
    model = NativeModel(["A"], p["epoch_utc"], p["forces"], 1.0, [row])
    x = np.asarray(p["seed"]["state"])
    y = model.predict(x, [row])[0]
    from sim.estimation.od_dynamics import EarthONP

    engine = EarthONP(p["epoch_utc"], 61.0, step_s=1.0)
    signal = predict_slr_two_way_time_of_flight_s(
        **request, state_at_jd_utc=None, state_at_offset_s=lambda t: engine.propagate(x, 0.0, 60.0 + t)
    )
    assert y == pytest.approx(signal["predicted_time_of_flight_s"], abs=1e-10)
    calibration["reflector_verified"] = False
    with pytest.raises(ValueError):
        model.predict(x, [row])


def test_multi_epoch_ogp_control_and_cutoff():
    from sim.dynamics.orbit.tle import with_tle_checksum
    from sim.estimation.fusion_prediction import catalog_states

    line1 = "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003"
    line2 = "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004"
    history = [
        dict(
            id=str(i),
            object="A",
            available_s=i * 5600.0,
            lines=[with_tle_checksum(line1[:18] + f"{24001 + i / 15.5:014.8f}" + line1[32:]), line2],
        )
        for i in range(4)
    ]
    cfg = dict(objects=["A"], epoch_utc="2024-01-01T00:00:00Z", cutoff_s=12000.0, times=[0.0, 13000.0])
    ids, x = catalog_states(history, **cfg)
    assert ids == ["2"] and np.isfinite(x).all()
    _, y = catalog_states(history, batch=dict(position_sigma_km=1.0, velocity_sigma_km_s=0.01), **cfg)
    assert np.isfinite(y).all() and not np.array_equal(x, y)
    history[-1]["lines"] = []
    np.testing.assert_array_equal(catalog_states(history, **cfg)[1], x)


def test_gnss_bound_product_only_and_clock_convention():
    from sim.estimation.fusion_prediction import bind_gnss_product
    from sim.estimation.measurement_signals import _gnss_schedule

    epochs, product, _, _ = runpy.run_path(str(EXAMPLES / "spaceborne_gnss.py"))["fixture"](("G",))
    epoch = _gnss_schedule(epochs[0])
    epoch["signals"] = epoch["signals"][:1]
    c = dict(
        orbits=product.receipt,
        biases="declared",
        receiver_clock="external",
        signal_pair="C1W/C2W",
        cycle_slip_screened=True,
        frames={},
    )
    r = dict(
        object="A", sensor="gnss_code", time_s=60.0, request=dict(epoch=epoch, receiver_clock_m=120.0), calibration=c
    )
    model = NativeModel(["A"], "2020-01-05T00:03:42Z", {"orbit": {}}, 5.0, [r], cutoff_s=65.0)
    x = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    with pytest.raises(ValueError):
        model.predict(x, [r])
    with bind_gnss_product(product, available_s=20.0):
        assert model.predict(x, [r])[0] > 1e7
        c["cycle_slip_screened"] = False
        with pytest.raises(ValueError):
            model.predict(x, [r])


def test_successful_gauss_reconstruction_and_leap_second():
    from sim.estimation.fusion_prediction import independent_seed
    from sim.estimation.od_dynamics import EarthONP
    from sim.optical_tracking import los_to_ra_dec

    engine = EarthONP("2025-01-01T00:00:00Z", 1000.0)
    x = [7000.0, 0.0, 100.0, 0.0, 7.5, 0.2]
    rows = []
    for t in (0.0, 30.0, 60.0):
        site = [6370.0, t * 0.45, 0.0]
        rows.append(
            dict(
                id=str(t),
                object="A",
                sensor="optical",
                time_s=t,
                observer_eci_km=site,
                values=los_to_ra_dec(engine.propagate(x, 0.0, t)[:3] - site),
            )
        )
    seed = independent_seed(rows, ["A"])
    assert np.linalg.norm(seed[:3] - x[:3]) < 10
    raw, c = direction()
    raw["t_utc"] = "2017-01-01T00:00:00Z"
    c.update(clock_drift=0.0, clock_offset_s=0.0)
    assert calibrated_direction(raw, c, epoch_utc="2016-12-31T23:59:59Z", cutoff_s=4.0)["time_s"] == 2.0


def test_wrong_prior_conflict_and_sequential_parity():
    problem, _ = example()
    ok = issue_fusion(problem)["data"]["arms"]["fused"]
    np.testing.assert_allclose(ok["sequential_state"], ok["state"], atol=1e-8)
    np.testing.assert_allclose(ok["sequential_covariance"], ok["covariance"], atol=1e-8)
    problem["catalog"].update(state=[7002.0, 0.0, 100.0, 0.0, 7.5, 0.2], covariance=(np.eye(6) * 1e-12).tolist())
    arm = issue_fusion(problem)["data"]["arms"]["fused"]
    assert arm["status"] == "prior_or_measurement_conflict" and "predicted" not in arm


def test_earth_rotation_sample_pinned_to_corrected_exposure():
    from sim.estimation.augmented_dynamics import canonical_digest

    raw, c = direction()
    del c["observer_eci_km"]
    eop = dict(dut1_s=0.2, xp_arcsec=0.1, yp_arcsec=0.25, dat_s=37)
    c.update(
        station_ecef_km=[6370.0, 0.0, 0.0],
        station_velocity_km_s=[0.0, 0.0, 0.0],
        site_epoch_s=0.0,
        eop=eop,
        eop_sha256=canonical_digest(eop),
        eop_time_s=1.012,
    )
    assert np.linalg.norm(reduce(raw, c)["observer_eci_km"]) == pytest.approx(6370.0)
    eop["dut1_s"] = 0.6
    with pytest.raises(ValueError, match="orientation"):
        reduce(raw, c)


def test_confirmed_event_metrics_and_switch():
    from sim.orbint.fusion_trials import evaluate_cases

    p, later = example()
    d = design("targeted")
    q = issue_trials(p, d)

    def phase(answers):
        s = select_trials(q, answers[:2], expected_sha256=q["sha256"])
        return confirm_trials(q, s, answers[2:], expected_sha256=q["sha256"], selection_sha256=s["sha256"])

    burn = deepcopy(later)
    forecast = q["data"]["forecasts"]["impulse-0"]["arms"]["observations"]["predicted"]
    start = 0
    for obs in burn:
        n = len(obs["values"])
        obs["values"] = forecast[start : start + n]
        start += n
    switched = phase(later[:2] + burn[2:])
    assert switched["data"]["results"]["fused"]["switched"]
    assert switched["data"]["results"]["fused"]["confirmed"] is None
    report = phase(burn)
    result = evaluate_cases(
        [
            dict(
                case_id="known",
                issue=q,
                issue_sha256=q["sha256"],
                report=report,
                report_sha256=report["sha256"],
                truth=d["candidates"][0],
            )
        ]
    )
    assert result["rows"]["observations"][0]["magnitude_error_km_s"] == 0.0
    assert result["rows"]["fused"][0]["timing_error_s"] == 0.0


def test_no_future_schedule_answers_and_missing_control():
    p, _ = example()
    p["schedule"][0]["request"] = {"epoch": {"signals": [{"code_m": 11.0}]}}
    with pytest.raises(ValueError, match="schedule"):
        issue_fusion(p)
    with pytest.raises(ValueError):
        inventory(dict(design("exhaustive"), budget=1))


@pytest.mark.parametrize("sequential", [False, True])
def test_fusion_rejects_unrepresentable_posterior_mean(sequential):
    with np.errstate(over="raise"), pytest.raises(ValueError, match="nonfinite"):
        linear_update([1e308], [[1e-307]], [[1.0]], [[1e308]], sequential=sequential)
    estimate, _ = linear_update([1e308], [[1e-308]], [[1.0]], [[1e308]], sequential=sequential)
    assert estimate[0] == pytest.approx(1e308)


@pytest.mark.parametrize("sequential", [False, True])
def test_fusion_preserves_minimum_positive_prior_for_unobserved_state(sequential):
    prior = np.diag([np.nextafter(0.0, 1.0), 1e-323])
    np.testing.assert_array_equal(validate_covariance_block(prior, dimension=2), prior)
    _, posterior = linear_update([0.0], [[0.0, 0.0]], [[1.0]], prior, sequential=sequential)
    np.testing.assert_array_equal(posterior, prior)
