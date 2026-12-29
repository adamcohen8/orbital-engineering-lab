"""Process-noise model and disjoint calibration controls."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sim.estimation.augmented_dynamics import discrete_noise
from sim.estimation.process_noise_calibration import (
    CalibrationArc,
    PhysicalNoiseComponent,
    ProcessNoiseModel,
    calibrate_process_noise,
    process_noise_profile_digest,
)
from sim.estimation.tracking_estimator import (
    DynamicsStep,
    FrameContract,
    JointODProblem,
    JointStateLayout,
    MeasurementPrediction,
    ObservationRecord,
    filter_estimate,
)


def _model() -> ProcessNoiseModel:
    states = (
        "x_km",
        "y_km",
        "z_km",
        "vx_km_s",
        "vy_km_s",
        "vz_km_s",
        "clock_offset_s",
        "clock_drift",
        "range_bias_km",
    )
    return ProcessNoiseModel(
        states,
        (
            PhysicalNoiseComponent("drag", "drag", states[3:6], 1.0e-8, direction=(1.0, 0.0, 0.0), unit="km2/s3"),
            PhysicalNoiseComponent("srp", "srp", states[3:6], 2.0e-8, direction=(0.0, 1.0, 0.0), unit="km2/s3"),
            PhysicalNoiseComponent(
                "clock",
                "clock_offset",
                (states[6],),
                1.0e-10,
                model="gauss_markov",
                correlation_time_s=600.0,
                unit="s2/s",
            ),
            PhysicalNoiseComponent("clock_rate", "clock_drift", (states[7],), 1.0e-12, unit="(s/s)2/s"),
            PhysicalNoiseComponent("range_bias", "bias", (states[8],), 1.0e-8, unit="km2/s"),
            PhysicalNoiseComponent(
                "empirical", "empirical_acceleration", states[3:6], np.eye(3) * 1.0e-9, unit="km2/s3"
            ),
        ),
        cross_terms={(states[6], states[8]): 1.0e-10},
        provenance="test maintained augmented-noise owner",
    )


def test_named_process_noise_uses_full_generator_and_maintained_van_loan_discretization():
    model = _model()
    dynamics_jacobian = np.zeros((model.dimension, model.dimension))
    dynamics_jacobian[6, 7] = 1.0  # supplied clock-offset/clock-drift kinematics
    generator, spectral = model.continuous_matrices(
        state=np.zeros(model.dimension), dynamics_jacobian=dynamics_jacobian
    )
    assert generator.shape == (9, 9)
    assert generator[6, 6] < 0.0
    assert generator[6, 7] == pytest.approx(1.0)
    assert spectral[6, 8] == pytest.approx(spectral[8, 6])
    assert np.linalg.eigvalsh(spectral).min() >= -1.0e-20
    covariance = model.discrete_covariance(10.0, state=np.zeros(model.dimension))
    assert covariance.shape == (9, 9)
    assert np.linalg.eigvalsh(covariance).min() >= -1.0e-18
    assert covariance[6, 8] != 0.0


def _arcs(seed: int = 17):
    rng = np.random.default_rng(seed)
    train = []
    confirmation = []
    true_scales = {"drag": 3.0, "srp": 0.4}
    for prefix, count, target in (("train", 24, train), ("confirm", 12, confirmation)):
        for arc_index in range(count):
            epochs = np.arange(1.0, 9.0)
            baseline = np.broadcast_to(np.diag([0.2, 0.2]), (len(epochs), 2, 2)).copy()
            drag = np.asarray([np.diag([0.5, 0.02]) * (1.0 + 0.05 * epoch) for epoch in epochs])
            srp = np.asarray([np.diag([0.01, 0.4]) * (1.0 + 0.03 * epoch) for epoch in epochs])
            covariance = baseline + true_scales["drag"] * drag + true_scales["srp"] * srp
            residuals = np.asarray([rng.multivariate_normal(np.zeros(2), block) for block in covariance])
            target.append(
                CalibrationArc(f"{prefix}-{arc_index}", epochs, residuals, baseline, {"drag": drag, "srp": srp})
            )
    return train, confirmation, true_scales


def test_injected_residuals_use_each_epochs_declared_covariance():
    training, _, scales = _arcs(seed=29)
    arc = training[0]
    rng = np.random.default_rng(29)
    for i, residual in enumerate(arc.residuals):
        expected = arc.baseline_covariances[i].copy()
        for name, scale in scales.items():
            expected += scale * arc.component_covariances[name][i]
        np.testing.assert_array_equal(residual, rng.multivariate_normal(np.zeros(2), expected))


def test_calibration_recovers_injected_scales_on_disjoint_confirmation_arcs():
    model = ProcessNoiseModel(
        ("vx_km_s", "vy_km_s", "vz_km_s"),
        (
            PhysicalNoiseComponent("drag", "drag", ("vx_km_s", "vy_km_s", "vz_km_s"), 1.0),
            PhysicalNoiseComponent("srp", "srp", ("vx_km_s", "vy_km_s", "vz_km_s"), 1.0),
        ),
    )
    train, confirmation, true_scales = _arcs()
    evaluated = {}

    def evaluator(fitted):
        evaluated.update(fitted.identity())
        return {"owner": "maintained filter fixture", "state_names": list(fitted.state_names)}

    result = calibrate_process_noise(model, train, confirmation, evaluator=evaluator)
    assert result.status == "calibrated_with_confirmation"
    assert result.diagnostics["identifiable"]
    assert result.confirmation["improved_over_nominal"]
    assert result.scales["drag"] == pytest.approx(true_scales["drag"], rel=0.3)
    assert result.scales["srp"] == pytest.approx(true_scales["srp"], rel=0.3)
    assert evaluated["schema"]
    for existing in (train[0], confirmation[0]):
        with pytest.raises(ValueError, match="overlaps"):
            result.model_for_evaluation(existing.arc_id)
    assert result.model_for_evaluation("unseen").identity() == result.calibrated_model.identity()
    assert process_noise_profile_digest(result) == process_noise_profile_digest(result)


def test_calibration_rejects_overlap_and_unidentifiable_components():
    train, confirmation, _ = _arcs(seed=4)
    model = ProcessNoiseModel(
        ("vx_km_s", "vy_km_s", "vz_km_s"),
        (
            PhysicalNoiseComponent("drag", "drag", ("vx_km_s", "vy_km_s", "vz_km_s"), 1.0),
            PhysicalNoiseComponent("srp", "srp", ("vx_km_s", "vy_km_s", "vz_km_s"), 1.0),
        ),
    )
    with pytest.raises(ValueError, match="disjoint"):
        calibrate_process_noise(model, train, (train[0], *confirmation[1:]))

    identical = []
    for arc in train:
        identical.append(
            CalibrationArc(
                arc.arc_id,
                arc.epochs_s,
                arc.residuals,
                arc.baseline_covariances,
                {"drag": arc.component_covariances["drag"], "srp": arc.component_covariances["drag"]},
            )
        )
    with pytest.raises(ValueError, match="unidentifiable"):
        calibrate_process_noise(model, identical, confirmation)


def test_acceleration_spectral_density_rejects_one_sided_correlation():
    density = np.eye(3)
    density[0, 1] = 0.8
    with pytest.raises(ValueError, match="spectral_density.*symmetric"):
        PhysicalNoiseComponent("accel", "empirical_acceleration", ("vx", "vy", "vz"), density)


def test_named_component_and_covariance_fail_closed():
    with pytest.raises(ValueError, match="clock_offset"):
        PhysicalNoiseComponent("bad", "clock_offset", ("x", "y"), 1.0)
    with pytest.raises(ValueError, match="unknown state"):
        ProcessNoiseModel(
            ("x",),
            (PhysicalNoiseComponent("drag", "drag", ("missing", "y", "z"), 1.0),),
        )
    with pytest.raises(ValueError, match="positive"):
        PhysicalNoiseComponent("gm", "bias", ("x",), 1.0, model="gauss_markov", correlation_time_s=0.0)


def test_full_local_and_named_cross_terms_are_serializable_and_rejected_when_invalid():
    matrix = np.array([[1.0, -0.25], [-0.25, 1.0]])
    # Bias is a scalar physical source; a matrix therefore rejects the wrong
    # channel count before it can be mistaken for two unrelated biases.
    with pytest.raises(ValueError, match="exactly one"):
        PhysicalNoiseComponent("bias_pair", "bias", ("x", "y"), matrix)

    component = PhysicalNoiseComponent(
        "accel",
        "empirical_acceleration",
        ("vx", "vy", "vz"),
        np.array([[1.0, -0.25, 0.0], [-0.25, 1.0, 0.0], [0.0, 0.0, 0.5]]),
    )
    model = ProcessNoiseModel(
        ("vx", "vy", "vz", "bias"), (component, PhysicalNoiseComponent("b", "bias", ("bias",), 1.0))
    )
    identity = model.identity()
    assert identity["components"][0]["spectral_density"][0][1] == pytest.approx(-0.25)
    assert isinstance(identity["components"][0]["injection_state_names"], list)
    assert isinstance(identity["components"][0]["direction"], type(None))
    json.dumps(identity, allow_nan=False)

    with pytest.raises(ValueError, match="unordered"):
        ProcessNoiseModel(
            ("x", "y"),
            (PhysicalNoiseComponent("a", "bias", ("x",), 1.0),),
            cross_terms={("x", "y"): 0.1, ("y", "x"): 0.1},
        )

    with pytest.raises(ValueError, match="dynamics_jacobian"):
        model.continuous_matrices(dynamics_jacobian=np.eye(2))


def test_all_physical_source_families_recover_on_independent_confirmation_arcs():
    states = ("vx", "vy", "vz", "clock_offset", "clock_drift", "range_bias")
    model = ProcessNoiseModel(
        states,
        (
            PhysicalNoiseComponent("drag", "drag", states[:3], 1.0, direction=(1.0, 0.0, 0.0)),
            PhysicalNoiseComponent("srp", "srp", states[:3], 1.0, direction=(0.0, 1.0, 0.0)),
            PhysicalNoiseComponent(
                "clock_offset", "clock_offset", (states[3],), 1.0, model="gauss_markov", correlation_time_s=900.0
            ),
            PhysicalNoiseComponent("clock_drift", "clock_drift", (states[4],), 1.0),
            PhysicalNoiseComponent("bias", "bias", (states[5],), 1.0),
            PhysicalNoiseComponent(
                "empirical_acceleration", "empirical_acceleration", states[:3], np.diag([0.2, 0.1, 0.05])
            ),
        ),
    )
    rng = np.random.default_rng(1606)
    true_scales = {
        name: value
        for name, value in zip(
            ("drag", "srp", "clock_offset", "clock_drift", "bias", "empirical_acceleration"),
            (2.0, 0.5, 1.8, 0.7, 1.2, 0.35),
            strict=True,
        )
    }
    all_names = tuple(true_scales)

    def make_arcs(prefix, count):
        result = []
        for arc_index in range(count):
            epochs = np.arange(1.0, 7.0)
            baseline = np.broadcast_to(np.eye(6) * 0.05, (len(epochs), 6, 6)).copy()
            contributions = {}
            for component_index, name in enumerate(all_names):
                direction = np.zeros(6)
                direction[component_index % 6] = 0.6 + 0.05 * component_index
                normalized_epoch = (epochs - 3.5) / 2.5
                contributions[name] = np.asarray(
                    [
                        np.outer(direction, direction)
                        * (1.0 + 0.1 * (component_index + 1) * normalized_epoch[epoch_index] ** (component_index + 1))
                        for epoch_index, _epoch in enumerate(epochs)
                    ]
                )
            total = baseline.copy()
            for name in all_names:
                total += true_scales[name] * contributions[name]
            residuals = np.asarray([rng.multivariate_normal(np.zeros(6), covariance) for covariance in total])
            result.append(CalibrationArc(f"{prefix}-{arc_index}", epochs, residuals, baseline, contributions))
        return tuple(result)

    training, confirmation = make_arcs("train-all", 40), make_arcs("confirm-all", 20)
    result = calibrate_process_noise(model, training, confirmation)
    assert result.status == "calibrated_with_confirmation"
    assert result.diagnostics["component_count"] == len(all_names)
    for name, expected in true_scales.items():
        assert result.scales[name] == pytest.approx(expected, rel=0.5)


def test_calibrated_discrete_q_is_accepted_by_shared_filter_step():
    model = ProcessNoiseModel(
        ("x", "y", "z", "vx", "vy", "vz"),
        (PhysicalNoiseComponent("empirical_acceleration", "empirical_acceleration", ("vx", "vy", "vz"), 1.0),),
    )
    generator, spectral = model.continuous_matrices()
    fitted = model.with_scales({"empirical_acceleration": 2.5})
    np.testing.assert_allclose(
        fitted.discrete_covariance(10.0),
        discrete_noise(generator, spectral * 2.5, 10.0),
    )

    class ConstantStateWithQ:
        def __init__(self, noise_model):
            self.noise_model = noise_model

        def transition(self, state, from_epoch_s, to_epoch_s, **_kwargs):
            dt_s = float(to_epoch_s) - float(from_epoch_s)
            return DynamicsStep(state, np.eye(6), self.noise_model.discrete_covariance(dt_s))

    class PositionMeasurement:
        def predict(self, state, _epoch_s, _observation, **_kwargs):
            jacobian = np.zeros((1, 6))
            jacobian[0, 0] = 1.0
            return MeasurementPrediction([state[0]], jacobian)

    frame = FrameContract(
        origin="earth",
        axes="inertial",
        epoch="2026-01-01T00:00:00Z",
        time_scale="seconds",
        units=("km",) * 3 + ("km/s",) * 3,
        component_order=("x", "y", "z", "vx", "vy", "vz"),
        provenance="process-noise test",
    )
    observations = tuple(ObservationRecord(epoch, [0.0], [[1.0]]) for epoch in (10.0, 20.0))
    problem = JointODProblem(
        0.0,
        np.zeros(6),
        np.eye(6),
        observations,
        JointStateLayout(("probe",)),
        {"probe": ConstantStateWithQ(fitted)},
        PositionMeasurement(),
        frame,
    )
    filtered = filter_estimate(problem, estimator="ekf")
    assert filtered.records[1].predicted_covariance[3, 3] > 0.0
    assert filtered.records[2].predicted_covariance[5, 5] > filtered.records[1].predicted_covariance[5, 5]


def test_clock_drift_accumulates_into_offset_with_the_observation_clock_model():
    model = ProcessNoiseModel(
        ("offset", "drift"), (PhysicalNoiseComponent("frequency", "clock_drift", ("drift",), 2.0),)
    )
    generator = np.array([[0.0, 1.0], [0.0, 0.0]])
    q = model.discrete_covariance(3.0, dynamics_jacobian=generator)
    np.testing.assert_allclose(q, [[18.0, 9.0], [9.0, 6.0]])
    assert generator[0, 1] == 1.0
    with pytest.raises(ValueError, match="dynamics_jacobian"):
        model.discrete_covariance(3.0, dynamics_jacobian=np.eye(3))


def test_clock_offset_noise_does_not_drive_clock_rate():
    model = ProcessNoiseModel(
        ("offset", "drift"), (PhysicalNoiseComponent("clock", "clock_offset", ("offset",), 1.0e-3),)
    )
    q = model.discrete_covariance(60.0, dynamics_jacobian=np.array([[0.0, 1.0], [0.0, 0.0]]))
    np.testing.assert_array_equal(q[1, :], [0.0, 0.0])
    assert q[0, 0] == pytest.approx(0.06)


def test_roundoff_skew_cannot_make_identical_noise_sources_identifiable():
    model = ProcessNoiseModel(
        ("x", "y"), tuple(PhysicalNoiseComponent(name, "bias", (name,), 1.0) for name in ("x", "y"))
    )
    skewed = np.array([[[1.0, 1e-11], [-1e-11, 1.0]]])
    arcs = [
        CalibrationArc(str(i), [0.0], [[2.0, 2.0]], [np.eye(2)], {"x": [np.eye(2)], "y": skewed})
        for i in range(7)
    ]
    with pytest.raises(ValueError, match="unidentifiable"):
        calibrate_process_noise(model, arcs[:5], arcs[5:])
    assert skewed[0, 0, 1] == 1e-11


def test_same_trace_in_distinct_directions_remains_identifiable():
    from sim.estimation.process_noise_calibration import _design_diagnostics

    arc = CalibrationArc(
        "orthogonal", [0.0], [[0.0, 0.0]], [np.eye(2)], {"x": [np.diag([1.0, 0.0])], "y": [np.diag([0.0, 1.0])]}
    )
    assert _design_diagnostics([arc], ["x", "y"])["design_rank"] == 2


def _orbit(step=5.0):
    from sim.dynamics.orbit.accelerations import OrbitContext
    from sim.dynamics.orbit.propagator import OrbitPropagator
    from sim.estimation.augmented_dynamics import AugmentedONPDynamics

    return AugmentedONPDynamics(
        propagator=OrbitPropagator(
            model="two_body", integrator="rk4", numeric_backend="python", acceleration_mode="off"
        ),
        context=OrbitContext(398600.4415, 300.0, 1.0, 2.2, 1.2),
        environment={},
        step_s=step,
        acceleration_spectral_density=[1e-12] * 3,
    )


def test_moving_force_response_matches_direct_onp_and_isotropic_van_loan():
    model = _orbit()
    x = np.array([7000.0, 0.0, 1.0, 0.0, 7.0, 2.0])
    state, transition, noise = model.predict(x, 0.0, 600.0)
    nominal, phi, g, k = model.predict_rtn_response(x, 0.0, 600.0)
    np.testing.assert_array_equal(nominal, state)
    np.testing.assert_array_equal(phi, transition)
    np.testing.assert_allclose(1e-12 * k.sum(axis=0), noise, rtol=1e-9, atol=1e-19)
    for axis in range(3):
        step = 1e-7 * np.eye(3)[axis]
        plus = model.with_rtn_acceleration(step)
        minus = model.with_rtn_acceleration(-step)
        fd = (plus.propagate_mean(x, 0.0, 600.0) - minus.propagate_mean(x, 0.0, 600.0)) / (2e-7)
        np.testing.assert_allclose(g[:, axis], fd, rtol=1e-4, atol=0.02)
        assert np.linalg.eigvalsh(k[axis]).min() > -1e-6
        assert plus.identity() != minus.identity()
        with pytest.raises(ValueError, match="already configured"):
            plus.with_rtn_acceleration(step)
    assert not model.propagator.plugins
    with pytest.raises(ValueError, match="finite RTN"):
        model.with_rtn_acceleration([np.nan, 0.0, 0.0])


def test_rtn_response_composes_with_a_shared_force_and_independent_noise():
    model = _orbit(10.0)
    x = np.array([7000.0, 0.0, 1.0, 0.0, 7.0, 2.0])
    _, _, g, k = model.predict_rtn_response(x, 0.0, 400.0)
    y, _, g1, k1 = model.predict_rtn_response(x, 0.0, 100.0)
    _, f, g2, k2 = model.predict_rtn_response(y, 100.0, 300.0)
    np.testing.assert_allclose(f @ g1 + g2, g, rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(f @ k1 @ f.T + k2, k, rtol=1e-8, atol=1e-7)
    _, _, g0, k0 = model.predict_rtn_response(x, 0.0, 0.0)
    assert not g0.any() and not k0.any()


@pytest.mark.parametrize("extra_index", [0, 6])
def test_calibration_rejects_undeclared_covariance_in_either_split(extra_index):
    model = ProcessNoiseModel(("x",), (PhysicalNoiseComponent("x", "bias", ("x",), 1.0),))
    arcs = []
    for i in range(7):
        contributions = {"x": [[[1.0]]]}
        if i == extra_index:
            contributions["extra"] = [[[3.0]]]
        arcs.append(CalibrationArc(str(i), [0.0], [[2.0]], [[[1.0]]], contributions))
    with pytest.raises(ValueError, match="unknown process-noise contributions.*extra"):
        calibrate_process_noise(model, arcs[:5], arcs[5:])


def test_variable_joint_process_calibration_keeps_each_sparse_date_intact():
    model = ProcessNoiseModel(
        ("vx", "vy", "vz"), (PhysicalNoiseComponent("future", "empirical_acceleration", ("vx", "vy", "vz"), 1e-12),)
    )

    def make(i):
        n = (i % 3) + 1
        return CalibrationArc(str(i), np.array([i]), np.full((1, n), 2.0), np.eye(n)[None], {"future": np.eye(n)[None]})

    arcs = [make(i) for i in range(16)]
    with pytest.raises(ValueError, match="one residual dimension"):
        calibrate_process_noise(model, arcs[:12], arcs[12:])
    fit = calibrate_process_noise(model, arcs[:12], arcs[12:], variable_joint_blocks=True)
    assert fit.scales["future"] == pytest.approx(3, abs=1e-4)
    assert fit.confirmation["whitened_mean"] is None
    assert fit.confirmation["block_dimensions"] == {"12": 1, "13": 2, "14": 3, "15": 1}
    assert fit.confirmation["whitened_rms"] == pytest.approx(1, abs=1e-4)


def test_onp_stochastic_integral_and_rtn_channels_use_rust(monkeypatch):
    from sim.estimation import augmented_dynamics

    reference, model = _orbit(), _orbit()
    model.propagator.numeric_backend = "rust"
    x = np.array([7000.0, 0.0, 1.0, 0.0, 7.0, 2.0])
    args = x, 0.0, 27.5
    expected = reference.predict(*args)
    response = reference.predict_rtn_response(*args)
    assert reference.last_noise_path == "python_van_loan"
    monkeypatch.setattr(augmented_dynamics, "expm", lambda *args: pytest.fail("unexpected SciPy path"))
    for actual, baseline in ((model.predict(*args), expected), (model.predict_rtn_response(*args), response)):
        for i, (a, b) in enumerate(zip(actual, baseline, strict=True)):
            atol = 1e-20 if len(actual) == 3 and i == 2 else 1e-9
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=atol)
    assert model.last_noise_path == "rust_stochastic_integrals"
    model.predict(*args[:2], 0.)
    assert model.last_noise_path is None
