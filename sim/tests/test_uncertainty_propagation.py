"""Regression tests for the shared v1.7 uncertainty contract."""

import numpy as np
import pytest

from sim.estimation.uncertainty_propagation import (
    CrossCovariance,
    UncertaintyLedger,
    UncertaintySource,
    build_uncertainty_packet,
    forecast_nonlinear_uncertainty,
    propagate_from_initial_partials,
    propagate_linear_uncertainty,
    score_uncertainty_prediction,
    verify_uncertainty_packet,
)


def _source(source_id, covariance, *, scope="state", kind="state", treatment="assumed"):
    return UncertaintySource(source_id, kind, np.asarray(covariance, dtype=float), scope=scope, treatment=treatment)


def test_ledger_assembles_correlated_blocks_and_rejects_double_use():
    state = _source("fit-state", np.diag([1.0, 1.0]), scope="initial_state", treatment="estimated")
    process = _source(
        "process",
        np.asarray([np.diag([0.1, 0.1]), np.diag([0.2, 0.2])]),
        scope="process",
    )
    measurement = _source(
        "common-clock",
        [[0.25, 0.10], [0.10, 0.25]],
        scope="measurement",
        kind="measurement",
    )
    ledger = UncertaintyLedger((state, process, measurement))
    assert ledger.process_covariance(2, ["process"]).shape == (2, 2, 2)
    roles = ledger.assert_single_use(
        {"initial_state": ["fit-state"], "process": ["process"], "measurement": ["common-clock"]}
    )
    assert roles["measurement"] == ("common-clock",)
    with pytest.raises(ValueError, match="double-counted"):
        ledger.assert_single_use({"initial_state": ["fit-state"], "measurement": ["fit-state"]})


def test_ledger_dependency_validation_accepts_forward_references_and_lists_only_unknown_ids():
    dependent = UncertaintySource("dependent", "model", np.eye(1), dependencies=("base",))
    base = UncertaintySource("base", "state", np.eye(1))
    ledger = UncertaintyLedger((dependent, base))
    assert ledger.source_ids == ("dependent", "base")
    assert ledger.source("base") is base

    missing = UncertaintySource("missing", "model", np.eye(1), dependencies=("z", "base", "a"))
    with pytest.raises(ValueError) as exc:
        UncertaintyLedger((dependent, missing, base))
    assert str(exc.value) == "source 'missing' has unknown dependencies: ['a', 'z']"


def test_ledger_rejects_dependency_cycles():
    first = UncertaintySource("first", "model", np.eye(2), dependencies=("second",))
    second = UncertaintySource("second", "model", np.eye(2), dependencies=("first",))
    with pytest.raises(ValueError, match="acyclic"):
        UncertaintyLedger((first, second))


def test_ledger_requires_dependencies_and_declared_shared_terms():
    base = UncertaintySource("base", "state", np.eye(1))
    dependent = UncertaintySource("dependent", "model", np.eye(1), dependencies=("base",))
    with pytest.raises(ValueError, match="omits dependencies"):
        UncertaintyLedger((base, dependent)).assert_single_use({"initial_state": ["dependent"]})

    left = UncertaintySource("left", "state", np.eye(1), correlation_group="shared")
    right = UncertaintySource("right", "state", np.eye(1), correlation_group="shared")
    with pytest.raises(ValueError, match="correlation group"):
        UncertaintyLedger((left, right)).assert_single_use({"initial_state": ["left", "right"]})


def test_ledger_rejects_unsupported_cross_role_and_unweighted_alternative():
    state = UncertaintySource("state", "state", np.eye(1))
    measurement = UncertaintySource("measurement", "measurement", np.eye(1))
    cross = CrossCovariance("state", "measurement", [[0.1]])
    ledger = UncertaintyLedger((state, measurement), (cross,))
    with pytest.raises(ValueError, match="between roles"):
        ledger.assert_single_use({"initial_state": ["state"], "measurement": ["measurement"]})

    alternative = UncertaintySource("alt", "model", np.eye(1), treatment="alternative")
    with pytest.raises(ValueError, match="unweighted alternative"):
        UncertaintyLedger((alternative,)).covariance(["alt"])


def test_linear_joint_transport_preserves_common_measurement_and_process_terms():
    ledger = UncertaintyLedger(
        (
            _source("state", np.diag([1.0, 1.0]), scope="initial_state"),
            _source("process", [np.diag([0.1, 0.1]), np.diag([0.2, 0.2])], scope="process"),
            _source("clock", [[0.25, 0.10], [0.10, 0.25]], scope="measurement", kind="measurement"),
        )
    )
    result = propagate_linear_uncertainty(
        transitions=np.stack([np.eye(2), np.eye(2)]),
        measurement_partials=[[[1.0, 0.0]], [[1.0, 0.0]]],
        ledger=ledger,
        initial_source_ids=["state"],
        process_source_ids=["process"],
        measurement_source_ids=["clock"],
    )
    expected = np.asarray([[1.35, 1.20], [1.20, 1.55]])
    np.testing.assert_allclose(result.covariance, expected)
    assert result.metadata["measurement_row_count"] == 2
    assert result.metadata["ledger_digest"] == ledger.digest
    assert result.digest


def test_linear_source_and_raw_covariance_cannot_be_combined():
    ledger = UncertaintyLedger((_source("state", np.eye(2), scope="initial_state"),))
    with pytest.raises(ValueError, match="double-count"):
        propagate_linear_uncertainty(
            initial_covariance=np.eye(2),
            transitions=[np.eye(2)],
            process_covariances=[np.zeros((2, 2))],
            measurement_partials=[[[1.0, 0.0]]],
            measurement_covariance=np.eye(1),
            ledger=ledger,
            initial_source_ids=["state"],
        )


def test_cross_covariance_ledger_supports_different_parameter_dimensions():
    left = _source("state", np.eye(2), scope="initial_state")
    right = _source("bias", np.array([[0.5]]), scope="parameter", kind="bias")
    # The full block remains positive definite.
    ledger = UncertaintyLedger((left, right), (CrossCovariance("state", "bias", [[0.1], [0.0]]),))
    block = ledger.block_covariance(["state", "bias"])
    np.testing.assert_allclose(block, [[1.0, 0.0, 0.1], [0.0, 1.0, 0.0], [0.1, 0.0, 0.5]])
    with pytest.raises(ValueError, match="identical covariance shapes"):
        ledger.covariance(["state", "bias"])


def test_initial_partials_path_does_not_apply_a_second_transition():
    result = propagate_from_initial_partials(
        initial_covariance=np.diag([2.0, 3.0]),
        prediction_partials=[[2.0, 0.0], [0.0, 1.0]],
        measurement_covariance=np.diag([0.1, 0.2]),
    )
    np.testing.assert_allclose(result.covariance, np.diag([8.1, 3.2]))
    assert result.metadata["transport_already_in_partials"] is True


def test_student_t_scoring_is_supported_without_replacing_gaussian_baseline():
    gaussian = score_uncertainty_prediction(
        [1.0, 0.0],
        np.asarray([[1.0, 0.25], [0.25, 2.0]]),
        sample_ids=["a", "b"],
        arc_id="arc-1",
        model="gaussian",
    )
    heavy = score_uncertainty_prediction(
        [1.0, 0.0],
        np.asarray([[1.0, 0.25], [0.25, 2.0]]),
        sample_ids=["a", "b"],
        arc_id="arc-1",
        model={"family": "student_t", "nu": 6.0, "shape_multiplier": 1.2},
    )
    assert gaussian["distribution"] == "gaussian"
    assert heavy["distribution"] == "student_t"
    assert heavy["covariance_multiplier"] > 1.2
    assert heavy["score_digest"] != gaussian["score_digest"]


class _LinearForecastModel:
    duration_s = 100.0

    def propagate(self, state, start_s, end_s):
        del start_s, end_s
        return np.asarray(state, dtype=float)

    def transition(self, state, start_s, end_s):
        del start_s, end_s
        return np.asarray(state, dtype=float), np.eye(6)


def test_nonlinear_adapter_delegates_to_maintained_owner_and_binds_sources():
    ledger = UncertaintyLedger((_source("initial", np.eye(6), scope="initial_state"),))
    result = forecast_nonlinear_uncertainty(
        _LinearForecastModel(),
        np.ones(6),
        None,
        [0.0, 50.0],
        method="stm",
        ledger=ledger,
        initial_source_ids=["initial"],
    )
    assert result.successful
    np.testing.assert_allclose(result.covariances[0], np.eye(6))
    assert result.metadata["source_ids"] == ["initial"]
    assert result.metadata["uncertainty_schema"]


def test_packet_digest_is_reproducible_and_detects_mutation():
    ledger = UncertaintyLedger((_source("state", np.eye(2)),))
    packet = build_uncertainty_packet(ledger=ledger, metadata={"case": "correlated-control"})
    assert verify_uncertainty_packet(packet)
    changed = dict(packet)
    changed["metadata"] = {"case": "changed"}
    assert not verify_uncertainty_packet(changed)
