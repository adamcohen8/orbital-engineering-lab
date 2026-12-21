"""U6 formation and multi-arc engineering controls."""

import numpy as np
import pytest

from sim.estimation.formation_arcs import (
    inspect_joint_arcs,
    project_relative_state,
    transport_boundary,
)
from sim.utils.frames import eci_relative_to_ric_rect


def _states():
    chief = np.array([7000.0, 120.0, 40.0, -0.12, 7.48, 0.93])
    deputy = np.array([7001.4, 121.2, 42.0, -0.118, 7.481, 0.931])
    return chief, deputy


def _joint_covariance(*, cross_scale=0.0, position_variance=0.01, velocity_variance=1e-6):
    diagonal = np.array([position_variance] * 3 + [velocity_variance] * 3)
    block = np.diag(diagonal)
    cross = cross_scale * block
    return np.block([[block, cross], [cross, block]])


def test_fixed_frame_relative_covariance_matches_direct_block_calculation():
    chief, deputy = _states()
    p = _joint_covariance(cross_scale=0.7)
    projected = project_relative_state(chief, deputy, p, frame="EME2000")
    j = np.hstack((-np.eye(6), np.eye(6)))
    np.testing.assert_allclose(projected["state"], deputy - chief)
    np.testing.assert_allclose(projected["jacobian"], j)
    np.testing.assert_allclose(projected["covariance"], j @ p @ j.T)
    independent = np.asarray(project_relative_state(chief, deputy, _joint_covariance(), frame="EME2000")["covariance"])
    common = np.asarray(projected["covariance"])
    assert np.trace(common) < 0.7 * np.trace(independent)


def test_rotating_frame_covariance_includes_uncertain_chief_axes():
    chief, deputy = _states()
    p = _joint_covariance(cross_scale=0.25, position_variance=2.5e-5, velocity_variance=2.5e-9)
    result = project_relative_state(chief, deputy, p, frame="RIC")
    predicted = np.asarray(result["covariance"])
    assert np.allclose(predicted, predicted.T)
    assert np.linalg.eigvalsh(predicted)[0] >= -1e-12

    # The finite-difference covariance is checked against the nonlinear frame
    # transform, not only against its own Jacobian.  This catches a frozen-axis
    # implementation that omits chief position/velocity uncertainty.
    rng = np.random.default_rng(1706)
    draws = rng.multivariate_normal(np.r_[chief, deputy], p, size=8000)
    transformed = np.array(
        [eci_relative_to_ric_rect(sample[6:], sample[:6], numeric_backend="python") for sample in draws]
    )
    empirical = np.cov(transformed, rowvar=False)
    np.testing.assert_allclose(np.diag(empirical), np.diag(predicted), rtol=0.12, atol=1e-9)

    # Holding the chief fixed changes the covariance, proving that chief-axis
    # uncertainty is represented rather than treated as a deterministic frame.
    fixed_chief = np.zeros((12, 12))
    fixed_chief[6:, 6:] = p[6:, 6:]
    fixed = np.asarray(project_relative_state(chief, deputy, fixed_chief, frame="RIC")["covariance"])
    assert np.trace(predicted) > np.trace(fixed)


def test_transport_boundary_includes_state_process_cross_terms():
    p = np.eye(12) * 0.2
    q = np.eye(12) * 0.3
    f = np.eye(12) * 1.1
    c = np.eye(12) * 0.1
    expected = f @ p @ f.T + f @ c + c.T @ f.T + q
    np.testing.assert_allclose(transport_boundary(p, f, q, cross=c), expected)
    np.testing.assert_allclose(transport_boundary(p, f, q), f @ p @ f.T + q)
    assert not np.allclose(transport_boundary(p, f, q, cross=c), transport_boundary(p, f, q))


def test_transport_boundary_rejects_nonphysical_cross_covariance():
    with pytest.raises(ValueError, match="Invalid joint covariance"):
        transport_boundary(np.eye(12), np.eye(12), np.eye(12), cross=np.eye(12) * 1.1)


def test_swapping_reference_roles_recomputes_relative_frame():
    chief, deputy = _states()
    p = _joint_covariance(cross_scale=0.2)
    swapped = np.block([[np.zeros((6, 6)), np.eye(6)], [np.eye(6), np.zeros((6, 6))]]) @ p
    swapped = swapped @ np.block([[np.zeros((6, 6)), np.eye(6)], [np.eye(6), np.zeros((6, 6))]])
    first = project_relative_state(chief, deputy, p, frame="EME2000")
    second = project_relative_state(deputy, chief, swapped, frame="EME2000")
    np.testing.assert_allclose(second["state"], -np.asarray(first["state"]))
    np.testing.assert_allclose(second["covariance"], first["covariance"])

    first_ric = project_relative_state(chief, deputy, p, frame="RIC")
    second_ric = project_relative_state(deputy, chief, swapped, frame="RIC")
    assert not np.allclose(second_ric["state"], -np.asarray(first_ric["state"]))
    np.testing.assert_allclose(np.linalg.norm(first_ric["state"][:3]), np.linalg.norm(second_ric["state"][:3]))


def _arc_request():
    chief, deputy = _states()
    p = _joint_covariance(cross_scale=0.4)
    return {
        "schema": "oel.joint_arcs.v1",
        "epoch_utc": "2026-01-01T00:00:00Z",
        "frame": "EME2000",
        "output_frame": "EME2000",
        "objects": ["chief", "deputy"],
        "roles": {"chief": "chief", "deputy": "deputy"},
        "cutoff_s": 15.0,
        "source_catalog": {"state-0": {"owner": "navigation"}},
        "arcs": [
            {
                "id": "arc-0",
                "objects": ["chief", "deputy"],
                "time_s": 0.0,
                "available_s": 0.0,
                "chief": chief.tolist(),
                "deputy": deputy.tolist(),
                "joint_covariance": p.tolist(),
                "sources": ["state-0", "tracking-0"],
                "source_roles": {"state-0": "state", "tracking-0": "clock"},
                "nuisance": {"clock_bias_s": 2.0e-4, "station_bias_km": [0.01, 0.0, 0.0]},
                "boundary": {"kind": "initial", "reason": "first delivered arc"},
            },
            {
                "id": "arc-gap",
                "objects": ["chief", "deputy"],
                "time_s": 10.0,
                "available_s": 10.0,
                "chief": (chief + np.array([0.1, 0, 0, 0, 0, 0])).tolist(),
                "deputy": (deputy + np.array([0.1, 0, 0, 0, 0, 0])).tolist(),
                "joint_covariance": (p * 1.2).tolist(),
                "sources": ["state-1"],
                "boundary": {
                    "kind": "gap",
                    "reason": "station outage",
                    "pre_state": {"chief": chief.tolist(), "deputy": deputy.tolist()},
                },
            },
            {
                "id": "arc-deferred",
                "objects": ["chief", "deputy"],
                "time_s": 20.0,
                "available_s": 30.0,
                "chief": chief.tolist(),
                "deputy": deputy.tolist(),
                "joint_covariance": p.tolist(),
                "sources": ["state-2"],
                "boundary": {"kind": "continuous", "parent": "arc-gap", "transition": np.eye(12).tolist(), "noise": np.eye(12).tolist()},
            },
        ],
    }


def test_multi_arc_replay_preserves_roles_sources_and_typed_gaps():
    result = inspect_joint_arcs(_arc_request())
    assert result["status"] == "complete"
    assert result["roles"] == {"chief": "chief", "deputy": "deputy"}
    assert len(result["rows"]) == 2
    assert result["rows"][0]["source_roles"]["tracking-0"] == "clock"
    assert result["rows"][0]["nuisance"]["clock_bias_s"] == pytest.approx(2e-4)
    assert result["rows"][1]["pre_relative"]["state"] == pytest.approx(
        (np.asarray(_states()[1]) - np.asarray(_states()[0])).tolist()
    )
    assert result["missing_intervals"] == [{"start_s": 0.0, "end_s": 10.0, "kind": "missing_data"}]
    assert result["unsupported_intervals"] == result["missing_intervals"]
    assert result["deferred_arcs"] == [{"id": "arc-deferred", "time_s": 20.0, "available_s": 30.0}]


def test_invalid_joint_arc_request_is_a_named_value_error():
    with pytest.raises(ValueError, match="joint_arcs"):
        inspect_joint_arcs({"object_id": "target"})


@pytest.mark.parametrize(
    "mutator",
    [
        lambda request: request["arcs"][1].update(objects=["deputy", "chief"]),
        lambda request: request["arcs"][1]["boundary"].update(parent="not-arc-0"),
        lambda request: request["arcs"][0].update(sources=[]),
        lambda request: request.update(roles={"chief": "deputy", "deputy": "chief"}),
    ],
)
def test_multi_arc_consistency_checks(mutator):
    request = _arc_request()
    mutator(request)
    with pytest.raises(ValueError, match="joint_arcs"):
        inspect_joint_arcs(request)


def test_reset_and_impulsive_boundaries_keep_pre_covariance_and_transition_noise():
    chief, deputy = _states()
    p = _joint_covariance()
    request = _arc_request()
    request["cutoff_s"] = 30
    request["arcs"] = request["arcs"][:1]
    request["arcs"].append(
        {
            "id": "arc-reset",
            "objects": ["chief", "deputy"],
            "time_s": 10.0,
            "available_s": 10.0,
            "chief": chief.tolist(),
            "deputy": deputy.tolist(),
            "joint_covariance": (p * 2).tolist(),
            "sources": ["reset"],
            "boundary": {"kind": "reset", "parameter_reset": {"clock": "new"}},
        }
    )
    request["arcs"].append(
        {
            "id": "arc-impulse",
            "objects": ["chief", "deputy"],
            "time_s": 20.0,
            "available_s": 20.0,
            "chief": chief.tolist(),
            "deputy": deputy.tolist(),
            "pre_state": {"chief": chief.tolist(), "deputy": deputy.tolist()},
            "sources": ["burn"],
            "boundary": {
                "kind": "impulse",
                "parent": "arc-reset",
                "participant": "deputy",
                "transition": np.eye(12).tolist(),
                "noise": (np.eye(12) * 1e-5).tolist(),
                "pre_joint_covariance": (p * 2).tolist(),
            },
        }
    )
    result = inspect_joint_arcs(request)
    assert result["reset_intervals"] == [{"start_s": 0.0, "end_s": 10.0, "kind": "parameter_reset"}]
    row = result["rows"][2]
    np.testing.assert_allclose(row["pre_joint_covariance"], (p * 2).tolist())
    assert row["boundary_details"]["participant"] == "deputy"
