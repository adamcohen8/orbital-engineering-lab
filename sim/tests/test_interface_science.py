"""Contract tests for the thin ORBINT science owner adapters."""

from __future__ import annotations

import copy
import json
import runpy
from pathlib import Path

import pytest

from sim.estimation.forecast_tools import predict as owner_predict
from sim.estimation.forecast_tools import propagate as owner_propagate
from sim.estimation.uncertainty_propagation import build_uncertainty_packet
from sim.orbint.hypotheses import issue_models
from sim.orbint.interface_science import ROUTES, dispatch

_ROOT = Path(__file__).resolve().parents[2]
_FORCE_GENERATE = runpy.run_path(str(_ROOT / "examples/tracking_od/force_properties.py"))["generate"]
_POLICY_EXAMPLE = runpy.run_path(str(_ROOT / "examples/tracking_od/policy_study.py"))


def sample_cases() -> dict[str, dict]:
    """Small JSON requests used by Python/installed-interface parity checks."""

    rows = [
        {
            "time_s": float(time_s),
            "available_s": float(time_s),
            "source": "sample-source",
            "group": "sample-arc",
            "measurement_id": f"sample-{time_s}",
            "residual": 5.0 if time_s >= 2 else 0.0,
            "sigma": 1.0,
        }
        for time_s in range(5)
    ]
    behavior = {
        "request": {
            "rows": rows,
            "policy": {
                "threshold_sigma": 4.0,
                "min_persistence": 3,
                "max_gap_s": 2.0,
                "min_coverage_fraction": 0.5,
            },
            "cutoff_s": 4.0,
        }
    }
    identifiability = {
        "request": {
            "schema": "oel.physical_observability.request.v1",
            "design": [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]],
            "row_ids": ["sample-r0", "sample-r1", "sample-r2"],
            "parameter_names": ["bias", "scale"],
            "parameter_units": ["km", "1"],
            "nuisance_names": ["bias"],
            "physical_names": ["scale"],
            "measurement_covariance": [1.0, 1.0, 1.0],
            "model": {"family": "sample", "revision": "interface-science-v1"},
        }
    }
    prediction_request = {
        "epoch_utc": "2000-01-01T12:00:00Z",
        "issue_cutoff_s": 900,
        "trajectory": {
            "object_id": "OEL-SAT",
            "frame": "EME2000",
            "times_s": [901, 902, 903],
            "states": [[6878.0, 0.0, 0.0, 0.0, 7.0, 0.0]] * 3,
        },
        "requests": [
            {
                "measurement_id": f"s{time_s}",
                "time_s": time_s,
                "kind": "ground",
                "available_s": 0,
                "station_id": "S",
                "station": {"id": "S", "lat_deg": 10.0, "lon_deg": 79.0, "alt_km": 0.0},
                "components": ["range_km"],
                "units": ["km"],
                "uncertainty": {"matrix": [[0.01]]},
                "mask": True,
                "measurement_semantics": "reduced_geometric",
            }
            for time_s in [901, 902, 903]
        ],
    }
    prediction = owner_predict(prediction_request)
    force_request = _FORCE_GENERATE("weak_short_arc")
    return {
        "characterize_behavior": behavior,
        "assess_identifiability": identifiability,
        "predict_measurements": {"request": prediction_request},
        "propagate_uncertainty": {
            "prediction": prediction,
            "request": {"common_station_sigma": {"range_km": 0.01}},
        },
        "verify_uncertainty": {
            "request": {
                "packet": build_uncertainty_packet(
                    # A packet-only verification is a digest check, not a coverage claim.
                    forecast=None,
                    predictive_score={"status": "sample"},
                )
            }
        },
        "estimate_properties": {"kind": "forces", "request": force_request},
    }


def test_routes_are_discoverable_four_tuples() -> None:
    expected = {
        "characterize_behavior",
        "estimate_properties",
        "assess_identifiability",
        "predict_measurements",
        "propagate_uncertainty",
        "verify_uncertainty",
        "inspect_knowledge",
        "inspect_joint_arcs",
    }
    assert set(ROUTES) == expected
    for mode, required, optional, description in ROUTES.values():
        assert mode in {"read", "compute", "write", "unsupported"}
        assert isinstance(required, str)
        assert isinstance(optional, str)
        assert description


def test_supported_sample_cases_return_owner_documents_directly() -> None:
    for action, args in sample_cases().items():
        result = dispatch(action, args)
        assert isinstance(result, dict)
        assert result.get("status") != "unsupported"
    assert (
        dispatch("predict_measurements", sample_cases()["predict_measurements"])["schema"]
        == "oel.measurement_prediction.v1"
    )


def test_property_estimation_routes_the_exact_force_owner() -> None:
    result = dispatch("estimate_properties", sample_cases()["estimate_properties"])
    assert result["data"]["schema"] == "oel.orbint.force_properties.v1"
    assert result["data"]["intent_established"] is False


def test_characterize_behavior_delegates_without_mutating_request() -> None:
    args = copy.deepcopy(sample_cases()["characterize_behavior"])
    original = copy.deepcopy(args)
    result = dispatch("characterize_behavior", args)
    assert result["schema"] == "oel.orbint.change_timeline.v1"
    assert result["policy_frozen"] is True
    assert args == original


def test_identifiability_delegates_to_physical_observability() -> None:
    result = dispatch("assess_identifiability", sample_cases()["assess_identifiability"])
    assert result["schema"] == "oel.physical_observability.v1"
    assert result["owner"] == "sim.estimation.arc_observability"
    assert result["data_only"]["physical_rank_after_nuisance_projection"] == 1


def test_prediction_and_uncertainty_match_existing_json_owners() -> None:
    cases = sample_cases()
    prediction = dispatch("predict_measurements", cases["predict_measurements"])
    assert prediction == owner_predict(cases["predict_measurements"]["request"])
    uncertainty = dispatch("propagate_uncertainty", cases["propagate_uncertainty"])
    expected = owner_propagate(prediction, cases["propagate_uncertainty"]["request"])
    assert uncertainty == expected


def test_uncertainty_packet_digest_check_is_read_only() -> None:
    args = copy.deepcopy(sample_cases()["verify_uncertainty"])
    original = copy.deepcopy(args)
    result = dispatch("verify_uncertainty", args)
    assert result["schema"] == "oel.uncertainty_propagation.v1"
    assert result["verified"] is True
    assert args == original


def test_untrusted_module_and_callable_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="executable"):
        dispatch("assess_identifiability", {"request": {"module": "evil"}})
    with pytest.raises(ValueError, match="JSON values"):
        dispatch("assess_identifiability", {"request": {"callback": lambda: None}})


def test_joint_projection_requires_an_explicit_two_object_arc():
    assert ROUTES["inspect_joint_arcs"][0] == "read"
    with pytest.raises(ValueError, match="joint_arcs"):
        dispatch("inspect_joint_arcs", {"request": {"object_id": "target"}})


def test_inspect_knowledge_projects_only_the_pinned_f_belief() -> None:
    _question, discovery, _selection, _confirmation = _POLICY_EXAMPLE["generate"]("altitude")
    issue = issue_models(
        discovery,
        _POLICY_EXAMPLE["navigation_study"](),
        expected_sha256=discovery["sha256"],
    )
    forecast = next(
        item
        for item in issue["data"]["search"]["data"]["issued"]["data"]["forecasts"]
        if item["variant"].get("decisions") and item["variant"]["decisions"][0].get("belief") is not None
    )
    result = dispatch(
        "inspect_knowledge",
        {
            "issue": issue,
            "expected_sha256": issue["sha256"],
            "model_id": forecast["ids"][0],
            "decision_index": 0,
        },
    )
    assert result["schema"] == "oel.orbint.knowledge_record.v1"
    assert result["status"] == "ready"
    assert result["belief"] == forecast["variant"]["decisions"][0]["belief"]
    assert result["truth_excluded"] is True
    assert "truth_state" not in json.dumps(result)


def test_unknown_action_reports_capability_gap() -> None:
    result = dispatch("invented_action", {})
    assert result["status"] == "unsupported"
    assert result["available_actions"] == sorted(ROUTES)
