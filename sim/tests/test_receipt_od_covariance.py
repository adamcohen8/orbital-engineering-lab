"""Focused contract and owner tests for executable OD covariance receipts."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sim.receipts.od_covariance import METHODS, run, validate


def _write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return path


def _diagnostic_packet():
    return {
        "schema": "oel.od_covariance.v1",
        "object_id": "receipt-test",
        "innovations": [
            {
                "arc_id": "arc-0",
                "day": "2026-01-01",
                "horizon_s": 60,
                "sample_ids": ["r", "v"],
                "innovations": [0.1, -0.2],
                "joint_covariance": [[1.0, 0.1], [0.1, 2.0]],
            }
        ],
    }


def _sequential_development():
    rng = np.random.default_rng(1606003)
    errors = rng.normal(size=(20, 6))
    covariance = np.repeat(np.eye(6)[None], 20, axis=0)
    return {
        "development_ids": [f"dev-{i:02d}" for i in range(20)],
        "candidate_evaluations": [
            {
                "policy": {"model": "white_acceleration", "spectral_density": [1e-14, 1e-14, 1e-14]},
                "errors": errors.tolist(),
                "covariances": covariance.tolist(),
            },
            {
                "policy": {"model": "white_acceleration", "spectral_density": [2e-14, 2e-14, 2e-14]},
                "errors": (errors * 1.1).tolist(),
                "covariances": (covariance * 1.2).tolist(),
            },
        ],
        "envelope": {"regime": "synthetic", "cadence_s": 60},
    }


def _physical_development():
    def arc(name, count):
        return {
            "arc_id": name,
            "epochs_s": [0.0, 60.0],
            "residuals": [[0.1], [-0.2]],
            "baseline_covariances": [[[0.5]], [[0.5]]],
            "component_covariances": {"clock_bias": [[[0.5]], [[0.5]]]},
        }

    return {
        "training_arcs": [arc(f"train-{i}", i) for i in range(5)],
        "confirmation_arcs": [arc(f"confirm-{i}", i) for i in range(2)],
        "envelope": {"regime": "synthetic-clock", "cadence_s": 60},
    }


def _physical_settings():
    return {
        "model": {
            "state_names": ["clock_bias"],
            "components": [
                {
                    "name": "clock_bias",
                    "kind": "bias",
                    "injection_state_names": ["clock_bias"],
                    "spectral_density": 1.0,
                    "model": "random_walk",
                }
            ],
        },
        "envelope": {"regime": "synthetic-clock", "cadence_s": 60},
        "minimum_training_arcs": 5,
        "minimum_confirmation_arcs": 2,
    }


def test_methods_are_unique_and_settings_exclude_method(tmp_path):
    assert len(METHODS) == len(set(METHODS))
    source = _write(tmp_path / "packet.json", _diagnostic_packet())
    validate("diagnose", {}, {"packet": source})
    with pytest.raises(ValueError, match="exclude"):
        validate("diagnostics", {"method": "diagnostics"}, {"packet": source})
    with pytest.raises(ValueError, match="unsupported"):
        validate("made_up", {}, {"packet": source})


def test_diagnostics_rejects_unknown_alias_instead_of_single_source_fallback(tmp_path):
    source = _write(tmp_path / "actual.json", _diagnostic_packet())
    with pytest.raises(ValueError, match="supplied sources"):
        validate("diagnostics", {"packet": "missing"}, {"actual": source})


def test_diagnostics_delegates_and_writes_json_safe_receipt(tmp_path):
    source = _write(tmp_path / "packet.json", _diagnostic_packet())
    result = run("diagnostics", {}, {"packet": source}, tmp_path / "out")
    assert result["schema"] == "oel.od_covariance_receipt.v1"
    assert result["owner"].endswith("covariance_diagnostics.diagnose")
    assert result["evidence"]["schema"] == "oel.od_covariance_report.v1"
    assert json.loads((tmp_path / "out" / "od_covariance_receipt.json").read_text())["method"] == "diagnostics"


def test_propagation_uses_earth_onp_and_joint_covariance_owner(tmp_path):
    settings = {
        "epoch_utc": "2026-01-01T00:00:00",
        "duration_s": 120.0,
        "step_s": 10.0,
        "initial_state": [7000.0, 0.0, 0.0, 0.0, 7.54605329, 0.0],
        "parameter_names": ["x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"],
        "parameter_covariance": (np.eye(6) * 1e-8).tolist(),
        "parameter_steps": [1e-3] * 3 + [1e-6] * 3,
        "times_s": [0.0, 60.0, 120.0],
    }
    result = run("propagate", settings, {}, tmp_path / "out")
    evidence = result["evidence"]
    assert result["owner"].endswith("propagate_joint_covariance")
    assert result["engine"].endswith("od_dynamics.EarthONP")
    assert len(evidence["records"]) == 3
    assert evidence["records"][0]["state_eci_km_km_s"] == pytest.approx(settings["initial_state"])
    assert evidence["empirically_calibrated"] is False


def test_propagation_validates_and_binds_additive_process_covariance_source(tmp_path):
    settings = {
        "epoch_utc": "2026-01-01T00:00:00",
        "duration_s": 60.0,
        "step_s": 10.0,
        "initial_state": [7000.0, 0.0, 0.0, 0.0, 7.54605329, 0.0],
        "parameter_covariance": (np.eye(6) * 1e-8).tolist(),
        "times_s": [0.0, 60.0],
        "process_covariances_source": "q",
    }
    source = _write(tmp_path / "q.json", {"covariances": (np.repeat(np.eye(6)[None], 2, axis=0) * 1e-7).tolist()})
    validate("propagate", settings, {"q": source})
    result = run("propagate", settings, {"q": source}, tmp_path / "q-out")
    assert result["evidence"]["process_noise_supplied"] is True
    from sim.tests.test_receipt_handoff import check_od_transfer

    check_od_transfer(tmp_path, "propagate", settings, {"q": source})
    assert result["evidence"]["records"][1]["covariance_eci_km_km_s"][0][0] > 1e-7


def test_propagation_requires_times_before_numeric_conversion():
    with pytest.raises(ValueError, match="times_s"):
        validate(
            "propagate",
            {
                "epoch_utc": "2026-01-01T00:00:00",
                "initial_state": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
                "parameter_covariance": np.eye(6).tolist(),
            },
            {},
        )


def test_process_noise_learn_apply_preserves_disjointness(tmp_path):
    source = _write(tmp_path / "development.json", _sequential_development())
    settings = {"envelope": {"regime": "synthetic", "cadence_s": 60}}
    learned = run("process_noise_learn", settings, {"development": source}, tmp_path / "learned")
    profile_path = tmp_path / "learned" / "od_covariance_receipt.json"
    apply_settings = {
        "envelope": settings["envelope"],
        "trial_ids": ["qualification-0", "qualification-1"],
        "profile_sha256": learned["profile_sha256"],
    }
    applied = run("process_noise_apply", apply_settings, {"profile": profile_path}, tmp_path / "applied")
    assert applied["application_status"] == "applied_to_disjoint_trials"
    assert applied["process_noise"]["model"] == "white_acceleration"
    with pytest.raises(ValueError, match="disjoint|overlap"):
        run(
            "process_noise_apply",
            {**apply_settings, "trial_ids": ["dev-00"]},
            {"profile": profile_path},
            tmp_path / "bad-overlap",
        )


def test_physical_process_noise_learn_and_apply_uses_van_loan_owner(tmp_path):
    source = _write(tmp_path / "physical.json", _physical_development())
    learned = run("process_noise_learn", _physical_settings(), {"calibration": source}, tmp_path / "physical-learn")
    profile_path = tmp_path / "physical-learn" / "od_covariance_receipt.json"
    applied = run(
        "process_noise_apply",
        {
            "envelope": {"regime": "synthetic-clock", "cadence_s": 60},
            "trial_ids": ["qualification"],
            "dt_s": [0.0, 60.0],
            "profile_sha256": learned["profile_sha256"],
        },
        {"profile": profile_path},
        tmp_path / "physical-apply",
    )
    assert applied["profile_kind"] == "physical_process_noise"
    assert len(applied["discrete_covariances"]) == 2
    assert applied["discrete_covariances"][1][0][0] > 0.0
    with pytest.raises(ValueError, match="profile_sha256"):
        run(
            "process_noise_apply",
            {
                "envelope": {"regime": "synthetic-clock", "cadence_s": 60},
                "trial_ids": ["qualification"],
                "profile_sha256": "0" * 64,
            },
            {"profile": profile_path},
            tmp_path / "physical-apply-bad-digest",
        )
