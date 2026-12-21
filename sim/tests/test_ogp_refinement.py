"""Focused contract and leakage checks for the ORBINT OGP refinement owner."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from sim.dynamics.orbit.ogp import ogp_propagate_teme_batch_accelerated
from sim.dynamics.orbit.tle import parse_tle_lines
from sim.orbint.ogp_refinement import (
    REQUEST_SCHEMA,
    ROUTES,
    dispatch,
)

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = json.loads((ROOT / "rust/oel-orbit/benchmarks/ogp_differential_v1.json").read_text())


@pytest.fixture(scope="module")
def ogp_request():
    truth = parse_tle_lines(*PROTOCOL["controls"]["leo"])
    times = truth.epoch_jd_utc + np.arange(14, dtype=float) * 20.0 / 1440.0
    propagated = ogp_propagate_teme_batch_accelerated([truth], (times - truth.epoch_jd_utc) * 1440.0, backend="rust")
    assert np.all(propagated.success)
    return {
        "schema": REQUEST_SCHEMA,
        "mode": "targeted",
        "template_tle": {"line1": truth.line1, "line2": truth.line2},
        "observations": {
            "times_jd_utc": times.tolist(),
            "positions_teme_km": propagated.position_teme_km[0].tolist(),
            "velocities_teme_km_s": propagated.velocity_teme_km_s[0].tolist(),
            "fit_until_jd_utc": float(times[9]),
        },
        "hypotheses": [
            {"id": "phase-a", "concept_id": "phase", "overrides": {"mean_anomaly_deg": truth.mean_anomaly_deg + 0.1}},
            {"id": "phase-b", "concept_id": "phase", "overrides": {"mean_anomaly_deg": truth.mean_anomaly_deg + 0.3}},
        ],
        "fit_options": {"max_nfev": 12, "propagation_backend": "scalar_reference"},
    }


def test_routes_are_discoverable_and_dispatch_rejects_unknown() -> None:
    assert {"plan_ogp_refinement", "refine_ogp", "run_ogp_refinement", "inspect_ogp_refinement"} <= set(ROUTES)
    for mode, required, optional, description in ROUTES.values():
        assert mode in {"read", "compute", "write", "unsupported"}
        assert isinstance(required, str) and isinstance(optional, str) and description
    response = dispatch("unknown_ogp_action", {})
    assert response["status"] == "unsupported"


def test_targeted_plan_is_read_only_and_preserves_holdout(ogp_request) -> None:
    original = copy.deepcopy(ogp_request)
    plan = dispatch("plan_ogp_refinement", {"request": ogp_request})
    assert plan["data"]["status"] == "planned"
    assert plan["data"]["counts"] == {
        "declared": 2,
        "scheduled": 2,
        "deferred": 0,
        "fit_samples": 10,
        "holdout_samples": 4,
    }
    assert ogp_request == original


def test_brute_force_grid_is_bounded_and_stable(ogp_request) -> None:
    trial = copy.deepcopy(ogp_request)
    trial["mode"] = "brute_force"
    trial["hypotheses"] = [{"id": "grid", "concept_id": "same-concept"}]
    trial["parameter_grid"] = {"mean_anomaly_deg": [10.0, 10.1, 10.2]}
    plan = dispatch("plan_ogp_refinement", {"request": trial})
    data = plan["data"]
    assert data["counts"]["scheduled"] == 3
    assert [row["id"] for row in data["candidates"]] == ["grid/v0000", "grid/v0001", "grid/v0002"]
    assert data["mode"] == "brute_force"


def test_real_original_fit_and_explicit_analytic_gap(ogp_request) -> None:
    result = dispatch("refine_ogp", {"request": ogp_request})
    data = result["data"]
    assert data["status"] == "complete"
    assert data["observation_partition"]["hidden_rows_can_change_fit"] is False
    assert data["counts"]["original_complete"] == 2
    for pair in data["candidates"]:
        assert pair["matched_inputs"]["original_budget_nfev"] == pair["matched_inputs"]["refined_budget_nfev"]
        assert pair["original"]["status"] == "complete"
        assert pair["original"]["summary"]["final_holdout"]["sample_count"] == 4
        if pair["refined"]["status"] == "unsupported":
            assert "jacobian" in pair["refined"]["reason"].lower()


def test_holdout_mutation_does_not_change_either_fit(ogp_request) -> None:
    base = dispatch("refine_ogp", {"request": ogp_request})["data"]
    changed_request = copy.deepcopy(ogp_request)
    changed_request["observations"]["positions_teme_km"][-1][0] += 10.0
    changed = dispatch("refine_ogp", {"request": changed_request})["data"]
    for before, after in zip(base["candidates"], changed["candidates"]):
        assert before["original"]["report"]["estimated_elements"] == after["original"]["report"]["estimated_elements"]
        assert (
            before["original"]["report"]["state_space_metrics"]["final_fit"]
            == after["original"]["report"]["state_space_metrics"]["final_fit"]
        )
        assert before["original"]["summary"]["final_holdout"] != after["original"]["summary"]["final_holdout"]


def test_support_separates_near_and_deep_limits() -> None:
    support = dispatch("inspect_ogp_refinement", {})
    assert support["schema"] == "oel.orbint.ogp_refinement_support.v1"
    assert {row["regime"] for row in support["regimes"]} == {"sgp4", "sdp4"}
    assert all(row["finite_difference"]["supported"] for row in support["regimes"])
    assert all("limits" in row for row in support["regimes"])


def test_native_near_earth_pair_when_jacobian_binding_is_installed(ogp_request) -> None:
    native = pytest.importorskip("oel_rust_orbit")
    batch = getattr(native, "OGPObservationBatch", None)
    if batch is None or not hasattr(batch, "residual_jacobian_bytes"):
        pytest.skip("Requires the D6 full native OGP observation Jacobian binding")
    trial = copy.deepcopy(ogp_request)
    trial["fit_options"]["propagation_backend"] = "rust"
    result = dispatch("refine_ogp", {"request": trial})["data"]
    assert result["counts"]["refined_complete"] == 2
    assert all(row["refined"]["summary"]["used_jacobian"] == "analytic" for row in result["candidates"])


def test_native_deep_space_pair_when_wheel_advertises_dsd4_derivatives() -> None:
    native = pytest.importorskip("oel_rust_orbit")
    if not getattr(native, "OGP_DEEP_SPACE_DERIVATIVES", False):
        pytest.skip("Installed wheel does not advertise OGP-dSDP4 derivatives")
    truth = parse_tle_lines(*PROTOCOL["controls"]["geo"])
    times = truth.epoch_jd_utc + np.arange(14, dtype=float) * 120.0 / 1440.0
    propagated = ogp_propagate_teme_batch_accelerated([truth], (times - truth.epoch_jd_utc) * 1440.0, backend="rust")
    assert np.all(propagated.success)
    request = {
        "schema": REQUEST_SCHEMA,
        "mode": "targeted",
        "template_tle": {"line1": truth.line1, "line2": truth.line2},
        "observations": {
            "times_jd_utc": times.tolist(),
            "positions_teme_km": propagated.position_teme_km[0].tolist(),
            "velocities_teme_km_s": propagated.velocity_teme_km_s[0].tolist(),
            "fit_until_jd_utc": float(times[9]),
        },
        "hypotheses": [{"id": "geo", "concept_id": "deep-fixed-epoch"}],
        "fit_options": {"max_nfev": 24, "propagation_backend": "rust"},
    }
    result = dispatch("refine_ogp", {"request": request})["data"]
    pair = result["candidates"][0]
    assert pair["regime"] == "sdp4"
    assert pair["original"]["status"] == pair["refined"]["status"] == "complete"
    assert pair["refined"]["summary"]["used_jacobian"] == "analytic"


@pytest.mark.parametrize(
    "jacobian,deep,expected",
    [(False, False, "finite_difference_only"), (True, False, "partial"), (True, True, "ready")],
)
def test_ready_requires_requested_derivatives(monkeypatch, jacobian, deep, expected):
    from sim.orbint import ogp_refinement

    monkeypatch.setattr(
        ogp_refinement,
        "_native_support",
        lambda: dict(extension_available=True, residual_jacobian=jacobian, deep_space_derivatives=deep),
    )
    assert dispatch("inspect_ogp_support", {})["status"] == expected
    assert dispatch("inspect_ogp_support", {"regime": "sdp4"})["status"] == (
        "ready" if deep else "finite_difference_only"
    )
