from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from integrations.oel_mcp.public_registry import public_contract_map
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.relative_od import sample_relative_od_observations, solve_batch_relative_od
from sim.estimation.sequential_od import SequentialODConfig, run_sequential_orbit_od
from sim.interchange.validation import validate_document
from sim.observations import ingest_observations

ROOT = Path(__file__).resolve().parents[2]
INTERCHANGE_EXAMPLES = ROOT / "sim" / "interchange" / "examples"
JD0 = 2461254.5
HANDLING = {"marking": "PUBLIC_TEST", "release_scope": "public"}


def _truth(count: int = 5, dt_s: float = 30.0) -> tuple[np.ndarray, np.ndarray, OrbitPropagator, OrbitContext]:
    times = np.arange(count, dtype=float) * dt_s
    propagator = OrbitPropagator(integrator="rk4", numeric_backend="python")
    context = OrbitContext(mu_km3_s2=EARTH_MU_KM3_S2, mass_kg=100.0)
    states = [np.array([7000.0, 0.0, 20.0, 0.0, 7.52, 0.1])]
    for index in range(1, count):
        states.append(
            propagator.propagate(states[-1], dt_s, float(times[index - 1]), np.zeros(3), {}, context)
        )
    return times, np.asarray(states), propagator, context


def _sequential_run(output: Path, *, absolute_epoch: bool) -> dict:
    times, truth, propagator, context = _truth()
    rows = []
    for time_s, state in zip(times, truth, strict=True):
        row = {
            "time_s": float(time_s),
            "time_system": "utc_julian_date" if absolute_epoch else "relative_seconds",
            "position_eci_km": state[:3].tolist(),
            "velocity_eci_km_s": state[3:].tolist(),
            "position_sigma_km": 0.01,
            "velocity_sigma_km_s": 1.0e-5,
        }
        if absolute_epoch:
            row["jd_utc"] = JD0 + float(time_s) / 86400.0
        rows.append(row)
    packet = ingest_observations(object_id="target", observations=rows)
    return run_sequential_orbit_od(
        packet,
        initial_state_eci_km_s=truth[0] + np.array([0.01, -0.01, 0.005, 1.0e-5, -1.0e-5, 5.0e-6]),
        initial_covariance=np.diag([0.05**2] * 3 + [5.0e-5**2] * 3),
        config=SequentialODConfig(integration_substep_s=10.0, numeric_backend="python"),
        propagator=propagator,
        orbit_context=context,
        truth_states_eci_km_s=truth,
        output_dir=output,
    )


def _chief_product(root: Path) -> tuple[Path, dict]:
    root.mkdir(parents=True, exist_ok=True)
    product = json.loads((INTERCHANGE_EXAMPLES / "state_estimate_accepted_current.json").read_text(encoding="utf-8"))
    (root / "source_od_report.json").write_bytes((INTERCHANGE_EXAMPLES / "source_od_report.json").read_bytes())
    path = root / "chief_state_product.json"
    path.write_text(json.dumps(product, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path, product


def _relative_report(output: Path) -> Path:
    n = float(np.sqrt(EARTH_MU_KM3_S2 / 7000.0**3))
    truth = np.array([0.08, -0.12, 0.035, 2.0e-5, -1.0e-5, 4.0e-6])
    times = np.arange(0.0, 660.0, 60.0)
    arc = sample_relative_od_observations(
        dynamics_model="hcw",
        initial_relative_state_ric=truth,
        times_s=times,
        measurement_model="relative_state",
        noise_diag=np.array([1.0e-8] * 3 + [1.0e-12] * 3),
        mean_motion_rad_s=n,
        numeric_backend="python",
    )
    report = solve_batch_relative_od(
        arc,
        dynamics_model="hcw",
        initial_guess_ric=truth + np.array([0.02, -0.015, 0.01, 3e-6, -2e-6, 1e-6]),
        output_dir=output,
        fit_duration_s=360.0,
        holdout_duration_s=240.0,
        mean_motion_rad_s=n,
        truth_initial_relative_state_ric=truth,
        numeric_backend="python",
    )
    assert report["quality_gates"]["evidence_status"] == "ready"
    return output / "relative_od_fit_report.json"


def _handlers(tmp_path: Path) -> PublicOELMCPHandlers:
    return PublicOELMCPHandlers(
        read_roots=(ROOT, tmp_path),
        write_roots=(tmp_path,),
        approval_policy=ExecutionApprovalPolicy(
            execution_approval_ids=frozenset({"TRACK_TEST"}),
            write_approval_ids=frozenset({"TRACK_WRITE"}),
        ),
    )


def test_tracking_slr_and_tdm_contracts_are_publicly_discoverable() -> None:
    contracts = public_contract_map("public_local")
    assert {
        "oel.validate_tracking_od.v1",
        "oel.run_tracking_od.v1",
        "oel.replay_tracking_od.v1",
        "oel.validate_slr_od.v1",
        "oel.run_slr_od.v1",
        "oel.replay_slr_od.v1",
        "oel.validate_tdm_tracking_od.v1",
        "oel.run_tdm_tracking_od.v1",
        "oel.emit_sequential_state_products.v1",
        "oel.emit_relative_state_product.v1",
    } <= set(contracts)
    assert contracts["oel.replay_tracking_od.v1"].risk_class == "R2_execute"
    assert contracts["oel.replay_tracking_od.v1"].executes is True
    assert contracts["oel.replay_tracking_od.v1"].limits["max_observations"] == 20_000
    assert contracts["oel.replay_slr_od.v1"].risk_class == "R2_execute"
    assert contracts["oel.replay_slr_od.v1"].executes is True
    assert contracts["oel.replay_slr_od.v1"].limits["max_observations"] == 50_000


def test_owned_tracking_fixture_runs_and_replays_through_public_registry(tmp_path: Path) -> None:
    problem = json.loads((ROOT / "examples/tracking_od/synthetic_optical_holdout.json").read_text())
    problem["propagation"]["numeric_backend"] = "python"
    problem_path = tmp_path / "tracking_problem.json"
    problem_path.write_text(json.dumps(problem))
    handler = _handlers(tmp_path)
    validated = handler.call(
        "oel.validate_tracking_od.v1",
        {"problem_path": str(problem_path), "handling": HANDLING},
    )
    assert validated["status"] == "completed"
    run = handler.call(
        "oel.run_tracking_od.v1",
        {
            "problem_path": str(problem_path),
            "output_dir": str(tmp_path / "tracking-evidence"),
            "validation_id": validated["result"]["validation_id"],
            "approval": {"approval_id": "TRACK_TEST", "scope": "execute"},
            "handling": HANDLING,
        },
    )
    assert run["status"] == "completed"
    replay = handler.call(
        "oel.replay_tracking_od.v1",
        {
            "evidence_dir": str(tmp_path / "tracking-evidence"),
            "approval": {"approval_id": "TRACK_TEST", "scope": "execute"},
            "handling": HANDLING,
        },
    )
    assert replay["status"] == "completed"
    assert replay["result"]["status"] == "verified"


def test_owned_slr_and_tdm_fixtures_validate_through_public_registry(tmp_path: Path) -> None:
    handler = _handlers(tmp_path)
    slr = handler.call(
        "oel.validate_slr_od.v1",
        {"problem_path": str(ROOT / "examples/tracking_od/synthetic_problem.json"), "handling": HANDLING},
    )
    assert slr["status"] == "completed"
    assert slr["result"]["fit_count"] == 8
    assert slr["result"]["validation_count"] == 3
    slr_run = handler.call(
        "oel.run_slr_od.v1",
        {
            "problem_path": str(ROOT / "examples/tracking_od/synthetic_problem.json"),
            "output_dir": str(tmp_path / "slr-evidence"),
            "validation_id": slr["result"]["validation_id"],
            "approval": {"approval_id": "TRACK_TEST", "scope": "execute"},
            "handling": HANDLING,
        },
    )
    assert slr_run["status"] == "completed"
    slr_replay = handler.call(
        "oel.replay_slr_od.v1",
        {
            "evidence_dir": str(tmp_path / "slr-evidence"),
            "approval": {"approval_id": "TRACK_TEST", "scope": "execute"},
            "handling": HANDLING,
        },
    )
    assert slr_replay["status"] == "completed"
    assert slr_replay["result"]["status"] == "verified"

    tdm = handler.call(
        "oel.validate_tdm_tracking_od.v1",
        {
            "problem_path": str(ROOT / "examples/tracking_od/public_tdm_fit_holdout_problem.json"),
            "tdm_path": str(ROOT / "examples/tracking_od/public_reduced_geometric_azel_range.tdm"),
            "handling": HANDLING,
        },
    )
    assert tdm["status"] == "completed"
    assert tdm["result"]["tdm_measurement_epoch_count"] == 13
    assert tdm["result"]["fit_count"] == 8
    run = handler.call(
        "oel.run_tdm_tracking_od.v1",
        {
            "problem_path": str(ROOT / "examples/tracking_od/public_tdm_fit_holdout_problem.json"),
            "tdm_path": str(ROOT / "examples/tracking_od/public_reduced_geometric_azel_range.tdm"),
            "output_dir": str(tmp_path / "tdm-evidence"),
            "validation_id": tdm["result"]["validation_id"],
            "approval": {"approval_id": "TRACK_TEST", "scope": "execute"},
            "handling": HANDLING,
        },
    )
    assert run["status"] == "completed"
    evidence_root = tmp_path / "tdm-evidence"
    evidence = json.loads((evidence_root / "tracking_od_evidence.json").read_text())
    receipt = evidence["artifacts"]["estimator_report"]
    report = evidence_root / receipt["path"]
    assert receipt["bytes"] == report.stat().st_size
    assert receipt["sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()


def test_nested_slr_crd_and_replay_entries_remain_authorized(tmp_path: Path) -> None:
    problem = json.loads((ROOT / "examples/tracking_od/synthetic_problem.json").read_text())
    outside_crd = tmp_path.parent / f"{tmp_path.name}-outside.np2"
    outside_crd.write_text((ROOT / "examples/tracking_od/synthetic_crd_v2.np2").read_text())
    problem["crd_path"] = str(outside_crd)
    problem_path = tmp_path / "slr_problem.json"
    problem_path.write_text(json.dumps(problem))
    handler = _handlers(tmp_path)
    rejected = handler.call(
        "oel.validate_slr_od.v1",
        {"problem_path": str(problem_path), "handling": HANDLING},
    )
    assert rejected["status"] == "failed"
    assert rejected["error"]["type"] == "PermissionError"

    evidence = tmp_path / "replay-evidence"
    evidence.mkdir()
    # Keep the target outside the authorized workspace but inside pytest's
    # owned scratch, so the release runner can inventory the link safely.
    outside_problem = tmp_path.parent / f"{tmp_path.name}-outside.json"
    outside_problem.write_bytes((ROOT / "examples/tracking_od/synthetic_problem.json").read_bytes())
    (evidence / "linked.json").symlink_to(outside_problem)
    rejected_replay = handler.call(
        "oel.replay_tracking_od.v1",
        {
            "evidence_dir": str(evidence),
            "approval": {"approval_id": "TRACK_TEST", "scope": "execute"},
            "handling": HANDLING,
        },
    )
    assert rejected_replay["status"] == "failed"
    assert rejected_replay["error"]["type"] == "PermissionError"


def test_retained_sequential_and_relative_products_emit_through_public_registry(tmp_path: Path) -> None:
    handler = _handlers(tmp_path)
    sequential_source = tmp_path / "sequential-source"
    _sequential_run(sequential_source, absolute_epoch=True)
    sequential = handler.call(
        "oel.emit_sequential_state_products.v1",
        {
            "artifact_dir": str(sequential_source),
            "output_dir": str(tmp_path / "sequential-products"),
            "selection": "smoothed",
            "include_calibration_summary": True,
            "approval": {"approval_id": "TRACK_WRITE", "scope": "write"},
            "handling": HANDLING,
        },
    )
    assert sequential["status"] == "completed"
    seq_result = sequential["result"]
    assert seq_result["status"] == "emitted"
    assert seq_result["products"]["smoothed"]["promotable"] is True
    seq_product = Path(seq_result["state_product_path"])
    assert seq_product.is_file()
    assert validate_document(json.loads(seq_product.read_text(encoding="utf-8")), source_path=seq_product).valid
    assert seq_result["calibration_summary"]["products"]["smoothed"]["calibrated"] is False
    seq_manifest = json.loads(
        (tmp_path / "sequential-products" / "mcp_execution_manifest.json").read_text(encoding="utf-8")
    )
    assert seq_manifest["artifacts_complete"] is True

    chief_path, _chief = _chief_product(tmp_path / "chief")
    relative_report = _relative_report(tmp_path / "relative")
    relative = handler.call(
        "oel.emit_relative_state_product.v1",
        {
            "report_path": str(relative_report),
            "chief_state_product_path": str(chief_path),
            "chief_id": "example_satellite",
            "deputy_id": "deputy",
            "output_dir": str(tmp_path / "relative-product"),
            "include_calibration_summary": True,
            "approval": {"approval_id": "TRACK_WRITE", "scope": "write"},
            "handling": HANDLING,
        },
    )
    assert relative["status"] == "completed"
    rel_result = relative["result"]
    assert rel_result["status"] == "emitted"
    assert rel_result["product"]["promotable"] is True
    rel_product = Path(rel_result["product_path"])
    assert rel_product.is_file()
    assert validate_document(json.loads(rel_product.read_text(encoding="utf-8")), source_path=rel_product).valid
    assert rel_result["calibration_summary"]["products"]["relative"]["calibrated"] is False
    retained_chief = rel_product.parent / "chief_state_product.json"
    assert retained_chief.is_file()
    assert (rel_product.parent / "source_od_report.json").is_file()
    assert validate_document(
        json.loads(retained_chief.read_text(encoding="utf-8")),
        source_path=retained_chief,
    ).valid
    rel_manifest = json.loads(
        (tmp_path / "relative-product" / "mcp_execution_manifest.json").read_text(encoding="utf-8")
    )
    assert rel_manifest["artifacts_complete"] is True
