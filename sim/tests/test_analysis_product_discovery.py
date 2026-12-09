from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from sim.analysis.constellation_design import solve_constellation_design, write_constellation_design_artifacts
from sim.analysis.history_adapters import AnalysisHistory
from sim.analysis.mission_scheduling import solve_mission_schedule, write_mission_scheduling_artifacts
from sim.analysis.orbit_lifetime import (
    assess_orbit_lifetime,
    compare_orbit_lifetime_models,
    write_orbit_lifetime_artifacts,
    write_orbit_lifetime_comparison_artifacts,
)
from sim.analysis.spacecraft_power import assess_spacecraft_power, write_spacecraft_power_artifacts
from sim.dynamics.orbit.epoch import resolve_sun_moon_positions
from sim.review.analysis_products import (
    ANALYSIS_PRODUCT_DISCOVERY_SCHEMA,
    discover_analysis_product,
)
from sim.security.input_reads import SecureReadRoot, secure_read_primitives_available


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write_product(root: Path, directory: str, manifest_name: str, fields: dict[str, object]) -> None:
    product = root / directory
    product.mkdir(parents=True, exist_ok=True)
    evidence = b"producer-owned evidence receipt\n"
    (product / "evidence.bin").write_bytes(evidence)
    manifest = {
        **fields,
        "artifacts": [{
            "path": "evidence.bin",
            "bytes": len(evidence),
            "sha256": hashlib.sha256(evidence).hexdigest(),
        }],
    }
    (product / manifest_name).write_text(json.dumps(manifest), encoding="utf-8")


def _constant_history(horizon_s: float) -> AnalysisHistory:
    epoch_jd_utc = 2461041.5
    sun, _ = resolve_sun_moon_positions(
        {"jd_utc_start": epoch_jd_utc, "ephemeris_mode": "analytic_enhanced"}, 0.0
    )
    position = 7000.0 * sun / np.linalg.norm(sun)
    return AnalysisHistory(
        object_id="SAT-A",
        product_kind="synthetic_adapter_fixture",
        state_provider_id="test:analysis-product-discovery",
        frame="eci",
        initial_jd_utc=epoch_jd_utc,
        times_s=np.array([0.0, horizon_s]),
        position_eci_km=np.tile(position, (2, 1)),
        velocity_eci_km_s=np.zeros((2, 3)),
    )


def test_discovers_four_standalone_product_families_from_producer_manifests(tmp_path: Path) -> None:
    _write_product(
        tmp_path,
        "schedule",
        "mission_schedule_manifest.json",
        {
            "schema_version": "oel.mission_scheduling_evidence.v1",
            "analysis_id": "schedule-1",
            "status": "complete",
            "input_semantic_sha256": _digest("schedule-input"),
            "schedule_semantic_sha256": _digest("schedule-result"),
        },
    )
    _write_product(
        tmp_path,
        "constellation",
        "constellation_design_manifest.json",
        {
            "schema_version": "oel.constellation_design_evidence.v1",
            "analysis_id": "constellation-1",
            "status": "complete",
            "recommended_design_id": "walker-1",
            "input_semantic_sha256": _digest("constellation-input"),
            "result_semantic_sha256": _digest("constellation-result"),
        },
    )
    _write_product(
        tmp_path,
        "constellation-infeasible",
        "constellation_design_manifest.json",
        {
            "schema_version": "oel.constellation_design_evidence.v1",
            "analysis_id": "constellation-infeasible",
            "status": "complete",
            "recommended_design_id": None,
            "input_semantic_sha256": _digest("constellation-input-infeasible"),
            "result_semantic_sha256": _digest("constellation-result-infeasible"),
        },
    )
    _write_product(
        tmp_path,
        "lifetime",
        "orbit_lifetime_manifest.json",
        {
            "schema_version": "oel.orbit_lifetime_manifest.v1",
            "analysis_id": "lifetime-1",
            "asset_id": "sat-a",
            "status": "complete",
            "outcome": "horizon_complete",
            "problem_semantic_sha256": _digest("lifetime-input"),
            "result_semantic_sha256": _digest("lifetime-result"),
        },
    )
    _write_product(
        tmp_path,
        "power",
        "spacecraft_power_manifest.json",
        {
            "schema_version": "oel.spacecraft_power_manifest.v1",
            "analysis_id": "power-1",
            "asset_id": "sat-a",
            "status": "complete",
            "feasibility": "feasible",
            "problem_semantic_sha256": _digest("power-input"),
            "history_semantic_sha256": _digest("power-history"),
            "result_semantic_sha256": _digest("power-result"),
        },
    )

    products = [
        discover_analysis_product(tmp_path / "schedule", "mission_scheduling"),
        discover_analysis_product(tmp_path / "constellation", "constellation_design"),
        discover_analysis_product(tmp_path / "lifetime", "orbit_lifetime"),
        discover_analysis_product(tmp_path / "power", "spacecraft_power"),
    ]
    products = [item for item in products if item is not None]
    assert {item["product_kind"] for item in products} == {
        "mission_scheduling", "constellation_design", "orbit_lifetime", "spacecraft_power",
    }
    assert all(item["evidence_status"] == "declared" for item in products)
    assert all(item["integrity_disposition"] == "declared" for item in products)
    assert all(item["artifact_receipts_disposition"] == "declared" for item in products)
    assert all("normalized_problem" not in json.dumps(item) for item in products)
    assert all("candidate_results" not in json.dumps(item) for item in products)

    by_kind = {item["product_kind"]: item for item in products}
    assert by_kind["mission_scheduling"]["verification_route"]["mcp_tool"] == "oel.replay_mission_scheduling.v1"
    assert by_kind["constellation_design"]["verification_route"]["python_api"] == (
        "sim.constellation_design.verify_constellation_design_artifacts"
    )
    assert by_kind["orbit_lifetime"]["verification_route"]["cli"].endswith("replay <evidence_dir>")
    assert by_kind["spacecraft_power"]["declared_disposition"] == {
        "status": "complete", "feasibility": "feasible",
    }
    infeasible = discover_analysis_product(tmp_path / "constellation-infeasible", "constellation_design")
    assert infeasible is not None
    assert infeasible["declared_disposition"]["recommended_design_id"] is None


def test_discovers_manifests_written_by_each_producer(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    schedule_problem = json.loads(
        (root / "examples/mission_scheduling/public_two_asset_collection_problem.json").read_text()
    )
    write_mission_scheduling_artifacts(solve_mission_schedule(schedule_problem), tmp_path / "schedule")

    constellation_problem = json.loads(
        (root / "examples/constellation_design/public_walker_ground_network_trade.json").read_text()
    )
    write_constellation_design_artifacts(solve_constellation_design(constellation_problem), tmp_path / "constellation")

    lifetime_problem = json.loads(
        (root / "examples/orbit_lifetime/public_low_orbit_decay_problem.json").read_text()
    )
    lifetime_problem["duration_s"] = 600.0
    write_orbit_lifetime_artifacts(assess_orbit_lifetime(lifetime_problem), tmp_path / "lifetime")
    comparison_problem = json.loads(
        (root / "examples/orbit_lifetime/public_atmosphere_comparison.json").read_text()
    )
    write_orbit_lifetime_comparison_artifacts(
        compare_orbit_lifetime_models(comparison_problem), tmp_path / "lifetime-comparison"
    )

    power_problem = json.loads(
        (root / "examples/spacecraft_power/public_schedule_power_problem.json").read_text()
    )
    power_problem["horizon_end_s"] = 120.0
    power_problem["integration_step_s"] = 10.0
    history = _constant_history(120.0)
    write_spacecraft_power_artifacts(
        assess_spacecraft_power(power_problem, history), history, tmp_path / "power"
    )

    expected = {
        "schedule": "mission_scheduling",
        "constellation": "constellation_design",
        "lifetime": "orbit_lifetime",
        "lifetime-comparison": "orbit_lifetime_comparison",
        "power": "spacecraft_power",
    }
    for directory, kind in expected.items():
        product = discover_analysis_product(tmp_path / directory, kind)
        assert product is not None
        assert product["evidence_status"] == "declared"
        assert product["artifact_receipts_disposition"] == "declared"
        assert "normalized_problem" not in json.dumps(product)


@pytest.mark.skipif(
    not secure_read_primitives_available(),
    reason="descriptor-bound protected reads are unavailable on this host",
)
def test_protected_reader_can_discover_product_below_its_root(tmp_path: Path) -> None:
    _write_product(
        tmp_path,
        "schedule",
        "mission_schedule_manifest.json",
        {
            "schema_version": "oel.mission_scheduling_evidence.v1",
            "analysis_id": "schedule-protected",
            "status": "complete",
            "input_semantic_sha256": _digest("input"),
            "schedule_semantic_sha256": _digest("result"),
        },
    )

    with SecureReadRoot.open(tmp_path, approved_roots=(tmp_path.parent,)) as reader:
        product = discover_analysis_product(tmp_path / "schedule", "mission_scheduling", reader=reader)

    assert product is not None
    assert product["product_dir"] == "schedule"
    assert product["manifest_path"] == "schedule/mission_schedule_manifest.json"


def test_lifetime_comparison_and_family_adapters_use_typed_routes(tmp_path: Path) -> None:
    _write_product(
        tmp_path,
        "comparison",
        "orbit_lifetime_comparison_manifest.json",
        {
            "schema_version": "oel.orbit_lifetime_comparison_manifest.v1",
            "comparison_id": "comparison-1",
            "status": "complete",
            "comparison_semantic_sha256": _digest("comparison-input"),
            "result_semantic_sha256": _digest("comparison-result"),
        },
    )

    assert discover_analysis_product(tmp_path, "mission_scheduling") is None
    assert discover_analysis_product(tmp_path, "constellation_design") is None
    assert discover_analysis_product(tmp_path, "spacecraft_power") is None
    lifetime = discover_analysis_product(tmp_path / "comparison", "orbit_lifetime_comparison")
    assert lifetime is not None
    assert lifetime["product_kind"] == "orbit_lifetime_comparison"
    assert lifetime["product_variant"] == "comparison"
    assert lifetime["verification_route"]["mcp_tool"] == "oel.replay_orbit_lifetime_comparison.v1"


def test_declared_receipt_above_replay_limit_remains_discoverable(tmp_path: Path) -> None:
    _write_product(
        tmp_path,
        "large-declared-power",
        "spacecraft_power_manifest.json",
        {
            "schema_version": "oel.spacecraft_power_manifest.v1",
            "analysis_id": "power-large-declared",
            "asset_id": "sat-a",
            "status": "completed",
            "feasibility": "feasible",
            "problem_semantic_sha256": _digest("power-input"),
            "history_semantic_sha256": _digest("power-history"),
            "result_semantic_sha256": _digest("power-result"),
        },
    )
    manifest_path = tmp_path / "large-declared-power" / "spacecraft_power_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    declared_bytes = 128 * 1024 * 1024 + 1
    manifest["artifacts"][0]["bytes"] = declared_bytes
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    product = discover_analysis_product(tmp_path / "large-declared-power", "spacecraft_power")

    assert product is not None
    assert product["artifact_bytes"] == declared_bytes
    assert product["artifact_receipts_disposition"] == "declared"
    assert product["discovery_limits"]["declared_artifact_bytes_each_max"] >= declared_bytes


def test_malformed_or_unknown_manifests_are_not_advertised(tmp_path: Path) -> None:
    _write_product(
        tmp_path,
        "wrong-schema",
        "mission_schedule_manifest.json",
        {
            "schema_version": "private.unknown.v99",
            "analysis_id": "hidden",
            "status": "complete",
            "input_semantic_sha256": _digest("input"),
            "schedule_semantic_sha256": _digest("result"),
        },
    )
    _write_product(
        tmp_path,
        "missing-receipts",
        "spacecraft_power_manifest.json",
        {
            "schema_version": "oel.spacecraft_power_manifest.v1",
            "analysis_id": "power-bad",
            "asset_id": "sat-a",
            "status": "complete",
            "feasibility": "feasible",
            "problem_semantic_sha256": _digest("input"),
            "history_semantic_sha256": _digest("history"),
            "result_semantic_sha256": _digest("result"),
        },
    )
    (tmp_path / "missing-receipts" / "spacecraft_power_manifest.json").write_text(
        json.dumps({
            "schema_version": "oel.spacecraft_power_manifest.v1",
            "analysis_id": "power-bad",
            "asset_id": "sat-a",
            "status": "complete",
            "feasibility": "feasible",
            "problem_semantic_sha256": _digest("input"),
            "history_semantic_sha256": _digest("history"),
            "result_semantic_sha256": _digest("result"),
        }),
        encoding="utf-8",
    )
    path = tmp_path / "traversal" / "mission_schedule_manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps({
        "schema_version": "oel.mission_scheduling_evidence.v1",
        "analysis_id": "bad-path",
        "status": "complete",
        "input_semantic_sha256": _digest("input"),
        "schedule_semantic_sha256": _digest("result"),
        "artifacts": [{"path": "../secret", "bytes": 1, "sha256": _digest("x")}],
    }), encoding="utf-8")

    assert discover_analysis_product(tmp_path / "wrong-schema", "mission_scheduling") is None
    assert discover_analysis_product(tmp_path / "missing-receipts", "spacecraft_power") is None
    assert discover_analysis_product(tmp_path / "traversal", "mission_scheduling") is None
    assert ANALYSIS_PRODUCT_DISCOVERY_SCHEMA == "oel.review.analysis_product_discovery.v1"
