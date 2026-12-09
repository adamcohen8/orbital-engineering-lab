from __future__ import annotations

import json
from pathlib import Path

from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from integrations.oel_mcp.scale_catalog_tools import CONTRACTS, dispatch
from sim.dynamics.orbit.ogp import ogp_propagator_name_for_elements, ogp_regime_for_elements
from sim.dynamics.orbit.tle import parse_tle_lines
from sim.interchange.adapters.ogp_od import build_ogp_mean_element_product
from sim.scale.store import summarize_store

ROOT = Path(__file__).resolve().parents[2]
HANDLING = {"marking": "PUBLIC_TEST", "release_scope": "public"}
WRITE_APPROVAL = {"approval_id": "scale-write", "scope": "write"}
EXECUTE_APPROVAL = {"approval_id": "scale-execute", "scope": "execute"}
LINE1 = "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003"
LINE2 = "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004"
LINE3 = "1 59103U 24043F   26152.31302275  .00004566  00000+0  31137-3 0  9998"
LINE4 = "2 59103  97.7814 289.2883 0010060  90.8351 269.4040 15.06007603  6814"


def _handler(tmp_path: Path) -> PublicOELMCPHandlers:
    return PublicOELMCPHandlers(
        read_roots=(ROOT, tmp_path),
        write_roots=(tmp_path,),
        approval_policy=ExecutionApprovalPolicy(
            write_approval_ids=frozenset({"scale-write"}),
            execution_approval_ids=frozenset({"scale-execute"}),
        ),
    )


def _create(
    handler: PublicOELMCPHandlers,
    *,
    sources: list[Path] = (),
    ogp_sources: list[Path] = (),
    output: Path,
    **extra: object,
) -> dict:
    return dispatch(
        handler,
        CONTRACTS[0],
        {
            "tle_paths": [str(path) for path in sources],
            "ogp_product_paths": [str(path) for path in ogp_sources],
            "output_path": str(output),
            "handling": HANDLING,
            "approval": WRITE_APPROVAL,
            **extra,
        },
    )


def _screen(handler: PublicOELMCPHandlers, *, store: Path, output: Path, **extra: object) -> dict:
    return dispatch(
        handler,
        CONTRACTS[1],
        {
            "store_path": str(store),
            "output_path": str(output),
            "start_jd_utc": 2460310.5,
            "duration_s": 600.0,
            "step_s": 300.0,
            "distance_threshold_km": 1_000.0,
            "handling": HANDLING,
            "approval": EXECUTE_APPROVAL,
            **extra,
        },
    )


def _ogp_product(tmp_path: Path) -> Path:
    elements = parse_tle_lines(LINE1, LINE2)
    report = {
        "schema_version": 1,
        "kind": "oel.ogp_mean_element_od_result",
        "method": "ogp_mean_elements_least_squares",
        "ogp_regime": ogp_regime_for_elements(elements),
        "propagator_name": ogp_propagator_name_for_elements(elements),
        "parameterization": {"name": "classical", "estimated_parameter_names": ["mean_anomaly_deg"]},
        "estimated_elements": {
            key: value
            for key, value in elements.__dict__.items()
            if not key.startswith("_")
        },
        "fit_sample_count": 8,
        "holdout_sample_count": 2,
        "state_space_metrics": {"fit_whitened_rms": 0.8, "holdout_whitened_rms": 1.1},
        "quality_gates": {
            "solver_success": True,
            "data_full_rank": True,
            "fit_improved": True,
            "holdout_evidence_status": "evaluated",
            "regime_stable": True,
            "warnings": [],
            "evidence_status": "ready_with_caveats",
        },
        "non_claims": ["Not operational TLE text."],
    }
    report_path = tmp_path / "ogp_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    product_path = tmp_path / "ogp_product.json"
    product = build_ogp_mean_element_product(report_path, output_path=product_path)
    product_path.write_text(json.dumps(product, indent=2), encoding="utf-8")
    return product_path


def test_scale_catalog_contracts_are_bounded_and_effectful() -> None:
    assert [contract.tool_id for contract in CONTRACTS] == [
        "oel.create_scale_catalog.v1",
        "oel.screen_scale_catalog.v1",
    ]
    assert CONTRACTS[0].risk_class == "R1_write"
    assert CONTRACTS[1].risk_class == "R2_execute"
    for contract in CONTRACTS:
        assert contract.deployment_profiles == ("public_local",)
        assert contract.input_schema["required"][-2:] == ["approval", "handling"]
        assert contract.limits["max_catalog_rows"] > 0


def test_create_catalog_seals_tle_and_accepted_ogp_sources_into_a_new_store(tmp_path: Path) -> None:
    tle = tmp_path / "catalog.tle"
    tle.write_text(f"ISS\n{LINE1}\n{LINE2}\nSAT\n{LINE3}\n{LINE4}\n", encoding="utf-8")
    product = _ogp_product(tmp_path)
    output = tmp_path / "catalog.sqlite"
    response = _create(_handler(tmp_path), sources=[tle], ogp_sources=[product], output=output)

    assert response["status"] == "completed", response.get("error")
    assert response["result"]["status"] == "completed"
    assert output.is_file()
    summary = summarize_store(output)
    assert summary.catalog_object_count == 2
    assert summary.current_object_state_count == 2
    assert response["result"]["summary"]["size_bytes"] == output.stat().st_size
    assert {item["kind"] for item in response["result"]["sources"]} == {"tle", "ogp_mean_element_product"}
    assert response["result"]["execution_occurred"] is False


def test_create_catalog_rejects_oversized_sources_before_publication(tmp_path: Path) -> None:
    source = tmp_path / "too-large.tle"
    source.write_bytes(b"x" * 32)
    output = tmp_path / "should-not-exist.sqlite"
    response = _create(_handler(tmp_path), sources=[source], output=output, max_file_bytes=8)

    assert response["status"] == "failed"
    assert response["result"] is None
    assert "budget" in response["error"]["message"].lower() or "exceed" in response["error"]["message"].lower()
    assert not output.exists()


def test_create_catalog_rejects_escaping_ogp_source_dependency(tmp_path: Path) -> None:
    product = _ogp_product(tmp_path)
    document = json.loads(product.read_text(encoding="utf-8"))
    document["provenance"]["source_artifacts"][0]["path"] = "../outside-report.json"
    product.write_text(json.dumps(document), encoding="utf-8")
    output = tmp_path / "should-not-exist.sqlite"

    response = _create(_handler(tmp_path), ogp_sources=[product], output=output)

    assert response["status"] == "failed"
    assert response["result"] is None
    assert "product-relative" in response["error"]["message"]
    assert not output.exists()


def test_create_catalog_rejects_duplicate_ogp_json_fields(tmp_path: Path) -> None:
    product = tmp_path / "duplicate-ogp.json"
    product.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
    output = tmp_path / "should-not-exist.sqlite"

    response = _create(_handler(tmp_path), ogp_sources=[product], output=output)

    assert response["status"] == "failed"
    assert response["result"] is None
    assert "finite utf-8 json" in response["error"]["message"].lower()
    assert not output.exists()


def test_screen_catalog_runs_bounded_public_owners_and_preserves_source_store(tmp_path: Path) -> None:
    tle = tmp_path / "catalog.tle"
    tle.write_text(f"ISS\n{LINE1}\n{LINE2}\nSAT\n{LINE3}\n{LINE4}\n", encoding="utf-8")
    source_store = tmp_path / "catalog.sqlite"
    _create(_handler(tmp_path), sources=[tle], output=source_store)
    output = tmp_path / "screened.sqlite"
    response = _screen(_handler(tmp_path), store=source_store, output=output)

    assert response["status"] == "completed", response.get("error")
    assert response["result"]["status"] == "completed"
    assert response["result"]["execution_occurred"] is True
    assert response["result"]["civilian_safety_scope"] == "sampled_distance_screening"
    assert response["result"]["summary"]["table_counts"]["propagation_products"] == 2
    assert output.is_file()
    assert source_store.read_bytes() != output.read_bytes()
    assert summarize_store(source_store).table_counts["propagation_products"] == 0


def test_screen_catalog_rejects_horizon_that_exceeds_sample_budget(tmp_path: Path) -> None:
    tle = tmp_path / "catalog.tle"
    tle.write_text(f"ISS\n{LINE1}\n{LINE2}\n", encoding="utf-8")
    source_store = tmp_path / "catalog.sqlite"
    _create(_handler(tmp_path), sources=[tle], output=source_store)
    response = _screen(
        _handler(tmp_path),
        store=source_store,
        output=tmp_path / "screened.sqlite",
        duration_s=604_800.0,
        step_s=60.0,
    )

    assert response["status"] == "failed"
    assert response["result"] is None
    assert "sample budget" in response["error"]["message"].lower()


def test_screen_catalog_rejects_unauthorized_store_path(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-scale.sqlite"
    outside.write_bytes(b"not a store")
    response = _screen(_handler(tmp_path), store=outside, output=tmp_path / "screened.sqlite")

    assert response["status"] == "failed"
    assert response["result"] is None
    assert not (tmp_path / "screened.sqlite").exists()
