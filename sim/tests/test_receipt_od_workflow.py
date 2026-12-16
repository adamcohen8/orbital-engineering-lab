from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from sim.receipts import api, od

ROOT = Path(__file__).resolve().parents[2]


def _workflow() -> dict:
    return {
        "version": "oel.od_workflow.v1",
        "objective": "Fit a tracking arc and score the untouched holdout.",
        "object": {"id": "target", "frame": "ECI", "state_units": "km,km/s"},
        "tracking": {
            "source_ids": ["tracking", "definition"],
            "measurement_types": ["azimuth", "elevation", "range"],
            "fit": {"source_ids": ["tracking", "definition"]},
            "holdout": {"source_ids": ["tracking", "definition"]},
        },
        "estimation": {"method": "tdm_batch"},
        "quality": {
            "minimum_fit_count": 8,
            "minimum_holdout_count": 1,
            "requirements": [
                {
                    "id": "holdout_available",
                    "metric": "holdout_count",
                    "threshold": 1,
                    "unit": "observations",
                    "comparison": "greater_equal",
                }
            ],
        },
        "products": {
            "formats": ["resolved_study_yaml", "review_sqlite"],
            "state": "issued_state",
            "covariance": "issued_covariance",
            "residuals": "fit_and_holdout",
            "review": "standard",
        },
        "review": {"detail": "standard", "queries": ["od_observations", "od_solutions"]},
    }


def _study(root: Path) -> Path:
    source_root = ROOT / "examples" / "tracking_od"
    shutil.copyfile(source_root / "public_reduced_geometric_azel_range.tdm", root / "tracking.tdm")
    shutil.copyfile(source_root / "public_tdm_fit_holdout_problem.json", root / "definition.json")
    study = api.create(
        "workflow-test",
        method="tdm_batch",
        settings={"tdm": "tracking", "problem": "definition"},
        data_sources={
            "tracking": {"format": "ccsds_tdm_kvn", "path": "tracking.tdm"},
            "definition": {"format": "oel_tdm_problem", "path": "definition.json"},
        },
        workflow=_workflow(),
        outputs={"output_dir": "outputs/run", "review": {"enabled": True, "detail": "standard"}},
    )
    path = root / "study.yaml"
    api.save(study, path)
    return path


def test_workflow_is_validated_and_published_to_review_store(tmp_path: Path) -> None:
    path = _study(tmp_path)
    assert api.validate(path, safe=True)["valid"] is True
    prepared = api.prepare(path, destination=tmp_path / "prepared")
    assert prepared["workflow"]["estimation"]["method"] == "tdm_batch"
    result = api.run(path, output_dir=tmp_path / "run")
    assert result["receipt_verification"]["status"] == "new"
    manifest = json.loads((tmp_path / "run" / "review" / "workflow_manifest.json").read_text())
    from sim.review.od_engineer import verify_engineer_review

    packet = json.loads((tmp_path / "run" / "review" / "engineer-review.json").read_text())
    evidence = verify_engineer_review(packet)
    assert evidence["measurement"]["decisions"] == {"accepted": 8, "withheld": 5}
    assert evidence["quality"]["disposition"] in (
        tmp_path / "run" / "review" / "engineer-review.md"
    ).read_text()
    assert manifest["analyst_workflow"]["version"] == "oel.od_workflow.v1"
    with sqlite3.connect(tmp_path / "run" / "review" / "run.sqlite") as connection:
        workflow = connection.execute(
            "SELECT value_json FROM od_result_metadata WHERE key = 'analyst_workflow'"
        ).fetchone()
    assert json.loads(workflow[0])["quality"]["minimum_holdout_count"] == 1


def test_workflow_rejects_unknown_sources_and_mismatched_method(tmp_path: Path) -> None:
    path = _study(tmp_path)
    study = api.load(path)
    study["workflow"]["tracking"]["source_ids"] = ["missing"]
    with pytest.raises(ValueError, match="undeclared source"):
        api.validate(study, source_path=path, safe=True)
    study = api.load(path)
    study["workflow"]["estimation"]["method"] = "onp_batch"
    with pytest.raises(ValueError, match="must match"):
        api.validate(study, source_path=path, safe=True)


def test_workflow_changes_are_a_derived_study(tmp_path: Path) -> None:
    path = _study(tmp_path)
    first = api.run(path, output_dir=tmp_path / "first")
    resolved_path = tmp_path / "first" / "resolved_study.yaml"
    changed = api.load(resolved_path)
    changed["workflow"]["objective"] = "A deliberately different review objective."
    derived = api.run(
        changed, source_path=resolved_path, output_dir=tmp_path / "first" / "derived", input_root=tmp_path
    )
    assert first["resolved_study"]["receipt"]["study_sha256"] != derived["resolved_study"]["receipt"]["study_sha256"]
    assert derived["receipt_verification"]["status"] == "derived"
    assert "workflow" in derived["receipt_verification"]["changed_sections"]


def test_workflow_source_binding_is_required_for_forecast_reference(tmp_path: Path) -> None:
    path = _study(tmp_path)
    study = api.load(path)
    study["workflow"]["forecast"] = {}
    study["workflow"]["forecast"]["reference_source"] = "truth"
    with pytest.raises(ValueError, match="undeclared source"):
        od.parse(study, path, safe=True)


def test_workflow_quality_reads_solver_counts_from_wrapped_receipts() -> None:
    assert od._workflow_quality_value({"solver_result": {"fit_count": 8}}, "fit_count") == 8
    assert od._workflow_quality_value({"scientific_evidence": {"holdout_observation_count": 2}}, "holdout_count") == 2
