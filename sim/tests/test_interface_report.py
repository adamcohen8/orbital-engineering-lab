"""Evidence-bound report and audit checks for milestone I."""

from __future__ import annotations

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

from sim.orbint.delivery import _seal
from sim.orbint.interface_report import ROUTES, audit_report, dispatch, produce_report

_ROOT = Path(__file__).resolve().parents[2]
_STUDY = None


def _study():
    global _STUDY
    if _STUDY is None:
        _STUDY = runpy.run_path(str(_ROOT / "examples/tracking_od/forecast_revision.py"))["generate"]()
    return _STUDY


def sample_cases() -> dict[str, dict]:
    """Return installed-parity inputs for each discovered report operation."""

    study = _study()
    issued = study["issued"]
    assessment = study["assessment"]
    report = produce_report(
        issued,
        assessment,
        expected_sha256=issued["sha256"],
        assessment_sha256=assessment["sha256"],
        title="Mapping forecast review",
        suggestions=["Collect an independently clocked pass."],
    )
    return {
        "produce_report": {
            "issued": issued,
            "assessment": assessment,
            "expected_sha256": issued["sha256"],
            "assessment_sha256": assessment["sha256"],
            "title": "Mapping forecast review",
            "suggestions": ["Collect an independently clocked pass."],
        },
        "audit_report": {
            "report": report,
            "issued": issued,
            "assessment": assessment,
            "expected_sha256": issued["sha256"],
            "assessment_sha256": assessment["sha256"],
            "report_sha256": report["sha256"],
        },
    }


def test_routes_are_discoverable_and_have_explicit_modes():
    assert set(ROUTES) == {"produce_report", "audit_report"}
    for route in ROUTES.values():
        mode, required, optional, description = route
        assert mode in {"read", "compute", "write"}
        assert required and isinstance(required, str)
        assert isinstance(optional, str)
        assert description


def test_report_contains_supported_finding_timeline_rows_units_and_uncertainty():
    case = sample_cases()["produce_report"]
    report = dispatch("produce_report", case)
    assert set(report) == {"data", "sha256"}
    data = report["data"]
    assert data["schema"] == "oel.orbint.investigation_report.v1"
    assert data["finding"]["status"] == "contradicted"
    assert data["finding"]["claim_model"] == "active"
    assert data["finding"]["preferred"] == "passive"
    assert data["finding"]["outcome"] == "resolved_within_model_set"
    assert data["timeline"]["horizons"]
    assert data["timeline"]["delivered_s"] >= data["timeline"]["issued_s"]
    assert data["source_quality"]["status"] == "verified_sealed_sources"
    assert len(data["source_quality"]["sources"]) == 4
    rows = data["evidence"]["rows"]
    assert len(rows) == 8
    assert {row["units"] for row in rows} == {"km"}
    assert all(row["row_id"] in data["evidence"]["row_ids"] for row in rows)
    assert all(row["available"] for row in rows)
    assert data["assumptions"]["uncertainty"][0]["dimension"] == 8
    assert data["assumptions"]["uncertainty"][0]["units"] == ["km"] * 8
    assert data["evidence"]["uncertainty_ids"] == ["civilian-range-receiver"]
    assert all(
        alternative["evidence"]["row_ids"] == data["evidence"]["row_ids"] for alternative in data["alternatives"]
    )
    assert all(
        margin["evidence"]["uncertainty_ids"] == ["civilian-range-receiver"] for margin in data["signed_margins"]
    )
    assert any(
        margin["candidate"] == "passive" and margin["against"] == "active" and margin["margin_nats"] > 0
        for margin in data["signed_margins"]
    )
    assert data["suggestions"][0]["status"] == "untested_suggestion"
    assert data["finding"]["claim_id"] == "correction"
    assert any("intent" in limitation.lower() for limitation in data["limitations"])
    assert data["missing_evidence"]["status"] == "present"
    assert data["contradictions"]["status"] == "claim_contradicted"
    assert data["reproduction"]["status"] == "verified"
    json.dumps(report, allow_nan=False)


def test_audit_replays_original_h_owner_and_dispatch_round_trip():
    case = sample_cases()
    report = dispatch("produce_report", case["produce_report"])
    args = dict(case["audit_report"], report=report, report_sha256=report["sha256"])
    result = dispatch("audit_report", args)
    assert result["verified"] is True
    assert result["physical_accuracy_established"] is False
    assert result["intent_established"] is False
    assert result["report_sha256"] == report["sha256"]


def test_fabricated_claims_fail_after_resealing_and_unknown_claim_input_is_rejected():
    case = sample_cases()
    report = produce_report(**case["produce_report"])
    fabricated = deepcopy(report["data"])
    fabricated["finding"]["preferred"] = "invented-model"
    altered = _seal(fabricated)
    args = dict(case["audit_report"], report=altered, report_sha256=altered["sha256"])
    with pytest.raises(ValueError, match="content|replayed|preferred"):
        audit_report(**args)
    with pytest.raises(ValueError, match="Unsupported report action arguments"):
        dispatch("produce_report", dict(case["produce_report"], claim="operator intent established"))


def test_source_pins_and_row_links_are_required():
    case = sample_cases()
    with pytest.raises(ValueError, match="digest|schema"):
        produce_report(
            case["produce_report"]["issued"],
            case["produce_report"]["assessment"],
            expected_sha256="0" * 64,
            assessment_sha256=case["produce_report"]["assessment_sha256"],
        )
    report = produce_report(**case["produce_report"])
    altered = deepcopy(report["data"])
    altered["evidence"]["rows"][0]["row_id"] = "not-a-native-row"
    altered_packet = _seal(altered)
    with pytest.raises(ValueError, match="content|replayed"):
        audit_report(
            altered_packet,
            case["audit_report"]["issued"],
            case["audit_report"]["assessment"],
            expected_sha256=case["audit_report"]["expected_sha256"],
            assessment_sha256=case["audit_report"]["assessment_sha256"],
            report_sha256=altered_packet["sha256"],
        )


def test_fabricated_partial_assessment_is_rejected_by_original_owner_replay():
    study = _study()
    issued = study["issued"]
    partial = deepcopy(study["assessment"])
    partial["data"]["status"] = "not_ready"
    partial["data"]["result"]["data"]["status"] = "not_ready"
    partial["data"]["result"]["data"]["preferred"] = None
    partial = _seal(partial["data"])
    with pytest.raises(ValueError, match="replay mismatch"):
        produce_report(
            issued,
            partial,
            expected_sha256=issued["sha256"],
            assessment_sha256=partial["sha256"],
        )


def test_dispatch_rejects_missing_and_unknown_actions():
    with pytest.raises(ValueError, match="Unsupported report action"):
        dispatch("claim-intent", {})
    with pytest.raises(ValueError, match="Missing report action arguments"):
        dispatch("produce_report", {})


def test_whole_document_digests_are_distinguished_from_owner_pins():
    from sim.estimation.augmented_dynamics import canonical_digest

    case = sample_cases()["audit_report"]
    for name, field in (
        ("issued", "expected_sha256"),
        ("assessment", "assessment_sha256"),
        ("report", "report_sha256"),
    ):
        with pytest.raises(ValueError, match=field + " requires the sealed /sha256"):
            audit_report(**dict(case, **{field: canonical_digest(case[name])}))
    assert audit_report(**case)["untested_analyst_text"] == ["/data/title", "/data/suggestions"]
