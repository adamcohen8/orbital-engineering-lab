# ruff: noqa: E402
"""Run a bounded, typed atmospheric-flight acceptance comparison.

The example deliberately keeps the public adapter small.  The mode comparison
is executed through the local study owner so its baseline, resolved vehicle,
upstream result and comparison arithmetic receive the same identity checks as a
normal OEL study.  The surrounding packet adds acceptance-study interpretation
without turning unavailable screen metrics into measurements.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.analysis.study_execution import (
    execute_study,
    preflight_study_execution,
    verify_study_execution,
)
from sim.analysis.study_lifecycle import (
    CAPABILITY_CONTRACTS,
    STUDY_CLAIMS_SCHEMA,
    STUDY_PLAN_SCHEMA,
    STUDY_REQUEST_SCHEMA,
)
from sim.execution.refinement import run_atmospheric_refinement

_MODES = ("direct", "aero", "hybrid")
_TARGET_DEG = 0.3
_RECOVERY_LIMITS = {
    "target_altitude_km": 500.0,
    "altitude_tolerance_km": 1.0,
    "minimum_verified_revolutions": 1.0,
}
_REFINEMENT_SCALES = (1.0, 0.5, 0.25)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _case_config(mode: str, fidelity: str, **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "mode": mode,
        "fidelity": fidelity,
        "target_deg": _TARGET_DEG,
    }
    config.update(overrides)
    return config


def _comparison_document(fidelity: str) -> dict[str, Any]:
    """Build the exact typed study graph used by this public example."""

    study_id = "atmospheric-flight-example"
    capabilities = ["aero_pass", "aero_comparison"]
    criteria = [
        {
            "criterion_id": "criterion-aero-pass",
            "description": "Retain an identity-bound direct-propulsion baseline pass.",
        },
        {
            "criterion_id": "criterion-aero-comparison",
            "description": "Compare matched direct, atmospheric and hybrid modes.",
        },
    ]
    request = {
        "schema_version": STUDY_REQUEST_SCHEMA,
        "study_id": study_id,
        "title": "Bounded atmospheric flight mode comparison",
        "question": "Can the selected vehicle mode satisfy the bounded trajectory, thermal, control and propellant criteria?",
        "capabilities": capabilities,
        "assumptions": [
            "The vehicle definition, coefficient table and entry controls are illustrative research inputs.",
            "All three mode cases share the resolved physical configuration and differ only in strategy fields.",
        ],
        "clarifications": [],
        "context": {
            "epoch": "0",
            "time_system": "UTC",
            "frame": "ECI",
            "units": "SI and km",
        },
        "fidelity": {
            "level": fidelity,
            "description": (
                "Bounded trajectory screen without a thermal history."
                if fidelity == "screen"
                else "Bounded coupled trajectory, control and thermal propagation."
            ),
        },
        "acceptance_criteria": criteria,
    }
    steps = [
        {
            "step_id": "aero-pass",
            "capability": "aero_pass",
            "analysis_interface": CAPABILITY_CONTRACTS["aero_pass"]["analysis_interface"],
            "expected_evidence_schema": CAPABILITY_CONTRACTS["aero_pass"]["evidence_schema"],
            "depends_on": [],
            "acceptance_criterion_ids": ["criterion-aero-pass"],
        },
        {
            "step_id": "aero-comparison",
            "capability": "aero_comparison",
            "analysis_interface": CAPABILITY_CONTRACTS["aero_comparison"]["analysis_interface"],
            "expected_evidence_schema": CAPABILITY_CONTRACTS["aero_comparison"]["evidence_schema"],
            "depends_on": ["aero-pass"],
            "acceptance_criterion_ids": ["criterion-aero-comparison"],
        },
    ]
    base = _case_config("direct", fidelity)
    inputs = {
        "aero-pass": {"problem": {"config": base}},
        "aero-comparison": {
            "problem": {
                "cases": [
                    {"case_id": mode, "config": _case_config(mode, fidelity)}
                    for mode in _MODES
                ]
            }
        },
    }
    claims = {
        "schema_version": STUDY_CLAIMS_SCHEMA,
        "study_id": study_id,
        "plan_sha256": "auto",
        "claims": [
            {
                "claim_id": "claim-aero-pass",
                "statement": "The retained direct baseline is identity-bound to the comparison.",
                "validation_level": "VC-1",
                "criterion_ids": ["criterion-aero-pass"],
                "evidence": [{"step_id": "aero-pass", "json_pointer": "/status"}],
            },
            {
                "claim_id": "claim-aero-comparison",
                "statement": "The matched mode comparison retains typed eligibility and arithmetic evidence.",
                "validation_level": "VC-1",
                "criterion_ids": ["criterion-aero-comparison"],
                "evidence": [{"step_id": "aero-comparison", "json_pointer": "/comparison"}],
            },
        ],
        "non_claims": [
            "The illustrative vehicle, coefficients and controls do not establish flight qualification.",
            "The supplied modes do not establish a global optimum or an operational recommendation.",
        ],
    }
    return {
        "schema_version": "oel.local_study_execution.v1",
        "request": request,
        "plan": {
            "schema_version": STUDY_PLAN_SCHEMA,
            "study_id": study_id,
            "request_sha256": "auto",
            "resource_profile": "laptop-safe",
            "steps": steps,
        },
        "claims": claims,
        "inputs": inputs,
    }


def _run_typed_comparison(destination: Path, fidelity: str) -> dict[str, Any]:
    document = _comparison_document(fidelity)
    preflight = preflight_study_execution(document)
    execution_dir = destination / "comparison"
    executed = execute_study(
        document,
        execution_dir,
        expected_sha256=preflight["execution_sha256"],
    )
    verified = verify_study_execution(execution_dir)
    evidence_path = execution_dir / "study/evidence/aero-comparison.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if not isinstance(evidence, dict):
        raise ValueError("Typed atmospheric comparison evidence must be an object.")
    return {
        "document": document,
        "preflight": preflight,
        "executed": executed,
        "verified": verified,
        "evidence": evidence,
        "evidence_path": evidence_path,
    }


def _metric_status(record: Mapping[str, Any], metric: str) -> str:
    availability = record.get("metric_availability")
    item = availability.get(metric) if isinstance(availability, Mapping) else None
    if not isinstance(item, Mapping):
        return "missing"
    return str(item.get("status", "missing"))


def _thermal_evidence(record: Mapping[str, Any]) -> dict[str, Any]:
    """Describe thermal evidence from its declared availability only."""

    status = _metric_status(record, "peak_temp_k")
    summary = record.get("summary")
    summary = summary if isinstance(summary, Mapping) else {}
    availability = record.get("metric_availability")
    item = availability.get("peak_temp_k") if isinstance(availability, Mapping) else None
    reason = item.get("reason") if isinstance(item, Mapping) else "not_declared"
    if status in {"available", "evaluated", "measured"}:
        return {
            "status": "evaluated",
            "metric": "peak_temp_k",
            "units": "K",
            "value_k": summary.get("peak_temp_k"),
            "component_id": summary.get("peak_temp_node_id"),
            "time_s": summary.get("peak_temp_time_s"),
            "source": "typed aero-comparison case result",
        }
    return {
        "status": status,
        "metric": "peak_temp_k",
        "units": "K",
        "value_k": None,
        "component_id": None,
        "time_s": None,
        "reason": str(reason),
        "source": "typed metric availability",
    }


def _recovery_evidence(summary: Mapping[str, Any], fidelity: str) -> dict[str, Any]:
    """Apply the actual 500 km acceptance bounds to retained summary values."""

    minimum_altitude = _RECOVERY_LIMITS["target_altitude_km"] - _RECOVERY_LIMITS["altitude_tolerance_km"]
    maximum_altitude = _RECOVERY_LIMITS["target_altitude_km"] + _RECOVERY_LIMITS["altitude_tolerance_km"]
    coast_min = summary.get("coast_min_km")
    coast_max = summary.get("coast_max_km")
    altitude_available = all(
        isinstance(value, (int, float)) and math.isfinite(float(value))
        for value in (coast_min, coast_max)
    )
    altitude_passed = bool(
        altitude_available
        and float(coast_min) >= minimum_altitude
        and float(coast_max) <= maximum_altitude
    )
    # Screen propagation retains the altitude bounds but has no full history
    # from which to credit a complete revolution.  This is an explicit fidelity
    # disposition, never an inference from a numeric placeholder.
    revolution_status = "not_evaluated" if fidelity == "screen" else "evaluated"
    revolutions = summary.get("verified_revolutions")
    revolution_passed = bool(
        revolution_status == "evaluated"
        and isinstance(revolutions, (int, float))
        and math.isfinite(float(revolutions))
        and float(revolutions) >= _RECOVERY_LIMITS["minimum_verified_revolutions"]
    )
    status = (
        "verified"
        if altitude_passed and revolution_passed
        else "shortfall"
        if revolution_status == "evaluated"
        else "not_evaluated"
    )
    return {
        "status": status,
        "limits": dict(_RECOVERY_LIMITS),
        "coast_min_km": coast_min,
        "coast_max_km": coast_max,
        "verified_revolutions": revolutions,
        "altitude_window_passed": altitude_passed,
        "revolution_status": revolution_status,
        "revolution_requirement_passed": revolution_passed,
        "source": "retained atmospheric case summary",
    }


def _acceptance_assessment(
    record: Mapping[str, Any], thermal: Mapping[str, Any], recovery: Mapping[str, Any]
) -> dict[str, Any]:
    required_metrics = (
        "fuel_kg",
        "plane_change_deg",
        "coast_min_km",
        "coast_max_km",
        "peak_temp_k",
    )
    unavailable = [
        metric
        for metric in required_metrics
        if _metric_status(record, metric) not in {"available", "evaluated", "measured"}
    ]
    reasons = list(record.get("eligibility_reasons", []))
    reasons.extend(f"metric_{metric}_{_metric_status(record, metric)}" for metric in unavailable)
    if recovery.get("status") != "verified":
        reasons.append(f"recovery_{recovery.get('status', 'missing')}")
    return {
        "comparison_eligible": bool(record.get("eligible")),
        "acceptance_eligible": bool(record.get("eligible")) and not reasons,
        "unavailable_metrics": unavailable,
        "reasons": sorted(set(str(item) for item in reasons)),
        "thermal_status": thermal.get("status"),
        "recovery_status": recovery.get("status"),
    }


def _shortfall(summary: Mapping[str, Any], recovery: Mapping[str, Any]) -> dict[str, Any] | None:
    if bool(summary.get("feasible")):
        return None
    raw_violations = str(summary.get("violations", ""))
    violations = [item for item in raw_violations.split(",") if item]
    plane = {
        "observed_plane_change_deg": summary.get("plane_change_deg"),
        "target_plane_change_deg": _TARGET_DEG,
        "absolute_error_deg": summary.get("plane_error_deg"),
    }
    return {
        "status": "shortfall",
        "violations": violations,
        "time_s": summary.get("duration_s"),
        "plane_change": plane,
        "recovery_status": recovery.get("status"),
        "source": "retained atmospheric case summary",
    }


def _refinement_exercise(
    destination: Path,
    fidelity: str,
    case_records: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Run the atmospheric refinement through OEL's convergence owner."""

    if fidelity != "full":
        result = {
            "status": "not_evaluated",
            "verification_status": "not_evaluated",
            "passed": False,
            "reason": "full_fidelity_required",
            "levels": [],
            "pairs": [],
        }
        _write_json(destination / "refinement.json", result)
        return result

    plan = {
        "study_id": "atmospheric-flight-aero-refinement",
        "parameter": "step_scale",
        "levels": [
            {"label": label, "value": scale}
            for label, scale in zip(
                ("step-coarse", "step-medium", "step-fine"),
                _REFINEMENT_SCALES,
                strict=True,
            )
        ],
        "metrics": [
            {
                "name": "fuel_kg",
                "units": "kg",
                "absolute_tolerance": 1.0e-3,
                "relative_tolerance": 5.0e-4,
            },
            {
                "name": "plane_change_deg",
                "units": "deg",
                "absolute_tolerance": 1.0e-3,
                "relative_tolerance": 5.0e-4,
            },
            {
                "name": "peak_temp_k",
                "units": "K",
                "absolute_tolerance": 1.0e-3,
                "relative_tolerance": 5.0e-4,
            },
            {
                "name": "coast_min_km",
                "units": "km",
                "absolute_tolerance": 1.0e-3,
                "relative_tolerance": 5.0e-4,
            },
            {
                "name": "coast_max_km",
                "units": "km",
                "absolute_tolerance": 1.0e-3,
                "relative_tolerance": 5.0e-4,
            },
            {
                "name": "duration_s",
                "units": "s",
                "absolute_tolerance": 1.0e-3,
                "relative_tolerance": 5.0e-4,
            },
        ],
        "base_problem": _case_config("aero", "full"),
        "decision_fields": ["status", "feasible"],
        "minimum_successive_pairs": 2,
        "require_event_sequence": True,
        "failure_policy": "continue",
        "resource_budget": {
            "max_step_count": 500_000,
            "max_storage_bytes": 2_000_000_000,
            "max_memory_bytes": 2_000_000_000,
            "max_level_step_count": 250_000,
            "max_level_storage_bytes": 1_000_000_000,
        },
    }
    evidence_path = destination / "refinement-convergence.json"
    convergence = run_atmospheric_refinement(
        plan,
        _case_config("aero", "full"),
        output_path=evidence_path,
    )
    evidence = convergence.to_mapping()
    result = {
        "status": "verified" if convergence.passed else "inconclusive",
        "verification_status": convergence.disposition,
        "passed": bool(convergence.passed),
        "authority": "sim.execution.refinement.run_atmospheric_refinement",
        "convergence_evidence_schema": evidence["schema_version"],
        "study_id": evidence["study_id"],
        "mode": "aero",
        "fidelity": "full",
        "levels": evidence["records"],
        "pairs": evidence["pairs"],
        "metrics": evidence["metrics"],
        "convergence_evidence_path": "refinement-convergence.json",
        "claim_limits": evidence["claim_limits"],
    }
    _write_json(destination / "refinement.json", result)
    return result


def run_study(output_root: str | Path, *, fidelity: str = "screen") -> dict[str, Any]:
    """Compare direct propulsion, atmospheric steering and hybrid recovery."""

    if fidelity not in {"screen", "full"}:
        raise ValueError("fidelity must be 'screen' or 'full'")
    destination = Path(output_root).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"output_root must be absent or empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    typed = _run_typed_comparison(destination, fidelity)
    evidence = typed["evidence"]
    records = {
        str(item["case_id"]): item
        for item in evidence.get("case_results", [])
        if isinstance(item, Mapping)
    }
    if set(records) != set(_MODES):
        raise ValueError("Typed atmospheric comparison did not retain all expected modes.")

    cases: dict[str, dict[str, Any]] = {}
    recovery_verification: dict[str, dict[str, Any]] = {}
    recovered_shortfalls: list[str] = []
    for mode in _MODES:
        record = records[mode]
        summary = record.get("summary")
        if not isinstance(summary, Mapping):
            raise ValueError(f"Typed atmospheric case {mode!r} has no summary.")
        summary = dict(summary)
        thermal = _thermal_evidence(record)
        recovery = _recovery_evidence(summary, fidelity)
        acceptance = _acceptance_assessment(record, thermal, recovery)
        shortfall = _shortfall(summary, recovery)
        if shortfall is not None:
            recovered_shortfalls.append(mode)
        recovery_verification[mode] = recovery
        case = {
            "schema_version": "oel.coupled_atmospheric_flight_case.v2",
            "case_id": mode,
            "config": _case_config(mode, fidelity),
            "summary": summary,
            "metric_availability": record.get("metric_availability", {}),
            "comparison_eligibility": {
                "eligible": bool(record.get("eligible")),
                "reasons": list(record.get("eligibility_reasons", [])),
            },
            "acceptance": acceptance,
            "thermal": thermal,
            "recovery": recovery,
            "shortfall": shortfall,
            "identity": {
                "config_sha256": record.get("config_sha256"),
                "result_semantic_sha256": record.get("result_semantic_sha256"),
                "samples_digest": record.get("samples_digest"),
            },
        }
        _write_json(destination / f"{mode}.json", case)
        cases[mode] = {
            "status": summary.get("status"),
            "feasible": summary.get("feasible"),
            "violations": summary.get("violations"),
            "fuel_kg": summary.get("fuel_kg"),
            "plane_change_deg": summary.get("plane_change_deg"),
            "peak_flux_w_m2": summary.get("peak_flux_w_m2"),
            "peak_temp_k": summary.get("peak_temp_k"),
            "thermal_evidence": thermal["status"],
            "thermal": thermal,
            "verified_revolutions": summary.get("verified_revolutions"),
            "recovery": recovery,
            "acceptance": acceptance,
            "comparison_eligible": acceptance["comparison_eligible"],
            "acceptance_eligible": acceptance["acceptance_eligible"],
            "unavailable_metrics": acceptance["unavailable_metrics"],
            "shortfall": shortfall,
        }

    refinement = _refinement_exercise(destination, fidelity, records)
    comparison = dict(evidence["comparison"])
    baseline = cases["direct"]
    thermal_evidence_complete = all(
        item["thermal_evidence"] == "evaluated" for item in cases.values()
    )
    refinement_complete = fidelity != "full" or refinement["passed"] is True
    evidence_status = (
        "verified"
        if evidence.get("status") == "completed"
        and thermal_evidence_complete
        and refinement_complete
        else "inconclusive"
    )
    receipt = typed["executed"]["receipt"]
    summary = {
        "schema_version": "oel.coupled_atmospheric_flight_summary.v2",
        "status": evidence_status,
        "question": "Can the vehicle satisfy the selected trajectory, thermal, control and propellant criteria?",
        "fidelity": fidelity,
        "cases": cases,
        "eligible_cases": [
            mode for mode in _MODES if records[mode].get("eligible") is True
        ],
        "acceptance_eligible_cases": [
            mode for mode in _MODES if cases[mode]["acceptance_eligible"]
        ],
        "baseline_acceptance": baseline["acceptance"],
        "baseline_unavailable": bool(baseline["acceptance"]["unavailable_metrics"]),
        "thermal_evidence_complete": thermal_evidence_complete,
        "recovery_verification": recovery_verification,
        "recovered_shortfalls": recovered_shortfalls,
        "comparison": comparison,
        "typed_comparison": {
            "comparison_schema_version": evidence.get("comparison_schema_version"),
            "status": evidence.get("status"),
            "execution_sha256": receipt.get("execution_sha256"),
            "bundle_semantic_sha256": receipt.get("bundle_semantic_sha256"),
            "verification_status": typed["verified"].get("status"),
            "source_product_sha256s": evidence.get("source_product_sha256s", []),
            "evidence_path": "comparison/study/evidence/aero-comparison.json",
        },
        "refinement": refinement,
        "output_dir": str(destination),
        "claim_limits": [
            "The coefficient table, vehicle properties and entry controls are illustrative research inputs.",
            "Thermal eligibility follows explicit metric availability. A not_evaluated metric is unavailable evidence, and numeric placeholders are never interpreted as measurements.",
            "A screen retains 500 km altitude bounds but does not evaluate a full revolution count; no full recovery claim is made until that evidence is available.",
            "A recovered 500 km coast does not erase a separate trajectory or control shortfall; each component and its retained time are reported separately.",
            "The typed comparison ranks only these supplied modes under matched assumptions and does not establish global optimality, flight qualification or an operational recommendation.",
        ],
    }
    _write_json(destination / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--fidelity", choices=("screen", "full"), default="screen")
    args = parser.parse_args(argv)
    print(json.dumps(run_study(args.output_root, fidelity=args.fidelity), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
