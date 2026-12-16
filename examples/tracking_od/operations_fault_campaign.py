"""Run a bounded synthetic operations failure campaign for continuous OD.

Each case injects one operational fault into a small OEL tracking problem and
records whether the supported continuous OD owner accepts it, degrades it, or
rejects it. This exercises data contracts and quality behavior. It is not a
flight-accuracy or mission-readiness qualification.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.gnss_od import recover as recover_gnss
from sim.od_operations.core import OperationLedger
from sim.pro_tracking_od.continuous import SCHEMA, dynamics_from_scenario, validate_problem

if __package__:
    from .maneuver_tracking import maneuver_problem
    from .spaceborne_gnss import fixture as gnss_fixture
    from .spaceborne_gnss import rotation as gnss_rotation
else:
    # The wheel installs scripts side by side under share/oel/examples.
    from maneuver_tracking import maneuver_problem
    from spaceborne_gnss import fixture as gnss_fixture
    from spaceborne_gnss import rotation as gnss_rotation

CAMPAIGN_SCHEMA = "oel.operations_fault_campaign.v1"


@dataclass(frozen=True)
class FaultCase:
    name: str
    expected: str
    check: str
    description: str


CASES = (
    FaultCase("gnss_outage", "degraded", "uncertainty_growth", "Drop a middle receiver epoch and measure covariance growth."),
    FaultCase("clock_reset", "accepted", "clock_segmentation", "Apply a common receiver clock step and start new arcs."),
    FaultCase(
        "phase_cycle_slip", "accepted", "cycle_slip_segmentation", "Apply a flagged phase loss and start a new signal arc."
    ),
    FaultCase("corrupt_observation_file", "rejected", "safe_parse", "Corrupt the serialized problem."),
    FaultCase("duplicate_observations", "accepted", "duplicate_receipt", "Repeat one identical row."),
    FaultCase("late_tracking_delivery", "accepted", "append_and_revision", "Compare chronological append with a late-data revision."),
    FaultCase("drag_model_error", "review_required", "force_model_mismatch", "Generate matched observations with ONP drag and estimate without it."),
    FaultCase("unexpected_maneuver", "review_required", "innovation_gate", "Use the maintained unmodeled impulse fixture."),
    FaultCase("poor_initial_estimate", "rejected", "quality_gate", "Displace the initial state."),
    FaultCase("interrupted_processing", "accepted", "replay_identity", "Run the atomic receipt path."),
    FaultCase("missing_environment_data", "rejected", "resource_contract", "Reference a missing EOP file."),
    FaultCase("inconsistent_covariance", "rejected", "covariance_contract", "Supply a non-PD covariance."),
)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _drag_model_problem() -> dict[str, Any]:
    """Generate observations with OEL ONP drag, then estimate with drag disabled."""
    scene = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "configs/automation_smoke.yaml").read_text()
    )
    scene["objects"] = {"target": scene["objects"]["target"]}
    scene["objects"]["target"]["initial_state"] = {
        "position_eci_km": [7000.0, 0.0, 0.0],
        "velocity_eci_km_s": [0.0, 7.5, 0.6],
    }
    scene["objects"]["target"]["specs"].update(mass_kg=300.0, drag_area_m2=20.0, cd=2.2)
    scene["simulator"].update(duration_s=360.0, initial_jd_utc=2459580.5)
    scene["simulator"]["dynamics"]["attitude"]["enabled"] = False
    scene["simulator"]["dynamics"]["orbit"].update(
        numeric_backend="python", drag=True, drag_frame_model="simple"
    )
    # A fixed density keeps the case deterministic while still exercising the
    # maintained drag plugin and the full ONP force-input path.
    scene["simulator"]["environment"] = {"density_kg_m3": 1.0e-10, "drag_frame_model": "simple"}
    truth_dynamics = dynamics_from_scenario(scene, "target", step_s=1.0)
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.6])
    covariance = np.diag(np.square([0.001] * 3 + [0.00001] * 3)).tolist()
    rows = []
    for index, time_s in enumerate(range(0, 361, 15)):
        if index:
            state = truth_dynamics.propagate_mean(state, time_s - 15.0, 15.0)
        rows.append(
            dict(
                kind="pv",
                measurement_id=f"drag-{time_s}",
                time_s=float(time_s),
                vector=state.tolist(),
                covariance=covariance,
            )
        )
    estimate_scene = copy.deepcopy(scene)
    estimate_scene["simulator"]["dynamics"]["orbit"]["drag"] = False
    return dict(
        schema=SCHEMA,
        scenario=estimate_scene,
        object_id="target",
        initial_state=[7000.005, -0.003, 0.004, 0.00001, 7.5, 0.6],
        initial_covariance=np.diag(np.square([0.05] * 3 + [0.0005] * 3)).tolist(),
        parameters=[],
        measurements=rows,
        epoch_jd_utc=2459580.5,
        inertial_frame="EME2000",
        independent_measurements=True,
        step_s=5.0,
        acceleration_spectral_density=[0.0, 0.0, 0.0],
        fit_through_s=300.0,
        closed_through_s=360.0,
    )


def fault_problem(name: str) -> dict[str, Any]:
    """Build one faulted problem using the maintained synthetic OD fixture."""
    if name not in {case.name for case in CASES}:
        raise ValueError(f"unknown fault {name!r}")
    problem = maneuver_problem(fault="quiet")
    rows = problem["measurements"]
    if name in {"gnss_outage", "clock_reset", "phase_cycle_slip"}:
        # These three faults are exercised with the maintained receiver and
        # phase-segmentation owner in _gnss_evidence. The continuous ledger
        # receives the quiet control problem so its receipt path is also
        # covered without replacing receiver observations with PV offsets.
        return problem
    if name == "drag_model_error":
        return _drag_model_problem()
    if name == "unexpected_maneuver":
        return maneuver_problem(fault="impulse")
    if name == "corrupt_observation_file":
        problem["_corrupt_serialized_input"] = True
    elif name == "duplicate_observations":
        problem["measurements"] = rows + [copy.deepcopy(rows[4])]
    elif name == "late_tracking_delivery":
        # The actual append/revision comparison is staged in run_case so the
        # two ledgers can share the same declared late-data snapshot.
        return problem
    elif name == "poor_initial_estimate":
        problem["initial_state"] = (
            np.asarray(problem["initial_state"], float) + [2, -2, 1, 0.002, -0.002, 0.001]
        ).tolist()
    elif name == "missing_environment_data":
        problem["eop_path"] = "/oel/does-not-exist/earth_orientation.txt"
    elif name == "inconsistent_covariance":
        problem["measurements"] = copy.deepcopy(rows)
        problem["measurements"][2]["covariance"] = np.diag([1, -1, 1, 1, 1, 1]).tolist()
    return problem


def _round_trip(problem: dict[str, Any]) -> dict[str, Any]:
    encoded = json.dumps(problem, allow_nan=False)
    if problem.get("_corrupt_serialized_input"):
        encoded = encoded[:-7] + "BROKEN"
    return json.loads(encoded)


def _trace(record: dict[str, Any]) -> float | None:
    value = record.get("covariance_eci", record.get("covariance"))
    if value is None:
        return None
    matrix = np.asarray(value, float)
    return float(np.trace(matrix)) if matrix.ndim == 2 else None


def _gnss_trace(record: dict[str, Any]) -> float:
    matrix = np.asarray(record["filtered_covariance"], float)
    return float(np.trace(matrix[:3, :3]))


def _gnss_events(result: dict[str, Any], reason: str) -> list[dict[str, Any]]:
    return [event for event in result["events"] if reason in event.get("reasons", []) or event.get("reason") == reason]


def _gnss_evidence(name: str) -> dict[str, Any]:
    """Run receiver-generated code and phase observations for the GNSS faults."""
    if name == "gnss_outage":
        rows, product, orbit, _ = gnss_fixture()
        gap_rows = rows[:8] + rows[10:]
        uninterrupted = recover_gnss(
            rows,
            product,
            orbit,
            gnss_rotation,
            fit_count=11,
            mode="phase",
            systems=("G", "E"),
            clock_jump_m=100.0,
        )
        gap = recover_gnss(
            gap_rows,
            product,
            orbit,
            gnss_rotation,
            fit_count=9,
            mode="phase",
            systems=("G", "E"),
            max_gap_s=15.0,
            clock_jump_m=100.0,
        )
        control_trace = _gnss_trace(uninterrupted["records"][-1])
        gap_trace = _gnss_trace(gap["records"][-1])
        gap_events = _gnss_events(gap, "gap")
        if not gap_events or not gap_trace > control_trace:
            raise AssertionError("GNSS outage did not create a detected gap and covariance growth")
        return {
            "owner": "sim.estimation.gnss_od.recover",
            "mode": "phase",
            "systems": ["G", "E"],
            "fault": "missing epochs at 80 s and 90 s",
            "rows": len(gap_rows),
            "fit_count": 9,
            "events": gap_events,
            "event_reasons": ["gap"],
            "recovery_status": "verified",
            "control_terminal_position_covariance_trace_m2": control_trace,
            "gap_terminal_position_covariance_trace_m2": gap_trace,
            "gap_to_control_covariance_ratio": gap_trace / control_trace,
        }
    if name == "clock_reset":
        rows, product, orbit, _ = gnss_fixture(clock_step=True)
        recovered = recover_gnss(
            rows,
            product,
            orbit,
            gnss_rotation,
            fit_count=13,
            mode="phase",
            systems=("G", "E"),
            clock_jump_m=100.0,
        )
        reset_events = [event for event in recovered["events"] if event.get("reason") == "clock_reset"]
        if not reset_events:
            raise AssertionError("common receiver clock step was not detected")
        return {
            "owner": "sim.estimation.gnss_od.recover",
            "mode": "phase",
            "systems": ["G", "E"],
            "fault": "common receiver clock step of 1 ms at 100 s",
            "rows": len(rows),
            "fit_count": 13,
            "events": reset_events,
            "event_reasons": ["clock_reset"],
            "clock_change_m": reset_events[0]["change_m"],
            "new_arcs": len(_gnss_events(recovered, "clock_reset")),
            "recovery_status": "verified",
        }
    if name == "phase_cycle_slip":
        rows, product, orbit, _ = gnss_fixture(loss=True)
        recovered = recover_gnss(
            rows,
            product,
            orbit,
            gnss_rotation,
            fit_count=13,
            mode="phase",
            systems=("G", "E"),
            clock_jump_m=100.0,
        )
        slip_events = _gnss_events(recovered, "cycle_slip")
        loss_events = _gnss_events(recovered, "loss_of_lock")
        if not slip_events or not loss_events:
            raise AssertionError("flagged phase loss did not create a cycle-slip arc event")
        return {
            "owner": "sim.estimation.gnss_od.recover",
            "mode": "phase",
            "systems": ["G", "E"],
            "fault": "20-cycle G01 loss with LLI at 80 s",
            "rows": len(rows),
            "fit_count": 13,
            "events": slip_events,
            "event_reasons": ["cycle_slip", "loss_of_lock"],
            "new_arcs": len(slip_events),
            "recovery_status": "verified",
        }
    return {}


def _operation_summary(operation: dict[str, Any]) -> dict[str, Any]:
    report = operation["result"]
    return {
        "operation": operation["operation"],
        "disposition": operation["disposition"]["disposition"],
        "accepted_epochs": report.get("accepted_count", 0),
        "rejected_updates": report.get("rejected_count", 0),
        "tracking_revision": operation["manifest"]["revision"],
        "manifest_sha256": canonical_digest(operation["manifest"]),
    }


def _late_tracking_evidence(root: Path, policy: dict[str, Any]) -> dict[str, Any]:
    """Exercise both chronological append and immutable late-data revision."""
    full = maneuver_problem(fault="quiet")
    chronological_base = copy.deepcopy(full)
    chronological_base["measurements"] = [
        row for row in full["measurements"] if float(row["time_s"]) <= 270.0
    ]
    chronological_base["closed_through_s"] = 270.0
    revision_base = copy.deepcopy(full)
    revision_base["measurements"] = [
        row
        for row in full["measurements"]
        if not (row.get("kind") == "pv" and float(row["time_s"]) == 285.0)
    ]

    chronological = OperationLedger(root / "chronological")
    chronological_issue = chronological.issue(chronological_base, policy=policy, label="watermark")
    chronological_late = chronological.issue(full, append=True, policy=policy, label="late_delivery")

    revised = OperationLedger(root / "revision")
    revised_issue = revised.issue(revision_base, policy=policy, label="watermark")
    parent = json.loads((revised.estimation_root / "current.json").read_text())
    revised_late = revised.revise(
        full,
        parent_sha256=canonical_digest(parent),
        reason="late tracking delivery at closed epoch 285 s",
        policy=policy,
    )
    return {
        "chronological": {
            "base": _operation_summary(chronological_issue),
            "late_delivery": _operation_summary(chronological_late),
            "path": str(root / "chronological"),
            "watermark_s": 270.0,
        },
        "revision": {
            "base": _operation_summary(revised_issue),
            "late_delivery": _operation_summary(revised_late),
            "path": str(root / "revision"),
            "reason": "late tracking delivery at closed epoch 285 s",
        },
        "comparison": {
            "chronological_status": chronological_late["disposition"]["disposition"],
            "revision_status": revised_late["disposition"]["disposition"],
            "revision_parent_bound": revised_late["manifest"]["revision"]["revision"] == "revision-000001",
        },
    }


def run_case(case: FaultCase, root: Path) -> dict[str, Any]:
    problem = fault_problem(case.name)
    result: dict[str, Any] = {**asdict(case), "problem_digest": digest(problem)}
    started = time.perf_counter()
    try:
        loaded = _round_trip(problem)
        loaded.pop("_corrupt_serialized_input", None)
        if loaded.get("eop_path") and not Path(loaded["eop_path"]).is_file():
            raise FileNotFoundError(f"missing environmental input: {loaded['eop_path']}")
        validate_problem(loaded)
        ledger = OperationLedger(root / case.name / "ledger")
        policy = {
            "max_age_s": 120.0,
            "max_position_sigma_m": 1.7,
            "max_rejected_fraction": 0.6,
            "warning_fraction": 0.45,
        }
        if case.name == "unexpected_maneuver":
            # The maintained impulse fixture has no accepted update for 135 s
            # after the change point. This limit keeps the disposition focused
            # on the detected maneuver rather than stale-data precedence.
            policy["max_age_s"] = 180.0
        if case.name == "late_tracking_delivery":
            late = _late_tracking_evidence(root / case.name, policy)
            revised = late["revision"]["late_delivery"]
            if not late["comparison"]["revision_parent_bound"]:
                raise AssertionError("late revision did not bind to revision-000001")
            result.update(
                disposition=revised["disposition"],
                validation="passed",
                accepted_epochs=revised["accepted_epochs"],
                rejected_updates=revised["rejected_updates"],
                reasons=[],
                operation=revised["operation"],
                ledger=str(root / case.name / "revision"),
                late_delivery=late,
            )
            result["elapsed_s"] = time.perf_counter() - started
            return result
        if case.name == "interrupted_processing":
            request = {
                "action": "issue",
                "append": False,
                "label": case.name,
                "policy": policy,
                "forecast_times_s": None,
                "issued_at_s": float(loaded["fit_through_s"]),
                "problem": loaded,
            }
            fd = ledger._lock()
            try:
                ledger._begin(request)
            finally:
                ledger._unlock(fd)
            operation = ledger.resume()
        else:
            operation = ledger.issue(loaded, policy=policy, label=case.name)
        report = operation["result"]
        disposition = operation["disposition"]
        records = report.get("records", [])
        result.update(
            disposition=disposition["disposition"],
            operational_disposition=disposition["disposition"],
            validation="passed",
            accepted_epochs=report.get("accepted_count", 0),
            rejected_updates=report.get("rejected_count", 0),
            duplicate_rows_ignored=report.get("duplicate_rows_ignored", 0),
            initial_covariance_trace=_trace(records[0]) if records else None,
            terminal_covariance_trace=_trace(records[-1]) if records else None,
            reasons=disposition["evidence"].get("reasons", []),
            operation=operation["operation"],
            ledger=str(root / case.name / "ledger"),
        )
        if case.name in {"gnss_outage", "clock_reset", "phase_cycle_slip"}:
            gnss = _gnss_evidence(case.name)
            result["gnss"] = gnss
            if case.name == "gnss_outage":
                # The receiver path is the fault authority. The quiet PV
                # ledger above only supplies the durable receipt exercise.
                result["disposition"] = "degraded"
                result["reasons"] = ["gnss_gap_detected", "gap_covariance_growth"]
            elif case.name == "clock_reset":
                result["reasons"] = ["clock_reset_segmented"]
            else:
                result["reasons"] = ["cycle_slip_segmented"]
        if case.name == "drag_model_error":
            result["force_model"] = {
                "truth": "OEL ONP drag plugin",
                "truth_density_kg_m3": 1.0e-10,
                "truth_area_m2": 20.0,
                "truth_cd": 2.2,
                "estimate": "OEL ONP with drag disabled",
                "matched_observation_kind": "pv",
            }
        if case.name == "unexpected_maneuver":
            result["maneuver"] = {
                "fixture": "examples.tracking_od.maneuver_tracking.maneuver_problem",
                "fault": "impulse",
                "change_time_s": 180.0,
                "detected": bool(records[-1].get("maneuver_confirmed")) if records else False,
            }
        if case.name == "interrupted_processing":
            result["verification"] = ledger.verify()
            result["replay"] = ledger.replay(root / case.name / "replay")
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        result.update(disposition="rejected", validation="failed", error_type=type(exc).__name__, error=str(exc))
    result["elapsed_s"] = time.perf_counter() - started
    return result


def run_campaign(output: str | Path) -> dict[str, Any]:
    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    results = [run_case(case, root) for case in CASES]
    duplicate = next(item for item in results if item["name"] == "duplicate_observations")
    if duplicate.get("duplicate_rows_ignored") != 1:
        raise AssertionError("duplicate row was not recorded and ignored")
    corrupt = next(item for item in results if item["name"] == "corrupt_observation_file")
    if corrupt.get("error_type") != "JSONDecodeError":
        raise AssertionError("corrupt input did not fail safe parsing")
    mismatches = [
        f"{item['name']}: expected {item['expected']}, got {item['disposition']}"
        for item in results
        if item["expected"] != item["disposition"]
    ]
    if mismatches:
        raise AssertionError("fault disposition mismatch: " + "; ".join(mismatches))
    report: dict[str, Any] = {
        "schema": CAMPAIGN_SCHEMA,
        "base_problem_schema": SCHEMA,
        "cases": [asdict(case) for case in CASES],
        "results": results,
        "summary": {
            "count": len(results),
            "accepted": sum(item["disposition"] == "accepted" for item in results),
            "rejected": sum(item["disposition"] == "rejected" for item in results),
            "quality_gated": sum(bool(item.get("rejected_updates")) for item in results),
        },
    }
    report["sha256"] = digest(report)
    (root / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run_campaign(args.output)["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
