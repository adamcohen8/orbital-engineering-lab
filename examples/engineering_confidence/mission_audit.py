"""Replay insertion and recovery with varied launch steps and recovery substep limits."""

import argparse
from pathlib import Path

from sim.analysis.confidence_evidence import read_object
from sim.analysis.engineering_margins import evaluate_margin_matrix
from sim.analysis.study_lifecycle import _canonical_bytes, _semantic_sha256
from sim.execution.confidence_campaign import file_digest
from sim.execution.confidence_phases import phase
from sim.orbital_calculator import apogee_perigee_from_elements

from . import mission_cases as cases
from .mission import LIMITS, SEED, source

WITNESSES = (1.00075, 1.000875)
STEPS = ((2.0, 5.0), (1.0, 5.0), (2.0, 2.5), (1.0, 2.5))
EVENT_TOLERANCE_S = 2.0
NOMINAL = 1.0
LAUNCH_STEPS = (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625)
REFINED_STEPS = tuple((a, 1.0) for a in LAUNCH_STEPS) + ((LAUNCH_STEPS[-1], 0.5), (LAUNCH_STEPS[-1], 0.25))


def _grid(refine):
    return ((NOMINAL, *WITNESSES), REFINED_STEPS) if refine else (WITNESSES, STEPS)


def _diagnostics(producer, evidence):
    delivery = evidence["delivery"]
    coes = delivery.get("actual_coes")
    perigee = None
    if coes and 0 <= coes["ecc"] < 1:
        perigee = apogee_perigee_from_elements(coes["a_km"], coes["ecc"]).perigee_altitude_km

    def first_stage_sample(index):
        rows = producer.rows(
            "SELECT time_s FROM rocket_metrics WHERE object_id='rocket' "
            f"AND metric_name='stage_index' AND value={index} ORDER BY time_s LIMIT 1"
        )
        return rows[0]["time_s"] if rows else None

    return dict(
        first_stage_end_sample_s=first_stage_sample(1),
        second_stage_end_sample_s=first_stage_sample(2),
        position_error_km=delivery.get("position_error_km"),
        velocity_error_m_s=delivery.get("velocity_error_m_s"),
        payload_perigee_altitude_km=perigee,
        actuator_interval_count=evidence.get("actuator_interval_count"),
        measurement_count=evidence.get("measurement_count"),
    )


def classify(rows, *, refine=False):
    """Require both witnesses and all declared resolutions to support the bracket."""
    scales, steps = _grid(refine)
    expected = [(scale, a, b) for scale in scales for a, b in steps]
    if [(r["scale"], r["launch_step_s"], r["recovery_step_s"]) for r in rows] != expected:
        raise ValueError("Incomplete or reordered refinement")
    for scale, status in zip(WITNESSES, ("passed", "violated"), strict=True):
        group = [row for row in rows if row["scale"] == scale]
        if any(r["status"] != status or r["separation_s"] is None for r in group):
            return "reopened"
        times = [r["separation_s"] for r in group]
        if max(times) - min(times) > EVENT_TOLERANCE_S:
            return "reopened"
    return "stable_at_tested_resolutions"


def audit(root, *, run, refine=False):
    scales, steps = _grid(refine)
    root = Path(root).resolve()
    plan = dict(
        source=source("boundary"),
        requirements=cases.requirements(),
        witnesses=list(WITNESSES),
        steps=[list(pair) for pair in steps],
        sensor_seed=SEED,
        acceleration_m_s2=LIMITS[0],
        separation_tolerance_s=EVENT_TOLERANCE_S,
        simulator_interval_s=5.0,
        control_interval_s=1.0,
    )
    if refine:
        plan.update(nominal_control=NOMINAL, audit_sha256=file_digest(Path(__file__)))
    if run:
        root.mkdir(parents=True, exist_ok=False)
        (root / "plan.json").write_bytes(_canonical_bytes(plan))
    if read_object(root / "plan.json") != plan:
        raise ValueError("Refinement plan changed")
    rows = []
    for scale in scales:
        launches = {}
        for a, b in steps:
            name = f"{scale}-{a}"
            if a not in launches:
                launches[a] = phase(root / name, cases.launch(scale, step=a), run=run)
            evidence = cases.recover(launches[a], root / f"{name}-{b}", LIMITS[0], SEED, run=run, orbit_step=b)
            matrix = evaluate_margin_matrix(plan["requirements"], evidence)
            rows.append(
                dict(
                    scale=scale,
                    launch_step_s=a,
                    recovery_step_s=b,
                    status=matrix["status"],
                    separation_s=evidence["delivery"].get("delivery_time_s"),
                    metrics={r["metric"]: evidence.get(r["metric"]) for r in plan["requirements"]},
                    evidence_sha256=_semantic_sha256(evidence),
                    margins=matrix,
                    **(dict(diagnostics=_diagnostics(launches[a], evidence)) if refine else {}),
                )
            )
    result = dict(plan_sha256=_semantic_sha256(plan), rows=rows, status=classify(rows, refine=refine), added_trials=0)
    result["resolution_sha256"] = _semantic_sha256(result)
    path = root / ("refinement.json" if refine else "resolution.json")
    if run:
        path.write_bytes(_canonical_bytes(result))
    if read_object(path) != result:
        raise ValueError("Refinement evidence changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--refine", action="store_true", help="Include nominal thrust and subsecond steps")
    args = parser.parse_args()
    result = audit(args.root, run=args.action == "run", refine=args.refine)
    print(result["status"], _semantic_sha256(result))
