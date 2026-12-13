"""Replay insertion and recovery at independent and jointly refined resolutions."""

import argparse
from pathlib import Path

from sim.analysis.confidence_evidence import read_object
from sim.analysis.engineering_margins import evaluate_margin_matrix
from sim.analysis.study_lifecycle import _canonical_bytes, _semantic_sha256
from sim.execution.confidence_phases import phase

from . import mission_cases as cases
from .mission import LIMITS, SEED, source

WITNESSES = (1.00075, 1.000875)
STEPS = ((2.0, 5.0), (1.0, 5.0), (2.0, 2.5), (1.0, 2.5))
EVENT_TOLERANCE_S = 2.0


def classify(rows):
    """Require both witnesses and all declared resolutions to support the bracket."""
    expected = [(scale, a, b) for scale in WITNESSES for a, b in STEPS]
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


def audit(root, *, run):
    root = Path(root).resolve()
    plan = dict(
        source=source("boundary"),
        requirements=cases.requirements(),
        witnesses=list(WITNESSES),
        steps=[list(pair) for pair in STEPS],
        sensor_seed=SEED,
        acceleration_m_s2=LIMITS[0],
        separation_tolerance_s=EVENT_TOLERANCE_S,
        control_interval_s=5.0,
    )
    if run:
        root.mkdir(parents=True, exist_ok=False)
        (root / "plan.json").write_bytes(_canonical_bytes(plan))
    if read_object(root / "plan.json") != plan:
        raise ValueError("Refinement plan changed")
    rows = []
    for scale in WITNESSES:
        launches = {}
        for a, b in STEPS:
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
                )
            )
    result = dict(plan_sha256=_semantic_sha256(plan), rows=rows, status=classify(rows), added_trials=0)
    result["resolution_sha256"] = _semantic_sha256(result)
    path = root / "resolution.json"
    if run:
        path.write_bytes(_canonical_bytes(result))
    if read_object(path) != result:
        raise ValueError("Refinement evidence changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = audit(args.root, run=args.action == "run")
    print(result["status"], _semantic_sha256(result))
