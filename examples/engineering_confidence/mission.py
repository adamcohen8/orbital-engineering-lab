"""Plan, run and replay linked mission assessments on retained OEL evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

from sim.analysis.confidence import assess, make_plan, record_case
from sim.analysis.confidence_access import build, inspect, preview
from sim.analysis.confidence_boundary import boundary_plan, explore
from sim.analysis.confidence_evidence import read_object
from sim.analysis.study_lifecycle import _canonical_bytes, _semantic_sha256
from sim.execution.confidence_campaign import file_digest
from sim.execution.confidence_phases import PhaseError, phase
from sim.execution.provenance import runtime_implementation_digest

from . import mission_cases as cases
from . import transfer_contracts

SEED = 2501
LIMITS = (0.02, 0.04)
DURATION = "simulator.duration_s"
ANGLE = "objects.target.initial_state.coes.true_anomaly_deg"
NAMES = ("recovery", "boundary", "contact")


def source(name):
    files = (
        Path(__file__),
        Path(cases.__file__),
        Path(transfer_contracts.__file__),
        cases.HOLD,
        cases.ACCESS if name == "contact" else cases.LAUNCH,
    )
    return dict(
        study=name,
        implementation_sha256=runtime_implementation_digest(),
        inputs={f.name: file_digest(f) for f in files},
        scope="Illustrative deterministic design. No independent population or hardware qualification.",
    )


def plan_for(name):
    origin = source(name)
    if name == "boundary":
        origin.update(
            question="Where does the 900 s waypoint decision change with thrust scale?",
            sensor_seed=SEED,
            acceleration_limit_m_s2=LIMITS[0],
        )
        return boundary_plan(
            source=origin,
            requirements=cases.requirements(),
            axes=[dict(parameter_path=cases.SCALE, units="unitless", values=[1.0, 1.001], width=0.0001251)],
            max_calls=7,
            max_depth=3,
            exploration_fraction=0.0,
            holdouts=[{cases.SCALE: s} for s in (1.0001, 1.00095)],
            case_bytes=32768,
        )
    labels = origin["labels"] = []
    trials = []

    def add(label, parameters, seed=None):
        labels.append(label)
        digest = _semantic_sha256([origin["inputs"], parameters, seed])
        trials.append(dict(iteration=len(trials), config_hash=digest, seed=seed, sampled_parameters=parameters))

    checks = None
    if name == "contact":
        question = "After coasting, is at least 1200 s of sampled station access available in six hours?"
        requirements = cases.contact_requirements()
        for angle in (0.0, 90.0):
            add(f"coast-{int(angle)}", {ANGLE: angle})
    elif name == "recovery":
        question = "Does the deployed payload reach the 900 s waypoint within the propellant allocation?"
        requirements = cases.requirements()
        pairs = []
        for label, scale in (("nominal", 1.0), ("low", 0.999), ("high", 1.001), ("stress", 1.003)):
            i = len(trials)
            for arm, limit in zip(("baseline", "increased"), LIMITS, strict=True):
                add(f"{label}-{arm}", {cases.SCALE: scale, cases.LIMIT: limit, DURATION: 600}, SEED)
            pairs.append(dict(key=label, reference=i, candidate=i + 1))
        add("no-separation-by-440s", {cases.SCALE: 1.0, cases.LIMIT: LIMITS[0], DURATION: 440}, SEED)
        checks = [
            dict(
                id="paired_" + metric,
                kind="comparative",
                requirement=metric,
                pairs=pairs,
                aggregation="mean",
                options=dict(reference={cases.LIMIT: LIMITS[0]}, candidate={cases.LIMIT: LIMITS[1]}),
                difference=dict(operator="less_than_or_equal", limit=0.0),
            )
            for metric in ("range_km", "speed_m_s", "fuel_used_kg")
        ]
    else:
        raise ValueError("Unknown mission study")
    return make_plan(question=question, requirements=requirements, trials=trials, source=origin, checks=checks)


def collect(root, plan, *, run):
    producers = {}

    def deploy(scale, duration):
        config = cases.launch(scale, duration)
        key = _semantic_sha256(config)
        if key not in producers:
            try:
                producers[key] = phase(root / "launches" / key, config, run=run)
            except PhaseError as exc:
                producers[key] = str(exc)
        if isinstance(producers[key], str):
            raise PhaseError(producers[key])
        return producers[key]

    if plan["source"]["study"] == "boundary":

        def sample(point):
            digest = _semantic_sha256([plan["plan_sha256"], point])
            a = deploy(point[cases.SCALE], 600)
            obs = cases.recover(a, root / "points" / digest, LIMITS[0], SEED, run=run)
            return dict(
                status="completed",
                regime="deployed" if obs["deployed"] else "undeployed",
                config_hash=digest,
                evidence=obs,
            )

        return explore(plan, sample)

    records = []
    for trial in plan["trials"]:
        i = trial["iteration"]
        params = trial["sampled_parameters"]
        path = root / "trials" / str(i)
        try:
            if ANGLE in params:
                a = phase(path / "coast", cases.coast(params[ANGLE]), run=run)
                obs = cases.contact(a, path / "contact", run=run)
            else:
                a = deploy(params[cases.SCALE], params[DURATION])
                obs = cases.recover(a, path / "recovery", params[cases.LIMIT], trial["seed"], run=run)
            result = dict(evidence=obs)
        except PhaseError as exc:
            result = dict(error=str(exc))
        records.append(record_case(plan, i, config_hash=trial["config_hash"], **result))
    return assess(plan, records)


def study(name, root, *, run):
    root = root.resolve()
    plan = plan_for(name)
    preview(plan)
    frozen = root / "plan.json"
    ledger = root / ("boundary.json" if name == "boundary" else "assessment.json")
    if run:
        root.mkdir(parents=True, exist_ok=False)
        frozen.write_bytes(_canonical_bytes(plan))
        packet = collect(root, plan, run=True)
        ledger.write_bytes(_canonical_bytes(packet))
        build(root, root / "report")
    if _semantic_sha256(read_object(frozen)) != _semantic_sha256(plan):
        raise ValueError("Study inputs or implementation changed")
    rebuilt = collect(root, plan, run=False)
    for path in (ledger, root / "report" / "ledger.json"):
        if _semantic_sha256(read_object(path)) != _semantic_sha256(rebuilt):
            raise ValueError("Retained phases disagree with assessment")
    return inspect(root / "report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("study", choices=NAMES)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report = study(args.study, args.root, run=args.action == "run")
    for case in report["cases"]:
        print(case.get("label", case["inputs"]), case["status"])
    print(report["report_sha256"])
    if any(c["status"] == "error" for c in report["cases"]):
        raise SystemExit("Phase execution errors retained in the assessment")


if __name__ == "__main__":
    main()
