"""From a battery shortfall to matched discovery, freeze and independent qualification."""

import argparse
import json
from pathlib import Path

import yaml

from sim import SimulationConfig, SimulationWorkspace
from sim.analysis.confidence import assess, make_plan, record_case
from sim.analysis.confidence_access import build, inspect
from sim.analysis.confidence_audit import run_audit, verify_audit
from sim.analysis.confidence_evidence import read_object
from sim.analysis.confidence_recovery import screen, select
from sim.analysis.engineering_margins import evaluate_margin_matrix
from sim.analysis.study_lifecycle import _semantic_sha256
from sim.execution.confidence_campaign import file_digest
from sim.execution.confidence_refinement import scenario_identity
from sim.execution.provenance import runtime_implementation_digest
from tools.audit_computing_confidence import audit_file

from . import boundaries, computing, redesign, study

SOC = boundaries.SPEC + "power.initial_soc"
CAPACITY = boundaries.SPEC + "power.battery_capacity_wh"
DISCOVERY = (0.85, 0.90, 0.95)
HOLDOUT = (0.851, 0.925)
SEEDS = {2: 420001, 299: 430001}


def _bind(path, record, run):
    if run:
        study._write(path, record)
    if _semantic_sha256(read_object(path)) != _semantic_sha256(record):
        raise ValueError(f"Changed evidence in {path.name}")


def _measure(folder, config, run):
    config = config.with_output_dir(folder)
    if run:
        workspace = SimulationWorkspace(allow_external_config_paths=True)
        validation = workspace.validate(config)
        if not validation["ok"]:
            raise ValueError(validation["errors"])
        workspace.run(config)
    metrics = computing.extract_metrics(folder)
    return dict(metrics, inputs=scenario_identity(config), files=boundaries._files(folder))


def _worst(records, capacity):
    """Each objective is evaluated only after all three limits hold at every point."""
    result = dict(capacity_wh=capacity)
    for k, key, op in (
        ("thermal", "peak_temperature_k", max),
        ("battery", "minimum_soc", min),
        ("compute", "served_fraction", min),
    ):
        result[k] = {key: op(row[k][key] for row in records)}
    result["metric_availability"] = {
        r["metric"]: dict(units=r["units"], status="evaluated") for r in study.REQUIREMENTS
    }
    result["metric_availability"]["capacity_wh"] = dict(units="Wh", status="evaluated")
    result["records"] = records
    return result


def _screen(root, plan, run):
    def sample(raw):
        cfg = SimulationConfig.from_dict(raw)
        records = []
        for charge in DISCOVERY:
            c = cfg.with_value(SOC, charge)
            records.append(_measure(root / "discovery" / scenario_identity(c), c, run))
        return _worst(records, raw["objects"]["spacecraft"]["specs"]["power"]["battery_capacity_wh"])

    results = screen(plan, sample)
    _bind(root / "discovery.json", results, run)
    if any(r["execution"] != "completed" for r in results["population"]):
        raise ValueError("Discovery error. Inspect discovery.json before selecting a design.")
    return results


def _audit(root, plan, results, run):
    # Every design is examined at the lowest initial charge, including failed designs.
    configs = [SimulationConfig.from_dict(row["config"]).with_value(SOC, DISCOVERY[0]) for row in results["population"]]
    trials = [
        dict(
            iteration=i,
            config_hash=scenario_identity(cfg),
            seed=None,
            sampled_parameters={SOC: DISCOVERY[0], CAPACITY: row["evidence"]["capacity_wh"]},
        )
        for i, (cfg, row) in enumerate(zip(configs, results["population"], strict=True))
    ]
    audit_plan = make_plan(
        question="Are low-charge outcomes stable under thermal refinement?",
        requirements=study.REQUIREMENTS,
        trials=trials,
        source=dict(audit=plan["source"]["audit"], screen=results["screen_sha256"]),
    )
    packet = assess(
        audit_plan,
        [
            record_case(audit_plan, i, config_hash=trials[i]["config_hash"], evidence=row["evidence"]["records"][0])
            for i, row in enumerate(results["population"])
        ],
    )

    def runner(template, case):
        return boundaries.thermal_runner(root, template, case, configs[case["iteration"]])

    path = root / "audit.json"
    expected = audit_plan["plan_sha256"]
    if run:
        study._write(path, run_audit(packet, runner, expected_plan_sha256=expected))
    result = verify_audit(packet, read_object(path), expected_plan_sha256=expected)
    boundaries.verify_refinements(root, result)
    if result["status"] != "stable_on_selected_cases" or len(result["results"]) != len(configs):
        raise ValueError("Discovery requires a stable audit of every design")
    return result


def _parent(root, run, workers):
    """Reproduce and bind the original demonstration before any design changes."""
    campaign = root / "baseline"
    if run:
        study.prepare(campaign, n=299, seed=151299, workers=workers)
        study.run(campaign)
    packet = study.verify(campaign, config_path=redesign.COMPUTING_CONFIG)
    check = audit_file(campaign / "assessment.json")
    _bind(root / "baseline-energy.json", check, run)
    if not check["valid"] or packet["counts"]["failed"] == 0:
        raise ValueError("Expected a verified failing baseline")
    if [t["seed"] for t in packet["plan"]["trials"]] != list(range(151299, 151598)):
        raise ValueError("Baseline trial population changed")
    report = root / "baseline-report"
    if run:
        build(campaign, report)
    verified = inspect(report)
    if verified["ledger_sha256"] != packet["assessment_sha256"]:
        raise ValueError("Baseline assessment changed")
    return dict(
        assessment=packet["assessment_sha256"],
        report_sha256=verified["report_sha256"],
        counts=packet["counts"],
        decision=packet["decision"],
        violations=packet["violations"],
        energy_sha256=file_digest(root / "baseline-energy.json"),
    )


def investigate(root, *, run, trials=2, workers=1):
    root = Path(root).resolve()
    if run:
        if trials not in (2, 299) or workers not in (1, 2, 3, 4):
            raise ValueError("Use the two-case pilot or 299 fixed trials with one to four workers")
        root.mkdir(parents=True, exist_ok=False)
    else:
        settings = read_object(root / "plan.json")["source"]
        trials, workers = settings["trials"], settings["workers"]
    if type(trials) is not int or trials not in SEEDS or type(workers) is not int or workers not in range(1, 5):
        raise ValueError("Unexpected trial population or worker count")
    seed = SEEDS[trials]
    parent = _parent(root, run, workers) if trials == 299 else None
    plan = redesign.computing_recovery_plan(capacities_wh=(12250, 12500, 13000))
    count = len(plan["candidates"]) + 1
    policy = boundaries.compute_plan("monitor")["source"]["audit"]
    policy.update(random_cases=count, max_cases=count, max_calls=count * 3, ranking=None)
    plan["source"].update(
        baseline=parent,
        implementation=runtime_implementation_digest(),
        adapter=file_digest(Path(__file__)),
        discovery=list(DISCOVERY),
        holdout=list(HOLDOUT),
        audit=policy,
        seed=seed,
        trials=trials,
        workers=workers,
    )
    plan["plan_sha256"] = _semantic_sha256({k: v for k, v in plan.items() if k != "plan_sha256"})
    _bind(root / "plan.json", plan, run)
    screened = _screen(root, plan, run)
    audited = _audit(root, plan, screened, run)
    choice = select(plan, screened)
    _bind(root / "selection.json", choice, run)
    if choice["status"] != "selected":
        raise ValueError("No passing design in the declared grid")
    winner = next(c for c in plan["candidates"] if c["id"] == choice["selected_id"])
    selected = SimulationConfig.from_dict(winner["config"])
    held = [_measure(root / "holdouts" / str(i), selected.with_value(SOC, x), run) for i, x in enumerate(HOLDOUT)]
    _bind(root / "holdouts.json", dict(selection=choice["selection_sha256"], observations=held), run)
    if any(evaluate_margin_matrix(study.REQUIREMENTS, row)["status"] != "passed" for row in held):
        raise ValueError("Selected design failed reserved checks. No confirmation run.")
    variant = root / "frozen.yaml"
    frozen = dict(
        winner["config"],
        metadata=dict(
            winner["config"]["metadata"],
            selection_sha256=choice["selection_sha256"],
            audit_sha256=audited["audit_sha256"],
            holdouts_sha256=file_digest(root / "holdouts.json"),
        ),
    )
    if run:
        variant.write_text(yaml.safe_dump(frozen, sort_keys=False))
    if yaml.safe_load(variant.read_text()) != frozen:
        raise ValueError("Frozen selection changed")
    confirmation = root / "confirmation"
    if run:
        study.prepare(confirmation, n=trials, seed=seed, workers=workers, config_path=variant)
        study.run(confirmation, config_path=variant)
    packet = study.verify(confirmation, config_path=variant)
    if len(packet["cases"]) != trials or [t["seed"] for t in packet["plan"]["trials"]] != list(
        range(seed, seed + trials)
    ):
        raise ValueError("Independent trial population changed")
    check = audit_file(confirmation / "assessment.json")
    _bind(root / "energy.json", check, run)
    if not check["valid"]:
        raise ValueError("Independent computing audit failed. Inspect energy.json")
    report = root / "report"
    if run:
        build(confirmation, report)
    verified = inspect(report)
    if verified["ledger_sha256"] != packet["assessment_sha256"]:
        raise ValueError("Assessment identity changed")
    summary = dict(
        baseline=parent,
        selected=winner["id"],
        added_wh=winner["cost"],
        assessment=packet["assessment_sha256"],
        report_sha256=verified["report_sha256"],
        counts=packet["counts"],
        lower_bound=packet["lower_bound"],
        decision=packet["decision"],
        selection=choice["selection_sha256"],
        thermal_audit=audited["audit_sha256"],
    )
    _bind(root / "result.json", summary, run)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--trials", type=int, choices=(2, 299), default=2)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    print(
        json.dumps(investigate(args.root, run=args.action == "run", trials=args.trials, workers=args.workers), indent=2)
    )
