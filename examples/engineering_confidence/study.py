"""Orbital computing demonstration. Only the run command starts a simulation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from examples.engineering_confidence import computing
from sim.analysis.confidence import Record, assess, make_plan, record_case, validate_plan, verify_assessment
from sim.analysis.confidence_statistics import minimum_trials
from sim.analysis.confidence_uncertainty import UNCERTAINTY_INPUT_SCHEMA_VERSION, compile_uncertainty
from sim.analysis.study_lifecycle import _semantic_sha256
from sim.config import scenario_config_from_dict
from sim.execution.confidence_campaign import collect_campaign, file_digest, plan_campaign

ROOT = Path(__file__).resolve().parents[2]
QUESTION = "Can the 600 s compute burst meet thermal, charge and service limits together?"
REQUIREMENTS = [
    dict(id="thermal", metric="thermal.peak_temperature_k", operator="less_than_or_equal", limit=335, units="K"),
    dict(id="battery", metric="battery.minimum_soc", operator="greater_than_or_equal", limit=0.2, units="fraction"),
    dict(
        id="service", metric="compute.served_fraction", operator="greater_than_or_equal", limit=0.95, units="fraction"
    ),
]
MASS = dict(id="mass", metric="mass_kg", operator="less_than_or_equal", limit=250, units="kg")
ARTIFACTS = (
    "spacecraft_resources.json",
    "spacecraft_resource_records.json",
    "master_run_summary.json",
    "review/run.sqlite",
)
TARGET, CONFIDENCE = 0.99, 0.95
# Development budget using the measured 4.5 MiB baseline plus headroom.
BYTES_PER_TRIAL = 6 * 1024**2


def _read(path: Path) -> Record:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: Record) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")


def _design(root: Path, n: int, seed: int, workers: int, config_path: Path | None = None) -> tuple[Record, str]:
    if type(n) is not int or not 1 <= n <= 300 or type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("Development budget allows 1–300 trials and 1–4 workers.")
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative seed.")
    variant = computing.CONFIG if config_path is None else Path(config_path)
    scenario = yaml.safe_load(variant.read_text(encoding="utf-8"))
    metadata = scenario["metadata"]
    variations = compile_uncertainty(scenario, metadata["uncertainty"])
    scenario["analysis"] = dict(
        enabled=True,
        study_type="monte_carlo",
        execution=dict(parallel_enabled=workers > 1, parallel_workers=workers),
        monte_carlo=dict(iterations=n, base_seed=seed, variations=variations),
    )
    scenario["outputs"].update(output_dir=str(root / "runs"), monte_carlo=dict(save_ops_dashboard=False))
    text = yaml.safe_dump(scenario, sort_keys=False)
    source = dict(
        uncertainty_schema=UNCERTAINTY_INPUT_SCHEMA_VERSION,
        inputs=metadata["uncertainty"],
        variant_sha256=file_digest(variant),
        extractor_sha256=file_digest(Path(computing.__file__)),
        campaign_sha256=_semantic_sha256(text),
        workers=workers,
        estimated_storage_bytes=BYTES_PER_TRIAL * n,
        retention="full",
        scope="synthetic development study",
    )
    cfg = scenario_config_from_dict(scenario)
    plan = plan_campaign(
        cfg, question=QUESTION, requirements=REQUIREMENTS, source=source, target=TARGET, confidence=CONFIDENCE
    )
    return plan, text


def prepare(root: Path, *, n: int, seed: int, workers: int, config_path: Path | None = None) -> Record:
    root = root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if any(root.iterdir()):
        raise ValueError("Choose an empty output root.")
    plan, text = _design(root, n, seed, workers, config_path)
    (root / "campaign.yaml").write_text(text, encoding="utf-8")
    _write(root / "plan.json", plan)
    return plan


def _extract(root: Path, plan: Record) -> Record:
    return collect_campaign(plan, root / "runs", extract=computing.extract_metrics, artifacts=ARTIFACTS)


def run(root: Path, *, config_path: Path | None = None) -> Record:
    """Rebuild the trusted example and check its identity before invoking the standard CLI."""
    root = root.resolve()
    plan = _read(root / "plan.json")
    validate_plan(plan)
    design = plan["sampling"]
    expected, text = _design(
        root, len(plan["trials"]), design["base_seed"], plan["source"]["study"]["workers"], config_path
    )
    campaign = root / "campaign.yaml"
    if expected["plan_sha256"] != plan["plan_sha256"] or campaign.read_text(encoding="utf-8") != text:
        raise ValueError("Source, plan or campaign changed. Prepare a new study.")
    command = [sys.executable, str(ROOT / "run_simulation.py"), "--config", str(campaign)]
    subprocess.run([*command, "--safe-validate"], cwd=ROOT, check=True)
    subprocess.run([*command, "--validate-only"], cwd=ROOT, check=True)
    subprocess.run(command, cwd=ROOT, check=True)
    result = _extract(root, plan)
    _save(root, result)
    return result


def reassess(run_dir: Path, destination: Path) -> Record:
    """Retrospective, deterministic margin check on an original computing run."""
    destination.mkdir(parents=True, exist_ok=True)
    config = _read(run_dir / "effective_config.json")
    trial = dict(
        iteration=0,
        seed=config.get("metadata", {}).get("seed"),
        sampled_parameters={},
        config_hash=_semantic_sha256(config),
    )
    plan = make_plan(
        question="Which limits hold for this retained run, including the separate 250 kg cap?",
        requirements=[*REQUIREMENTS, MASS],
        trials=[trial],
        source={"scenario": config["scenario_name"], "effective_sha256": trial["config_hash"]},
    )
    evidence = computing.extract_metrics(run_dir)
    evidence["artifact_sha256"] = {
        name: file_digest(run_dir / name) for name in ARTIFACTS if (run_dir / name).is_file()
    }
    packet = assess(plan, [record_case(plan, 0, config_hash=trial["config_hash"], evidence=evidence)])
    _write(destination / "plan.json", plan)
    _save(destination, packet)
    return packet


def verify(root: Path, *, config_path: Path | None = None) -> Record:
    """Recompute the assessment, then check the original per-trial simulation evidence."""
    plan = _read(root / "plan.json")
    validate_plan(plan)
    result = verify_assessment(_read(root / "assessment.json"), expected_plan_sha256=plan["plan_sha256"])
    if plan["sampling"]["method"] != "retained":
        study = plan["source"]["study"]
        if config_path is not None and file_digest(config_path) != study["variant_sha256"]:
            raise ValueError("Confirmation design changed.")
        if _semantic_sha256((root / "campaign.yaml").read_text(encoding="utf-8")) != study["campaign_sha256"]:
            raise ValueError("Campaign configuration changed.")
        if _extract(root, plan)["assessment_sha256"] != result["assessment_sha256"]:
            raise ValueError("Retained campaign evidence changed.")
    if (root / "assessment.md").read_text(encoding="utf-8") != render(result):
        raise ValueError("Report differs from assessment.")
    return result


def render(packet: Record) -> str:
    plan, counts = packet["plan"], packet["counts"]
    lines = [
        "# Orbital computing assessment",
        "",
        plan["question"],
        "",
        f"**{packet['decision'].replace('_', ' ').capitalize()}**",
        "",
        f"Planned {counts['planned']}, passed jointly {counts['passed']}, failed {counts['failed']}.",
        f"{counts['unknown']} unknown, {counts['errored']} errors and {counts['unattempted']} unattempted.",
        "",
    ]
    if packet["lower_bound"] is not None:
        lines += [
            f"The one-sided {plan['confidence']:.0%} exact lower bound is "
            f"{packet['lower_bound']:.6%} against a {plan['target']:.0%} target.",
            "",
        ]
    else:
        lines += ["No statistical demonstration is available from this evidence.", ""]
    lines += ["| Requirement | Worst observed margin | Trial | Violations |", "|---|---:|---:|---:|"]
    for req in plan["requirements"]:
        name = req["requirement_id"]
        observed = [
            (row["margin"], f["iteration"])
            for f in packet["findings"]
            for row in f["results"]
            if row["requirement_id"] == name and "margin" in row
        ]
        margin, trial = min(observed) if observed else (None, "—")
        display = f"{margin:.8g} {req['units']}" if margin is not None else "Unavailable"
        lines.append(f"| {name} | {display} | {trial} | {packet['violations'].get(name, 0)} |")
    if plan["sampling"]["method"] != "retained":
        lines += ["", "Each trial samples the following synthetic inputs independently.", ""]
        for v in plan["sampling"]["variations"]:
            lines.append(f"- {v['parameter_path']} uniformly from {v['low']} to {v['high']}")
    lines += [
        "",
        "Service measures energy delivered during the burst relative to the original request. "
        "Temperature and charge cover the full 750 s run. Failures can overlap.",
        "",
        "Sampling uncertainty is conditional on this model and assumed population. "
        "This development study establishes neither physical validation nor flight reliability.",
        "",
        f"Assessment SHA-256 `{packet['assessment_sha256']}`",
        "",
    ]
    return "\n".join(lines)


def _save(root: Path, packet: Record) -> None:
    _write(root / "assessment.json", packet)
    (root / "assessment.md").write_text(render(packet), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for command in ("plan", "run", "verify", "retained"):
        p = sub.add_parser(command)
        p.add_argument("root", type=Path)
        if command == "plan":
            p.add_argument("--trials", type=int, default=minimum_trials(TARGET, CONFIDENCE))
            p.add_argument("--seed", type=int, default=150003)
            p.add_argument("--workers", type=int, default=2)
        if command == "retained":
            p.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        plan = prepare(args.root, n=args.trials, seed=args.seed, workers=args.workers)
        print(
            json.dumps(
                dict(
                    plan_sha256=plan["plan_sha256"],
                    trials=len(plan["trials"]),
                    minimum_all_success_trials=plan["source"]["minimum_all_success_trials"],
                    estimated_storage_bytes=plan["source"]["study"]["estimated_storage_bytes"],
                )
            )
        )
    elif args.action == "retained":
        print(render(reassess(args.run_dir, args.root)))
    else:
        print(render(run(args.root) if args.action == "run" else verify(args.root)))


if __name__ == "__main__":
    main()
