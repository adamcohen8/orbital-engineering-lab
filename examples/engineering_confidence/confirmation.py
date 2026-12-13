"""Exercise a fresh four-trial ledger for a frozen boundary candidate."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from examples.engineering_confidence import boundaries, computing, study
from sim import SimulationConfig
from sim.analysis.confidence import verify_assessment
from sim.analysis.confidence_audit import run_audit, verify_audit
from sim.analysis.confidence_uncertainty import compile_uncertainty
from sim.analysis.study_lifecycle import _semantic_sha256
from sim.config import scenario_config_from_dict
from sim.execution.confidence_campaign import plan_campaign
from sim.execution.parameter_paths import set_parameter_path_value


def _freeze(packet, audit, root):
    if audit["status"] != "stable_on_selected_cases":
        raise ValueError("Resolve discovery audit blockers before freezing a design.")
    selection = audit["selection"]
    (winner,) = [r for r in selection["selected"] if "winner" in selection["reasons"][r["case_id"]]]
    source = packet["plan"]["source"]
    raw = yaml.safe_load(computing.CONFIG.read_text())
    for path, value in winner["point"].items():
        set_parameter_path_value(raw, path, value)
    set_parameter_path_value(raw, boundaries.AREA.replace("[0]", "[1]"), winner["point"][boundaries.AREA])
    set_parameter_path_value(raw, boundaries.CONTROL, source["response"])
    config = SimulationConfig.from_dict(raw)
    if boundaries.scenario_identity(config) != winner["config_hash"]:
        raise ValueError("Frozen candidate differs from its discovery configuration.")
    variations = compile_uncertainty(raw, raw["metadata"]["uncertainty"])
    raw["analysis"] = dict(
        enabled=True,
        study_type="monte_carlo",
        execution=dict(parallel_enabled=False, parallel_workers=1),
        monte_carlo=dict(iterations=4, base_seed=41031, variations=variations),
    )
    raw["outputs"].update(output_dir=str(root / "runs"), monte_carlo=dict(save_ops_dashboard=False))
    text = yaml.safe_dump(raw, sort_keys=False)
    identity = dict(
        discovery_sha256=packet["result_sha256"],
        winner=winner["case_id"],
        campaign_sha256=_semantic_sha256(text),
        audit=dict(source["audit"], ranking=None),
    )
    plan = plan_campaign(
        scenario_config_from_dict(raw),
        question=study.QUESTION,
        requirements=study.REQUIREMENTS,
        target=study.TARGET,
        confidence=study.CONFIDENCE,
        source=identity,
    )
    study._write(root / "plan.json", plan)
    path = root / "campaign.yaml"
    path.write_text(text, encoding="utf-8")
    command = [sys.executable, str(study.ROOT / "run_simulation.py"), "--config", str(path)]
    subprocess.run([*command, "--validate-only"], cwd=study.ROOT, check=True)
    subprocess.run(command, cwd=study.ROOT, check=True)
    return plan


def confirm(discovery, name, root, *, verify=False):
    """The small demonstration cannot meet a 99% target at 95% confidence."""
    if name not in ("suspend", "monitor"):
        raise ValueError("Expected a computing policy.")
    packet, screen = boundaries.investigate(discovery, name, verify=True)
    root = Path(root).resolve()
    if verify:
        plan = study._read(root / "plan.json")
        source = plan["source"]["study"]
        if (
            source["discovery_sha256"] != packet["result_sha256"]
            or "winner" not in screen["selection"]["reasons"][source["winner"]]
            or source["campaign_sha256"] != _semantic_sha256((root / "campaign.yaml").read_text())
        ):
            raise ValueError("Campaign or selected design changed.")
    else:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError("Choose a fresh confirmation directory.")
        plan = _freeze(packet, screen, root)
    assessment = study._extract(root, plan)
    expected = plan["plan_sha256"]
    if verify:
        saved = verify_assessment(study._read(root / "assessment.json"), expected_plan_sha256=expected)
        if saved != assessment:
            raise ValueError("Trial artifacts changed.")
        result = verify_audit(assessment, study._read(root / "audit.json"), expected_plan_sha256=expected)
        boundaries.verify_refinements(root, result)
    else:
        study._write(root / "assessment.json", assessment)

        def build(plan, case):
            path = root / "runs" / f"mc_run_{case['iteration']:04d}" / "effective_config.json"
            return boundaries.thermal_runner(root, plan, case, SimulationConfig.from_dict(study._read(path)))

        result = run_audit(assessment, build, expected_plan_sha256=expected)
        study._write(root / "audit.json", result)
    return assessment, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("name", choices=("monitor", "suspend"))
    parser.add_argument("discovery", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    assessment, audit = confirm(args.discovery, args.name, args.directory, verify=args.action == "verify")
    print(
        json.dumps(
            dict(
                trials=assessment["counts"],
                decision=assessment["decision"],
                audit=audit["status"],
                audit_calls=audit["selection"]["calls"],
                additional_trials=audit["added_trials"],
            ),
            indent=2,
        )
    )
