"""A small physical computing energy-budget demonstration.

The model is an explicit battery-energy ledger.  It is intentionally separate
from the OEL solver so the uncertainty attribution can be checked against a
known equation.  It demonstrates how initial energy, capacity, solar power,
load demand, a thermal-model derating and numerical energy residual remain
visible as separate factors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from examples.coupled_engineering.orbital_computing import CONFIG as COUPLED_CONFIG
from sim import SimulationConfig, SimulationWorkspace
from sim.analysis.confidence_budget import budget_cases, evaluate_budget, make_budget_plan
from sim.analysis.study_lifecycle import _semantic_sha256

ROOT = Path(__file__).resolve().parent


def make_computing_budget() -> dict:
    return make_budget_plan(
        "Which declared uncertainty most changes the spacecraft compute battery margin?",
        [
            {
                "id": "initial_soc",
                "kind": "aleatory",
                "units": "fraction",
                "source": "initial charge assumption",
                "levels": [0.85, 0.9, 0.95],
                "nominal": 0.9,
            },
            {
                "id": "capacity_wh",
                "kind": "design",
                "units": "Wh",
                "source": "battery sizing",
                "levels": [12000.0, 14000.0],
                "nominal": 12000.0,
            },
            {
                "id": "solar_power_w",
                "kind": "design",
                "units": "W",
                "source": "array sizing",
                "levels": [80000.0, 100000.0],
                "nominal": 80000.0,
            },
            {
                "id": "load_power_w",
                "kind": "aleatory",
                "units": "W",
                "source": "requested compute load",
                "levels": [90000.0, 100000.0, 110000.0],
                "nominal": 100000.0,
            },
            {
                "id": "thermal_derating",
                "kind": "model",
                "units": "fraction",
                "source": "thermal protection model",
                "levels": [0.95, 1.0],
                "nominal": 1.0,
            },
            {
                "id": "integration_residual_wh",
                "kind": "numerical",
                "units": "Wh",
                "source": "ledger resolution audit",
                "levels": [-1.0, 0.0, 1.0],
                "nominal": 0.0,
            },
        ],
        [{"id": "battery_margin_wh", "units": "Wh", "threshold": 0.0, "operator": "greater_than_or_equal"}],
        baseline={
            "initial_soc": 0.9,
            "capacity_wh": 12000.0,
            "solar_power_w": 80000.0,
            "load_power_w": 100000.0,
            "thermal_derating": 1.0,
            "integration_residual_wh": 0.0,
        },
        resource_budget={"max_cases": 256},
    )


def battery_margin(values: dict[str, float], *, duration_s: float = 600.0, reserve_wh: float = 2400.0) -> float:
    """Return stored energy after the burst minus the declared reserve."""

    hours = duration_s / 3600.0
    return (
        values["initial_soc"] * values["capacity_wh"]
        + values["solar_power_w"] * values["thermal_derating"] * hours
        - values["load_power_w"] * hours
        + values["integration_residual_wh"]
        - reserve_wh
    )


def make_observations(plan: dict) -> list[dict]:
    return [
        {
            "case_id": case["case_id"],
            "inputs": case["inputs"],
            "outputs": {"battery_margin_wh": battery_margin(case["inputs"])},
        }
        for case in budget_cases(plan)
    ]


def make_coupled_budget() -> dict:
    """Declare the small real OEL resource-owner pilot.

    The design keeps the coupled orbital-computing model fixed while varying
    initial energy, battery capacity and the thermal integration step.  The
    last factor is classified as numerical, so its spread is reported apart
    from physical inputs.
    """

    return make_budget_plan(
        "Which declared input changes the coupled OEL compute battery margin?",
        [
            {
                "id": "initial_soc",
                "kind": "aleatory",
                "units": "fraction",
                "source": "coupled scenario initial charge",
                "levels": [0.85, 1.0],
                "nominal": 1.0,
            },
            {
                "id": "battery_capacity_wh",
                "kind": "design",
                "units": "Wh",
                "source": "coupled scenario battery sizing",
                "levels": [800.0, 1000.0],
                "nominal": 1000.0,
            },
            {
                "id": "thermal_max_step_s",
                "kind": "numerical",
                "units": "s",
                "source": "coupled thermal integration resolution",
                "levels": [1.0, 2.0],
                "nominal": 1.0,
                "convergence_tolerance": 1.0,
            },
        ],
        [{"id": "battery_margin_wh", "units": "Wh", "threshold": 0.0, "operator": "greater_than_or_equal"}],
        baseline={"initial_soc": 1.0, "battery_capacity_wh": 1000.0, "thermal_max_step_s": 1.0},
        resource_budget={"max_cases": 8, "execution_owner": "examples.coupled_engineering.orbital_computing"},
    )


def make_coupled_observations(plan: dict, root: Path) -> list[dict]:
    """Run the checked-in coupled resource owner once for each frozen case."""

    workspace = SimulationWorkspace(allow_external_config_paths=True)
    base = SimulationConfig.from_yaml(COUPLED_CONFIG, allow_external_config_paths=True)
    observations = []
    source_sha256 = hashlib.sha256(COUPLED_CONFIG.read_bytes()).hexdigest()
    for case in budget_cases(plan):
        values = case["inputs"]
        config = base.with_value("objects.spacecraft.specs.power.initial_soc", values["initial_soc"])
        config = config.with_value("objects.spacecraft.specs.power.battery_capacity_wh", values["battery_capacity_wh"])
        config = config.with_value("objects.spacecraft.specs.thermal.max_step_s", values["thermal_max_step_s"])
        config = config.with_output_dir(root / "runs" / case["case_id"])
        validation = workspace.validate(config)
        if not validation["ok"]:
            raise ValueError(f"coupled budget case failed validation: {validation['errors']}")
        result = workspace.run(config)
        rows = list(result.payload.get("spacecraft_resources", {}).get("spacecraft", []))
        if not rows or rows[-1].get("battery_energy_wh") is None:
            raise ValueError(f"coupled budget case {case['case_id']} has no battery history")
        effective = config.to_dict()
        duration_s = float(effective["simulator"]["duration_s"])
        dt_s = float(effective["simulator"]["dt_s"])
        times = [float(row["time_s"]) for row in rows]
        if len(rows) != math.ceil(duration_s / dt_s) + 1 or not times or times[0] != 0.0 or times[-1] < duration_s:
            raise ValueError(f"coupled budget case {case['case_id']} does not cover the full battery window")
        capacity_wh = float(effective["objects"]["spacecraft"]["specs"]["power"]["battery_capacity_wh"])
        reserve_wh = 0.2 * capacity_wh
        minimum_energy_wh = min(float(row["battery_energy_wh"]) for row in rows)
        relative_output = Path(result.output_dir).relative_to(root)
        config_sha256 = str(result.summary["config_sha256"])
        observations.append(
            {
                "case_id": case["case_id"],
                "inputs": case["inputs"],
                "outputs": {"battery_margin_wh": minimum_energy_wh - reserve_wh},
                "evidence": {
                    "owner": "sim.SimulationWorkspace",
                    "source": "examples/coupled_engineering/orbital_computing.yaml",
                    "source_sha256": source_sha256,
                    "run_relpath": str(relative_output),
                    "config_sha256": config_sha256,
                    "samples": len(rows),
                    "window_start_s": times[0],
                    "window_end_s": times[-1],
                    "capacity_wh": capacity_wh,
                    "reserve_fraction": 0.2,
                    "minimum_energy_wh": minimum_energy_wh,
                },
            }
        )
    return observations


def _verify_coupled_observations(root: Path, plan: dict, observations: list[dict]) -> None:
    """Reopen owner artifacts and verify inputs, full-window coverage and metric."""

    source_sha256 = hashlib.sha256(COUPLED_CONFIG.read_bytes()).hexdigest()
    if plan.get("resource_budget", {}).get("execution_owner") != "examples.coupled_engineering.orbital_computing":
        return
    for observation in observations:
        evidence = observation.get("evidence")
        if not isinstance(evidence, dict) or evidence.get("owner") != "sim.SimulationWorkspace":
            raise ValueError(f"missing coupled owner evidence for {observation['case_id']}")
        if evidence.get("source_sha256") != source_sha256:
            raise ValueError("coupled owner input source changed")
        run_dir = root / str(evidence.get("run_relpath", ""))
        config_path = run_dir / "effective_config.json"
        summary_path = run_dir / "master_run_summary.json"
        resources_path = run_dir / "spacecraft_resources.json"
        if not config_path.is_file() or not summary_path.is_file() or not resources_path.is_file():
            raise ValueError(f"missing coupled owner artifacts for {observation['case_id']}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if _semantic_sha256(config) != evidence.get("config_sha256") or summary.get("config_sha256") != evidence.get(
            "config_sha256"
        ):
            raise ValueError(f"coupled owner config identity changed for {observation['case_id']}")
        values = observation["inputs"]
        actual = config["objects"]["spacecraft"]["specs"]
        if (
            actual["power"]["initial_soc"] != values["initial_soc"]
            or actual["power"]["battery_capacity_wh"] != values["battery_capacity_wh"]
            or actual["thermal"]["max_step_s"] != values["thermal_max_step_s"]
        ):
            raise ValueError(f"coupled owner inputs changed for {observation['case_id']}")
        duration_s = float(config["simulator"]["duration_s"])
        dt_s = float(config["simulator"]["dt_s"])
        rows = json.loads(resources_path.read_text(encoding="utf-8"))["objects"]["spacecraft"]
        times = [float(row["time_s"]) for row in rows]
        if len(rows) != math.ceil(duration_s / dt_s) + 1 or times[0] != 0.0 or times[-1] < duration_s:
            raise ValueError(f"battery window is incomplete for {observation['case_id']}")
        capacity_wh = float(actual["power"]["battery_capacity_wh"])
        minimum_energy_wh = min(float(row["battery_energy_wh"]) for row in rows)
        expected_margin = minimum_energy_wh - 0.2 * capacity_wh
        if not math.isclose(expected_margin, observation["outputs"]["battery_margin_wh"], rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"battery margin was not recomputed from the full owner window for {observation['case_id']}"
            )


def make_followup_plan(levels: list[float]) -> dict:
    return make_budget_plan(
        "Can a paired initial-charge experiment narrow the coupled battery-margin ambiguity?",
        [
            {
                "id": "initial_soc",
                "kind": "aleatory",
                "units": "fraction",
                "source": "paired charge experiment",
                "levels": levels,
                "nominal": 0.25,
            },
            {
                "id": "battery_capacity_wh",
                "kind": "design",
                "units": "Wh",
                "source": "fixed low-capacity stress case",
                "levels": [800.0],
                "nominal": 800.0,
            },
            {
                "id": "thermal_max_step_s",
                "kind": "numerical",
                "units": "s",
                "source": "fixed coupled resolution",
                "levels": [1.0],
                "nominal": 1.0,
            },
        ],
        [{"id": "battery_margin_wh", "units": "Wh", "threshold": 0.0, "operator": "greater_than_or_equal"}],
        baseline={"initial_soc": 0.25, "battery_capacity_wh": 800.0, "thermal_max_step_s": 1.0},
        resource_budget={"max_cases": len(levels), "execution_owner": "examples.coupled_engineering.orbital_computing"},
    )


def _followup_summary(coarse: dict, narrow: dict, *, ambiguity_band_wh: float = 40.0) -> dict:
    def margins(report: dict) -> list[float]:
        return [float(item["outputs"]["battery_margin_wh"]) for item in report["observations"]]

    coarse_values = margins(coarse)
    narrow_values = margins(narrow)
    coarse_ambiguous = [value for value in coarse_values if abs(value) <= ambiguity_band_wh]
    narrow_ambiguous = [value for value in narrow_values if abs(value) <= ambiguity_band_wh]
    coarse_width = max(coarse_ambiguous) - min(coarse_ambiguous) if coarse_ambiguous else None
    narrow_width = max(narrow_ambiguous) - min(narrow_ambiguous) if narrow_ambiguous else None
    reduction = None if coarse_width in (None, 0) or narrow_width is None else 1.0 - narrow_width / coarse_width
    return {
        "schema_version": "oel.confidence.budget.followup.v1",
        "ambiguity_band_wh": ambiguity_band_wh,
        "coarse_ambiguous_count": len(coarse_ambiguous),
        "narrow_ambiguous_count": len(narrow_ambiguous),
        "coarse_ambiguous_width_wh": coarse_width,
        "narrow_ambiguous_width_wh": narrow_width,
        "ambiguity_width_reduction": reduction,
        "paired_common_inputs": [0.25],
        "interpretation": "paired narrowing changes the tested margin interval; it does not establish reliability",
    }


def run_followup(root: Path) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    coarse_plan = make_followup_plan([0.2, 0.25, 0.3])
    narrow_plan = make_followup_plan([0.24, 0.25, 0.26])
    coarse_root = root / "coarse"
    narrow_root = root / "narrow"
    coarse_root.mkdir()
    narrow_root.mkdir()
    coarse_obs = make_coupled_observations(coarse_plan, coarse_root)
    narrow_obs = make_coupled_observations(narrow_plan, narrow_root)
    coarse_report = evaluate_budget(coarse_plan, coarse_obs)
    narrow_report = evaluate_budget(narrow_plan, narrow_obs)
    for name, plan, obs, report in (
        ("coarse", coarse_plan, coarse_obs, coarse_report),
        ("narrow", narrow_plan, narrow_obs, narrow_report),
    ):
        target = root / name
        (target / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (target / "observations.json").write_text(json.dumps(obs, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (target / "budget.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = _followup_summary({"observations": coarse_obs}, {"observations": narrow_obs})
    (root / "followup.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def run(root: Path, *, coupled: bool = True) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    plan = make_coupled_budget() if coupled else make_computing_budget()
    observations = make_coupled_observations(plan, root) if coupled else make_observations(plan)
    report = evaluate_budget(plan, observations)
    (root / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (root / "observations.json").write_text(
        json.dumps(observations, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (root / "budget.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def verify(root: Path) -> dict:
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    observations = json.loads((root / "observations.json").read_text(encoding="utf-8"))
    _verify_coupled_observations(root, plan, observations)
    report = evaluate_budget(plan, observations)
    saved = json.loads((root / "budget.json").read_text(encoding="utf-8"))
    if saved != report:
        raise ValueError("budget report differs from retained evidence")
    return report


def verify_followup(root: Path) -> dict:
    coarse_plan = json.loads((root / "coarse" / "plan.json").read_text(encoding="utf-8"))
    coarse_obs = json.loads((root / "coarse" / "observations.json").read_text(encoding="utf-8"))
    narrow_plan = json.loads((root / "narrow" / "plan.json").read_text(encoding="utf-8"))
    narrow_obs = json.loads((root / "narrow" / "observations.json").read_text(encoding="utf-8"))
    _verify_coupled_observations(root / "coarse", coarse_plan, coarse_obs)
    _verify_coupled_observations(root / "narrow", narrow_plan, narrow_obs)
    coarse_report = evaluate_budget(coarse_plan, coarse_obs)
    narrow_report = evaluate_budget(narrow_plan, narrow_obs)
    expected = _followup_summary({"observations": coarse_obs}, {"observations": narrow_obs})
    saved = json.loads((root / "followup.json").read_text(encoding="utf-8"))
    if saved != expected:
        raise ValueError("follow-up report differs from retained owner evidence")
    return {"summary": saved, "coarse": coarse_report, "narrow": narrow_report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--control", action="store_true", help="use the explicit energy-ledger control instead of the coupled owner"
    )
    parser.add_argument(
        "--follow-up", action="store_true", help="run or verify the paired ambiguity-narrowing experiment"
    )
    args = parser.parse_args()
    if args.follow_up:
        report = run_followup(args.root) if args.action == "run" else verify_followup(args.root)
        print(report)
        return
    report = run(args.root, coupled=not args.control) if args.action == "run" else verify(args.root)
    metric = report["outputs"]["battery_margin_wh"]
    print(f"cases={metric['case_count']} variance={metric['variance']:.6f} Wh^2")
    print("follow-ups", report["follow_ups"][:3])


if __name__ == "__main__":
    main()
