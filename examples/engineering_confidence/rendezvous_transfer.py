"""Matched initial conditions across four RIC hold hardware/sensing options."""

import json
import math
import subprocess
import sys
from pathlib import Path

import yaml

from sim.analysis.study_lifecycle import _semantic_sha256
from sim.config import scenario_config_from_dict
from sim.execution.confidence_campaign import collect_prepared
from sim.execution.monte_carlo_preparation import prepare_monte_carlo_runs
from sim.execution.validation import raise_for_monte_carlo_preflight_errors, validate_prepared_monte_carlo_runs
from sim.review import ReviewWorkspace

from .transfer_contracts import ceiling, declaration, evidence, history

# Keep this confidence example on the redistributable public fixture. The
# earlier pro-prefixed campaign was a development input and is intentionally
# outside the public workflow.
BASE = Path("examples/configs/public_rendezvous_closed_loop.yaml")
LAG = "translation_response_time_constant_s"


def scenario(root):
    data = yaml.safe_load(BASE.read_text())
    # The public closed-loop fixture is a 300 s demonstration. Extend the
    # same deterministic case to the study's declared 900 s handoff window.
    data["simulator"]["duration_s"] = 900.0
    data["analysis"] = {
        "enabled": True,
        "study_type": "monte_carlo",
        "execution": {"parallel_enabled": False, "parallel_workers": 1},
        "monte_carlo": {
            "iterations": 2,
            "base_seed": 2501,
            "variations": [
                {
                    "parameter_path": "objects.chaser.initial_state.relative_to_target_ric.state[1]",
                    "mode": "normal",
                    "mean": -3.0,
                    "std": 0.25,
                },
                {
                    "parameter_path": "objects.chaser.initial_state.relative_to_target_ric.state[4]",
                    "mode": "normal",
                    "mean": 0.0002,
                    "std": 5.0e-05,
                },
            ],
        },
    }
    chaser = data["objects"]["chaser"]
    chaser["knowledge"]["refresh_rate_s"] = 5.0
    data["simulator"]["dynamics"]["attitude"]["enabled"] = False
    chaser["flight_software"]["params"][LAG] = 0.0
    sensor = chaser["knowledge"]["sensor_error"]
    sensor["seed"] = 2501
    options = []
    for label, noise, lag in (
        ("initial", False, 0.0),
        ("sensing", True, 0.0),
        ("actuation", False, 60.0),
        ("combined", True, 60.0),
    ):
        values = {"objects.chaser.flight_software.params." + LAG: lag}
        for key in ("pos_sigma_km", "vel_sigma_km_s"):
            for i, v in enumerate(sensor[key]):
                values[f"objects.chaser.knowledge.sensor_error.{key}[{i}]"] = v if noise else 0.0
        options.append(dict(label=label, values=values))
    data["analysis"]["execution"]["parallel_enabled"] = False
    mc = data["analysis"]["monte_carlo"]
    del mc["iterations"]
    mc.update(
        comparison=dict(bundle="errors", runs_per_option=2, paired=True), bundles=[dict(name="errors", options=options)]
    )
    data["outputs"].update(output_dir=str(root / "campaign"), review=dict(enabled=True, detail="full", strict=True))
    data["outputs"].setdefault("monte_carlo", {})
    data["outputs"]["monte_carlo"].update(
        save_histograms=False, save_ops_dashboard=False, save_iteration_summaries=True
    )
    return data


def execute(root):
    path = root / "campaign.yaml"
    path.write_text(yaml.safe_dump(scenario(root), sort_keys=False))
    # The confidence study is a retained public-workflow fixture, so the
    # subprocess must execute the same checkout that supplied this adapter.
    # Relying on the caller's cwd can launch a different checkout's
    # ``run_simulation.py``; its implementation digest then differs from the
    # frozen trial identity and every retained checkpoint is correctly rejected
    # as stale.  Resolve the launcher from this module while keeping the
    # existing strict checkpoint hash checks intact.
    launcher = Path(__file__).resolve().parents[2] / "run_simulation.py"
    for flags in (["--safe-validate"], ["--validate-only"], []):
        subprocess.run(
            [sys.executable, str(launcher), "--config", str(path), *flags],
            cwd=launcher.parent,
            check=True,
        )


def requirements():
    return [ceiling("range_km", "km", 3.0), ceiling("speed_m_s", "m/s", 3.0)]


def prepare(root, source, spec):
    data = scenario(root)
    cfg = scenario_config_from_dict(data)
    prepared = prepare_monte_carlo_runs(cfg=cfg, root=cfg.to_dict(), outdir=root / "campaign")
    report, configs = validate_prepared_monte_carlo_runs(prepared=prepared, strict_plugins=True, import_plugins=False)
    raise_for_monte_carlo_preflight_errors(report)
    options = {o["label"]: o["values"] for o in data["analysis"]["monte_carlo"]["bundles"][0]["options"]}
    source.update(scenario=data, effective_sha256=[_semantic_sha256(c.to_dict()) for c in configs], labels=[])
    trials = []
    arms = {}
    for row in prepared:
        pair = row["comparison"]
        arm = pair["option"]
        arms.setdefault(arm, {})[pair["replicate"]] = row["iteration"]
        source["labels"].append(f"{arm}-{pair['replicate']}")
        trials.append({k: row[k] for k in ("iteration", "config_hash", "seed", "sampled_parameters")})
        digest = row["config_hash"]
        spec["by_config"][digest] = {
            "hold": declaration(
                digest,
                "fsw.rpo_reference",
                "chaser",
                "ric_hold",
                ["range_km", "speed_m_s"],
                {"range": ("output", "km", "RIC", [0, 10000]), "measured": ("input", "m", "relative sensor", [0, 1e7])},
                "Common noise stream and sampled initial RIC state. Within configured sensor range.",
                end=900,
                gap=5,
            )
        }
    checks = []
    for arm in ("sensing", "actuation", "combined"):
        pairs = [dict(key=str(k), candidate=arms[arm][k], reference=v) for k, v in arms["initial"].items()]
        checks.append(
            dict(
                id=arm,
                kind="comparative",
                requirement="range_km",
                pairs=pairs,
                aggregation="mean",
                options=dict(candidate=options[arm], reference=options["initial"]),
                difference=dict(operator="less_than_or_equal", limit=0.0),
            )
        )
    return trials, checks


RELATIVE = "SELECT * FROM relative_state WHERE deputy_id='chaser' AND chief_id='target' ORDER BY time_s"
STATES = "SELECT * FROM object_state WHERE object_id IN ('target','chaser') AND time_s=900 ORDER BY object_id"
MEASUREMENTS = """SELECT source_time_ns, detail_json FROM fsw_input_events
 WHERE packet_source_id='chaser/relative/target' AND kind='InputKind.MEASUREMENT' ORDER BY source_time_ns"""
ACTUATION = """SELECT interval_start_ns, interval_end_ns, requested_force_x_n, requested_force_y_n, requested_force_z_n,
 realized_force_x_n, realized_force_y_n, realized_force_z_n FROM actuator_realization
 WHERE object_id='chaser' AND actuator_id='translation' ORDER BY interval_start_ns"""


def extract(path, model):
    with ReviewWorkspace.open(path) as ws:
        relative, states, measurements, forces = [
            ws.query(query, max_rows=1000).rows for query in (RELATIVE, STATES, MEASUREMENTS, ACTUATION)
        ]
    times = list(range(0, 901, 5))
    if (
        [r["time_s"] for r in relative] != times
        or [r["source_time_ns"] for r in measurements] != [t * 10**9 for t in times]
        or [r["object_id"] for r in states] != ["chaser", "target"]
        or any(r["sample_index"] != relative[-1]["sample_index"] for r in states)
    ):
        raise ValueError("Missing, duplicate or unsynchronized state or measurement")
    if len(forces) != 900 or any(
        (r["interval_start_ns"], r["interval_end_ns"]) != (i * 10**9, (i + 1) * 10**9) for i, r in enumerate(forces)
    ):
        raise ValueError("Incomplete actuator history")
    measurements = [json.loads(r["detail_json"])["payload"]["payload"] for r in measurements]
    rows = [
        dict(time_s=r["time_s"], range=r["range_km"], measured=m["range_m"])
        for r, m in zip(relative, measurements, strict=True)
    ]
    last = relative[-1]
    speed = 1000 * math.hypot(*(last["v_" + axis + "_km_s"] for axis in ("radial", "intrack", "crosstrack")))
    values = dict(range_km=last["range_km"], speed_m_s=speed)

    def trace(kind):
        return [[row[kind + "_force_" + axis + "_n"] for axis in "xyz"] for row in forces]

    return evidence(requirements(), values, {"hold": history(model, rows)}) | dict(
        terminal_states=states,
        relative=last,
        measurements=measurements,
        requested=trace("requested"),
        applied=trace("realized"),
    )


def collect(root, plan):
    if yaml.safe_load((root / "campaign.yaml").read_text()) != plan["source"]["scenario"]:
        raise ValueError("Changed campaign")

    def read(path):
        trial = plan["trials"][int(path.name.removeprefix("mc_run_"))]
        model = plan["applicability"]["by_config"][trial["config_hash"]]["hold"]
        return extract(path, model)

    return collect_prepared(plan, root / "campaign", extract=read, artifacts=("review/run.sqlite",))
