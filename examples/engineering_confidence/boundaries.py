"""Bounded discovery, independent held-out points and separate numerical audits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from examples.engineering_confidence import computing, imaging, study
from sim import SimulationWorkspace
from sim.analysis.confidence_audit import audit_policy, run_audit, verify_audit
from sim.analysis.confidence_boundary import boundary_plan, explore
from sim.analysis.engineering_margins import evaluate_margin_matrix
from sim.analysis.study_lifecycle import _semantic_sha256
from sim.execution.confidence_campaign import file_digest
from sim.execution.confidence_designs import sensitivity_design
from sim.execution.confidence_refinement import bind_runner, build_solver_audit, scenario_identity, sensitivity_axes
from sim.execution.history_refinement import retain_history
from sim.execution.provenance import runtime_implementation_digest

SPEC = "objects.spacecraft.specs."
AREA = SPEC + "thermal.network.surfaces[0].area_m2"
LOAD = SPEC + "power.controlled_loads[0].load_schedule[0].load_w"
CONTROL = SPEC + "power.controlled_loads[0].thermal_control.response"
STEP = SPEC + "thermal.max_step_s"
DEADLINE = "delivery_deadline_s"
NAMES = ("monitor", "suspend", "imaging")


def _policy(name, requirements, parameter, steps, tolerances, near):
    metrics = [
        dict(name=r["id"], units=r["units"], absolute_tolerance=t)
        for r, t in zip(requirements, tolerances, strict=True)
    ]
    refinement = dict(
        study_id=name,
        parameter=parameter,
        direction="decreasing",
        levels=[dict(label=label, value=step) for label, step in zip(("coarse", "medium", "fine"), steps, strict=True)],
        metrics=metrics,
        decision_fields=[r["id"] for r in requirements],
        minimum_successive_pairs=2,
        resource_budget=dict(max_step_count=10000, max_storage_bytes=32 * 1024**2, max_memory_bytes=128 * 1024**2),
    )
    return audit_policy(
        refinement=refinement, max_cases=3, max_calls=9, random_cases=1, seed=271828, near=near, event_tolerance_s=0
    )


def _source(**fields):
    return dict(
        implementation=runtime_implementation_digest(),
        examples={
            p.name: file_digest(p) for p in map(Path, (__file__, computing.__file__, imaging.__file__, study.__file__))
        },
        **fields,
    )


def compute_plan(response):
    base = yaml.safe_load(computing.CONFIG.read_text())
    items = [
        dict(id="area", parameter_path=AREA, units="m^2", nominal=560, low=400, high=720),
        dict(id="power", parameter_path=LOAD, units="W", nominal=250000, low=210000, high=290000),
    ]
    design = sensitivity_design(
        base,
        [dict(i, distribution="bounds", source="synthetic design range") for i in items],
        method="two_parameter_grid",
    )
    axes = sensitivity_axes(base, design, dict(area=40, power=10000))
    policy = _policy(
        response,
        study.REQUIREMENTS,
        STEP,
        [1, 0.5, 0.25],
        [0.1, 0.0001, 0.0001],
        dict(thermal=0.5, battery=0.02, service=0.01),
    )
    policy["ranking"] = dict(axis=LOAD, sense="maximize", gap=10000)
    return boundary_plan(
        axes=axes,
        requirements=study.REQUIREMENTS,
        max_calls=54,
        max_depth=2,
        holdouts=[{AREA: 505, LOAD: 237500}, {AREA: 625, LOAD: 267500}],
        exploration_fraction=0.22,
        source=_source(response=response, design=design, second_face="same area", audit=policy),
    )


def _config(response, point):
    config = computing.load_variant_config().with_value(CONTROL, response)
    for key, value in point.items():
        config = config.with_value(key, value)
    return config.with_value(AREA.replace("[0]", "[1]"), point[AREA])


def _files(root):
    return {f: file_digest(root / f) for f in (*study.ARTIFACTS, "effective_config.json")}


def _project(record, requirements, evidence, events):
    findings = evaluate_margin_matrix(requirements, evidence)["results"]
    record["metrics"] = {r["requirement_id"]: dict(value=r["margin"], units=r["units"]) for r in findings}
    record["decision"] = {r["requirement_id"]: r["status"] for r in findings}
    record["events"] = events


def _compute(root, plan):
    response = plan["source"]["response"]
    workspace = SimulationWorkspace()

    def evaluate(point):
        config = _config(response, point)
        identity = scenario_identity(config)
        folder = root / "points" / identity
        config = config.with_output_dir(folder)
        report = workspace.validate(config)
        if not report["ok"]:
            raise ValueError(report["errors"])
        result = workspace.run(config)
        metrics = computing.extract_metrics(folder)
        trips = result.payload["spacecraft_resources"]["spacecraft"][-1]["resource_control.compute_payload.trip_count"]
        return dict(
            status="completed",
            evidence=metrics,
            regime=f"{response}:trips={trips}",
            config_hash=identity,
            files=_files(folder),
        )

    def build(plan, case):
        return thermal_runner(root, plan, case, _config(response, case["point"]))

    return evaluate, build


def thermal_runner(root, plan, case, config):
    folder = root / "refined" / case["case_id"]

    def project(request, record):
        run_dir = folder / request["label"]
        metrics = computing.extract_metrics(run_dir)
        data = json.loads((run_dir / "spacecraft_resource_records.json").read_text())["records"]
        rows = [r for r in data["resource_loads"] if r["load_id"] == "compute_payload"]
        events = list(record["events"])
        last = None
        for row in rows:
            if row["status"] != last:
                events.append(dict(id="service:" + row["status"], time_s=row["interval_start_s"]))
                last = row["status"]
        _project(record, study.REQUIREMENTS, metrics, events)
        record["effective_resolution"]["effective_step_s"] = max(r["time_s"] - r["interval_start_s"] for r in rows)
        record["metadata"]["files"] = _files(run_dir)

    return build_solver_audit(plan, case, config, output_root=folder, project=project)


def _verify_files(root, packet, audit):
    for row in packet["cases"] + packet["holdouts"]:
        raw = row["observation"]
        if raw["status"] == "completed":
            directory = root / "points" / raw["config_hash"]
            if _files(directory) != raw["files"] or computing.extract_metrics(directory) != raw["evidence"]:
                raise ValueError("Point artifacts changed.")
    verify_refinements(root, audit)


def verify_refinements(root, audit):
    for key, result in audit["results"].items():
        for record in result["evidence"]["records"]:
            if (
                record["status"] == "completed"
                and _files(root / "refined" / key / record["label"]) != record["metadata"]["files"]
            ):
                raise ValueError("Refinement artifacts changed.")


def _imaging_plan(root):
    from examples.coupled_engineering import earth_observation as eo

    schedule = eo.verify_mission_scheduling_artifacts(root / "sources" / "evidence" / "schedule")
    policy = _policy(
        "imaging", imaging.REQUIREMENTS, "retained_history_spacing_s", [120, 60, 30], [1e-6, 1e-6], dict(deliver=1)
    )
    source = _source(
        schedule=schedule["schedule_semantic_sha256"],
        specs=eo._case_specs(eo._resource_specs(), "deadline_limited"),
        problem=eo._read_json(eo.ROOT / "examples/spacecraft_power/public_schedule_power_problem.json"),
        audit=policy,
    )
    return boundary_plan(
        axes=[dict(parameter_path=DEADLINE, units="s", values=[90, 100], width=0.125)],
        requirements=imaging.REQUIREMENTS,
        max_calls=16,
        max_depth=8,
        holdouts=[{DEADLINE: 94.99}, {DEADLINE: 95.01}],
        source=source,
    )


def _imaging(root, plan):
    from examples.coupled_engineering import earth_observation as eo

    source = plan["source"]
    schedule = eo._case_schedule(
        eo.verify_mission_scheduling_artifacts(root / "sources" / "evidence" / "schedule"), "deadline_limited"
    )
    history = eo._orbit_history(eo.SpacecraftPowerProblem.from_mapping(source["problem"]))

    def identity(point):
        return _semantic_sha256([source, point])

    def compute(point, retained):
        result = eo.assess_scheduled_resources(
            schedule=schedule,
            history=retained,
            resource_specs=source["specs"],
            activity_power_w={"observation": 180.0, "downlink": 120.0},
            asset_id="SAT-A",
            attitude_mode="identity",
            delivery_deadlines_s={
                a["opportunity_id"]: point[DEADLINE]
                for a in schedule["activities"]
                if a["asset_id"] == "SAT-A" and a["kind"] == "observation"
            },
        )
        return imaging.extract(result.to_mapping())

    def evaluate(point):
        evidence = compute(point, history)
        return dict(status="completed", config_hash=identity(point), evidence=evidence, regime=evidence["outcome"])

    def build(plan, case):
        point = case["point"]

        def run(request):
            retained = retain_history(history, request["value"])
            evidence = compute(point, retained)
            events = [
                dict(id=a["activity_id"], kind=a["disposition"], time_s=a["end_s"]) for a in evidence["activities"]
            ]
            record = dict(
                status="completed",
                metadata=dict(
                    solver_owner="sim.analysis.scheduled_resources",
                    physical_base_sha256=identity(point),
                    result_sha256=evidence["result_sha256"],
                ),
                effective_resolution=max(b - a for a, b in zip(retained.times_s, retained.times_s[1:])),
            )
            _project(record, imaging.REQUIREMENTS, evidence, events)
            return record

        return bind_runner(plan, case, run, config_hash=identity(point))

    return evaluate, build


def _save(path, value):
    with path.open("x") as out:
        json.dump(value, out, allow_nan=False, sort_keys=True, indent=2)


def investigate(root, name, *, verify=False):
    if name not in NAMES:
        raise ValueError("Unknown boundary study.")
    root = Path(root).resolve()
    if not verify:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError("Choose a fresh study directory.")
        if name == "imaging":
            from examples.coupled_engineering.earth_observation import generate_source_chain

            generate_source_chain(root / "sources")
    plan = _imaging_plan(root) if name == "imaging" else compute_plan(name)
    expected = plan["plan_sha256"]
    if verify:
        if json.loads((root / "plan.json").read_text()) != plan:
            raise ValueError("Study plan changed.")
        packet = json.loads((root / "boundary.json").read_text())
        audit = json.loads((root / "audit.json").read_text())
        verify_audit(packet, audit, expected_plan_sha256=expected)
        if name != "imaging":
            _verify_files(root, packet, audit)
    else:
        _save(root / "plan.json", plan)
        evaluate, build = (_imaging if name == "imaging" else _compute)(root, plan)
        packet = explore(plan, evaluate)
        _save(root / "boundary.json", packet)
        audit = run_audit(packet, build, expected_plan_sha256=expected)
        _save(root / "audit.json", audit)
    return packet, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    packet, audit = investigate(args.directory, args.name, verify=args.action == "verify")
    print(
        json.dumps(
            dict(
                coverage=packet["coverage"],
                holdouts=[h["status"] for h in packet["holdouts"]],
                audit=audit["status"],
                blocked=audit["blocked"],
                additional_trials=audit["added_trials"],
            ),
            indent=2,
        )
    )
