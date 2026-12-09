"""CLI for joint cooperative encounters and verified local state handoff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.config.scenario.loader import load_simulation_yaml_bytes
from sim.dynamics.planetary.resources import publish_json as _publish
from sim.dynamics.planetary.resources import read_json, semantic_digest
from sim.dynamics.planetary.runtime import create_runtime
from sim.interchange.planetary_handoff import consumer_initial_conditions, verify_consumer_initial_conditions

from .planetary import load_problem


def _replay(problem, filename):
    _, saved = read_json(filename)
    if semantic_digest(saved["solution"]) != saved["sha256"]:
        raise ValueError("Encounter solution digest mismatch")
    original = dict(saved["solution"])
    original.pop("design_evaluations", None)
    fresh = problem.evaluate(original["decisions"])
    if fresh != original:
        raise ValueError("Encounter solution differs from fresh planetary ONP propagation")
    return fresh


def main(argv):
    parser = argparse.ArgumentParser(prog="python -m sim.pro_trajectory_optimization encounters")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "solve", "replay", "handoff", "materialize"):
        command = commands.add_parser(name)
        command.add_argument("problem", type=Path)
        if name in ("replay", "handoff", "materialize"):
            command.add_argument("solution", type=Path)
        if name in ("solve", "handoff", "materialize"):
            command.add_argument("--output", type=Path, required=True)
        if name in ("handoff", "materialize"):
            command.add_argument("--event", required=True)
            command.add_argument("--earth-axes", choices=("GCRF", "EME2000"))
        if name == "materialize":
            command.add_argument("--duration-s", type=float, required=True)
            command.add_argument("--dt-s", type=float, required=True)
            command.add_argument("--rotation", type=Path, help="Destination rotation resource for a non-Earth primary")
        if name == "handoff":
            command.add_argument("--consumer-config", type=Path, help="Verify an existing trusted receiving scenario")
            command.add_argument("--vehicle", required=True)
    args = parser.parse_args(argv)
    problem = load_problem(args.problem)
    if args.command == "validate":
        problem.evaluate(problem.initial)
        print("Valid planetary encounter problem")
        return 0
    if args.command == "solve":
        solution = problem.solve()
        _publish(args.output, {"solution": solution, "sha256": semantic_digest(solution)})
    else:
        solution = _replay(problem, args.solution)
    if args.command in ("handoff", "materialize"):
        match = next((r for r in solution["encounters"] if r["name"] == args.event), None)
        if match is None or (args.command == "handoff" and args.vehicle not in match["handoffs"]):
            raise ValueError("Select a participating vehicle and an existing event")
        if not solution["converged"]:
            raise ValueError("Only a solution satisfying all encounter tolerances can be promoted")
        from copy import deepcopy

        scenario = deepcopy(problem.data["scenario"])
        if solution["propulsion"]:
            scenario["simulator"]["planetary"]["propulsion"] = solution["propulsion"]
        cfg = problem._config(scenario)
        if args.command == "materialize":
            from sim.dynamics.planetary.preparation import prepare_environment

            env = prepare_environment(cfg)
            local = {
                "scenario_name": "planetary_encounter_handoff",
                "objects": {},
                "outputs": {"review": {"enabled": True, "detail": "standard"}},
                "metadata": {"source_encounter": args.event, "planetary_handoff_digests": {}},
            }
            plans = {}
            for oid, packet in match["handoffs"].items():
                plans[oid] = create_runtime(oid, cfg.objects[oid], cfg, env).dynamics.orbit_propagator.plan
                initial = consumer_initial_conditions(plans[oid], packet, earth_axes=args.earth_axes)
                local["simulator"] = initial["simulator"] | {"duration_s": args.duration_s, "dt_s": args.dt_s}
                local["objects"][oid] = {
                    "kind": "satellite",
                    "runtime_profile": "trajectory_only",
                    "specs": initial["specs"],
                    "initial_state": initial["initial_state"],
                }
                local["metadata"]["planetary_handoff_digests"][oid] = packet["sha256"]
            identity = semantic_digest(local["metadata"]["planetary_handoff_digests"])[:12]
            local["scenario_name"] = f"encounter_{local['simulator']['central_body']}_{identity}"
            local["outputs"]["output_dir"] = f"outputs/{local['scenario_name']}"
            if args.rotation:
                if local["simulator"]["central_body"] == "earth":
                    raise ValueError("Earth consumers use the Earth frame contract")
                rotation = {"model": "resource", "data_path": str(args.rotation.resolve())}
                local["simulator"].setdefault("planetary", {}).update(gravity_frame=rotation, atmosphere_frame=rotation)
            # JSON is a YAML subset. Validate the exact document under the destination policy.
            consumer = load_simulation_yaml_bytes(json.dumps(local).encode(), source_path=args.output)
            for oid, packet in match["handoffs"].items():
                verify_consumer_initial_conditions(plans[oid], packet, consumer, earth_axes=args.earth_axes)
            _publish(args.output, local)
            return 0
        runtime = create_runtime(args.vehicle, cfg.objects[args.vehicle], cfg)
        packet = match["handoffs"][args.vehicle]
        initial = consumer_initial_conditions(
            runtime.dynamics.orbit_propagator.plan, packet, earth_axes=args.earth_axes
        )
        product = {"handoff": packet, "consumer": initial, "earth_axes": args.earth_axes}
        if args.consumer_config:
            from sim.config.scenario.loader import load_simulation_yaml

            product["verification"] = verify_consumer_initial_conditions(
                runtime.dynamics.orbit_propagator.plan,
                packet,
                load_simulation_yaml(args.consumer_config),
                earth_axes=args.earth_axes,
            )
        _publish(args.output, product)
    print(json.dumps({"converged": solution["converged"], "encounters": len(solution["encounters"])}))
    return 0 if solution["converged"] else 2
