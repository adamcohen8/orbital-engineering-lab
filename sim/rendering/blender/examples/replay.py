"""Build an editable engineering inspection scene from a trusted standalone ZIP."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def inspect(rig, t):
    """Each branch uses a named physical quantity and its own native frame."""
    r = rig.replay
    if "contact" in r.layers:
        rig.ports()
        rig.pose(t, origin=r.context["ports"]["receiver"]["object_id"])
        for name in ("probe", "receiver"):
            port = rig.handles[name]
            port.empty_display_type = "CIRCLE"
            port.empty_display_size = port["radius_m"]
    if "navigation" in r.layers:
        for oid, (estimate, age) in r.as_of(t, max_age_s=10).items():
            body = next((v.data for v in r.at("object_state", t) if v.data["object_id"] == oid), None)
            if body and "position_eci_km" in estimate.data:
                handle = rig.anchor(f"{oid} estimate, age {age:g} s")
                handle.location = tuple(
                    1000 * (a - body[f"pos_{k}_eci_km"]) for k, a in zip("xyz", estimate.data["position_eci_km"])
                )
                handle["reference"] = "Current object position, ECI axes in metres"
    if "actuator_realization" in r.layers:
        for v in r.at("actuator_realization", t):
            oid, aid = v.data["object_id"], v.data["actuator_id"]
            if v.data["force_frame"] == "body":
                plume = rig.anchor(f"{oid} {aid} plume")
                plume.empty_display_type = "SINGLE_ARROW"
                rig.device(t, oid, aid, plume=plume)
    for v in r.at("spacecraft_thermal_nodes", t):
        d = v.data
        if d["temperature_k"] is not None:
            print(d["node_id"], d["temperature_k"], "K")
    for link in r.context.get("links", {}):
        rig.radio(t, link, origin_eci_km=(0.0, 0.0, 0.0))
    if "footprint" in r.layers:
        samples = rig.footprint(t)
        if samples:
            rig.look(t, samples[1][0]["observation_id"])
    for v in r.at("encounter_plane", t):
        rig.encounter(v.data["name"])
    for v in r.history("residual", t):
        print(v.data["row_id"], v.data["model"], v.data["residual"])
    if "three_body" in r.layers:
        rig.zero_velocity(t)
        rows = r.history("three_body", t)
        if len(rows) > 1:
            rig.curve("Rotating", [[x * 0.001 for x in v.data["rotating"][:3]] for v in rows])
    if r.context.get("axes") == "J2000":
        for v in r.at("planetary_state", t) + r.at("handoff", t):
            center = v.data.get("origin_center_id", v.data.get("destination_center_id"))
            p = v.data.get("state_km_km_s")
            origin = p[:3] if p else [v.data[k + "_inertial_km"] for k in "xyz"]
            for name, pose in rig.planetary(
                t, center_id=center, origin_km=origin, units_per_km=0.001, resolution_km=0.01
            ).items():
                rig.anchor(name).location = pose["location"]
            break


def main():
    import bpy

    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("digest")
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--time", type=float)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if not bpy.app.background or bpy.context.preferences.filepaths.use_scripts_auto_execute:
        raise ValueError("Use background Blender and disable auto execution")
    if args.output.suffix != ".blend" or args.output.exists() or args.output.is_symlink():
        raise ValueError("Choose a fresh .blend output")
    sys.path.insert(0, str(args.library.resolve(strict=True)))
    import oel_blender as oel

    selection = oel.load(args.scene) if args.scene else None
    replay = oel.load_replay(args.replay, args.digest, selection=selection)
    t = args.time
    if t is None:
        t = replay.start_s
        if "encounter_plane" in replay.layers:
            t = next(r.available_s for r in replay.require("encounter_plane") if r.key == "baseline")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    inspect(oel.EngineeringRig(replay), t)
    scene = bpy.context.scene
    scene["replay_sha256"] = replay.digest
    scene["time_s"] = t
    for layer in replay.layers:
        scene[layer] = len(replay.history(layer, t))
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output))


if __name__ == "__main__":
    main()
