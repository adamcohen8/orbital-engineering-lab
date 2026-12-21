"""Discover, plan and recheck declarative scientific views. Render verified PNG, SVG and MP4 views."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from sim.review.od import _digest, _unique
from sim.review.spatial_camera import project
from sim.review.spatial_geometry import check_frame_labels, compile_spatial
from sim.review.visual_evidence import MAX_BYTES, MAX_LAYERS, MAX_SOURCES, inspect_source, read_evidence
from sim.review.visual_presentation import caption, validate_layout, validate_style
from sim.review.visual_science import check_claims, compile_layer
from sim.review.visual_snapshot import CLOCKS, SCHEMA
from sim.review.visual_sources import ConfidenceEvidence
from sim.review.visual_transforms import identifier, join, shape


def _bind(sources, packets, spatial_sources):
    if not isinstance(sources, dict) or not 1 <= len(sources) <= MAX_SOURCES or sources.keys() != packets.keys():
        raise ValueError(f"Supply exactly the declared sources (1 to {MAX_SOURCES})")
    bound, tables = {}, {}
    for name, source in sources.items():
        identifier(name)
        evidence, available = read_evidence(
            packets[name],
            spatial=name in spatial_sources or isinstance(source, dict) and source.get("table") == "states",
            elements=isinstance(source, dict) and source.get("table") == "elements",
            resources=isinstance(source, dict) and source.get("table") == "spacecraft_resources",
        )
        if isinstance(source, dict) and "product" in source:
            shape(source, "product revision", "sha256")
            if (
                evidence["schema"] != SCHEMA
                or source["revision"] != evidence["revision"]
                or source["product"] != evidence["product"]
            ):
                raise ValueError("Revision or product changed. Request the selected completed snapshot")
            table = source["product"]
        else:
            shape(source, "sha256 table")
            table = source["table"]
        if source.get("sha256", evidence["sha256"]) != evidence["sha256"]:
            raise ValueError(f"{name} changed. Inspect the current source and make a new plan")
        if not isinstance(table, str) or table not in available:
            raise ValueError(f"{name} requires one of {sorted(available)}")
        bound[name] = evidence
        tables[name] = available[table]
    return bound, tables


def _context(spec, bound, tables):
    revisions = [v for v in bound.values() if v["schema"] == SCHEMA]
    context = {}
    if revisions:
        if len(revisions) != len(bound):
            raise ValueError("Do not mix cutoff projections with unversioned evidence")
        for key in (
            "revision",
            "parent",
            "issued_s",
            "receipt_s",
            "attempts",
            "constants",
            "frame",
            "mode",
            "cutoff_s",
        ):
            if any(r[key] != revisions[0][key] for r in revisions):
                raise ValueError(f"Incompatible {key}. Select a single authorized revision")
        clock = spec.get("clock")
        shape(clock, "field mode")
        if clock["field"] not in CLOCKS or clock["mode"] != revisions[0]["mode"]:
            raise ValueError("Use the snapshot's clock mode and a supported clock")
        current = revisions[0]
        field = clock["field"]
        if field in ("simulation_time", "forecast_horizon"):
            column = "simulation_time" if field == "simulation_time" else "horizon_s"
            ticks = sorted({r[column] for t in tables.values() if column in t.fields for r in t.rows})
            unit = "s"
        else:
            value, unit = {
                "observation_cutoff": (current["cutoff_s"], "s"),
                "investigation_time": (current["receipt_s"], "s"),
                "hypothesis_revision": (current["revision"], "revision"),
                "computational_budget": (current["attempts"], "attempts"),
            }[field]
            ticks = [] if value is None else [value]
        if not ticks:
            raise ValueError("Clock unavailable. Choose an axis with recorded evidence")
        context["timeline"] = dict(
            clock, cutoff_s=current["cutoff_s"], revision=current["revision"], ticks=ticks, unit=unit
        )
    elif "clock" in spec:
        raise ValueError("Use completed snapshots for an explicit revision clock")
    if "selection" in spec:
        selection = spec["selection"]
        shape(selection, "name key")
        identifier(selection["name"])
        key = selection["key"]
        if not revisions or key != "candidate_id":
            raise ValueError("A linked selection requires revision candidate_id")
        members = {}
        families = {}
        for source, table in tables.items():
            for i, row in enumerate(table.rows):
                member = row[key]
                if families.setdefault(member, row["family"]) != row["family"]:
                    raise ValueError("Incompatible candidate family")
                members.setdefault(member, {}).setdefault(source, []).append(i)
        context["selection"] = dict(selection, members=members)
    return context


def _presentation(spec):
    if "camera" in spec and not isinstance(spec["camera"], dict):
        raise ValueError("Supply a camera mapping")
    if "camera" in spec and not any(p["type"] == "spatial_3d" and "camera" not in p for p in spec["panels"]):
        raise ValueError("A shared camera requires a spatial_3d panel without its own camera")
    if "interactions" in spec:
        actions = spec["interactions"]
        if (
            not isinstance(actions, list)
            or len(actions) > 3
            or any(a not in ("seek", "select", "inspect") for a in actions)
        ):
            raise ValueError("Unsupported interaction")
        if ("select" in actions and "selection" not in spec) or ("seek" in actions and "clock" not in spec):
            raise ValueError("Bind selection and clock before requesting their interactions")
    shape(spec.get("style", {}), "", "theme")
    if spec.get("style", {}).get("theme", "light") not in ("light", "dark"):
        raise ValueError("Choose a light or dark theme")


def plan(spec, packets):
    """Compile the exact authorized projection. Only the caller can provide evidence."""
    if isinstance(spec, dict) and "explore" in spec:
        from sim.review.visual_exploration import compile_exploration

        return compile_exploration(spec, packets)
    if isinstance(spec, dict) and "playback" in spec:
        from sim.review.visual_playback import compile_playback

        return compile_playback(spec, packets)
    shape(spec, "schema sources panels layout outputs", "join clock selection style interactions camera title")
    outputs = spec["outputs"]
    if spec["schema"] != "oel.visualization.v1":
        raise ValueError("Unknown schema. Use oel.visualization.v1")
    if (
        not isinstance(outputs, list)
        or not 1 <= len(outputs) <= 4
        or any(v not in ("png", "svg", "mp4", "html") for v in outputs)
        or len(outputs) != len(set(outputs))
    ):
        raise ValueError("Unsupported output combination. Use unique png, svg, mp4 or html targets")
    shape(spec["layout"], "columns", "rows share_x share_y")
    columns, panels = spec["layout"]["columns"], spec["panels"]
    if (
        not isinstance(panels, list)
        or not 1 <= len(panels) <= MAX_LAYERS
        or type(columns) is not int
        or not 1 <= columns <= len(panels)
    ):
        raise ValueError("Use one or more panels with a valid column count")
    if "rows" in spec["layout"]:
        rows = spec["layout"]["rows"]
        if type(rows) is not int or rows != math.ceil(len(panels) / columns):
            raise ValueError("Omit layout.rows or match the panel count and columns")
    spatial_sources = {
        item.get("source")
        for p in panels
        if isinstance(p, dict) and p.get("type") in ("spatial_2d", "spatial_3d") and isinstance(p.get("layers"), list)
        for item in p["layers"]
        if isinstance(item, dict) and isinstance(item.get("source"), str)
    }
    bound, tables = _bind(spec["sources"], packets, spatial_sources)
    cameras = {}
    context = _context(spec, bound, tables)
    crosswalk = join(spec["join"], bound, tables) if "join" in spec else None
    layers, used = {}, set()
    total = 0
    for panel in panels:
        spatial = isinstance(panel, dict) and panel.get("type") in ("spatial_2d", "spatial_3d")
        misplaced = (
            set(panel).intersection({"window_s", "where", "group", "units", "order", "summary", "bin"})
            if isinstance(panel, dict)
            else set()
        )
        if spatial and ("x_label" in panel or "y_label" in panel):
            raise ValueError("Omit x_label and y_label. Spatial axes are labeled from the recorded frame and camera.")
        if misplaced:
            raise ValueError(f"Move {sorted(misplaced)} from the panel into each affected layer")
        shape(
            panel,
            "id type layers" + (" frame aspect" if spatial else ""),
            "title camera plane"
            if spatial
            else "title x_label y_label right_label x_scale y_scale right_scale annotations inset",
        )
        name = identifier(panel["id"])
        items = panel["layers"]
        if (
            name in layers
            or panel["type"] not in ("cartesian", "spatial_3d", "spatial_2d")
            or not isinstance(items, list)
            or not items
        ):
            raise ValueError("Use unique supported panels with nonempty layers")
        total += len(items)
        if total > MAX_LAYERS:
            raise ValueError(f"Use at most {MAX_LAYERS} layers")
        layers[name] = []
        for layer in items:
            if isinstance(layer, dict) and "highlight" in layer:
                selection = spec.get("selection", {})
                if layer["highlight"] == selection.get("name") and selection:
                    layer = dict(layer, highlight=selection["key"])
            values = compile_spatial(layer, tables, bound) if spatial else compile_layer(layer, tables)
            source = layer["source"]
            used.add(source)
            if source != items[0]["source"] and crosswalk is None:
                raise ValueError("Use an explicit epoch or identity join for overlays or separate panels")
            if spatial and layers[name] and values["units"] != layers[name][0]["units"]:
                raise ValueError("Incompatible axis units. Choose compatible display units or separate panels")
            if spatial:
                if "title" in panel:
                    caption(panel["title"])
                check_claims(layer, tables[source], [spec.get("title"), panel.get("title"), layer.get("label")])
            if "highlight" in layer and layer["highlight"] != spec.get("selection", {}).get("key"):
                raise ValueError("Highlight must use the linked selection key")
            validate_style(layer)
            layers[name].append(values)
        if spatial:
            cameras[name] = project(panel, layers[name], spec.get("camera"))
    if cameras:
        check_frame_labels(spec, cameras)
        context["cameras"] = cameras
    if used != set(bound):
        raise ValueError("Remove unused sources")
    _presentation(spec)
    validate_layout(spec, layers, tables)
    slots = sum(len(v["rows"]) for group in layers.values() for v in group)
    data = dict(
        schema="oel.visualization.plan.v1",
        compiler="1.7-dev.1",
        spec=spec,
        bindings=bound,
        crosswalk=crosswalk,
        panels=layers,
        resources=dict(
            layers=total, row_slots=slots, projected_bytes=len(json.dumps(layers, allow_nan=False).encode())
        ),
        **context,
    )
    raw = json.dumps(data, allow_nan=False, sort_keys=True)
    if len(json.dumps(data, indent=2)) + 1 > MAX_BYTES:
        raise ValueError("Plan exceeds replay size. Narrow the selection")
    frozen = json.loads(raw)
    return dict(sha256=_digest(frozen), data=frozen)


def _legacy_projection(current):
    """Check the first OD-only receipt layout without relaxing the current digest."""
    for evidence in current["bindings"].values():
        if evidence["schema"] != "oel.od_review.v1":
            raise ValueError("Unknown legacy binding")
        for key in ("role", "availability"):
            evidence.pop(key)
        evidence["tables"] = {k: v for k, v in evidence["tables"].items() if k in ("position", "margins")}
    current.pop("compiler")
    current["resources"].pop("projected_bytes")
    for layers in current["panels"].values():
        for layer in layers:
            layer.pop("indices")
            layer.pop("units")
    return _digest(current)


def verify_plan(saved, packets, *, expected_sha256):
    """Recompile against the permitted sources and a separately retained plan identity."""
    shape(saved, "sha256 data")
    if saved["sha256"] != expected_sha256 or _digest(saved["data"]) != expected_sha256:
        raise ValueError("Plan digest mismatch")
    if not isinstance(saved["data"], dict) or "spec" not in saved["data"]:
        raise ValueError("Missing plan specification")
    current = plan(saved["data"]["spec"], packets)
    if "compiler" not in saved["data"] and _legacy_projection(current["data"]) == expected_sha256:
        return json.loads(json.dumps(saved))
    if "cameras" in current["data"] and "cameras" not in saved["data"]:
        # V1 issued snapshots had source-space coordinates but no screen-space geometry.
        prior = json.loads(json.dumps(current["data"]))
        for panel in prior.pop("cameras"):
            for item in prior["panels"][panel]:
                for key in ("coordinate_summary", "drawing", "drawn_paths"):
                    item.pop(key, None)
                for key in ("frame", "role", "times_s", "objects", "projected", "visibility", "depth_km"):
                    item.pop(key)
        prior["resources"]["projected_bytes"] = len(json.dumps(prior["panels"], allow_nan=False).encode())
        if _digest(prior) == expected_sha256:
            return saved
    if current["sha256"] != expected_sha256:
        raise ValueError("Plan no longer reproduces. Inspect evidence and replan")
    return current


def _load(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"Limit each input to {MAX_BYTES} bytes")
    return json.loads(raw.decode("utf8"), object_pairs_hook=_unique)


def _source(path, plan_sha=None):
    location = Path(path)
    if location.is_dir() or location.name.endswith((".sqlite", ".sqlite.gz")):
        if plan_sha:
            raise ValueError("A confidence plan identity requires an assessment")
        return location
    packet = _load(location)
    return ConfidenceEvidence(packet, plan_sha) if plan_sha else packet


def _document(path):
    if Path(path).suffix.lower() not in (".yaml", ".yml"):
        return _load(path)
    import yaml

    class StrictLoader(yaml.SafeLoader):
        def compose_node(self, parent, index):
            if self.check_event(yaml.AliasEvent):
                raise ValueError("YAML aliases are unsupported")
            return super().compose_node(parent, index)

        def construct_mapping(self, node, deep=False):
            return _unique(self.construct_pairs(node, deep=True))

    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Specification exceeds input limit")
    try:
        return yaml.load(raw, Loader=StrictLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid YAML specification") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Inspect a completed review directory, paired sample packet, OD packet, pinned assessment or authorized revision. "
            "Adapt example_spec from inspect. Use plan VIEW.json --source arc=INPUT. "
            "Bind the exact packet sha256 and table. Cartesian layers use source, mark, x, y. "
            "Place filters, windows and conversions inside individual layers. where maps field names to exact values. window_s is an inclusive pair of seconds. "
            "group names a field. units maps x or y to a supported display unit. "
            "For static figures use outputs [png] or [png, svg]. Give each panel a title, x_label, y_label and "
            "optionally layout share_x or share_y. A multi-panel view needs separate entries in panels, each with its own id and layers. Multiple layers in one panel are an overlay. "
            "Inspect the pixels, compare axes and values with the source, then replan any justified revision and inspect again.  Unit suffixes are automatic. Layer label sets a shared figure legend. Prefer short descriptive labels over raw field names. Lines already show sample markers. "
            "Use point for non-time x. Set max_gap_s on time lines to connect adjacent samples. Use title at the top level and style.theme light or dark. For weighted distribution use source, mark distribution, x, edges and weight. Keep relative support separate from probability. "
            "Spatial views use spatial_2d with plane xy, xz or yz, or spatial_3d with camera. Use the recorded frame and aspect equal. "
            "Inspect spatial_examples for the compatible source and see docs/agent-custom-plots.md. "
            "For offline linked views keep sources from example_spec and layout with only columns. Use type cartesian on each scalar panel and add explore with key and optional filters and actions. Run capabilities for the renderer matrix. Replay a selection with replay PLAN --selection FILE --sha256 DIGEST --source arc=INPUT. "
            "For MP4 use clock, playback and a sync mapping per panel. Inspect playback guidance for supported clocks. "
            "Use seek PLAN.json --tick VALUE --sha256 DIGEST --source arc=INPUT and optionally --output NEW_DIRECTORY for the exact still. "
            "Render with render PLAN.json --output NEW_DIRECTORY --source arc=INPUT --sha256 DIGEST. "
            "Verify with the saved plan and original --sha256. No file paths in a view."
        ),
    )
    commands = parser.add_subparsers(dest="action", required=True)
    from sim.review import ensemble, visual_inquiry

    ensemble.register(commands)
    commands.add_parser("capabilities", help="Show the linked renderer matrix and large dataset actions")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("packet", help="OD packet, completed review directory, snapshot or assessment")
    inspect.add_argument("--plan-sha256", help="Retained confidence study plan digest")
    for action in ("plan", "verify", "render", "seek", "replay", "inquiry"):
        cmd = commands.add_parser(action)
        if action == "inquiry":
            cmd.add_argument("directory", help="Local draft history, separate from delivered artifacts")
            cmd.add_argument("--head", help="Latest retained inquiry digest, absent only for begin")
            cmd.add_argument("--output", help="Fresh destination for reviewed export")
        cmd.add_argument(
            "document",
            help="JSON or YAML specification or request" if action in ("plan", "inquiry") else "Saved JSON plan",
        )
        cmd.add_argument("--source", action="append", default=[], required=action != "inquiry", metavar="NAME=PACKET")
        cmd.add_argument("--confidence-plan", action="append", default=[], metavar="NAME=SHA256")
        if action in ("verify", "render", "seek", "replay"):
            cmd.add_argument("--sha256", required=True)
        if action == "replay":
            cmd.add_argument("--selection", required=True, help="Exported linked selection JSON")
            cmd.add_argument("--outputs", nargs="+", choices=["png", "svg", "mp4", "html", "embed"])
            cmd.add_argument("--output", help="Render into a fresh directory or omit to return the replay plan")
        if action == "seek":
            selector = cmd.add_mutually_exclusive_group(required=True)
            selector.add_argument("--tick", help="Exact clock value in source units or revision ID")
            selector.add_argument("--index", type=int, help="Zero-based encoded frame index including holds")
            cmd.add_argument("--output", help="Fresh directory for frame.png and visible state.json")
        if action == "render":
            cmd.add_argument("--output", required=True, help="Fresh directory for figures, table, plan and receipt")
    args = parser.parse_args(argv)
    try:
        if args.action == "capabilities":
            from sim.review.visual_exploration import CAPABILITIES

            result = dict(CAPABILITIES, ensemble=ensemble.CAPABILITIES, inquiry=visual_inquiry.CAPABILITIES)
        elif args.action in ("ensemble-index", "ensemble"):
            result = ensemble.run(args)
        elif args.action == "inspect":
            result = inspect_source(_source(args.packet, args.plan_sha256))
        else:
            packets = {}
            pins = _unique([entry.split("=", 1) for entry in args.confidence_plan])
            for arg in args.source:
                name, sep, path = arg.partition("=")
                if not sep or identifier(name) in packets or len(packets) >= MAX_SOURCES + (args.action == "inquiry"):
                    raise ValueError("Supply each named packet exactly once within the source limit")
                packets[name] = _source(path, pins.pop(name, None))
            if pins:
                raise ValueError("Unexpected confidence plan binding")
            doc = _document(args.document)
            if args.action == "inquiry":
                result = visual_inquiry.investigate(
                    args.directory, doc, packets, expected_head=args.head, output=args.output
                )
            elif args.action == "plan":
                result = plan(doc, packets)
            elif args.action == "replay":
                from sim.review.visual_exploration import replay

                result = replay(doc, packets, _load(args.selection), expected_sha256=args.sha256, outputs=args.outputs)
                if args.output:
                    from sim.review.visual_rendering import render

                    result = render(result, packets, expected_sha256=result["sha256"], output=args.output)
            elif args.action == "seek":
                from sim.review.visual_playback import seek

                tick = args.tick
                if tick is not None and doc["data"]["spec"]["clock"]["field"] != "hypothesis_revision":
                    tick = json.loads(tick)
                    if type(tick) not in (int, float):
                        raise ValueError("Use a numeric clock tick")
                if args.output:
                    from sim.review.playback_rendering import export_frame

                    result = export_frame(
                        doc, packets, expected_sha256=args.sha256, index=args.index, tick=tick, output=args.output
                    )
                else:
                    result = seek(doc, packets, expected_sha256=args.sha256, index=args.index, tick=tick)
            elif args.action == "render":
                from sim.review.visual_rendering import render

                result = render(doc, packets, expected_sha256=args.sha256, output=args.output)
            else:
                checked = verify_plan(doc, packets, expected_sha256=args.sha256)
                result = dict(verified=True, sha256=checked["sha256"])
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError, IndexError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
