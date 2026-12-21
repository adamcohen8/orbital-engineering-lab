"""Read-only evidence adapters for declarative visualization plans."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from sim.review import od, od_plots

MAX_ROWS = 10_000
MAX_SOURCES = 4
MAX_LAYERS = 16
MAX_BYTES = 16 * 1024 * 1024


@dataclass
class Table:
    fields: dict
    rows: list[dict]
    paired: bool = False

    def describe(self):
        return {
            "fields": self.fields,
            "row_count": len(self.rows),
            "available": {k: sum(row.get(k) is not None for row in self.rows) for k in self.fields},
            "example": self.rows[0],
        }


def field(kind, unit, role, definition):
    return dict(type=kind, unit=unit, role=role, definition=definition)


def _od(packet):
    """Use the OD owner's verified values. Row identity is packet, table and zero-based index."""
    if not isinstance(packet, dict) or not isinstance(packet.get("data"), dict):
        raise ValueError("Supply a portable OD review packet")
    data = packet["data"]
    for key in ("samples", "margins", "observations", "schedules", "intervals"):
        if not isinstance(data.get(key), list) or len(data[key]) > MAX_ROWS:
            raise ValueError(f"Supply an OD packet with at most {MAX_ROWS} rows per collection ({key})")
    values = od_plots.series(packet)  # Includes digest, schema, clock and covariance validation.
    position = values["position"]["rows"]
    if not all(math.isfinite(v) for row in position for v in row.values()):
        raise ValueError("Nonfinite derived position value")
    fields = {
        "time_s": field("number", "s", "epoch", "Elapsed seconds from the declared frame epoch"),
        "RSS sigma": field("number", "m", "uncertainty", data["uncertainty"]),
    }
    if "Position error" in values["position"]["y"]:
        fields["Position error"] = field(
            "number", "m", "comparison", "Euclidean position difference from the supplied reference at this sample"
        )
    tables = {"position": Table(fields, position)}
    if data["margins"]:
        first = data["margins"][0]
        tables["margins"] = Table(
            {
                "case": field("string", None, "category", "Producer case label, no time mapping"),
                "margin": field("number", first["units"], "requirement_margin", first["requirement"]),
            },
            [{"case": r["case"], "margin": r["margin"]} for r in values["requirement_margins"]["rows"]],
        )
    times = [r["time_s"] for r in position]
    steps = {b - a for a, b in zip(times, times[1:])}
    metadata = {
        k: data[k]
        for k in (
            "schema",
            "object_id",
            "solution",
            "direction",
            "reference",
            "assumptions",
            "source_sha256",
            "intervals",
        )
    }
    metadata.update(
        sha256=packet["sha256"],
        frame=od._frame(data["samples"][0]["estimate"]),
        sampling=dict(
            first_s=times[0],
            last_s=times[-1],
            step_s=next(iter(steps)) if len(steps) == 1 else None,
            support="sampled epochs only",
            issue_time=None,
        ),
    )
    metadata.update(role=data["solution"], availability="retained OD samples, issuance unknown")
    groups = defaultdict(list)
    for r in data["observations"]:
        groups[r["component"], r["unit"], r["normalization"]].append(r)
    for name, table in values.items():
        if not name.startswith("residual-"):
            continue
        key = name.split("-")[1]
        observations = groups[table["component"], table["unit"], values["normalized-" + key]["unit"]]
        fields = {
            "time_s": field("number", "s", "epoch", "Observation epoch"),
            "residual": field("number", table["unit"], "residual", table["component"]),
            "normalized": field("number", values["normalized-" + key]["unit"], "residual", "Normalized residual"),
            **{k: field("string", None, "identity", k) for k in ("measurement_id", "station", "pass_id", "decision")},
        }
        tables[name] = Table(fields, [{k: r[k] for k in fields} for r in observations])
    return metadata, tables


def read_evidence(packet, *, resources=True, spatial=False, elements=False):
    """Only caller-supplied inputs are resolved. A spec cannot supply paths or SQL."""
    from sim.review import spatial_evidence, visual_science, visual_snapshot, visual_sources

    if isinstance(packet, Path):
        metadata, tables = visual_sources.review(packet, resources=resources, spatial=spatial)
    elif (
        isinstance(packet, dict)
        and isinstance(packet.get("data"), dict)
        and packet["data"].get("schema") == spatial_evidence.SCHEMA
    ):
        metadata, tables = spatial_evidence.read_spatial(packet)
    elif (
        isinstance(packet, dict)
        and isinstance(packet.get("data"), dict)
        and packet["data"].get("schema") == visual_science.SCHEMA
    ):
        metadata, tables = visual_science.samples(packet)
    elif isinstance(packet, visual_sources.ConfidenceEvidence):
        metadata, tables = visual_sources.confidence(packet)
    elif isinstance(packet, dict) and packet.get("schema_version") == "oel.confidence.assessment.v1":
        raise ValueError("Use ConfidenceEvidence with a separately retained plan SHA-256")
    elif (
        isinstance(packet, dict)
        and isinstance(packet.get("data"), dict)
        and packet["data"].get("schema") == visual_snapshot.SCHEMA
    ):
        metadata, tables = visual_snapshot.read_snapshot(packet)
    else:
        metadata, tables = _od(packet)
        if spatial or elements:
            tables["states"] = spatial_evidence.od_states(packet["data"])
    states = tables.get("spatial") or tables.get("states")
    if elements and states:
        tables["elements"] = spatial_evidence.elements_table(states, metadata["frame"])
    if not tables:
        raise ValueError("No supported scientific tables. Inspect the source using its review interface")
    for table in tables.values():
        for row in table.rows:
            for k, v in row.items():
                if v is None:
                    continue
                if table.fields[k]["type"] == "number":
                    od._number(v)
                else:
                    od._label(v)
    metadata["tables"] = {k: v.describe() for k, v in tables.items()}
    return metadata, tables


def inspect_source(packet):
    """Discover compatible fields and a starting point without running the producer."""
    from sim.review.ensemble import CAPABILITIES as ENSEMBLE
    from sim.review.playback_timing import HISTORY, read_history
    from sim.review.spatial_evidence import ECI, RIC, XYZ
    from sim.review.spatial_geometry import MARKS as SPATIAL_MARKS
    from sim.review.visual_exploration import CAPABILITIES
    from sim.review.visual_inquiry import CAPABILITIES as INQUIRY
    from sim.review.visual_science import MARKS, SCHEMA
    from sim.review.visual_snapshot import CLOCKS
    from sim.review.visual_transforms import UNITS

    if isinstance(packet, dict) and isinstance(packet.get("data"), dict) and packet["data"].get("schema") == HISTORY:
        entries = read_history(packet)
        return dict(
            evidence=dict(
                schema=HISTORY,
                sha256=packet["sha256"],
                table=entries[0][0]["product"],
                fields=entries[0][1].fields,
                revisions=[
                    {k: m[k] for k in ("revision", "parent", "resource", "receipt_s", "mode")} for m, _ in entries
                ],
            ),
            clocks=["investigation_time", "hypothesis_revision", "computational_budget"],
        )
    metadata, tables = read_evidence(
        packet,
        spatial=isinstance(packet, dict)
        and isinstance(packet.get("data"), dict)
        and packet["data"].get("schema") == od.SCHEMA,
    )
    example = None
    for name, table in tables.items():
        x = next(
            (
                k
                for k in (
                    "time_s",
                    "iteration",
                    "simulation_time",
                    "horizon_s",
                    "metric_name",
                    "artifact_key",
                    "benchmark_name",
                    "variant_name",
                    "case",
                )
                if k in table.fields
            ),
            None,
        )
        if metadata["schema"] == SCHEMA:
            x = next((k for k, f in table.fields.items() if f["role"] == "coordinate"), None)
        y = next(
            (
                k
                for k, f in table.fields.items()
                if k != x
                and f["type"] == "number"
                and f["role"] not in ("coordinate", "weight", "relative_support")
                and k not in ("available_s", "scored_at_s", "sample_index")
                and metadata["tables"][name]["available"][k]
            ),
            None,
        )
        if name == "forecast_comparison" and not y:
            y = "scored_error_km"
        if not x or not y:
            continue
        example = dict(
            schema="oel.visualization.v1",
            sources={"arc": dict(sha256=metadata["sha256"], table=name)},
            layout={"columns": 1},
            panels=[dict(id="samples", type="cartesian", layers=[dict(source="arc", mark="point", x=x, y=y)])],
            outputs=["png"],
        )
        if "revision" in metadata:
            example["clock"] = dict(field="observation_cutoff", mode=metadata["mode"])
        break
    guidance = ["Rows are discrete samples. Report only supported epochs and do not infer behavior between them."]
    if metadata["schema"] == od.SCHEMA:
        guidance.append(
            "RSS sigma is the square root of the trace of the position covariance. "
            "It gives no coverage probability, confidence envelope or pass/fail bound. "
            "Compare the error magnitude numerically only. Differing frame provenance "
            "blocks alignment until resolved, even if two underlying physical states could coincide."
        )
    spatial_examples = []
    for name, table in tables.items():
        basis = metadata.get("frame", {})
        coords = next((keys for keys in (XYZ, ECI, RIC) if set(keys) <= table.fields.keys()), None)
        if not coords or not basis:
            continue
        frame = basis.get("axes")
        if coords == RIC:
            frame = "chief RIC"
        if coords == ECI:
            names = set(basis.get("objects", {}).values())
            if len(names) == 1 and names <= {"eci", "cr3bp_rotating"}:
                frame = next(iter(names))
        if not frame:
            continue
        layer = dict(source="arc", mark="trajectory", xyz=coords)
        if coords == RIC:
            layer["where"] = dict(chief_id=table.rows[0]["chief_id"])
        scene = dict(
            schema="oel.visualization.v1",
            sources=dict(arc=dict(sha256=metadata["sha256"], table=name)),
            layout=dict(columns=1),
            outputs=["png"],
            panels=[dict(id="scene", type="spatial_2d", aspect="equal", frame=frame, plane="xy", layers=[layer])],
        )
        if "revision" in metadata:
            scene["clock"] = dict(field="observation_cutoff", mode=metadata["mode"])
        spatial_examples.append(scene)
    if spatial_examples:
        guidance.append(
            "Use the same xyz fields and filters in both projections. Omit x_label and y_label. Axis labels are automatic. xy, xz, yz are ordered planes in recorded axes. Add max_gap_s only for justified continuity. For spatial_3d replace plane with camera {projection, azimuth_deg, elevation_deg}. Read projected as [source index, [right, up]] in km. Null means missing or hidden."
        )
        if any(p["panels"][0]["frame"] == "chief RIC" for p in spatial_examples):
            guidance.append("For chief RIC only, xyz correspond to radial, in-track and cross-track.")
        if metadata["frame"].get("axes") in ("rotating", "earth_moon_rotating"):
            guidance.append(
                "These are rotating Cartesian X, Y and Z about "
                + metadata["frame"]["origin"]
                + ". Use X, Y, Z throughout. No local orbital frame is supplied."
            )
        if "states" in tables or "spatial" in tables:
            guidance.append(
                "Earth-centred inertial states with velocity can also bind table elements. Use phase_deg with wrap period 360, origin 0. Inspect phase_basis and undefined angles."
            )
    return dict(
        spatial_examples=spatial_examples,
        guidance=guidance,
        evidence=metadata,
        example_spec=example,
        capabilities=dict(
            schema="oel.visualization.v1",
            panels=["cartesian", "spatial_3d", "spatial_2d"],
            spatial_marks=list(SPATIAL_MARKS),
            marks=[*MARKS, "trajectory"],
            outputs=["png", "svg", "mp4", "html"],
            linked=CAPABILITIES,
            ensemble=ENSEMBLE,
            inquiry=INQUIRY,
            static_render=["png", "svg"],
            playback=dict(
                outputs=["mp4"],
                seek="Use tick for an exact clock value or revision ID. Use index for a zero-based encoded frame including holds.",
                max_frames=600,
                max_duration_s=30,
                guidance="Add clock {field,mode}, playback {ticks,fps} and sync {show,xlim,ylim} on each panel. Use observation_cutoff with acquisition time_s and release available_s. Use retrospective simulation_time for completed runs. See docs/agent-custom-plots.md.",
            ),
            render=True,
            clocks=list(CLOCKS),
            transforms=["where", "window_s", "group", "bin", "summary", "order", "units"],
            conversions=[list(pair) for pair in UNITS],
            join="one_to_one, explicit tolerance_s and missing policy",
            row_key=["sha256", "table", "index"],
            max_sources=MAX_SOURCES,
            max_layers=MAX_LAYERS,
            max_rows_per_collection=MAX_ROWS,
            max_bytes_per_file=MAX_BYTES,
        ),
    )
