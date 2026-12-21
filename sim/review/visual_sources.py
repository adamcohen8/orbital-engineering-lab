"""Project completed review stores and replayed assessments into typed view tables."""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from sim.review.column_metadata import review_column_metadata
from sim.review.discovery import _reader_read_bytes
from sim.review.manifest import workflow_summary_rows
from sim.review.od import _unique
from sim.review.visual_evidence import MAX_BYTES, MAX_ROWS, Table, field
from sim.review.workspace import ReviewWorkspace
from sim.security.input_reads import SecureReadRoot, secure_read_primitives_available


@dataclass(frozen=True)
class ConfidenceEvidence:
    """A portable assessment paired with a separately retained study identity."""

    packet: dict
    plan_sha256: str


def confidence(source):
    from sim.analysis.confidence import verify_assessment

    if not isinstance(source.packet, dict) or not isinstance(source.packet.get("plan"), dict):
        raise ValueError("Expected a portable confidence assessment")
    plan = source.packet["plan"]
    trials, requirements = plan.get("trials", []), plan.get("requirements", [])
    if len(trials) * max(1, len(requirements)) > MAX_ROWS or len(source.packet.get("cases", [])) > MAX_ROWS:
        raise ValueError("Use a smaller assessment with at most 10000 trial/requirement pairs")
    verified = verify_assessment(source.packet, expected_plan_sha256=source.plan_sha256)
    tables = {}
    by_trial = [{r["requirement_id"]: r for r in f["results"]} for f in verified["findings"]]
    for requirement in requirements:
        name = requirement["requirement_id"]
        rows = []
        units = set()
        for finding, results in zip(verified["findings"], by_trial, strict=True):
            result = results.get(name, {})
            if result.get("margin") is not None:
                units.add(result["margin_units"])
            rows.append(
                dict(
                    iteration=finding["iteration"],
                    trial_status=finding["status"],
                    status=result.get("status", "not_evaluated"),
                    case_sha256=finding["case_sha256"],
                    observed=result.get("observed"),
                    margin=result.get("margin"),
                )
            )
        if len(units) > 1:
            raise ValueError("Inconsistent margin units")
        fields = {
            "iteration": field("number", None, "trial", "Planned trial index"),
            "trial_status": field("string", None, "status", "Joint trial disposition"),
            "status": field("string", None, "status", "Requirement result, including unavailable trials"),
            "case_sha256": field("string", None, "identity", "Retained case digest when attempted"),
            "observed": field("number", requirement["units"], "estimate", requirement["metric"]),
            "margin": field("number", next(iter(units), requirement["units"]), "requirement_margin", name),
        }
        tables[name] = Table(fields, rows)
    return dict(
        schema=verified["schema_version"],
        sha256=verified["assessment_sha256"],
        source_sha256=source.plan_sha256,
        role="engineering_assessment",
        requirements=requirements,
        counts=verified["counts"],
        decision=verified["decision"],
        sampling=plan["sampling"]["method"],
        availability="completed assessment, no issue time",
    ), tables


# The caller names a review root. SQL and retrieved columns belong to this adapter.
_RUN = {
    "spacecraft_thermal_nodes": (
        "object_id node_id time_s",
        "temperature_k internal_heat_w absorbed_heat_w conducted_heat_w radiated_heat_w",
    ),
    "object_state": (
        "object_id time_s",
        "sample_index pos_x_eci_km pos_y_eci_km pos_z_eci_km vel_x_eci_km_s vel_y_eci_km_s vel_z_eci_km_s mass_kg",
    ),
    "relative_state": (
        "chief_id deputy_id time_s",
        "sample_index r_radial_km i_intrack_km c_crosstrack_km range_km range_rate_km_s",
    ),
}


def _typed(rows, keys, values):
    fields = {k: field("string", None, "identity", k) for k in keys if k != "time_s"}
    for k in ("time_s", *values):
        meta = review_column_metadata(k)
        fields[k] = field("number", meta["unit"], "epoch" if k == "time_s" else "simulation", meta["description"])
    identities = set()
    for row in rows:
        key = tuple(row[k] for k in keys)
        if None in key or key in identities:
            raise ValueError("Missing or duplicate review sample key")
        identities.add(key)
    return Table(fields, rows)


_RESOURCE_FIELDS = (
    "object_id time_s",
    "sunlit_fraction solar_irradiance_w_m2 temperature_k solar_generation_w load_served_w load_demand_w "
    "battery_soc internal_heat_w battery_energy_wh solar_heat_w radiated_heat_w atmospheric_heat_w atmospheric_heat_rate_w_m2",
)


def _run(query, columns, *, resources=True, spatial=False):
    header = query(
        "SELECT run_id, scenario_name, config_sha256, samples, duration_s, review_schema_version FROM run_metadata"
    )
    if len(header) != 1:
        raise ValueError("Expected one completed scenario")
    metadata = header[0]
    times = query("SELECT sample_index, time_s FROM time_samples ORDER BY sample_index")
    if (
        not times
        or len(times) != metadata["samples"]
        or any(r["sample_index"] != i for i, r in enumerate(times))
        or any(a["time_s"] >= b["time_s"] for a, b in zip(times, times[1:]))
    ):
        raise ValueError("Incomplete review is query-only. Supply the completed run")
    epochs = {r["time_s"]: r["sample_index"] for r in times}
    metadata.update(
        schema="oel.review.run",
        role="simulation",
        availability="completed run, no issue time",
        sampling={"first_s": times[0]["time_s"], "last_s": times[-1]["time_s"], "support": "recorded epochs only"},
    )
    frames = {}
    if "object_state_frame" in columns:
        frames = {
            r["object_id"]: r["state_frame"]
            for r in query("SELECT object_id, state_frame FROM object_state_frame ORDER BY object_id")
        }
    metadata["frame"] = {"objects": frames, "relative_state": "chief RIC", "clock": "scenario elapsed seconds"}
    if "frame_provenance" in columns:
        metadata["frame"]["conventions"] = query(
            "SELECT scope, model, time_scale_model FROM frame_provenance ORDER BY scope"
        )
    tables = {}
    if spatial:
        if "cr3bp_rotating" in frames.values():
            if not {"object_id", "propagator_family", "propagator_name"} <= columns.get("object_propagation", set()):
                raise ValueError("Rotating review needs CR3BP system identity")
            records = query(
                "SELECT object_id, propagator_family, propagator_name FROM object_propagation ORDER BY object_id"
            )
            metadata["frame"]["systems"] = {
                r["object_id"]: r["propagator_name"] for r in records if r["propagator_family"] == "CR3BP"
            }
            if len({r["object_id"] for r in records}) != len(records):
                raise ValueError("Ambiguous propagation metadata")
        # Conservatively interrupt the entire scene at every recorded event.
        if "time_s" not in columns.get("events", set()):
            raise ValueError("Spatial review requires an event clock")
        events = query("SELECT time_s FROM events ORDER BY time_s")
        if any(r["time_s"] is None for r in events):
            raise ValueError("Cannot place an untimed event on a spatial trajectory")
        metadata["breaks_s"] = [r["time_s"] for r in events]
    selections = dict(_RUN)
    if resources:
        selections["spacecraft_resources"] = _RESOURCE_FIELDS
    for name, (keys, values) in selections.items():
        if name not in columns:
            continue
        fields = [v for v in values.split() if v in columns[name]]
        if not fields or not set(keys.split()) <= columns[name]:
            continue
        selected = ", ".join(keys.split() + fields)
        order = ", ".join(keys.split())
        rows = query(f"SELECT {selected} FROM {name} ORDER BY {order}")
        if not rows:
            continue
        for row in rows:
            if row["time_s"] not in epochs or ("sample_index" in row and row["sample_index"] != epochs[row["time_s"]]):
                raise ValueError("Review row outside the retained sample clock")
        tables[name] = _typed(rows, keys.split(), fields)
    return metadata, tables


def _metric_tables(summary):
    if len(summary) > MAX_ROWS:
        raise ValueError("Too many workflow metrics")
    tables = {}
    for row in summary:
        try:
            value = float(row["metric_value"])
        except (TypeError, ValueError):
            continue
        key = row["metric_name"]
        if key in tables or not math.isfinite(value):
            raise ValueError("Duplicate or nonfinite workflow metric")
        unit = review_column_metadata(key)["unit"]
        tables[key] = Table(
            dict(
                metric_name=field("string", None, "identity", "Summary metric"),
                value=field("number", unit, "workflow_result", key),
            ),
            [dict(metric_name=key, value=value)],
        )
    return tables


_WORKFLOW_SERIES = {
    "campaign_runs": ("iteration", "closest_approach_km duration_s total_dv_m_s"),
    "validation_benchmarks": ("benchmark_name", "duration_s"),
    "bench_variant_summaries": ("variant_name", "run_count passed_runs pass_rate"),
}


def _workflow(query, columns):
    header = query(
        "SELECT workflow_type, scenario_name, status, generated_utc, review_schema_version FROM workflow_metadata"
    )
    if len(header) != 1 or header[0]["status"] not in ("complete", "completed"):
        raise ValueError("Incomplete workflow is query-only. Supply a completed workflow")
    metadata = header[0]
    metadata.update(schema="oel.review.workflow", role="workflow_result", availability="completed workflow")
    tables = {}
    if "workflow_summary" in columns:
        summary = query("SELECT metric_name, metric_value FROM workflow_summary ORDER BY metric_name")
        tables.update(_metric_tables(summary))
    for table, (key, quantities) in _WORKFLOW_SERIES.items():
        available = columns.get(table, set())
        metrics = [k for k in quantities.split() if k in available]
        if key not in available or not metrics:
            continue
        rows = query(f"SELECT {key}, {', '.join(metrics)} FROM {table} ORDER BY {key}")
        if rows:
            if table in tables or len({r[key] for r in rows}) != len(rows):
                raise ValueError("Ambiguous workflow series or duplicated source key")
            fields = {key: field("number" if key == "iteration" else "string", None, "identity", key)}
            fields.update(
                {k: field("number", review_column_metadata(k)["unit"], "workflow_result", k) for k in metrics}
            )
            tables[table] = Table(fields, rows)
    if "workflow_artifacts" in columns:
        rows = query("SELECT artifact_key, artifact_type, size_bytes FROM workflow_artifacts ORDER BY artifact_key")
        if rows:
            tables["workflow_artifacts"] = Table(
                {
                    "artifact_key": field("string", None, "identity", "Artifact identifier"),
                    "artifact_type": field("string", None, "category", "Recorded product type"),
                    "size_bytes": field("number", "byte", "workflow_result", "Retained size"),
                },
                rows,
            )
    return metadata, tables


def _manifest(path):
    root = path.absolute()
    if (root / "review").is_symlink():
        raise ValueError("Choose a review root without symlinks")
    reader = SecureReadRoot.open(root, approved_roots=[root]) if secure_read_primitives_available() else nullcontext()
    with reader as secured:
        raw = _reader_read_bytes(root, root / "review/workflow_manifest.json", maximum=MAX_BYTES, reader=secured)
    record = json.loads(raw.decode("utf8"), object_pairs_hook=_unique)
    if (
        not isinstance(record, dict)
        or record.get("version") != 1
        or record.get("status") not in ("complete", "completed")
    ):
        raise ValueError("Incomplete workflow is query-only. Supply a completed workflow")
    return record, hashlib.sha256(raw).hexdigest()


def review(path: Path, *, resources=True, spatial=False):
    if path.name in ("run.sqlite", "run.sqlite.gz") and path.parent.name == "review":
        path = path.parent.parent
    if not path.is_dir() or (path / "slice_manifest.json").exists() or (path / "review/slice_manifest.json").exists():
        raise ValueError("Supply the completed review root. Partial slices are query-only")
    manifest = None
    if (path / "review/workflow_manifest.json").exists():
        manifest, digest = _manifest(path)
        if manifest.get("sqlite") == "":
            if (path / "review/run.sqlite").exists():
                raise ValueError("Unexpected database next to summary-only workflow")
            metadata = {
                k: manifest[k]
                for k in ("workflow_type", "scenario_name", "status", "generated_utc", "review_schema_version")
            }
            metadata.update(
                schema="oel.review.workflow",
                role="workflow_result",
                availability="completed workflow",
                sha256=digest,
                queries=[],
            )
            return metadata, _metric_tables(workflow_summary_rows(manifest))
        if manifest.get("sqlite") != "review/run.sqlite":
            raise ValueError("Use a workflow with the standard review database")
    with ReviewWorkspace.open(path) as workspace:
        workspace.freeze_source()
        if workspace.has_live_wal():
            raise ValueError("Finish and checkpoint the review before planning")
        queries = []

        def query(sql):
            result = workspace.query(sql, max_rows=MAX_ROWS, max_vm_steps=1_500_000)
            if result.truncated:
                raise ValueError("Review query exceeds the 10000 row limit. Supply a smaller complete study")
            queries.append(dict(sql=sql, count=result.row_count))
            return result.rows

        with workspace.frozen_query_batch():
            columns = {k: {item["name"] for item in v} for k, v in workspace.table_columns().items()}
            if len({"run_metadata", "workflow_metadata"} & columns.keys()) != 1:
                raise ValueError("Expected one run or workflow review")
            metadata, tables = (
                _run(query, columns, resources=resources, spatial=spatial)
                if "run_metadata" in columns
                else _workflow(query, columns)
            )
            metadata.update(queries=queries, sha256=workspace.evidence_identity()["sha256"])
        if manifest is not None:
            if (
                any(
                    manifest[k] != metadata.get(k)
                    for k in ("status", "workflow_type", "scenario_name", "review_schema_version", "generated_utc")
                )
                or _manifest(path)[1] != digest
            ):
                raise ValueError("Workflow manifest no longer matches its review database")
            metadata["manifest_sha256"] = digest
        workspace.assert_source_unchanged()
    return metadata, tables
