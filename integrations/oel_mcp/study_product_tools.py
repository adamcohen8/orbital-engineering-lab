"""Materialize and verify public study products using the domain owners."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from integrations.oel_mcp.contracts import ToolContract, handling_properties, object_schema
from integrations.oel_mcp.execution import cancellation_callback, secure_staged_file
from integrations.oel_mcp.public_registry import APPROVAL_SCHEMA
from sim.analysis import schedule_power_study as power_study
from sim.analysis.mission_scheduling_sources import MissionSchedulingSourcePlan
from sim.analysis.orbit_bound_sources import directed_link_config_from_mapping, write_orbit_bound_link
from sim.analysis.orbit_history_product import export_orbit_history_product, verify_orbit_history_product
from sim.analysis.spacecraft_power import SpacecraftPowerProblem
from sim.review.evidence_capsule import materialize_evidence
from sim.study import MAX_STUDY_STEPS, StudyClaims, StudyPlan, StudyRequest, build_study_bundle, inspect_study_bundle

PATH = {"type": "string", "minLength": 1, "maxLength": 2048}
KIND = {"type": "string", "enum": ["schedule", "source_schedule", "orbit_bound"]}
MAX_FILE = 16 * 1024 * 1024
MAX_TOTAL = 48 * 1024 * 1024
MAX_ENTRIES = 200
MAX_HISTORY_SAMPLES = 10_000


def _contract(name, title, description, properties, required, *, writes, executes, api=None, limits=None):
    return ToolContract(
        tool_id=f"oel.study.{name}.v1",
        title=title,
        description=description,
        risk_class="R2_execute" if executes else "R1_write",
        oel_api=api or ("sim.analysis.schedule_power_study" if executes else "sim.study.build_study_bundle"),
        maturity="experimental",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("study_evidence",),
        writes=writes,
        executes=executes,
        input_schema=object_schema(
            handling_properties({**properties, "approval": APPROVAL_SCHEMA}),
            required=(*required, "approval", "handling"),
        ),
        result_schema=object_schema(
            {
                "product_dir": PATH,
                "verification": {"type": "object"},
                "artifacts": {"type": "array", "items": object_schema({"path": PATH}, required=("path",))},
            },
            required=("product_dir", "verification"),
        ),
        limits={"max_input_bytes": MAX_TOTAL, "max_file_bytes": MAX_FILE, "max_entries": MAX_ENTRIES, **(limits or {})},
    )


CONTRACTS = (
    _contract(
        "build_bundle",
        "Build a study bundle",
        "Bind a request, plan, claims and completed evidence to a new verified study bundle.",
        {
            "request_path": PATH,
            "plan_path": PATH,
            "claims_path": PATH,
            "output_dir": PATH,
            "evidence": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_STUDY_STEPS,
                "items": object_schema({"step_id": {"type": "string"}, "path": PATH}, required=("step_id", "path")),
            },
        },
        ("request_path", "plan_path", "claims_path", "output_dir", "evidence"),
        writes=True,
        executes=False,
    ),
    _contract(
        "build_schedule_power",
        "Build a schedule and power study",
        "Compute a spacecraft power study from a retained schedule, collection/link sources, or a shared orbit-history product.",
        {
            "kind": KIND,
            "study_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "title": {"type": "string", "minLength": 1, "maxLength": 256},
            "problem_path": PATH,
            "schedule_dir": PATH,
            "history_path": PATH,
            "source_plan_path": PATH,
            "orbit_history_dir": PATH,
            "base_dir": PATH,
            "output_dir": PATH,
            "schedule_epoch_jd_utc": {"type": "number"},
            "observation_load_w": {"type": "number", "minimum": 0},
            "downlink_load_w": {"type": "number", "minimum": 0},
        },
        ("kind", "problem_path", "output_dir", "observation_load_w", "downlink_load_w"),
        writes=True,
        executes=True,
    ),
    _contract(
        "review_schedule_power",
        "Verify a schedule and power study",
        "Replay the retained domain evidence for a schedule, source-schedule, or orbit-bound power study.",
        {"kind": KIND, "product_dir": PATH},
        ("kind", "product_dir"),
        writes=False,
        executes=True,
    ),
    ToolContract(
        tool_id="oel.study.validate_documents.v1",
        title="Validate study documents",
        description="Normalize a study request, optionally bind a plan and validate its claims.",
        risk_class="R0_read",
        oel_api="sim.study",
        maturity="experimental",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("study_evidence",),
        writes=False,
        input_schema=object_schema(
            handling_properties({"request_path": PATH, "plan_path": PATH, "claims_path": PATH}),
            required=("request_path", "handling"),
        ),
        result_schema=object_schema(
            {key: {"type": "object"} for key in ("request", "plan", "claims")}, required=("request",)
        ),
        limits={"max_file_bytes": MAX_FILE, "max_input_bytes": MAX_TOTAL},
    ),
    _contract(
        "export_orbit_history",
        "Export a retained ECI orbit history",
        "Export one object's exact samples from a completed review store with configuration and database receipts.",
        {"completed_run": PATH, "object_id": PATH, "output_dir": PATH},
        ("completed_run", "object_id", "output_dir"),
        writes=True,
        executes=False,
        api="sim.analysis.orbit_history_product.export_orbit_history_product",
        limits={"max_history_samples": MAX_HISTORY_SAMPLES},
    ),
    _contract(
        "build_orbit_bound_link",
        "Build an orbit-bound ground link",
        "Evaluate a directed communications link over an inclusive sample interval in a retained ECI orbit history.",
        {
            "orbit_history_dir": PATH,
            "config_path": PATH,
            "output_dir": PATH,
            "station_latitude_deg": {"type": "number", "minimum": -90, "maximum": 90},
            "station_longitude_deg": {"type": "number", "minimum": -180, "maximum": 180},
            "station_height_km": {"type": "number"},
            "first_sample_index": {"type": "integer", "minimum": 0},
            "last_sample_index": {"type": "integer", "minimum": 1},
        },
        (
            "orbit_history_dir",
            "config_path",
            "output_dir",
            "station_latitude_deg",
            "station_longitude_deg",
            "station_height_km",
            "first_sample_index",
            "last_sample_index",
        ),
        writes=True,
        executes=True,
        api="sim.analysis.orbit_bound_sources.write_orbit_bound_link",
        limits={"max_history_samples": MAX_HISTORY_SAMPLES},
    ),
)

REVIEW = {
    "schedule": power_study.inspect_schedule_power_study,
    "source_schedule": power_study.inspect_source_schedule_power_study,
    "orbit_bound": power_study.inspect_orbit_bound_source_study,
}


class _Inputs:
    """Copy bounded, authorized source bytes before calling path-based producers."""

    def __init__(self, policy, scratch):
        self.policy = policy
        self.scratch = scratch
        self.size = 0
        self.count = 0

    def _count_entry(self):
        self.count += 1
        if self.count > MAX_ENTRIES:
            raise ValueError("Study inputs exceed the entry-count budget.")

    def _account_bytes(self, size):
        if size < 0 or self.size + size > MAX_TOTAL:
            raise ValueError("Study inputs exceed the aggregate byte budget.")
        self.size += size

    def read(self, path):
        self._count_entry()
        _, data = self.policy.read_authorized_bytes(path, maximum=min(MAX_FILE, MAX_TOTAL - self.size))
        self._account_bytes(len(data))
        return data

    def copy_tree(self, source, destination):
        """Keep the exact inventory so domain replay can check unexpected entries."""
        with self.policy.retain_read_root(source) as (_, reader):
            pending = [Path(".")]
            while pending:
                relative = pending.pop()
                (destination / relative).mkdir()
                with reader.open_directory(relative) as descriptor, os.scandir(descriptor) as entries:
                    for entry in entries:
                        self._count_entry()
                        child = relative / entry.name
                        mode = reader.entry_stat(child).st_mode
                        if stat.S_ISDIR(mode):
                            pending.append(child)
                        elif stat.S_ISREG(mode):
                            data = reader.read_bytes(child, max_bytes=min(MAX_FILE, MAX_TOTAL - self.size))
                            self._account_bytes(len(data))
                            (destination / child).write_bytes(data)
                        else:
                            raise ValueError("Study products require regular files and directories.")
        return destination

    def capture_review_store(self, source):
        # Keep the original main and WAL bytes for the domain owner's own
        # snapshot and source digest. SHM is a transient index rebuilt locally.
        target = self.scratch / "run"
        review = target / "review"
        review.mkdir(parents=True)
        (target / "effective_config.json").write_bytes(self.read(Path(source) / "effective_config.json"))
        with self.policy.retain_read_root(Path(source) / "review") as (_, reader):

            def version(name):
                try:
                    entry = reader.entry_stat(name)
                except FileNotFoundError:
                    return None
                return (entry.st_dev, entry.st_ino, entry.st_size, entry.st_ctime_ns, entry.st_mtime_ns)

            names = ("run.sqlite", "run.sqlite-wal", "run.sqlite-journal")
            before = {name: version(name) for name in names}
            if before["run.sqlite-journal"] is not None:
                raise ValueError("Complete the review database transaction before export.")
            copying = (
                ("run.sqlite", "run.sqlite-wal") if before["run.sqlite"] else ("evidence_capsule.json", "run.sqlite.gz")
            )
            for name in copying:
                if name in before and before[name] is None:
                    continue
                self._count_entry()
                data = reader.read_bytes(name, max_bytes=min(MAX_FILE, MAX_TOTAL - self.size))
                self._account_bytes(len(data))
                (review / name).write_bytes(data)
            if any(before[name] != version(name) for name in names):
                raise ValueError("The completed review database changed while preparing the export.")
        database = review / "run.sqlite"
        if not database.exists():
            with materialize_evidence(database, prefer_capsule=True, max_original_bytes=MAX_FILE) as hydrated:
                data = hydrated.read_bytes()
                # Hydration expands the retained capsule into the SQLite input
                # consumed by the producer. Count the expanded bytes too so a
                # bounded approval cannot be bypassed with a highly compressed
                # capsule whose source is small but whose effective database is
                # large.
                self._account_bytes(len(data))
                database.write_bytes(data)
        return target

    def power_args(self, args):
        kind = args["kind"]
        fields = {
            "schedule_dir",
            "history_path",
            "source_plan_path",
            "orbit_history_dir",
            "schedule_epoch_jd_utc",
            "base_dir",
        }
        required = {
            "schedule": {"schedule_dir", "history_path", "schedule_epoch_jd_utc"},
            "source_schedule": {"source_plan_path", "history_path"},
            "orbit_bound": {"source_plan_path", "orbit_history_dir"},
        }[kind]
        present = fields.intersection(args)
        if present - ({"base_dir"} if kind != "schedule" else set()) != required:
            raise ValueError(f"{kind} requires the following source fields: {', '.join(sorted(required))}.")
        problem = SpacecraftPowerProblem.from_mapping(json.loads(self.read(args["problem_path"])))
        _check_power_budget(problem)
        kwargs = {
            "problem": problem,
            "study_id": args.get("study_id"),
            "title": args.get("title"),
            "observation_load_w": args["observation_load_w"],
            "downlink_load_w": args["downlink_load_w"],
        }
        if kind != "orbit_bound":
            kwargs["history"] = json.loads(self.read(args["history_path"]))
        if kind == "schedule":
            kwargs["schedule_dir"] = self.copy_tree(args["schedule_dir"], self.scratch / "schedule")
            kwargs["schedule_epoch_jd_utc"] = args["schedule_epoch_jd_utc"]
            return kwargs
        if kind == "orbit_bound":
            kwargs["orbit_history_dir"] = self.copy_tree(args["orbit_history_dir"], self.scratch / "orbit")

        plan = MissionSchedulingSourcePlan.from_mapping(json.loads(self.read(args["source_plan_path"]))).to_dict()
        base = Path(args.get("base_dir", Path(args["source_plan_path"]).parent))
        for index, item in enumerate(plan["collection_sources"]):
            dest = self.scratch / f"collection-{index}.json"
            dest.write_bytes(self.read(base / item["path"]))
            item["path"] = dest.name
        for index, item in enumerate(plan["link_sources"]):
            dest = self.copy_tree(base / item["path"], self.scratch / f"link-{index}")
            item["path"] = dest.name
        return {**kwargs, "source_plan": plan, "base_dir": self.scratch}


def _check_power_budget(problem):
    count = math.ceil((problem.horizon_end_s - problem.horizon_start_s) / problem.integration_step_s) + 1
    if count > 10_000 or problem.transition_max_iterations > 100:
        raise ValueError("Spacecraft power problem exceeds the MCP integration budget.")


def dispatch(self, contract, arguments, *, cancel_event=None, progress=None):
    def operation():
        check = cancellation_callback(cancel_event)
        check()
        with TemporaryDirectory(prefix="oel-study-input-") as temporary:
            inputs = _Inputs(self.path_policy, Path(temporary))
            if contract.tool_id == "oel.study.validate_documents.v1":
                if "claims_path" in arguments and "plan_path" not in arguments:
                    raise ValueError("Supply the bound plan when validating study claims.")
                request = StudyRequest.from_mapping(json.loads(inputs.read(arguments["request_path"])))
                documents = {"request": request.to_dict()}
                if "plan_path" in arguments:
                    plan = StudyPlan.from_mapping(json.loads(inputs.read(arguments["plan_path"])), request)
                    documents["plan"] = plan.to_dict()
                    if "claims_path" in arguments:
                        claims = StudyClaims.from_mapping(
                            json.loads(inputs.read(arguments["claims_path"])), request, plan
                        )
                        documents["claims"] = claims.to_dict()
                return documents
            if contract.tool_id == "oel.study.review_schedule_power.v1":
                kind = arguments["kind"]
                product = inputs.copy_tree(arguments["product_dir"], inputs.scratch / "study")
                power_root = {
                    "schedule": product,
                    "source_schedule": product / "schedule_power_study",
                    "orbit_bound": product / "source_study" / "schedule_power_study",
                }[kind]
                _check_power_budget(
                    SpacecraftPowerProblem.from_mapping(
                        json.loads((power_root / "power" / "normalized_problem.json").read_bytes())
                    )
                )
                self._enforce_approval_resource_ceiling({"input_bytes": inputs.size, "input_entries": inputs.count})
                verification = REVIEW[kind](product)
                return {"product_dir": arguments["product_dir"], "verification": verification}
            output = self.path_policy.resolve_write(arguments["output_dir"])
            work = {"output_bytes": 0, "output_file_count": 0}
            if contract.tool_id == "oel.study.export_orbit_history.v1":
                run = inputs.capture_review_store(arguments["completed_run"])
                database = run / "review/run.sqlite"
                with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
                    samples = connection.execute("SELECT COUNT(*) FROM time_samples").fetchone()[0]
                    object_samples = connection.execute(
                        "SELECT COUNT(*) FROM object_state WHERE object_id = ?", (arguments["object_id"],)
                    ).fetchone()[0]
                if max(samples, object_samples) > MAX_HISTORY_SAMPLES:
                    raise ValueError("Review history exceeds the study sample budget.")
                work["sample_count"] = max(samples, object_samples)

                def produce(destination):
                    return export_orbit_history_product(run, object_id=arguments["object_id"], output_dir=destination)
            elif contract.tool_id == "oel.study.build_orbit_bound_link.v1":
                orbit = inputs.copy_tree(arguments["orbit_history_dir"], inputs.scratch / "orbit")
                _, history = verify_orbit_history_product(orbit)
                first, last = arguments["first_sample_index"], arguments["last_sample_index"]
                if not 0 <= first < last < history.times_s.size:
                    raise ValueError("Select at least two retained samples within the orbit history.")
                if last - first + 1 > MAX_HISTORY_SAMPLES:
                    raise ValueError("Link interval exceeds the study sample budget.")
                config = directed_link_config_from_mapping(json.loads(inputs.read(arguments["config_path"])))
                station = {
                    key: arguments[key]
                    for key in ("station_latitude_deg", "station_longitude_deg", "station_height_km")
                }
                work["sample_count"] = last - first + 1

                def produce(destination):
                    return write_orbit_bound_link(
                        config, history, **station, sample_indices=range(first, last + 1), output_dir=destination
                    )
            elif contract.tool_id == "oel.study.build_bundle.v1":
                documents = [
                    json.loads(inputs.read(arguments[field])) for field in ("request_path", "plan_path", "claims_path")
                ]
                sources = {}
                for index, row in enumerate(arguments["evidence"]):
                    if row["step_id"] in sources:
                        raise ValueError("Duplicate study evidence step.")
                    dest = inputs.scratch / f"evidence-{index}.json"
                    dest.write_bytes(inputs.read(row["path"]))
                    sources[row["step_id"]] = dest

                def produce(destination):
                    bundle = build_study_bundle(*documents, sources, destination)
                    return inspect_study_bundle(bundle.output_dir)
            else:
                kwargs = inputs.power_args(arguments)
                build = {
                    "schedule": power_study.build_schedule_power_study,
                    "source_schedule": power_study.build_source_schedule_power_study,
                    "orbit_bound": power_study.build_orbit_bound_source_study,
                }[arguments["kind"]]

                def produce(destination):
                    return build(output_dir=destination, **kwargs)

            self._enforce_approval_resource_ceiling({"input_bytes": inputs.size, "input_entries": inputs.count, **work})
            check()
            with secure_staged_file(self.path_policy, output, active_opid=self.active_operation_id) as (
                tx,
                destination,
            ):
                verification = tx.rewrite(produce(destination))
                # The durable operation ledger verifies each published file on
                # retry. A directory alone cannot identify a retained product.
                artifacts = [
                    {"path": str(output / child.relative_to(destination))}
                    for child in sorted(destination.rglob("*"))
                    if child.is_file()
                ]
                check()
            return {"product_dir": str(output), "verification": verification, "artifacts": artifacts}

    return self._envelope(contract=contract, arguments=arguments, operation=operation)
