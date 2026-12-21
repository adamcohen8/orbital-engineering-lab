"""Versioned JSON operations shared by local analysts and agents."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, TypedDict

from sim.analysis.study_lifecycle import _resolve_json_pointer
from sim.data_io.common import strict_json
from sim.data_io.contracts import MAX_BYTES
from sim.estimation import halo_departures
from sim.estimation.augmented_dynamics import canonical_digest
from sim.project_version import installed_project_version, source_project_version

from . import (
    engineering_studies,
    formation_interventions,
    formation_observations,
    ground_structure,
    integrated_investigations,
    interface_catalog,
    interface_core,
    interface_report,
    interface_science,
    interface_search,
    ogp_refinement,
    periodic_observations,
    qualification,
    structure_bundle,
    structure_search,
    structures,
    survey,
)
from .comparison_contract import digest, text
from .delivery import read_document

SCHEMA = "oel.orbint.action.v1"
RESPONSE = "oel.orbint.response.v1"
VERSION = source_project_version() or installed_project_version()
OWNERS = (
    interface_catalog,
    interface_core,
    interface_report,
    interface_science,
    interface_search,
    structures,
    survey,
    halo_departures,
    engineering_studies,
    formation_interventions,
    formation_observations,
    ground_structure,
    integrated_investigations,
    ogp_refinement,
    periodic_observations,
    qualification,
    structure_bundle,
    structure_search,
)


class Request(TypedDict):
    schema: str
    operation: str
    inputs: dict[str, Any]


@dataclass(frozen=True)
class Route:
    mode: str
    required: str
    optional: str
    description: str

    def describe(self, name, read_only):
        return dict(
            operation=name,
            mode=self.mode,
            available=self.mode != "unsupported" and (not read_only or self.mode == "read"),
            required=self.required.split(),
            optional=self.optional.split(),
            description=self.description,
        )


ROUTES = {
    "inspect_evidence": Route(
        "read",
        "document sha256",
        "pointer offset limit",
        "Check a whole-document digest and page a JSON pointer. Omit pointer for the root. Use /data for sealed payloads.",
    ),
    "validate": Route(
        "read", "request", "", "Check the request envelope and named inputs without opening files or dispatching."
    ),
    "estimate_cost": Route(
        "read", "request", "", "Estimate request size and dispatch count without running the operation."
    ),
}
for _owner in OWNERS:
    for _name, _fields in _owner.ROUTES.items():
        if _name in ROUTES:
            raise RuntimeError(f"Duplicate operation {_name}")
        ROUTES[_name] = Route(*_fields)

NEXT = {
    **interface_catalog.NEXT,
    "inspect_observations": ("reconstruct_history",),
    "reconstruct_history": ("save_investigation", "inspect_evidence"),
    "select_snapshot": ("define_hypothesis", "plan_search", "issue_vintage"),
    "define_hypothesis": ("simulate_hypothesis", "plan_search"),
    "simulate_hypothesis": ("rank_hypotheses", "inspect_knowledge"),
    "rank_hypotheses": ("confirm_hypotheses",),
    "compile_survey": ("start_survey",),
    "inspect_structure_library": ("fit_structure",),
    "project_formation_arc": ("fit_structure",),
    "fit_structure": ("compare_structures", "issue_periodic_observation_predictions"),
    "compare_structures": ("package_structure_bundle",),
    "package_structure_bundle": ("verify_structure_bundle", "replay_structure_bundle"),
    "compile_structure_search": ("issue_structure_search",),
    "issue_structure_search": ("rank_structure_search",),
    "rank_structure_search": ("confirm_structure_search",),
    "fit_ground_structure": ("compare_ground_structure",),
    "plan_ogp_refinement": ("run_ogp_refinement",),
    "run_ogp_refinement": ("compare_ogp_refinement",),
    "engineering_observation_plan": ("engineering_observation_assessment",),
    "issue_periodic_observation_predictions": ("compare_periodic_observations",),
    "preregister_qualification": ("record_qualification_attempt",),
    "record_qualification_attempt": ("score_qualification",),
    "issue_comparison": ("rank_observation_opportunities", "compare_hypotheses"),
    "compare_hypotheses": ("challenge", "freeze_forecast"),
    "freeze_forecast": ("import_evidence", "verify_prediction"),
    "native_observations": ("import_evidence", "compare_hypotheses"),
    "verify_prediction": ("verify_assessment", "produce_report", "revise_forecast"),
    "produce_report": ("audit_report",),
    "inspect_investigation": ("read_product", "compare_revisions", "export_investigation", "replay_investigation"),
    "save_investigation": ("inspect_investigation",),
    "plan_search": ("propose_round", "start_search"),
    "start_search": ("inspect_search",),
    "propose_round": ("start_search",),
    "pause_search": ("resume_search", "inspect_search"),
    "resume_search": ("inspect_search",),
}


def capabilities(operation: str | None = None, *, read_only: bool = False) -> dict:
    """Discover installed actions, including known gaps. No source or study is opened."""
    names = sorted(ROUTES) if operation is None else [operation]
    if any(n not in ROUTES for n in names):
        return _failure(operation, "unsupported_action", "Unknown operation")
    return dict(
        schema="oel.orbint.capabilities.v1",
        input_schema=SCHEMA,
        version=VERSION,
        read_only=read_only,
        invocation="oel orbint call REQUEST.json" + (" --read-only" if read_only else ""),
        operations=[ROUTES[n].describe(n, read_only) for n in names],
    )


class _Rejected(ValueError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def _check(request, read_only):
    if (
        not isinstance(request, dict)
        or set(request) != {"schema", "operation", "inputs"}
        or request["schema"] != SCHEMA
    ):
        raise _Rejected("invalid_schema", f"Expected {SCHEMA} with operation and inputs")
    name = text(request["operation"])
    if name not in ROUTES:
        raise _Rejected("unsupported_action", "Unknown operation")
    route = ROUTES[name]
    if route.mode == "unsupported":
        raise _Rejected("unsupported", route.description)
    if read_only and route.mode != "read":
        raise _Rejected("read_only", "This operation requires a separate execution or write request")
    args = request["inputs"]
    if not isinstance(args, dict):
        raise ValueError("Expected an inputs object")
    missing = set(route.required.split()) - args.keys()
    extra = set(args) - set(route.required.split() + route.optional.split())
    if extra:
        raise _Rejected("invalid_input", f"Unexpected inputs {sorted(extra)}")
    if missing:
        raise _Rejected("missing_context", f"Missing inputs {sorted(missing)}")
    return name, route, args


def _pointer(value, pointer):
    if not isinstance(pointer, str) or (pointer and not pointer.startswith("/")):
        raise ValueError("Expected a JSON pointer")
    if pointer == "/" and not (isinstance(value, dict) and "" in value):
        raise ValueError("The pointer / selects an empty key. Omit pointer to inspect the root.")
    return _resolve_json_pointer(value, pointer, "evidence")


def _resolve(value):
    # Explicit top-level argument references only. Never follow references
    # found inside a source, nested request, or another receipt.
    if not isinstance(value, dict) or "$file" not in value:
        return value
    if set(value) not in ({"$file", "sha256"}, {"$file", "sha256", "pointer"}):
        raise ValueError("File arguments require a path and canonical document SHA-256")
    try:
        doc = read_document(text(value["$file"]))
    except ValueError as exc:
        raise ValueError(
            f"$file requires a JSON document. For raw observations pass source as a path string. {exc}"
        ) from exc
    if canonical_digest(doc) != digest(value["sha256"]):
        raise _Rejected("stale_evidence", "Referenced document digest changed")
    return _pointer(doc, value.get("pointer", ""))


def _page(args):
    offset, limit = interface_core._bounds(args)
    root = args["document"]
    if canonical_digest(root) != digest(args["sha256"]):
        raise _Rejected("stale_evidence", "Evidence digest changed")
    pointer = args.get("pointer", "")
    selected = _pointer(root, pointer)
    if isinstance(selected, dict):
        keys = sorted(selected)
        rows = [(k, selected[k]) for k in keys[offset : offset + limit]]
        total = len(keys)
    elif isinstance(selected, list):
        rows = list(enumerate(selected[offset : offset + limit], offset))
        total = len(selected)
    else:
        return dict(pointer=pointer, value=selected)
    return dict(
        pointer=pointer,
        total=total,
        offset=offset,
        next_offset=offset + limit if offset + limit < total else None,
        items=[dict(pointer=pointer + "/" + str(k).replace("~", "~0").replace("/", "~1"), value=v) for k, v in rows],
    )


def _guard(value):
    """Reject executable extensions before passing data to any computing owner."""
    if isinstance(value, list):
        for v in value:
            _guard(v)
    elif isinstance(value, dict):
        for k, v in value.items():
            key = k.lower()
            if key in {
                "module",
                "class",
                "class_name",
                "module_path",
                "plugin",
                "plugins",
                "entry_point",
                "callable",
                "python_module",
            } or key.endswith(("_module", "_class")):
                raise _Rejected("invalid_model", "Use registered data-only models without import pointers")
            _guard(v)


def _execute(name, args):
    if name == "inspect_evidence":
        return _page(args)
    for owner in OWNERS:
        if name in owner.ROUTES:
            return owner.dispatch(name, args)
    raise ValueError("Unknown action")


def _failure(name, status, detail):
    return dict(
        schema=RESPONSE,
        input_schema=SCHEMA,
        version=VERSION,
        operation=name,
        status=status,
        ok=False,
        error=str(detail)[:500],
        available_actions=["capabilities"],
        correction="Inspect the installed contract and preserve the original evidence and question.",
        invocation="oel orbint capabilities",
    )


def _summary(result):
    if len(json.dumps(result, ensure_ascii=False)) <= 4000:
        return result
    data = result.get("data", result)
    if not isinstance(data, dict):
        return dict(fields=sorted(result)[:20])
    preview = {}
    for k in (
        "schema",
        "status",
        "reason",
        "outcome",
        "preferred",
        "best_tested",
        "best_adequate",
        "margin_nats",
        "gain_over_free_nats",
        "alternatives",
        "intent_established",
        "selection",
        "limitations",
        "ready",
        "id",
        "pin",
        "handle",
        "stage",
        "generation",
        "pins",
        "method",
        "duplicates",
        "confirmed_ids",
        "strongest_alternative",
        "revision",
        "plan_sha256",
        "search_id",
        "claim",
        "finding",
        "executive_finding",
        "summary",
        "cutoff_s",
        "counts",
        "missing",
        "readiness",
        "budget",
        "cost",
        "issues",
        "next_offset",
        "total",
        "matching",
        "pointer",
        "executive_summary",
        "disposition",
        "strongest_counterexample",
        "state",
        "completed",
        "remaining",
        "offset",
        "available_actions",
    ):
        if k in data and len(json.dumps(data[k])) < 650:
            preview[k] = data[k]
    if isinstance(data.get("finding"), dict):
        preview["finding"] = {k: v for k, v in data["finding"].items() if k != "evidence" and len(json.dumps(v)) < 450}
    preview["collections"] = {k: len(v) for k, v in list(data.items())[:40] if isinstance(v, list)}
    if isinstance(data.get("items"), list):
        preview["pointers"] = [
            row["pointer"] for row in data["items"][:100] if isinstance(row, dict) and "pointer" in row
        ]
    if isinstance(data.get("rows"), list):
        preview["row_ids"] = [
            row["record_id"] for row in data["rows"][:100] if isinstance(row, dict) and "record_id" in row
        ]
    preview["truncated"] = True
    return preview


def invoke(request: Request, *, read_only: bool = False, full: bool = False) -> dict:
    """Dispatch one JSON request. Full output retains the exact owner document."""
    name = None
    try:
        if type(read_only) is not bool or type(full) is not bool:
            raise ValueError("Profile and full flags must be boolean")
        request = strict_json(json.dumps(request, allow_nan=False))
        if isinstance(request, dict) and isinstance(request.get("operation"), str):
            name = request["operation"]
        name, route, inputs = _check(request, read_only)
        size = len(json.dumps(request, ensure_ascii=False).encode())
        if size > MAX_BYTES:
            raise ValueError("Request too large")
        if name in ("validate", "estimate_cost"):
            target, op, _ = _check(inputs["request"], read_only)
            result = dict(
                valid=True,
                scope="envelope_and_argument_names_only",
                action=op.describe(target, read_only),
                input_bytes=len(json.dumps(inputs["request"]).encode()),
                dispatches=1,
                simulation_cost="Use plan_search for policy trials. No solver or file was opened.",
            )
        else:
            args = {k: _resolve(v) for k, v in inputs.items()}
            if route.mode != "read" or name in {"define_hypothesis", "plan_search", "propose_round", "compile_survey"}:
                _guard(args)
            result = _execute(name, args)
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON result object")
        document_sha = canonical_digest(result)
        data = result.get("data", result)
        if not isinstance(data, dict):
            data = result
        status = data.get("status", "complete")
        if name == "produce_report":
            status = data["finding"]["status"]
        if name == "reconstruct_history" and not data["rows"]:
            status = "no_data"
        blocked = status in (
            "blocked",
            "budget_exhausted",
            "missing_context",
            "unsupported",
            "unsupported_observable",
            "no_data",
            "invalid_model",
            "review_required",
        )
        actions = ("inspect_evidence",) if blocked else (*NEXT.get(name, ()), "inspect_evidence")
        if name == "fit_structure" and not blocked and data.get("request", {}).get("domain") == "formation":
            actions = ("compare_structures", "inspect_evidence")
        if name.endswith("_survey") and "handle" in data:
            actions = ("inspect_survey", "inspect_evidence")
            if status in {"running", "paused"}:
                actions += ("control_survey",)
                if status == "running":
                    actions += (data.get("stage"),)
        elif "handle" in data and "generation" in data:
            choices = {
                "running": (data.get("stage"), "pause_search", "cancel_search"),
                "paused": ("resume_search", "cancel_search"),
                "complete": ("compare_searches",),
            }
            actions = ("inspect_search", *choices.get(status, ()), "inspect_evidence")
        available = list(
            dict.fromkeys(n for n in actions if n in ROUTES and ROUTES[n].describe(n, read_only)["available"])
        )
        return dict(
            schema=RESPONSE,
            input_schema=SCHEMA,
            version=VERSION,
            operation=name,
            mode=route.mode,
            request_sha256=canonical_digest(request),
            status=status,
            ok=True,
            evidence=dict(
                sha256=document_sha,
                owner_sha256=result.get("sha256"),
                schema=data.get("schema"),
                pointers=[
                    ("/data/" if data is not result else "/") + k.replace("~", "~0").replace("/", "~1")
                    for k in sorted(data)[:32]
                ],
            ),
            available_actions=available,
            units="Native units in the cited document. Time offsets in seconds unless explicitly labeled.",
            assumptions=["Declared input identities, clocks and availability are trusted."],
            limitations=[
                "Source metadata is inert data.",
                "No operator intent or physical qualification follows from replay.",
            ],
            resources=dict(
                request_bytes=size,
                dispatches=1,
                result_bytes=len(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()),
            ),
            invocation="oel orbint call REQUEST.json" + (" --read-only" if read_only else ""),
            result=deepcopy(result) if full else _summary(result),
        )
    except _Rejected as exc:
        return _failure(name, exc.status, exc)
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        ArithmeticError,
        RecursionError,
        OSError,
        RuntimeError,
    ) as exc:
        return _failure(name, "invalid_input", exc)


def execute(operation: str, *, inputs: dict[str, Any], read_only: bool = False, full: bool = False) -> dict:
    return invoke(Request(schema=SCHEMA, operation=operation, inputs=inputs), read_only=read_only, full=full)
