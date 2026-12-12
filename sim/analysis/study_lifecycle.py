"""Transport-neutral, content-bound study records over completed OEL evidence."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from sim.analysis.study_assertions import (
    ASSERTION_SCOPES,
    StudyAssertionError,
    evaluate_claim_assertions,
    normalize_assertion,
)
from sim.analysis.study_graph import (
    CAPABILITY_GRAPH_CONTRACTS,
    CapabilityGraphError,
    capability_outcome_class,
    supported_outcome_statuses,
    validate_capability_graph,
    validate_semantic_dependencies,
)
from sim.data_io.common import strict_json
from sim.utils.io import SafeReadError, read_regular_file_nofollow

STUDY_REQUEST_SCHEMA = "oel.study_request.v1"
STUDY_PLAN_SCHEMA = "oel.study_plan.v1"
STUDY_RUN_SCHEMA = "oel.study_run.v1"
STUDY_EVIDENCE_SCHEMA = "oel.study_evidence.v1"
STUDY_CLAIMS_SCHEMA = "oel.study_claims.v1"
STUDY_RECEIPT_SCHEMA = "oel.study_receipt.v1"
STUDY_VERIFICATION_SCHEMA = "oel.study_verification.v1"
STUDY_COMPARISON_SCHEMA = "oel.study_comparison.v1"

MAX_STUDY_STEPS = 12
MAX_STUDY_EVIDENCE_BYTES = 16 * 1024 * 1024
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_.-]{2,127}$")
_STEP_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_VALIDATION_LEVELS = {f"VC-{index}" for index in range(5)}
_VALIDATION_RANK = {f"VC-{index}": index for index in range(5)}
_RESOURCE_PROFILES = {"off", "laptop-safe", "standard"}

CAPABILITY_CONTRACTS: dict[str, dict[str, Any]] = {
    "constellation_design": {
        "analysis_interface": "python -m sim.constellation_design solve",
        "evidence_schema": "oel.constellation_design_evidence.v1",
        "accepted_statuses": ("complete",),
        "max_validation_level": "VC-1",
    },
    "conjunction_assessment": {
        "analysis_interface": "python -m sim.conjunction assess",
        "evidence_schema": "oel.conjunction_assessment_evidence.v1",
        "accepted_statuses": ("completed",),
        "max_validation_level": "VC-1",
    },
    "mission_scheduling": {
        "analysis_interface": "python -m sim.mission_scheduling solve",
        "evidence_schema": "oel.mission_scheduling_evidence.v1",
        "accepted_statuses": ("complete",),
        "max_validation_level": "VC-1",
    },
    "orbit_lifetime": {
        "analysis_interface": "python -m sim.orbit_lifetime analyze",
        "evidence_schema": "oel.orbit_lifetime_evidence.v1",
        "accepted_statuses": ("completed",),
        "max_validation_level": "VC-1",
    },
    "spacecraft_power": {
        "analysis_interface": "python -m sim.spacecraft_power analyze",
        "evidence_schema": "oel.spacecraft_power_evidence.v1",
        "accepted_statuses": ("completed",),
        "max_validation_level": "VC-1",
    },
    "scheduled_resources": {
        "analysis_interface": "oel study execute (scheduled_resources step)",
        "evidence_schema": "oel.scheduled_resources_evidence.v1",
        "accepted_statuses": ("completed",),
        "max_validation_level": "VC-1",
    },
    "trajectory_targeting": {
        "analysis_interface": "python -m sim.trajectory_design solve",
        "evidence_schema": "oel.trajectory_targeting_evidence.v1",
        "accepted_statuses": ("converged",),
        "max_validation_level": "VC-1",
    },
    "aero_pass": {
        "analysis_interface": "oel study execute (aero_pass step)",
        "evidence_schema": "oel.aero_pass_evidence.v1",
        "accepted_statuses": ("completed",),
        "max_validation_level": "VC-1",
    },
    "aero_comparison": {
        "analysis_interface": "oel study execute (aero_comparison step)",
        "evidence_schema": "oel.aero_comparison_evidence.v1",
        "accepted_statuses": ("completed",),
        "max_validation_level": "VC-1",
    },
}

# Keep the v1 transport contract stable while exposing the richer product and
# outcome semantics to planners, runners, and discovery surfaces.  These
# fields are metadata only and are intentionally absent from serialized v1
# request/plan records.
for _capability_name, _graph_contract in CAPABILITY_GRAPH_CONTRACTS.items():
    _portable_graph_contract = dict(_graph_contract)
    _portable_graph_contract["dependency_rules"] = [
        item.to_dict() if hasattr(item, "to_dict") else dict(item)
        for item in _graph_contract.get("dependency_rules", ())
    ]
    CAPABILITY_CONTRACTS[_capability_name].update(_portable_graph_contract)

_REQUEST_FILE = "study_request.json"
_PLAN_FILE = "study_plan.json"
_RUN_FILE = "study_run.json"
_EVIDENCE_FILE = "study_evidence.json"
_CLAIMS_FILE = "study_claims.json"
_RECEIPT_FILE = "study_receipt.json"
_ROOT_RECORD_FILES = (_REQUEST_FILE, _PLAN_FILE, _RUN_FILE, _EVIDENCE_FILE, _CLAIMS_FILE)
_ALL_ROOT_FILES = (*_ROOT_RECORD_FILES, _RECEIPT_FILE)


class StudyLifecycleError(ValueError):
    """Raised when a study record, bundle, citation, or receipt is invalid."""


def _reject_constant(value: str) -> None:
    raise StudyLifecycleError(f"Non-finite JSON constant is not allowed: {value}.")


def _clone(value: Any) -> Any:
    try:
        return json.loads(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False),
            parse_constant=_reject_constant,
        )
    except (TypeError, ValueError) as exc:
        raise StudyLifecycleError(f"Study records must contain finite JSON-compatible values: {exc}") from exc


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise StudyLifecycleError(f"Study records must contain finite JSON-compatible values: {exc}") from exc


def _semantic_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _bytes_sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise StudyLifecycleError(f"{field} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise StudyLifecycleError(f"{field} must be a non-empty string.")
    return normalized


def _identifier(value: Any, field: str, *, step: bool = False) -> str:
    normalized = _required_text(value, field)
    pattern = _STEP_IDENTIFIER if step else _IDENTIFIER
    if pattern.fullmatch(normalized) is None:
        raise StudyLifecycleError(f"{field} has an invalid portable identifier: {normalized!r}.")
    return normalized


def _digest_or_auto(value: Any, field: str) -> str:
    normalized = _required_text(value, field).lower()
    if normalized != "auto" and _SHA256.fullmatch(normalized) is None:
        raise StudyLifecycleError(f"{field} must be 'auto' or a lowercase SHA-256 digest.")
    return normalized


def _object(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise StudyLifecycleError(f"{field} must be a JSON object.")
    return dict(value)


def _exact_keys(value: Mapping[str, Any], *, required: set[str], field: str) -> None:
    actual = set(value)
    missing = sorted(required - actual)
    unknown = sorted(actual - required)
    if missing:
        raise StudyLifecycleError(f"{field} is missing required fields: {', '.join(missing)}.")
    if unknown:
        raise StudyLifecycleError(f"{field} contains unknown fields: {', '.join(unknown)}.")


def _string_list(value: Any, field: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list):
        raise StudyLifecycleError(f"{field} must be a JSON array.")
    normalized = [_required_text(item, f"{field} item") for item in value]
    if not allow_empty and not normalized:
        raise StudyLifecycleError(f"{field} must not be empty.")
    if len(normalized) != len(set(normalized)):
        raise StudyLifecycleError(f"{field} must not contain duplicates.")
    return normalized


def _normalize_request(value: Mapping[str, Any]) -> dict[str, Any]:
    raw = _object(value, "study request")
    fields = {
        "schema_version",
        "study_id",
        "title",
        "question",
        "capabilities",
        "assumptions",
        "clarifications",
        "context",
        "fidelity",
        "acceptance_criteria",
    }
    _exact_keys(raw, required=fields, field="study request")
    if raw["schema_version"] != STUDY_REQUEST_SCHEMA:
        raise StudyLifecycleError(f"Unsupported study-request schema: {raw['schema_version']!r}.")
    capabilities = sorted(_string_list(raw["capabilities"], "capabilities"))
    unknown_capabilities = sorted(set(capabilities) - set(CAPABILITY_CONTRACTS))
    if unknown_capabilities:
        raise StudyLifecycleError(f"Unsupported study capabilities: {', '.join(unknown_capabilities)}.")
    assumptions = sorted(_string_list(raw["assumptions"], "assumptions"))
    clarifications_raw = raw["clarifications"]
    if not isinstance(clarifications_raw, list):
        raise StudyLifecycleError("clarifications must be a JSON array.")
    clarifications: list[dict[str, str]] = []
    for index, item in enumerate(clarifications_raw):
        clarification = _object(item, f"clarifications[{index}]")
        _exact_keys(clarification, required={"question", "resolution"}, field=f"clarifications[{index}]")
        clarifications.append(
            {
                "question": _required_text(clarification["question"], "clarification question"),
                "resolution": _required_text(clarification["resolution"], "clarification resolution"),
            }
        )
    context = _object(raw["context"], "context")
    _exact_keys(context, required={"epoch", "time_system", "frame", "units"}, field="context")
    normalized_context = {key: _required_text(context[key], f"context.{key}") for key in sorted(context)}
    fidelity = _object(raw["fidelity"], "fidelity")
    _exact_keys(fidelity, required={"level", "description"}, field="fidelity")
    normalized_fidelity = {
        "level": _required_text(fidelity["level"], "fidelity.level"),
        "description": _required_text(fidelity["description"], "fidelity.description"),
    }
    criteria_raw = raw["acceptance_criteria"]
    if not isinstance(criteria_raw, list) or not criteria_raw:
        raise StudyLifecycleError("acceptance_criteria must be a non-empty JSON array.")
    criteria: list[dict[str, str]] = []
    for index, item in enumerate(criteria_raw):
        criterion = _object(item, f"acceptance_criteria[{index}]")
        _exact_keys(
            criterion,
            required={"criterion_id", "description"},
            field=f"acceptance_criteria[{index}]",
        )
        criteria.append(
            {
                "criterion_id": _identifier(criterion["criterion_id"], "criterion_id", step=True),
                "description": _required_text(criterion["description"], "criterion description"),
            }
        )
    criterion_ids = [item["criterion_id"] for item in criteria]
    if len(criterion_ids) != len(set(criterion_ids)):
        raise StudyLifecycleError("acceptance_criteria criterion_id values must be unique.")
    return {
        "schema_version": STUDY_REQUEST_SCHEMA,
        "study_id": _identifier(raw["study_id"], "study_id"),
        "title": _required_text(raw["title"], "title"),
        "question": _required_text(raw["question"], "question"),
        "capabilities": capabilities,
        "assumptions": assumptions,
        "clarifications": sorted(clarifications, key=lambda item: (item["question"], item["resolution"])),
        "context": normalized_context,
        "fidelity": normalized_fidelity,
        "acceptance_criteria": sorted(criteria, key=lambda item: item["criterion_id"]),
    }


def _normalize_plan(value: Mapping[str, Any], request: Mapping[str, Any]) -> dict[str, Any]:
    raw = _object(value, "study plan")
    fields = {"schema_version", "study_id", "request_sha256", "resource_profile", "steps"}
    _exact_keys(raw, required=fields, field="study plan")
    if raw["schema_version"] != STUDY_PLAN_SCHEMA:
        raise StudyLifecycleError(f"Unsupported study-plan schema: {raw['schema_version']!r}.")
    if raw["study_id"] != request["study_id"]:
        raise StudyLifecycleError("Study plan study_id does not match the request.")
    request_sha256 = _semantic_sha256(request)
    declared_request_sha256 = _digest_or_auto(raw["request_sha256"], "request_sha256")
    if declared_request_sha256 not in {"auto", request_sha256}:
        raise StudyLifecycleError("Study plan request_sha256 does not match the normalized request.")
    profile = _required_text(raw["resource_profile"], "resource_profile")
    if profile not in _RESOURCE_PROFILES:
        raise StudyLifecycleError(f"resource_profile must be one of: {', '.join(sorted(_RESOURCE_PROFILES))}.")
    steps_raw = raw["steps"]
    if not isinstance(steps_raw, list) or not steps_raw:
        raise StudyLifecycleError("steps must be a non-empty JSON array.")
    if len(steps_raw) > MAX_STUDY_STEPS:
        raise StudyLifecycleError(f"A public study plan supports at most {MAX_STUDY_STEPS} steps.")
    criterion_ids = {item["criterion_id"] for item in request["acceptance_criteria"]}
    steps: list[dict[str, Any]] = []
    for index, item in enumerate(steps_raw):
        step = _object(item, f"steps[{index}]")
        step_fields = {
            "step_id",
            "capability",
            "analysis_interface",
            "expected_evidence_schema",
            "depends_on",
            "acceptance_criterion_ids",
        }
        _exact_keys(step, required=step_fields, field=f"steps[{index}]")
        capability = _required_text(step["capability"], "step capability")
        if capability not in CAPABILITY_CONTRACTS:
            raise StudyLifecycleError(f"Unsupported step capability: {capability!r}.")
        if capability not in request["capabilities"]:
            raise StudyLifecycleError(f"Plan step capability {capability!r} is not requested.")
        contract = CAPABILITY_CONTRACTS[capability]
        interface = _required_text(step["analysis_interface"], "analysis_interface")
        if interface != contract["analysis_interface"]:
            raise StudyLifecycleError(f"Plan step {step['step_id']!r} does not use the registered interface.")
        evidence_schema = _required_text(step["expected_evidence_schema"], "expected_evidence_schema")
        if evidence_schema != contract["evidence_schema"]:
            raise StudyLifecycleError(f"Plan step {step['step_id']!r} has the wrong evidence schema.")
        covered = sorted(_string_list(step["acceptance_criterion_ids"], "acceptance_criterion_ids"))
        unknown_criteria = sorted(set(covered) - criterion_ids)
        if unknown_criteria:
            raise StudyLifecycleError(f"Plan step cites unknown criteria: {', '.join(unknown_criteria)}.")
        steps.append(
            {
                "step_id": _identifier(step["step_id"], "step_id", step=True),
                "capability": capability,
                "analysis_interface": interface,
                "expected_evidence_schema": evidence_schema,
                "depends_on": sorted(_string_list(step["depends_on"], "depends_on", allow_empty=True)),
                "acceptance_criterion_ids": covered,
            }
        )
    step_ids = [item["step_id"] for item in steps]
    if len(step_ids) != len(set(step_ids)):
        raise StudyLifecycleError("Study plan step_id values must be unique.")
    known_steps = set(step_ids)
    for step in steps:
        unknown_dependencies = sorted(set(step["depends_on"]) - known_steps)
        if unknown_dependencies:
            raise StudyLifecycleError(
                f"Plan step {step['step_id']!r} has unknown dependencies: {', '.join(unknown_dependencies)}."
            )
        if step["step_id"] in step["depends_on"]:
            raise StudyLifecycleError(f"Plan step {step['step_id']!r} cannot depend on itself.")
    pending = {item["step_id"]: set(item["depends_on"]) for item in steps}
    resolved: set[str] = set()
    while pending:
        ready = sorted(step_id for step_id, dependencies in pending.items() if dependencies <= resolved)
        if not ready:
            raise StudyLifecycleError("Study plan dependencies contain a cycle.")
        for step_id in ready:
            resolved.add(step_id)
            pending.pop(step_id)
    try:
        validate_capability_graph(
            steps,
            requested_capabilities=sorted(request["capabilities"]),
            contract_catalog=CAPABILITY_CONTRACTS,
        )
    except CapabilityGraphError as exc:
        raise StudyLifecycleError(str(exc)) from exc
    planned_capabilities = {item["capability"] for item in steps}
    if planned_capabilities != set(request["capabilities"]):
        raise StudyLifecycleError("Every requested capability must appear in the study plan.")
    covered_criteria = {criterion for item in steps for criterion in item["acceptance_criterion_ids"]}
    if covered_criteria != criterion_ids:
        missing = sorted(criterion_ids - covered_criteria)
        raise StudyLifecycleError(f"Study plan does not cover every acceptance criterion: {', '.join(missing)}.")
    return {
        "schema_version": STUDY_PLAN_SCHEMA,
        "study_id": request["study_id"],
        "request_sha256": request_sha256,
        "resource_profile": profile,
        "steps": sorted(steps, key=lambda item: item["step_id"]),
    }


def _normalize_claims(value: Mapping[str, Any], request: Mapping[str, Any], plan: Mapping[str, Any]) -> dict[str, Any]:
    raw = _object(value, "study claims")
    fields = {"schema_version", "study_id", "plan_sha256", "claims", "non_claims"}
    _exact_keys(raw, required=fields, field="study claims")
    if raw["schema_version"] != STUDY_CLAIMS_SCHEMA:
        raise StudyLifecycleError(f"Unsupported study-claims schema: {raw['schema_version']!r}.")
    if raw["study_id"] != request["study_id"]:
        raise StudyLifecycleError("Study claims study_id does not match the request.")
    plan_sha256 = _semantic_sha256(plan)
    declared_plan_sha256 = _digest_or_auto(raw["plan_sha256"], "plan_sha256")
    if declared_plan_sha256 not in {"auto", plan_sha256}:
        raise StudyLifecycleError("Study claims plan_sha256 does not match the normalized plan.")
    steps_by_id = {item["step_id"]: item for item in plan["steps"]}
    step_ids = set(steps_by_id)
    criterion_ids = {item["criterion_id"] for item in request["acceptance_criteria"]}
    claims_raw = raw["claims"]
    if not isinstance(claims_raw, list):
        raise StudyLifecycleError("claims must be a JSON array.")
    claims: list[dict[str, Any]] = []
    for index, item in enumerate(claims_raw):
        claim = _object(item, f"claims[{index}]")
        claim_fields = {"claim_id", "statement", "validation_level", "criterion_ids", "evidence"}
        optional_claim_fields = {"status", "verification_scope", "assertions"}
        unknown_claim_fields = sorted(set(claim) - claim_fields - optional_claim_fields)
        if unknown_claim_fields:
            raise StudyLifecycleError(
                f"claims[{index}] contains unknown fields: {', '.join(unknown_claim_fields)}."
            )
        missing_claim_fields = sorted(claim_fields - set(claim))
        if missing_claim_fields:
            raise StudyLifecycleError(
                f"claims[{index}] is missing required fields: {', '.join(missing_claim_fields)}."
            )
        level = _required_text(claim["validation_level"], "validation_level").upper()
        if level not in _VALIDATION_LEVELS:
            raise StudyLifecycleError(f"validation_level must be one of: {', '.join(sorted(_VALIDATION_LEVELS))}.")
        cited_criteria = sorted(_string_list(claim["criterion_ids"], "claim criterion_ids"))
        unknown_criteria = sorted(set(cited_criteria) - criterion_ids)
        if unknown_criteria:
            raise StudyLifecycleError(f"Claim cites unknown criteria: {', '.join(unknown_criteria)}.")
        references_raw = claim["evidence"]
        if not isinstance(references_raw, list) or not references_raw:
            raise StudyLifecycleError("Each claim requires at least one evidence reference.")
        references: list[dict[str, str]] = []
        for reference_index, reference_value in enumerate(references_raw):
            reference = _object(reference_value, f"claims[{index}].evidence[{reference_index}]")
            _exact_keys(
                reference,
                required={"step_id", "json_pointer"},
                field=f"claims[{index}].evidence[{reference_index}]",
            )
            step_id = _identifier(reference["step_id"], "evidence step_id", step=True)
            if step_id not in step_ids:
                raise StudyLifecycleError(f"Claim cites unknown evidence step {step_id!r}.")
            pointer = _required_text(reference["json_pointer"], "json_pointer")
            if not pointer.startswith("/"):
                raise StudyLifecycleError("json_pointer must begin with '/'.")
            references.append({"step_id": step_id, "json_pointer": pointer})
        cited_steps = {reference["step_id"] for reference in references}
        cited_step_criteria = {
            criterion_id for step_id in cited_steps for criterion_id in steps_by_id[step_id]["acceptance_criterion_ids"]
        }
        unbound_criteria = sorted(set(cited_criteria) - cited_step_criteria)
        if unbound_criteria:
            raise StudyLifecycleError(
                "Claim criteria must be covered by a cited evidence step: " + ", ".join(unbound_criteria) + "."
            )
        maximum_supported_rank = min(
            _VALIDATION_RANK[str(CAPABILITY_CONTRACTS[steps_by_id[step_id]["capability"]]["max_validation_level"])]
            for step_id in cited_steps
        )
        if _VALIDATION_RANK[level] > maximum_supported_rank:
            supported = f"VC-{maximum_supported_rank}"
            raise StudyLifecycleError(
                f"Claim validation_level {level} exceeds the cited evidence-step maximum {supported}."
            )
        authored_status = claim.get("status", "freeform")
        if not isinstance(authored_status, str) or not authored_status.strip():
            raise StudyLifecycleError(f"claims[{index}].status must be a non-empty string when supplied.")
        authored_status = authored_status.strip()
        authored_scope = claim.get("verification_scope")
        if authored_scope is not None:
            if not isinstance(authored_scope, list) or not authored_scope:
                raise StudyLifecycleError(f"claims[{index}].verification_scope must be a non-empty JSON array.")
            if any(not isinstance(item, str) or not item.strip() for item in authored_scope):
                raise StudyLifecycleError(
                    f"claims[{index}].verification_scope must contain non-empty strings."
                )
            normalized_scope = [item.strip() for item in authored_scope]
            if len(normalized_scope) != len(set(normalized_scope)):
                raise StudyLifecycleError(f"claims[{index}].verification_scope must not contain duplicates.")
            authored_scope = sorted(normalized_scope)
            if any(item not in ASSERTION_SCOPES for item in authored_scope):
                raise StudyLifecycleError(
                    f"claims[{index}].verification_scope must contain only: {', '.join(ASSERTION_SCOPES)}."
                )
        raw_assertions = claim.get("assertions", [])
        if not isinstance(raw_assertions, list):
            raise StudyLifecycleError(f"claims[{index}].assertions must be a JSON array when supplied.")
        try:
            assertions = [
                normalize_assertion(
                    assertion,
                    field=f"claims[{index}].assertions[{assertion_index}]",
                    step_ids=step_ids,
                )
                for assertion_index, assertion in enumerate(raw_assertions)
            ]
        except StudyAssertionError as exc:
            raise StudyLifecycleError(str(exc)) from exc
        cited_step_ids = {reference["step_id"] for reference in references}
        uncited_assertion_steps = sorted(
            {
                assertion["evidence"]["step_id"]
                for assertion in assertions
                if assertion["evidence"]["step_id"] not in cited_step_ids
            }
        )
        if uncited_assertion_steps:
            raise StudyLifecycleError(
                f"claims[{index}].assertions must reference a step cited by the claim: "
                + ", ".join(uncited_assertion_steps)
                + "."
            )
        assertion_ids = [item["assertion_id"] for item in assertions]
        if len(assertion_ids) != len(set(assertion_ids)):
            raise StudyLifecycleError(f"claims[{index}].assertions assertion_id values must be unique.")
        assertion_scopes = sorted({item["scope"] for item in assertions})
        if authored_scope is not None and not set(assertion_scopes).issubset(set(authored_scope)):
            raise StudyLifecycleError(
                f"claims[{index}].verification_scope must include every assertion scope."
            )
        normalized_claim = {
            "claim_id": _identifier(claim["claim_id"], "claim_id", step=True),
            "statement": _required_text(claim["statement"], "claim statement"),
            "validation_level": level,
            "criterion_ids": cited_criteria,
            "evidence": sorted(references, key=lambda item: (item["step_id"], item["json_pointer"])),
        }
        # Preserve the byte/semantic shape of authored v1 claims that do not
        # opt into the assertion extension.  New metadata is emitted only when
        # the author supplied it or when assertions require it.
        if "status" in claim:
            normalized_claim["status"] = authored_status
        if authored_scope is not None:
            normalized_claim["verification_scope"] = authored_scope
        if assertions:
            normalized_claim["assertions"] = sorted(assertions, key=lambda item: item["assertion_id"])
        claims.append(normalized_claim)
    claim_ids = [item["claim_id"] for item in claims]
    if len(claim_ids) != len(set(claim_ids)):
        raise StudyLifecycleError("Study claim_id values must be unique.")
    non_claims = sorted(_string_list(raw["non_claims"], "non_claims"))
    return {
        "schema_version": STUDY_CLAIMS_SCHEMA,
        "study_id": request["study_id"],
        "plan_sha256": plan_sha256,
        "claims": sorted(claims, key=lambda item: item["claim_id"]),
        "non_claims": non_claims,
    }


@dataclass(frozen=True)
class StudyRequest:
    payload: dict[str, Any]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> StudyRequest:
        return cls(_normalize_request(value))

    def to_dict(self) -> dict[str, Any]:
        return _clone(self.payload)


@dataclass(frozen=True)
class StudyPlan:
    payload: dict[str, Any]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], request: StudyRequest | Mapping[str, Any]) -> StudyPlan:
        request_value = request.to_dict() if isinstance(request, StudyRequest) else request
        normalized_request = _normalize_request(request_value)
        return cls(_normalize_plan(value, normalized_request))

    def to_dict(self) -> dict[str, Any]:
        return _clone(self.payload)


@dataclass(frozen=True)
class StudyClaims:
    payload: dict[str, Any]

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        request: StudyRequest | Mapping[str, Any],
        plan: StudyPlan | Mapping[str, Any],
    ) -> StudyClaims:
        request_value = request.to_dict() if isinstance(request, StudyRequest) else request
        normalized_request = _normalize_request(request_value)
        plan_value = plan.to_dict() if isinstance(plan, StudyPlan) else plan
        normalized_plan = _normalize_plan(plan_value, normalized_request)
        return cls(_normalize_claims(value, normalized_request, normalized_plan))

    def to_dict(self) -> dict[str, Any]:
        return _clone(self.payload)


@dataclass(frozen=True)
class StudyBundleArtifacts:
    output_dir: Path
    request_json: Path
    plan_json: Path
    run_json: Path
    evidence_json: Path
    claims_json: Path
    receipt_json: Path


def _read_json_bytes(
    path: Path, field: str, *, byte_limit: int = MAX_STUDY_EVIDENCE_BYTES
) -> tuple[dict[str, Any], bytes]:
    try:
        content = read_regular_file_nofollow(path, min_bytes=1, max_bytes=byte_limit)
    except SafeReadError as exc:
        raise StudyLifecycleError(f"Could not safely read {field}: {exc}") from exc
    try:
        value = strict_json(content.decode("utf-8"))
    except ValueError as exc:
        raise StudyLifecycleError(f"Could not parse {field} as finite UTF-8 JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise StudyLifecycleError(f"{field} must contain a JSON object.")
    return value, content


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _domain_fields(value: Mapping[str, Any], required: set[str], field: str) -> None:
    missing = sorted(required - set(value))
    if missing:
        raise StudyLifecycleError(f"{field} is missing required fields: {', '.join(missing)}.")


def _domain_object(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise StudyLifecycleError(f"{field} must be a JSON object.")
    return value


def _domain_list(value: Any, field: str, *, allow_empty: bool = False) -> list[Any]:
    if not isinstance(value, list) or (not allow_empty and not value):
        suffix = "" if allow_empty else " non-empty"
        raise StudyLifecycleError(f"{field} must be a{suffix} JSON array.")
    return value


def _domain_number(value: Any, field: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise StudyLifecycleError(f"{field} must be a finite number.")
    normalized = float(value)
    if minimum is not None and normalized < minimum:
        raise StudyLifecycleError(f"{field} must be at least {minimum}.")
    return normalized


def _domain_count(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise StudyLifecycleError(f"{field} must be a nonnegative integer.")
    return value


def _domain_digest(value: Any, field: str) -> str:
    normalized = _required_text(value, field)
    if normalized != normalized.lower() or _SHA256.fullmatch(normalized) is None:
        raise StudyLifecycleError(f"{field} must be a lowercase SHA-256 digest.")
    return normalized


def _domain_text_list(value: Any, field: str) -> list[str]:
    return _string_list(value, field)


def _validate_trajectory_targeting_evidence(value: Mapping[str, Any]) -> None:
    field = "trajectory-targeting evidence"
    status = str(value.get("status", ""))
    if status != "converged":
        _domain_fields(
            value,
            {
                "problem_name",
                "problem_sha256",
                "numeric_backend",
                "execution_sha256",
                "status",
                "converged",
                "message",
                "variables",
                "constraints",
                "decision_values",
                "convergence_history",
                "best_execution",
                "best_constraint_evaluation",
                "authoritative_repropagation",
                "resources",
                "limitations",
            },
            field,
        )
        if status not in set(supported_outcome_statuses("trajectory_targeting", contract_catalog=CAPABILITY_CONTRACTS)):
            raise StudyLifecycleError(f"{field} has unsupported outcome status {status!r}.")
        if value.get("converged") is not False:
            raise StudyLifecycleError(f"{field} non-success outcomes must declare converged=false.")
        _required_text(value["problem_name"], f"{field} problem_name")
        _required_text(value["numeric_backend"], f"{field} numeric_backend")
        _domain_digest(value["problem_sha256"], f"{field} problem_sha256")
        _domain_digest(value["execution_sha256"], f"{field} execution_sha256")
        _required_text(value["message"], f"{field} message")
        _domain_list(value["variables"], f"{field} variables", allow_empty=True)
        _domain_list(value["constraints"], f"{field} constraints")
        decisions = _domain_list(value["decision_values"], f"{field} decision_values", allow_empty=True)
        for index, decision in enumerate(decisions):
            _domain_number(decision, f"{field} decision_values[{index}]")
        _domain_list(value["convergence_history"], f"{field} convergence_history", allow_empty=True)
        for name in ("best_execution", "best_constraint_evaluation", "resources"):
            if value[name] is not None:
                _domain_object(value[name], f"{field} {name}")
        if value["authoritative_repropagation"] is not None:
            _domain_object(value["authoritative_repropagation"], f"{field} authoritative_repropagation")
        _domain_text_list(value["limitations"], f"{field} limitations")
        return
    _domain_fields(
        value,
        {
            "problem_name",
            "problem_sha256",
            "converged",
            "variables",
            "constraints",
            "decision_values",
            "solution_execution",
            "solution_constraint_evaluation",
            "authoritative_repropagation",
            "resources",
            "limitations",
        },
        field,
    )
    _required_text(value["problem_name"], f"{field} problem_name")
    _domain_digest(value["problem_sha256"], f"{field} problem_sha256")
    if value["converged"] is not True:
        raise StudyLifecycleError(f"{field} must declare converged=true for accepted evidence.")
    _domain_list(value["variables"], f"{field} variables")
    _domain_list(value["constraints"], f"{field} constraints")
    decisions = _domain_list(value["decision_values"], f"{field} decision_values")
    for index, decision in enumerate(decisions):
        _domain_number(decision, f"{field} decision_values[{index}]")
    _domain_object(value["solution_execution"], f"{field} solution_execution")
    constraint_evaluation = _domain_object(
        value["solution_constraint_evaluation"], f"{field} solution_constraint_evaluation"
    )
    if constraint_evaluation.get("all_satisfied") is not True:
        raise StudyLifecycleError(f"{field} solution constraints are not satisfied.")
    repropagation = _domain_object(value["authoritative_repropagation"], f"{field} authoritative_repropagation")
    _domain_fields(
        repropagation,
        {"status", "execution", "constraint_evaluation"},
        f"{field} authoritative_repropagation",
    )
    if repropagation["status"] != "verified":
        raise StudyLifecycleError(f"{field} authoritative repropagation is not verified.")
    _domain_object(repropagation["execution"], f"{field} authoritative repropagation execution")
    repropagation_constraints = _domain_object(
        repropagation["constraint_evaluation"],
        f"{field} authoritative repropagation constraint_evaluation",
    )
    if repropagation_constraints.get("all_satisfied") is not True:
        raise StudyLifecycleError(f"{field} authoritative repropagation constraints are not satisfied.")
    _domain_object(value["resources"], f"{field} resources")
    _domain_text_list(value["limitations"], f"{field} limitations")


def _validate_constellation_design_evidence(value: Mapping[str, Any]) -> None:
    field = "constellation-design evidence"
    _domain_fields(
        value,
        {
            "analysis_id",
            "input_semantic_sha256",
            "result_semantic_sha256",
            "ranking",
            "recommended_design_id",
            "candidate_results",
            "resource_estimate",
            "claim_limits",
        },
        field,
    )
    _required_text(value["analysis_id"], f"{field} analysis_id")
    _domain_digest(value["input_semantic_sha256"], f"{field} input_semantic_sha256")
    _domain_digest(value["result_semantic_sha256"], f"{field} result_semantic_sha256")
    ranking = _domain_list(value["ranking"], f"{field} ranking")
    ranking_ids = [_required_text(item, f"{field} ranking item") for item in ranking]
    if len(ranking_ids) != len(set(ranking_ids)):
        raise StudyLifecycleError(f"{field} ranking must contain unique design IDs.")
    candidates = _domain_list(value["candidate_results"], f"{field} candidate_results")
    if len(candidates) != len(ranking_ids):
        raise StudyLifecycleError(f"{field} candidate count must match ranking count.")
    for index, candidate_value in enumerate(candidates):
        candidate = _domain_object(candidate_value, f"{field} candidate_results[{index}]")
        _domain_fields(
            candidate,
            {"design_id", "rank", "feasible", "score", "score_components", "generated_members", "coverage", "network"},
            f"{field} candidate_results[{index}]",
        )
        if _required_text(candidate["design_id"], f"{field} candidate design_id") != ranking_ids[index]:
            raise StudyLifecycleError(f"{field} candidate ordering differs from ranking.")
        if candidate["rank"] != index + 1:
            raise StudyLifecycleError(f"{field} candidate rank is not canonical.")
        if not isinstance(candidate["feasible"], bool):
            raise StudyLifecycleError(f"{field} candidate feasible must be Boolean.")
        _domain_number(candidate["score"], f"{field} candidate score")
        _domain_object(candidate["score_components"], f"{field} candidate score_components")
        _domain_list(candidate["generated_members"], f"{field} candidate generated_members")
        coverage = _domain_object(candidate["coverage"], f"{field} candidate coverage")
        coverage_fraction = _domain_number(
            coverage.get("time_weighted_mean_covered_fraction"),
            f"{field} candidate coverage fraction",
            minimum=0.0,
        )
        if coverage_fraction > 1.0:
            raise StudyLifecycleError(f"{field} candidate coverage fraction must not exceed 1.")
        _domain_digest(coverage.get("interval_semantic_sha256"), f"{field} candidate coverage digest")
        network = _domain_object(candidate["network"], f"{field} candidate network")
        availability = _domain_number(
            network.get("union_sampled_available_fraction"),
            f"{field} candidate network availability",
            minimum=0.0,
        )
        if availability > 1.0:
            raise StudyLifecycleError(f"{field} candidate network availability must not exceed 1.")
    recommended_value = value["recommended_design_id"]
    if recommended_value is None:
        if any(bool(candidate.get("feasible")) for candidate in candidates):
            raise StudyLifecycleError(f"{field} must recommend the first feasible ranked design.")
    elif _required_text(recommended_value, f"{field} recommended_design_id") != ranking_ids[0]:
        raise StudyLifecycleError(f"{field} recommended design must be first in ranking.")
    elif not bool(candidates[0].get("feasible")):
        raise StudyLifecycleError(f"{field} must not recommend an infeasible design.")
    resources = _domain_object(value["resource_estimate"], f"{field} resource_estimate")
    for name in (
        "candidate_count",
        "sample_count",
        "total_satellite_candidates",
        "coverage_cell_time_comparisons",
        "link_samples",
    ):
        _domain_count(resources.get(name), f"{field} resource_estimate {name}")
    if resources["candidate_count"] != len(ranking_ids):
        raise StudyLifecycleError(f"{field} resource candidate count differs from ranking.")
    _domain_text_list(value["claim_limits"], f"{field} claim_limits")


def _validate_conjunction_assessment_evidence(value: Mapping[str, Any]) -> None:
    field = "conjunction-assessment evidence"
    _domain_fields(
        value,
        {"problem_name", "problem_sha256", "baseline", "avoidance_candidates", "resources", "limitations"},
        field,
    )
    _required_text(value["problem_name"], f"{field} problem_name")
    _domain_digest(value["problem_sha256"], f"{field} problem_sha256")
    baseline = _domain_object(value["baseline"], f"{field} baseline")
    _domain_fields(
        baseline,
        {"primary_id", "secondary_id", "closest_approach", "encounter_frame", "covariance_projection", "probability"},
        f"{field} baseline",
    )
    if value.get("status") == "incomplete_search_window":
        _required_text(baseline["primary_id"], f"{field} baseline primary_id")
        _required_text(baseline["secondary_id"], f"{field} baseline secondary_id")
        closest = _domain_object(baseline["closest_approach"], f"{field} baseline closest_approach")
        _domain_number(closest.get("time_s"), f"{field} closest_approach time_s", minimum=0.0)
        _domain_number(closest.get("miss_distance_km"), f"{field} closest_approach miss_distance_km", minimum=0.0)
        _domain_number(closest.get("relative_speed_km_s"), f"{field} closest_approach relative_speed_km_s", minimum=0.0)
        if any(baseline[key] is not None for key in ("encounter_frame", "covariance_projection", "probability")):
            raise StudyLifecycleError(f"{field} incomplete search-window evidence must withhold derived encounter products.")
        _domain_list(value["avoidance_candidates"], f"{field} avoidance_candidates", allow_empty=True)
        resources = _domain_object(value["resources"], f"{field} resources")
        for name in ("primary_samples", "secondary_samples", "screening_object_count", "candidate_count"):
            _domain_count(resources.get(name), f"{field} resources {name}")
        _domain_text_list(value["limitations"], f"{field} limitations")
        return
    _required_text(baseline["primary_id"], f"{field} baseline primary_id")
    _required_text(baseline["secondary_id"], f"{field} baseline secondary_id")
    closest = _domain_object(baseline["closest_approach"], f"{field} baseline closest_approach")
    _domain_fields(closest, {"time_s", "miss_distance_km", "relative_speed_km_s"}, f"{field} closest_approach")
    _domain_number(closest["time_s"], f"{field} closest_approach time_s", minimum=0.0)
    _domain_number(closest["miss_distance_km"], f"{field} closest_approach miss_distance_km", minimum=0.0)
    _domain_number(closest["relative_speed_km_s"], f"{field} closest_approach relative_speed_km_s", minimum=0.0)
    probability = _domain_object(baseline["probability"], f"{field} baseline probability")
    collision_probability = _domain_number(
        probability.get("collision_probability"), f"{field} baseline collision_probability", minimum=0.0
    )
    if collision_probability > 1.0:
        raise StudyLifecycleError(f"{field} baseline collision_probability must not exceed 1.")
    _domain_object(baseline["encounter_frame"], f"{field} baseline encounter_frame")
    _domain_object(baseline["covariance_projection"], f"{field} baseline covariance_projection")
    _domain_list(value["avoidance_candidates"], f"{field} avoidance_candidates", allow_empty=True)
    resources = _domain_object(value["resources"], f"{field} resources")
    _domain_fields(
        resources,
        {"primary_samples", "secondary_samples", "screening_object_count", "candidate_count"},
        f"{field} resources",
    )
    for name in ("primary_samples", "secondary_samples", "screening_object_count", "candidate_count"):
        _domain_count(resources[name], f"{field} resources {name}")
    _domain_text_list(value["limitations"], f"{field} limitations")


def _validate_mission_scheduling_evidence(value: Mapping[str, Any]) -> None:
    field = "mission-scheduling evidence"
    _domain_fields(
        value,
        {
            "analysis_id",
            "solver",
            "candidate_count",
            "asset_count",
            "station_count",
            "evaluated_subset_count",
            "feasible_subset_count",
            "selected_count",
            "selected_observation_count",
            "objective_value",
            "input_semantic_sha256",
            "schedule_semantic_sha256",
            "source_product_sha256s",
            "claim_limits",
        },
        field,
    )
    status = str(value.get("status", "complete"))
    if status not in {"complete", "infeasible"}:
        raise StudyLifecycleError(f"{field} status must be complete or infeasible.")
    _required_text(value["analysis_id"], f"{field} analysis_id")
    if value["solver"] != "deterministic_exact_exhaustive_enumeration":
        raise StudyLifecycleError(f"{field} has an unsupported solver declaration.")
    for name in (
        "candidate_count",
        "asset_count",
        "station_count",
        "evaluated_subset_count",
        "feasible_subset_count",
        "selected_count",
        "selected_observation_count",
    ):
        _domain_count(value[name], f"{field} {name}")
    if value["selected_count"] > value["candidate_count"]:
        raise StudyLifecycleError(f"{field} selected_count exceeds candidate_count.")
    if status == "infeasible" and (value["selected_count"] != 0 or value["selected_observation_count"] != 0):
        raise StudyLifecycleError(f"{field} infeasible evidence must not select activities.")
    if value["feasible_subset_count"] > value["evaluated_subset_count"]:
        raise StudyLifecycleError(f"{field} feasible_subset_count exceeds evaluated_subset_count.")
    _domain_number(value["objective_value"], f"{field} objective_value", minimum=0.0)
    _domain_digest(value["input_semantic_sha256"], f"{field} input_semantic_sha256")
    _domain_digest(value["schedule_semantic_sha256"], f"{field} schedule_semantic_sha256")
    source_digests = _domain_list(value["source_product_sha256s"], f"{field} source_product_sha256s", allow_empty=True)
    for index, digest in enumerate(source_digests):
        _domain_digest(digest, f"{field} source_product_sha256s[{index}]")
    if source_digests != sorted(set(source_digests)):
        raise StudyLifecycleError(f"{field} source_product_sha256s must be unique and sorted.")
    _domain_text_list(value["claim_limits"], f"{field} claim_limits")


def _validate_orbit_lifetime_evidence(value: Mapping[str, Any]) -> None:
    field = "orbit-lifetime evidence"
    _domain_fields(
        value,
        {
            "analysis_id",
            "asset_id",
            "outcome",
            "problem_semantic_sha256",
            "result_semantic_sha256",
            "propagator",
            "resource_use",
            "initial",
            "final",
            "thresholds",
            "claim_limits",
        },
        field,
    )
    _required_text(value["analysis_id"], f"{field} analysis_id")
    _required_text(value["asset_id"], f"{field} asset_id")
    _required_text(value["outcome"], f"{field} outcome")
    _domain_digest(value["problem_semantic_sha256"], f"{field} problem_semantic_sha256")
    _domain_digest(value["result_semantic_sha256"], f"{field} result_semantic_sha256")
    propagator = _domain_object(value["propagator"], f"{field} propagator")
    if propagator.get("family") != "ONP":
        raise StudyLifecycleError(f"{field} propagator family must be ONP.")
    resources = _domain_object(value["resource_use"], f"{field} resource_use")
    _domain_fields(
        resources,
        {"integration_steps", "output_samples", "event_count", "propagated_duration_s"},
        f"{field} resource_use",
    )
    for name in ("integration_steps", "output_samples", "event_count"):
        _domain_count(resources[name], f"{field} resource_use {name}")
    _domain_number(resources["propagated_duration_s"], f"{field} propagated_duration_s", minimum=0.0)
    _domain_object(value["initial"], f"{field} initial")
    final = _domain_object(value["final"], f"{field} final")
    _domain_number(final.get("time_s"), f"{field} final time_s", minimum=0.0)
    _domain_object(value["thresholds"], f"{field} thresholds")
    _domain_text_list(value["claim_limits"], f"{field} claim_limits")


def _validate_spacecraft_power_evidence(value: Mapping[str, Any]) -> None:
    field = "spacecraft-power evidence"
    _domain_fields(
        value,
        {
            "analysis_id",
            "asset_id",
            "feasibility",
            "model",
            "problem_semantic_sha256",
            "history_semantic_sha256",
            "result_semantic_sha256",
            "sample_count",
            "illumination_interval_count",
            "event_count",
            "totals",
            "battery",
            "conservation_residuals_wh",
            "source_product_sha256s",
            "claim_limits",
        },
        field,
    )
    _required_text(value["analysis_id"], f"{field} analysis_id")
    _required_text(value["asset_id"], f"{field} asset_id")
    if value["feasibility"] not in {"feasible", "infeasible"}:
        raise StudyLifecycleError(f"{field} feasibility must be feasible or infeasible.")
    if value["model"] != "deterministic_sampled_solar_array_battery_v1":
        raise StudyLifecycleError(f"{field} has an unsupported model declaration.")
    for name in ("problem_semantic_sha256", "history_semantic_sha256", "result_semantic_sha256"):
        _domain_digest(value[name], f"{field} {name}")
    for name in ("sample_count", "illumination_interval_count", "event_count"):
        _domain_count(value[name], f"{field} {name}")
    _domain_object(value["totals"], f"{field} totals")
    battery = _domain_object(value["battery"], f"{field} battery")
    for name in ("initial_soc_fraction", "final_soc_fraction", "minimum_soc_fraction", "maximum_soc_fraction"):
        amount = _domain_number(battery.get(name), f"{field} battery {name}", minimum=0.0)
        if amount > 1.0:
            raise StudyLifecycleError(f"{field} battery {name} must not exceed 1.")
    residuals = _domain_object(value["conservation_residuals_wh"], f"{field} conservation_residuals_wh")
    for name in ("battery_storage", "power_bus", "load_service"):
        _domain_number(residuals.get(name), f"{field} conservation residual {name}")
    source_digests = _domain_list(value["source_product_sha256s"], f"{field} source_product_sha256s", allow_empty=True)
    for index, digest in enumerate(source_digests):
        _domain_digest(digest, f"{field} source_product_sha256s[{index}]")
    if source_digests != sorted(set(source_digests)):
        raise StudyLifecycleError(f"{field} source_product_sha256s must be unique and sorted.")
    _domain_text_list(value["claim_limits"], f"{field} claim_limits")


_AERO_SUMMARY_FIELDS = {
    "feasible", "status", "plane_change_deg", "plane_error_deg", "fuel_kg",
    "remaining_kg", "delta_v_m_s", "recovery_dv_m_s", "coast_min_km",
    "coast_max_km", "peri_km", "peak_flux_w_m2", "peak_temp_k", "duration_s",
}

_AERO_METRIC_AVAILABILITY_STATUSES = {
    "available", "evaluated", "not_evaluated", "missing", "out_of_domain", "failed", "insufficient",
}

_AERO_COMPARISON_RESULT_SCHEMAS = {
    "oel.aero_comparison_result.v1",
    "oel.aero_comparison_result.v2",
}


def _validate_aero_metric_availability(value: Any, field: str) -> None:
    availability = _domain_object(value, field)
    for metric, item in availability.items():
        if metric not in _AERO_SUMMARY_FIELDS:
            raise StudyLifecycleError(f"{field} contains unknown metric {metric!r}.")
        record = _domain_object(item, f"{field}.{metric}")
        _domain_fields(record, {"status", "units"}, f"{field}.{metric}")
        status = _required_text(record["status"], f"{field}.{metric}.status")
        if status not in _AERO_METRIC_AVAILABILITY_STATUSES:
            raise StudyLifecycleError(f"{field}.{metric}.status is unsupported: {status!r}.")
        _required_text(record["units"], f"{field}.{metric}.units")
        if "reason" in record:
            _required_text(record["reason"], f"{field}.{metric}.reason")


def _validate_aero_summary(summary: Mapping[str, Any], field: str) -> None:
    _domain_fields(summary, _AERO_SUMMARY_FIELDS, field)
    if not isinstance(summary["feasible"], bool):
        raise StudyLifecycleError(f"{field}.feasible must be Boolean.")
    _required_text(summary["status"], f"{field}.status")
    for name in sorted(_AERO_SUMMARY_FIELDS - {"feasible", "status"}):
        _domain_number(summary[name], f"{field}.{name}")
    if summary["fuel_kg"] < 0 or summary["remaining_kg"] < 0:
        raise StudyLifecycleError(f"{field} fuel values must be nonnegative.")
    if summary["coast_max_km"] < summary["coast_min_km"]:
        raise StudyLifecycleError(f"{field} coast altitude bounds are reversed.")


def _validate_aero_identity(value: Mapping[str, Any], result: Mapping[str, Any], field: str) -> None:
    """Check the adapter's semantic identities before binding an external packet."""
    if value["input_semantic_sha256"] != value["problem_sha256"]:
        raise StudyLifecycleError(f"{field} input_semantic_sha256 does not match problem_sha256.")
    if value["result_semantic_sha256"] != _semantic_sha256(result):
        raise StudyLifecycleError(f"{field} result_semantic_sha256 does not match the retained result.")
    execution = {name: value[name] for name in ("problem_sha256", "result_semantic_sha256")}
    if value["execution_sha256"] != _semantic_sha256(execution):
        raise StudyLifecycleError(f"{field} execution_sha256 does not match the problem and result.")


def _validate_aero_pass_evidence(value: Mapping[str, Any]) -> None:
    field = "aero-pass evidence"
    required = {
        "schema_version", "status", "analysis_id", "input_semantic_sha256",
        "problem_sha256", "execution_sha256", "result_semantic_sha256", "summary",
        "sample_count", "samples_digest", "samples", "resources", "claim_limits",
    }
    _domain_fields(value, required, field)
    _required_text(value["analysis_id"], f"{field}.analysis_id")
    for name in ("input_semantic_sha256", "problem_sha256", "execution_sha256", "result_semantic_sha256", "samples_digest"):
        _domain_digest(value[name], f"{field}.{name}")
    summary = _domain_object(value["summary"], f"{field} summary")
    _validate_aero_summary(summary, f"{field} summary")
    if "metric_availability" in value:
        _validate_aero_metric_availability(value["metric_availability"], f"{field} metric_availability")
    count = _domain_count(value["sample_count"], f"{field} sample_count")
    samples = _domain_list(value["samples"], f"{field} samples", allow_empty=True)
    if count != len(samples):
        raise StudyLifecycleError(f"{field} sample_count does not match samples length.")
    previous_time = None
    sample_fields = {
        "time_s", "dt_s", "altitude_km", "mass_kg", "inclination_deg", "eccentricity",
        "pressure_pa", "alpha_deg", "beta_deg", "bank_deg", "load_g", "heat_rate_w_m2",
        "delta_v_m_s", "mach",
    }
    for index, sample in enumerate(samples):
        sample = _domain_object(sample, f"{field} samples[{index}]")
        _domain_fields(sample, sample_fields, f"{field} samples[{index}]")
        current_time = _domain_number(sample["time_s"], f"{field} samples[{index}].time_s")
        if previous_time is not None and current_time < previous_time:
            raise StudyLifecycleError(f"{field} samples must be ordered by time_s.")
        previous_time = current_time
        for name in sorted(sample_fields - {"time_s"}):
            _domain_number(sample[name], f"{field} samples[{index}].{name}")
    _domain_object(value["resources"], f"{field} resources")
    _domain_text_list(value["claim_limits"], f"{field} claim_limits")
    status = _required_text(value["status"], f"{field} status")
    if status != summary["status"]:
        raise StudyLifecycleError(f"{field} status does not match summary.status.")
    if status == "completed" and summary["feasible"] is not True:
        raise StudyLifecycleError(f"{field} completed evidence must declare summary.feasible=true.")
    if status != "completed" and summary["feasible"] is True:
        raise StudyLifecycleError(f"{field} non-completed evidence cannot declare summary.feasible=true.")
    if value["samples_digest"] != _semantic_sha256(samples):
        raise StudyLifecycleError(f"{field} samples_digest does not match the retained samples.")
    _validate_aero_identity(value, {"summary": summary, "samples": samples}, field)


def _validate_aero_comparison_evidence(value: Mapping[str, Any]) -> None:
    field = "aero-comparison evidence"
    required = {
        "schema_version", "status", "analysis_id", "input_semantic_sha256",
        "problem_sha256", "execution_sha256", "result_semantic_sha256", "case_results",
        "comparison", "resources", "source_product_sha256s", "claim_limits",
    }
    _domain_fields(value, required, field)
    comparison_schema = value.get("comparison_schema_version", "oel.aero_comparison_result.v1")
    if comparison_schema not in _AERO_COMPARISON_RESULT_SCHEMAS:
        raise StudyLifecycleError(f"{field} comparison_schema_version is unsupported: {comparison_schema!r}.")
    _required_text(value["analysis_id"], f"{field}.analysis_id")
    for name in ("input_semantic_sha256", "problem_sha256", "execution_sha256", "result_semantic_sha256"):
        _domain_digest(value[name], f"{field}.{name}")
    cases = _domain_list(value["case_results"], f"{field} case_results")
    if comparison_schema == "oel.aero_comparison_result.v2" and not cases:
        raise StudyLifecycleError(f"{field} v2 case_results must not be empty.")
    case_ids: set[str] = set()
    for index, case in enumerate(cases):
        record = _domain_object(case, f"{field} case_results[{index}]")
        _domain_fields(record, {"case_id", "summary"}, f"{field} case_results[{index}]")
        case_id = _required_text(record["case_id"], f"{field} case_results[{index}].case_id")
        if case_id in case_ids:
            raise StudyLifecycleError(f"{field} case_results contains duplicate case_id {case_id!r}.")
        case_ids.add(case_id)
        _validate_aero_summary(_domain_object(record["summary"], f"{field} case summary"), f"{field} case summary")
        if "metric_availability" in record:
            _validate_aero_metric_availability(
                record["metric_availability"], f"{field} case_results[{index}] metric_availability"
            )
        if "runner_feasible" in record and not isinstance(record["runner_feasible"], bool):
            raise StudyLifecycleError(f"{field} case_results[{index}] runner_feasible must be Boolean.")
        if "eligible" in record and not isinstance(record["eligible"], bool):
            raise StudyLifecycleError(f"{field} case_results[{index}] eligible must be Boolean.")
        if "eligibility_reasons" in record:
            _string_list(
                record["eligibility_reasons"],
                f"{field} case_results[{index}] eligibility_reasons",
                allow_empty=True,
            )
        if "config_sha256" in record:
            _domain_digest(record["config_sha256"], f"{field} case_results[{index}] config_sha256")
        for digest_name in ("result_semantic_sha256", "samples_digest"):
            if digest_name in record:
                _domain_digest(record[digest_name], f"{field} case_results[{index}] {digest_name}")
    comparison = _domain_object(value["comparison"], f"{field} comparison")
    comparison_fields = {
        "case_count", "feasible_case_count", "baseline_case_id", "baseline_feasible", "best_case_id",
        "best_fuel_kg", "fuel_savings_kg", "fuel_savings_percent", "eligible_case_count",
        "objective_quantity", "objective_sense", "disposition",
    }
    _domain_fields(comparison, comparison_fields, f"{field} comparison")
    if comparison_schema == "oel.aero_comparison_result.v2":
        _domain_fields(
            comparison,
            {"eligible_case_count", "objective_quantity", "objective_sense", "disposition"},
            f"{field} v2 comparison",
        )
    case_count = _domain_count(comparison["case_count"], f"{field} comparison.case_count")
    _domain_count(comparison["feasible_case_count"], f"{field} comparison.feasible_case_count")
    if case_count != len(cases):
        raise StudyLifecycleError(f"{field} comparison.case_count does not match case_results.")
    _required_text(comparison["baseline_case_id"], f"{field} comparison.baseline_case_id")
    if not isinstance(comparison["baseline_feasible"], bool):
        raise StudyLifecycleError(f"{field} comparison.baseline_feasible must be Boolean.")
    if comparison["best_case_id"] is not None:
        _required_text(comparison["best_case_id"], f"{field} comparison.best_case_id")
    for name in ("best_fuel_kg", "fuel_savings_kg", "fuel_savings_percent"):
        if comparison[name] is not None:
            _domain_number(comparison[name], f"{field} comparison.{name}")
        elif name == "best_fuel_kg" and comparison["best_case_id"] is not None:
            raise StudyLifecycleError(f"{field} comparison.best_fuel_kg is required when best_case_id is present.")
    if "eligible_case_count" in comparison:
        eligible_count = _domain_count(
            comparison["eligible_case_count"], f"{field} comparison eligible_case_count"
        )
        if eligible_count != comparison["feasible_case_count"]:
            raise StudyLifecycleError(f"{field} comparison eligible and feasible case counts differ.")
    if "objective_quantity" in comparison:
        if comparison["objective_quantity"] != "fuel_kg" or comparison.get("objective_sense", "minimize") != "minimize":
            raise StudyLifecycleError(f"{field} comparison has an unsupported objective.")
    if "disposition" in comparison:
        _required_text(comparison["disposition"], f"{field} comparison disposition")
    objective_quantity = comparison.get("objective_quantity", "fuel_kg")
    if objective_quantity != "fuel_kg":
        raise StudyLifecycleError(f"{field} comparison objective must be fuel_kg.")
    by_id = {str(item["case_id"]): item for item in cases}
    baseline_id = str(comparison["baseline_case_id"])
    if baseline_id not in by_id:
        raise StudyLifecycleError(f"{field} comparison baseline_case_id is absent from case_results.")
    eligible: list[Mapping[str, Any]] = []
    for record in cases:
        summary = record["summary"]
        if comparison_schema == "oel.aero_comparison_result.v2":
            expected_eligible = bool(summary.get("feasible")) and str(summary.get("status")) == "completed"
            availability = record.get("metric_availability")
            if not isinstance(availability, Mapping):
                raise StudyLifecycleError(f"{field} v2 case result is missing metric_availability.")
            metric = availability.get(objective_quantity)
            expected_eligible = expected_eligible and isinstance(metric, Mapping) and str(metric.get("status")) in {
                "available", "evaluated",
            }
            if "eligible" not in record or bool(record["eligible"]) != expected_eligible:
                raise StudyLifecycleError(f"{field} case eligibility does not match retained evidence.")
            if "result_semantic_sha256" not in record or "samples_digest" not in record or "config_sha256" not in record:
                raise StudyLifecycleError(f"{field} v2 case result is missing identity digests.")
            is_eligible = expected_eligible
        else:
            is_eligible = bool(summary.get("feasible"))
        if is_eligible:
            eligible.append(record)
    eligible_ids = {str(item["case_id"]) for item in eligible}
    if bool(comparison["baseline_feasible"]) != (baseline_id in eligible_ids):
        raise StudyLifecycleError(f"{field} comparison baseline_feasible disagrees with case evidence.")
    if comparison["feasible_case_count"] != len(eligible):
        raise StudyLifecycleError(f"{field} comparison feasible_case_count disagrees with case evidence.")
    if "eligible_case_count" in comparison and comparison["eligible_case_count"] != len(eligible):
        raise StudyLifecycleError(f"{field} comparison eligible_case_count disagrees with case evidence.")
    ordered = sorted(eligible, key=lambda item: float(item["summary"][objective_quantity]))
    expected_best = ordered[0] if ordered else None
    best_id = comparison["best_case_id"]
    if expected_best is None:
        if best_id is not None or comparison["best_fuel_kg"] is not None:
            raise StudyLifecycleError(f"{field} comparison reports a best case without eligible evidence.")
    else:
        if best_id != expected_best["case_id"]:
            raise StudyLifecycleError(f"{field} comparison best_case_id disagrees with objective evidence.")
        expected_best_fuel = float(expected_best["summary"][objective_quantity])
        if comparison["best_fuel_kg"] is None or not math.isclose(
            float(comparison["best_fuel_kg"]), expected_best_fuel, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise StudyLifecycleError(f"{field} comparison best_fuel_kg disagrees with objective evidence.")
    baseline_record = by_id[baseline_id]
    baseline_eligible = baseline_id in eligible_ids
    if baseline_eligible and len(eligible) > 1:
        expected_savings = float(baseline_record["summary"][objective_quantity]) - float(expected_best["summary"][objective_quantity])
        if comparison["fuel_savings_kg"] is None or not math.isclose(
            float(comparison["fuel_savings_kg"]), expected_savings, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise StudyLifecycleError(f"{field} comparison fuel_savings_kg disagrees with case evidence.")
        baseline_fuel = float(baseline_record["summary"][objective_quantity])
        expected_percent = 100.0 * expected_savings / baseline_fuel if baseline_fuel > 0 else None
        if expected_percent is None:
            if comparison["fuel_savings_percent"] is not None:
                raise StudyLifecycleError(f"{field} comparison fuel_savings_percent should be absent at zero baseline fuel.")
        elif comparison["fuel_savings_percent"] is None or not math.isclose(
            float(comparison["fuel_savings_percent"]), expected_percent, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise StudyLifecycleError(f"{field} comparison fuel_savings_percent disagrees with case evidence.")
    elif comparison_schema == "oel.aero_comparison_result.v2":
        if comparison["fuel_savings_kg"] is not None or comparison["fuel_savings_percent"] is not None:
            raise StudyLifecycleError(f"{field} v2 comparison must omit savings without a matched alternate case.")
    if comparison_schema == "oel.aero_comparison_result.v2":
        expected_disposition = (
            "baseline_only_eligible" if baseline_eligible and len(eligible) == 1 else
            "completed" if baseline_eligible and eligible else
            "baseline_infeasible_alternative_found" if eligible else
            "no_eligible_candidate"
        )
        if comparison["disposition"] != expected_disposition:
            raise StudyLifecycleError(f"{field} comparison disposition disagrees with case evidence.")
    _domain_object(value["resources"], f"{field} resources")
    digests = value["source_product_sha256s"]
    if not isinstance(digests, list):
        raise StudyLifecycleError(f"{field} source_product_sha256s must be a JSON array.")
    for index, digest in enumerate(digests):
        _domain_digest(digest, f"{field} source_product_sha256s[{index}]")
    if digests != sorted(set(digests)):
        raise StudyLifecycleError(f"{field} source_product_sha256s must be unique and sorted.")
    if comparison_schema == "oel.aero_comparison_result.v2":
        expected_status = "completed" if baseline_eligible else ("inconclusive" if eligible else "infeasible")
        if value["status"] != expected_status:
            raise StudyLifecycleError(f"{field} status disagrees with retained case eligibility.")
        if not set(digests) <= {case["result_semantic_sha256"] for case in cases}:
            raise StudyLifecycleError(f"{field} source_product_sha256s do not match the retained case results.")
        _validate_aero_identity(value, {"case_results": cases, "comparison": comparison}, field)
    _domain_text_list(value["claim_limits"], f"{field} claim_limits")


def _validate_scheduled_resources_evidence(value: Mapping[str, Any]) -> None:
    """Validate the fixed-plan schedule/resource product envelope."""
    field = "scheduled-resources evidence"
    required = {
        "schema_version", "status", "analysis_id", "asset_id",
        "problem_semantic_sha256", "result_semantic_sha256", "sample_count",
        "history_semantic_sha256", "resource_problem_sha256",
        "event_count", "activity_count", "completed_activity_count",
        "interrupted_activity_count", "missed_activity_count", "activities",
        "resource_summary", "source_product_sha256s", "claim_limits",
    }
    _domain_fields(value, required, field)
    _required_text(value["analysis_id"], f"{field} analysis_id")
    _required_text(value["asset_id"], f"{field} asset_id")
    for name in (
        "problem_semantic_sha256", "result_semantic_sha256",
        "history_semantic_sha256", "resource_problem_sha256",
    ):
        _domain_digest(value[name], f"{field} {name}")
    for name in ("sample_count", "event_count", "activity_count", "completed_activity_count",
                 "interrupted_activity_count", "missed_activity_count"):
        _domain_count(value[name], f"{field} {name}")
    activities = _domain_list(value["activities"], f"{field} activities", allow_empty=True)
    if value["activity_count"] != len(activities):
        raise StudyLifecycleError(f"{field} activity_count does not match activities.")
    allowed_statuses = {"completed", "interrupted", "missed", "infeasible", "unsupported", "inconclusive"}
    seen_ids: set[str] = set()
    counts = {"completed": 0, "interrupted": 0, "missed": 0}
    for index, raw in enumerate(activities):
        item = _domain_object(raw, f"{field} activities[{index}]")
        _domain_fields(item, {
            "activity_id", "opportunity_id", "asset_id", "kind", "start_s", "end_s",
            "delivery_deadline_s", "data_planned_bytes", "data_realized_bytes",
            "requested_energy_wh", "served_energy_wh", "unmet_energy_wh",
        }, f"{field} activities[{index}]")
        if "status" not in item and "disposition" not in item:
            raise StudyLifecycleError(f"{field} activities[{index}] is missing status or disposition.")
        activity_id = _required_text(item["activity_id"], f"{field} activities[{index}].activity_id")
        if activity_id in seen_ids:
            raise StudyLifecycleError(f"{field} activities contain duplicate activity_id {activity_id!r}.")
        seen_ids.add(activity_id)
        _required_text(item["opportunity_id"], f"{field} activities[{index}].opportunity_id")
        _required_text(item["asset_id"], f"{field} activities[{index}].asset_id")
        if item["asset_id"] != value["asset_id"]:
            raise StudyLifecycleError(f"{field} activities[{index}].asset_id does not match the assessed asset.")
        _required_text(item["kind"], f"{field} activities[{index}].kind")
        start = _domain_number(item["start_s"], f"{field} activities[{index}].start_s")
        end = _domain_number(item["end_s"], f"{field} activities[{index}].end_s")
        if end < start:
            raise StudyLifecycleError(f"{field} activities[{index}] has a reversed interval.")
        deadline = item["delivery_deadline_s"]
        if deadline is not None:
            deadline = _domain_number(deadline, f"{field} activities[{index}].delivery_deadline_s")
            if deadline < end - 1.0e-12:
                raise StudyLifecycleError(
                    f"{field} activities[{index}] delivery deadline precedes its activity interval."
                )
        status = _required_text(item.get("status", item.get("disposition")), f"{field} activities[{index}].status")
        if "disposition" in item and item["disposition"] != status:
            raise StudyLifecycleError(f"{field} activities[{index}] status and disposition disagree.")
        if status not in allowed_statuses:
            raise StudyLifecycleError(f"{field} activities[{index}] has unsupported status {status!r}.")
        if status in counts:
            counts[status] += 1
        _domain_number(item["data_planned_bytes"], f"{field} activities[{index}].data_planned_bytes", minimum=0.0)
        _domain_number(item["data_realized_bytes"], f"{field} activities[{index}].data_realized_bytes", minimum=0.0)
        if item["data_realized_bytes"] > item["data_planned_bytes"] + 1.0e-12:
            raise StudyLifecycleError(f"{field} activities[{index}] realizes more data than planned.")
        for name in ("requested_energy_wh", "served_energy_wh", "unmet_energy_wh"):
            _domain_number(item[name], f"{field} activities[{index}].{name}", minimum=0.0)
        if item["served_energy_wh"] > item["requested_energy_wh"] + 1e-12:
            raise StudyLifecycleError(f"{field} activities[{index}] serves more energy than requested.")
        if abs((item["requested_energy_wh"] - item["served_energy_wh"]) - item["unmet_energy_wh"]) > 1e-8:
            raise StudyLifecycleError(f"{field} activities[{index}] energy totals do not reconcile.")
    for name, status in (("completed_activity_count", "completed"),
                         ("interrupted_activity_count", "interrupted"),
                         ("missed_activity_count", "missed")):
        if value[name] != counts[status]:
            raise StudyLifecycleError(f"{field} {name} does not match activity statuses.")
    resources = _domain_object(value["resource_summary"], f"{field} resource_summary")
    _domain_fields(resources, {
        "requested_energy_wh", "served_energy_wh", "unmet_energy_wh",
        "minimum_soc_fraction", "peak_temperature_k", "storage_peak_bytes",
        "initial_storage_bytes", "initial_storage_delivered_bytes",
        "data_produced_bytes", "data_delivered_bytes", "data_undelivered_bytes",
        "delivery_deadline_miss_count",
    }, f"{field} resource_summary")
    for name in (
        "requested_energy_wh", "served_energy_wh", "unmet_energy_wh",
        "initial_storage_bytes", "initial_storage_delivered_bytes",
        "data_produced_bytes", "data_delivered_bytes", "data_undelivered_bytes",
    ):
        _domain_number(resources[name], f"{field} resource_summary {name}", minimum=0.0)
    for name in ("minimum_soc_fraction", "peak_temperature_k", "storage_peak_bytes"):
        if resources[name] is not None:
            _domain_number(resources[name], f"{field} resource_summary {name}", minimum=0.0)
    _domain_count(resources["delivery_deadline_miss_count"], f"{field} resource_summary delivery_deadline_miss_count")
    soc = resources["minimum_soc_fraction"]
    if soc is not None and soc > 1.0:
        raise StudyLifecycleError(f"{field} resource_summary minimum_soc_fraction must not exceed 1.")
    if resources["served_energy_wh"] > resources["requested_energy_wh"] + 1e-12:
        raise StudyLifecycleError(f"{field} resource_summary serves more energy than requested.")
    if abs((resources["requested_energy_wh"] - resources["served_energy_wh"]) - resources["unmet_energy_wh"]) > 1e-8:
        raise StudyLifecycleError(f"{field} resource summary energy does not reconcile.")
    if resources["data_delivered_bytes"] > resources["data_produced_bytes"] + resources["initial_storage_bytes"] + 1e-12:
        raise StudyLifecycleError(f"{field} resource summary delivers more data than available.")
    if resources["initial_storage_delivered_bytes"] > min(
        resources["initial_storage_bytes"], resources["data_delivered_bytes"]
    ) + 1e-8:
        raise StudyLifecycleError(f"{field} initial storage delivery exceeds available or delivered data.")
    if abs(
        resources["data_produced_bytes"] + resources["initial_storage_bytes"] - resources["data_delivered_bytes"]
        - resources["data_undelivered_bytes"]
    ) > 1e-8:
        raise StudyLifecycleError(f"{field} resource summary data totals do not reconcile.")
    digests = _domain_list(value["source_product_sha256s"], f"{field} source_product_sha256s")
    if "schedule_semantic_sha256" in value and digests != [value["schedule_semantic_sha256"]]:
        raise StudyLifecycleError(f"{field} schedule_semantic_sha256 does not match the source product.")
    for index, digest in enumerate(digests):
        _domain_digest(digest, f"{field} source_product_sha256s[{index}]")
    if digests != sorted(set(digests)):
        raise StudyLifecycleError(f"{field} source_product_sha256s must be unique and sorted.")
    _domain_text_list(value["claim_limits"], f"{field} claim_limits")


_CAPABILITY_EVIDENCE_VALIDATORS = {
    "constellation_design": _validate_constellation_design_evidence,
    "conjunction_assessment": _validate_conjunction_assessment_evidence,
    "mission_scheduling": _validate_mission_scheduling_evidence,
    "orbit_lifetime": _validate_orbit_lifetime_evidence,
    "spacecraft_power": _validate_spacecraft_power_evidence,
    "scheduled_resources": _validate_scheduled_resources_evidence,
    "trajectory_targeting": _validate_trajectory_targeting_evidence,
    "aero_pass": _validate_aero_pass_evidence,
    "aero_comparison": _validate_aero_comparison_evidence,
}


def _has_extended_outcome_shape(capability: str, value: Mapping[str, Any]) -> bool:
    """Keep v1 fail-closed status checks while admitting real failure packets."""

    if capability == "trajectory_targeting":
        return (
            all(
                field in value
                for field in (
                    "numeric_backend",
                    "execution_sha256",
                    "message",
                    "convergence_history",
                    "best_execution",
                    "best_constraint_evaluation",
                    "resources",
                )
            )
            and value.get("converged") is False
        )
    if capability == "mission_scheduling":
        return all(
            field in value
            for field in (
                "solver",
                "candidate_count",
                "evaluated_subset_count",
                "feasible_subset_count",
                "selected_count",
                "selected_observation_count",
                "schedule_semantic_sha256",
            )
        )
    if capability == "conjunction_assessment":
        return all(field in value for field in ("baseline", "resources", "limitations"))
    if capability in {"aero_pass", "aero_comparison"}:
        return all(field in value for field in ("execution_sha256", "result_semantic_sha256", "resources"))
    if capability == "scheduled_resources":
        return all(field in value for field in (
            "problem_semantic_sha256", "result_semantic_sha256", "activities",
            "resource_summary", "source_product_sha256s",
        ))
    return False


def _validate_domain_evidence(step: Mapping[str, Any], value: Mapping[str, Any]) -> str:
    contract = CAPABILITY_CONTRACTS[str(step["capability"])]
    if value.get("schema_version") != contract["evidence_schema"]:
        raise StudyLifecycleError(
            f"Evidence for step {step['step_id']!r} has schema {value.get('schema_version')!r}; "
            f"expected {contract['evidence_schema']!r}."
        )
    status = _required_text(value.get("status"), f"evidence status for {step['step_id']}")
    accepted_statuses = set(contract["accepted_statuses"])
    supported_statuses = set(
        supported_outcome_statuses(str(step["capability"]), contract_catalog=CAPABILITY_CONTRACTS)
    )
    if status not in accepted_statuses:
        if status not in supported_statuses or not _has_extended_outcome_shape(str(step["capability"]), value):
            raise StudyLifecycleError(
                f"Evidence for step {step['step_id']!r} has non-accepted status {status!r}; "
                f"expected one of {', '.join(contract['accepted_statuses'])}."
            )
    _CAPABILITY_EVIDENCE_VALIDATORS[str(step["capability"])](value)
    return status


def _resolve_json_pointer(value: Any, pointer: str, field: str) -> Any:
    current = value
    for token in pointer.split("/")[1:]:
        decoded = token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            if decoded not in current:
                raise StudyLifecycleError(f"{field} points to missing object member {decoded!r}.")
            current = current[decoded]
        elif isinstance(current, list):
            if not decoded.isdigit() or int(decoded) >= len(current):
                raise StudyLifecycleError(f"{field} points to invalid array index {decoded!r}.")
            current = current[int(decoded)]
        else:
            raise StudyLifecycleError(f"{field} traverses through a scalar value.")
    return current


def _evidence_record(
    study_id: str,
    plan: Mapping[str, Any],
    retained_root: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    entries: list[dict[str, Any]] = []
    values: dict[str, dict[str, Any]] = {}
    for step in plan["steps"]:
        step_id = step["step_id"]
        relative = Path("evidence") / f"{step_id}.json"
        value, content = _read_json_bytes(retained_root / relative, f"retained evidence for {step_id}")
        status = _validate_domain_evidence(step, value)
        values[step_id] = value
        entries.append(
            {
                "step_id": step_id,
                "capability": step["capability"],
                "schema_version": value["schema_version"],
                "status": status,
                "retained_path": relative.as_posix(),
                "bytes": len(content),
                "sha256": _bytes_sha256(content),
                "semantic_sha256": _semantic_sha256(value),
            }
        )
    try:
        validate_semantic_dependencies(
            plan["steps"],
            values,
            contract_catalog=CAPABILITY_CONTRACTS,
        )
    except CapabilityGraphError as exc:
        raise StudyLifecycleError(str(exc)) from exc
    return (
        {
            "schema_version": STUDY_EVIDENCE_SCHEMA,
            "study_id": study_id,
            "plan_sha256": _semantic_sha256(plan),
            "status": "complete",
            "steps": entries,
        },
        values,
    )


def _run_record(study_id: str, plan: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": STUDY_RUN_SCHEMA,
        "study_id": study_id,
        "plan_sha256": _semantic_sha256(plan),
        "status": "completed",
        "execution_mode": "bound_completed_evidence",
        "resource_profile": plan["resource_profile"],
        "steps": [
            {
                "step_id": item["step_id"],
                "status": "evidence_bound",
                "evidence_sha256": item["sha256"],
            }
            for item in evidence["steps"]
        ],
    }


def _validate_claim_citations(claims: Mapping[str, Any], evidence_values: Mapping[str, Mapping[str, Any]]) -> None:
    for claim in claims["claims"]:
        for reference in claim["evidence"]:
            _resolve_json_pointer(
                evidence_values[reference["step_id"]],
                reference["json_pointer"],
                f"claim {claim['claim_id']!r} evidence pointer",
            )


def _assertion_verification(
    claims: Mapping[str, Any], evidence_values: Mapping[str, Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Evaluate optional machine assertions and return stable status counts."""

    def resolve_assertion_pointer(value: Any, pointer: str) -> Any:
        try:
            return _resolve_json_pointer(value, pointer, "study assertion")
        except StudyLifecycleError as exc:
            # The assertion evaluator classifies absent paths as `missing`.
            # Keep the lifecycle resolver's detailed errors out of that
            # classification boundary while retaining them for regular claim
            # citations.
            raise KeyError(str(exc)) from exc

    outcomes = evaluate_claim_assertions(
        claims,
        evidence_values,
        resolve_pointer=resolve_assertion_pointer,
    )
    counts = {status: 0 for status in ("passed", "failed", "missing", "unsupported", "error", "not_evaluated")}
    for outcome in outcomes:
        for assertion in outcome["assertions"]:
            status = str(assertion["status"])
            if status in counts:
                counts[status] += 1
    return outcomes, {key: value for key, value in counts.items() if value}


def _file_receipt(name: str, value: Mapping[str, Any], content: bytes) -> dict[str, Any]:
    return {
        "path": name,
        "bytes": len(content),
        "sha256": _bytes_sha256(content),
        "semantic_sha256": _semantic_sha256(value),
    }


def _receipt_record(study_id: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    semantic = _semantic_sha256(
        {
            "study_id": study_id,
            "records": [{"path": item["path"], "semantic_sha256": item["semantic_sha256"]} for item in records],
        }
    )
    return {
        "schema_version": STUDY_RECEIPT_SCHEMA,
        "study_id": study_id,
        "status": "verified",
        "records": records,
        "bundle_semantic_sha256": semantic,
        "limitations": [
            "Study replay verifies retained lifecycle records and evidence identity; it does not rerun domain physics.",
            "Scientific recomputation remains governed by each cited capability's authoritative replay contract.",
            "A verified study receipt is engineering provenance, not operational authorization or flight qualification.",
        ],
    }


def build_study_bundle(
    request: StudyRequest | Mapping[str, Any],
    plan: StudyPlan | Mapping[str, Any],
    claims: StudyClaims | Mapping[str, Any],
    evidence_sources: Mapping[str, str | Path],
    output_dir: str | Path,
) -> StudyBundleArtifacts:
    """Retain completed evidence and build one deterministic public study bundle."""

    request_value = request.to_dict() if isinstance(request, StudyRequest) else request
    normalized_request = _normalize_request(request_value)
    plan_value = plan.to_dict() if isinstance(plan, StudyPlan) else plan
    normalized_plan = _normalize_plan(plan_value, normalized_request)
    claims_value = claims.to_dict() if isinstance(claims, StudyClaims) else claims
    normalized_claims = _normalize_claims(claims_value, normalized_request, normalized_plan)
    expected_steps = {item["step_id"] for item in normalized_plan["steps"]}
    supplied_steps = set(evidence_sources)
    if supplied_steps != expected_steps:
        missing = sorted(expected_steps - supplied_steps)
        extra = sorted(supplied_steps - expected_steps)
        details = [*(f"missing={item}" for item in missing), *(f"extra={item}" for item in extra)]
        raise StudyLifecycleError("Evidence bindings must exactly match plan steps: " + ", ".join(details))
    destination_input = Path(output_dir).expanduser()
    if destination_input.is_symlink():
        raise StudyLifecycleError(f"output_dir must not be a symbolic link: {destination_input}.")
    destination = destination_input.resolve()
    if destination.exists():
        raise StudyLifecycleError(f"output_dir must not already exist: {destination}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.building-", dir=destination.parent))
    try:
        evidence_root = temporary / "evidence"
        evidence_root.mkdir()
        by_step = {item["step_id"]: item for item in normalized_plan["steps"]}
        for step_id in sorted(expected_steps):
            source_input = Path(evidence_sources[step_id]).expanduser()
            if source_input.is_symlink():
                raise StudyLifecycleError(f"evidence source for {step_id} must not be a symbolic link: {source_input}.")
            source = source_input.resolve()
            value, content = _read_json_bytes(source, f"evidence source for {step_id}")
            _validate_domain_evidence(by_step[step_id], value)
            (evidence_root / f"{step_id}.json").write_bytes(content)
        evidence_record, evidence_values = _evidence_record(normalized_request["study_id"], normalized_plan, temporary)
        _validate_claim_citations(normalized_claims, evidence_values)
        run_record = _run_record(normalized_request["study_id"], normalized_plan, evidence_record)
        _write_json(temporary / _REQUEST_FILE, normalized_request)
        _write_json(temporary / _PLAN_FILE, normalized_plan)
        _write_json(temporary / _RUN_FILE, run_record)
        _write_json(temporary / _EVIDENCE_FILE, evidence_record)
        _write_json(temporary / _CLAIMS_FILE, normalized_claims)
        root_receipts = [
            _file_receipt(name, *_read_json_bytes(temporary / name, f"study record {name}"))
            for name in _ROOT_RECORD_FILES
        ]
        receipt = _receipt_record(normalized_request["study_id"], root_receipts)
        _write_json(temporary / _RECEIPT_FILE, receipt)
        os.replace(temporary, destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return StudyBundleArtifacts(
        output_dir=destination,
        request_json=destination / _REQUEST_FILE,
        plan_json=destination / _PLAN_FILE,
        run_json=destination / _RUN_FILE,
        evidence_json=destination / _EVIDENCE_FILE,
        claims_json=destination / _CLAIMS_FILE,
        receipt_json=destination / _RECEIPT_FILE,
    )


def _read_bundle_records(
    root: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    if root.is_symlink() or not root.is_dir():
        raise StudyLifecycleError(f"Study bundle must be a regular directory: {root}.")
    actual_root_entries = {path.name for path in root.iterdir()}
    expected_root_entries = {*_ALL_ROOT_FILES, "evidence"}
    if actual_root_entries != expected_root_entries:
        missing = sorted(expected_root_entries - actual_root_entries)
        extra = sorted(actual_root_entries - expected_root_entries)
        details = [*(f"missing={item}" for item in missing), *(f"extra={item}" for item in extra)]
        raise StudyLifecycleError("Study bundle contains an unexpected root artifact set: " + ", ".join(details))
    records: dict[str, dict[str, Any]] = {}
    receipts: list[dict[str, Any]] = []
    for name in _ALL_ROOT_FILES:
        value, content = _read_json_bytes(root / name, name)
        records[name] = value
        if name != _RECEIPT_FILE:
            receipts.append(_file_receipt(name, value, content))
    return records, receipts


def _validate_evidence_inventory(root: Path, plan: Mapping[str, Any]) -> None:
    expected_names = {f"{item['step_id']}.json" for item in plan["steps"]}
    evidence_root = root / "evidence"
    if evidence_root.is_symlink() or not evidence_root.is_dir():
        raise StudyLifecycleError("Study evidence path must be a regular directory.")
    entries = list(evidence_root.iterdir())
    if {path.name for path in entries} != expected_names:
        raise StudyLifecycleError("Study evidence directory contains an unexpected artifact set.")
    for path in entries:
        if path.is_symlink() or not path.is_file():
            raise StudyLifecycleError(f"Study evidence artifact must be a regular file: {path.name}.")


def _verify_study_bundle_snapshot(
    bundle_dir: str | Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, str]]:
    root_input = Path(bundle_dir).expanduser()
    if root_input.is_symlink():
        raise StudyLifecycleError(f"Study bundle must not be a symbolic link: {root_input}.")
    root = root_input.resolve()
    records, root_receipts = _read_bundle_records(root)
    request = _normalize_request(records[_REQUEST_FILE])
    if records[_REQUEST_FILE] != request:
        raise StudyLifecycleError("Persisted study request is not normalized.")
    plan = _normalize_plan(records[_PLAN_FILE], request)
    if records[_PLAN_FILE] != plan:
        raise StudyLifecycleError("Persisted study plan is not normalized and content-bound.")
    claims = _normalize_claims(records[_CLAIMS_FILE], request, plan)
    if records[_CLAIMS_FILE] != claims:
        raise StudyLifecycleError("Persisted study claims are not normalized and content-bound.")
    _validate_evidence_inventory(root, plan)
    expected_evidence, evidence_values = _evidence_record(request["study_id"], plan, root)
    if records[_EVIDENCE_FILE] != expected_evidence:
        raise StudyLifecycleError("Study evidence record does not match the retained evidence files.")
    _validate_claim_citations(claims, evidence_values)
    assertion_outcomes, assertion_status_counts = _assertion_verification(claims, evidence_values)
    expected_run = _run_record(request["study_id"], plan, expected_evidence)
    if records[_RUN_FILE] != expected_run:
        raise StudyLifecycleError("Study run record does not match the bound completed evidence.")
    receipt = records[_RECEIPT_FILE]
    if receipt.get("schema_version") != STUDY_RECEIPT_SCHEMA:
        raise StudyLifecycleError("Study receipt has an unsupported schema version.")
    expected_receipt = _receipt_record(request["study_id"], root_receipts)
    if receipt != expected_receipt:
        raise StudyLifecycleError("Study receipt does not match the authoritative bundle contents.")
    # Check for replacement during verification. Results below use only the
    # records whose bytes matched the receipt and whose contents were validated.
    rechecked_evidence, rechecked_values = _evidence_record(request["study_id"], plan, root)
    if rechecked_evidence != expected_evidence:
        raise StudyLifecycleError("Study evidence changed during verification.")
    _validate_claim_citations(claims, rechecked_values)
    rechecked_assertion_outcomes, rechecked_assertion_status_counts = _assertion_verification(claims, rechecked_values)
    if rechecked_assertion_outcomes != assertion_outcomes or rechecked_assertion_status_counts != assertion_status_counts:
        raise StudyLifecycleError("Study assertions changed during verification.")
    rechecked_records, rechecked_root_receipts = _read_bundle_records(root)
    if rechecked_root_receipts != root_receipts or rechecked_records[_RECEIPT_FILE] != receipt:
        raise StudyLifecycleError("Study records changed during verification.")
    verification = {
        "schema_version": STUDY_VERIFICATION_SCHEMA,
        "status": "verified",
        "study_id": request["study_id"],
        "bundle_semantic_sha256": receipt["bundle_semantic_sha256"],
        "request_sha256": _semantic_sha256(request),
        "plan_sha256": _semantic_sha256(plan),
        "run_sha256": _semantic_sha256(expected_run),
        "evidence_sha256": _semantic_sha256(expected_evidence),
        "claims_sha256": _semantic_sha256(claims),
        "step_count": len(plan["steps"]),
        "claim_count": len(claims["claims"]),
        "non_claim_count": len(claims["non_claims"]),
        "assertion_count": sum(len(item.get("assertions", [])) for item in claims["claims"]),
        "assertion_status_counts": assertion_status_counts,
        "assertion_outcomes": assertion_outcomes,
        "verification_scopes": {
            "integrity": "verified",
            "citations": "verified",
            "assertions": (
                "not_evaluated"
                if not assertion_outcomes
                else "failed"
                if any(assertion_status_counts.get(key, 0) for key in ("failed", "missing", "error"))
                else "not_evaluated"
                if assertion_status_counts.get("not_evaluated", 0)
                else "unsupported"
                if assertion_status_counts.get("unsupported", 0)
                else "passed"
            ),
        },
    }
    outcomes = {
        item["step_id"]: capability_outcome_class(
            item["capability"],
            rechecked_values[item["step_id"]],
            contract_catalog=CAPABILITY_CONTRACTS,
        )
        for item in plan["steps"]
    }
    return verification, records, outcomes


def verify_study_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Verify every record, retained evidence file, citation, and content receipt."""

    verification, _, _ = _verify_study_bundle_snapshot(bundle_dir)
    return verification


def inspect_study_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    verification, records, outcomes = _verify_study_bundle_snapshot(bundle_dir)
    request = records[_REQUEST_FILE]
    plan = records[_PLAN_FILE]
    claims = records[_CLAIMS_FILE]
    return {
        **verification,
        "title": request["title"],
        "question": request["question"],
        "capabilities": request["capabilities"],
        "steps": [
            {
                "step_id": item["step_id"],
                "capability": item["capability"],
                "outcome_class": outcomes[item["step_id"]],
            }
            for item in plan["steps"]
        ],
        "claims": [
            {
                "claim_id": item["claim_id"],
                "statement": item["statement"],
                "validation_level": item["validation_level"],
                "status": item.get("status", "freeform"),
                **({"verification_scope": item["verification_scope"]} if "verification_scope" in item else {}),
                **({"assertions": item["assertions"]} if "assertions" in item else {}),
            }
            for item in claims["claims"]
        ],
        "non_claims": claims["non_claims"],
    }


def replay_study_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    verification = verify_study_bundle(bundle_dir)
    return {**verification, "replay_status": "identity_verified"}


def compare_study_bundles(left_dir: str | Path, right_dir: str | Path) -> dict[str, Any]:
    left, left_records, _ = _verify_study_bundle_snapshot(left_dir)
    right, right_records, _ = _verify_study_bundle_snapshot(right_dir)
    record_differences = [
        name for name in _ROOT_RECORD_FILES
        if _semantic_sha256(left_records[name]) != _semantic_sha256(right_records[name])
    ]
    left_evidence = left_records[_EVIDENCE_FILE]
    right_evidence = right_records[_EVIDENCE_FILE]
    left_steps = {item["step_id"]: item["semantic_sha256"] for item in left_evidence["steps"]}
    right_steps = {item["step_id"]: item["semantic_sha256"] for item in right_evidence["steps"]}
    changed_steps = sorted(
        step_id for step_id in set(left_steps) | set(right_steps) if left_steps.get(step_id) != right_steps.get(step_id)
    )
    same_bundle = left["bundle_semantic_sha256"] == right["bundle_semantic_sha256"]
    return {
        "schema_version": STUDY_COMPARISON_SCHEMA,
        "status": "equivalent" if same_bundle else "different",
        "same_bundle": same_bundle,
        "left_study_id": left["study_id"],
        "right_study_id": right["study_id"],
        "left_bundle_semantic_sha256": left["bundle_semantic_sha256"],
        "right_bundle_semantic_sha256": right["bundle_semantic_sha256"],
        "changed_records": record_differences,
        "changed_evidence_steps": changed_steps,
    }


__all__ = [
    "CAPABILITY_CONTRACTS",
    "MAX_STUDY_EVIDENCE_BYTES",
    "MAX_STUDY_STEPS",
    "STUDY_CLAIMS_SCHEMA",
    "STUDY_COMPARISON_SCHEMA",
    "STUDY_EVIDENCE_SCHEMA",
    "STUDY_PLAN_SCHEMA",
    "STUDY_RECEIPT_SCHEMA",
    "STUDY_REQUEST_SCHEMA",
    "STUDY_RUN_SCHEMA",
    "STUDY_VERIFICATION_SCHEMA",
    "StudyBundleArtifacts",
    "StudyClaims",
    "StudyLifecycleError",
    "StudyPlan",
    "StudyRequest",
    "build_study_bundle",
    "compare_study_bundles",
    "inspect_study_bundle",
    "replay_study_bundle",
    "verify_study_bundle",
]
