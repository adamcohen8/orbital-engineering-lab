"""Capability contracts and semantic dependency checks for OEL studies.

The study lifecycle stores a small, transport-neutral graph.  This module
keeps the graph semantics independent of the bundle writer so a CLI, MCP
adapter, or future study runner can use the same contracts.  A capability
declares the product kinds it consumes and produces, and declares how an
optional upstream product is identified in retained evidence.

The contracts deliberately describe compatibility and evidence bindings.  They
do not authorize execution and they do not execute a domain analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


class CapabilityGraphError(ValueError):
    """Raised when a study graph is structurally or semantically invalid."""


@dataclass(frozen=True)
class DependencyRule:
    """How one retained upstream product binds to a downstream product."""

    upstream_capability: str
    product_kind: str
    upstream_digest_pointer: str
    downstream_digest_pointer: str
    downstream_is_collection: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "upstream_capability": self.upstream_capability,
            "product_kind": self.product_kind,
            "upstream_digest_pointer": self.upstream_digest_pointer,
            "downstream_digest_pointer": self.downstream_digest_pointer,
            "downstream_is_collection": self.downstream_is_collection,
        }


# These are intentionally plain dictionaries at the public boundary.  They
# are easy to serialize into capability catalogs and remain compatible with the
# existing CAPABILITY_CONTRACTS mapping in study_lifecycle.py.
CAPABILITY_GRAPH_CONTRACTS: dict[str, dict[str, Any]] = {
    "constellation_design": {
        "input_product_kinds": ("design_problem", "trajectory"),
        "output_product_kinds": ("constellation_design",),
        "dependency_rules": (),
        "success_statuses": ("complete",),
        "negative_statuses": (),
        "inconclusive_statuses": (),
    },
    "conjunction_assessment": {
        "input_product_kinds": ("trajectory", "covariance"),
        "output_product_kinds": ("conjunction_assessment",),
        "dependency_rules": (),
        "success_statuses": ("completed",),
        "negative_statuses": (),
        "inconclusive_statuses": ("incomplete_search_window",),
    },
    "mission_scheduling": {
        "input_product_kinds": ("opportunity_set", "resource_constraints"),
        "output_product_kinds": ("mission_schedule",),
        "dependency_rules": (),
        "success_statuses": ("complete",),
        "negative_statuses": ("infeasible",),
        "inconclusive_statuses": (),
    },
    "orbit_lifetime": {
        "input_product_kinds": ("trajectory", "environment"),
        "output_product_kinds": ("orbit_lifetime",),
        "dependency_rules": (),
        "success_statuses": ("completed",),
        "negative_statuses": (),
        "inconclusive_statuses": (),
    },
    "spacecraft_power": {
        "input_product_kinds": ("trajectory", "mission_schedule", "power_problem"),
        "output_product_kinds": ("spacecraft_power",),
        "dependency_rules": (
            DependencyRule(
                upstream_capability="mission_scheduling",
                product_kind="mission_schedule",
                upstream_digest_pointer="/schedule_semantic_sha256",
                downstream_digest_pointer="/source_product_sha256s",
            ),
        ),
        "success_statuses": ("completed",),
        "negative_statuses": (),
        "inconclusive_statuses": (),
    },
    "scheduled_resources": {
        "input_product_kinds": (
            "mission_schedule",
            "resource_problem",
            "trajectory",
            "vehicle_definition",
        ),
        "output_product_kinds": ("scheduled_resources",),
        "dependency_rules": (
            DependencyRule(
                upstream_capability="mission_scheduling",
                product_kind="mission_schedule",
                upstream_digest_pointer="/schedule_semantic_sha256",
                downstream_digest_pointer="/source_product_sha256s",
            ),
        ),
        "success_statuses": ("completed",),
        "negative_statuses": ("infeasible",),
        "inconclusive_statuses": ("inconclusive", "incomplete", "unsupported"),
    },
    "trajectory_targeting": {
        "input_product_kinds": ("targeting_problem", "trajectory"),
        "output_product_kinds": ("trajectory_solution",),
        "dependency_rules": (),
        "success_statuses": ("converged",),
        "negative_statuses": ("infeasible",),
        "inconclusive_statuses": (
            "event_refinement_failed",
            "missed_event",
            "jacobian_failed",
            "rank_deficient",
            "non_convergent",
            "repropagation_failed",
        ),
    },
    "aero_pass": {
        "input_product_kinds": ("aero_pass_problem",),
        "output_product_kinds": ("aero_pass",),
        "dependency_rules": (),
        "success_statuses": ("completed",),
        "negative_statuses": ("infeasible",),
        "inconclusive_statuses": ("inconclusive",),
    },
    "aero_comparison": {
        "input_product_kinds": ("aero_comparison_problem", "aero_pass"),
        "output_product_kinds": ("aero_comparison",),
        "dependency_rules": (
            DependencyRule(
                upstream_capability="aero_pass",
                product_kind="aero_pass",
                upstream_digest_pointer="/result_semantic_sha256",
                downstream_digest_pointer="/source_product_sha256s",
            ),
        ),
        "success_statuses": ("completed",),
        "negative_statuses": ("infeasible",),
        "inconclusive_statuses": ("inconclusive",),
    },
}


def _contract(contract_catalog: Mapping[str, Mapping[str, Any]], capability: str) -> Mapping[str, Any]:
    try:
        return contract_catalog[capability]
    except KeyError as exc:
        raise CapabilityGraphError(f"Unknown study capability {capability!r}.") from exc


def _dependency_rules(contract: Mapping[str, Any]) -> tuple[DependencyRule, ...]:
    raw = contract.get("dependency_rules", ())
    result: list[DependencyRule] = []
    for item in raw:
        if isinstance(item, DependencyRule):
            result.append(item)
            continue
        if not isinstance(item, Mapping):
            raise CapabilityGraphError("Capability dependency rules must be objects.")
        try:
            result.append(
                DependencyRule(
                    upstream_capability=str(item["upstream_capability"]),
                    product_kind=str(item["product_kind"]),
                    upstream_digest_pointer=str(item["upstream_digest_pointer"]),
                    downstream_digest_pointer=str(item["downstream_digest_pointer"]),
                    downstream_is_collection=bool(item.get("downstream_is_collection", True)),
                )
            )
        except (KeyError, TypeError) as exc:
            raise CapabilityGraphError("Capability dependency rule is missing required fields.") from exc
    return tuple(result)


def capability_outcome_class(
    capability: str,
    evidence: Mapping[str, Any],
    *,
    contract_catalog: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """Classify a domain result without conflating execution with feasibility.

    The returned classes are ``workflow_success``, ``negative_result`` and
    ``inconclusive``.  A successful execution can therefore report an
    infeasible schedule or an infeasible targeting problem without being
    treated as a failed computation.
    """

    catalog = CAPABILITY_GRAPH_CONTRACTS if contract_catalog is None else contract_catalog
    contract = _contract(catalog, capability)
    status = str(evidence.get("status", "")).strip()
    if status in set(contract.get("negative_statuses", ())):
        return "negative_result"
    if status in set(contract.get("inconclusive_statuses", ())):
        return "inconclusive"
    if capability == "constellation_design" and evidence.get("recommended_design_id") is None:
        candidates = evidence.get("candidate_results", ())
        if isinstance(candidates, Sequence) and not any(
            isinstance(item, Mapping) and bool(item.get("feasible")) for item in candidates
        ):
            return "negative_result"
    if capability == "spacecraft_power" and evidence.get("feasibility") == "infeasible":
        return "negative_result"
    return "workflow_success" if status in set(contract.get("success_statuses", ())) else "inconclusive"


def supported_outcome_statuses(
    capability: str,
    *,
    contract_catalog: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, ...]:
    catalog = CAPABILITY_GRAPH_CONTRACTS if contract_catalog is None else contract_catalog
    contract = _contract(catalog, capability)
    statuses = {
        *contract.get("success_statuses", ()),
        *contract.get("negative_statuses", ()),
        *contract.get("inconclusive_statuses", ()),
    }
    return tuple(sorted(str(item) for item in statuses))


def _pointer(value: Mapping[str, Any], pointer: str, *, field: str) -> Any:
    if not pointer.startswith("/"):
        raise CapabilityGraphError(f"{field} must be a JSON pointer beginning with '/'.")
    current: Any = value
    for token in pointer.split("/")[1:]:
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping):
            if token not in current:
                raise CapabilityGraphError(f"{field} points to missing member {token!r}.")
            current = current[token]
        elif isinstance(current, list):
            if not token.isdigit() or int(token) >= len(current):
                raise CapabilityGraphError(f"{field} points to invalid array index {token!r}.")
            current = current[int(token)]
        else:
            raise CapabilityGraphError(f"{field} traverses a scalar value.")
    return current


def validate_capability_graph(
    steps: Sequence[Mapping[str, Any]],
    *,
    requested_capabilities: Sequence[str] | None = None,
    contract_catalog: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, ...]:
    """Validate dependency compatibility and return a deterministic order."""

    catalog = CAPABILITY_GRAPH_CONTRACTS if contract_catalog is None else contract_catalog
    step_by_id: dict[str, Mapping[str, Any]] = {}
    for step in steps:
        if not isinstance(step, Mapping):
            raise CapabilityGraphError("Study graph steps must be objects.")
        step_id = step.get("step_id")
        capability = str(step.get("capability", ""))
        if not isinstance(step_id, str) or not step_id.strip() or step_id in step_by_id:
            raise CapabilityGraphError(f"Study graph step IDs must be unique and non-empty: {step_id!r}.")
        _contract(catalog, capability)
        step_by_id[step_id] = step
    if not step_by_id:
        raise CapabilityGraphError("Study graph must contain at least one step.")
    requested = None if requested_capabilities is None else set(str(item) for item in requested_capabilities)
    if requested is not None and {str(item.get("capability", "")) for item in steps} != requested:
        raise CapabilityGraphError("Study graph capabilities do not match the requested capability set.")
    known_steps = set(step_by_id)
    dependencies: dict[str, set[str]] = {}
    for step_id, step in step_by_id.items():
        raw_dependencies = step.get("depends_on", ())
        if not isinstance(raw_dependencies, Sequence) or isinstance(raw_dependencies, (str, bytes)):
            raise CapabilityGraphError(f"Study graph dependencies for {step_id!r} must be a sequence.")
        if any(not isinstance(item, str) for item in raw_dependencies):
            raise CapabilityGraphError(f"Study graph dependencies for {step_id!r} must be step IDs.")
        dependencies[step_id] = set(raw_dependencies)
        if len(dependencies[step_id]) != len(raw_dependencies):
            raise CapabilityGraphError(f"Study graph dependencies for {step_id!r} must be unique.")
        if step_id in dependencies[step_id]:
            raise CapabilityGraphError(f"Study graph step {step_id!r} cannot depend on itself.")
        missing = sorted(dependencies[step_id] - known_steps)
        if missing:
            raise CapabilityGraphError(
                f"Study graph step {step_id!r} has unknown dependencies: {', '.join(missing)}."
            )
    order = _capability_step_order(dependencies)
    for step_id, step in step_by_id.items():
        contract = _contract(catalog, str(step["capability"]))
        rules = {rule.upstream_capability: rule for rule in _dependency_rules(contract)}
        for dependency_id in sorted(dependencies[step_id]):
            upstream_capability = str(step_by_id[dependency_id]["capability"])
            if upstream_capability not in rules:
                raise CapabilityGraphError(
                    f"Study graph does not declare a compatible {upstream_capability!r} dependency "
                    f"for {step['capability']!r}."
                )
    return tuple(order)


def _capability_step_order(dependencies: dict[str, set[str]]) -> list[str]:
    # Custom str comparisons can tie distinct IDs. Preserve the input
    # order of each ready layer before the original stable sort.
    if any(type(step_id) is not str for step_id in dependencies):
        pending = dependencies.copy()
        order: list[str] = []
        while pending:
            resolved = set(order)
            ready = sorted(step_id for step_id, deps in pending.items() if deps <= resolved)
            if not ready:
                raise CapabilityGraphError("Study graph dependencies contain a cycle.")
            order.extend(ready)
            for step_id in ready:
                pending.pop(step_id)
        return order

    # Process a complete sorted layer at a time. A newly unblocked child
    # must follow every step that was ready at the start of this layer.
    remaining = {step_id: len(parents) for step_id, parents in dependencies.items()}
    children: dict[str, list[str]] = {}
    for step_id, parents in dependencies.items():
        for parent in parents:
            children.setdefault(parent, []).append(step_id)
    ready = [step_id for step_id, count in remaining.items() if not count]
    order = []
    while ready:
        layer = sorted(ready)
        order.extend(layer)
        ready = []
        for parent in layer:
            for child in children.get(parent, ()):
                remaining[child] -= 1
                if remaining[child] == 0:
                    ready.append(child)
    if len(order) != len(dependencies):
        raise CapabilityGraphError("Study graph dependencies contain a cycle.")
    return order


def validate_semantic_dependencies(
    steps: Sequence[Mapping[str, Any]],
    evidence_by_step: Mapping[str, Mapping[str, Any]],
    *,
    contract_catalog: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """Verify declared upstream products are present in downstream evidence."""

    catalog = CAPABILITY_GRAPH_CONTRACTS if contract_catalog is None else contract_catalog
    validate_capability_graph(steps, contract_catalog=catalog)
    by_id = {str(step["step_id"]): step for step in steps}
    for step_id, step in by_id.items():
        downstream = evidence_by_step.get(step_id)
        if not isinstance(downstream, Mapping):
            raise CapabilityGraphError(f"Missing evidence for study graph step {step_id!r}.")
        if step["capability"] == "scheduled_resources" and len(step.get("depends_on", ())) != 1:
            raise CapabilityGraphError("scheduled-resources evidence requires exactly one mission schedule parent.")
        contract = _contract(catalog, str(step["capability"]))
        rules = {rule.upstream_capability: rule for rule in _dependency_rules(contract)}
        for dependency_id in step.get("depends_on", ()):
            upstream_step = by_id[str(dependency_id)]
            upstream = evidence_by_step.get(str(dependency_id))
            if not isinstance(upstream, Mapping):
                raise CapabilityGraphError(f"Missing upstream evidence for study graph step {dependency_id!r}.")
            rule = rules[str(upstream_step["capability"])]
            digest = _pointer(upstream, rule.upstream_digest_pointer, field=f"{dependency_id} product digest")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise CapabilityGraphError(f"{dependency_id} product digest must be a lowercase SHA-256 digest.")
            target = _pointer(downstream, rule.downstream_digest_pointer, field=f"{step_id} product binding")
            if rule.downstream_is_collection:
                if not isinstance(target, Sequence) or isinstance(target, (str, bytes)) or digest not in target:
                    raise CapabilityGraphError(
                        f"Study graph step {step_id!r} does not bind the retained "
                        f"{rule.product_kind.removeprefix('mission_').replace('_', ' ')} "
                        f"from dependency {dependency_id!r}."
                    )
            elif target != digest:
                raise CapabilityGraphError(
                    f"Study graph step {step_id!r} binds a different {rule.product_kind} digest "
                    f"from dependency {dependency_id!r}."
                )


def capability_catalog(*, contract_catalog: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Return JSON-compatible capability metadata for discovery surfaces."""

    catalog = CAPABILITY_GRAPH_CONTRACTS if contract_catalog is None else contract_catalog
    result: dict[str, dict[str, Any]] = {}
    for name, value in sorted(catalog.items()):
        result[name] = {
            key: [item.to_dict() if isinstance(item, DependencyRule) else item for item in raw]
            if isinstance(raw, tuple)
            else raw
            for key, raw in value.items()
        }
        result[name]["contract_version"] = f"oel.study_capability.{name}.v1"
    return result


__all__ = [
    "CAPABILITY_GRAPH_CONTRACTS",
    "CapabilityGraphError",
    "DependencyRule",
    "capability_catalog",
    "capability_outcome_class",
    "supported_outcome_statuses",
    "validate_capability_graph",
    "validate_semantic_dependencies",
]
