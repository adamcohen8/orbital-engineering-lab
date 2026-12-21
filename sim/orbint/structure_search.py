"""Bounded targeted and finite structure searches.

This module owns the search bookkeeping around the typed structure fitter.  It
does not propagate a trajectory or score an observation itself.  A plan fixes
the admissible candidates, aliases, controls and budgets.  Issuing a search
fits the discovery arc once, ranking scores a selection arc once, and
confirmation scores a separate arc once.  The separation makes it possible to
audit search breadth without turning repeated labels into extra evidence.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from sim.estimation.augmented_dynamics import canonical_digest

from .comparison_contract import digest, text
from .delivery import _open, _seal

REQUEST = "oel.orbint.structure_search_request.v1"
PLAN = "oel.orbint.structure_search_plan.v1"
ISSUE = "oel.orbint.structure_search_issue.v1"
RANK = "oel.orbint.structure_search_rank.v1"
CONFIRMATION = "oel.orbint.structure_search_confirmation.v1"

_FAMILIES = {
    "formation": frozenset(
        {"free", "offset", "in_plane", "bounded", "circle_ic_positive", "circle_ic_negative", "feedback"}
    ),
    "cislunar": frozenset({"free", "L1_N", "L1_S", "L2_N", "L2_S"}),
}
_DOMAIN_FIELDS = "schema domain mode candidates grid control_ids budget selection_times_s confirmation_times_s"

ROUTES = {
    "compile_structure_search": (
        "compute",
        "request expected_sha256",
        "",
        "Freeze targeted or exhaustive geometries, optional formation force_models, controls and confirmation.",
    ),
    "plan_structure_search": (
        "compute",
        "request expected_sha256",
        "",
        "Alias for compile_structure_search for analysts who call the result a plan.",
    ),
    "issue_structure_search": (
        "compute",
        "plan expected_sha256 structure_request structure_request_sha256",
        "",
        "Fit one discovery arc and retain only the planned structure models.",
    ),
    "rank_structure_search": (
        "compute",
        "issue expected_sha256 observations observations_sha256",
        "",
        "Score planned models once on a frozen selection arc and retain aliases and controls.",
    ),
    "confirm_structure_search": (
        "compute",
        "issue rank expected_sha256 rank_sha256 observations observations_sha256",
        "",
        "Score the same frozen models once on an independent confirmation arc.",
    ),
    "inspect_structure_search": (
        "read",
        "packet expected_sha256",
        "",
        "Inspect a search packet's coverage and evidence pins without running a fitter.",
    ),
}


def _fields(value: Any, names: str, field: str = "request") -> None:
    if not isinstance(value, Mapping) or set(value) != set(names.split()):
        raise ValueError(f"{field} must contain exactly these fields: {names}")


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def _bool(value: Any, field: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{field} must be boolean")
    return value


def _id(value: Any, field: str) -> str:
    return text(value)


def _aliases(value: Any, field: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{field} must be a list of nonempty identifiers")
    if len(set(value)) != len(value):
        raise ValueError(f"{field} contains duplicate aliases")
    return list(value)


def _fixed_member_id(branch: str, z_offset_km: float) -> str:
    """Use the fitter's stable ID while keeping planning import-light."""
    try:
        from sim.estimation.structure_fits import fixed_member_id
    except (ImportError, AttributeError):
        return f"{branch}@{z_offset_km:g}"
    return fixed_member_id(branch, z_offset_km)


def _times(value: Any, field: str) -> list[float]:
    if not isinstance(value, list) or not 1 <= len(value) <= 128:
        raise ValueError(f"{field} must contain 1 to 128 epochs")
    result = [_number(item, f"{field}[]") for item in value]
    if result[0] <= 0 or any(later <= earlier for earlier, later in zip(result, result[1:])):
        raise ValueError(f"{field} must be strictly increasing and after issue")
    return result


def _candidate(raw: Mapping[str, Any], domain: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("Each structure candidate must be an object")
    allowed = {"id", "family", "branch", "z_offset_km", "refine_member", "control", "aliases", "policy"}
    extra = set(raw) - allowed
    if extra:
        raise ValueError(f"Candidate contains unsupported fields: {sorted(extra)}")
    cid = _id(raw.get("id"), "candidate.id")
    family = raw.get("family")
    branch = raw.get("branch")
    if domain == "cislunar":
        if family is None:
            family = "halo" if branch else "free"
        if family not in {"halo", "free"}:
            raise ValueError("Cislunar structures use family halo or free")
        if family == "halo":
            branch = _id(branch, "candidate.branch")
            if branch not in _FAMILIES[domain]:
                raise ValueError(f"Unsupported cislunar branch {branch!r}")
        elif branch is not None:
            raise ValueError("A free cislunar candidate cannot declare a branch")
    else:
        family = _id(family, "candidate.family")
        if family not in _FAMILIES[domain]:
            raise ValueError(f"Unsupported formation structure family {family!r}")
        if branch is not None:
            raise ValueError("Formation candidates do not declare a branch")
    offset = raw.get("z_offset_km")
    if offset is not None:
        offset = _number(offset, "candidate.z_offset_km")
        if domain != "cislunar" or family != "halo" or not -100 <= offset <= 100:
            raise ValueError("z_offset_km is only supported for cislunar halo candidates in [-100, 100]")
    refine = raw.get("refine_member", False if offset is not None else (True if domain == "cislunar" else False))
    _bool(refine, "candidate.refine_member")
    if offset is not None and refine:
        raise ValueError("A candidate with z_offset_km requires refine_member=false")
    control = _bool(raw.get("control", False), "candidate.control")
    aliases = _aliases(raw.get("aliases"), "candidate.aliases")
    policy = raw.get("policy")
    if policy is not None and not isinstance(policy, Mapping):
        raise ValueError("candidate.policy must be an object")
    owner_id = (
        "free"
        if family == "free"
        else (
            _fixed_member_id(branch, offset)
            if domain == "cislunar" and offset is not None
            else (branch if domain == "cislunar" else ("formation_feedback" if family == "feedback" else family))
        )
    )
    concept = {"domain": domain, "family": family, "branch": branch, "policy": policy}
    variant = dict(concept, z_offset_km=offset, refine_member=refine)
    return dict(
        id=cid,
        family=family,
        branch=branch,
        z_offset_km=offset,
        refine_member=refine,
        control=control,
        aliases=aliases,
        policy=deepcopy(policy),
        owner_id=owner_id,
        concept_id=canonical_digest(concept),
        variant_id=canonical_digest(variant),
    )


def _grid(request: Mapping[str, Any], domain: str) -> list[dict[str, Any]]:
    grid = request.get("grid")
    if grid is None:
        raise ValueError("Exhaustive mode requires a finite grid")
    if not isinstance(grid, Mapping):
        raise ValueError("grid must be an object")
    if domain == "cislunar":
        if set(grid) != {"branches", "z_offsets_km", "refine_member"}:
            raise ValueError("Cislunar grid requires branches, z_offsets_km and refine_member")
        branches = grid["branches"]
        offsets = grid["z_offsets_km"]
        if not isinstance(branches, list) or not branches or len(set(branches)) != len(branches):
            raise ValueError("grid.branches must be a nonempty distinct list")
        if not isinstance(offsets, list) or not offsets or len(offsets) > 128:
            raise ValueError("grid.z_offsets_km must contain 1 to 128 values")
        _bool(grid["refine_member"], "grid.refine_member")
        if grid["refine_member"]:
            raise ValueError("A cislunar fixed-member grid requires refine_member=false")
        # The unrestricted state is a mandatory control for every structural
        # search.  It is part of the finite design even though the grid names
        # only periodic families.
        candidates = [dict(id="free", family="free", control=True)]
        for branch in branches:
            for offset in offsets:
                candidates.append(
                    dict(
                        id=f"{branch}@{float(offset):g}",
                        family="halo",
                        branch=branch,
                        z_offset_km=offset,
                        refine_member=False,
                    )
                )
        return candidates
    if set(grid) != {"families", "feedback_policy"}:
        raise ValueError("Formation grid requires families and feedback_policy")
    families = grid["families"]
    if not isinstance(families, list) or not families or len(set(families)) != len(families):
        raise ValueError("grid.families must be a nonempty distinct list")
    policy = grid["feedback_policy"]
    if policy is not None and not isinstance(policy, Mapping):
        raise ValueError("grid.feedback_policy must be an object or null")
    candidates = [] if "free" in families else [dict(id="free", family="free", control=True)]
    candidates.extend(
        dict(id=str(family), family=family, policy=policy if family == "feedback" else None) for family in families
    )
    return candidates


def _expanded(request: Mapping[str, Any]) -> list[dict[str, Any]]:
    _fields(
        request,
        _DOMAIN_FIELDS + (" force_models" if isinstance(request, Mapping) and "force_models" in request else ""),
    )
    if request["schema"] != REQUEST:
        raise ValueError("Unknown structure-search request schema")
    domain, mode = request["domain"], request["mode"]
    if domain not in _FAMILIES or mode not in {"targeted", "exhaustive"}:
        raise ValueError("Use formation or cislunar with targeted or exhaustive mode")
    selection = _times(request["selection_times_s"], "selection_times_s")
    confirmation = _times(request["confirmation_times_s"], "confirmation_times_s")
    if set(selection).intersection(confirmation) or selection[-1] >= confirmation[0]:
        raise ValueError("Selection and confirmation epochs must be disjoint adjacent intervals")
    raw = request["candidates"] if mode == "targeted" else _grid(request, domain)
    if not isinstance(raw, list) or not raw:
        raise ValueError("Provide at least one structure candidate")
    candidates = [_candidate(item, domain) for item in raw]
    ids = [row["id"] for row in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate identifiers must be distinct")
    if not isinstance(request["control_ids"], list) or not request["control_ids"]:
        raise ValueError("Declare at least one control candidate")
    if len(set(request["control_ids"])) != len(request["control_ids"]):
        raise ValueError("control_ids must be distinct")
    controls = set(request["control_ids"]) | {row["id"] for row in candidates if row["control"]}
    if not controls <= set(ids):
        raise ValueError("Every control must identify a declared candidate")
    if not any(row["family"] != "free" for row in candidates):
        raise ValueError("A structure search requires at least one non-free model")
    budget = request["budget"]
    _fields(budget, "max_candidates max_fit_evaluations reserve_confirmation", "budget")
    for key in ("max_candidates", "max_fit_evaluations", "reserve_confirmation"):
        if type(budget[key]) is not int or budget[key] < 1:
            raise ValueError(f"budget.{key} must be a positive integer")
    if mode == "targeted" and request["grid"] is not None:
        raise ValueError("Targeted mode must not carry a grid")
    if mode == "exhaustive" and request["grid"] is None:
        raise ValueError("Exhaustive mode requires a grid")
    if "force_models" in request:
        from .formation_forces import expand_forces

        if domain != "formation":
            raise ValueError("ONP force models require formation domain")
        for row in candidates:
            row["control"] = row["id"] in controls
        candidates = expand_forces(candidates, request["force_models"])
    return candidates


def compile_structure_search(request: Mapping[str, Any], expected_sha256: str) -> dict[str, Any]:
    if digest(expected_sha256) != canonical_digest(request):
        raise ValueError("Changed structure-search request")
    candidates = _expanded(request)
    domain, mode = request["domain"], request["mode"]
    primary, aliases, seen = [], [], {}
    for row in candidates:
        identity = row["variant_id"]
        if identity in seen:
            primary_row = seen[identity]
            primary_row["aliases"].append(row["id"])
            aliases.append(dict(alias=row["id"], canonical_id=primary_row["id"], concept_id=row["concept_id"]))
        else:
            row = deepcopy(row)
            seen[identity] = row
            primary.append(row)
    owner_variants = {}
    for row in primary:
        owner_variants.setdefault(row["owner_id"], set()).add(row["variant_id"])
    unsupported = [
        dict(
            status="multiple_settings_for_one_owner",
            owner_id=owner,
            candidate_ids=[row["id"] for row in primary if row["owner_id"] == owner],
        )
        for owner, variants in sorted(owner_variants.items())
        if len(variants) > 1
    ]
    control_ids = set(request["control_ids"])
    if "force_models" in request:
        control_ids = {row["id"] for row in candidates if row["control"]}
    resolved_controls = []
    for cid in sorted(control_ids):
        match = next((row for row in primary if row["id"] == cid or cid in row["aliases"]), None)
        if match is None:
            raise ValueError(f"Control {cid!r} was removed by alias normalization")
        resolved_controls.append(match["id"])
        match["control"] = True
    budget = request["budget"]
    deferred = max(0, len(primary) - budget["max_candidates"])
    executable = primary[: budget["max_candidates"]]
    missing_controls = sorted(set(resolved_controls) - {row["id"] for row in executable})
    missing_nonfree = not any(row["family"] != "free" for row in executable)
    fit_evaluations = len(request.get("force_models", [None])) if executable else 0
    budget_exhausted = bool(
        deferred or missing_controls or missing_nonfree or fit_evaluations > budget["max_fit_evaluations"]
    )
    concepts = {}
    for row in primary:
        concepts.setdefault(row["concept_id"], []).append(row["id"])
    return _seal(
        dict(
            schema=PLAN,
            **({"force_models": deepcopy(request["force_models"])} if "force_models" in request else {}),
            request_sha256=expected_sha256,
            domain=domain,
            mode=mode,
            selection_times_s=_times(request["selection_times_s"], "selection_times_s"),
            confirmation_times_s=_times(request["confirmation_times_s"], "confirmation_times_s"),
            candidates=executable,
            deferred=[row["id"] for row in primary[len(executable) :]],
            aliases=aliases,
            concepts=[dict(concept_id=key, candidate_ids=value) for key, value in sorted(concepts.items())],
            controls=resolved_controls,
            unsupported=unsupported,
            budget=deepcopy(budget),
            counts=dict(
                proposed=len(candidates),
                unique=len(primary),
                aliases=len(aliases),
                concepts=len(concepts),
                executable=len(executable),
                deferred=deferred,
                fit_evaluations=fit_evaluations,
                selection_scores=len(executable),
                confirmation_reserve=budget["reserve_confirmation"],
            ),
            status="budget_exhausted" if budget_exhausted else ("unsupported" if unsupported else "planned"),
            issues=(
                [
                    dict(
                        status="budget_exhausted",
                        missing_controls=missing_controls,
                        missing_nonfree=missing_nonfree,
                        deferred=deferred,
                    )
                ]
                if budget_exhausted
                else []
            )
            + ([dict(status="owner_settings_conflict", owners=unsupported)] if unsupported else []),
            scope="Plan bookkeeping only. No propagator or observations were opened.",
        )
    )


plan_structure_search = compile_structure_search


def _fit_owner(request: Mapping[str, Any], expected_sha256: str) -> dict[str, Any]:
    from .structures import fit_structure

    return fit_structure(request, expected_sha256)


def _window_fit(
    fit: Mapping[str, Any], window: list[float], all_times: list[float], root_request_sha256: str
) -> dict[str, Any]:
    """Project one union fit into a scheduled prediction window."""
    data = deepcopy(fit["data"])
    request = deepcopy(data["request"])
    request["future_s"] = list(window)
    indices = [all_times.index(epoch) for epoch in window]
    blocks = [index for epoch in indices for index in range(6 * epoch, 6 * epoch + 6)]
    models = []
    for model in data.get("models", []):
        row = deepcopy(model)
        if "predictions" in row:
            row["predictions"] = [row["predictions"][index] for index in indices]
        if "prediction_covariance" in row:
            covariance = row["prediction_covariance"]
            row["prediction_covariance"] = [[covariance[i][j] for j in blocks] for i in blocks]
        models.append(row)
    data["request"] = request
    data["request_sha256"] = canonical_digest(request)
    data["source_request_sha256"] = root_request_sha256
    data["models"] = models
    data["forecast_window_s"] = list(window)
    return _seal(data)


def _compare_owner(
    fit: Mapping[str, Any], observations: Mapping[str, Any], fit_sha256: str, observations_sha256: str
) -> dict[str, Any]:
    from .structures import compare_structures

    return compare_structures(fit, observations, fit_sha256, observations_sha256)


def _derived_structure_request(request: Mapping[str, Any], plan_data: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """Restrict owner settings to the frozen candidates and pin the source."""
    derived = deepcopy(request)
    settings = derived.get("settings")
    if not isinstance(settings, Mapping):
        raise ValueError("Structure request settings must be an object")
    settings = dict(settings)
    candidates = plan_data["candidates"]
    if plan_data["domain"] == "cislunar":
        branches = sorted(
            {row["branch"] for row in candidates if row["branch"] is not None and row["z_offset_km"] is None}
        )
        members = [
            {"branch": row["branch"], "z_offset_km": row["z_offset_km"]}
            for row in candidates
            if row["z_offset_km"] is not None
        ]
        if members and settings.get("refine_member", False):
            raise ValueError("Fixed-member candidates require refine_member=false")
        if branches:
            requested_refine = settings.get("refine_member")
            if type(requested_refine) is not bool:
                raise ValueError("Cislunar branch candidates require boolean settings.refine_member")
            if any(row["refine_member"] != requested_refine for row in candidates if row["branch"] in branches):
                raise ValueError("Candidate refine_member differs from supplied settings")
        settings["branches"] = branches
        settings["members"] = members
        if not branches:
            settings["refine_member"] = False
    else:
        onp = settings.get("onp")
        if "force_models" in plan_data:
            _fields(onp, "chief_initial_state_eci_km_s integration_substep_s", "settings.onp")
            settings["onp"] = dict(
                onp,
                force_models=deepcopy(plan_data["force_models"]),
                families=sorted({c["family"] for c in candidates}),
            )
        elif isinstance(onp, Mapping) and "force_models" in onp:
            raise ValueError("Freeze force_models in the search plan before issue")
        elif isinstance(onp, Mapping) and isinstance(onp.get("force_model"), dict):
            _fields(onp, "chief_initial_state_eci_km_s integration_substep_s force_model", "settings.onp")
            settings["onp"] = dict(onp, families=sorted({"free"} | {c["family"] for c in candidates}))
        feedback = [row for row in candidates if row["family"] == "feedback"]
        supplied = settings.get("policy")
        if feedback:
            expected = feedback[0]["policy"]
            if supplied is None or canonical_digest(supplied) != canonical_digest(expected):
                raise ValueError("Formation feedback candidate policy differs from supplied settings")
        elif supplied is not None:
            raise ValueError("Formation policy supplied without a feedback candidate")
    derived["settings"] = settings
    return derived, canonical_digest(derived)


def issue_structure_search(
    plan: Mapping[str, Any], expected_sha256: str, structure_request: Mapping[str, Any], structure_request_sha256: str
) -> dict[str, Any]:
    plan_data = _open(plan, PLAN, digest(expected_sha256))
    if plan_data["status"] != "planned":
        return _seal(
            dict(schema=ISSUE, status="review_required", plan_sha256=expected_sha256, reason=plan_data["status"])
        )
    if digest(structure_request_sha256) != canonical_digest(structure_request):
        raise ValueError("Changed structure request")
    if structure_request.get("domain") != plan_data["domain"]:
        raise ValueError("Structure request domain differs from frozen search")
    if structure_request.get("future_s") != plan_data["selection_times_s"] + plan_data["confirmation_times_s"]:
        raise ValueError("Structure request must freeze the adjacent selection and confirmation epochs")
    derived_request, derived_request_sha256 = _derived_structure_request(structure_request, plan_data)
    fitted = _fit_owner(derived_request, derived_request_sha256)
    models = fitted["data"].get("models", [])
    by_owner = {row["id"]: row for row in models}
    selected = []
    missing = []
    for candidate in plan_data["candidates"]:
        owner = candidate["owner_id"]
        if owner in by_owner and by_owner[owner] not in selected:
            selected.append(by_owner[owner])
        elif owner not in by_owner:
            missing.append(candidate["id"])
    if "free" in by_owner and by_owner["free"] not in selected:
        selected.insert(0, by_owner["free"])
    if missing:
        return _seal(
            dict(
                schema=ISSUE,
                status="review_required",
                plan_sha256=expected_sha256,
                reason="missing_models",
                missing=missing,
                fit_sha256=fitted["sha256"],
            )
        )
    selected_fit = _seal(
        dict(
            fitted["data"],
            models=selected,
            status="issued" if all(row.get("status") == "fitted" for row in selected) else "review_required",
        )
    )
    all_times = plan_data["selection_times_s"] + plan_data["confirmation_times_s"]
    selection_fit = _window_fit(selected_fit, plan_data["selection_times_s"], all_times, structure_request_sha256)
    confirmation_fit = _window_fit(selected_fit, plan_data["confirmation_times_s"], all_times, structure_request_sha256)
    return _seal(
        dict(
            schema=ISSUE,
            status="issued" if selected_fit["data"]["status"] == "issued" else "review_required",
            plan_sha256=expected_sha256,
            structure_request_sha256=structure_request_sha256,
            derived_structure_request_sha256=derived_request_sha256,
            fit=selection_fit,
            fit_sha256=selection_fit["sha256"],
            confirmation_fit=confirmation_fit,
            confirmation_fit_sha256=confirmation_fit["sha256"],
            candidates=plan_data["candidates"],
            candidate_ids=[row["id"] for row in plan_data["candidates"]],
            aliases=plan_data["aliases"],
            selection_times_s=plan_data["selection_times_s"],
            confirmation_times_s=plan_data["confirmation_times_s"],
            counts=dict(
                fit_calls=1,
                models=len(selected),
                deferred=len(plan_data["deferred"]),
                **({"force_fits": len(plan_data["force_models"])} if "force_models" in plan_data else {}),
            ),
            scope="One discovery fit per force model. Both forecast windows were frozen before scoring."
            if "force_models" in plan_data
            else "One discovery fit shared by every planned model. Forecast windows were sliced before either comparison arc was opened.",
        )
    )


def _packet_data(packet: Mapping[str, Any], schema: str, pin: str) -> dict[str, Any]:
    return _open(packet, schema, digest(pin))


def _row_times(observations: Mapping[str, Any]) -> list[float]:
    rows = observations.get("rows") if isinstance(observations, Mapping) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("Structure comparison requires a nonempty observation row list")
    times = [_number(row.get("time_s"), "observations.rows[].time_s") for row in rows]
    ids = [text(row.get("id")) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Observation IDs must be unique")
    return times


def rank_structure_search(
    issue: Mapping[str, Any], expected_sha256: str, observations: Mapping[str, Any], observations_sha256: str
) -> dict[str, Any]:
    issue_data = _packet_data(issue, ISSUE, expected_sha256)
    if issue_data.get("status") != "issued":
        return _seal(
            dict(
                schema=RANK, status="review_required", issue_sha256=expected_sha256, reason="Incomplete structure issue"
            )
        )
    digest(observations_sha256)
    selection_times = _row_times(observations)
    if selection_times != issue_data["selection_times_s"]:
        raise ValueError("Selection observations do not match the frozen selection epochs")
    fit_packet = issue_data["fit"]
    comparison = _compare_owner(fit_packet, observations, issue_data["fit_sha256"], observations_sha256)
    result = comparison["data"] if isinstance(comparison, Mapping) and "data" in comparison else comparison
    scores = result.get("scores", [])
    aliases = issue_data["aliases"]
    best_owner = result.get("best_tested")
    candidates = issue_data.get("candidates", [])
    best_ids = [row["id"] for row in candidates if row["owner_id"] == best_owner]
    return _seal(
        dict(
            schema=RANK,
            status="complete" if result.get("status") == "complete" else "review_required",
            issue_sha256=expected_sha256,
            fit_sha256=issue_data["fit_sha256"],
            observations_sha256=observations_sha256,
            observation_ids=[row["id"] for row in observations["rows"]],
            forecast_times_s=selection_times,
            outcome=result.get("outcome"),
            best_tested=best_owner,
            best_candidate_ids=best_ids,
            alternatives=result.get("alternatives", []),
            margin_nats=result.get("margin_nats"),
            scores=scores,
            controls=[row["id"] for row in candidates if row["control"]],
            aliases=aliases,
            counts=dict(compare_calls=1, scores=len(scores)),
            scope="One common selection-arc comparison for all issued models. No confirmation data were opened.",
        )
    )


def confirm_structure_search(
    issue: Mapping[str, Any],
    rank: Mapping[str, Any],
    expected_sha256: str,
    rank_sha256: str,
    observations: Mapping[str, Any],
    observations_sha256: str,
) -> dict[str, Any]:
    issue_data = _packet_data(issue, ISSUE, expected_sha256)
    rank_data = _packet_data(rank, RANK, digest(rank_sha256))
    if rank_data.get("issue_sha256") != expected_sha256:
        raise ValueError("Rank is from a different structure issue")
    if issue_data.get("status") != "issued" or rank_data.get("status") != "complete":
        return _seal(
            dict(
                schema=CONFIRMATION,
                status="review_required",
                issue_sha256=expected_sha256,
                rank_sha256=rank_sha256,
                reason="Incomplete structure issue or selection",
            )
        )
    if observations_sha256 == rank_data.get("observations_sha256"):
        raise ValueError("Confirmation must use an independent observation arc")
    confirmation_times = _row_times(observations)
    if confirmation_times != issue_data["confirmation_times_s"]:
        raise ValueError("Confirmation observations do not match the frozen confirmation epochs")
    if set(rank_data.get("observation_ids", [])).intersection(row["id"] for row in observations["rows"]):
        raise ValueError("Selection and confirmation rows must have disjoint IDs")
    comparison = _compare_owner(
        issue_data["confirmation_fit"], observations, issue_data["confirmation_fit_sha256"], observations_sha256
    )
    result = comparison["data"] if isinstance(comparison, Mapping) and "data" in comparison else comparison
    first, second = rank_data.get("best_tested"), result.get("best_tested")
    good = {"supported_within_model_set", "free_state_preferred"}
    confirmed = first == second and rank_data.get("outcome") in good and result.get("outcome") in good
    outcome = (
        "confirmed_within_model_set"
        if confirmed
        else ("no_supported_hypothesis" if result.get("outcome") == "no_supported_hypothesis" else "ambiguous")
    )
    return _seal(
        dict(
            schema=CONFIRMATION,
            status="complete" if result.get("status") == "complete" else "review_required",
            issue_sha256=expected_sha256,
            rank_sha256=rank_sha256,
            selection_sha256=rank_data.get("observations_sha256"),
            confirmation_sha256=observations_sha256,
            forecast_times_s=confirmation_times,
            observation_ids=[row["id"] for row in observations["rows"]],
            outcome=outcome,
            confirmed_ids=[second] if confirmed else [],
            selection_best=first,
            confirmation_best=second,
            selection=rank_data,
            confirmation=result,
            counts=dict(selection_compare_calls=1, confirmation_compare_calls=1),
            scope="Selection and confirmation are independent one-pass comparisons. A stable geometry still does not establish operator intent.",
        )
    )


def inspect_structure_search(packet: Mapping[str, Any], expected_sha256: str) -> dict[str, Any]:
    for schema in (PLAN, ISSUE, RANK, CONFIRMATION):
        if (
            isinstance(packet, Mapping)
            and isinstance(packet.get("data"), Mapping)
            and packet["data"].get("schema") == schema
        ):
            data = _open(packet, schema, digest(expected_sha256))
            return dict(
                schema=schema,
                status=data.get("status"),
                counts=data.get("counts"),
                outcome=data.get("outcome"),
                pins={k: data[k] for k in data if k.endswith("_sha256")},
            )
    raise ValueError("Unsupported structure-search packet")


def dispatch(action: str, args: Mapping[str, Any]) -> dict[str, Any]:
    if action in {"compile_structure_search", "plan_structure_search"}:
        return compile_structure_search(args["request"], args["expected_sha256"])
    if action == "issue_structure_search":
        return issue_structure_search(
            args["plan"], args["expected_sha256"], args["structure_request"], args["structure_request_sha256"]
        )
    if action == "rank_structure_search":
        return rank_structure_search(
            args["issue"], args["expected_sha256"], args["observations"], args["observations_sha256"]
        )
    if action == "confirm_structure_search":
        return confirm_structure_search(
            args["issue"],
            args["rank"],
            args["expected_sha256"],
            args["rank_sha256"],
            args["observations"],
            args["observations_sha256"],
        )
    if action == "inspect_structure_search":
        return inspect_structure_search(args["packet"], args["expected_sha256"])
    raise ValueError(f"Unknown structure-search action {action!r}")
