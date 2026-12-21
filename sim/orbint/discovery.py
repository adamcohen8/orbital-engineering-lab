"""Discover changes, rank frozen forecasts, then check them on a reserved second arc."""

from copy import deepcopy

from .competition import DESIGN, _cartesian, _fields, _issue, _number, _validate_forecast, score
from .delivery import _open, _seal, delivery_packet, select_snapshot
from .proposals import propose

PLAN = "oel.orbint.discovery_plan.v1"
SEARCH = "oel.orbint.discovery.v1"
RANK = "oel.orbint.ranking.v1"
CONFIRM = "oel.orbint.confirmation.v1"


def _schedule(plan, data):
    fields = "schema method per_family selection_s confirmation_s min_margin_nats min_upper_tail"
    if isinstance(plan, dict) and "impulse_refinement" in plan:
        fields += " impulse_refinement"
        if plan["impulse_refinement"] != "continuous":
            raise ValueError("Use continuous impulse_refinement or omit it for the epoch grid")
    if isinstance(plan, dict) and "sequence" in plan:
        fields += " sequence"
        spec = plan["sequence"]
        _fields(spec, "max_events max_interval_deviation_s max_relative_scatter")
        if type(spec["max_events"]) is not int or not 2 <= spec["max_events"] <= 4:
            raise ValueError("Use max_events from 2 to 4")
        if _number(spec["max_interval_deviation_s"]) < 0 or not 0 <= _number(spec["max_relative_scatter"]) <= 1:
            raise ValueError("Use a nonnegative interval tolerance and relative scatter between zero and one")
    if isinstance(plan, dict) and "behavior" in plan:
        fields += " behavior"
    _fields(plan, fields)
    if plan["schema"] != PLAN:
        raise ValueError("Unknown discovery plan")
    k = plan["per_family"]
    if plan["method"] == "targeted":
        if type(k) is not int or not 1 <= k <= 4:
            raise ValueError("Targeted discovery requires per_family from 1 to 4")
    elif plan["method"] != "exhaustive" or k is not None:
        raise ValueError("Use targeted or exhaustive with null per_family")
    windows = plan["selection_s"], plan["confirmation_s"]
    if not all(isinstance(w, list) and w for w in windows):
        raise ValueError("Use two nonempty forecast windows")
    times = windows[0] + windows[1]
    _validate_forecast(plan, times, data)
    if "behavior" in plan:
        from .behavior import validate_rules

        validate_rules(plan, data)
    return times


def discover(snapshot, plan, *, expected_sha256=None):
    """Freeze both windows before accessing any measurements in either."""
    data = _cartesian(snapshot, expected_sha256)
    times = _schedule(plan, data)
    refine = "impulse_refinement" in plan
    groups, search = propose(
        data["problem"],
        horizon_s=times[-1],
        per_family=plan["per_family"],
        refine=refine,
        sequence=plan.get("sequence"),
    )
    design = dict(
        schema=DESIGN,
        times_s=times,
        min_margin_nats=plan["min_margin_nats"],
        min_upper_tail=plan["min_upper_tail"],
        hypotheses=groups,
    )
    forecasts = _issue(
        snapshot, design, expected_sha256=snapshot["sha256"], refine=refine, sequence=plan.get("sequence")
    )
    if "sequence" in plan:
        search["total_fit_attempts"] = sum(len(f["trials"]) for f in forecasts["data"]["forecasts"])
    if "behavior" in plan:
        from .behavior import issue_rules

        forecasts = issue_rules(data["problem"], forecasts, plan["behavior"])
        if forecasts["data"]["forecasts"]:
            search["total_fit_attempts"] += 1  # Smoothed reconstruction
            if "uncertainty" in plan["behavior"]:
                search["controller_paths"] = sum(len(f["components"]) for f in forecasts["data"]["forecasts"])
            else:
                search["total_fit_attempts"] += len(forecasts["data"]["forecasts"])
    return _seal(dict(schema=SEARCH, plan=deepcopy(plan), search=search, issued=forecasts))


def _window(data, later, *, confirmation):
    # Preserve all within-window correlations. The two marginal scores share
    # initial state uncertainty and must never be summed as independent tests.
    frozen = deepcopy(data["issued"]["data"])
    split = len(data["plan"]["selection_s"])
    epochs = slice(split, None) if confirmation else slice(None, split)
    block = slice(6 * split, None) if confirmation else slice(None, 6 * split)
    frozen["design"]["times_s"] = frozen["design"]["times_s"][epochs]
    for forecast in frozen["forecasts"]:
        if "components" in forecast:
            for component in forecast["components"]:
                component["predictions"] = component["predictions"][epochs]
                component["state_root"] = component["state_root"][block]
        elif "error" not in forecast:
            forecast["predictions"] = forecast["predictions"][epochs]
            for name in ("joint_covariance", "conditional_joint_covariance"):
                if name in forecast:
                    forecast[name] = [row[block] for row in forecast[name][block]]
    packet = _seal(frozen)
    return score(packet, later, expected_sha256=packet["sha256"])


def rank(discovered, selection, *, expected_sha256, selection_sha256=None):
    """Pin the search and record the selection decision before confirmation is visible."""
    if not expected_sha256:
        raise ValueError("Pin the original discovery digest")
    data = _open(discovered, SEARCH, expected_sha256)
    cutoff = _cartesian(selection, selection_sha256)["cutoff_s"]
    if cutoff >= data["plan"]["confirmation_s"][0]:
        raise ValueError("Selection snapshot must close before confirmation begins")
    report = _window(data, selection, confirmation=False)
    return _seal(
        dict(
            schema=RANK,
            search_sha256=expected_sha256,
            selection_sha256=selection["sha256"],
            cutoff_s=cutoff,
            report=report,
        )
    )


def _verdict(first, second, joint=None):
    confirmed = []
    if second["status"] != "complete":
        outcome = None
    elif "no_supported_hypothesis" in (first["outcome"], second["outcome"]):
        outcome = "no_supported_hypothesis"
    elif not first["preferred_ids"] or not second["preferred_ids"]:
        outcome = "ambiguous"
    elif first["preferred_ids"] != second["preferred_ids"]:
        outcome = "reversed"
    else:
        outcome = "confirmed_within_model_set"
        confirmed = first["preferred_ids"]
    refined = any("impulse_uncertainty" in e for e in first.get("evidence", []))
    behavior = {}
    if "behavior" in first:
        supported = None
        if joint:
            from .mixture import check_paths

            check_paths(first, second, joint)
            if joint["status"] != "complete":
                outcome, confirmed = None, []
            elif joint["outcome"] == "no_supported_hypothesis":
                outcome, confirmed = "no_supported_hypothesis", []
            elif confirmed and joint["preferred_ids"] != confirmed:
                outcome, confirmed = "ambiguous", []
        if confirmed:
            winner = next(e["variant"] for e in first["evidence"] if e["ids"] == confirmed)
            supported = dict(rule=winner["kind"], decisions=winner["decisions"], calibration=winner["calibration"])
            if joint:
                evidence = next(e for e in joint["evidence"] if e["ids"] == confirmed)
                supported["common_adequate_weight"] = evidence["common_adequate_weight"]
                supported["paths"] = [
                    {k: c[k] for k in ("pulses", "weight", "passes_all")} for c in evidence["component_scores"]
                ]
        behavior = dict(behavior=first["behavior"], supported_policy=supported)
        if joint:
            behavior["joint"] = joint
    if "pattern" in first:
        pattern = first["pattern"]
        recurrence = "not_tested"
        if pattern["status"] == "forecast_issued":
            recurrence = "unresolved"
            if confirmed == ["recurrence"]:
                recurrence = "one_repeat_supported"
            elif confirmed == ["sequence"]:
                recurrence = "stopping_preferred"
        if confirmed == ["sequence"] and not pattern.get("history_supported"):
            outcome, confirmed = "ambiguous", []
        behavior = dict(pattern=pattern, recurrence=recurrence)
    return dict(
        **behavior,
        status=joint["status"] if joint else second["status"],
        outcome=outcome,
        confirmed_ids=confirmed,
        selection=first,
        confirmation=second,
        scope=(
            "Two marginal checks and a joint mixture check of frozen controller paths. No operator intent."
            if joint
            else "Two marginal checks of frozen rules with fixed gains, opportunities and pulses. No operator intent."
            if "behavior" in first
            else "Two marginal checks. Fixed event count and frame rotations. No operator intent."
            if behavior
            else "Two marginal checks. Local impulse uncertainty within one gap. Other variants fixed. No cause or intent."
            if refined
            else "Two marginal checks of the same fixed forecasts. Conditional on fitted parameters. No cause or intent."
        ),
    )


def confirm(discovered, ranked, later, *, expected_sha256, later_sha256=None):
    """Require an externally pinned ranking and the same selection history."""
    if not expected_sha256:
        raise ValueError("Pin the original ranking digest")
    ranking = _open(ranked, RANK, expected_sha256)
    data = _open(discovered, SEARCH, ranking["search_sha256"])
    first = ranking["report"]["summary"]
    if first["status"] != "complete":
        raise ValueError("Selection is incomplete")
    current = _cartesian(later, later_sha256)
    archive = delivery_packet(
        current["problem"],
        available_s=current["available_s"],
        model_available_s=current["model_available_s"],
        independent_epochs=True,
    )
    cutoff = ranking["cutoff_s"]
    if (
        current["cutoff_s"] <= cutoff
        or select_snapshot(archive, cutoff_s=cutoff)["sha256"] != ranking["selection_sha256"]
    ):
        raise ValueError("Confirmation must extend the exact selection snapshot")
    report = _window(data, later, confirmation=True)
    joint = None
    if "uncertainty" in data["plan"].get("behavior", {}) and report["summary"]["status"] == "complete":
        issued = data["issued"]
        joint = score(issued, later, expected_sha256=issued["sha256"])["summary"]
    return dict(
        schema=CONFIRM,
        ranking_sha256=expected_sha256,
        search_sha256=ranking["search_sha256"],
        summary=_verdict(first, report["summary"], joint),
        report=report,
    )
