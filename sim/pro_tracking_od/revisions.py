"""Immutable tracking vintages. A revision request supplies the complete new snapshot."""

from __future__ import annotations

import json
from pathlib import Path

from sim.estimation.augmented_dynamics import canonical_digest


def issued_solution(output_dir, index=None):
    """Follow the current pointer's verified ancestry. Never expose staged work."""
    from sim.pro_tracking_od.continuous import _published_revision, _verified_revision

    root = Path(output_dir).resolve()
    manifest, problem = _published_revision(root)
    if index is None:
        index = manifest["index"]
    if type(index) is not int or not 0 <= index <= manifest["index"]:
        raise ValueError("Unknown issued revision")
    while manifest["index"] > index:
        expected = manifest["parent"]
        manifest, problem = _verified_revision(root / f"revision-{manifest['index'] - 1:06d}")
        if canonical_digest(manifest) != expected:
            raise ValueError("Broken tracking revision ancestry")
    return dict(
        manifest=manifest,
        manifest_sha256=canonical_digest(manifest),
        problem=problem,
        result=json.loads((root / manifest["revision"] / "result.json").read_text()),
    )


def revision_plan(root, previous, old, problem, groups, measurement, request):
    from sim.pro_tracking_od.continuous import validate_problem

    if previous is None or "maneuver_control" not in old or request.get("parent_sha256") != canonical_digest(previous):
        raise ValueError("Revision requires the current maneuver-aware parent digest")
    if not isinstance(request.get("reason"), str) or not request["reason"].strip():
        raise ValueError("Revision needs a reason")
    mutable = {"measurements", "epoch_covariances", "editing", "sources", "maneuver_control"}
    controls = old["maneuver_control"], problem.get("maneuver_control", {})
    if any(controls[0].get(k) != controls[1].get(k) for k in ("schema", "lag_epochs")):
        raise ValueError("Revision cannot change control mode or smoothing lag")
    if any(
        canonical_digest(problem.get(k)) != canonical_digest(old.get(k)) for k in (set(old) | set(problem)) - mutable
    ):
        raise ValueError("Revision cannot change the state basis, dynamics, gates or time limits")
    # A verified parent checkpoint contains every forward epoch and the
    # confirmation scores. No smoothed or forecast state is used to resume.
    _, before, _, model, _ = validate_problem(old)

    def by_time(raw, blocks, decisions):
        result = {}
        for row in raw["measurements"]:
            result.setdefault(row["time_s"], []).append((row, decisions[row["measurement_id"]]))
        for g in blocks:
            result[g["time_s"]].append(g)
        return result

    a = by_time(old, before, model.decisions)
    b = by_time(problem, groups, measurement.decisions)
    effects = [t for t in sorted(a.keys() | b.keys()) if canonical_digest(a.get(t)) != canonical_digest(b.get(t))]
    original, updated = ({c["id"]: c for c in ctl["commands"]} for ctl in controls)
    changed = [key for key in sorted(original.keys() | updated.keys()) if original.get(key) != updated.get(key)]
    if changed:
        first_command = min(src[key]["time_s"] for src in (original, updated) for key in changed if key in src)
        # A transmit tag or a clock correction can move an observation's
        # interaction beyond its tag. Reuse only a proven causal prefix.
        if any(r["kind"] in ("slr", "radio") for r in old["measurements"]) or any(
            x["kind"] == "clock_offset" for x in old.get("parameters", [])
        ):
            first_command = 0.0
        effects.append(first_command)
    if not effects:
        raise ValueError("No effective observation or edit change")
    first = min(effects)
    prefix = [g for g in before if g["time_s"] < first and g["time_s"] <= old["fit_through_s"]]
    n = len(prefix)
    if canonical_digest(prefix) != canonical_digest(groups[:n]):
        raise ValueError("Changed checkpoint inputs before revision boundary")
    plan = dict(
        **request,
        changed_commands=changed,
        first_effect_s=first,
        reused_epochs=n,
        restart_time_s=prefix[-1]["time_s"] if n else None,
    )
    if not n:
        return plan, None
    payload = json.loads((root / previous["revision"] / "filter_checkpoint.json").read_text())
    state = payload["state"]
    if len(state["records"]) < n or len(state["maneuver_nis"]) != len(state["records"]) or state["maneuvers"]:
        raise ValueError("Incompatible estimator memory")
    state["records"] = state["records"][:n]
    state["maneuver_nis"] = state["maneuver_nis"][:n]
    state["rejections"] = [r for r in state["rejections"] if r["sample_index"] < n]
    last = state["records"][-1]
    state.update(x=last["filtered_state"], p=last["filtered_covariance"])
    return plan, state
