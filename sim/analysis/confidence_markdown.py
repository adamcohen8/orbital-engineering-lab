"""Human-readable projection of the verified engineering report."""

from html import escape

_OPERATORS = {
    "less_than_or_equal": "≤",
    "greater_than_or_equal": "≥",
    "equals": "=",
    "less_than": "<",
    "greater_than": ">",
}


def _text(value):
    return (
        escape(str(value), quote=False)
        .replace("\n", " ")
        .replace("\r", " ")
        .replace("|", "&#124;")
        .replace("`", "&#96;")
    )


def _label(value):
    return _text(value).replace("_", " ")


def _counts(counts):
    return ", ".join(f"{v} {_label(k)}" for k, v in sorted(counts.items())) or "none recorded"


def _design(lines, stats):
    sampling = stats["sampling"]
    lines.extend(["", "## Sampling and statistical evidence", "", f"Method — {_label(sampling['method'])}."])
    for axis in sampling.get("axes", []):
        lines.append(
            f"- {_text(axis['parameter_path'])} from {axis['values'][0]} to {axis['values'][-1]} {_text(axis['units'])}. Requested width {axis['width']}."
        )
    if "lower_bound" in stats:
        for v in sampling["variations"]:
            lines.append(f"- {_text(v['parameter_path'])} drawn uniformly from {v['low']} to {v['high']}.")
        lines.extend(
            [
                "",
                f"Fixed sample of {sampling['iterations']} independent trials with base seed {sampling['base_seed']}.",
                f"At {stats['confidence']:.1%} one-sided confidence the exact lower bound is "
                + ("unavailable" if stats["lower_bound"] is None else f"{stats['lower_bound']:.5%}")
                + f" against a target of {stats['target']:.1%}.",
            ]
        )


def _cases(lines, report):
    lines.extend(["", "## Case evidence", ""])
    witnesses = {s["limiting"]["case_id"] for s in report["requirements"] if s["limiting"]}
    for case in report["cases"]:
        if len(report["cases"]) > 32 and case["role"] != "nominal" and case["id"] not in witnesses:
            continue
        label = _text(case.get("label", case["id"][:10]))
        lines.extend(
            [
                f"### {label} · {_label(case['role'])} · {_label(case['status'])}",
                "",
                f"Evidence in `{case['pointer']}`.",
            ]
        )
        if case.get("input_pointer"):
            lines.append(f"Inputs in `{case['input_pointer']}`.")
        if case["inputs"]:
            lines.append(" ".join(f"`{_text(k)}` = {_text(v)}" for k, v in sorted(case["inputs"].items())))
        if case.get("reason"):
            lines.append(_text(case["reason"]))
        lines.append("")
        for r in case["results"]:
            detail = (
                f"{r['observed']:.7g} {_text(r['units'])} (margin {r['margin']:.7g})"
                if "margin" in r
                else _label(r.get("reason", "unavailable"))
            )
            lines.append(f"- {_text(r['requirement_id'])} — {detail}, {_label(r['status'])}")
        lines.append("")
    lines.append("See `assessment.json` for every case and `plan.json` for the frozen input identities.")


def _support(lines, report):
    robust = report["robustness"]
    lines += ["", "## Tested robustness", ""]
    for check in robust["checks"]:
        diff = check.get("candidate_minus_reference")
        detail = (
            f" Candidate minus reference in {_text(check['units'])} — "
            + ", ".join(f"{_text(k)} = {v:.7g}" for k, v in sorted(diff.items()))
            if diff
            else ""
        )
        lines.append(f"- {_text(check['id'])} ({_label(check['kind'])}) — {_label(check['status'])}.{detail}")
    if "coverage" in robust:
        c = robust["coverage"]
        lines.append(f"{c['search_calls']} discovery cases and {c['holdout_calls']} separate holdouts.")
        for cell in robust["transitions"]:
            lines.append(
                f"- {_label(cell['status'])} transition in {_text(cell['bounds'])} with widths {_text(cell['widths'])}. Stop condition — {_label(cell['stop'])}."
            )
    elif not robust["checks"]:
        lines.append("No additional robustness check was declared for these limits.")
    sensitivity = report["sensitivity"]
    lines += ["", "## Sensitivity and interactions", ""]
    for effect in sensitivity["effects"]:
        lines.append(
            f"- {_text(effect['axis'])} — largest matched endpoint change for {_text(effect['requirement'])} was {effect['delta']:.7g} {_text(effect['units'])}."
        )
    for interaction in sensitivity["interactions"]:
        lines.append(
            f"- {_text(interaction['axes'])} — difference of differences for {_text(interaction['requirement'])} was {interaction['difference_of_differences']:.7g} {_text(interaction['units'])}."
        )
    if not sensitivity["effects"]:
        lines.append("No matched endpoint contrasts are available.")
    else:
        lines.append(sensitivity["interpretation"])
    audit = report["numerics"]
    lines += [
        "",
        "## Numerical stability",
        "",
        f"{_label(audit['status']).capitalize()}. {audit['calls']} audit evaluations.",
    ]
    for case in audit.get("cases", []):
        lines.append(f"- `{case['pointer']}` — {_label(case['status'])} " + ", ".join(map(_label, case["reasons"])))
        for level in case["levels"]:
            values = ", ".join(
                f"{_text(k)} = {_text(v['value'])} {_text(v['units'])}"
                for k, v in sorted(level["metrics"].items())
                if v.get("available", True) and v.get("value") is not None
            )
            lines.append(f"  - {_text(level['label'])} — {values or 'unavailable'}")
    coverage = report["coverage"]
    lines += [
        "",
        "## Model coverage and reference evidence",
        "",
        "Model observations — " + _counts(coverage["models"]) + ".",
        "Comparison dispositions — " + _counts(coverage["comparisons"]) + ".",
        "Blocked requirements — " + _counts(coverage["blocked_requirements"]) + ".",
    ]
    for name, r in sorted(coverage["references"].items()):
        lines.append(
            f"- {_text(name)} ({_label(r['method'])}) — residual {r['residual']} {_text(r['units'])} with tolerance {r['tolerance']} {_text(r['units'])}. Source `{_text(r['source'])}`. Assessed on {_text(coverage['as_of'])}."
        )


def render(report):
    joint = report["joint"]
    lines = [
        "# Engineering assessment",
        "",
        _text(report["question"]),
        "",
        f"**{_text(report['design'])}** · **{_label(report['conclusion'])}**",
        "",
        f"{joint['passed']} of {joint['planned']} listed cases passed jointly. {joint['failed']} failed and {joint['unresolved']} remain unresolved.",
        "",
        "## Blockers",
        "",
        *["- " + _label(x) for x in report["blockers"] or ["None recorded within this scope."]],
    ]
    _design(lines, report["statistics"])
    lines += [
        "",
        "## Requirements across listed cases",
        "",
        "| Requirement | Limit | Eligible | Minimum / median / maximum | Worst margin | Witness |",
        "|---|---|---:|---|---|---|",
    ]
    for summary in report["requirements"]:
        r = summary["requirement"]
        d = summary["distribution"]
        w = summary["limiting"]
        spread = " / ".join(f"{d[k]:.7g}" for k in ("minimum", "median", "maximum")) if d else "Unavailable"
        margin = f"{w['margin']:.7g} {_text(w['units'])}" if w else "Unavailable"
        pointer = w["pointer"] if w else "None"
        op = _OPERATORS.get(r["operator"], _label(r["operator"]))
        lines.append(
            f"| {_text(r['requirement_id'])} | {op} {r['limit']} {_text(r['units'])} | {summary['eligible']} | {spread} | {margin} | {pointer} |"
        )
    if w := report["counterexample"]:
        lines += [
            "",
            "## Counterexample",
            "",
            f"{_text(w['requirement'])} failed at {w['observed']:.9g} {_text(w['units'])} in `{w['pointer']}`. "
            "This is the worst margin for the most frequently violated requirement.",
        ]
    _cases(lines, report)
    _support(lines, report)
    lines += [
        "",
        "## Limitations",
        "",
        *["- " + text for text in report["limitations"]],
        "",
        "## Next investigations",
        "",
    ]
    for action in report["next_steps"]:
        lines.append(
            f"- **{_text(action['requirement'])}** ({_label(action['gap'])}). {_text(action['action'])} "
            + f"{action['estimated_work']}. Expected information — {action['expected_information']}. {action['decision_change']}"
        )
    lines += ["", f"Assessment SHA-256 `{report['report_sha256']}`", ""]
    return "\n".join(lines)
