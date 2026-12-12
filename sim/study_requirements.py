"""Tabular inspection of the study verifier's retained assertion results."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from sim.analysis.study_lifecycle import inspect_study_bundle


def inspect_requirements(bundle: str | Path) -> dict[str, Any]:
    """Verify once and keep both the raw unit-bearing results and their evidence pointers."""
    report = inspect_study_bundle(bundle)
    rows = [
        {"claim_id": group["claim_id"], **row}
        for group in report["assertion_outcomes"]
        for row in group["assertions"]
    ]
    return {
        "schema_version": "oel.study_requirements.v1",
        "study_id": report["study_id"],
        "bundle_semantic_sha256": report["bundle_semantic_sha256"],
        "integrity": report["verification_scopes"]["integrity"],
        "assessment": report["verification_scopes"]["assertions"],
        "status_counts": report["assertion_status_counts"],
        "rows": rows,
    }


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True, allow_nan=False)
    # Evidence strings can contain arbitrary Markdown. Keep them inside code spans.
    clean = " ".join(raw.splitlines()).replace("|", r"\|")
    return "<code>" + html.escape(clean).replace("`", "&#96;") + "</code>"


def _margin(row: dict[str, Any]) -> str:
    if row.get("margin") is None:
        return "—"
    units = row["margin_units"]
    value = row["margin"]
    if units == "fraction":
        value, units = value * 100, "pp"
    return _cell(f"{value:+.10g} {units}")


def requirements_markdown(matrix: dict[str, Any]) -> str:
    """Format verified results. No decision is inferred from rounded display numbers."""
    lines = [
        f"# Requirements for {_cell(matrix['study_id'])}",
        "",
        f"Evidence integrity is **{matrix['integrity']}**. "
        f"The assertion assessment is **{matrix['assessment']}**.",
        "",
        f"Bundle SHA-256 {_cell(matrix['bundle_semantic_sha256'])}",
    ]
    if not matrix["rows"]:
        return "\n".join([*lines, "", "This bundle has no machine-checkable assertions."])
    lines.extend([
        "",
        "| Claim / check | Operator | Limit | Observed | Units | Tolerance | Margin | Status | Reason | Source |",
        "|---|---|---:|---:|---|---:|---:|---|---|---|",
    ])
    for row in matrix["rows"]:
        evidence = row["evidence"]
        cells = [
            _cell(f"{row['claim_id']} / {row['assertion_id']}"),
            _cell(row["operator"]), _cell(row.get("expected")), _cell(row.get("actual")),
            _cell(row.get("units")), _cell(row.get("tolerance")), _margin(row),
            _cell(row["status"]), _cell(row.get("reason")),
            _cell(f"{evidence['step_id']}#{evidence['json_pointer']}"),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "Fractional margins use percentage points (pp). The operator and tolerance determine the verdict.",
        "These checks cover retained evidence. Independent validation requires separate evidence.",
    ])
    return "\n".join(lines)
