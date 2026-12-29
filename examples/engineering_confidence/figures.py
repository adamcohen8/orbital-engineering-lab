"""Render the seven public engineering-confidence figure recipes.

The fixture is deliberately small and illustrative.  Real studies should pass
their retained assessment records through the same :func:`render_confidence_plot`
API, preserving the source digest in the sidecar manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sim.plotting.confidence import render_confidence_plot


def fixture_records() -> dict[str, dict]:
    return {
        "feasibility_map": {
            "rows": [
                {"x": 1, "y": 2, "status": "passed"},
                {"x": 2, "y": 1, "status": "failed"},
                {"x": 3, "y": 2, "status": "unresolved"},
            ]
        },
        "requirement_margins": {
            "rows": [
                {"case": "case-a", "requirement": "battery", "margin": 2.0, "units": "%"},
                {"case": "case-b", "requirement": "battery", "margin": -1.0, "units": "%"},
            ]
        },
        "failure_overlap": {
            "rows": [{"failures": ["battery"]}, {"failures": ["battery", "thermal"]}, {"failures": []}]
        },
        "reliability_bound": {"successes": 237, "trials": 299, "lower_bound": 0.750305, "target": 0.99},
        "numerical_convergence": {
            "rows": [
                {"label": "base", "step": 1.0, "value": 2.6684},
                {"label": "half", "step": 0.5, "value": 2.6683},
                {"label": "quarter", "step": 0.25, "value": 2.6681},
            ]
        },
        "pareto_frontier": {
            "rows": [
                {"x": 2.7, "y": 12.0, "feasible": True},
                {"x": 4.1, "y": 8.0, "feasible": True},
                {"x": 8.0, "y": 4.0, "feasible": False},
            ]
        },
        "mission_timeline": {
            "rows": [
                {"phase": "deployment", "start_s": 0, "end_s": 120, "status": "completed"},
                {"phase": "recovery", "start_s": 120, "end_s": 780, "status": "failed"},
                {"phase": "first-contact", "start_s": 780, "end_s": 960, "status": "unavailable"},
            ]
        },
    }


def render_examples(output_dir: str | Path) -> list[dict]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for kind, records in fixture_records().items():
        options = {"requirement": "battery"} if kind == "requirement_margins" else {}
        results.append(render_confidence_plot(kind, records, root / f"{kind}.png", **options))
    return results


def _read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _semantic_sha(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _verify_self_digest(record: dict, field: str, name: str) -> None:
    expected = record.get(field)
    actual = _semantic_sha({key: value for key, value in record.items() if key != field})
    if not isinstance(expected, str) or expected != actual:
        raise ValueError(f"{name} digest does not match retained contents")


def _require_link(value: str, expected: str, name: str) -> None:
    if value != expected:
        raise ValueError(f"{name} no longer points to the retained evidence")


def _write_real(kind: str, records: dict, output: Path, source_sha256: str, **options: object) -> dict:
    records = dict(records)
    if not records.get("report_sha256") and not records.get("assessment_sha256"):
        records["source_sha256"] = source_sha256
    return render_confidence_plot(kind, records, output, **options)


def render_investigation_outputs(investigation_root: str | Path, output_dir: str | Path) -> list[dict]:
    """Render figures from a retained battery redesign investigation.

    The function validates the investigation's cross-file links before reading
    its observations. It does not rerun the computing campaign.
    """
    root = Path(investigation_root).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    discovery_path, selection_path, audit_path = (
        root / name for name in ("discovery.json", "selection.json", "audit.json")
    )
    result_path = root / "result.json"
    discovery, selection, audit, result = (
        _read(path) for path in (discovery_path, selection_path, audit_path, result_path)
    )
    _verify_self_digest(discovery, "screen_sha256", "discovery")
    _verify_self_digest(selection, "selection_sha256", "selection")
    _verify_self_digest(audit, "audit_sha256", "audit")
    _require_link(discovery["screen_sha256"], selection["screen_sha256"], "discovery screen")
    _require_link(result["selection"], selection["selection_sha256"], "selected design")
    _require_link(result["thermal_audit"], audit["audit_sha256"], "thermal audit")
    population = discovery.get("population", [])
    if not population:
        raise ValueError("Investigation has no discovery population")
    discovery_sha = _file_sha(discovery_path)
    margin_rows = []
    failure_rows = []
    feasible_rows = []
    for row in population:
        evidence = row.get("evidence", {})
        capacity = float(evidence.get("capacity_wh", row.get("capacity_wh", 0.0)))
        minimum_soc = float(evidence.get("battery", {}).get("minimum_soc"))
        status = str(row.get("status", "unknown"))
        feasible_rows.append({"capacity_wh": capacity, "minimum_soc": minimum_soc, "status": status})
        failures = []
        for finding in row.get("results", []):
            if finding.get("status") in {"violated", "failed"}:
                failures.append(finding.get("requirement_id", finding.get("metric", "unknown")))
            margin_rows.append(
                {
                    "case": row.get("id", "case"),
                    "requirement": finding.get("requirement_id", finding.get("metric", "unknown")),
                    "margin": finding.get("margin"),
                    "units": finding.get("margin_units", finding.get("units", "")),
                    "status": finding.get("status", "unknown"),
                }
            )
        failure_rows.append({"case": row.get("id", "case"), "failures": failures})
    manifests = [
        _write_real(
            "feasibility_map",
            {"rows": feasible_rows},
            out / "investigation-feasibility.png",
            discovery_sha,
            x="capacity_wh",
            y="minimum_soc",
        ),
        _write_real(
            "requirement_margins",
            {"rows": margin_rows},
            out / "investigation-margins.png",
            discovery_sha,
            requirement="battery",
        ),
        _write_real(
            "failure_overlap", {"rows": failure_rows}, out / "investigation-failure-overlap.png", discovery_sha
        ),
        _write_real(
            "pareto_frontier",
            {
                "rows": [
                    {
                        "capacity_wh": row["capacity_wh"],
                        "battery_shortfall": max(0.0, 0.2 - row["minimum_soc"]),
                        "feasible": row["status"] in {"passed", "feasible"},
                    }
                    for row in feasible_rows
                ]
            },
            out / "investigation-pareto.png",
            discovery_sha,
            x="capacity_wh",
            y="battery_shortfall",
        ),
    ]
    confirmation_path = root / "confirmation" / "assessment.json"
    if confirmation_path.is_file():
        confirmation = _read(confirmation_path)
        manifests.append(
            _write_real(
                "reliability_bound", confirmation, out / "investigation-reliability.png", _file_sha(confirmation_path)
            )
        )
    audit_rows = []
    for index, (case_id, value) in enumerate(sorted(audit.get("results", {}).items())):
        metric = value.get("evidence", {}).get("metrics", {}).get("thermal", {})
        audit_rows.append(
            {
                "label": str(case_id)[:8],
                "step": index,
                "value": metric.get("maximum_absolute_delta"),
                "axis_label": "Case identity",
            }
        )
    if audit_rows:
        manifests.append(
            _write_real(
                "numerical_convergence",
                {"rows": audit_rows},
                out / "investigation-convergence.png",
                _file_sha(audit_path),
                metric="Maximum thermal change (K)",
            )
        )
    return manifests


def render_mission_audit_outputs(audit_root: str | Path, output_dir: str | Path) -> list[dict]:
    """Render figures from the retained insertion/recovery resolution audit."""
    root = Path(audit_root).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan_path, resolution_path = root / "plan.json", root / "resolution.json"
    plan, resolution = _read(plan_path), _read(resolution_path)
    expected_plan = _semantic_sha(plan)
    _require_link(resolution.get("plan_sha256"), expected_plan, "mission audit plan")
    _verify_self_digest(resolution, "resolution_sha256", "mission resolution")
    rows = resolution.get("rows", [])
    if len(rows) != 8:
        raise ValueError("Mission audit requires all eight retained refinement rows")
    source_sha = _file_sha(resolution_path)
    feasibility = [
        {
            "scale": row["scale"],
            "separation_s": row["separation_s"],
            "status": "passed" if row["status"] == "passed" else "failed",
        }
        for row in rows
    ]
    margin_rows = []
    failures = []
    for index, row in enumerate(rows):
        finding = row.get("margins", {}).get("results", [])
        for result in finding:
            margin_rows.append(
                {
                    "case": f"{row['scale']}\n{row['launch_step_s']:g} / {row['recovery_step_s']:g}",
                    "requirement": result.get("requirement_id"),
                    "margin": result.get("margin"),
                    "units": result.get("margin_units", result.get("units", "")),
                    "status": result.get("status"),
                }
            )
        failures.append(
            {
                "case": str(index),
                "failures": [
                    r.get("requirement_id") for r in finding if r.get("status") not in {"passed", "evaluated"}
                ],
            }
        )
    convergence = [
        {
            "label": f"{row['scale']}\n{row['launch_step_s']:g} / {row['recovery_step_s']:g}",
            "step": i,
            "value": row["separation_s"],
            "decision": "passed" if row["status"] == "passed" else "failed",
            "axis_label": "Thrust scale · launch step (s) · recovery substep limit (s)",
        }
        for i, row in enumerate(rows)
    ]
    timeline = [
        {
            "phase": f"{row['scale']}\n{row['launch_step_s']:g} / {row['recovery_step_s']:g}",
            "start_s": 0.0,
            "end_s": row["separation_s"],
            "status": "completed" if row["status"] == "passed" else "failed",
        }
        for row in rows
    ]
    return [
        _write_real(
            "feasibility_map",
            {"rows": feasibility},
            out / "mission-feasibility.png",
            source_sha,
            x="scale",
            y="separation_s",
        ),
        _write_real(
            "requirement_margins",
            {"rows": margin_rows},
            out / "mission-margins.png",
            source_sha,
            requirement="range_km",
        ),
        _write_real("failure_overlap", {"rows": failures}, out / "mission-failure-overlap.png", source_sha),
        _write_real(
            "numerical_convergence",
            {"rows": convergence},
            out / "mission-resolution.png",
            source_sha,
            metric="Separation time (s)",
        ),
        _write_real("mission_timeline", {"rows": timeline}, out / "mission-timeline.png", source_sha),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--investigation", type=Path)
    parser.add_argument("--mission-audit", type=Path)
    args = parser.parse_args()
    results = render_examples(args.output_dir)
    if args.investigation:
        results.extend(render_investigation_outputs(args.investigation, args.output_dir))
    if args.mission_audit:
        results.extend(render_mission_audit_outputs(args.mission_audit, args.output_dir))
    for result in results:
        print(result["kind"], result["quality"]["automated_status"], result["path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
