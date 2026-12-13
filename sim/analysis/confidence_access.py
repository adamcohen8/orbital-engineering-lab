"""Local study routes. No simulation or network dispatch."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from sim.analysis.confidence import IID, PLAN, make_plan, validate_plan
from sim.analysis.confidence_applicability import preflight
from sim.analysis.confidence_boundary import SCHEMA as BOUNDARY
from sim.analysis.confidence_boundary import boundary_plan
from sim.analysis.confidence_evidence import load_records, read_object, verify_artifacts
from sim.analysis.confidence_markdown import render
from sim.analysis.confidence_report import compare_reports, summarize
from sim.analysis.confidence_statistics import minimum_trials
from sim.analysis.study_lifecycle import MAX_STUDY_EVIDENCE_BYTES, _semantic_sha256
from sim.utils.io import SafeReadError, read_regular_file_nofollow

DRAFT = "oel.confidence.draft.v1"


def _preview(data):
    schema = data.get("schema_version")
    missing = []
    if schema == DRAFT:
        args = {k: v for k, v in data.items() if k != "schema_version"}
        if args.keys() - {
            "question",
            "trials",
            "source",
            "requirements",
            "sampling",
            "target",
            "confidence",
            "checks",
            "applicability",
        }:
            raise ValueError("Unsupported draft fields")
        missing = [k for k in ("question", "source", "requirements", "trials", "sampling") if not args.get(k)]
        if (args.get("sampling") or {}).get("method") == IID:
            missing.extend(k for k in ("target", "confidence") if k not in args)
        if missing:
            return dict(
                status="incomplete",
                missing_choices=missing,
                blockers=["incomplete_design"],
                normalized=data,
                run_count=len(args.get("trials") or []),
                expected_storage_bytes=None,
                statistical_eligibility=False,
                solver_calls=0,
            )
        data = make_plan(**args)
        schema = PLAN
    blockers = []
    minimum = None
    known = {}
    if schema == BOUNDARY:
        fields = {k: v for k, v in data.items() if k not in ("schema_version", "plan_sha256")}
        if _semantic_sha256(data) != _semantic_sha256(boundary_plan(**fields)):
            raise ValueError("Boundary plan changed")
        runs = min(data["max_calls"], data["max_storage_bytes"] // data["case_bytes"])
        storage = runs * data["case_bytes"]
        iid = False
    elif schema == PLAN:
        validate_plan(data)
        runs = len(data["trials"])
        source = data["source"]
        study = source.get("study")
        storage = (study if isinstance(study, dict) else source).get("estimated_storage_bytes")
        if storage is None:
            missing.append("estimated_storage_bytes")
        elif type(storage) is not int or storage <= 0:
            raise ValueError("Expected positive estimated_storage_bytes")
        iid = data["sampling"]["method"] == IID
        if iid:
            minimum = minimum_trials(data["target"], data["confidence"])
            if runs < minimum:
                blockers.append("insufficient_trial_budget")
        if "applicability" in data:
            known = preflight(data["applicability"], data["requirements"], data["trials"])
            if any(any(row.values()) for row in known.values()):
                blockers.append("preflight_domain_excursion")
    else:
        raise ValueError("Expected a confidence plan, boundary plan or explicit draft")
    if not iid:
        blockers.append("no_fixed_independent_design")
    return dict(
        status="valid",
        normalized=data,
        missing_choices=missing,
        blockers=blockers,
        preflight=known,
        run_count=runs,
        run_count_is_cap=schema == BOUNDARY,
        expected_storage_bytes=storage,
        minimum_all_success_trials=minimum,
        statistical_eligibility=iid and not blockers,
        solver_calls=0,
    )


def preview(plan):
    """Inspect a frozen plan or identify unanswered draft questions."""
    return _preview(plan)


def _encode(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > MAX_STUDY_EVIDENCE_BYTES:
        raise ValueError("Evidence exceeds the study document limit")
    return data


def build(source, output, *, limits=None, reference_root=None):
    """Publish a new portable directory only after all referenced bytes verify."""
    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("A new output directory is required")
    bundled = (source / "ledger.json").exists()
    if bundled:
        inspect(source)
        if limits is None or reference_root is not None:
            raise ValueError("For an existing bundle supply only new limits")
    packet, audit = load_records(source, bundled=bundled)
    if bundled:
        source = source / "artifacts"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        files = verify_artifacts(source, packet, audit, destination=stage / "artifacts", reference_root=reference_root)
        result = summarize(packet, audit, files, limits=limits)
        documents = {"ledger": packet, "plan": packet["plan"], "assessment": result}
        if audit:
            documents["audit"] = audit
        for stem, value in documents.items():
            (stage / (stem + ".json")).write_bytes(_encode(value))
        text = render(result).encode()
        if len(text) > MAX_STUDY_EVIDENCE_BYTES:
            raise ValueError("Report exceeds the study document limit")
        (stage / "assessment.md").write_bytes(text)
        stage.rename(output)
    return result


def inspect(bundle, *, expected_sha256=None):
    """Recompute every finding from the ledger and compare both representations."""
    root = Path(bundle)
    saved = read_object(root / "assessment.json")
    if expected_sha256 is not None and saved["report_sha256"] != expected_sha256:
        raise ValueError("Unexpected assessment identity")
    packet, audit = load_records(root, bundled=True)
    files = verify_artifacts(root / "artifacts", packet, audit)
    result = summarize(packet, audit, files, limits=saved["threshold_overrides"])
    if _semantic_sha256(result) != _semantic_sha256(saved):
        raise ValueError("Assessment failed replay")
    if (
        read_regular_file_nofollow(root / "assessment.md", min_bytes=1, max_bytes=MAX_STUDY_EVIDENCE_BYTES)
        != render(result).encode()
    ):
        raise ValueError("Human report changed")
    return result


def compare(left, right):
    return compare_reports(inspect(left), inspect(right))


def margins(report):
    return {k: report[k] for k in ("report_sha256", "requirements", "counterexample", "joint")}


def main(argv):
    parser = argparse.ArgumentParser(prog="oel study")
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("validate-plan", "check-execution", "inspect", "margins", "replay", "compare", "assess"):
        sub = subs.add_parser(name)
        if name != "assess":
            sub.add_argument("--confidence", action="store_true", required=True)
        sub.add_argument("source", type=Path)
        if name == "assess":
            sub.add_argument("--output-dir", type=Path, required=True)
            sub.add_argument("--limits", type=Path)
            sub.add_argument("--reference-root", type=Path)
        elif name == "compare":
            sub.add_argument("right", type=Path)
        elif name in ("inspect", "replay", "margins"):
            sub.add_argument("--expected-sha256")
            sub.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args(argv)
    try:
        if args.action in ("validate-plan", "check-execution"):
            result = preview(read_object(args.source))
        elif args.action == "assess":
            result = build(
                args.source,
                args.output_dir,
                reference_root=args.reference_root,
                limits=read_object(args.limits) if args.limits else None,
            )
        elif args.action == "compare":
            result = compare(args.source, args.right)
        else:
            result = inspect(args.source, expected_sha256=args.expected_sha256)
            if args.format == "markdown":
                print(render(result), end="")
                return 0
            if args.action == "margins":
                result = margins(result)
        print(_encode(result).decode())
        return 0
    except (
        OSError,
        SafeReadError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as exc:
        print(json.dumps(dict(status="error", message=str(exc))))
        return 2
