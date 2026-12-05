"""Command-line interface for bounded local OEL constellation optimization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sim.pro_constellation_optimization import (
    ProConstellationOptimizationError,
    ProConstellationOptimizationProblem,
    replay_evidence,
    run_pro_constellation_optimization,
)
from sim.utils.io import read_regular_file_nofollow

IMAGING_PROBLEM_SCHEMA = "oel.imaging_constellation_optimization.v1"


def _json_object(path: Path) -> dict[str, Any] | None:
    """Read the schema before loading the corresponding design workflow."""

    try:
        value = json.loads(read_regular_file_nofollow(path, min_bytes=1, max_bytes=16 * 1024 * 1024).decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _is_imaging_problem(path: Path) -> bool:
    value = _json_object(path)
    return bool(value and value.get("schema_version") == IMAGING_PROBLEM_SCHEMA)


def _is_imaging_output(path: Path) -> bool:
    """Identify an imaging evidence directory from its manifest or problem."""

    if not path.is_dir():
        return False
    for name in (
        "imaging_constellation_manifest.json",
        "manifest.json",
        "problem.json",
        "evidence.json",
        "checkpoint.json",
    ):
        value = _json_object(path / name)
        if value is None:
            continue
        schema = value.get("schema_version")
        if isinstance(schema, str) and schema.startswith("oel.imaging_constellation_"):
            return True
    return False


def _imaging_api():
    """Import the imaging workflow only after schema dispatch."""

    from sim.imaging import constellation_optimization

    return constellation_optimization


def _imaging_plot_api():
    from sim.imaging import optimization_plot

    return optimization_plot


def _imaging_refinement_api():
    from sim.imaging import optimization_refinement

    return optimization_refinement


def _required_json_mapping(path: Path, field: str) -> dict[str, Any]:
    if path.is_dir():
        api = _imaging_api()
        require = getattr(api, "require_pro_feature", None)
        feature = getattr(api, "FEATURE_CONSTELLATION_OPTIMIZATION", None)
        if callable(require) and feature is not None:
            require(feature)
        packet = getattr(api, "_packet", None)
        if callable(packet):
            _root, _manifest, native_summary, _index = packet(path)
            return _score_packet(native_summary, field)
        for name in ("imaging_constellation_summary.json", "summary.json", "evidence.json"):
            candidate = path / name
            value = _json_object(candidate)
            if value is not None:
                return _score_packet(value, field)
        raise ValueError(f"{field} directory has no recognized score packet: {path}")
    value = _json_object(path)
    if value is None:
        raise ValueError(f"{field} must be a JSON object: {path}")
    return _score_packet(value, field)


def _score_packet(value: dict[str, Any], field: str) -> dict[str, Any]:
    """Normalize native candidate rows for the refinement comparison owner."""

    raw_candidates = value.get("candidates")
    if not isinstance(raw_candidates, list):
        return value
    service = value.get("service")
    required = service.get("required_fraction") if isinstance(service, dict) else value.get("target_fraction")
    scores: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(raw_candidates):
        if not isinstance(raw, dict):
            raise ValueError(f"{field}.candidates[{index}] must be an object")
        candidate_id = raw.get("id", raw.get("candidate_id", raw.get("design_id")))
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError(f"{field}.candidates[{index}] has no candidate ID")
        score = dict(raw)
        if required is not None:
            score.setdefault("required_fraction", required)
        scores[candidate_id] = score
    normalized = dict(value)
    normalized["scores"] = scores
    if required is not None:
        normalized.setdefault("target_fraction", required)
    normalized.setdefault("comparable", True)
    return normalized


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate, solve, resume, or replay a bounded constellation-design search."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Strictly validate and normalize a problem JSON file.")
    validate.add_argument("problem", type=Path)
    for command in ("solve", "resume"):
        operation = commands.add_parser(command, help=f"{command.title()} a bounded design search.")
        operation.add_argument("problem", type=Path)
        operation.add_argument("--output", type=Path, required=True)
        operation.add_argument(
            "--max-new-evaluations",
            type=int,
            help="Stop after this many new authoritative evaluations and retain a resumable checkpoint.",
        )
    replay = commands.add_parser("replay", help="Verify receipts and rerun a completed evidence packet.")
    replay.add_argument("output", type=Path)
    query = commands.add_parser("query", help="Query an imaging-optimization candidate result.")
    query.add_argument("output", type=Path)
    query.add_argument(
        "candidate_id",
        nargs="?",
        default=None,
        help="Candidate identifier from the optimization evidence. Omit to use the recommended candidate.",
    )
    location = query.add_mutually_exclusive_group()
    location.add_argument("--cell-id", help="Exact grid-cell identifier.")
    location.add_argument("--latitude-deg", type=float, help="Latitude for a point lookup.")
    location.add_argument("--window-start-s", type=float, help="Exact rolling-window start time in elapsed seconds.")
    query.add_argument("--longitude-deg", type=float, help="Longitude for a point lookup.")
    plot = commands.add_parser("plot", help="Render a native constellation figure-of-merit map or cell timeline.")
    plot.add_argument("output_dir", type=Path, help="Completed imaging-optimization output directory.")
    plot.add_argument("--output", type=Path, required=True, help="PNG output path.")
    plot.add_argument("--candidate-id", help="Candidate identifier. Omit to use the recommended candidate.")
    plot.add_argument("--cell-id", help="Exact grid-cell identifier for a cell timeline.")
    plot.add_argument("--latitude-deg", type=float, help="Latitude for an exact point timeline lookup.")
    plot.add_argument("--longitude-deg", type=float, help="Longitude for an exact point timeline lookup.")
    plot.add_argument(
        "--metric",
        choices=("service_fraction", "lower_fraction", "upper_fraction", "gap_s"),
        default="service_fraction",
        help="Map metric when no cell selector is supplied.",
    )
    plot.add_argument("--style-name", default="oel_light")
    compare = commands.add_parser(
        "compare",
        aliases=("holdout-compare",),
        help="Compare two declared coarse/refined or holdout score packets.",
    )
    compare.add_argument("baseline", type=Path, help="Baseline score packet JSON.")
    compare.add_argument("refined", type=Path, help="Refined or holdout score packet JSON.")
    compare.add_argument("--score-field", default="lower_fraction", help="Score field used for ranking.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            if _is_imaging_problem(args.problem):
                payload = {"status": "valid", "problem": _imaging_api().validate(args.problem)}
            else:
                problem = ProConstellationOptimizationProblem.from_json(args.problem)
                payload = {"status": "valid", "problem": problem.to_dict()}
        elif args.command == "replay":
            if _is_imaging_output(args.output):
                payload = _imaging_api().replay(args.output)
            else:
                payload = replay_evidence(args.output)
        elif args.command == "query":
            if not _is_imaging_output(args.output):
                raise ValueError("query requires an imaging-optimization evidence directory.")
            if args.window_start_s is not None:
                if args.longitude_deg is not None:
                    raise ValueError("--window-start-s is mutually exclusive with point selectors.")
                payload = _imaging_api().query_window(
                    args.output,
                    args.window_start_s,
                    candidate_id=args.candidate_id,
                )
            else:
                if args.latitude_deg is not None and args.longitude_deg is None:
                    raise ValueError("--longitude-deg is required with --latitude-deg.")
                if args.longitude_deg is not None and args.latitude_deg is None:
                    raise ValueError("--latitude-deg is required with --longitude-deg.")
                payload = _imaging_api().query(
                    args.output,
                    args.candidate_id,
                    cell_id=args.cell_id,
                    latitude_deg=args.latitude_deg,
                    longitude_deg=args.longitude_deg,
                )
        elif args.command == "plot":
            if not _is_imaging_output(args.output_dir):
                raise ValueError("plot requires an imaging-optimization evidence directory.")
            if args.latitude_deg is not None and args.longitude_deg is None:
                raise ValueError("--longitude-deg is required with --latitude-deg.")
            if args.longitude_deg is not None and args.latitude_deg is None:
                raise ValueError("--latitude-deg is required with --longitude-deg.")
            rendered = _imaging_plot_api().plot_constellation_output(
                args.output_dir,
                args.output,
                candidate_id=args.candidate_id,
                cell_id=args.cell_id,
                latitude_deg=args.latitude_deg,
                longitude_deg=args.longitude_deg,
                metric=args.metric,
                style_name=args.style_name,
            )
            payload = {"status": "complete", "plot": str(rendered)}
            quality = Path(rendered).with_suffix(".quality.json")
            if quality.is_file():
                payload["quality_receipt"] = str(quality)
        elif args.command in {"compare", "holdout-compare"}:
            baseline = _required_json_mapping(args.baseline, "baseline")
            refined = _required_json_mapping(args.refined, "refined")
            payload = _imaging_refinement_api().compare_refinement_runs(
                baseline,
                refined,
                score_field=args.score_field,
            )
        else:
            if _is_imaging_problem(args.problem):
                payload = _imaging_api().run(
                    args.problem,
                    args.output,
                    resume=args.command == "resume",
                    max_new_evaluations=args.max_new_evaluations,
                )
            else:
                problem = ProConstellationOptimizationProblem.from_json(args.problem)
                payload = run_pro_constellation_optimization(
                    problem,
                    args.output,
                    resume=args.command == "resume",
                    max_new_evaluations=args.max_new_evaluations,
                )
    except (OSError, ProConstellationOptimizationError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
