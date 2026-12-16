"""Portable OD review. Inspection never loads a scenario or evaluates a force model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

SCHEMA = "oel.od_review.v1"
UNCERTAINTY = "position RSS sigma in m from marginal covariance, sqrt(trace(P_xyz)), no coverage guarantee"


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _keys(row, names):
    if not isinstance(row, dict) or set(row) != set(names.split()):
        raise ValueError(f"Expected exactly {names}")


def _label(*values):
    if not all(isinstance(s, str) and s.strip() and s.isprintable() for s in values):
        raise ValueError("Expected explicit printable labels")


def _number(*values):
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
        raise ValueError("Expected finite numbers")


def _frame(estimate):
    frame = estimate["frame"].copy()
    del frame["elapsed_s"]
    return frame


def _validate(data):
    from sim.estimation.covariance import validate_covariance

    _keys(
        data,
        "schema object_id solution direction reference source_sha256 command assumptions "
        "samples observations intervals schedules margins uncertainty",
    )
    if data["schema"] != SCHEMA or data["uncertainty"] != UNCERTAINTY:
        raise ValueError("Unknown OD schema or uncertainty definition")
    _label(*(data[k] for k in ("object_id", "reference", "command", "assumptions", "source_sha256")))
    if not re.fullmatch("[0-9a-f]{64}", data["source_sha256"]):
        raise ValueError("Expected source SHA-256")
    if data["solution"] not in ("filtered", "smoothed", "batch", "forecast"):
        raise ValueError("Unknown solution type")
    if data["direction"] not in ("geometric", "apparent", "none"):
        raise ValueError("Unknown direction convention")
    for key in ("samples", "observations", "intervals", "schedules", "margins"):
        if not isinstance(data[key], list):
            raise ValueError(f"Expected list of {key}")
    if not data["samples"]:
        raise ValueError("Missing Cartesian estimate")
    previous = -math.inf
    for sample in data["samples"]:
        _keys(sample, "estimate reference_position_km")
        est = sample["estimate"]
        _keys(est, "schema frame components units normalization conditioning state covariance")
        if (
            est["schema"] != "oel.cartesian_estimate.v1"
            or est["normalization"] != "dimensional"
            or est["components"] != ["x", "y", "z", "vx", "vy", "vz"]
            or est["units"] != ["km"] * 3 + ["km/s"] * 3
        ):
            raise ValueError("Expected dimensional Cartesian position and velocity")
        f = est["frame"]
        _keys(f, "axes origin epoch elapsed_s time_scale provenance")
        _label(est["conditioning"], *_frame(est).values())
        _number(f["elapsed_s"], *est["state"])
        if len(est["state"]) != 6 or f["elapsed_s"] <= previous:
            raise ValueError("Expected six-vector at strictly increasing epochs")
        previous = f["elapsed_s"]
        if _frame(est) != _frame(data["samples"][0]["estimate"]):
            raise ValueError("Split at frame, clock or provenance changes")
        if f["axes"] in ("rotating", "inertial"):
            if (f["origin"], f["epoch"], f["time_scale"]) != ("barycenter", "model t=0", "ideal model seconds"):
                raise ValueError("Inconsistent ideal frame")
        elif not (
            (
                f["axes"] == "J2000"
                and f["origin"] in ("NAIF:10", "NAIF:399", "NAIF:499", "NAIF:301")
                and f["time_scale"] == "UTC JD anchor + TT seconds"
            )
            or (
                f["axes"] == "EME2000"
                and f["origin"] == "NAIF:399"
                and f["time_scale"] in ("UTC anchor + TAI seconds", "UTC JD anchor + scenario seconds")
            )
        ):
            raise ValueError("Unsupported physical frame or clock")
        if f["time_scale"] == "UTC anchor + TAI seconds":
            from sim.dynamics.orbit.frame_time import parse_epoch

            parse_epoch(f["epoch"], "UTC")
        if f["time_scale"].startswith("UTC JD"):
            _number(float(f["epoch"]))
        for row in est["covariance"]:
            _number(*row)
        validate_covariance(est["covariance"], 6)
        ref = sample["reference_position_km"]
        if ref is not None:
            _number(*ref)
            if len(ref) != 3 or data["reference"] == "unavailable":
                raise ValueError("Expected named position reference in km")
    for row in data["observations"]:
        _keys(row, "time_s measurement_id station pass_id component unit residual normalized decision normalization")
        _label(*(row[k] for k in ("measurement_id", "station", "pass_id", "component", "unit", "decision")))
        _number(row["time_s"], row["residual"], row["normalized"])
        if row["normalization"] not in ("prior_innovation_sigma", "measurement_sigma", "forecast_innovation_sigma"):
            raise ValueError("Missing normalization")
    for row in data["intervals"]:
        _keys(row, "phase start_s end_s status")
        _number(row["start_s"], row["end_s"])
        _label(row["phase"], row["status"])
        if row["end_s"] <= row["start_s"]:
            raise ValueError("Expected a positive duration")
    for row in data["schedules"]:
        _keys(row, "case cost_s error_m feasible")
        _label(row["case"])
        _number(row["cost_s"], row["error_m"])
        if type(row["feasible"]) is not bool or min(row["cost_s"], row["error_m"]) < 0:
            raise ValueError("Invalid schedule tradeoff")
    for row in data["margins"]:
        _keys(row, "case requirement units margin")
        _label(row["case"], row["requirement"], row["units"])
        _number(row["margin"])
        if any(row[k] != data["margins"][0][k] for k in ("requirement", "units")):
            raise ValueError("Mixed requirement or units")


def make_packet(
    *,
    object_id,
    solution,
    direction,
    reference,
    source_sha256,
    command,
    assumptions,
    samples,
    observations=(),
    intervals=(),
    schedules=(),
    margins=(),
):
    """Use dimensional CartesianEstimate.to_dict() samples. Keep each arc in one frame."""
    data = dict(
        schema=SCHEMA,
        object_id=object_id,
        solution=solution,
        direction=direction,
        reference=reference,
        source_sha256=source_sha256,
        command=command,
        assumptions=assumptions,
        samples=list(samples),
        observations=list(observations),
        intervals=list(intervals),
        schedules=list(schedules),
        margins=list(margins),
        uncertainty=UNCERTAINTY,
    )
    _validate(data)
    return dict(data=data, sha256=_digest(data))


def verify(packet, expected_sha256=None):
    _keys(packet, "data sha256")
    if packet["sha256"] != _digest(packet["data"]) or (
        expected_sha256 is not None and packet["sha256"] != expected_sha256
    ):
        raise ValueError("OD review digest mismatch")
    _validate(packet["data"])
    return packet["data"]


def from_issued(root, solution="forecast", index=None):
    """Project the issued Earth solution to marginal Cartesian review samples only."""
    from sim.estimation.od_dynamics import CartesianEstimate, ODFrame
    from sim.pro_tracking_od.revisions import issued_solution

    bundle = issued_solution(root, index)
    p, result = bundle["problem"], bundle["result"]
    if p["inertial_frame"] != "EME2000" or solution not in ("filtered", "smoothed", "forecast"):
        raise ValueError("Expected EME2000 continuous solution")
    forecast = solution == "forecast"
    rows = result["holdout" if forecast else "records"]
    prefix = "" if forecast else solution + "_"
    samples = []
    for row in rows:
        frame = ODFrame(
            "NAIF:399",
            "EME2000",
            str(p["epoch_jd_utc"]),
            row["time_s"],
            "UTC JD anchor + scenario seconds",
            result["workflow_schema"],
        )
        est = CartesianEstimate(frame, row[prefix + "state"][:6], [r[:6] for r in row[prefix + "covariance"][:6]])
        samples.append(dict(estimate=est.to_dict(), reference_position_km=None))
    observations = []
    for row in result["tracking_audit"]["rows"]:
        if row["partition"] != ("holdout" if forecast else "fit") or "residual" not in row:
            continue
        for component, unit, residual, z in zip(
            row["components"], row["units"], row["residual"], row["normalized"], strict=True
        ):
            observations.append(
                dict(
                    time_s=row["time_s"],
                    station=row["station_id"] or "unstated",
                    pass_id=row["pass_id"] or "unstated",
                    measurement_id=row["measurement_id"],
                    component=component,
                    unit=unit,
                    residual=residual,
                    normalized=z,
                    decision=row["decision"],
                    normalization=row["normalization"],
                )
            )
    return make_packet(
        object_id=p["object_id"],
        solution=solution,
        direction="none",
        reference="unavailable",
        source_sha256=bundle["manifest_sha256"],
        samples=samples,
        observations=observations,
        command=f"python -m sim.review.od from-issued RUN --index {bundle['manifest']['index']} --solution {solution}",
        assumptions="Marginal Cartesian view. Observation diagnostics retain original filter or holdout decisions. "
        "See the issued ledger for exclusions, angular conventions, cross terms and smoothing horizons.",
    )


def compare(first, second):
    a, b = verify(first), verify(second)
    if any(a[k] != b[k] for k in ("object_id", "direction")):
        raise ValueError("Incompatible objects or directions")
    deltas = []
    for left, right in zip(a["samples"], b["samples"], strict=True):
        x, y = left["estimate"], right["estimate"]
        if x["frame"] != y["frame"]:
            raise ValueError("Incompatible frames or epochs")
        deltas.append(
            dict(
                time_s=x["frame"]["elapsed_s"],
                position_m=1000 * math.dist(x["state"][:3], y["state"][:3]),
                velocity_m_s=1000 * math.dist(x["state"][3:], y["state"][3:]),
            )
        )
    return dict(
        solutions=[a["solution"], b["solution"]], packets=[first["sha256"], second["sha256"]], differences=deltas
    )


def describe(packet):
    d = verify(packet)
    f = _frame(d["samples"][0]["estimate"])
    return "\n".join(
        [
            f"# {d['object_id']} · {d['solution']}",
            "",
            f"{f['origin']} · {f['axes']} · {f['epoch']} · {f['time_scale']} · {f['provenance']}",
            f"{len(d['samples'])} estimates and {len(d['observations'])} observation components",
            f"Direction convention {d['direction']} · Reference {d['reference']}",
            d["uncertainty"],
            d["assumptions"],
            f"Source SHA-256 {d['source_sha256']}",
            f"Review SHA-256 {packet['sha256']}",
            "",
            "Reproduction command supplied by the producer. Inspect before running.",
            "",
            "    " + d["command"],
            "",
        ]
    )


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


def read_packet(path):
    packet = json.loads(Path(path).read_text(encoding="utf8"), object_pairs_hook=_unique)
    verify(packet)
    return packet


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("examples", help="Locate installed tracking examples and guides")
    for name in (
        "from-issued",
        "score-forecast",
        "score-coverage",
        "score-innovations",
        "score-trials",
        "diagnose-covariance",
        "inspect",
        "verify",
        "compare",
        "plot",
        "engineer-review",
    ):
        cmd = sub.add_parser(name)
        cmd.add_argument("path", type=Path)
        if name == "engineer-review":
            cmd.add_argument("--reference", type=Path)
            cmd.add_argument("--requirements", type=Path)
            cmd.add_argument("--policy", type=Path)
            cmd.add_argument("--issued-at-s", type=float)
            cmd.add_argument("--output", type=Path)
        if name == "diagnose-covariance":
            cmd.add_argument("--text", action="store_true", help="Print a readable uncertainty report")
        if name == "from-issued":
            cmd.add_argument("--solution", choices=("filtered", "smoothed", "forecast"), default="forecast")
            cmd.add_argument("--index", type=int)
        if name == "verify":
            cmd.add_argument("--sha256")
            cmd.add_argument("--figures", type=Path)
        if name == "compare":
            cmd.add_argument("other", type=Path)
        if name == "plot":
            cmd.add_argument("output_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "examples":
            from sim.installation.resources import resource_path

            root = resource_path("examples", "tracking_od", "od_review.py").parent
            docs = resource_path("docs", "tracking-od.md").parent
            output = dict(
                root=str(root.parents[1]),
                examples=sorted(p.name for p in root.glob("*.py")),
                guides=sorted(p.name for p in docs.glob("tracking-*.md")),
            )
        elif args.action == "diagnose-covariance":
            from sim.review.od_diagnostics import describe_diagnostics, diagnose_packet

            raw = args.path.read_bytes()
            packet = json.loads(raw.decode("utf8"), object_pairs_hook=_unique)
            output = diagnose_packet(packet)
            output["source_sha256"] = hashlib.sha256(raw).hexdigest()
            if args.text:
                print(describe_diagnostics(output))
                return 0
        elif args.action == "score-trials":
            from sim.review.od_covariance import review_covariance_trials

            output = review_covariance_trials(args.path)
        elif args.action in ("score-coverage", "score-innovations"):
            payload = args.path.read_bytes()
            packet = json.loads(payload.decode("utf8"), object_pairs_hook=_unique)
            if args.action == "score-coverage":
                from sim.estimation.covariance_coverage import reconstruct_coverage_report

                if "evidence_class" not in packet:
                    raise ValueError("specify the coverage evidence_class explicitly")
                output = reconstruct_coverage_report(packet)
            else:
                from sim.estimation.forecast_verification import score_correlated_innovations

                _keys(packet, "innovations joint_covariance sample_ids arc_id")
                output = score_correlated_innovations(**packet)
            output["source_sha256"] = hashlib.sha256(payload).hexdigest()
        elif args.action == "score-forecast":
            from sim.estimation.forecast_verification import reconstruct_forecast_report

            raw = json.loads(args.path.read_text(encoding="utf8"), object_pairs_hook=_unique)
            output = reconstruct_forecast_report(raw.get("packet", raw))
        elif args.action == "from-issued":
            output = from_issued(args.path, args.solution, args.index)
        elif args.action == "engineer-review":
            from sim.review.od_engineer import render_engineer_review, review_solution

            packet = review_solution(
                args.path,
                reference_path=args.reference,
                requirements_path=args.requirements,
                policy_path=args.policy,
                issued_at_s=args.issued_at_s,
            )
            if args.output:
                output = render_engineer_review(packet, args.output)
            else:
                output = packet
        else:
            p = read_packet(args.path)
            if args.action == "inspect":
                print(describe(p))
                return 0
            if args.action == "compare":
                output = compare(p, read_packet(args.other))
            elif args.action == "plot":
                from sim.review.od_plots import render

                output = render(p, args.output_dir)
            else:
                verify(p, args.sha256)
                output = dict(verified_sha256=p["sha256"])
                if args.figures:
                    from sim.review.od_plots import verify_figures

                    output["verified_figures"] = verify_figures(p, args.figures)
        print(json.dumps(output, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, TypeError, OSError, OverflowError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
