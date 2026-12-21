"""Run local consistency checks on a trusted Cartesian delivery snapshot."""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.forecast_verification import score_forecast
from sim.estimation.maneuver_detection import chi_square_threshold
from sim.pro_tracking_od.continuous import validate_problem
from sim.review.visual_science import sample_packet

from .delivery import read_document, screen_limit, verify_snapshot
from .intake import seconds


def _pair(model, left, right):
    """Predict from one observation, using the next as an uncertain independent reference."""
    t = left["time_s"]
    h = right["time_s"] - t
    y, phi, q = model.predict(left["vector"], t, h)
    cov = model.stabilize(phi @ np.asarray(left["covariance"]) @ phi.T + q)
    score = score_forecast(
        times_s=[right["time_s"]],
        forecast_origin_s=t,
        horizons_s=[h],
        fit_times_s=[t],
        fit_sample_ids=[left["measurement_id"]],
        sample_ids=[right["measurement_id"]],
        predicted_states_km_km_s=[y],
        predicted_covariances=[cov],
        reference_states_km_km_s=[right["vector"]],
        reference_covariances=[right["covariance"]],
        estimate_reference_cross_covariances=[np.zeros((6, 6))],
    )
    endpoint = score["horizons"][0]
    return dict(
        score=endpoint["endpoint_state_nees"],
        position_error_m=endpoint["endpoint_position_error_m"],
        velocity_error_m_s=endpoint["endpoint_velocity_error_m_s"],
        predicted_minus_observed_km_km_s=score["state_error_km_km_s"][0],
    )


def _episodes(rows):
    """Only contiguous, evaluated exceedances may form a shared interval."""
    episodes = []
    active = None
    for row in rows:
        if row["decision"] != "flagged":
            active = None
            continue
        if active is None:
            active = dict(
                previous_sample_s=row["previous_sample_s"],
                first_flag_s=row["time_s"],
                count=0,
                peak_score=row["score"],
                peak_id=row["measurement_id"],
            )
            episodes.append(active)
        active["count"] += 1
        active["last_flag_s"] = row["time_s"]
        if row["score"] > active["peak_score"]:
            active.update(peak_score=row["score"], peak_id=row["measurement_id"])
        active["pattern"] = "isolated" if active["count"] == 1 else "consecutive"
    return episodes


def screen(snapshot, *, gap_s, probability=0.9999, expected_sha256=None):
    """Evaluate trusted inputs with ONP. An exceedance is a model discrepancy only."""
    seconds(gap_s, positive=True)
    if type(probability) not in (int, float) or not 0 < probability < 1:
        raise ValueError("Select a per-pair probability strictly between zero and one")
    threshold = chi_square_threshold(6, probability)
    data = verify_snapshot(snapshot, expected_sha256=expected_sha256)
    p = data["problem"]
    limit = screen_limit(data)
    if limit:
        raise ValueError(limit)
    rows, _, model, _, _ = validate_problem(p)
    arrivals = data["available_s"]
    pairs = []
    for left, right in zip(rows, rows[1:]):
        a, b = left["measurement_id"], right["measurement_id"]
        pair = dict(
            previous_sample_s=left["time_s"],
            time_s=right["time_s"],
            previous_id=a,
            measurement_id=b,
            inputs_available_s=max(arrivals[a], arrivals[b], data["model_available_s"]),
        )
        if right["time_s"] - left["time_s"] > gap_s:
            pair.update(decision="gap", score=None)
        else:
            pair.update(_pair(model, left, right))
            pair["decision"] = "flagged" if pair["score"] > threshold else "within"
        pairs.append(pair)
    summary = dict(
        schema="oel.orbint.consistency.v1",
        snapshot_sha256=snapshot["sha256"],
        model_sha256=canonical_digest(model.identity()),
        object_id=p["object_id"],
        frame=p["inertial_frame"],
        epoch_jd_utc=p["epoch_jd_utc"],
        cutoff_s=data["cutoff_s"],
        gap_s=gap_s,
        probability=probability,
        threshold=threshold,
        interpretation="Pairwise squared Mahalanobis distance. Adjacent pairs share a measurement. Cause unresolved.",
        counts=dict(Counter(r["decision"] for r in pairs)),
        gaps_s=[[r["previous_sample_s"], r["time_s"]] for r in pairs if r["decision"] == "gap"],
        episodes=_episodes(pairs),
    )
    return dict(summary=summary, pairs=pairs)


def screen_samples(report):
    """Expose each pair, including unevaluated gaps, to the existing visualization planner."""
    fields = {
        k: dict(role=role, unit=unit, definition=desc)
        for k, role, unit, desc in (
            ("time_s", "coordinate", "s", "Observation time at interval end"),
            ("previous_sample_s", "coordinate", "s", "Observation time at interval start"),
            ("inputs_available_s", "coordinate", "s", "Last required delivery time"),
            ("measurement_id", "identity", None, "End observation ID"),
            ("previous_id", "identity", None, "Start observation ID"),
            ("decision", "category", None, "Pair screening decision"),
            ("score", "measurement", "1", "Squared Mahalanobis distance"),
            ("position_error_m", "measurement", "m", "Position residual norm"),
            ("velocity_error_m_s", "measurement", "m/s", "Velocity residual norm"),
        )
    }
    return sample_packet(
        fields,
        [{k: pair.get(k) for k in fields} for pair in report["pairs"]],
        provenance=f"Adjacent observation checks for snapshot {report['summary']['snapshot_sha256']} report {canonical_digest(report)}",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Trusted snapshot. Validates the scenario and runs ONP")
    parser.add_argument("--gap-s", type=float, required=True)
    parser.add_argument("--probability", type=float, default=0.9999)
    parser.add_argument("--sha256")
    parser.add_argument("--output", choices=["summary", "detail", "samples"], default="summary")
    args = parser.parse_args(argv)
    try:
        report = screen(
            read_document(args.source), gap_s=args.gap_s, probability=args.probability, expected_sha256=args.sha256
        )
        output = (
            screen_samples(report)
            if args.output == "samples"
            else report["summary"]
            if args.output == "summary"
            else report
        )
        print(json.dumps(output, allow_nan=False, indent=2))
    except (ValueError, TypeError, KeyError, IndexError, OSError, OverflowError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
