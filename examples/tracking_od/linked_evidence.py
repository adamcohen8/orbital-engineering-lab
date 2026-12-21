"""Synthetic view-contract fixture. The coordinates are illustrative data only."""

import argparse
import json

from sim.review.visual_snapshot import make_snapshot


def fixtures():
    common = dict(
        revision="issued_03",
        parent="issued_02",
        cutoff_s=100,
        frame=dict(axes="earth_moon_rotating", origin="barycenter", epoch="test origin", time_scale="model seconds"),
        constants=dict(distance_km=384400, mass_ratio=0.012150584395829191),
        receipt_s=90,
        attempts=3,
    )
    tracks, errors = [], []
    for name, family, x, y, score in (("a", "A", 100, 10, 0.4), ("b", "B", 90, -10, 0.1)):
        identity = dict(
            candidate_id=name,
            family=family,
            available_s=0,
            concept="example",
            variant=name,
            independence_group="same data",
            sensor="synthetic",
        )
        for t in (0, 60, 120):
            tracks.append(dict(identity, simulation_time=t, x_km=x, y_km=y, z_km=t / 60))
            errors.append(dict(identity, horizon_s=t, scored_at_s=t + 5, scored_error_km=score if t <= 60 else 999))
    return {
        "tracks": make_snapshot(product="orbit_candidates", rows=tracks, **common),
        "errors": make_snapshot(product="forecast_comparison", rows=errors, **common),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("tracks", "errors"))
    print(json.dumps(fixtures()[parser.parse_args().source], indent=2))
