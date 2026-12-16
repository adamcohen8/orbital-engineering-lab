"""Run a deterministic multi-endpoint deep-space tracking geometry control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sim.estimation.deep_space_tracking import (
    CorrectionLedger,
    endpoint_from_callable,
    integrate_deep_space_doppler,
    predict_deep_space_range,
    predict_optical_observation,
)


def _endpoint(name, position_km, velocity_km_s, *, origin):
    return endpoint_from_callable(
        name,
        lambda t, p=position_km, v=velocity_km_s: np.array([p + v * t, 0.0, 0.0, v, 0.0, 0.0]),
        coverage_s=(-5000.0, 6000.0),
        origin=origin,
        frame="SSB/J2000/TDB",
        time_scale="TDB",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    tx = _endpoint("Earth-A", 0.0, 10.0, origin="Earth")
    probe = _endpoint("Mars-probe", 2.0e8, -20.0, origin="Mars")
    rx = _endpoint("Earth-B", 100.0, -5.0, origin="Earth")
    corrections = CorrectionLedger.none()
    range_row = predict_deep_space_range(
        [tx, probe, rx],
        2000.0,
        turnaround_s=0.4,
        corrections=corrections,
    )
    optical = predict_optical_observation([probe, rx], 2000.0, representation="apparent", corrections=corrections)
    count = integrate_deep_space_doppler(
        [tx, probe, rx],
        1900.0,
        2000.0,
        frequency_segments=((0.0, 1950.0, 8.4e9), (1950.0, 2100.0, 8.41e9)),
        turnaround_s=0.4,
        corrections=corrections,
    )
    report = {
        "synthetic": True,
        "range_km": range_row.range_km,
        "range_rate_km_s": range_row.range_rate_km_s,
        "relay_events_s": [leg.receive_s for leg in range_row.path.legs[:-1]],
        "apparent_ra_rad": optical.right_ascension_rad,
        "apparent_dec_rad": optical.declination_rad,
        "doppler_count_mean_offset_hz": count.value_hz,
        "corrections": corrections.to_dict(),
        "limits": (
            "Synthetic geometric control; no real ephemeris, media, clock, station, or instrument accuracy claim."
        ),
    }
    text = json.dumps(report, indent=2)
    if args.output is None:
        print(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
        print(json.dumps({"output": str(args.output), "range_km": range_row.range_km}, indent=2))


if __name__ == "__main__":
    main()
