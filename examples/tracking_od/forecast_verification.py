"""Score a frozen spaceborne-GNSS forecast and independently replay the audit.

This public example uses the deterministic receiver geometry control from
``spaceborne_gnss.py``.  It exercises the same partition and scoring contract
used by the private Swarm-A study; it is not a claim about real receiver
accuracy or a covariance qualification.

Usage::

    python examples/tracking_od/forecast_verification.py outputs/forecast.json
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import numpy as np

from sim.estimation.forecast_verification import reconstruct_forecast_report, score_forecast

ROOT = Path(__file__).resolve().parents[2]


def run() -> dict:
    demo = runpy.run_path(str(ROOT / "examples/tracking_od/spaceborne_gnss.py"))
    rows, product, orbit, truth = demo["fixture"](("G",))
    result = demo["recover"](
        rows,
        product,
        orbit,
        demo["rotation"],
        fit_count=13,
        mode="phase",
        systems=("G",),
    )
    fit_records = result["records"]
    future = result["holdout"]
    packet = {
        "times_s": [float(row["time_s"]) for row in future],
        "predicted_states_km_km_s": [np.asarray(row["state"], dtype=float)[:6].tolist() for row in future],
        "reference_states_km_km_s": truth[13:, :6].tolist(),
        "predicted_covariances": [np.asarray(row["covariance"], dtype=float)[:6, :6].tolist() for row in future],
        "forecast_origin_s": float(fit_records[-1]["time_s"]),
        "horizons_s": [float(row["time_s"] - fit_records[-1]["time_s"]) for row in future],
        "sample_ids": [f"holdout-{row['time_s']:.0f}" for row in future],
        "fit_times_s": [float(row["time_s"]) for row in fit_records],
        "fit_sample_ids": [f"fit-{row['sample_index']}" for row in fit_records],
    }
    report = score_forecast(
        **{key: packet[key] for key in packet if key != "horizons_s"}, horizons_s=packet["horizons_s"]
    )
    reconstructed = reconstruct_forecast_report(packet)
    if report["horizons"] != reconstructed["horizons"]:
        raise RuntimeError("independent forecast replay changed the horizon metrics")
    return {
        "schema_version": 1,
        "study": "public-spaceborne-gnss-forecast-control",
        "claim_posture": "synthetic_control_only",
        "packet": packet,
        "report": report,
        "independent_replay": {"packet_sha256": reconstructed["packet_sha256"], "matched": True},
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python examples/tracking_od/forecast_verification.py OUTPUT.json")
    output = Path(sys.argv[1])
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()
