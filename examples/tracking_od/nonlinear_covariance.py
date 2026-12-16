"""Compare STM, scaled-unscented, and seeded MC covariance forecasts.

Run from the repository root with::

    python examples/tracking_od/nonlinear_covariance.py

Use ``--receipt-dir`` to retain compact private JSON receipts outside the
public tree.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sim.dynamics.orbit.cr3bp import cr3bp_halo_seed_state_km_s
from sim.estimation.nonlinear_covariance import (
    OELCR3BPForecastModel,
    compare_nonlinear_covariance,
    write_nonlinear_covariance_receipt,
)


def run_case(family: str):
    model = OELCR3BPForecastModel(86400.0, adaptive_atol=1.0e-9, adaptive_rtol=1.0e-9)
    state = cr3bp_halo_seed_state_km_s(family=family)
    covariance = np.diag([4.0, 4.0, 4.0, 3.0e-5, 3.0e-5, 3.0e-5])
    comparison = compare_nonlinear_covariance(
        model,
        state,
        covariance,
        [0.0, 3600.0, 21600.0, 86400.0],
        sample_counts=(16, 32),
        seed=2060,
        holdout_sample_count=32,
        holdout_seed=2061,
        holdout_mean_position_tolerance_km=250.0,
        holdout_covariance_relative_tolerance=2.0,
        convergence_covariance_relative_tolerance=2.0,
    )
    terminal = {}
    for method in ("stm", "unscented"):
        terminal[method] = comparison.holdout_checks[method][-1]
    return comparison, {
        "family": family,
        "terminal_horizon_s": 86400.0,
        "initial_force_curvature_spectral": comparison.metadata["initial_force_curvature_spectral"],
        "convergence": [row["status"] for row in comparison.convergence],
        "terminal_holdout": terminal,
        "mean_shift_position_km": {
            method: float(np.linalg.norm(forecast.mean_shifts[-1, :3]))
            for method, forecast in comparison.forecasts.items()
            if method in {"stm", "unscented", "monte_carlo_32"}
        },
        "limitations": [
            "ideal rotating Earth-Moon CR3BP dynamics",
            "synthetic initial covariance and independent Monte Carlo holdout",
            "descriptive uncertainty transport, not empirical qualification",
        ],
    }


def main(receipt_dir: str | Path | None = None) -> dict[str, object]:
    summaries: dict[str, object] = {}
    for family in ("l1_large", "nrho"):
        comparison, summary = run_case(family)
        summaries[family] = summary
        if receipt_dir is not None:
            target = Path(receipt_dir).expanduser() / f"{family}.json"
            write_nonlinear_covariance_receipt(target, comparison)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt-dir", default=None)
    args = parser.parse_args()
    print(json.dumps(main(args.receipt_dir), indent=2, sort_keys=True))
