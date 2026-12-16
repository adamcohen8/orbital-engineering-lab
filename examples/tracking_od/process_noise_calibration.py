"""Recover all named process-noise source families on disjoint arcs.

This is a statistical interface example. The covariance contributions are
declared by an independent fixture; a production study should build them from
the maintained augmented ONP/filter owners and preserve their force-model
identity in the evaluator receipt.
"""

from __future__ import annotations

import json

import numpy as np

from sim.estimation.process_noise_calibration import (
    CalibrationArc,
    PhysicalNoiseComponent,
    ProcessNoiseModel,
    calibrate_process_noise,
)


def model() -> ProcessNoiseModel:
    states = ("vx", "vy", "vz", "clock_offset", "clock_drift", "range_bias")
    return ProcessNoiseModel(
        states,
        (
            PhysicalNoiseComponent("drag", "drag", states[:3], 1.0, direction=(1, 0, 0)),
            PhysicalNoiseComponent("srp", "srp", states[:3], 1.0, direction=(0, 1, 0)),
            PhysicalNoiseComponent(
                "clock_offset", "clock_offset", (states[3],), 1.0, model="gauss_markov", correlation_time_s=900.0
            ),
            PhysicalNoiseComponent("clock_drift", "clock_drift", (states[4],), 1.0),
            PhysicalNoiseComponent("range_bias", "bias", (states[5],), 1.0),
            PhysicalNoiseComponent(
                "empirical_acceleration", "empirical_acceleration", states[:3], np.diag([0.2, 0.1, 0.05])
            ),
        ),
        provenance="synthetic all-source-family calibration fixture",
    )


def arcs(prefix: str, count: int, rng: np.random.Generator, scales: dict[str, float]) -> tuple[CalibrationArc, ...]:
    result = []
    names = tuple(scales)
    for index in range(count):
        epochs = np.arange(1.0, 7.0)
        baseline = np.broadcast_to(np.eye(6) * 0.05, (len(epochs), 6, 6)).copy()
        contributions = {}
        normalized_epoch = (epochs - 3.5) / 2.5
        for component_index, name in enumerate(names):
            direction = np.zeros(6)
            direction[component_index % 6] = 0.6 + 0.05 * component_index
            contributions[name] = np.asarray(
                [
                    np.outer(direction, direction)
                    * (1.0 + 0.1 * (component_index + 1) * normalized_epoch[epoch_index] ** (component_index + 1))
                    for epoch_index, _epoch in enumerate(epochs)
                ]
            )
        total = baseline.copy()
        for name in names:
            total += scales[name] * contributions[name]
        residuals = np.asarray([rng.multivariate_normal(np.zeros(6), covariance) for covariance in total])
        result.append(CalibrationArc(f"{prefix}-{index}", epochs, residuals, baseline, contributions))
    return tuple(result)


def main() -> None:
    rng = np.random.default_rng(1600)
    scales = {
        "drag": 2.0,
        "srp": 0.5,
        "clock_offset": 1.8,
        "clock_drift": 0.7,
        "range_bias": 1.2,
        "empirical_acceleration": 0.35,
    }
    train = arcs("train", 40, rng, scales)
    confirmation = arcs("confirm", 20, rng, scales)
    result = calibrate_process_noise(model(), train, confirmation)
    print(
        json.dumps(
            {"status": result.status, "scales": dict(result.scales), "confirmation": result.confirmation},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
