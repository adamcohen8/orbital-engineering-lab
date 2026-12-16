"""Small, deterministic X1 joint-estimation example.

Run from the repository root with ``.venv/bin/python
examples/tracking_od/generic_joint_od.py``.  The adapter is deliberately a
constant-velocity fixture so the example exercises the shared estimator
contract without standing in for an Earth, Mars or CR3BP force model.
"""

from __future__ import annotations

import numpy as np

from sim.estimation.tracking_estimator import (
    DynamicsStep,
    FrameContract,
    JointODProblem,
    JointStateLayout,
    MeasurementPrediction,
    ObservationRecord,
    batch_estimate,
    filter_estimate,
)


class ConstantVelocity:
    def transition(self, state, from_epoch_s, to_epoch_s, **_kwargs):
        dt = float(to_epoch_s) - float(from_epoch_s)
        phi = np.eye(6)
        phi[:3, 3:] = np.eye(3) * dt
        return DynamicsStep(phi @ np.asarray(state, dtype=float), phi)


class PositionWithCommonClock:
    def __init__(self, layout: JointStateLayout):
        self.layout = layout

    def predict(self, state, _epoch_s, observation, **_kwargs):
        sl = self.layout.state_block(observation.object_id)
        h = np.zeros((1, self.layout.dimension))
        h[0, sl.start] = 1.0
        h[0, self.layout.shared_block("clock").start] = 1.0
        return MeasurementPrediction([state[sl.start] + state[-1]], h)


def main() -> None:
    layout = JointStateLayout(("alpha", "beta"), ("clock",))
    frame = FrameContract(
        origin="fixture-barycenter",
        axes="inertial",
        epoch="2026-01-01T00:00:00Z",
        time_scale="TAI seconds from epoch",
        units=("km", "km", "km", "km/s", "km/s", "km/s"),
        component_order=("x", "y", "z", "vx", "vy", "vz"),
        provenance="public analytic fixture",
    )
    truth = np.array([100.0, 0.0, 0.0, 0.4, 0.0, 0.0, 150.0, 0.0, 0.0, -0.2, 0.0, 0.0, 2.5])
    dynamics = {object_id: ConstantVelocity() for object_id in layout.spacecraft}
    measurement_model = PositionWithCommonClock(layout)
    rows = []
    for epoch_s in (1.0, 2.0, 3.0, 4.0):
        for object_id in layout.spacecraft:
            state = truth.copy()
            sl = layout.state_block(object_id)
            state[sl] = dynamics[object_id].transition(state[sl], 0.0, epoch_s).state
            probe = ObservationRecord(epoch_s, [0.0], [[1.0]], object_id=object_id)
            value = measurement_model.predict(state, epoch_s, probe).value
            rows.append(ObservationRecord(epoch_s, value, [[0.01**2]], object_id=object_id))
    problem = JointODProblem(
        initial_epoch_s=0.0,
        initial_state=truth + np.array([1.0, 0.1, 0, -0.02, 0, 0, -1.0, 0.1, 0, 0.02, 0, 0, 0.2]),
        initial_covariance=np.eye(layout.dimension),
        observations=tuple(rows),
        layout=layout,
        dynamics=dynamics,
        measurement_model=measurement_model,
        frame=frame,
    )
    batch = batch_estimate(problem)
    filter_result = filter_estimate(problem, estimator="ekf")
    print("batch clock estimate:", round(float(batch.state[-1]), 6))
    print("filtered alpha x:", round(float(filter_result.filtered_state[0]), 6))
    print("smoothed alpha x:", round(float(filter_result.smoothed_state[0]), 6))
    print("joint covariance shape:", batch.covariance.shape)


if __name__ == "__main__":
    main()
