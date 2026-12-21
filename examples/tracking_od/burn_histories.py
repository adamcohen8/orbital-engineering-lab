"""Open continuous and pulsed spacecraft acceleration comparison."""

import numpy as np

from sim.orbint.burn_histories import _trajectory


def generate(*, sparse=False, telemetry=True):
    initial = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.5])
    histories = dict(continuous=[[60.0, 100.0]], pulsed=[[60.0, 70.0], [90.0, 100.0]])
    times = (
        [0.0, 30.0, 60.0, 100.0, 120.0, 160.0] if sparse else [0.0, 30.0, 60.0, 70.0, 80.0, 90.0, 100.0, 120.0, 160.0]
    )
    y, _, _ = _trajectory(initial, times, histories["continuous"], 220.0, 0.002, 100.0)
    sigma = np.tile([0.0005] * 3 + [0.000002] * 3, len(times))
    return dict(
        initial_state=initial.tolist(),
        times_s=times,
        states=y.reshape(-1, 6).tolist(),
        measurement_ids=[f"pv-{i}" for i in times],
        covariance=(sigma**2).tolist(),
        isp_s=220.0,
        histories=histories,
        acceleration_grid_m_s2=[0.0, 0.001, 0.0019, 0.002, 0.0021, 0.003, 0.0038, 0.004, 0.0042, 0.005],
        mass_telemetry=dict(id="mass-telemetry", time_s=0.0, initial_mass_kg=100.0, sigma_kg=0.5)
        if telemetry
        else None,
        delta_chi2=3.84,
    )
