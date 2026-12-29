from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import sim.analysis.access_chain_sensor as access_chain_sensor
import sim.rust_coverage_backend as rust_coverage
from sim.analysis.access_chains import SensorGate
from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext


@pytest.mark.parametrize("backend", ("rust", "python"))
def test_sensor_gate_honors_backend_for_point_geometry_and_refinement(monkeypatch, backend: str) -> None:
    """Point gates must not silently bypass the selected geometry owner."""

    history = AnalysisHistory(
        object_id="satellite",
        product_kind="retained",
        state_provider_id="state",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=np.array([0.0, 1.0, 2.0]),
        position_eci_km=np.array([[7000.0, 0.0, 0.0]] * 3),
        velocity_eci_km_s=np.array([[0.0, 7.5, 0.0]] * 3),
        attitude_quat_bn=np.array([[1.0, 0.0, 0.0, 0.0]] * 3),
        attitude_source_kind="achieved",
        attitude_provider_id="attitude",
    )
    gate = SensorGate("coverage", latitude_deg=0.0, longitude_deg=0.0)
    config = {
        "sensor_id": "imager",
        "half_angle_deg": 20.0,
        "quat_body_from_sensor": [1.0, 0.0, 0.0, 0.0],
        "transition_time_tolerance_s": 0.1,
        "transition_max_iterations": 4,
        "numeric_backend": backend,
    }
    geometry_backends: list[str] = []
    refinement_backends: list[str] = []

    def fake_prepare(*_args, **_kwargs):
        return (
            np.array([[7000.0, 0.0, 0.0]] * 3),
            np.array([[-1.0, 0.0, 0.0]] * 3),
        )

    def fake_geometry(**kwargs):
        geometry_backends.append(kwargs["numeric_backend"])
        return SimpleNamespace(available=np.array([True]))

    def fake_refine(*_args, numeric_backend, **_kwargs):
        refinement_backends.append(numeric_backend)
        return ()

    def no_tile(*_args):
        assert backend == "rust"
        return None  # Older wheel. All samples must still honor the selected backend.

    monkeypatch.setattr(rust_coverage, "try_surface_targets_tile", no_tile)
    monkeypatch.setattr(access_chain_sensor, "_prepare_ecef_state", fake_prepare)
    monkeypatch.setattr(access_chain_sensor, "evaluate_surface_targets_ecef", fake_geometry)
    monkeypatch.setattr(access_chain_sensor, "refine_availability_transitions", fake_refine)

    result = access_chain_sensor.evaluate_sensor_gate(
        gate,
        config,
        history,
        FrameContext(jd_utc_start=2451545.0),
    )

    assert geometry_backends == [backend] * history.times_s.size
    assert refinement_backends == [backend]
    assert result["available"] == [True, True, True]


@pytest.mark.parametrize("gate", [
    SensorGate("coverage", latitude_deg=-90.0, longitude_deg=0.0),
    SensorGate("coverage", cell_index=8192),
])
def test_sensor_gate_tile_matches_scalar_rust(monkeypatch, gate):
    native = pytest.importorskip("oel_rust_orbit")
    if not hasattr(native, "coverage_surface_targets_tile_bytes"):
        pytest.skip("installed Rust wheel predates surface tiles")
    times = np.arange(33, dtype=float) * 64.0
    positions = np.zeros((times.size, 3))
    positions[:, 0] = times - 1024.0
    positions[:, 2] = -7000.0
    history = AnalysisHistory(
        object_id="imager", product_kind="retained", state_provider_id="fixture",
        frame="eci", initial_jd_utc=2451545.0, times_s=times, position_eci_km=positions,
        velocity_eci_km_s=np.tile([1.0, 0.0, 0.0], (times.size, 1)),
        attitude_quat_bn=np.tile([1.0, 0.0, 0.0, 0.0], (times.size, 1)),
        attitude_source_kind="achieved", attitude_provider_id="fixture_attitude",
    )
    config = {
        "sensor_id": "camera", "order": 5, "half_angle_deg": 30.0, "max_range_km": 800.0,
        "transition_time_tolerance_s": 0.25, "transition_max_iterations": 16,
    }
    context = FrameContext(jd_utc_start=2451545.0)
    tile = rust_coverage.try_surface_targets_tile
    calls = []

    def traced_tile(*args):
        mask = tile(*args)
        calls.append(mask.shape)
        return mask

    monkeypatch.setattr(rust_coverage, "try_surface_targets_tile", traced_tile)
    result = access_chain_sensor.evaluate_sensor_gate(gate, config, history, context)
    assert calls == [(times.size - 1, 1)]
    assert all(type(value) is bool for value in result["available"])
    assert 0 < sum(result["available"]) < times.size
    assert len(result["windows"]) == 1
    # Both the retained history and the transition refinement callback
    # must work with the native quaternion kernel unavailable.
    with monkeypatch.context() as reference_patch:
        reference_patch.setattr(native, "attitude_quaternion_to_dcm_bn_batch_bytes", None)
        reference = access_chain_sensor.evaluate_sensor_gate(
            gate, dict(config, numeric_backend="python"), history, context,
        )
    assert result == reference
    assert calls == [(times.size - 1, 1)]
    monkeypatch.setattr(rust_coverage, "try_surface_targets_tile", lambda *_args: None)
    assert result == access_chain_sensor.evaluate_sensor_gate(gate, config, history, context)

    # A later invalid vector must retain the scalar error, including punctuation.
    axes = np.tile([0.0, 0.0, 1.0], (times.size, 1))
    axes[-2, 2] = 1.5
    axes[-1, 2] = np.nan
    monkeypatch.setattr(access_chain_sensor, "_prepare_ecef_state", lambda *_args, **_kwargs: (positions, axes))
    monkeypatch.setattr(rust_coverage, "try_surface_targets_tile", traced_tile)
    with pytest.raises(ValueError, match=r"^boresight_ecef must be a unit vector within 1e-10\.$"):
        access_chain_sensor.evaluate_sensor_gate(gate, config, history, context)
