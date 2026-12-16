"""Data-boundary controls for the enhanced native laser estimator."""

from types import SimpleNamespace

import numpy as np
import pytest

from sim.pro_slr_od import precision_native as native
from sim.receipts import od_geodetic


def test_native_geodetic_fixed_design_checks_input_binding():
    n = 12
    state = np.arange(6.0)
    fit = np.arange(8.0)
    frozen = dict(fit=fit, initial=state, design=np.ones((n, 6)), fixed=np.eye(n), components=np.zeros((5, n, n)))
    multiplier = [3.0, 2.0, 1.0, 1.0, 1.0, 1.0]
    frozen["components"][0] = np.eye(n)
    _, matrix = native._frozen_matrices(frozen, fit, state, n, [10] * 6, multiplier)
    np.testing.assert_allclose(matrix, 23 * np.eye(n))
    for edits in (
        dict(fit=fit + 1),
        dict(initial=state + 1),
        dict(design=np.ones((n, 5))),
        dict(fixed=np.eye(n) * np.nan),
    ):
        with pytest.raises(ValueError):
            native._frozen_matrices(frozen | edits, fit, state, n, [10] * 6, multiplier)
    with pytest.raises(ValueError, match="positive"):
        native._frozen_matrices(frozen, fit, state, n, [1] * 6, [0] * 6)


def test_native_geodetic_does_not_fit_reserved_ranges(monkeypatch):
    n = 12
    design = np.vstack((np.eye(6), np.eye(6)))
    rows = [dict(time_s=i, measurement_id=f"s:{i}", observed_time_of_flight_s=0.09) for i in range(n)]
    nominal = native._ranges(rows)
    state = np.ones(6)
    anchor = dict(
        fit=nominal[:8], initial=state, design=design, fixed=np.eye(n) * 1.0e-8, components=np.zeros((5, n, n))
    )
    orbit = SimpleNamespace(
        environment=dict(spherical_harmonics_eop_path="eop"),
        context=SimpleNamespace(mu_km3_s2=398600.0),
        step_s=15.0,
        propagator=object(),
        identity=lambda: {"test": True},
    )

    def context(blind, **kwargs):
        assert all(row["observed_time_of_flight_s"] == 0.1 for row in blind[8:])
        assert kwargs["relative_light_time"] and kwargs["prediction_backend"] == "rust"
        return SimpleNamespace(predict=lambda x, biases: nominal + design @ (x - state))

    monkeypatch.setattr(native, "try_slr_context", context)
    monkeypatch.setattr(native, "require_complete_measurement_models", lambda _: None)
    settings = dict(initial=state, fit_count=8, holdout_count=2, linearization=anchor, scales=[1] * 6, weights=[1] * 6)
    before = native.fit_native_slr(rows, orbit, **settings)
    rows[-1]["observed_time_of_flight_s"] += 1.0e-9
    after = native.fit_native_slr(rows, orbit, **settings)
    assert before["errors_m"] != after["errors_m"]
    for field in ("iterations", "initial_state_eci_km_km_s", "predicted_km", "covariance_m2"):
        assert before[field] == after[field]
    rows[8]["time_s"] = 7
    with pytest.raises(ValueError, match="boundary"):
        native.fit_native_slr(rows, orbit, **settings)


def test_missing_geodetic_assets_do_not_fall_back():
    settings = {k: 1 for k in od_geodetic._FIELDS}
    with pytest.raises(ValueError, match="Incomplete"):
        od_geodetic.validate("slr_geodetic", settings, {"gravity": "x"})
    with pytest.raises(ValueError, match="Incomplete"):
        od_geodetic.validate("slr_geodetic", settings, dict.fromkeys(od_geodetic._ASSETS | {"catalog"}))
