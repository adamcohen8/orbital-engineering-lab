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


def test_raw_geodetic_receipt_binds_crd_weather_and_precise_epochs(monkeypatch, tmp_path):
    import json

    from sim.pro_slr_od import precision_fit
    from sim.slr_tracking import adapt_ilrs_crd_normal_points, parse_ilrs_crd_v2_normal_points
    from sim.tests.test_slr_station_coordinates import CATALOG, SSC

    settings = dict.fromkeys(od_geodetic._FIELDS, 1)
    settings.update(
        orbit_context=dict(mass_kg=400.0, area_m2=0.3, cr=1.0, mu_km3_s2=398600.0),
        reflector_url="https://example.org/com.dat",
    )
    sources = {key: tmp_path / key for key in od_geodetic._ASSETS | {"crd", "catalog", "coordinates", "reflector"}}
    for path in sources.values():
        path.write_text("fixture")
    sources["crd"].write_text(
        "H1 CRD 2 2021 01 01 01\nH2 YARL 7090 01 01 3 ILRS\nH3 lageos1 7603901 1155 8820 0 1 0\n"
        "H4 1 2020 12 31 23 59 58 2021 01 01 00 00 02 0 0 0 1 1 0 2 0\nC0 0 532 std\n"
        "20 0 1001 280.0 50 0\n"
        "11 86399.999999 0.05 std 2 5.0 20 80.0 na na na 50.0 0 20.0\n"
        "11 0.000001 0.05 std 2 5.0 20 80.0 na na na 50.0 0 20.0\nH8\nH9\n"
    )
    catalog = {"YARL": dict(CATALOG["YARL"], ecef_m=[-2389008, 5043330, -3078524],
                           source_url="https://example.org/", srp_eccentricity_enu_m=[0.0, 0.0, 0.0],
                           srp_eccentricity_policy="fixture", station_identity_source_sha256="a" * 64)}
    sources["catalog"].write_text(json.dumps({"stations": catalog}))
    sources["coordinates"].write_bytes(SSC)
    sources["reflector"].write_text("7090 01 01 2020 31 12 2020 532 248.0\n7090 01 01 2021 31 12 2021 532 246.0\n")
    packet = parse_ilrs_crd_v2_normal_points(sources["crd"])
    rows = adapt_ilrs_crd_normal_points(packet, station_catalog=catalog)["measurement_rows"]
    sources["observations"].write_text(json.dumps(rows))
    monkeypatch.setattr(od_geodetic, "precision_earth_orbit", lambda *a, **kw: object())
    monkeypatch.setattr(precision_fit, "apply_solid_earth_station_tides", lambda rows, **kw: rows)
    bound, _, _ = od_geodetic._inputs("slr_geodetic", settings, sources)
    assert [r["station_metadata"]["solution"] for r in bound] == [1, 2]
    assert [r["slr_center_of_mass"]["correction_mm"] for r in bound] == [248.0, 246.0]
    assert bound[1]["time_s"] == pytest.approx(2.0e-6, abs=1e-10)
    assert all(r["slr_media"]["pressure_mbar"] == 1001.0 for r in bound)
    rows[0]["correction_flags"]["tropospheric_refraction_applied"] = True
    sources["observations"].write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="differs from its CRD record"):
        od_geodetic._inputs("slr_geodetic", settings, sources)
