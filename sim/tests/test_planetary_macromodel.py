from __future__ import annotations

import json

import numpy as np
import pytest

from sim.dynamics.planetary.atmosphere import prepare_atmosphere
from sim.dynamics.planetary.atmosphere_adapter import prepared_atmosphere_callbacks
from sim.dynamics.planetary.definitions import BODIES
from sim.dynamics.planetary.force_models import (
    AU_KM,
    DetailedSurfaceForceModel,
    PlanetaryRadiationPanel,
    SurfaceFacet,
)
from sim.dynamics.planetary.macromodel import MAX_MACROMODEL_BYTES, SpacecraftMacromodel


def test_macromodel_json_is_validated_and_receipted(tmp_path):
    path = tmp_path / "mro.json"
    path.write_text(
        json.dumps(
            {
                "schema": "oel.spacecraft_macromodel.v1",
                "mass_kg": 1262.39,
                "metadata": {"source": "test"},
                "facets": [
                    {"normal_body": [1, 0, 0], "area_m2": 15, "cd": 2.2, "cr": 1.3},
                    {"normal_body": [-1, 0, 0], "area_m2": 8, "optical_fractions": [0.2, 0.4]},
                ],
            }
        )
    )
    model = SpacecraftMacromodel.from_source(path)
    force = model.to_surface_force_model(density_kg_m3=1e-12)
    assert force.mass_kg == pytest.approx(1262.39)
    assert len(force.facets) == 2
    assert model.metadata()["source_sha256"]
    with pytest.raises(ValueError, match="callbacks"):
        SpacecraftMacromodel.from_source(
            {"mass_kg": 1, "facets": [{"normal_body": [1, 0, 0], "area_m2": 1, "articulation": {}}]}
        )


def test_macromodel_rejects_unknown_fields_and_oversize_files(tmp_path):
    with pytest.raises(ValueError, match="unknown root fields"):
        SpacecraftMacromodel.from_source(
            {"mass_kg": 1.0, "facets": [{"normal_body": [1, 0, 0], "area_m2": 1.0}], "surprise": True}
        )
    path = tmp_path / "oversize.json"
    path.write_bytes(b"{}" + b" " * MAX_MACROMODEL_BYTES)
    with pytest.raises(OSError):
        SpacecraftMacromodel.from_source(path)


def test_legacy_force_model_metadata_and_positional_order_are_preserved():
    facet = SurfaceFacet((1.0, 0.0, 0.0), 1.0)
    legacy = DetailedSurfaceForceModel(
        10.0,
        (facet,),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        0.0,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        0.0,
        0.0,
        0.0,
        0.0,
        1361.0,
        None,
        None,
        False,
        False,
    )
    assert legacy.replaces_isotropic_drag is False
    assert legacy.replaces_isotropic_srp is False
    assert legacy.planetary_radiation_panels == ()
    assert "planetary_radiation_panels" not in legacy.metadata()
    assert "planetary_panel_rotation" not in legacy.metadata()["callbacks"]


def test_prepared_atmosphere_callbacks_use_state_and_body_rotation():
    prepared = prepare_atmosphere(
        BODIES["mars"],
        {
            "model": "exponential",
            "altitude_datum": {"kind": "radial_sphere", "radius_km": 3396.19},
            "altitude_domain_km": [0.0, 1000.0],
            "reference_density_kg_m3": 1e-12,
            "reference_altitude_km": 100.0,
            "scale_height_km": 25.0,
            "wind_body_m_s": [12.0, 0.0, 0.0],
        },
        "IAU_MARS",
    )
    density, wind = prepared_atmosphere_callbacks(
        prepared,
        body_to_inertial_at=lambda _t: np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]),
    )
    state = [0.0, 3396.19 + 100.0, 0.0, 0.0, 0.0, 0.0]
    assert density(0.0, state) == pytest.approx(1e-12)
    np.testing.assert_allclose(wind(0.0, state), [12.0, 0.0, 0.0])


def test_prepared_atmosphere_callbacks_reject_improper_body_frames():
    prepared = prepare_atmosphere(
        BODIES["mars"],
        {
            "model": "exponential",
            "altitude_datum": {"kind": "radial_sphere", "radius_km": 3396.19},
            "altitude_domain_km": [0.0, 1000.0],
            "reference_density_kg_m3": 1.0e-12,
            "reference_altitude_km": 100.0,
            "scale_height_km": 25.0,
        },
        "IAU_MARS",
    )
    density, _ = prepared_atmosphere_callbacks(
        prepared,
        body_to_inertial_at=lambda _t: np.diag([-1.0, 1.0, 1.0]),
    )
    with pytest.raises(ValueError, match="proper rotation"):
        density(0.0, [3396.19 + 100.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_panelled_planetary_radiation_has_direction_and_shadow_controls():
    au = AU_KM
    panel = PlanetaryRadiationPanel(
        center_body_km=(3400.0, 0.0, 0.0),
        normal_body=(1.0, 0.0, 0.0),
        area_m2=1e10,
        albedo=0.4,
        infrared_temperature_k=220.0,
        infrared_emissivity=0.9,
    )
    model = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((-1.0, 0.0, 0.0), 2.0, cr=1.5),),
        planetary_radiation_panels=(panel,),
        central_body_position_at=lambda _t: [0.0, 0.0, 0.0],
        sun_position_at=lambda _t: [2.0 * au, 0.0, 0.0],
        albedo_shadow_factor_at=lambda _t, _x: 0.5,
    )
    state = [7000.0, 0.0, 0.0, 0.0, 7.0, 0.0]
    result = model.evaluate(0.0, state)
    assert result["planetary_albedo"][0] > 0.0
    assert result["planetary_infrared"][0] > 0.0
    assert np.all(np.isfinite(result["planetary_albedo"]))
    shadowed = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=model.facets,
        planetary_radiation_panels=(panel,),
        central_body_position_at=lambda _t: [0.0, 0.0, 0.0],
        sun_position_at=lambda _t: [2.0 * au, 0.0, 0.0],
        albedo_shadow_factor_at=lambda _t, _x: 0.0,
    )
    assert shadowed.evaluate(0.0, state)["planetary_albedo"][0] == pytest.approx(0.0)


def test_panelled_planetary_radiation_converges_with_surface_resolution():
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.0, 0.0])

    def model(resolution: int) -> DetailedSurfaceForceModel:
        offsets = np.linspace(-60.0, 60.0, resolution)
        area = 400.0 / resolution**2
        panels = tuple(
            PlanetaryRadiationPanel(
                center_body_km=(3400.0, float(y), float(z)),
                normal_body=(1.0, 0.0, 0.0),
                area_m2=area,
                albedo=0.4,
                infrared_temperature_k=220.0,
                infrared_emissivity=0.9,
            )
            for y in offsets
            for z in offsets
        )
        return DetailedSurfaceForceModel(
            mass_kg=100.0,
            facets=(SurfaceFacet((-1.0, 0.0, 0.0), 2.0, cr=1.5),),
            planetary_radiation_panels=panels,
            central_body_position_at=lambda _t: [0.0, 0.0, 0.0],
            sun_position_at=lambda _t: [2.0 * AU_KM, 0.0, 0.0],
            albedo_shadow_factor_at=lambda _t, _x: 1.0,
        )

    coarse = model(1).acceleration(0.0, state)
    medium = model(4).acceleration(0.0, state)
    reference = model(16).acceleration(0.0, state)
    coarse_error = np.linalg.norm(coarse - reference)
    medium_error = np.linalg.norm(medium - reference)
    assert np.linalg.norm(reference) > 0.0
    assert medium_error < coarse_error


def test_thermal_panel_needs_no_sun_and_cannot_be_counted_twice():
    from dataclasses import replace

    panel = PlanetaryRadiationPanel((3400, 0, 0), (1, 0, 0), 1e8, infrared_temperature_k=210, infrared_emissivity=0.8)
    panels = [panel]
    model = DetailedSurfaceForceModel(
        100,
        (SurfaceFacet((-1, 0, 0), 2),),
        central_body_position_at=lambda _: np.zeros(3),
        planetary_radiation_panels=panels,
        body_radius_km=3400,
    )
    panels.clear()
    output = model.evaluate(1, [3700, 0, 0, 0, 3, 0])
    assert output["planetary_infrared"][0] > 0
    with pytest.raises(ValueError, match="single source"):
        replace(model, infrared_temperature_k=245, infrared_emissivity=0.7)
    with pytest.raises(ValueError, match="single source"):
        replace(model, albedo=0.2, planetary_radiation_panels=(replace(panel, albedo=0.3),))


def test_absorbed_energy_can_be_reradiated_without_changing_optical_properties():
    facet = dict(normal_body=[1, 0, 0], area_m2=2, optical_fractions=[0, 0], reradiate_absorbed=True)

    def make():
        return SpacecraftMacromodel.from_source(
            dict(schema="oel.spacecraft_macromodel.v1", mass_kg=100, facets=[facet])
        ).to_surface_force_model(sun_position_at=lambda t: [AU_KM, 0, 0])

    instant = make()
    assert instant.metadata()["facets"][0]["reradiate_absorbed"] is True
    assert instant.facets[0].optical_fractions == (0, 0)
    facet["reradiate_absorbed"] = False
    dark = make()
    state = np.zeros(6)
    np.testing.assert_allclose(
        instant.evaluate(0, state)["articulated_srp"], dark.evaluate(0, state)["articulated_srp"] * 5 / 3
    )
    with pytest.raises(ValueError, match="optical fractions"):
        SurfaceFacet((1, 0, 0), 1, reradiate_absorbed=True)


def test_aerodynamic_area_and_lift_frame_are_explicit():
    from dataclasses import replace

    body = DetailedSurfaceForceModel(
        25.0,
        (
            SurfaceFacet((0.5, 0.8660254037844386, 0), 4.0, cd=2, lift_coefficient=0.1),
            SurfaceFacet((-1, 0, 0), 40.0, cd=2, lift_coefficient=0.1),
        ),
        density_kg_m3=1e-10,
    )
    windward = replace(body, aerodynamic_convention="windward_area")
    x = [3600, 0, 0, 3, 0, 0]
    results = windward.evaluate(0, x)
    expected = 0.5 * 1e-10 * 3000**2 * 4 / 25 / 1000
    np.testing.assert_allclose(results["articulated_drag"], [-2 * expected, 0, 0])
    np.testing.assert_allclose(results["articulated_lift"], [0, 0, -0.1 * expected])
    np.testing.assert_allclose(body.evaluate(0, x)["articulated_drag"], [-expected, 0, 0])
    assert windward.metadata()["aerodynamic_convention"] == "windward_area"
    with pytest.raises(ValueError, match="aerodynamic_convention"):
        replace(body, aerodynamic_convention="guess")
    with pytest.raises(ValueError, match="lateral flow"):
        windward.evaluate(0, [3600, 0, 0, 0, 3, 0])


def _z_rotation(angle: float) -> np.ndarray:
    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _dense_surface_model(*, aerodynamic_convention: str = "projected_facets") -> DetailedSurfaceForceModel:
    """Create a dense mixed optical/drag surface for prepared-path parity tests."""

    def articulation(t_s, _state):
        return _z_rotation(0.03 * t_s)

    facets = []
    for index in range(116):
        azimuth = 2.0 * np.pi * index / 116.0
        elevation = 0.45 * np.sin(0.17 * index)
        horizontal = np.cos(elevation)
        normal = (horizontal * np.cos(azimuth), horizontal * np.sin(azimuth), np.sin(elevation))
        optical = (0.17, 0.43) if index % 3 == 0 else None
        facets.append(
            SurfaceFacet(
                normal_body=normal,
                area_m2=0.25 + 0.01 * (index % 9),
                cd=1.8 + 0.01 * (index % 7),
                cr=1.1 + 0.01 * (index % 5),
                articulation_at=articulation,
                optical_fractions=optical,
                lift_coefficient=0.03 + 0.001 * (index % 4),
                reradiate_absorbed=optical is not None and index % 2 == 0,
            )
        )
    au = AU_KM
    return DetailedSurfaceForceModel(
        mass_kg=1262.39,
        facets=tuple(facets),
        body_to_inertial_at=lambda t, _state: _z_rotation(0.005 * t),
        density_kg_m3=1.5e-12,
        wind_body_m_s=(22.0, -13.0, 4.0),
        body_rotation_at=lambda t: _z_rotation(0.002 * t),
        sun_position_at=lambda _t: (1.2 * au, -0.1 * au, 0.05 * au),
        central_body_position_at=lambda _t: (0.0, 0.0, 0.0),
        body_radius_km=3000.0,
        albedo=0.31,
        infrared_temperature_k=218.0,
        infrared_emissivity=0.82,
        shadow_factor_at=lambda _t, _state: 0.73,
        albedo_shadow_factor_at=lambda _t, _state: 0.61,
        aerodynamic_convention=aerodynamic_convention,
    )


@pytest.mark.parametrize("aerodynamic_convention", ["projected_facets", "windward_area"])
def test_prepared_dense_surface_matches_all_components_and_eclipse_controls(aerodynamic_convention):
    baseline = _dense_surface_model(aerodynamic_convention=aerodynamic_convention)
    prepared = baseline.prepare()
    state = np.array([7100.0, -400.0, 800.0, 2.2, 6.9, -0.8])
    expected = baseline.evaluate(137.5, state)
    actual = prepared.evaluate(137.5, state)
    assert prepared.metadata() == baseline.metadata()
    assert set(actual) == {
        "articulated_drag",
        "articulated_srp",
        "articulated_lift",
        "planetary_albedo",
        "planetary_infrared",
    }
    for component in expected:
        np.testing.assert_allclose(actual[component], expected[component], rtol=5e-13, atol=1e-24)


def test_prepared_path_shares_articulation_callbacks_and_preserves_mass_variations():
    calls = 0

    def articulation(t_s, _state):
        nonlocal calls
        calls += 1
        return _z_rotation(0.02 * t_s)

    facets = tuple(
        SurfaceFacet(
            (np.cos(index), np.sin(index), 0.2),
            0.5,
            articulation_at=articulation,
            optical_fractions=(0.2, 0.3) if index % 2 == 0 else None,
            reradiate_absorbed=bool(index % 2 == 0),
        )
        for index in np.linspace(0.0, 5.0, 24)
    )
    baseline = DetailedSurfaceForceModel(
        100.0,
        facets,
        density_kg_m3=1e-12,
        sun_position_at=lambda _t: [AU_KM, 0.0, 0.0],
        shadow_factor_at=lambda _t, _state: 0.4,
    )
    prepared = baseline.prepare()
    state = [7000.0, 0.0, 0.0, 2.0, 7.0, 0.0]
    calls = 0
    expected = baseline.evaluate(2.0, state)
    assert calls > len(facets)
    calls = 0
    actual = prepared.evaluate(2.0, state)
    assert calls == 1
    for component in expected:
        np.testing.assert_allclose(actual[component], expected[component], rtol=5e-13, atol=1e-24)

    heavier = prepared.with_mass(125.0)
    assert isinstance(heavier, DetailedSurfaceForceModel)
    assert heavier._prepared_geometry is not None
    expected_heavier = baseline.with_mass(125.0).evaluate(2.0, state)
    actual_heavier = heavier.evaluate(2.0, state)
    for component in expected_heavier:
        np.testing.assert_allclose(actual_heavier[component], expected_heavier[component], rtol=5e-13, atol=1e-24)


def test_prepared_panel_map_matches_unprepared_receiver_geometry():
    panel = PlanetaryRadiationPanel(
        center_body_km=(3000.0, 0.0, 0.0),
        normal_body=(1.0, 0.0, 0.0),
        area_m2=2.5e8,
        infrared_temperature_k=220.0,
        infrared_emissivity=0.85,
    )
    baseline = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=tuple(
            SurfaceFacet(
                (-1.0, 0.0, 0.0),
                1.0 + 0.05 * index,
                cr=1.2,
                articulation_at=lambda t, _state: _z_rotation(0.01 * t),
            )
            for index in range(12)
        ),
        central_body_position_at=lambda _t: np.zeros(3),
        planetary_radiation_panels=(panel,),
        planetary_panel_rotation_at=lambda t: _z_rotation(0.003 * t),
    )
    prepared = baseline.prepare()
    state = [7000.0, 100.0, 0.0, 0.0, 7.0, 0.0]
    expected = baseline.evaluate(83.0, state)
    actual = prepared.evaluate(83.0, state)
    for component in expected:
        np.testing.assert_allclose(actual[component], expected[component], rtol=5e-13, atol=1e-24)


def test_prepared_explicit_group_key_can_share_equivalent_callbacks():
    calls = 0

    def make_callback():
        def callback(t_s, _state):
            nonlocal calls
            calls += 1
            return _z_rotation(0.01 * t_s)

        return callback

    baseline = DetailedSurfaceForceModel(
        100.0,
        tuple(
            SurfaceFacet((1.0, 0.1 * index, 0.0), 1.0, articulation_at=make_callback())
            for index in range(4)
        ),
        density_kg_m3=1e-12,
    )
    prepared = baseline.prepare(articulation_group_key=lambda _facet: "MRO_SPACECRAFT")
    state = [7000.0, 0.0, 0.0, 2.0, 7.0, 0.0]
    calls = 0
    expected = baseline.evaluate(1.0, state)
    assert calls == 4
    calls = 0
    actual = prepared.evaluate(1.0, state)
    assert calls == 1
    for component in expected:
        np.testing.assert_allclose(actual[component], expected[component], rtol=5e-13, atol=1e-24)


def test_prepared_windward_grazing_keeps_scalar_side_of_discontinuity():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(230)
    for _ in range(32):
        rotation = Rotation.random(random_state=rng).as_matrix()
        facet = SurfaceFacet(rng.normal(size=3), 10.0, cd=2.0)
        normal = rotation @ np.asarray(facet.normal_body)
        tangent = np.cross(normal, [0.0, 0.0, 1.0])
        surface = DetailedSurfaceForceModel(
            1000.0,
            (facet,) * 6,
            body_to_inertial_at=lambda t, x, r=rotation: r,
            density_at=lambda t, x: 1e-12,
            aerodynamic_convention="windward_area",
        )
        prepared = surface.prepare()
        for offset in (-1e-12, 0.0, 1e-12):
            state = np.r_[3700.0, 0.0, 0.0, tangent + offset * normal]
            expected = surface.evaluate(0.0, state)["articulated_drag"]
            actual = prepared.evaluate(0.0, state)["articulated_drag"]
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.0)
