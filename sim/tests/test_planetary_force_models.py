from __future__ import annotations

import numpy as np
import pytest

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.dynamics.planetary.force_models import (
    AU_KM,
    SOLAR_FLUX_1AU_W_M2,
    SPEED_OF_LIGHT_M_S,
    DetailedSurfaceForceModel,
    SurfaceFacet,
)
from sim.dynamics.planetary.propagation import PlanetaryForcePlan, PlanetaryPropagator
from sim.estimation.od_dynamics import PlanetaryONP
from sim.tests.test_planetary_onp import prepared, scenario


def cube_facets(*, area=2.0, cd=2.0, cr=1.0):
    return tuple(
        SurfaceFacet(normal, area, cd=cd, cr=cr)
        for normal in (
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        )
    )


def test_attitude_dependent_drag_uses_projected_facet_area():
    model = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((1.0, 0.0, 0.0), 2.0, cd=2.0),),
        density_kg_m3=1.0e-12,
    )
    result = model.evaluate(0.0, [7000.0, 0.0, 0.0, 7.0, 0.0, 0.0])
    expected = -0.5 * 1.0e-12 * 7000.0**2 * 4.0 / 100.0 / 1000.0
    assert result["articulated_drag"] == pytest.approx([expected, 0.0, 0.0])
    assert np.all(result["articulated_srp"] == 0.0)


def test_one_sided_drag_matches_analytic_projected_area_vector():
    model = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((0.6, 0.8, 0.0), 2.0, cd=2.0),),
        density_kg_m3=1.0e-12,
    )
    result = model.evaluate(0.0, [7000.0, 0.0, 0.0, 3.0, 4.0, 0.0])
    speed_m_s = 5000.0
    magnitude = 0.5 * 1.0e-12 * speed_m_s**2 * 4.0 / 100.0 / 1000.0
    assert result["articulated_drag"] == pytest.approx(-magnitude * np.array([0.6, 0.8, 0.0]))


def test_rotation_changes_the_visible_surface():
    angle = np.pi / 2.0
    body_to_inertial = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    model = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((1.0, 0.0, 0.0), 2.0, cd=2.0),),
        body_to_inertial_at=lambda _t, _x: body_to_inertial,
        density_kg_m3=1.0e-12,
    )
    result = model.evaluate(0.0, [7000.0, 0.0, 0.0, 7.0, 0.0, 0.0])
    assert result["articulated_drag"] == pytest.approx([0.0, 0.0, 0.0])


def test_independent_facet_articulation_changes_incidence():
    angle = np.pi / 2.0
    articulation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    model = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(
            SurfaceFacet(
                (1.0, 0.0, 0.0),
                2.0,
                cd=2.0,
                articulation_at=lambda _t, _x: articulation,
            ),
        ),
        density_kg_m3=1.0e-12,
    )
    result = model.evaluate(0.0, [7000.0, 0.0, 0.0, 7.0, 0.0, 0.0])
    assert result["articulated_drag"] == pytest.approx([0.0, 0.0, 0.0])


def test_srp_albedo_and_infrared_are_radial_and_finite():
    au = AU_KM
    direct = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((1.0, 0.0, 0.0), 2.0, cr=1.5),),
        sun_position_at=lambda _t: [2.0 * au, 0.0, 0.0],
    )
    direct_result = direct.evaluate(0.0, [au, 0.0, 0.0, 0.0, 7.0, 0.0])
    expected_pressure_acceleration = SOLAR_FLUX_1AU_W_M2 / SPEED_OF_LIGHT_M_S * 3.0 / 100.0 / 1000.0
    assert direct_result["articulated_srp"] == pytest.approx([-expected_pressure_acceleration, 0.0, 0.0])

    model = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((-1.0, 0.0, 0.0), 2.0, cr=1.5),),
        sun_position_at=lambda _t: [2.0 * au, 0.0, 0.0],
        central_body_position_at=lambda _t: [0.0, 0.0, 0.0],
        body_radius_km=3_400.0,
        albedo=0.3,
        infrared_temperature_k=220.0,
        infrared_emissivity=0.9,
    )
    result = model.evaluate(0.0, [au, 0.0, 0.0, 0.0, 7.0, 0.0])
    assert result["articulated_srp"][0] == pytest.approx(0.0)
    assert result["planetary_albedo"][0] > 0.0
    assert result["planetary_infrared"][0] > 0.0
    assert np.all(np.isfinite(model.acceleration(0.0, [au, 0.0, 0.0, 0.0, 7.0, 0.0])))
    direct_eclipse = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(
            SurfaceFacet((1.0, 0.0, 0.0), 2.0, cr=1.5),
            SurfaceFacet((-1.0, 0.0, 0.0), 2.0, cr=1.5),
        ),
        sun_position_at=lambda _t: [2.0 * au, 0.0, 0.0],
        central_body_position_at=lambda _t: [0.0, 0.0, 0.0],
        body_radius_km=3_400.0,
        albedo=0.3,
        shadow_factor_at=lambda _t, _x: 0.0,
    )
    eclipse_result = direct_eclipse.evaluate(0.0, [au, 0.0, 0.0, 0.0, 7.0, 0.0])
    assert eclipse_result["articulated_srp"][0] == pytest.approx(0.0)
    assert eclipse_result["planetary_albedo"][0] > 0.0
    night = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((-1.0, 0.0, 0.0), 2.0, cr=1.5),),
        sun_position_at=lambda _t: [-2.0 * au, 0.0, 0.0],
        central_body_position_at=lambda _t: [0.0, 0.0, 0.0],
        body_radius_km=3_400.0,
        albedo=0.3,
    )
    assert night.evaluate(0.0, [au, 0.0, 0.0, 0.0, 7.0, 0.0])["planetary_albedo"][0] == pytest.approx(0.0)
    infrared_only = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((-1.0, 0.0, 0.0), 2.0, cr=1.5),),
        central_body_position_at=lambda _t: [0.0, 0.0, 0.0],
        body_radius_km=3_400.0,
        infrared_temperature_k=220.0,
        infrared_emissivity=0.9,
    )
    assert infrared_only.evaluate(0.0, [4000.0, 0.0, 0.0, 0.0, 7.0, 0.0])["planetary_infrared"][0] > 0.0


def test_invalid_shadow_and_geometry_inputs_are_rejected():
    with pytest.raises(ValueError, match="orthonormal"):
        DetailedSurfaceForceModel(
            mass_kg=1.0,
            facets=(SurfaceFacet((1.0, 0.0, 0.0), 1.0),),
            body_to_inertial_at=lambda _t, _x: np.ones((3, 3)),
        ).evaluate(0.0, [7000.0, 0.0, 0.0, 0.0, 7.0, 0.0])


def test_body_fixed_wind_requires_and_uses_planet_rotation():
    model = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((1.0, 0.0, 0.0), 2.0, cd=2.0),),
        density_kg_m3=1.0e-12,
        wind_body_m_s=(100.0, 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="body_rotation_at"):
        model.evaluate(0.0, [7000.0, 0.0, 0.0, 7.0, 0.0, 0.0])
    rotated = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((1.0, 0.0, 0.0), 2.0, cd=2.0),),
        density_kg_m3=1.0e-12,
        wind_body_m_s=(100.0, 0.0, 0.0),
        body_rotation_at=lambda _t: np.eye(3),
    )
    acceleration = rotated.acceleration(0.0, [7000.0, 0.0, 0.0, 7.0, 0.0, 0.0])
    assert acceleration[0] < 0.0


def test_co_rotating_wind_is_explicit_and_uses_si_position_units():
    omega = 7.2921159e-5
    model = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((0.0, 1.0, 0.0), 2.0, cd=2.0),),
        density_kg_m3=1.0e-12,
        body_angular_rate_body_rad_s=(0.0, 0.0, omega),
        body_rotation_at=lambda _t: np.eye(3),
    )
    result = model.evaluate(0.0, [7000.0, 0.0, 0.0, 0.0, 7.0, 0.0])
    relative_speed_m_s = 7000.0 - omega * 7_000_000.0
    expected = -0.5 * 1.0e-12 * relative_speed_m_s**2 * 4.0 / 100.0 / 1000.0
    assert result["articulated_drag"] == pytest.approx([0.0, expected, 0.0])


def test_detailed_force_is_added_to_stage_and_propagation():
    _, environment, _ = prepared(scenario(duration=10.0))
    detailed = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((1.0, 0.0, 0.0), 2.0, cd=2.0),),
        density_kg_m3=1.0e-12,
    )
    plan = PlanetaryForcePlan(
        environment,
        mass_kg=100.0,
        cd=0.0,
        drag_area_m2=0.0,
        cr=0.0,
        srp_area_m2=0.0,
        detailed_forces=detailed,
    )
    state = np.array([4000.0, 0.0, 0.0, 0.0, 3.0, 0.0])
    total, details = plan.stage(0.0, state)
    assert "articulated_drag" in details["forces_km_s2"]
    assert np.all(np.isfinite(total))
    for integrator in ("rk4", "rkf78"):
        propagator = PlanetaryPropagator(plan, {"integrator": integrator})
        propagated = propagator.propagate(state, 2.0, 0.0)
        assert propagated.shape == (6,)
        assert np.all(np.isfinite(propagated))
        if integrator == "rkf78":
            assert propagator.last_adaptive_info is not None


def test_detailed_force_propagation_converges_under_rk4_substep_refinement():
    _, environment, _ = prepared(scenario(duration=10.0))
    detailed = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((1.0, 0.0, 0.0), 2.0, cd=2.0),),
        density_kg_m3=1.0e-12,
    )
    plan = PlanetaryForcePlan(
        environment,
        mass_kg=100.0,
        cd=0.0,
        drag_area_m2=0.0,
        cr=0.0,
        srp_area_m2=0.0,
        detailed_forces=detailed,
    )
    state = np.array([4000.0, 0.0, 0.0, 0.0, 3.0, 0.0])
    coarse = PlanetaryPropagator(plan, {"integrator": "rk4", "orbit_substep_s": 2.0}).propagate(state, 2.0, 0.0)
    refined = PlanetaryPropagator(plan, {"integrator": "rk4", "orbit_substep_s": 1.0}).propagate(state, 2.0, 0.0)
    assert np.all(np.isfinite(refined))
    assert np.max(np.abs(coarse - refined)) < 1.0e-9


def test_detailed_callback_path_rejects_backward_time_intervals():
    _, environment, _ = prepared(scenario(duration=10.0))
    detailed = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((1.0, 0.0, 0.0), 2.0, cd=2.0),),
        density_kg_m3=1.0e-12,
    )
    plan = PlanetaryForcePlan(environment, mass_kg=100.0, detailed_forces=detailed)
    propagator = PlanetaryPropagator(plan, {"integrator": "rk4"})
    with pytest.raises(ValueError, match="invalid planetary integration inputs"):
        propagator.propagate(np.array([4000.0, 0.0, 0.0, 0.0, 3.0, 0.0]), -1.0, 1.0)


def test_detailed_force_model_normalizes_numeric_inputs_before_evaluation():
    model = DetailedSurfaceForceModel(
        mass_kg="100.0",
        facets=(SurfaceFacet((1.0, 0.0, 0.0), 2.0, cd=2.0),),
        density_kg_m3="1.0e-12",
        wind_body_m_s=["0.0", "0.0", "0.0"],
    )
    assert model.mass_kg == 100.0
    assert model.density_kg_m3 == 1.0e-12
    assert model.wind_body_m_s == (0.0, 0.0, 0.0)
    result = model.evaluate(0.0, np.array([4000.0, 0.0, 0.0, 0.0, 3.0, 0.0]))
    assert np.all(np.isfinite(result["articulated_drag"]))


def test_detailed_force_names_cannot_hide_native_components():
    _, environment, _ = prepared(scenario(duration=10.0))

    class ConflictingForce:
        mass_kg = 100.0
        replaces_isotropic_drag = False
        replaces_isotropic_srp = False

        @staticmethod
        def evaluate(_t_s, _state):
            return {"point_mass": np.array([1.0, 2.0, 3.0])}

    plan = PlanetaryForcePlan(environment, mass_kg=100.0, detailed_forces=ConflictingForce())
    with pytest.raises(ValueError, match="conflicts with a native force component"):
        plan.stage(0.0, np.array([4000.0, 0.0, 0.0, 0.0, 3.0, 0.0]))


def test_planetary_onp_explicit_surface_opt_in_preserves_receipt_and_partials():
    cfg = scenario_config_from_dict(scenario(duration=10.0))
    detailed = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((0.0, 1.0, 0.0), 2.0, cd=2.0),),
        density_kg_m3=1.0e-12,
    )
    model = PlanetaryONP(cfg, "probe", detailed_forces=detailed)
    state = np.array([4000.0, 100.0, 200.0, -0.1, 3.0, 0.2])
    surface_state = model.propagate(state, 0.0, 2.0)
    native_state = PlanetaryONP(cfg, "probe").propagate(state, 0.0, 2.0)
    assert np.linalg.norm(surface_state - native_state) > 0.0
    receipt = model.metadata()["detailed_surface_force_model"]
    assert receipt["schema"] == "oel.detailed_surface_force_model.v1"
    assert receipt["facet_count"] == 1
    assert receipt["components"]["articulated_drag"] is True
    transition = model.transition(state, 0.0, 1.0, parameters={"mass_kg": 0.1})
    assert np.all(np.isfinite(transition.partials["mass_kg"]))


def test_detailed_drag_rejects_isotropic_double_count():
    raw = scenario(
        duration=10.0,
        planetary={
            "atmosphere": {
                "model": "exponential",
                "altitude_datum": {"kind": "radial_sphere", "radius_km": 3396.19},
                "altitude_domain_km": [0.0, 1000.0],
                "reference_density_kg_m3": 1.0e-12,
                "reference_altitude_km": 100.0,
                "scale_height_km": 20.0,
            },
            "drag": {"enabled": True},
        },
    )
    _, environment, _ = prepared(raw)
    detailed = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((-1.0, 0.0, 0.0), 2.0),),
        density_kg_m3=1.0e-12,
    )
    with pytest.raises(ValueError, match="isotropic planetary drag"):
        PlanetaryForcePlan(environment, mass_kg=100.0, cd=2.2, drag_area_m2=1.0, detailed_forces=detailed)
    environment.selections["srp"]["enabled"] = True
    srp_only = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((1.0, 0.0, 0.0), 2.0),),
        sun_position_at=lambda _t: [2.0 * AU_KM, 0.0, 0.0],
    )
    with pytest.raises(ValueError, match="isotropic planetary SRP"):
        PlanetaryForcePlan(
            environment,
            mass_kg=100.0,
            cd=0.0,
            drag_area_m2=0.0,
            cr=1.3,
            srp_area_m2=2.0,
            detailed_forces=srp_only,
        )
    with pytest.raises(ValueError, match="shadow"):
        DetailedSurfaceForceModel(
            mass_kg=1.0,
            facets=(SurfaceFacet((1.0, 0.0, 0.0), 1.0),),
            sun_position_at=lambda _t: [0.0, 0.0, 0.0],
            shadow_factor_at=lambda _t, _x: 1.1,
        ).evaluate(0.0, [7000.0, 0.0, 0.0, 0.0, 7.0, 0.0])


def test_detailed_replacement_does_not_reenable_disabled_native_loads():
    raw = scenario(
        duration=10.0,
        planetary={"drag": {"enabled": False}, "srp": {"enabled": False}},
    )
    _, environment, _ = prepared(raw)
    detailed = DetailedSurfaceForceModel(
        mass_kg=100.0,
        facets=(SurfaceFacet((1.0, 0.0, 0.0), 2.0, cd=2.0),),
        density_kg_m3=1.0e-12,
    )
    plan = PlanetaryForcePlan(
        environment,
        mass_kg=100.0,
        cd=2.2,
        drag_area_m2=1.0,
        cr=1.3,
        srp_area_m2=2.0,
        detailed_forces=detailed,
    )
    total, details = plan.stage(0.0, [4000.0, 0.0, 0.0, 0.0, 3.0, 0.0])
    assert details["forces_km_s2"]["drag"] == pytest.approx([0.0, 0.0, 0.0])
    assert details["forces_km_s2"]["srp"] == pytest.approx([0.0, 0.0, 0.0])
    component_sum = sum(details["forces_km_s2"].values(), start=np.zeros(3))
    assert total == pytest.approx(component_sum)
