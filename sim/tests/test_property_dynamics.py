from __future__ import annotations

import numpy as np
import pytest

from sim.estimation.property_dynamics import PropertyArc


def _model(**extra):
    model = {
        "schema": "oel.property_arc.model.v1",
        "initial_state": [6778.0, 0.0, 80.0, 0.0, 7.67, 0.12],
        "mass_kg": 300.0,
        "drag_coefficient": 2.2,
        "reflectivity_coefficient": 1.2,
        "density_kg_m3": 1.0e-7,
        "sun_pos_eci_km": [149597870.7, 0.0, 0.0],
        "shadow_model": "none",
    }
    model.update(extra)
    return model


def test_shape_and_initial_epoch_are_preserved():
    arc = PropertyArc(_model(), [0.0, 30.0, 60.0])
    result = arc.predict(0.01, 0.01)
    assert result.shape == (3, 6)
    np.testing.assert_allclose(result[0], np.asarray(_model()["initial_state"]), rtol=0, atol=2e-10)


def test_relative_profiles_change_the_force_history():
    base = PropertyArc(_model(), [60.0, 120.0]).predict(0.01, 0.01)
    varied = PropertyArc(
        _model(
            density_profile=[{"time_s": 0.0, "multiplier": 1.0}, {"time_s": 60.0, "multiplier": 3.0}],
            area_profile=[{"time_s": 0.0, "multiplier": 1.0}, {"time_s": 60.0, "multiplier": 2.0}],
        ),
        [60.0, 120.0],
    ).predict(0.01, 0.01)
    assert np.linalg.norm(varied[-1] - base[-1]) > 1e-9


def test_refinement_converges_and_eclipse_switch_changes_srp():
    coarse = PropertyArc(_model(shadow_model="none"), [180.0]).predict(0.01, 0.01, refinement=8)
    refined = PropertyArc(_model(shadow_model="none"), [180.0]).predict(0.01, 0.01, refinement=16)
    assert np.linalg.norm(refined[-1] - coarse[-1]) < 1e-5
    eclipse_state = [-6778.0, 0.0, 80.0, 0.0, -7.67, 0.12]
    sunlit = PropertyArc(_model(shadow_model="none", initial_state=eclipse_state), [180.0]).predict(0.01, 0.01)
    eclipsed = PropertyArc(_model(shadow_model="cylindrical", initial_state=eclipse_state), [180.0]).predict(0.01, 0.01)
    assert np.linalg.norm(sunlit[-1] - eclipsed[-1]) > 1e-12


@pytest.mark.parametrize("times", [[], [-1.0, 1.0], [0.0, 1.0, 1.0]])
def test_time_contract(times):
    with pytest.raises(ValueError):
        PropertyArc(_model(), times)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(drag_m2_kg=0.0, srp_m2_kg=0.01),
        dict(drag_m2_kg=0.01, srp_m2_kg=0.0),
        dict(drag_m2_kg=0.01, srp_m2_kg=0.01, refinement=0),
    ],
)
def test_parameter_contract(kwargs):
    arc = PropertyArc(_model(), [0.0, 60.0])
    with pytest.raises(ValueError):
        arc.predict(**kwargs)


def test_unknown_model_field_and_bad_profile_are_rejected():
    with pytest.raises(ValueError):
        PropertyArc(_model(extra=True), [0.0, 1.0])
    with pytest.raises(ValueError):
        PropertyArc(_model(density_profile=[{"time_s": 10.0, "multiplier": 1.0}]), [0.0, 1.0])


def test_effective_ratios_include_coefficients_and_primitive_scale_is_arbitrary():
    model = _model(density_kg_m3=1e-11)
    times = [0.0, 45.0, 91.0, 180.0]
    expected = PropertyArc(model, times).predict(0.12, 0.08)
    other = dict(model, mass_kg=600.0, drag_coefficient=1.1, reflectivity_coefficient=2.4)
    np.testing.assert_allclose(PropertyArc(other, times).predict(0.12, 0.08), expected, rtol=0, atol=2e-11)
    other = dict(model, density_kg_m3=2e-11)
    np.testing.assert_allclose(PropertyArc(other, times).predict(0.06, 0.08), expected, rtol=0, atol=2e-11)


def test_stage_profile_samples_onp_times(monkeypatch):
    from sim.estimation import property_dynamics as module

    received = []
    owner = module.drag_plugin

    def recording(t, x, env, context):
        received.append((t, env["density_kg_m3"]))
        return owner(t, x, env, context)

    monkeypatch.setattr(module, "drag_plugin", recording)
    m = _model(
        density_kg_m3=1e-11, density_profile=[dict(time_s=0.0, multiplier=1.0), dict(time_s=10.0, multiplier=3.0)]
    )
    PropertyArc(m, [0.0, 10.0]).predict(0.1, 0.1)
    np.testing.assert_allclose(received, [(0.0, 1e-11), (5.0, 2e-11), (5.0, 2e-11), (10.0, 3e-11)], rtol=1e-10, atol=0)


@pytest.mark.parametrize("changing", [False, True])
def test_property_arc_stage_and_reference_parity(changing):
    model = _model()
    if changing:
        model["density_profile"] = [dict(time_s=0., multiplier=1.), dict(time_s=31., multiplier=2.)]
    native = PropertyArc(model, [0., 30., 100.])
    reference = PropertyArc(model, [0., 30., 100.], numeric_backend="python")
    assert native.numeric_stage()["kind"] == "unknown"
    np.testing.assert_allclose(native.predict(.01, .01), reference.predict(.01, .01), rtol=0., atol=2.e-9)
    assert native.numeric_stage()["kind"] == ("mixed" if changing else "rust")
    assert reference.numeric_stage()["kind"] == "reference"
