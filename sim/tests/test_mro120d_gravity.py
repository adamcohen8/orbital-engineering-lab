"""Independent contract and force checks for the bundled MRO120D field."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import sph_harm_y

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.dynamics.planetary.frames import prepare_rotation
from sim.dynamics.planetary.resources import DATA_ROOT
from sim.tests.test_planetary_onp import prepared, scenario


def _mro120d_potential(gravity, position):
    """Evaluate the admitted field with SciPy's normalized complex harmonics.

    ``sph_harm_y`` remains finite for the high-order terms where the legacy
    factorial/associated-Legendre reference overflows. The real and imaginary
    parts are converted to the OEL fully-normalized, no-Condon--Shortley
    convention before applying C/S coefficients.
    """

    radius = float(np.linalg.norm(position))
    theta = math.acos(float(position[2]) / radius)
    longitude = math.atan2(float(position[1]), float(position[0]))
    compiled = gravity.compiled
    value = 0.0
    for n in range(2, compiled.n_max + 1):
        scale = (gravity.radius_km / radius) ** n
        for m in range(min(n, compiled.m_max) + 1):
            harmonic = sph_harm_y(n, m, theta, longitude)
            factor = math.sqrt(4.0 * math.pi * (1.0 if m == 0 else 2.0))
            harmonic = ((-1) ** m) * factor * harmonic
            value += scale * (
                compiled.c_nm[n, m] * float(np.real(harmonic))
                + compiled.s_nm[n, m] * float(np.imag(harmonic))
            )
    return gravity.mu_km3_s2 / radius * value


def _mro120d_reference_harmonic(gravity, position):
    """Five-point Cartesian gradient of the independent potential."""

    h = 0.05
    result = []
    for axis in range(3):
        delta = np.eye(3)[axis] * h
        result.append(
            (
                -_mro120d_potential(gravity, position + 2 * delta)
                + 8 * _mro120d_potential(gravity, position + delta)
                - 8 * _mro120d_potential(gravity, position - delta)
                + _mro120d_potential(gravity, position - 2 * delta)
            )
            / (12 * h)
        )
    return np.array(result)


def test_mro120d_loads_with_its_native_frame_and_full_degree():
    _, environment, _ = prepared(
        scenario(
            "mars",
            duration=120.0,
            planetary={"gravity": {"model": "mro120d_static"}},
        )
    )
    assert environment.gravity.compiled.n_max == 120
    assert environment.gravity.compiled.m_max == 120
    assert environment.gravity.frame_id == "MRO120D_MARS"
    assert environment.gravity_frame.frame_id == "MRO120D_MARS"
    assert environment.gravity.radius_km == pytest.approx(3396.0)
    assert environment.gravity.mu_km3_s2 == pytest.approx(42828.3758157561)
    receipts = {Path(r.path).name: r.sha256 for r in environment.gravity.receipts}
    assert receipts["jgmro_120d_sha.tab"] == (
        "00c3a2fada7bdfb8022962752b1226be1de21ea469f9e88af5d8dc47d23883bd"
    )
    assert receipts["jgmro_120d_sha.lbl"] == (
        "e8df779f9170653f78c7dd967c3a1a1a9928c25b732d614b6238d114ca271426"
    )


def test_mro120d_config_pins_dataset_and_frame_contract():
    with pytest.raises(ValueError, match="Bundled MRO120D uses its pinned dataset"):
        scenario_config_from_dict(
            scenario(
                "mars",
                planetary={
                    "gravity": {
                        "model": "mro120d_static",
                        "coeff_path": "untrusted.tab",
                    }
                },
            )
        )
    with pytest.raises(ValueError, match="mro120d rotation requires"):
        scenario_config_from_dict(
            scenario(
                "mars",
                planetary={
                    "gravity": {"model": "gmm2b_static"},
                    "gravity_frame": {"model": "mro120d"},
                },
            )
        )


@pytest.mark.parametrize(
    "r",
    ([4000.0, 100.0, 200.0], [-4200.0, 30.0, 650.0], [1.0e5, -2.0e4, 3.0e4]),
)
def test_mro120d_force_matches_independent_legendre_gradient(r):
    _, environment, plan = prepared(
        scenario(
            "mars",
            duration=120.0,
            planetary={"gravity": {"model": "mro120d_static"}},
        )
    )
    rotation, _ = environment.gravity_frame.evaluate(37.0)
    body_position = np.asarray(r, dtype=float)
    inertial_state = np.r_[rotation.T @ body_position, [0.0, 0.0, 0.0]]
    got = plan.stage(37.0, inertial_state)[1]["forces_km_s2"]["harmonics"]
    expected = rotation.T @ _mro120d_reference_harmonic(
        environment.gravity, body_position
    )
    np.testing.assert_allclose(got, expected, atol=2e-10, rtol=0.0)


def test_mro120d_rotation_matches_independent_label_factorization():
    # The SHADR label gives body-to-inertial Rz(-N) Rx(-J) Rz(-PSI)
    # Rx(-I) Rz(-PHI). OEL gravity consumes its inverse, with the factors
    # reversed in the passive matrix convention used by the native owner.
    resource = json.loads((DATA_ROOT / "mars_mro120d_rotation.json").read_text())
    frame = prepare_rotation("mars", {"model": "mro120d"}, 2454472.5)
    actual, _ = frame.evaluate(0.0)
    tdb = frame.elapsed_tdb_s(0.0)
    days = tdb / 86400.0
    # These constants are transcribed from the PDS label, rather than read
    # from the JSON under test. The label defines the body-to-inertial
    # factors Rz(-N) Rx(-J) Rz(-PSI) Rx(-I) Rz(-PHI); the native path consumes
    # their inverse in the reversed order.
    mars_year_rate = 191.39 / 365.25
    label_values = [
        133.386276647 + 350.891985307 * days,
        25.189382293 - 0.000000001 * days,
        81.9683988032 - 0.0000057863 * days,
        24.67682669,
        3.37919183,
    ]
    # The label's seasonal amplitudes are milliarcseconds. The phase epoch
    # is January 1999, i.e. 365.5 days before J2000, and each harmonic uses
    # one (not two) times the stated Mars mean-motion rate.
    for amplitude_mas, harmonic, trig in (
        (481, 1, "cos"),
        (-155, 1, "sin"),
        (-103, 2, "cos"),
        (-93, 2, "sin"),
        (-35, 3, "cos"),
        (-3, 3, "sin"),
        (-10, 4, "cos"),
        (-8, 4, "sin"),
    ):
        phase = math.radians(harmonic * mars_year_rate * (days + 365.5))
        label_values[0] += amplitude_mas / 3.6e6 * (
            math.cos(phase) if trig == "cos" else math.sin(phase)
        )

    resource_values = [
        a["offset_deg"] + a["rate_deg_day"] * days for a in resource["angles"]
    ]
    for term in resource["angles"][0]["terms"]:
        phase = math.radians(term["phase_deg"] + term["rate_deg_day"] * days)
        resource_values[0] += term["amplitude_deg"] * (
            math.cos(phase) if term["trig"] == "cos" else math.sin(phase)
        )
    for term, harmonic in zip(
        resource["angles"][0]["terms"], (1, 1, 2, 2, 3, 3, 4, 4), strict=True
    ):
        assert term["rate_deg_day"] == pytest.approx(harmonic * mars_year_rate)
        assert term["phase_deg"] == pytest.approx(harmonic * mars_year_rate * 365.5)
    np.testing.assert_allclose(label_values, resource_values, atol=2e-12, rtol=0.0)
    values = resource_values

    def passive(axis, angle_deg):
        angle = math.radians(angle_deg)
        c, s = math.cos(angle), math.sin(angle)
        if axis == 2:
            return np.array(((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)))
        return np.array(((1.0, 0.0, 0.0), (0.0, c, s), (0.0, -s, c)))

    expected = np.eye(3)
    for axis, angle in zip(resource["axes"], values, strict=True):
        expected = expected @ passive(axis, angle)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0.0)
    np.testing.assert_allclose(actual @ actual.T, np.eye(3), atol=3e-15, rtol=0.0)
    assert np.linalg.det(actual) == pytest.approx(1.0, abs=3e-15)
