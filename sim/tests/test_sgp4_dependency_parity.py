from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sim.dynamics.orbit.ogp import ogp_propagate_teme_batch_reference
from sim.dynamics.orbit.sgp4 import sgp4_propagate_teme, sgp4_propagate_teme_batch_numba
from sim.dynamics.orbit.tle import parse_tle_lines

sgp4_api = pytest.importorskip("sgp4.api")


REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_POSITION_COMPONENT_DELTA_KM = 1.0e-8
MAX_VELOCITY_COMPONENT_DELTA_KM_S = 2.0e-12


def _reference_paths() -> list[Path]:
    public_fixture_paths = sorted((REPO_ROOT / "sim" / "tests" / "fixtures" / "sgp4_2_23_reference").glob("*.json"))
    ogp_paths = sorted((REPO_ROOT / "validation" / "data" / "ogp_reference").glob("*python_sgp4_2_23.json"))
    cosmos_path = REPO_ROOT / "validation" / "data" / "sgp4_reference" / "cosmos_2428_python_sgp4_2_23.json"
    if not cosmos_path.is_file():
        return public_fixture_paths
    return [
        *ogp_paths,
        cosmos_path,
    ]


@pytest.mark.parametrize("reference_path", _reference_paths(), ids=lambda path: path.stem)
def test_approved_sgp4_matches_saved_2_23_reference_vectors(
    reference_path: Path,
) -> None:
    """Keep dependency upgrades below the documented native-TEME parity limits."""

    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    tle = reference["tle"]
    satellite = sgp4_api.Satrec.twoline2rv(tle["line1"], tle["line2"])

    for sample in reference["samples"]:
        error, position, velocity = satellite.sgp4_tsince(sample["tsince_min"])
        assert error == 0

        position_delta = max(
            abs(actual - expected) for actual, expected in zip(position, sample["position_teme_km"], strict=True)
        )
        velocity_delta = max(
            abs(actual - expected) for actual, expected in zip(velocity, sample["velocity_teme_km_s"], strict=True)
        )
        assert position_delta <= MAX_POSITION_COMPONENT_DELTA_KM
        assert velocity_delta <= MAX_VELOCITY_COMPONENT_DELTA_KM_S


def test_manual_sgp4_matches_independent_high_eccentricity_near_earth_case() -> None:
    """Exercise un-Kozai initialization with a deliberately nonphysical stress case.

    The synthetic e=0.986 orbit has perigee below Earth's surface; it is a
    numerical stress test for the SGP4 equations, not a physical orbit claim.
    """

    template = parse_tle_lines(
        "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003",
        "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004",
    )
    elements = replace(
        template,
        inclination_deg=168.10742056546096,
        raan_deg=348.39126469028514,
        eccentricity=0.9858202943197842,
        argp_deg=294.95991850512956,
        mean_anomaly_deg=238.04788617276168,
        mean_motion_rev_per_day=8.000121857994579,
        bstar=-0.01080396543999683,
    )
    satellite = sgp4_api.Satrec()
    satellite.sgp4init(
        sgp4_api.WGS72,
        "i",
        25544,
        elements.epoch_jd_utc - 2433281.5,
        elements.bstar,
        0.0,
        0.0,
        elements.eccentricity,
        math.radians(elements.argp_deg),
        math.radians(elements.inclination_deg),
        math.radians(elements.mean_anomaly_deg),
        elements.mean_motion_rev_per_day * 2.0 * math.pi / 1440.0,
        math.radians(elements.raan_deg),
    )

    for tsince_min in (-24779.408288093542, 0.0, 500.0):
        error, position, velocity = satellite.sgp4_tsince(tsince_min)
        assert error == 0
        state = sgp4_propagate_teme(elements, tsince_min)
        assert state.error is None
        np.testing.assert_allclose(state.position_teme_km, position, rtol=0.0, atol=2.0e-8)
        np.testing.assert_allclose(state.velocity_teme_km_s, velocity, rtol=0.0, atol=3.0e-12)


def test_manual_and_numba_sgp4_match_vanguard_reference_tightly() -> None:
    """Keep both Python implementations accurate on a physical high-e orbit."""

    path = Path(__file__).resolve().parents[1] / "dynamics/orbit/data/vanguard1_teme_reference.json"
    reference = json.loads(path.read_text(encoding="utf-8"))
    tle = reference["tle"]
    elements = parse_tle_lines(tle["line1"], tle["line2"])
    offsets = [sample["tsince_min"] for sample in reference["samples"]]
    expected_position = np.array([sample["position_teme_km"] for sample in reference["samples"]])
    expected_velocity = np.array([sample["velocity_teme_km_s"] for sample in reference["samples"]])

    scalar_position = np.array([sgp4_propagate_teme(elements, offset).position_teme_km for offset in offsets])
    scalar_velocity = np.array([sgp4_propagate_teme(elements, offset).velocity_teme_km_s for offset in offsets])
    accelerated = sgp4_propagate_teme_batch_numba([elements], offsets)
    assert np.all(accelerated.success)

    for position, velocity in ((scalar_position, scalar_velocity),
                               (accelerated.position_teme_km[0], accelerated.velocity_teme_km_s[0])):
        np.testing.assert_allclose(position, expected_position, rtol=0.0, atol=2.0e-8)
        np.testing.assert_allclose(velocity, expected_velocity, rtol=0.0, atol=2.0e-9)


@pytest.mark.parametrize("backend", ["python", "numba"])
def test_near_earth_decay_status_matches_independent_sgp4(backend: str) -> None:
    # Case 29141 from the Vallado SGP4 verification suite covers late decay.
    line1 = "1 29141U 85108AA  06170.26783845  .99999999  00000-0  13519-0 0   718"
    line2 = "2 29141  82.4288 273.4882 0015848 277.2124  83.9133 15.93343074  6828"
    elements = parse_tle_lines(line1, line2, require_checksum=True)
    satellite = sgp4_api.Satrec.twoline2rv(line1, line2)
    offsets = [422.0, 423.0, 400.0, 422.0]
    reference = [satellite.sgp4_tsince(offset) for offset in offsets]
    assert [code for code, _, _ in reference] == [0, 6, 0, 0]

    if backend == "numba":
        pytest.importorskip("numba")
        result = sgp4_propagate_teme_batch_numba([elements], offsets)
    else:
        result = ogp_propagate_teme_batch_reference([elements], offsets)

    assert result.success[0].tolist() == [True, False, True, True]
    assert "error code 6" in result.errors[0, 1]
    np.testing.assert_array_equal(result.position_teme_km[0, 1], 0.0)
    np.testing.assert_array_equal(result.velocity_teme_km_s[0, 1], 0.0)
    for index, (code, position, velocity) in enumerate(reference):
        if code == 0:
            np.testing.assert_allclose(result.position_teme_km[0, index], position, rtol=0, atol=1e-4)
            np.testing.assert_allclose(result.velocity_teme_km_s[0, index], velocity, rtol=0, atol=1e-7)
