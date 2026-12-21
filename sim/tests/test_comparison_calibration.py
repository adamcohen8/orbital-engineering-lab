"""Calibration controls for native-observation comparison margins."""

from copy import deepcopy

import numpy as np
import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.comparison_calibration import (
    MINIMUM_UNITS,
    SCHEMA,
    calibrate_comparison,
    read_calibration,
    synthetic_calibration,
)


def _cases(count=MINIMUM_UNITS, dimension=2):
    covariance = [[1.0, 0.25], [0.25, 2.0]] if dimension == 2 else np.eye(dimension).tolist()
    plus = [6.0, 0.0] if dimension == 2 else [6.0] + [0.0] * (dimension - 1)
    minus = (-np.asarray(plus)).tolist()
    return [
        {
            "arc_id": f"arc-{index}",
            "residual": [0.1 * np.sin(index), -0.1 * np.cos(index)] if dimension == 2 else [0.1] * dimension,
            "covariance": covariance,
            "sample_ids": [f"range-{j}" for j in range(dimension)],
            "null_displacements": {"plus": plus, "minus": minus},
            "provenance": {"source": "independent-test-arc", "independent": True, "index": index},
        }
        for index in range(count)
    ]


def test_calibration_freezes_upper_nis_and_upper_margin_with_paired_controls():
    packet = calibrate_comparison(_cases(), domain={"sensor": "range", "dimension": 2})
    assert packet["data"]["schema"] == SCHEMA
    assert packet["data"]["unit_ids"] == sorted(f"arc-{i}" for i in range(MINIMUM_UNITS))
    assert packet["data"]["max_nis_per_component"] < 1.0
    values = packet["data"]["calibration"]["margin_nats_values"]
    assert packet["data"]["margin_nats"] == pytest.approx(np.quantile(values, 0.99))
    assert packet["data"]["calibration"]["unit_count"] == MINIMUM_UNITS
    assert len(packet["data"]["calibration"]["paired_controls"]) == MINIMUM_UNITS


def test_read_calibration_binds_digest_domain_and_out_of_sample_arc():
    domain = {"sensor": "range", "dimension": 2}
    packet = calibrate_comparison(_cases(), domain=domain)
    assert (
        read_calibration(packet, expected_sha256=packet["sha256"], domain=domain, arc_id="held-out")["schema"] == SCHEMA
    )
    with pytest.raises(ValueError, match="disjoint"):
        read_calibration(packet, expected_sha256=packet["sha256"], domain=domain, arc_id="arc-0")
    with pytest.raises(ValueError, match="domain"):
        read_calibration(packet, expected_sha256=packet["sha256"], domain={"sensor": "slr", "dimension": 2}, arc_id="x")
    changed = deepcopy(packet)
    changed["data"]["margin_nats"] += 1.0
    with pytest.raises(ValueError, match="digest"):
        read_calibration(changed, expected_sha256=packet["sha256"], domain=domain, arc_id="x")


def test_synthetic_fixture_is_deterministic_and_explicitly_development_only():
    domain = {"sensor": "radio", "dimension": 2, "regime": "LEO"}
    first = synthetic_calibration(domain, [[1.0, 0.2], [0.2, 2.0]], seed=13, count=32)
    second = synthetic_calibration(domain, [[1.0, 0.2], [0.2, 2.0]], seed=13, count=32)
    assert first == second
    assert first["data"]["purpose"] == "development_only_synthetic_calibration"
    assert first["data"]["synthetic"] == {"seed": 13, "count": 32, "covariance": [[1.0, 0.2], [0.2, 2.0]]}
    assert canonical_digest(first["data"]) == first["sha256"]


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda cases: cases.pop(), "at least"),
        (lambda cases: cases[1].update(arc_id=cases[0]["arc_id"]), "duplicate"),
        (lambda cases: cases[1].update(provenance={"source": "shared", "independent": False}), "independent"),
        (lambda cases: cases[1].update(null_displacements={"plus": [1.0, 0.0], "minus": [1.0, 0.0]}), "symmetric"),
        (lambda cases: cases[1].update(covariance=[[1.0, 2.0], [2.0, 1.0]]), "positive definite"),
    ],
)
def test_calibration_rejects_bad_split_provenance_and_covariance(mutator, message):
    cases = _cases()
    mutator(cases)
    with pytest.raises(ValueError, match=message):
        calibrate_comparison(cases, domain={"dimension": 2})


def test_calibration_requires_domain_and_quantile_contract():
    with pytest.raises(ValueError, match="domain"):
        calibrate_comparison(_cases(), domain={})
    with pytest.raises(ValueError, match="quantile"):
        calibrate_comparison(_cases(), domain={"dimension": 2}, quantile=0.2)
    with pytest.raises(ValueError, match="dimension"):
        synthetic_calibration({"dimension": 3}, np.eye(2), seed=1)
