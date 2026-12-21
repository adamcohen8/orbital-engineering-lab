"""Portable O1 structure products and relocation checks."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.delivery import _seal
from sim.orbint.structure_bundle import (
    BUNDLE,
    COMPARISON,
    FIT,
    LIBRARY,
    package_structure_bundle,
    read_structure_bundle,
    relocate_structure_bundle,
    replay_structure_bundle,
    verify_structure_bundle,
    write_structure_bundle,
)


def _products():
    library = {
        "schema": LIBRARY,
        "domain": "cislunar",
        "system": "earth_moon",
        "frame": "Earth-Moon barycentric rotating",
        "units": ["km", "km/s"],
        "families": ["halo"],
        "branches": ["L1_N", "L2_S"],
        "constants": {"mass_parameter": 0.01215},
        "limitations": "Synthetic CR3BP library with mirrored z sections.",
    }
    fit = _seal(
        {
            "schema": FIT,
            "request": {"schema": "oel.orbint.structure_request.v1", "domain": "cislunar"},
            "request_sha256": canonical_digest({"schema": "oel.orbint.structure_request.v1", "domain": "cislunar"}),
            "models": [{"id": "L1_N", "status": "fitted"}],
            "status": "issued",
            "intent_established": False,
        }
    )
    comparison = _seal(
        {
            "schema": COMPARISON,
            "status": "complete",
            "outcome": "supported_within_model_set",
            "best_tested": "L1_N",
            "fit_sha256": fit["sha256"],
            "observations_sha256": "b" * 64,
            "intent_established": False,
        }
    )
    return library, fit, comparison


def test_bundle_seals_products_and_external_investigation_pin():
    library, fit, comparison = _products()
    bundle = package_structure_bundle(
        library,
        fit,
        comparison,
        investigation_pin={"branch": "main", "revision": 2, "sha256": "c" * 64},
        investigation_product_pins={"history": "d" * 64, "models": "e" * 64},
        source_pins={"tracking-arc": "f" * 64},
    )
    assert bundle["data"]["schema"] == BUNDLE
    checked = verify_structure_bundle(bundle, expected_sha256=bundle["sha256"])
    assert checked["products"]["structure_fit"]["sha256"] == fit["sha256"]
    assert checked["investigation_pin"]["revision"] == 2
    receipt = replay_structure_bundle(bundle, expected_sha256=bundle["sha256"])
    assert receipt["status"] == "replay_verified"
    assert receipt["external_references_followed"] is False
    assert receipt["physical_accuracy_established"] is False


def test_bundle_round_trips_after_relocation_without_paths(tmp_path):
    library, fit, comparison = _products()
    bundle = package_structure_bundle(library, fit, comparison)
    source = tmp_path / "source.json"
    target = tmp_path / "relocated" / "bundle.json"
    assert write_structure_bundle(source, bundle) == bundle["sha256"]
    relocated = relocate_structure_bundle(source, target, expected_sha256=bundle["sha256"])
    assert relocated == bundle
    loaded = read_structure_bundle(target, expected_sha256=bundle["sha256"])
    assert replay_structure_bundle(loaded)["bundle_sha256"] == bundle["sha256"]


def test_bundle_rejects_tampering_and_schema_cross_links(tmp_path):
    library, fit, comparison = _products()
    bundle = package_structure_bundle(library, fit, comparison)
    altered = copy.deepcopy(bundle)
    altered["data"]["source_pins"] = {"changed": "1" * 64}
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_structure_bundle(altered, expected_sha256=bundle["sha256"])

    wrong = copy.deepcopy(comparison)
    wrong["data"]["fit_sha256"] = "0" * 64
    wrong["sha256"] = canonical_digest(wrong["data"])
    with pytest.raises(ValueError, match="comparison.fit_sha256"):
        package_structure_bundle(library, fit, wrong)

    with pytest.raises(ValueError, match="overwrite"):
        write_structure_bundle(tmp_path, bundle)


def test_bundle_requires_c_pin_for_product_pins():
    library, fit, comparison = _products()
    with pytest.raises(ValueError, match="investigation_pin"):
        package_structure_bundle(library, fit, comparison, investigation_product_pins={"history": "a" * 64})


def test_complete_observations_enable_same_engine_numerical_replay():
    # The development example is intentionally the producer-side route. This
    # test checks that the portable bundle invokes those same registered
    # owners, rather than replaying a cached score.
    from sim.orbint.structures import library as structure_library

    run = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/structure_study.py"))["run"]
    study = run("formation")
    bundle = package_structure_bundle(
        structure_library("formation", "earth"),
        study["fit"],
        study["comparison"],
        observations=study["observations"],
    )
    receipt = replay_structure_bundle(bundle, expected_sha256=bundle["sha256"])
    assert receipt["verification"] == "numerical_and_integrity"
    assert receipt["scientific_replay"] == "same_engine"


def test_bundle_binds_library_and_request():
    library, fit, comparison = _products()
    with pytest.raises(ValueError, match="library"):
        package_structure_bundle(dict(library, domain="formation"), fit, comparison)
    fit["data"]["request"]["domain"] = "formation"
    with pytest.raises(ValueError, match="request"):
        package_structure_bundle(library, _seal(fit["data"]), comparison)
