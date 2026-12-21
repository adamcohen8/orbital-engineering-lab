"""Portable, content-addressed structure products for ORBINT investigations.

The structure fitting owner deliberately returns the library, fit, and
comparison products as separate documents.  This module provides the small C
boundary that makes those products portable together.  It stores no path and
never follows an investigation reference.  A C investigation is linked by an
opaque branch/revision/receipt pin, so moving the bundle cannot silently move
or rewrite the investigation that produced it.

Verification here is an integrity and contract check.  It does not establish
physical accuracy, model adequacy, or independence of the linked evidence.
Those questions remain owned by the structure and investigation workflows.
"""

from __future__ import annotations

import os
import re
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from sim.data_io.common import decode_text, json_bytes, read_bytes, strict_json
from sim.estimation.augmented_dynamics import canonical_digest

from .delivery import _seal

BUNDLE = "oel.orbint.structure_bundle.v1"
REPLAY = "oel.orbint.structure_bundle_replay.v1"
LIBRARY = "oel.orbint.structure_library.v1"
FIT = "oel.orbint.structure_fit.v1"
COMPARISON = "oel.orbint.structure_comparison.v1"
_SHA = re.compile(r"^[0-9a-f]{64}$")
_MAX_BYTES = 256 * 1024 * 1024

# The action interface uses these fields for validation and discovery.  File
# operations are intentionally available as Python helpers too, since a
# relocated bundle should be usable without an investigation directory.
ROUTES = {
    "package_structure_bundle": (
        "compute",
        "library fit comparison",
        "investigation_pin investigation_product_pins source_pins observations observations_sha256",
        "Seal a structure library, fit, and comparison with external C pins.",
    ),
    "verify_structure_bundle": (
        "read",
        "bundle expected_sha256",
        "",
        "Verify a portable structure bundle without opening its linked investigation.",
    ),
    "replay_structure_bundle": (
        "compute",
        "bundle expected_sha256",
        "",
        "Replay the content and schema checks after a bundle is relocated.",
    ),
    "relocate_structure_bundle": (
        "write",
        "source destination expected_sha256",
        "",
        "Copy one verified bundle to a new regular file and return its unchanged pin.",
    ),
}


def _sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _bounded_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or not value.isprintable():
        raise ValueError(f"{field} must be trimmed printable text")
    if len(value) > 4096:
        raise ValueError(f"{field} is too long")
    return value


def _pin(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {"branch", "revision", "sha256"}:
        raise ValueError(f"{field} must contain branch, revision and sha256")
    branch = _bounded_text(value["branch"], f"{field}.branch")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", branch):
        raise ValueError(f"{field}.branch is not a valid investigation branch")
    if type(value["revision"]) is not int or value["revision"] < 0 or value["revision"] >= 512:
        raise ValueError(f"{field}.revision must be a bounded nonnegative integer")
    return dict(branch=branch, revision=value["revision"], sha256=_sha(value["sha256"], f"{field}.sha256"))


def _pin_map(value: Any, field: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping of identities to digests")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field} keys must be text")
    result = {}
    for key in sorted(value):
        name = _bounded_text(key, f"{field} key")
        result[name] = _sha(value[key], f"{field}.{name}")
    return result


def _library(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != LIBRARY:
        raise ValueError(f"library must use {LIBRARY}")
    required = {"schema", "domain", "system", "frame", "units", "families", "branches", "constants", "limitations"}
    if not required <= set(value):
        raise ValueError("library is missing a required field")
    domain = _bounded_text(value["domain"], "library.domain")
    if domain not in {"formation", "cislunar"}:
        raise ValueError("library.domain is unsupported")
    _bounded_text(value["system"], "library.system")
    _bounded_text(value["frame"], "library.frame")
    if value["units"] != ["km", "km/s"]:
        raise ValueError("library.units must be kilometres and kilometres per second")
    for field in ("families", "branches"):
        entries = value[field]
        if not isinstance(entries, list) or any(not isinstance(item, str) or not item.strip() for item in entries):
            raise ValueError(f"library.{field} must be a list of names")
        if len(set(entries)) != len(entries):
            raise ValueError(f"library.{field} contains duplicates")
    if not isinstance(value["constants"], (Mapping, type(None))):
        raise ValueError("library.constants must be an object or null")
    _bounded_text(value["limitations"], "library.limitations")
    if "forecast_limit_s" in value and (
        type(value["forecast_limit_s"]) not in (int, float) or value["forecast_limit_s"] <= 0
    ):
        raise ValueError("library.forecast_limit_s must be positive")
    return deepcopy(dict(value))


def _sealed(value: Any, schema: str, field: str) -> tuple[dict[str, Any], str]:
    if not isinstance(value, Mapping) or set(value) != {"data", "sha256"} or not isinstance(value["data"], Mapping):
        raise ValueError(f"{field} must be a sealed document")
    data = dict(value["data"])
    pin = _sha(value["sha256"], f"{field}.sha256")
    if data.get("schema") != schema or canonical_digest(data) != pin:
        raise ValueError(f"{field} schema or digest mismatch")
    return deepcopy(data), pin


def _validate_products(library: Any, fit: Any, comparison: Any):
    lib = _library(library)
    fit_data, fit_pin = _sealed(fit, FIT, "fit")
    comparison_data, comparison_pin = _sealed(comparison, COMPARISON, "comparison")
    request = fit_data.get("request")
    if not isinstance(request, Mapping) or _sha(
        fit_data.get("request_sha256"), "fit.request_sha256"
    ) != canonical_digest(request):
        raise ValueError("Changed structure request")
    if request.get("domain") != lib["domain"] or fit_data.get("library", lib) != lib:
        raise ValueError("Structure library disagrees with issued fit")
    if comparison_data.get("fit_sha256") != fit_pin:
        raise ValueError("comparison.fit_sha256 must pin the sealed fit")
    if comparison_data.get("observations_sha256") is not None:
        _sha(comparison_data["observations_sha256"], "comparison.observations_sha256")
    return lib, fit, comparison, fit_pin, comparison_pin


def package_structure_bundle(
    library: Mapping[str, Any],
    fit: Mapping[str, Any],
    comparison: Mapping[str, Any],
    *,
    investigation_pin: Mapping[str, Any] | None = None,
    investigation_product_pins: Mapping[str, str] | None = None,
    source_pins: Mapping[str, str] | None = None,
    observations: Mapping[str, Any] | None = None,
    observations_sha256: str | None = None,
) -> dict[str, Any]:
    """Create one sealed portable package from the three O1 products.

    ``investigation_pin`` and the two digest maps are references only.  They
    are copied into the package, never resolved, so the package remains valid
    after the investigation directory or source files are moved.
    """

    lib, fit_packet, comparison_packet, fit_pin, comparison_pin = _validate_products(library, fit, comparison)
    inv = None if investigation_pin is None else _pin(investigation_pin, "investigation_pin")
    inv_products = _pin_map(investigation_product_pins, "investigation_product_pins")
    sources = _pin_map(source_pins, "source_pins")
    if inv is None and inv_products:
        raise ValueError("investigation_product_pins require an investigation_pin")
    if observations is None:
        if observations_sha256 is not None:
            raise ValueError("observations_sha256 requires complete observations")
        obs_pin = None
    else:
        if not isinstance(observations, Mapping):
            raise ValueError("observations must be a JSON object")
        obs_pin = canonical_digest(observations)
        if observations_sha256 is not None and obs_pin != _sha(observations_sha256, "observations_sha256"):
            raise ValueError("observations_sha256 does not match observations")
        if comparison_packet["data"].get("observations_sha256") != obs_pin:
            raise ValueError("comparison.observations_sha256 must pin complete observations")
    data = dict(
        schema=BUNDLE,
        version=1,
        investigation_pin=inv,
        investigation_product_pins=inv_products,
        source_pins=sources,
        observations=None if observations is None else deepcopy(dict(observations)),
        observations_sha256=obs_pin,
        products={
            "structure_library": lib,
            "structure_fit": deepcopy(fit_packet),
            "structure_comparison": deepcopy(comparison_packet),
        },
        product_sha256={
            "structure_library": canonical_digest(lib),
            "structure_fit": fit_pin,
            "structure_comparison": comparison_pin,
        },
        replay=dict(
            method="same_engine_if_complete_observations" if observations is not None else "content_and_schema",
            required_products=["structure_library", "structure_fit", "structure_comparison"],
            follows_investigation=False,
        ),
        physical_accuracy_established=False,
    )
    return _seal(data)


def verify_structure_bundle(bundle: Mapping[str, Any], expected_sha256: str | None = None) -> dict[str, Any]:
    """Verify a sealed package and return its portable payload."""

    if not isinstance(bundle, Mapping) or set(bundle) != {"data", "sha256"} or not isinstance(bundle["data"], Mapping):
        raise ValueError("Expected a sealed structure bundle")
    pin = _sha(bundle["sha256"], "bundle.sha256")
    if expected_sha256 is not None and pin != _sha(expected_sha256, "expected_sha256"):
        raise ValueError("Bundle digest mismatch")
    data = dict(bundle["data"])
    if data.get("schema") != BUNDLE or canonical_digest(data) != pin:
        raise ValueError("Bundle schema or digest mismatch")
    required = {
        "schema",
        "version",
        "investigation_pin",
        "investigation_product_pins",
        "source_pins",
        "products",
        "observations",
        "observations_sha256",
        "product_sha256",
        "replay",
        "physical_accuracy_established",
    }
    if set(data) != required or data["version"] != 1 or data["physical_accuracy_established"] is not False:
        raise ValueError("Bundle metadata is unsupported")
    inv = None if data["investigation_pin"] is None else _pin(data["investigation_pin"], "investigation_pin")
    inv_products = _pin_map(data["investigation_product_pins"], "investigation_product_pins")
    _pin_map(data["source_pins"], "source_pins")
    if inv is None and inv_products:
        raise ValueError("Investigation product pins lack an investigation pin")
    observations = data["observations"]
    obs_pin = data["observations_sha256"]
    if observations is None:
        if obs_pin is not None:
            raise ValueError("observations_sha256 is present without observations")
    else:
        if not isinstance(observations, Mapping) or obs_pin != canonical_digest(observations):
            raise ValueError("Observation digest mismatch")
        _sha(obs_pin, "observations_sha256")
    products = data["products"]
    if not isinstance(products, Mapping) or set(products) != {
        "structure_library",
        "structure_fit",
        "structure_comparison",
    }:
        raise ValueError("Bundle is missing one or more structure products")
    lib, fit, comparison, fit_pin, comparison_pin = _validate_products(
        products["structure_library"], products["structure_fit"], products["structure_comparison"]
    )
    if obs_pin is not None and obs_pin != comparison["data"].get("observations_sha256"):
        raise ValueError("Observation digest differs from scored evidence")
    pins = data["product_sha256"]
    if not isinstance(pins, Mapping) or set(pins) != set(products):
        raise ValueError("Bundle product digest inventory is incomplete")
    expected_products = {
        "structure_library": canonical_digest(lib),
        "structure_fit": fit_pin,
        "structure_comparison": comparison_pin,
    }
    for name, expected in expected_products.items():
        if _sha(pins[name], f"product_sha256.{name}") != expected:
            raise ValueError(f"Product digest mismatch: {name}")
    replay = data["replay"]
    if (
        not isinstance(replay, Mapping)
        or set(replay) != {"method", "required_products", "follows_investigation"}
        or replay["method"] not in ("content_and_schema", "same_engine_if_complete_observations")
        or replay["required_products"] != ["structure_library", "structure_fit", "structure_comparison"]
        or replay["follows_investigation"] is not False
        or (observations is None and replay["method"] != "content_and_schema")
        or (observations is not None and replay["method"] != "same_engine_if_complete_observations")
    ):
        raise ValueError("Unsupported bundle replay contract")
    # Return the canonical copy that was validated.  Callers retain the outer
    # packet pin when they need to cite the bundle itself.
    return deepcopy(data)


def replay_structure_bundle(bundle: Mapping[str, Any], expected_sha256: str | None = None) -> dict[str, Any]:
    """Recheck a bundle after relocation without following external pins."""

    data = verify_structure_bundle(bundle, expected_sha256=expected_sha256)
    pin = _sha(bundle["sha256"], "bundle.sha256")
    recomputed = dict(data["product_sha256"])
    numerical = data["observations"] is not None
    if numerical:
        # Import lazily to keep this record layer independent of the fitting
        # owner and to avoid an import cycle during interface discovery.
        from .structures import compare_structures, fit_structure

        fit_packet = data["products"]["structure_fit"]
        comparison_packet = data["products"]["structure_comparison"]
        request = fit_packet["data"]["request"]
        fit_replay = fit_structure(request, canonical_digest(request))
        if fit_replay["sha256"] != fit_packet["sha256"]:
            raise ValueError("Numerical replay mismatch: structure fit")
        comparison_replay = compare_structures(
            fit_replay,
            data["observations"],
            fit_replay["sha256"],
            data["observations_sha256"],
        )
        if comparison_replay["sha256"] != comparison_packet["sha256"]:
            raise ValueError("Numerical replay mismatch: structure comparison")
    return dict(
        schema=REPLAY,
        status="replay_verified",
        bundle_sha256=pin,
        product_sha256=recomputed,
        investigation_pin=deepcopy(data["investigation_pin"]),
        source_pins=deepcopy(data["source_pins"]),
        verification="numerical_and_integrity" if numerical else "integrity_and_schema",
        scientific_replay="same_engine" if numerical else "not_available",
        physical_accuracy_established=False,
        external_references_followed=False,
    )


def write_structure_bundle(path: str | Path, bundle: Mapping[str, Any], *, expected_sha256: str | None = None) -> str:
    """Atomically publish a verified bundle to a new regular file."""

    verify_structure_bundle(bundle, expected_sha256=expected_sha256)
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise ValueError("Refuse to overwrite an existing structure bundle")
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json_bytes(bundle)
    if len(raw) > _MAX_BYTES:
        raise ValueError("Structure bundle exceeds the local document limit")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".structure-bundle-", delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
        directory = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return _sha(bundle["sha256"], "bundle.sha256")


def read_structure_bundle(path: str | Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    target = Path(path)
    if target.is_symlink():
        raise ValueError("Refuse a linked structure bundle")
    packet = strict_json(decode_text(read_bytes(target, limit=_MAX_BYTES)))
    verify_structure_bundle(packet, expected_sha256=expected_sha256)
    return packet


def relocate_structure_bundle(
    source: str | Path, destination: str | Path, *, expected_sha256: str | None = None
) -> dict[str, Any]:
    """Copy one pinned bundle to a new path and preserve its semantic digest."""

    source_path, destination_path = Path(source), Path(destination)
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("Choose a distinct destination for relocation")
    packet = read_structure_bundle(source_path, expected_sha256=expected_sha256)
    write_structure_bundle(destination_path, packet, expected_sha256=packet["sha256"])
    return packet


def dispatch(name: str, args: Mapping[str, Any]):
    if name == "package_structure_bundle":
        return package_structure_bundle(**args)
    if name == "verify_structure_bundle":
        return verify_structure_bundle(**args)
    if name == "replay_structure_bundle":
        return replay_structure_bundle(**args)
    if name == "relocate_structure_bundle":
        return relocate_structure_bundle(**args)
    raise ValueError(f"Unknown structure bundle operation {name}")
