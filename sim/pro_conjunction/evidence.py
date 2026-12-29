"""Atomic, content-bound evidence, source identity and authoritative replay."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from sim.numeric_backend import normalize_numeric_backend, orbit_binary_identity
from sim.pro_conjunction.contracts import digest
from sim.pro_features import FEATURE_SCALE_ANALYTICS, require_pro_feature
from sim.security.output_writes import staged_output
from sim.utils.io import read_regular_file_nofollow

MAX_BYTES = 32 * 1024 * 1024


def read_json(path):
    def unique(pairs):
        value = {}
        for key, child in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON field: {key}")
            value[key] = child
        return value

    return json.loads(
        read_regular_file_nofollow(Path(path), max_bytes=MAX_BYTES).decode(),
        object_pairs_hook=unique,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"nonfinite JSON: {x}")),
    )


def runtime_identity():
    root = Path(__file__).resolve().parents[2]
    files = [
        *sorted((root / "sim/pro_conjunction").glob("*.py")),
        *sorted((root / "sim/dynamics/orbit").glob("*.py")),
        root / "sim/estimation/augmented_dynamics.py",
        root / "sim/estimation/covariance.py",
        root / "sim/analysis/conjunction_geometry.py",
        root / "sim/analysis/conjunction_probability.py",
    ]
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
    }


def _execution_selectors(inputs, *, legacy_runtime=None):
    """Resolve selectors without treating a legacy Python receipt as Rust."""

    legacy = legacy_runtime or {}
    legacy_bundle = (
        "probability_numeric_backend" not in legacy
        and "orbit_binary" not in legacy
        and legacy.get("numeric_backend") in {"python", "rust"}
    )
    numeric_backend = inputs.get("numeric_backend")
    probability_numeric_backend = inputs.get("probability_numeric_backend")
    if numeric_backend is None and legacy_bundle and "numeric_backend" not in inputs:
        numeric_backend = legacy["numeric_backend"]
    if probability_numeric_backend is None and legacy_bundle and "probability_numeric_backend" not in inputs:
        probability_numeric_backend = numeric_backend
    return (
        normalize_numeric_backend(
            "rust" if numeric_backend is None else numeric_backend,
            field_name="numeric_backend",
            error_message="numeric_backend must be python or rust.",
        ),
        normalize_numeric_backend(
            "rust" if probability_numeric_backend is None else probability_numeric_backend,
            field_name="probability_numeric_backend",
            error_message="probability_numeric_backend must be python or rust.",
        ),
    )


def _execution_identity(inputs, *, legacy_runtime=None):
    """Return environment identity; selectors live in a separate manifest field."""

    numeric_backend, probability_numeric_backend = _execution_selectors(
        inputs, legacy_runtime=legacy_runtime
    )
    identity = runtime_identity()
    if "rust" in {numeric_backend, probability_numeric_backend}:
        identity["orbit_binary"] = orbit_binary_identity()
    return identity


def _selector_identity(inputs, *, legacy_runtime=None):
    """Record requested/omitted selectors independently from runtime identity."""

    numeric_backend, probability_numeric_backend = _execution_selectors(
        inputs, legacy_runtime=legacy_runtime
    )
    return {
        "numeric_backend": {
            "requested": inputs.get("numeric_backend") if "numeric_backend" in inputs else None,
            "omitted": "numeric_backend" not in inputs,
            "normalized": numeric_backend,
        },
        "probability_numeric_backend": {
            "requested": (
                inputs.get("probability_numeric_backend")
                if "probability_numeric_backend" in inputs
                else None
            ),
            "omitted": "probability_numeric_backend" not in inputs,
            "normalized": probability_numeric_backend,
        },
    }


def _observed_effective_paths(result):
    """Extract only backend declarations actually present in returned evidence.

    A selector is an input choice.  An observed path is a result-side
    declaration emitted by a numerical stage.  Missing declarations remain
    unknown rather than being inferred from the selector.
    """

    observed = []

    def walk(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else str(key)
                if key in {"numeric_backend", "probability_numeric_backend"} and isinstance(child, str):
                    selector = (
                        "probability_numeric_backend"
                        if key == "probability_numeric_backend" or "probability" in path
                        else "numeric_backend"
                    )
                    observed.append({"path": child_path, "selector": selector, "backend": child})
                walk(child, child_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")

    walk(result, "")
    return sorted(observed, key=lambda row: (row["path"], row["selector"], row["backend"]))


def _validate_observed_paths(selection, observed):
    """Reject a result whose emitted effective path contradicts selection."""

    expected = {
        key: value["normalized"]
        for key, value in selection.items()
        if isinstance(value, dict) and value.get("normalized") in {"python", "rust"}
    }
    for row in observed:
        if (
            not isinstance(row, dict)
            or row.get("selector") not in expected
            or row.get("backend") not in {"python", "rust"}
            or not isinstance(row.get("path"), str)
        ):
            raise ValueError("evidence observed effective path is invalid")
        if row["backend"] != expected[row["selector"]]:
            raise ValueError(
                "evidence observed effective path conflicts with selector "
                f"{row['selector']!r} at {row['path']!r}"
            )


def execute(operation, inputs):
    from sim.pro_conjunction.assessment import assess, sensitivity
    from sim.pro_conjunction.trades import optimize

    numeric_backend = inputs.get("numeric_backend", "rust")
    probability_numeric_backend = inputs.get("probability_numeric_backend", "rust")
    if operation == "assess":
        return assess(
            inputs["problem"],
            numeric_backend=numeric_backend,
            probability_numeric_backend=probability_numeric_backend,
        )
    if operation == "sensitivity":
        return sensitivity(
            inputs["problem"],
            inputs["scales"],
            inputs["execution_scales"],
            numeric_backend=numeric_backend,
            probability_numeric_backend=probability_numeric_backend,
        )
    if operation == "optimize":
        return optimize(
            inputs["problem"],
            inputs["trade"],
            numeric_backend=numeric_backend,
            probability_numeric_backend=probability_numeric_backend,
        )
    raise ValueError("unsupported evidence operation")


def render_report(result):
    lines = [
        "# Conjunction analysis evidence",
        "",
        f"Status: {result.get('status', 'completed')}",
        "",
        "Conditional engineering analysis. Input covariance realism is not empirically qualified.",
        "",
        "| Case | Secondary | TCA (s) | Miss (m) | 2D Pc | Nonlinear confidence interval |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]

    def assessment_rows(packet, prefix=""):
        for label in ("baseline", "candidate"):
            assessment = packet.get(label)
            if assessment is None:
                continue
            for row in assessment["encounters"]:
                ca, pc, mc = row["closest_approach"], row["probability_2d"], row["nonlinear_probability"]
                value = f"{pc['collision_probability']:.8g}" if pc else "withheld"
                interval = str(mc["confidence_interval"]) if mc else "not requested"
                secondary = row["secondary_id"].replace("|", "\\|").replace("\n", " ")
                lines.append(
                    f"| {prefix}{label} | {secondary} | {ca['time_s']:.8g} | {ca['miss_distance_km'] * 1000:.8g} | {value} | {interval} |"
                )

    if "baseline" in result:
        assessment_rows(result)
    for row in result.get("rows", []):
        assessment_rows(
            row["assessment"],
            f"cov={row['covariance_multiplier']}, execution={row['execution_covariance_multiplier']} ",
        )
    for i, row in enumerate(result.get("verification", [])):
        assessment_rows(row["assessment"], f"verification {i} ")
    lines += [
        "",
        "The retained JSON includes full propagated covariances, usage diagnostics, numerical and sampling",
        "uncertainty, constraints, failed attempts, and all declared secondary rescreens.",
        "",
        "No operational safety, calibrated collision-risk, global-optimum or maneuver-authorization claim.",
        "",
    ]
    return "\n".join(lines)


def write_bundle(destination, operation, inputs, result):
    require_pro_feature(FEATURE_SCALE_ANALYTICS)
    destination = Path(destination).absolute()
    payloads = {"inputs.json": inputs, "result.json": result}
    report = render_report(result)
    selection = _selector_identity(inputs)
    observed_paths = _observed_effective_paths(result)
    _validate_observed_paths(selection, observed_paths)
    manifest = {
        "schema_version": "oel.pro_conjunction_bundle.v1",
        "operation": operation,
        "runtime": _execution_identity(inputs),
        "selection": selection,
        "observed_paths": observed_paths,
        "artifacts": {name: digest(value) for name, value in payloads.items()},
    }
    manifest["artifacts"]["REPORT.md"] = hashlib.sha256(report.encode()).hexdigest()
    manifest["manifest_sha256"] = digest(manifest)
    ancestor = destination.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    with staged_output(destination, approved_roots=[ancestor]) as writer:
        for name, value in {**payloads, "manifest.json": manifest}.items():
            writer.staging.write_text(name, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        writer.staging.write_text("REPORT.md", report)
    return manifest


def inspect_bundle(directory):
    require_pro_feature(FEATURE_SCALE_ANALYTICS)
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    expected = manifest.pop("manifest_sha256")
    if manifest["schema_version"] != "oel.pro_conjunction_bundle.v1" or digest(manifest) != expected:
        raise ValueError("evidence manifest identity mismatch")
    if set(manifest["artifacts"]) != {"inputs.json", "result.json", "REPORT.md"}:
        raise ValueError("invalid evidence inventory")
    payloads = {name: read_json(directory / name) for name in ("inputs.json", "result.json")}
    if any(digest(value) != manifest["artifacts"][name] for name, value in payloads.items()):
        raise ValueError("evidence artifact identity mismatch")
    if ("selection" in manifest) != ("observed_paths" in manifest):
        raise ValueError("incomplete evidence selector/effective-path identity")
    if "selection" in manifest and "observed_paths" in manifest:
        expected_selection = _selector_identity(payloads["inputs.json"])
        if manifest["selection"] != expected_selection:
            raise ValueError("evidence selector identity mismatch")
        observed_paths = _observed_effective_paths(payloads["result.json"])
        if manifest["observed_paths"] != observed_paths:
            raise ValueError("evidence observed path identity mismatch")
        _validate_observed_paths(manifest["selection"], manifest["observed_paths"])
    report = read_regular_file_nofollow(directory / "REPORT.md", max_bytes=MAX_BYTES)
    if hashlib.sha256(report).hexdigest() != manifest["artifacts"]["REPORT.md"]:
        raise ValueError("evidence report identity mismatch")
    return {"status": "identity_verified", "manifest": {**manifest, "manifest_sha256": expected}, **payloads}


def replay_bundle(directory):
    verified = inspect_bundle(directory)
    runtime = verified["manifest"]["runtime"]
    inputs = dict(verified["inputs.json"])
    legacy_bundle = (
        "probability_numeric_backend" not in runtime
        and "orbit_binary" not in runtime
        and runtime.get("numeric_backend") in {"python", "rust"}
    )
    if legacy_bundle:
        # Before selector-bound evidence, the runtime's numeric_backend was
        # the only record and Python was the historical default. Carry that
        # choice forward so replay never silently changes an old result.
        inputs.setdefault("numeric_backend", runtime["numeric_backend"])
        inputs.setdefault("probability_numeric_backend", runtime["numeric_backend"])
    current_runtime = _execution_identity(inputs, legacy_runtime=runtime)
    if legacy_bundle:
        # The old runtime field overloaded environment identity with its
        # historical Python selector.  Compare only actual environment keys.
        if any(
            key != "numeric_backend" and current_runtime.get(key) != value
            for key, value in runtime.items()
        ):
            raise ValueError("source/dependency identity drift; use an explicitly new study")
    elif runtime != current_runtime:
        raise ValueError("source/dependency identity drift; use an explicitly new study")
    if "selection" in verified["manifest"] and "observed_paths" in verified["manifest"]:
        _validate_observed_paths(
            verified["manifest"]["selection"], verified["manifest"]["observed_paths"]
        )
    result = execute(verified["manifest"]["operation"], inputs)
    if "selection" in verified["manifest"] and "observed_paths" in verified["manifest"]:
        actual_observed = _observed_effective_paths(result)
        if actual_observed != verified["manifest"]["observed_paths"]:
            raise ValueError("authoritative replay observed path mismatch")
    if digest(result) != digest(verified["result.json"]):
        raise ValueError("authoritative replay mismatch")
    return {"status": "authoritative_replay_verified", "result_sha256": digest(result)}
