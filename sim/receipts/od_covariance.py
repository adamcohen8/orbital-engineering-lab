"""Executable YAML adapters for OD covariance studies.

The receipt layer owns only input binding and serialization. Numerical work is
delegated to the existing OEL owners:

* :mod:`sim.estimation.covariance_diagnostics` for read-only diagnostics;
* :mod:`sim.estimation.covariance_calibration` for disjoint process-profile
  learning and application;
* :mod:`sim.estimation.process_noise_calibration` for physically named noise
  components and Van Loan discretization; and
* :mod:`sim.estimation.orbit_od_covariance` plus
  :class:`sim.estimation.od_dynamics.EarthONP` for covariance propagation.

The public adapter accepts the ``analysis.orbit_determination`` mapping after
its ``method`` field has been removed.  Source paths are already resolved by
the YAML owner; this module verifies their bytes before reading them.  No
callbacks, imports, scenario execution, or ambient randomness are accepted in
the receipt contract.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sim.estimation.covariance import validate_covariance

SCHEMA = "oel.od_covariance_receipt.v1"
METHODS = ("diagnostics", "process_noise_learn", "process_noise_apply", "propagate")

_METHOD_ALIASES = {
    "diagnose": "diagnostics",
    "covariance_diagnostics": "diagnostics",
    "process_noise_calibration": "process_noise_learn",
    "process_noise_calibration_learn": "process_noise_learn",
    "calibrate_process_noise": "process_noise_learn",
    "process_noise_calibration_apply": "process_noise_apply",
    "apply_process_noise": "process_noise_apply",
    "covariance_propagation": "propagate",
    "propagate_joint_covariance": "propagate",
}
_STATE_NAMES = ("x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s")
_MISSING = object()


def _json(value: Any) -> Any:
    """Convert an owner result to strict JSON-compatible values."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, Mapping):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("OD covariance evidence cannot contain nonfinite values")
    return value


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(_json(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _canonical_method(method: str) -> str:
    if not isinstance(method, str) or not method.strip():
        raise ValueError("orbit_determination.method must be a non-empty string")
    candidate = method.strip().lower().replace("-", "_")
    candidate = _METHOD_ALIASES.get(candidate, candidate)
    if candidate not in METHODS:
        raise ValueError(f"unsupported orbit-determination covariance method {method!r}; choose from {METHODS}")
    return candidate


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _source_manifest(sources: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    if not isinstance(sources, Mapping):
        raise ValueError("sources must be a mapping of logical IDs to resolved Path objects")
    manifest: dict[str, dict[str, Any]] = {}
    for raw_name, raw_path in sources.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("source IDs must be non-empty strings")
        if not isinstance(raw_path, Path):
            raise ValueError(f"source {raw_name!r} must be a resolved pathlib.Path")
        path = raw_path.expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"source {raw_name!r} is not an available file: {path}")
        content = path.read_bytes()
        manifest[raw_name] = {"path": str(path), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    return manifest


def _read_source(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"source is not valid UTF-8 JSON: {path}") from exc
    if suffix == ".npz":
        try:
            with np.load(path, allow_pickle=False) as archive:
                return {str(name): archive[name].tolist() for name in archive.files}
        except (OSError, ValueError) as exc:
            raise ValueError(f"source is not a supported numeric NPZ packet: {path}") from exc
    raise ValueError(f"unsupported OD covariance source format {path.suffix!r}; use .json or .npz")


def _source(sources: Mapping[str, Path], settings: Mapping[str, Any], names: Sequence[str]) -> tuple[str, Path]:
    requested = settings.get("source")
    if requested is None:
        # Method-specific source aliases are authoring selectors, not merely
        # descriptive metadata.  Do not let a misspelled selector fall
        # through to the single-source convenience fallback.
        for name in names:
            if name in settings:
                requested = settings[name]
                break
    if requested is not None:
        if not isinstance(requested, str) or requested not in sources:
            raise ValueError(f"settings.source must identify one of the supplied sources: {sorted(sources)}")
        return requested, sources[requested]
    matches = [name for name in names if name in sources]
    if len(matches) == 1:
        return matches[0], sources[matches[0]]
    if len(sources) == 1:
        name = next(iter(sources))
        return name, sources[name]
    raise ValueError(f"supply settings.source; expected one of {tuple(names)} in sources")


def _require_finite_array(value: Any, shape: tuple[int, ...] | None, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array


def _cross_terms(value: Any) -> dict[tuple[str, str], float]:
    if value is None:
        return {}
    raw = _mapping(value, "model.cross_terms")
    output = {}
    for key, item in raw.items():
        if isinstance(key, str) and "|" in key:
            parts = tuple(part.strip() for part in key.split("|"))
        elif isinstance(key, str) and "," in key:
            parts = tuple(part.strip() for part in key.split(","))
        elif isinstance(key, (tuple, list)):
            parts = tuple(str(part).strip() for part in key)
        else:
            raise ValueError("model.cross_terms keys must be 'left|right' pairs")
        if len(parts) != 2 or not all(parts):
            raise ValueError("model.cross_terms keys must contain two state names")
        output[(parts[0], parts[1])] = float(item)
    return output


def _noise_model(settings: Mapping[str, Any], payload: Mapping[str, Any] | None = None):
    from sim.estimation.process_noise_calibration import PhysicalNoiseComponent, ProcessNoiseModel

    raw = settings.get("model", _MISSING)
    if raw is _MISSING and payload is not None:
        raw = payload.get("model", _MISSING)
    if raw is _MISSING:
        raise ValueError("process-noise learning requires settings.model")
    model = _mapping(raw, "model")
    state_names = tuple(str(value) for value in model.get("state_names", ()))
    components_raw = model.get("components")
    if not state_names or not isinstance(components_raw, Sequence) or isinstance(components_raw, (str, bytes)):
        raise ValueError("model requires state_names and a non-empty components list")
    components = []
    for index, item in enumerate(components_raw):
        component = _mapping(item, f"model.components[{index}]")
        required = {"name", "kind", "injection_state_names", "spectral_density"}
        missing = required - set(component)
        if missing:
            raise ValueError(f"model component {index} is missing {sorted(missing)}")
        components.append(PhysicalNoiseComponent(**component))
    return ProcessNoiseModel(
        state_names=state_names,
        components=tuple(components),
        cross_terms=_cross_terms(model.get("cross_terms")),
        provenance=str(model.get("provenance", "receipt-bound process-noise model")),
        unsupported_cases=tuple(str(value) for value in model.get("unsupported_cases", ())),
    )


def _cross_covariance_mapping(value: Any) -> dict[tuple[str, str], Any]:
    if value is None:
        return {}
    raw = _mapping(value, "cross_covariances")
    output = {}
    for key, item in raw.items():
        if "|" not in key:
            raise ValueError("cross_covariances keys must be 'left|right' pairs")
        left, right = (part.strip() for part in key.split("|", 1))
        if not left or not right or left == right:
            raise ValueError("cross_covariances keys must contain two distinct names")
        output[(left, right)] = item
    return output


def _calibration_arcs(payload: Mapping[str, Any], key: str):
    from sim.estimation.process_noise_calibration import CalibrationArc

    raw_arcs = payload.get(key)
    if not isinstance(raw_arcs, Sequence) or isinstance(raw_arcs, (str, bytes)) or not raw_arcs:
        raise ValueError(f"source must contain a non-empty {key} list")
    arcs = []
    for index, item in enumerate(raw_arcs):
        row = _mapping(item, f"{key}[{index}]")
        required = {"arc_id", "epochs_s", "residuals", "baseline_covariances", "component_covariances"}
        missing = required - set(row)
        if missing:
            raise ValueError(f"{key}[{index}] is missing {sorted(missing)}")
        arcs.append(
            CalibrationArc(
                arc_id=row["arc_id"],
                epochs_s=row["epochs_s"],
                residuals=row["residuals"],
                baseline_covariances=row["baseline_covariances"],
                component_covariances=row["component_covariances"],
                cross_covariances=_cross_covariance_mapping(row.get("cross_covariances")),
            )
        )
    return tuple(arcs)


def _envelope(settings: Mapping[str, Any], payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
    value = settings.get("envelope", _MISSING)
    if value is _MISSING and payload is not None:
        value = payload.get("envelope", _MISSING)
    if value is _MISSING:
        raise ValueError("process-noise calibration requires an explicit envelope")
    result = _mapping(value, "envelope")
    if not result:
        raise ValueError("process-noise calibration envelope cannot be empty")
    return result


def _trial_ids(settings: Mapping[str, Any], payload: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    value = settings.get("trial_ids", _MISSING)
    if value is _MISSING and payload is not None:
        value = payload.get("trial_ids", _MISSING)
    if value is _MISSING or not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("process-noise application requires explicit disjoint trial_ids")
    ids = tuple(str(item) for item in value)
    if not ids or any(not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("trial_ids must be distinct non-empty strings")
    return ids


def _sequential_profile_source(payload: Mapping[str, Any]):
    from sim.estimation.sequential_od import SequentialProcessNoise

    rows = payload.get("candidate_evaluations", payload.get("evaluations"))
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise ValueError("sequential process-noise learning requires candidate_evaluations")
    candidates = []
    evaluated: dict[str, tuple[Any, Any]] = {}
    for index, item in enumerate(rows):
        row = _mapping(item, f"candidate_evaluations[{index}]")
        policy = _mapping(row.get("policy"), f"candidate_evaluations[{index}].policy")
        normalized = SequentialProcessNoise(**policy)
        policy_dict = {"model": normalized.model, "spectral_density": list(normalized.spectral_density)}
        key = _digest(policy_dict)
        if key in evaluated:
            raise ValueError("candidate process-noise policies must be unique")
        errors = np.asarray(row.get("errors"), dtype=float)
        covariances = np.asarray(row.get("covariances"), dtype=float)
        if errors.ndim != 2 or covariances.shape != (len(errors), errors.shape[1], errors.shape[1]):
            raise ValueError("candidate errors/covariances must describe one finite covariance per arc")
        if not np.all(np.isfinite(errors)) or not np.all(np.isfinite(covariances)):
            raise ValueError("candidate errors/covariances must be finite")
        for covariance in covariances:
            validate_covariance(covariance, errors.shape[1], name="candidate covariance")
        candidates.append(policy_dict)
        evaluated[key] = (errors, covariances)
    return candidates, evaluated


def _profile_digest(profile: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in profile.items() if key != "sha256"}
    return _digest(payload)


def _profile_ids(profile: Mapping[str, Any], key: str) -> tuple[str, ...]:
    """Return the independent units recorded by a calibration profile.

    Native physical profiles retain arc scores under ``training`` and
    ``confirmation`` rather than duplicating a second ID list.  The receipt
    adds explicit lists for newly learned profiles, but application must also
    accept an owner-produced frozen artifact.  In both forms the IDs are
    checked here so a profile cannot be applied without an auditable split.
    """

    value = profile.get(key)
    if value is None:
        summary = profile.get(key.removesuffix("_ids"))
        if isinstance(summary, Mapping):
            scores = summary.get("arc_scores")
            if isinstance(scores, Mapping):
                value = list(scores)
    if value is None or not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"process-noise profile requires {key}")
    ids = tuple(str(item) for item in value)
    if not ids or any(not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"process-noise profile {key} must contain distinct non-empty IDs")
    return ids


def _process_covariance_input(config: Mapping[str, Any], sources: Mapping[str, Path]) -> Any:
    """Resolve optional additive process covariance without inventing one."""

    process = config.get("process_noise_covariances")
    source_name = config.get("process_covariances_source", config.get("process_noise_source"))
    if process is not None and source_name is not None:
        raise ValueError("specify inline process_noise_covariances or one process covariance source, not both")
    if source_name is not None:
        if not isinstance(source_name, str) or source_name not in sources:
            raise ValueError(f"process covariance source must identify one of {sorted(sources)}")
        loaded = _read_source(sources[source_name])
        if isinstance(loaded, Mapping):
            process = loaded.get("process_noise_covariances", loaded.get("covariances", _MISSING))
            if process is _MISSING:
                raise ValueError("process covariance source must contain process_noise_covariances or covariances")
        else:
            process = loaded
    elif process is None and "process_covariances" in sources:
        loaded = _read_source(sources["process_covariances"])
        if isinstance(loaded, Mapping):
            process = loaded.get("process_noise_covariances", loaded.get("covariances", _MISSING))
            if process is _MISSING:
                raise ValueError("process_covariances source must contain process_noise_covariances or covariances")
        else:
            process = loaded
    return process


def _validate_diagnostics(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> None:
    _, path = _source(sources, settings, ("packet", "od_packet", "diagnostics"))
    payload = _read_source(path)
    if isinstance(payload, Mapping) and isinstance(payload.get("packet"), Mapping):
        payload = payload["packet"]
    if not isinstance(payload, Mapping):
        raise ValueError("diagnostics source must contain an OD covariance packet object")
    if payload.get("schema") != "oel.od_covariance.v1":
        raise ValueError("diagnostics source must use oel.od_covariance.v1")


def _validate_learn(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> None:
    _, path = _source(sources, settings, ("calibration", "training", "development", "arcs"))
    payload = _read_source(path)
    if not isinstance(payload, Mapping):
        raise ValueError("process-noise source must contain an object")
    _envelope(settings, payload)
    if "candidate_evaluations" in payload or "evaluations" in payload:
        candidates, _ = _sequential_profile_source(payload)
        if len(candidates) < 1:
            raise ValueError("at least one process-noise candidate is required")
        development_ids = payload.get("development_ids")
        if not isinstance(development_ids, Sequence) or isinstance(development_ids, (str, bytes)):
            raise ValueError("sequential process-noise source requires development_ids")
        if len(set(map(str, development_ids))) != len(development_ids):
            raise ValueError("development_ids must be distinct")
        return
    _noise_model(settings, payload)
    _calibration_arcs(payload, "training_arcs")
    _calibration_arcs(payload, "confirmation_arcs")


def _validate_apply(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> None:
    _, path = _source(sources, settings, ("profile", "calibration_profile", "process_noise"))
    payload = _read_source(path)
    if not isinstance(payload, Mapping):
        raise ValueError("process-noise profile source must contain an object")
    profile = payload.get("profile", payload)
    if not isinstance(profile, Mapping):
        raise ValueError("process-noise profile must be an object")
    envelope_payload = dict(payload)
    if "envelope" not in envelope_payload and "envelope" in profile:
        envelope_payload["envelope"] = profile["envelope"]
    _envelope(settings, envelope_payload)
    _trial_ids(settings, payload)
    if "process_noise" in profile:
        from sim.estimation.sequential_od import SequentialProcessNoise

        SequentialProcessNoise(**_mapping(profile["process_noise"], "profile.process_noise"))
        _profile_ids(profile, "development_ids")
    elif "model" in profile and "scales" in profile:
        _noise_model(profile)
        _profile_ids(profile, "training_ids")
        _profile_ids(profile, "confirmation_ids")
    else:
        raise ValueError("unrecognized process-noise profile; expected process_noise or model/scales")


def _propagation_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    nested = settings.get("propagation")
    if nested is not None:
        merged = {key: value for key, value in settings.items() if key != "propagation"}
        merged.update(_mapping(nested, "propagation"))
        return merged
    return dict(settings)


def _validate_propagation(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> None:
    config = _propagation_settings(settings)
    engine = str(config.get("engine", config.get("propagator", "earth_onp"))).strip().lower().replace("-", "_")
    if engine not in {"earth_onp", "onp", "earth"}:
        raise ValueError("propagate supports the maintained EarthONP owner (engine='earth_onp')")
    if not isinstance(config.get("epoch_utc"), str) or not config["epoch_utc"].strip():
        raise ValueError("propagate requires an explicit epoch_utc")
    state = config.get("parameter_values", config.get("initial_state"))
    if state is None:
        raise ValueError("propagate requires parameter_values or initial_state")
    _require_finite_array(state, (6,), "propagate parameter_values")
    if "times_s" not in config:
        raise ValueError("propagate requires times_s")
    times = _require_finite_array(config["times_s"], None, "propagate times_s").reshape(-1)
    if not len(times) or np.any(times < 0.0) or np.any(np.diff(times) < 0.0):
        raise ValueError("propagate times_s must be ordered and nonnegative")
    names = config.get("parameter_names", list(_STATE_NAMES))
    if tuple(names) != _STATE_NAMES:
        raise ValueError("propagate currently estimates the six Cartesian initial-state coordinates")
    covariance = _require_finite_array(config.get("parameter_covariance"), (6, 6), "parameter_covariance")
    validate_covariance(covariance, 6, name="parameter_covariance")
    steps = _require_finite_array(config.get("parameter_steps", [1e-3] * 3 + [1e-6] * 3), (6,), "parameter_steps")
    if np.any(steps <= 0.0):
        raise ValueError("parameter_steps must be positive")
    duration = config.get("duration_s", max(float(times[-1]), 1.0))
    duration_array = _require_finite_array([duration], (1,), "duration_s")
    if duration_array[0] <= 0.0 or duration_array[0] < times[-1]:
        raise ValueError("duration_s must be positive and cover the requested times_s")
    step = config.get("step_s", 10.0)
    step_array = _require_finite_array([step], (1,), "step_s")
    if step_array[0] < 1.0e-6:
        raise ValueError("step_s must be at least 1e-6 s")
    mu = config.get("mu_km3_s2", 398600.4418)
    mu_array = _require_finite_array([mu], (1,), "mu_km3_s2")
    if mu_array[0] <= 0.0:
        raise ValueError("mu_km3_s2 must be positive")
    consider_names = tuple(str(value) for value in config.get("consider_names", ()))
    consider_values = config.get("consider_values", [1.0] if consider_names == ("mu_km3_s2",) else [])
    if len(consider_values) != len(consider_names):
        raise ValueError("consider_values must match consider_names")
    if consider_names and any(name != "mu_km3_s2" for name in consider_names):
        raise ValueError("propagate supports only mu_km3_s2 as a maintained EarthONP consider parameter")
    if consider_names:
        cc = _require_finite_array(
            config.get("consider_covariance"), (len(consider_names), len(consider_names)), "consider_covariance"
        )
        validate_covariance(cc, len(consider_names), name="consider_covariance")
        cs = _require_finite_array(config.get("consider_steps"), (len(consider_names),), "consider_steps")
        if np.any(cs <= 0.0):
            raise ValueError("consider_steps must be positive")
    elif config.get("consider_covariance") is not None or config.get("parameter_consider_cross_covariance") is not None:
        raise ValueError("consider covariance requires consider_names")
    if config.get("parameter_consider_cross_covariance") is not None:
        cross = _require_finite_array(
            config["parameter_consider_cross_covariance"],
            (6, len(consider_names)),
            "parameter_consider_cross_covariance",
        )
        del cross
    process = _process_covariance_input(config, sources)
    if process is not None:
        q = _require_finite_array(process, (len(times), 6, 6), "process_noise_covariances")
        for covariance in q:
            validate_covariance(covariance, 6, name="process covariance")


def validate(method: str, settings: dict, sources: dict[str, Path]) -> None:
    """Validate one receipt adapter without running a solver."""

    canonical = _canonical_method(method)
    config = _mapping(settings, "analysis.orbit_determination")
    if "method" in config:
        raise ValueError("receipt adapter settings must exclude analysis.orbit_determination.method")
    _source_manifest(sources)
    if canonical == "diagnostics":
        _validate_diagnostics(config, sources)
    elif canonical == "process_noise_learn":
        _validate_learn(config, sources)
    elif canonical == "process_noise_apply":
        _validate_apply(config, sources)
    elif canonical == "propagate":
        _validate_propagation(config, sources)
    else:  # pragma: no cover - METHODS and canonicalization are closed above.
        raise AssertionError(canonical)


def _base_result(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "method": method,
        "status": "completed",
        "settings": _json(settings),
        "sources": _source_manifest(sources),
        "settings_sha256": _digest(settings),
    }


def _run_diagnostics(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    from sim.estimation.covariance_diagnostics import diagnose

    name, path = _source(sources, settings, ("packet", "od_packet", "diagnostics"))
    payload = _read_source(path)
    if isinstance(payload, Mapping) and isinstance(payload.get("packet"), Mapping):
        payload = payload["packet"]
    report = diagnose(dict(payload))
    blocks = [
        {
            "basis": "measurement innovations",
            "ordering": row.get("sample_ids"),
            "matrix": row["joint_covariance"],
            "arc_id": row.get("arc_id"),
            "day": row.get("day"),
            "units": row.get("units"),
            "horizon_s": row.get("horizon_s"),
        }
        for row in payload.get("innovations", [])
        if isinstance(row, Mapping) and "joint_covariance" in row
    ]
    return {
        "owner": "sim.estimation.covariance_diagnostics.diagnose",
        "source_id": name,
        "evidence": report,
        "covariances": blocks,
    }


def _run_sequential_learn(settings: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    from sim.estimation.covariance_calibration import fit_process_noise_profile

    candidates, evaluated = _sequential_profile_source(payload)
    development_ids = tuple(str(value) for value in payload["development_ids"])
    envelope = _envelope(settings, payload)

    def evaluate(policy):
        normalized = {"model": policy.model, "spectral_density": list(policy.spectral_density)}
        errors, covariances = evaluated[_digest(normalized)]
        return errors, covariances

    profile = fit_process_noise_profile(evaluate, candidates, development_ids=development_ids, envelope=envelope)
    return {
        "owner": "sim.estimation.covariance_calibration.fit_process_noise_profile",
        "profile_kind": "sequential_process_noise",
        "profile": profile,
        "profile_sha256": _profile_digest(profile),
        "qualification_status": profile["qualification_status"],
    }


def _run_physical_learn(settings: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    from sim.estimation.process_noise_calibration import calibrate_process_noise, process_noise_profile_digest

    model = _noise_model(settings, payload)
    training = _calibration_arcs(payload, "training_arcs")
    confirmation = _calibration_arcs(payload, "confirmation_arcs")
    envelope = _envelope(settings, payload)
    result = calibrate_process_noise(
        model,
        training,
        confirmation,
        fit_components=settings.get("fit_components"),
        bounds=settings.get("bounds"),
        minimum_training_arcs=int(settings.get("minimum_training_arcs", 5)),
        minimum_confirmation_arcs=int(settings.get("minimum_confirmation_arcs", 2)),
        variable_joint_blocks=bool(settings.get("variable_joint_blocks", False)),
    )
    profile = result.to_dict()
    profile["envelope"] = envelope
    profile["training_ids"] = [arc.arc_id for arc in training]
    profile["confirmation_ids"] = [arc.arc_id for arc in confirmation]
    owner_digest = process_noise_profile_digest(result)
    return {
        "owner": "sim.estimation.process_noise_calibration.calibrate_process_noise",
        "profile_kind": "physical_process_noise",
        "profile": profile,
        "profile_sha256": _profile_digest(profile),
        "owner_profile_sha256": owner_digest,
        "confirmation_improved_over_nominal": bool(result.confirmation.get("improved_over_nominal", False)),
    }


def _run_learn(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    _, path = _source(sources, settings, ("calibration", "training", "development", "arcs"))
    payload = _read_source(path)
    if "candidate_evaluations" in payload or "evaluations" in payload:
        return _run_sequential_learn(settings, payload)
    return _run_physical_learn(settings, payload)


def _run_sequential_apply(
    settings: Mapping[str, Any], profile: Mapping[str, Any], payload: Mapping[str, Any]
) -> dict[str, Any]:
    from sim.estimation.covariance_calibration import process_noise_from_profile

    envelope_payload = dict(payload)
    if "envelope" not in envelope_payload and "envelope" in profile:
        envelope_payload["envelope"] = profile["envelope"]
    envelope = _envelope(settings, envelope_payload)
    trial_ids = _trial_ids(settings, payload)
    expected = settings.get("profile_sha256")
    if expected is not None and expected != _profile_digest(profile):
        raise ValueError("process-noise profile digest does not match settings.profile_sha256")
    policy = process_noise_from_profile(profile, trial_ids=trial_ids, envelope=envelope)
    return {
        "owner": "sim.estimation.covariance_calibration.process_noise_from_profile",
        "profile_kind": "sequential_process_noise",
        "profile_sha256": _profile_digest(profile),
        "trial_ids": list(trial_ids),
        "process_noise": {"model": policy.model, "spectral_density": list(policy.spectral_density)},
        "application_status": "applied_to_disjoint_trials",
    }


def _run_physical_apply(
    settings: Mapping[str, Any], profile: Mapping[str, Any], payload: Mapping[str, Any]
) -> dict[str, Any]:
    envelope_payload = dict(payload)
    if "envelope" not in envelope_payload and "envelope" in profile:
        envelope_payload["envelope"] = profile["envelope"]
    envelope = _envelope(settings, envelope_payload)
    if profile.get("envelope") != envelope:
        raise ValueError("physical process-noise profile envelope mismatch")
    expected = settings.get("profile_sha256")
    if expected is not None and expected != _profile_digest(profile):
        raise ValueError("process-noise profile digest does not match settings.profile_sha256")
    model = _noise_model(profile)
    scales = _mapping(profile.get("scales"), "profile.scales")
    trial_ids = _trial_ids(settings, payload)
    training = set(_profile_ids(profile, "training_ids"))
    confirmation = set(_profile_ids(profile, "confirmation_ids"))
    overlap = set(trial_ids) & (training | confirmation)
    if overlap:
        raise ValueError(f"physical process-noise application overlaps fitted arcs: {sorted(overlap)}")
    calibrated = model.with_scales({name: float(value) for name, value in scales.items()})
    result = {
        "owner": "sim.estimation.process_noise_calibration.ProcessNoiseModel.with_scales",
        "profile_kind": "physical_process_noise",
        "profile_sha256": _profile_digest(profile),
        "trial_ids": list(trial_ids),
        "model": calibrated.identity(),
        "application_status": "applied_to_disjoint_trials",
    }
    if "dt_s" in settings:
        dts = np.asarray(settings["dt_s"], dtype=float).reshape(-1)
        if dts.size == 0 or not np.all(np.isfinite(dts)) or np.any(dts < 0.0):
            raise ValueError("dt_s must contain finite nonnegative intervals")
        result["discrete_covariances"] = [calibrated.discrete_covariance(float(dt)).tolist() for dt in dts]
    return result


def _run_apply(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    _, path = _source(sources, settings, ("profile", "calibration_profile", "process_noise"))
    payload = _read_source(path)
    profile = payload.get("profile", payload)
    if "process_noise" in profile:
        return _run_sequential_apply(settings, profile, payload)
    return _run_physical_apply(settings, profile, payload)


def _run_propagate(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    from sim.estimation.od_dynamics import EarthONP
    from sim.estimation.orbit_od_covariance import propagate_joint_covariance

    config = _propagation_settings(settings)
    state = np.asarray(config.get("parameter_values", config.get("initial_state")), dtype=float)
    times = np.asarray(config["times_s"], dtype=float).reshape(-1)
    parameter_covariance = np.asarray(config["parameter_covariance"], dtype=float)
    parameter_steps = np.asarray(config.get("parameter_steps", [1e-3] * 3 + [1e-6] * 3), dtype=float)
    epoch = config["epoch_utc"]
    duration = max(float(config.get("duration_s", max(float(times[-1]), 1.0))), float(times[-1]))
    step_s = float(config.get("step_s", 10.0))
    base_mu = float(config.get("mu_km3_s2", 398600.4418))
    consider_names = tuple(str(value) for value in config.get("consider_names", ()))
    consider_values = np.asarray(config.get("consider_values", [base_mu] if consider_names else []), dtype=float)
    consider_steps = np.asarray(config.get("consider_steps", [1.0] * len(consider_names)), dtype=float)
    process = _process_covariance_input(config, sources)
    q = None if process is None else np.asarray(process, dtype=float)
    if q is not None and q.shape != (len(times), 6, 6):
        raise ValueError("process_noise_covariances must have shape (len(times_s), 6, 6)")

    def evaluate(values: np.ndarray, considers: np.ndarray) -> np.ndarray:
        mu = base_mu
        for name, value in zip(consider_names, considers, strict=True):
            if name != "mu_km3_s2":
                raise ValueError("unsupported EarthONP consider parameter")
            mu = float(value)
        dynamics = EarthONP(epoch, duration, step_s=step_s, mu_km3_s2=mu)
        return np.asarray([dynamics.propagate(values, 0.0, float(time)) for time in times])

    result = propagate_joint_covariance(
        evaluate,
        parameter_values=state,
        parameter_covariance=parameter_covariance,
        parameter_steps=parameter_steps,
        times_s=times,
        parameter_names=config.get("parameter_names", list(_STATE_NAMES)),
        consider_values=consider_values,
        consider_covariance=config.get("consider_covariance"),
        consider_steps=consider_steps,
        consider_names=consider_names,
        parameter_consider_cross_covariance=config.get("parameter_consider_cross_covariance"),
        process_noise_covariances=q,
    )
    return {
        "owner": "sim.estimation.orbit_od_covariance.propagate_joint_covariance",
        "engine": "sim.estimation.od_dynamics.EarthONP",
        "evidence": result,
    }


def run(method: str, settings: dict, sources: dict[str, Path], output_dir: Path) -> dict[str, Any]:
    """Run one validated OD covariance study and write its receipt."""

    canonical = _canonical_method(method)
    config = _mapping(settings, "analysis.orbit_determination")
    validate(canonical, config, sources)
    if not isinstance(output_dir, Path):
        raise ValueError("output_dir must be a pathlib.Path")
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result = _base_result(canonical, config, sources)
    if canonical == "diagnostics":
        result.update(_run_diagnostics(config, sources))
    elif canonical == "process_noise_learn":
        result.update(_run_learn(config, sources))
    elif canonical == "process_noise_apply":
        result.update(_run_apply(config, sources))
    elif canonical == "propagate":
        result.update(_run_propagate(config, sources))
    if canonical == "process_noise_learn":
        # The recipient applying this profile needs no training files or results.
        (output_dir / "frozen_profile.json").write_text(
            json.dumps(_json(result["profile"]), sort_keys=True, allow_nan=False), encoding="utf-8"
        )
    output_file = output_dir / "od_covariance_receipt.json"
    result["output_file"] = str(output_file)
    result["evidence_sha256"] = _digest(result)
    output_file.write_text(
        json.dumps(_json(result), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return _json(result)


__all__ = ["METHODS", "SCHEMA", "run", "validate"]
