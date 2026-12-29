"""Precision ONP GNSS estimation and forecast helpers.

This module is the supported boundary for applying a calibrated GNSS receiver
process-noise profile to the native :class:`AugmentedONPDynamics` owner.  The
GNSS measurement equations and the sequential estimator remain in
``sim.estimation.gnss_od``.  This layer adds provenance, an immutable profile
contract, and a forward forecast that uses the same ONP covariance transport
as the receiver fit.

The profile is deliberately explicit.  It does not infer a process density
from the observations being scored, and it never mutates the caller's force
model.  Empirical profiles must be fitted on an earlier, disjoint campaign.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sim.estimation.augmented_dynamics import AugmentedONPDynamics
from sim.estimation.gnss_od import ReceiverDynamics, recover

SCHEMA = "oel.precision_gnss.v1"
_PROCESS_UNITS = "km^2/s^3"


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("GNSS precision profiles cannot contain non-finite values")
    return value


def _digest(value: Any) -> str:
    encoded = json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _vector(value: Any, name: str) -> tuple[float, float, float]:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain three finite nonnegative values") from exc
    if array.shape != (3,) or not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError(f"{name} must contain three finite nonnegative values")
    return tuple(float(item) for item in array)


def _clock_noise(value: Any) -> tuple[float, float]:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("clock_noise must contain two finite nonnegative values") from exc
    if array.shape != (2,) or not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError("clock_noise must contain two finite nonnegative values")
    return tuple(float(item) for item in array)


@dataclass(frozen=True)
class GNSSProcessNoiseProfile:
    """A frozen, source-bound acceleration process-noise profile.

    ``spectral_density_km2_s3`` is expressed in the ECI acceleration channels
    owned by ``AugmentedONPDynamics``.  A profile trained in RTN coordinates
    must be transformed by the calibration owner before it is admitted here.
    The current receiver owner accepts a fixed ECI diagonal density.
    """

    spectral_density_km2_s3: tuple[float, float, float]
    name: str = "gnss-process-noise"
    frame: str = "ECI"
    units: str = _PROCESS_UNITS
    source: str = "declared"
    method: str = "frozen_disjoint_calibration"
    training_count: int = 0
    training_digest: str | None = None
    covariance_status: str = "conditional"
    schema: str = SCHEMA

    def __post_init__(self) -> None:
        values = _vector(self.spectral_density_km2_s3, "spectral_density_km2_s3")
        name = str(self.name).strip()
        frame = str(self.frame).strip().upper()
        units = str(self.units).strip().replace("²", "^2").replace("³", "^3")
        if units == "km2/s3":
            units = _PROCESS_UNITS
        source = str(self.source).strip()
        method = str(self.method).strip()
        status = str(self.covariance_status).strip()
        if self.schema != SCHEMA:
            raise ValueError(f"schema must be {SCHEMA!r}")
        if not name or frame != "ECI" or units != _PROCESS_UNITS or not source or not method:
            raise ValueError("GNSS process profile requires a named ECI km^2/s^3 calibration")
        if isinstance(self.training_count, bool) or not isinstance(self.training_count, int) or self.training_count < 0:
            raise ValueError("training_count must be a nonnegative integer")
        if self.training_digest is not None:
            digest = str(self.training_digest)
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("training_digest must be a lowercase SHA-256 digest")
            object.__setattr__(self, "training_digest", digest)
        if status not in {"conditional", "formal", "empirically_qualified"}:
            raise ValueError("covariance_status must be conditional, formal or empirically_qualified")
        object.__setattr__(self, "spectral_density_km2_s3", values)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "covariance_status", status)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> GNSSProcessNoiseProfile:
        if not isinstance(value, Mapping):
            raise ValueError("GNSS process profile must be a mapping")
        raw = dict(value)
        if "schema" not in raw and raw.get("schema_version"):
            raw["schema"] = raw.pop("schema_version")
        allowed = {
            "schema",
            "spectral_density_km2_s3",
            "name",
            "frame",
            "units",
            "source",
            "method",
            "training_count",
            "training_digest",
            "covariance_status",
            "sha256",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"unknown GNSS process profile fields: {unknown}")
        supplied = raw.pop("sha256", None)
        profile = cls(**raw)
        if supplied is not None and str(supplied) != profile.digest:
            raise ValueError("GNSS process profile digest mismatch")
        return profile

    @classmethod
    def from_swarm_calibration(
        cls,
        value: Mapping[str, Any],
        *,
        model: str = "pooled_joint",
        axis_policy: str = "isotropic",
        source: str = "swarm-v1.6-calibration",
    ) -> GNSSProcessNoiseProfile:
        """Convert the frozen Swarm calibration receipt to the production profile.

        The validation calibration stores white densities in units of
        ``1e-12 km^2/s^3`` after the posterior multiplier.  The default policy
        preserves the v1.6 receiver refit, which uses the mean of the three
        RTN white terms as a fixed ECI density.  The axis-preserving option is
        available for a caller that has already supplied an ECI-aligned
        profile and declares that convention explicitly.
        """
        if not isinstance(value, Mapping) or not isinstance(value.get("models"), Mapping):
            raise ValueError("Swarm calibration must contain models")
        models = value["models"]
        if model not in models or not isinstance(models[model], Mapping):
            raise ValueError(f"Swarm calibration has no {model!r} model")
        weights = np.asarray(models[model].get("weights"), dtype=float)
        if weights.shape != (5,) or not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("Swarm calibration white terms are invalid")
        white = weights[1:4] * 1.0e-12
        if axis_policy == "isotropic":
            values_eci = np.repeat(float(np.mean(white)), 3)
        elif axis_policy == "eci":
            values_eci = white
        else:
            raise ValueError("axis_policy must be isotropic or eci")
        if not np.any(values_eci > 0.0):
            raise ValueError("Swarm calibration white terms must contain positive noise")
        training = dict(value)
        supplied_digest = training.pop("sha256", None)
        if supplied_digest is not None and str(supplied_digest) != _digest(training):
            raise ValueError("Swarm calibration digest mismatch")
        count = int(value.get("development_count", value.get("n", 0)))
        if count < 1:
            raise ValueError("Swarm calibration must report a positive development_count")
        return cls(
            spectral_density_km2_s3=tuple(values_eci),
            name=f"{model}-{axis_policy}",
            source=source,
            method="swarm_white_terms_trace_matched"
            if axis_policy == "isotropic"
            else "swarm_white_terms_axis_preserving",
            training_count=count,
            training_digest=_digest(training),
            covariance_status="conditional",
        )

    @classmethod
    def from_json(cls, path: str | Path) -> GNSSProcessNoiseProfile:
        try:
            value = json.loads(
                Path(path).read_text(encoding="utf-8"),
                parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"could not read GNSS process profile: {exc}") from exc
        return cls.from_mapping(value)

    @property
    def digest(self) -> str:
        return _digest(self.to_mapping())

    def to_mapping(self, *, include_digest: bool = False) -> dict[str, Any]:
        result = {
            "schema": self.schema,
            "name": self.name,
            "frame": self.frame,
            "units": self.units,
            "spectral_density_km2_s3": list(self.spectral_density_km2_s3),
            "source": self.source,
            "method": self.method,
            "training_count": self.training_count,
            "training_digest": self.training_digest,
            "covariance_status": self.covariance_status,
        }
        if include_digest:
            result["sha256"] = self.digest
        return result

    def scaled(self, multiplier: float) -> GNSSProcessNoiseProfile:
        if isinstance(multiplier, (bool, np.bool_)) or not np.isfinite(multiplier) or multiplier < 0.0:
            raise ValueError("process profile multiplier must be finite and nonnegative")
        return replace(self, spectral_density_km2_s3=tuple(float(x * multiplier) for x in self.spectral_density_km2_s3))


@dataclass(frozen=True)
class PrecisionGNSSConfig:
    """Estimator settings shared by production GNSS refits and forecasts."""

    profile: GNSSProcessNoiseProfile | None = None
    acquisition_count: int = 6
    clock_noise: tuple[float, float] = (0.1, 0.0001)
    mode: str = "code"
    systems: tuple[str, ...] = ("G",)
    gate_probability: float = 0.999
    max_gap_s: float = 15.0
    slip_m: float = 1.0
    clock_jump_m: float = 1.0e5
    object_id: str = "receiver"
    signal_quality_model: Any = None

    def __post_init__(self) -> None:
        if self.profile is not None and not isinstance(self.profile, GNSSProcessNoiseProfile):
            raise ValueError("profile must be a GNSSProcessNoiseProfile")
        if (
            isinstance(self.acquisition_count, bool)
            or not isinstance(self.acquisition_count, int)
            or self.acquisition_count < 3
        ):
            raise ValueError("acquisition_count must be an integer of at least three epochs")
        clock = _clock_noise(self.clock_noise)
        mode = str(self.mode).strip().lower()
        systems = tuple(str(x).strip().upper() for x in self.systems)
        if mode not in {"code", "phase", "positions"}:
            raise ValueError("GNSS mode must be code, phase or positions")
        if systems not in (("G",), ("E",), ("G", "E")):
            raise ValueError("GNSS systems must be G, E or G and E")
        for name in ("gate_probability",):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be between zero and one")
        for name in ("max_gap_s", "slip_m", "clock_jump_m"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not str(self.object_id).strip():
            raise ValueError("object_id must be non-empty")
        object.__setattr__(self, "clock_noise", clock)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "systems", systems)

    def to_mapping(self) -> dict[str, Any]:
        quality = self.signal_quality_model
        if hasattr(quality, "to_mapping"):
            quality = quality.to_mapping()
        elif isinstance(quality, Mapping):
            quality = dict(quality)
        return {
            "profile": None if self.profile is None else self.profile.to_mapping(include_digest=True),
            "acquisition_count": self.acquisition_count,
            "clock_noise": list(self.clock_noise),
            "mode": self.mode,
            "systems": list(self.systems),
            "gate_probability": self.gate_probability,
            "max_gap_s": self.max_gap_s,
            "slip_m": self.slip_m,
            "clock_jump_m": self.clock_jump_m,
            "object_id": self.object_id,
            "signal_quality_model": quality,
        }


def _require_onp(orbit: Any) -> AugmentedONPDynamics:
    if not isinstance(orbit, AugmentedONPDynamics):
        raise TypeError("precision GNSS requires an AugmentedONPDynamics ONP owner")
    return orbit


def apply_process_noise(orbit: Any, profile: GNSSProcessNoiseProfile | None) -> Any:
    """Return an ONP orbit copy with the declared acceleration density applied."""
    _require_onp(orbit)
    if profile is None:
        return orbit
    updated = copy.copy(orbit)
    updated.spectral_density = np.asarray(profile.spectral_density_km2_s3, dtype=float).copy()
    model_identity = copy.deepcopy(getattr(orbit, "model_identity", {}))
    model_identity["gnss_process_noise_profile"] = profile.to_mapping(include_digest=True)
    updated.model_identity = model_identity
    return updated


def _force_inputs_digest(orbit: AugmentedONPDynamics) -> str:
    """Bind the live ONP inputs in addition to the caller's model description."""
    from sim.estimation.sequential_od import _checkpoint_dynamics_digest

    prop = orbit.propagator
    if "asset_sha256" in orbit.model_identity and "forces" in orbit.model_identity:
        # The precision Earth owner already binds its environment by content.
        # Keep local asset paths out of the portable receipt identity.
        return _digest({
            "model": prop.model,
            "integrator": prop.integrator,
            "context": asdict(orbit.context),
            "forces": [getattr(f, "__name__", type(f).__name__) for f in prop.plugins],
        })
    return _checkpoint_dynamics_digest(prop, orbit.context, orbit.environment)


def recover_precision_gnss(
    epochs: Sequence[Mapping[str, Any]],
    product: Any,
    orbit: Any,
    rotation_at: Any,
    *,
    fit_count: int,
    config: PrecisionGNSSConfig | None = None,
    profile: GNSSProcessNoiseProfile | None = None,
    prior_eci: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Fit and forecast GNSS with native ONP process covariance.

    The holdout rows are passed only to the forecast stage owned by
    ``gnss_od.recover``.  The returned packet records the force identity,
    calibrated profile digest and estimator settings so a later replay can
    reject configuration drift.
    """
    if config is None:
        config = PrecisionGNSSConfig(profile=profile)
    elif profile is not None:
        if config.profile is not None and config.profile != profile:
            raise ValueError("profile disagrees with PrecisionGNSSConfig")
        if config.profile is None:
            config = replace(config, profile=profile)
    selected = config.profile if config.profile is not None else profile
    precision_orbit = apply_process_noise(orbit, selected)
    result = recover(
        epochs,
        product,
        precision_orbit,
        rotation_at,
        fit_count=fit_count,
        acquisition_count=config.acquisition_count,
        mode=config.mode,
        systems=config.systems,
        prior_eci=prior_eci,
        clock_noise=config.clock_noise,
        gate_probability=config.gate_probability,
        object_id=config.object_id,
        max_gap_s=config.max_gap_s,
        slip_m=config.slip_m,
        clock_jump_m=config.clock_jump_m,
        signal_quality_model=config.signal_quality_model,
    )
    # The generic sequential report stringifies callable instances. Precision
    # Earth plugins can contain absolute EOP and tide-file paths in repr().
    # Their full physical settings and content hashes live in force_model.
    identity = copy.deepcopy(precision_orbit.identity())
    model = identity.get("model", {})
    if "asset_sha256" in model and "forces" in model:
        result["dynamics"]["plugins"] = list(model["forces"])
    result["precision_gnss"] = {
        "schema": SCHEMA,
        "profile": None if selected is None else selected.to_mapping(include_digest=True),
        "profile_sha256": None if selected is None else selected.digest,
        "config": config.to_mapping(),
        "native_onp": True,
        "force_model": identity,
        "force_inputs_sha256": _force_inputs_digest(precision_orbit),
        "holdout_isolation": True,
        "covariance_status": selected.covariance_status if selected is not None else "formal_unscaled",
    }
    return result


def forecast_precision_gnss(
    result: Mapping[str, Any],
    orbit: Any,
    times_s: Sequence[float],
    *,
    profile: GNSSProcessNoiseProfile | None = None,
    state_source: str = "filtered",
) -> dict[str, Any]:
    """Propagate a completed GNSS solution to future epochs with native ONP Q.

    The process_noise_applied flag records a nonzero orbital process covariance
    contribution on any step. Receiver clock noise is separate. The profile
    and profile_sha256 fields identify an optional acceleration-density override.
    """
    if not isinstance(result, Mapping) or result.get("precision_gnss", {}).get("schema") != SCHEMA:
        raise ValueError("forecast requires a precision GNSS result")
    metadata = result["precision_gnss"]
    embedded = metadata.get("profile")
    selected = profile
    if selected is None and embedded is not None:
        selected = GNSSProcessNoiseProfile.from_mapping(embedded)
    if selected is not None and metadata.get("profile_sha256") != selected.digest:
        raise ValueError("forecast profile does not match the fitted result")
    precision_orbit = apply_process_noise(orbit, selected)
    if metadata.get("force_model") is not None and _digest(precision_orbit.identity()) != _digest(
        metadata["force_model"]
    ):
        raise ValueError("forecast force model does not match the fitted result")
    inputs_digest = metadata.get("force_inputs_sha256")
    if inputs_digest is not None and inputs_digest != _force_inputs_digest(precision_orbit):
        raise ValueError("forecast force model inputs do not match the fitted result")
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("forecast times must be finite and strictly increasing")
    records = result.get("records")
    if not records:
        raise ValueError("GNSS result has no filtered records")
    terminal = records[-1]
    origin = float(terminal["time_s"])
    if np.any(times <= origin):
        raise ValueError("GNSS forecast epochs must follow the filtered solution")
    if state_source not in {"filtered", "smoothed"}:
        raise ValueError("state_source must be filtered or smoothed")
    state_key = state_source + "_state"
    covariance_key = state_source + "_covariance"
    if state_key not in terminal or covariance_key not in terminal:
        raise ValueError(f"GNSS result has no {state_source} terminal state")
    state = np.asarray(terminal[state_key], dtype=float).copy()
    covariance = np.asarray(terminal[covariance_key], dtype=float).copy()
    if state.ndim != 1 or not np.all(np.isfinite(state)) or covariance.shape != (len(state), len(state)):
        raise ValueError("invalid terminal GNSS state or covariance")
    config = metadata.get("config", {})
    systems = tuple(config.get("systems", result.get("systems", ["G"])))
    mode = str(config.get("mode", result.get("mode", "code")))
    clock_noise = _clock_noise(config.get("clock_noise", (0.1, 0.0001)))
    arcs = [event for event in result.get("events", []) if "arc" in event]
    dynamics = ReceiverDynamics(
        precision_orbit,
        mixed=len(systems) == 2 and mode != "positions",
        arcs=arcs,
        jumps={},
        clock_noise=clock_noise,
    )
    if len(dynamics.state_names) != len(state):
        raise ValueError("GNSS result state layout does not match its event ledger")
    states, covariances = [], []
    current_time = origin
    orbit_noise_applied = False
    for end in times:
        state, phi, q = dynamics.predict(state, current_time, float(end - current_time))
        orbit_noise_applied = orbit_noise_applied or bool(np.any(q[:6, :6]))
        covariance = dynamics.stabilize(phi @ covariance @ phi.T + q)
        states.append(state.copy())
        covariances.append(covariance.copy())
        current_time = float(end)
    return {
        "schema": SCHEMA,
        "forecast_origin_s": origin,
        "forecast_origin_gps_s": result.get("forecast_origin_gps_s"),
        "times_s": times.tolist(),
        "states": np.asarray(states).tolist(),
        "covariances": np.asarray(covariances).tolist(),
        "state_source": state_source,
        "profile": None if selected is None else selected.to_mapping(include_digest=True),
        "profile_sha256": None if selected is None else selected.digest,
        "force_model": copy.deepcopy(precision_orbit.identity()),
        "process_noise_applied": orbit_noise_applied,
        "measurement_assimilated": False,
    }


__all__ = [
    "SCHEMA",
    "GNSSProcessNoiseProfile",
    "PrecisionGNSSProfile",
    "PrecisionGNSSConfig",
    "apply_process_noise",
    "recover_precision_gnss",
    "fit_precision_gnss",
    "forecast_precision_gnss",
    "predict_precision_gnss",
]


# Names parallel the precision Cartesian OD API.  The aliases are deliberate
# and keep one authoritative implementation owner.
PrecisionGNSSProfile = GNSSProcessNoiseProfile
fit_precision_gnss = recover_precision_gnss
predict_precision_gnss = forecast_precision_gnss
