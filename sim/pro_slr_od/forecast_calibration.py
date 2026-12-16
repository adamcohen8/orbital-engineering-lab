"""Opt-in calibration of empirical SLR forecast covariance.

This module owns the statistical layer that sits above the SLR observation and
orbit owners.  It consumes frozen forecast blocks, never modifies the range
estimator, and never uses a confirmation block while fitting a calibration.

Two policies are supported.  ``SlrSessionForecastCalibration`` is intended for
LAGEOS-style session, station and white-noise components.
``LareSForecastCalibration`` applies the six projected LARES components and a
finite-variance Student tail to a later forecast population.  Both policies
retain full covariance matrices, including cross-measurement terms.

The records accepted here are deliberately small JSON-compatible mappings.
Each block contains ``day``, ``difference_m`` (or ``errors_m``),
``sample_ids`` and ``covariance_m2``.  A calibration packet may additionally
contain ``components_m2`` with one matrix per named component.  For the
session policy, station/session/time metadata can be supplied instead and the
component matrices are constructed deterministically.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from sim.estimation.covariance import validate_covariance
from sim.estimation.forecast_verification import score_correlated_innovations
from sim.estimation.predictive_distribution import StudentTPrediction

SESSION_SCHEMA = "oel.slr_session_forecast_calibration.v1"
LARES_SCHEMA = "oel.lares_forecast_calibration.v1"
CALIBRATION_APPLICATION = "full_block_conditional_forecast_v1"

SESSION_COMPONENTS = ("native", "white", "station", "session", "smooth_session")
LARES_COMPONENTS = ("fixed", "process", "sampling", "station", "session", "coordinate")


class SlrForecastCalibrationError(ValueError):
    """Raised when a calibration or its forecast packet is invalid."""


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _days(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise SlrForecastCalibrationError(f"{field} must be a list of ISO dates")
    values = tuple(str(item) for item in value)
    try:
        canonical = tuple(date.fromisoformat(item).isoformat() for item in values)
    except ValueError as exc:
        raise SlrForecastCalibrationError(f"{field} must contain ISO dates") from exc
    if canonical != values or len(set(values)) != len(values):
        raise SlrForecastCalibrationError(f"{field} must be canonical and unique")
    return values


def _digest_string(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise SlrForecastCalibrationError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _positive_vector(values: Any, count: int, field: str) -> np.ndarray:
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SlrForecastCalibrationError(f"{field} must contain positive finite numbers") from exc
    if result.shape != (count,) or np.any(~np.isfinite(result)) or np.any(result <= 0.0):
        raise SlrForecastCalibrationError(f"{field} must contain {count} positive finite numbers")
    return result


def _error(block: Mapping[str, Any]) -> np.ndarray:
    value = block.get("difference_m", block.get("errors_m"))
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SlrForecastCalibrationError("forecast difference must be a finite vector") from exc
    if result.ndim != 1 or not result.size or np.any(~np.isfinite(result)):
        raise SlrForecastCalibrationError("forecast difference must be a nonempty finite vector")
    return result


def _sample_ids(block: Mapping[str, Any], count: int) -> list[str]:
    values = block.get("sample_ids", block.get("ids"))
    if not isinstance(values, list) or len(values) != count or len(set(map(str, values))) != count:
        raise SlrForecastCalibrationError("sample_ids must be a unique list matching the difference vector")
    return [str(value) for value in values]


def _covariance(block: Mapping[str, Any], count: int) -> np.ndarray:
    try:
        result = np.asarray(block["covariance_m2"], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise SlrForecastCalibrationError("covariance_m2 must be a finite square matrix") from exc
    try:
        return validate_covariance(result, count, name="forecast covariance").copy()
    except ValueError as exc:
        raise SlrForecastCalibrationError(str(exc)) from exc


def _component_matrices(block: Mapping[str, Any], names: Sequence[str]) -> np.ndarray:
    error = _error(block)
    count = error.size
    if "components_m2" in block:
        try:
            parts = np.asarray(block["components_m2"], dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SlrForecastCalibrationError("components_m2 must contain finite matrices") from exc
        if parts.shape != (len(names), count, count) or np.any(~np.isfinite(parts)):
            raise SlrForecastCalibrationError(f"components_m2 must have shape ({len(names)}, {count}, {count})")
        result = np.empty_like(parts)
        for index, part in enumerate(parts):
            try:
                result[index] = validate_covariance(part, count, name=f"{names[index]} covariance")
            except ValueError as exc:
                raise SlrForecastCalibrationError(str(exc)) from exc
        return result

    base = _covariance(block, count)
    if tuple(names) == SESSION_COMPONENTS:
        return _session_components(block, base)
    # A component packet is required for LARES because the six projected terms
    # are physically distinct.  A base-only packet remains useful for an
    # application-only call, where the first component is the archived matrix.
    return np.stack([base, *[np.zeros_like(base) for _ in names[1:]]])


def _metadata_vector(block: Mapping[str, Any], aliases: Sequence[str], count: int, field: str) -> np.ndarray:
    for alias in aliases:
        if alias in block:
            value = block[alias]
            break
    else:
        raise SlrForecastCalibrationError(f"session calibration requires {field} metadata")
    result = np.asarray(value)
    if result.shape != (count,):
        raise SlrForecastCalibrationError(f"{field} metadata must match the difference vector")
    return result


def _session_components(block: Mapping[str, Any], base: np.ndarray) -> np.ndarray:
    count = base.shape[0]
    if not any(key in block for key in ("stations", "station_ids")) or not any(
        key in block for key in ("sessions", "session_ids")
    ):
        # A packet exported by the pooled owner may intentionally retain only
        # its already-combined covariance.  It remains safe to apply the
        # calibration's native component in that case, while station/session
        # terms stay zero rather than being guessed from sample IDs.
        return np.stack([base, *[np.zeros_like(base) for _ in SESSION_COMPONENTS[1:]]])
    stations = _metadata_vector(block, ("stations", "station_ids"), count, "station")
    sessions = _metadata_vector(block, ("sessions", "session_ids"), count, "session")
    times = np.asarray(block.get("times_s", block.get("time_s", [])), dtype=float)
    if times.shape != (count,) or np.any(~np.isfinite(times)) or np.any(np.diff(times) < 0):
        raise SlrForecastCalibrationError("session calibration requires nondecreasing times_s metadata")
    station = stations[:, None] == stations[None, :]
    shared = station & (sessions[:, None] == sessions[None, :])
    smooth = shared * np.exp(-0.5 * ((times[:, None] - times[None, :]) / 300.0) ** 2)
    return np.stack([base, np.eye(count), station.astype(float), shared.astype(float), smooth.astype(float)])


def _block_records(
    blocks: Sequence[Mapping[str, Any]], names: Sequence[str]
) -> list[tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
    if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes, bytearray)) or not blocks:
        raise SlrForecastCalibrationError("at least one forecast block is required")
    records = []
    for block in blocks:
        if not isinstance(block, Mapping):
            raise SlrForecastCalibrationError("forecast blocks must be objects")
        day = block.get("day")
        if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
            raise SlrForecastCalibrationError("every forecast block requires a canonical day")
        error = _error(block)
        _sample_ids(block, len(error))
        components = _component_matrices(block, names)
        for component in components:
            try:
                validate_covariance(component, len(error), name="component covariance")
            except ValueError as exc:
                raise SlrForecastCalibrationError(str(exc)) from exc
        records.append((error, components, dict(block)))
    days = [block[2]["day"] for block in records]
    if days != sorted(days) or len(set(days)) != len(days):
        raise SlrForecastCalibrationError("forecast blocks must have unique increasing days")
    return records


def _component_fit(records: Sequence[tuple[np.ndarray, np.ndarray, dict[str, Any]]], seed: np.ndarray) -> np.ndarray:
    center = np.log(seed)
    precision = np.log(10.0) ** -2

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        weights = np.exp(params)
        value = 0.5 * precision * float(np.dot(params - center, params - center))
        gradient = precision * (params - center)
        for error, components, _ in records:
            covariance = np.einsum("k,kij->ij", weights, components)
            try:
                factor = np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as exc:
                raise SlrForecastCalibrationError("component covariance is not positive definite") from exc
            solved = np.linalg.solve(factor, error)
            value += float(np.log(np.diag(factor)).sum() + 0.5 * np.dot(solved, solved))
            inverse_error = np.linalg.solve(covariance, error)
            likelihood_gradient = 0.5 * (np.linalg.inv(covariance) - np.outer(inverse_error, inverse_error))
            gradient += 0.5 * weights * np.einsum("ij,kij->k", likelihood_gradient, components)
        return value, gradient

    result = minimize(
        lambda params: objective(params),
        center,
        jac=True,
        method="L-BFGS-B",
        # The prior and bounds are relative to the physical seed.  This keeps
        # small white/session variance terms from being clamped at an absolute
        # floor merely because their units differ from the native covariance.
        bounds=[(float(value - 8.0), float(value + 8.0)) for value in center],
        options={"maxls": 60, "ftol": 1.0e-11},
    )
    if not result.success or not np.isfinite(result.fun):
        raise SlrForecastCalibrationError(f"variance calibration did not converge: {result.message}")
    return np.exp(result.x)


def _student_fit(
    records: Sequence[tuple[np.ndarray, np.ndarray, dict[str, Any]]], weights: np.ndarray
) -> tuple[float, float]:
    radii = []
    dimensions = []
    for error, components, _ in records:
        covariance = np.einsum("k,kij->ij", weights, components)
        try:
            radius = float(error @ np.linalg.solve(covariance, error))
        except np.linalg.LinAlgError as exc:
            raise SlrForecastCalibrationError("calibrated covariance is not positive definite") from exc
        radii.append(radius)
        dimensions.append(len(error))
    radii = np.asarray(radii)
    dimensions = np.asarray(dimensions, dtype=float)

    def objective(params: np.ndarray) -> float:
        shape, tail = np.exp(params)
        nu = 2.0 + tail
        terms = (
            gammaln(nu / 2.0)
            - gammaln((nu + dimensions) / 2.0)
            + dimensions / 2.0 * np.log(nu * shape)
            + (nu + dimensions) / 2.0 * np.log1p(radii / (nu * shape))
        )
        return float(np.sum(terms))

    candidates = [
        minimize(objective, np.log(initial), method="L-BFGS-B", bounds=[(-15.0, 15.0), (-8.0, 10.0)])
        for initial in ((1.0, 3.0), (1.0, 20.0), (0.5, 8.0))
    ]
    best = min(candidates, key=lambda result: result.fun)
    if not best.success or not np.isfinite(best.fun):
        raise SlrForecastCalibrationError(f"Student tail calibration did not converge: {best.message}")
    shape, tail = np.exp(best.x)
    return float(shape), float(2.0 + tail)


def _student_tail_derivative(nu: float, dimension: int, quadratic: float) -> float:
    """Derivative of one block's Student negative log likelihood by ``nu``."""
    from scipy.special import digamma

    return 0.5 * (
        digamma(nu / 2.0)
        - digamma((nu + dimension) / 2.0)
        + dimension / nu
        + np.log1p(quadratic / nu)
        - (nu + dimension) * quadratic / (nu * (nu + quadratic))
    )


def _joint_component_fit(
    records: Sequence[tuple[np.ndarray, np.ndarray, dict[str, Any]]], seed: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Fit component scales and Student tail in one regularized likelihood."""
    center = np.log(seed)

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        weights = np.exp(params[:-1])
        tail = np.exp(params[-1])
        nu = 2.0 + tail
        value = 0.0
        gradient = np.zeros_like(params)
        for error, components, _ in records:
            dimension = len(error)
            covariance = np.einsum("k,kij->ij", weights, components)
            try:
                factor = np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as exc:
                raise SlrForecastCalibrationError("component covariance is not positive definite") from exc
            solved = np.linalg.solve(factor, error)
            quadratic = float(np.dot(solved, solved))
            value += float(
                gammaln(nu / 2.0)
                - gammaln((nu + dimension) / 2.0)
                + dimension / 2.0 * (np.log(nu) + 2.0 * np.log(np.diag(factor)).sum() / dimension)
                + (nu + dimension) / 2.0 * np.log1p(quadratic / nu)
            )
            inverse = np.linalg.inv(covariance)
            inverse_error = np.linalg.solve(covariance, error)
            kernel_gradient = 0.5 * (
                inverse - (nu + dimension) / (nu + quadratic) * np.outer(inverse_error, inverse_error)
            )
            gradient[:-1] += weights * np.einsum("ij,kij->k", kernel_gradient, components)
            gradient[-1] += tail * _student_tail_derivative(nu, dimension, quadratic)
        delta = params[:-1] - center
        precision = np.log(10.0) ** -2
        value += 0.5 * precision * float(np.dot(delta, delta))
        gradient[:-1] += precision * delta
        return float(value), gradient

    initial = np.concatenate([center, [np.log(8.0)]])
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=[(float(value - 8.0), float(value + 8.0)) for value in center] + [(-8.0, 8.0)],
        options={"maxls": 60, "ftol": 1.0e-11},
    )
    if not result.success or not np.isfinite(result.fun):
        raise SlrForecastCalibrationError(f"joint variance calibration did not converge: {result.message}")
    return np.exp(result.x[:-1]), 1.0, float(2.0 + np.exp(result.x[-1]))


def _training_digest(records: Sequence[tuple[np.ndarray, np.ndarray, dict[str, Any]]]) -> str:
    packet = []
    for error, components, block in records:
        packet.append(
            {
                "day": block["day"],
                "sample_ids": [str(item) for item in block["sample_ids"]],
                "difference_m": error.tolist(),
                "components_m2": components.tolist(),
            }
        )
    return _digest(packet)


@dataclass(frozen=True)
class _CalibrationBase:
    weights: tuple[float, ...]
    shape_multiplier: float
    nu: float
    training_sha256: str
    training_days: tuple[str, ...]
    spacecraft: str
    policy: str
    component_names: tuple[str, ...]
    schema: str
    application: str = CALIBRATION_APPLICATION

    def __post_init__(self) -> None:
        if self.schema not in {SESSION_SCHEMA, LARES_SCHEMA}:
            raise SlrForecastCalibrationError("unsupported SLR forecast calibration schema")
        if self.application != CALIBRATION_APPLICATION:
            raise SlrForecastCalibrationError("unsupported SLR forecast calibration application")
        _positive_vector(self.weights, len(self.component_names), "weights")
        if not np.isfinite(self.shape_multiplier) or self.shape_multiplier <= 0:
            raise SlrForecastCalibrationError("shape_multiplier must be positive and finite")
        if not np.isfinite(self.nu) or self.nu <= 2:
            raise SlrForecastCalibrationError("nu must be finite and greater than two")
        _digest_string(self.training_sha256, "training_sha256")
        _days(self.training_days, "training_days")
        if not self.training_days or not isinstance(self.spacecraft, str) or not self.spacecraft.strip():
            raise SlrForecastCalibrationError("spacecraft and training_days are required")
        if not isinstance(self.policy, str) or not self.policy.strip():
            raise SlrForecastCalibrationError("policy must be non-empty")

    @property
    def covariance_multiplier(self) -> float:
        return float(self.shape_multiplier * self.nu / (self.nu - 2.0))

    @property
    def digest(self) -> str:
        return _digest(self.to_mapping())

    @property
    def student(self) -> StudentTPrediction:
        return StudentTPrediction(self.nu, self.shape_multiplier)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "application": self.application,
            "component_names": list(self.component_names),
            "weights": list(map(float, self.weights)),
            "shape_multiplier": float(self.shape_multiplier),
            "nu": float(self.nu),
            "covariance_multiplier": self.covariance_multiplier,
            "training_sha256": self.training_sha256,
            "training_days": list(self.training_days),
            "spacecraft": self.spacecraft,
            "policy": self.policy,
        }


@dataclass(frozen=True)
class SlrSessionForecastCalibration(_CalibrationBase):
    """Frozen LAGEOS session covariance and Student-tail calibration."""

    component_names: tuple[str, ...] = SESSION_COMPONENTS
    schema: str = SESSION_SCHEMA

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> SlrSessionForecastCalibration:
        raw = _validate_mapping(value, SESSION_SCHEMA, SESSION_COMPONENTS)
        return cls(
            weights=tuple(raw["weights"]),
            shape_multiplier=raw["shape_multiplier"],
            nu=raw["nu"],
            training_sha256=raw["training_sha256"],
            training_days=tuple(raw["training_days"]),
            spacecraft=raw["spacecraft"],
            policy=raw["policy"],
        )

    @classmethod
    def from_json(cls, path: str) -> SlrSessionForecastCalibration:
        with open(path, encoding="utf-8") as stream:
            value = json.load(stream, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
        return cls.from_mapping(value)


@dataclass(frozen=True)
class LareSForecastCalibration(_CalibrationBase):
    """Frozen LARES projected component and finite-tail calibration."""

    component_names: tuple[str, ...] = LARES_COMPONENTS
    schema: str = LARES_SCHEMA

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> LareSForecastCalibration:
        raw = _validate_mapping(value, LARES_SCHEMA, LARES_COMPONENTS)
        return cls(
            weights=tuple(raw["weights"]),
            shape_multiplier=raw["shape_multiplier"],
            nu=raw["nu"],
            training_sha256=raw["training_sha256"],
            training_days=tuple(raw["training_days"]),
            spacecraft=raw["spacecraft"],
            policy=raw["policy"],
        )

    @classmethod
    def from_json(cls, path: str) -> LareSForecastCalibration:
        with open(path, encoding="utf-8") as stream:
            value = json.load(stream, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
        return cls.from_mapping(value)


# Accept the conventional all-caps spelling as an alias without making it the
# serialized class name.  It is useful when callers mirror the spacecraft ID.
LARESForecastCalibration = LareSForecastCalibration


def _validate_mapping(value: Mapping[str, Any], schema: str, names: Sequence[str]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise SlrForecastCalibrationError("calibration must be an object")
    raw = dict(value)
    required = {
        "schema",
        "application",
        "component_names",
        "weights",
        "shape_multiplier",
        "nu",
        "covariance_multiplier",
        "training_sha256",
        "training_days",
        "spacecraft",
        "policy",
    }
    if set(raw) != required:
        raise SlrForecastCalibrationError(f"calibration fields must be exactly {sorted(required)}")
    if raw["schema"] != schema or raw["application"] != CALIBRATION_APPLICATION:
        raise SlrForecastCalibrationError("calibration schema or application does not match")
    if tuple(raw["component_names"]) != tuple(names):
        raise SlrForecastCalibrationError("calibration component names do not match the policy")
    weights = _positive_vector(raw["weights"], len(names), "weights")
    shape = float(raw["shape_multiplier"])
    nu = float(raw["nu"])
    covariance_multiplier = float(raw["covariance_multiplier"])
    expected = shape * nu / (nu - 2.0) if nu > 2 else np.nan
    if not np.isfinite(shape) or shape <= 0 or not np.isfinite(nu) or nu <= 2:
        raise SlrForecastCalibrationError("invalid Student calibration parameters")
    if not np.isclose(covariance_multiplier, expected, rtol=1e-12, atol=0.0):
        raise SlrForecastCalibrationError("covariance_multiplier does not match Student parameters")
    return {
        **raw,
        "weights": weights.tolist(),
        "shape_multiplier": shape,
        "nu": nu,
        "covariance_multiplier": covariance_multiplier,
        "training_days": list(_days(raw["training_days"], "training_days")),
        "training_sha256": _digest_string(raw["training_sha256"], "training_sha256"),
    }


def _fit(
    blocks: Sequence[Mapping[str, Any]],
    *,
    names: Sequence[str],
    schema: str,
    spacecraft: str,
    policy: str,
    training_days: Sequence[str] | None,
    min_blocks: int,
    seed: Sequence[float],
    joint_student: bool = False,
) -> _CalibrationBase:
    records = _block_records(blocks, names)
    if len(records) < min_blocks:
        raise SlrForecastCalibrationError(f"at least {min_blocks} independent training blocks are required")
    days = (
        tuple(block["day"] for _, _, block in records)
        if training_days is None
        else _days(training_days, "training_days")
    )
    if tuple(block["day"] for _, _, block in records) != days:
        raise SlrForecastCalibrationError("training_days must match the ordered training blocks")
    if any(not isinstance(item, str) or not item.strip() for item in (spacecraft, policy)):
        raise SlrForecastCalibrationError("spacecraft and policy must be non-empty")
    initial = _positive_vector(seed, len(names), "seed")
    if joint_student:
        # LARES' projected components are identified together with its tail.
        # The component scales already absorb the Student scale, so the
        # serialized shape remains one and the covariance multiplier is
        # supplied solely by the finite-variance tail.
        weights, shape, nu = _joint_component_fit(records, initial)
    else:
        weights = _component_fit(records, initial)
        shape, nu = _student_fit(records, weights)
    klass = SlrSessionForecastCalibration if schema == SESSION_SCHEMA else LareSForecastCalibration
    return klass(
        weights=tuple(map(float, weights)),
        shape_multiplier=shape,
        nu=nu,
        training_sha256=_training_digest(records),
        training_days=days,
        spacecraft=str(spacecraft),
        policy=str(policy),
    )


def fit_slr_session_calibration(
    blocks: Sequence[Mapping[str, Any]],
    *,
    spacecraft: str,
    policy: str = "LAGEOS ONP ITRF + session REML",
    training_days: Sequence[str] | None = None,
    seed: Sequence[float] = (1.0, 1.0e-6, 1.0e-4, 1.0e-4, 1.0e-4),
    min_blocks: int = 10,
) -> SlrSessionForecastCalibration:
    """Fit LAGEOS session/station covariance on development blocks only."""
    result = _fit(
        blocks,
        names=SESSION_COMPONENTS,
        schema=SESSION_SCHEMA,
        spacecraft=spacecraft,
        policy=policy,
        training_days=training_days,
        min_blocks=min_blocks,
        seed=seed,
    )
    return result  # type: ignore[return-value]


def fit_lares_forecast_calibration(
    blocks: Sequence[Mapping[str, Any]],
    *,
    spacecraft: str = "LARES-1",
    policy: str = "ITRF LARES 70x70 GLS",
    training_days: Sequence[str] | None = None,
    seed: Sequence[float] = (1.0,) * 6,
    min_blocks: int = 10,
) -> LareSForecastCalibration:
    """Fit LARES projected covariance components and a Student tail."""
    result = _fit(
        blocks,
        names=LARES_COMPONENTS,
        schema=LARES_SCHEMA,
        spacecraft=spacecraft,
        policy=policy,
        training_days=training_days,
        min_blocks=min_blocks,
        seed=seed,
        joint_student=True,
    )
    return result  # type: ignore[return-value]


def _as_calibration(value: Any) -> _CalibrationBase:
    if isinstance(value, _CalibrationBase):
        return value
    if not isinstance(value, Mapping):
        raise SlrForecastCalibrationError("expected a supported calibration object")
    schema = value.get("schema")
    if schema == SESSION_SCHEMA:
        return SlrSessionForecastCalibration.from_mapping(value)
    if schema == LARES_SCHEMA:
        return LareSForecastCalibration.from_mapping(value)
    raise SlrForecastCalibrationError("unknown SLR forecast calibration schema")


def _check_confirmation(packet: Mapping[str, Any], calibration: _CalibrationBase) -> tuple[dict[str, Any], ...]:
    if not isinstance(packet, Mapping):
        raise SlrForecastCalibrationError("forecast packet must be an object")
    spacecraft = packet.get("spacecraft")
    if spacecraft is not None and str(spacecraft) != calibration.spacecraft:
        # The frozen LAGEOS session law is intentionally transferable between
        # the two LAGEOS targets.  LARES uses a separate projected-component
        # policy and never inherits this exception.
        source_family = calibration.spacecraft.upper().replace("_", "-")
        target_family = str(spacecraft).upper().replace("_", "-")
        if not (
            calibration.schema == SESSION_SCHEMA
            and source_family.startswith("LAGEOS")
            and target_family.startswith("LAGEOS")
        ):
            raise SlrForecastCalibrationError("forecast spacecraft differs from calibration spacecraft")
    scheduled = _days(packet.get("scheduled_days", []), "scheduled_days")
    if not scheduled:
        raise SlrForecastCalibrationError("forecast packet requires scheduled_days")
    if max(calibration.training_days) >= min(scheduled):
        raise SlrForecastCalibrationError("confirmation forecast overlaps the calibration training period")
    records = _block_records(packet.get("blocks", []), calibration.component_names)
    if any(block[2]["day"] in calibration.training_days for block in records):
        raise SlrForecastCalibrationError("confirmation forecast contains a training block")
    scored_days = tuple(block[2]["day"] for block in records)
    if any(day not in scheduled for day in scored_days):
        raise SlrForecastCalibrationError("scheduled_days must contain every scored confirmation block day")
    return tuple(records)


def apply_forecast_calibration(packet: Mapping[str, Any], calibration: Any) -> dict[str, Any]:
    """Return a confirmation packet with calibrated full block covariance."""
    model = _as_calibration(calibration)
    records = _check_confirmation(packet, model)
    output = dict(packet)
    blocks = []
    for _, components, block in records:
        covariance = np.einsum("k,kij->ij", np.asarray(model.weights), components)
        try:
            validate_covariance(covariance, len(covariance), name="calibrated forecast covariance")
        except ValueError as exc:
            raise SlrForecastCalibrationError(str(exc)) from exc
        updated = dict(block)
        updated["covariance_m2"] = covariance.tolist()
        updated["calibration_digest"] = model.digest
        updated["calibration_application"] = model.application
        blocks.append(updated)
    output["blocks"] = blocks
    output["calibration"] = model.to_mapping()
    output["calibration_digest"] = model.digest
    output["calibration_application"] = model.application
    return output


def score_forecast_calibration(packet: Mapping[str, Any], calibration: Any | None = None) -> dict[str, Any]:
    """Score a forecast packet and return auditable per-block quality evidence.

    This is a consistency report.  It does not certify independent orbit truth
    and does not select a calibration from the confirmation blocks.
    """
    model = None if calibration is None else _as_calibration(calibration)
    evaluated = packet if model is None else apply_forecast_calibration(packet, model)
    blocks = _block_records(evaluated.get("blocks", []), SESSION_COMPONENTS if model is None else model.component_names)
    rows = []
    for _, _, block in blocks:
        error = _error(block)
        covariance = _covariance(block, len(error))
        result = score_correlated_innovations(
            error,
            covariance,
            sample_ids=_sample_ids(block, len(error)),
            arc_id=str(block["day"]),
        )
        if model is not None:
            result["distribution"] = "student_t"
            result["base_quadratic_form"] = result["joint_nis"]
            student_result = model.student
            lower, upper = student_result.tails(result["joint_nis"], len(error))
            result["shape_multiplier"] = model.shape_multiplier
            result["nu"] = model.nu
            result["covariance_multiplier"] = model.covariance_multiplier
            result["joint_nis"] = result["joint_nis"] / model.covariance_multiplier
            result["nis_per_dof"] = result["joint_nis"] / len(error)
            result["gaussian_equivalent_per_dof"] = student_result.gaussian_equivalent(
                result["base_quadratic_form"], len(error)
            ) / len(error)
            result["two_sided_p"] = 2.0 * min(lower, upper)
        result["day"] = str(block["day"])
        result["dimension"] = len(error)
        result["rms_m"] = float(np.sqrt(np.mean(error**2)))
        result["predicted_rms_m"] = float(np.sqrt(np.mean(np.diag(covariance))))
        rows.append(result)
    dimensions = np.asarray([row["dimension"] for row in rows], dtype=float)
    base_nis = np.asarray([row["base_quadratic_form"] if model else row["joint_nis"] for row in rows])
    scaled = base_nis / model.covariance_multiplier if model else base_nis
    return {
        "schema": "oel.slr_forecast_quality.v1",
        "spacecraft": evaluated.get("spacecraft", model.spacecraft if model else None),
        "calibration_digest": None if model is None else model.digest,
        "calibration_application": None if model is None else model.application,
        "blocks": rows,
        "scheduled": len(rows),
        "scored": len(rows),
        "degrees_of_freedom": int(dimensions.sum()),
        "joint_nis": float(scaled.sum()),
        "nis_per_dof": float(scaled.sum() / dimensions.sum()),
        "rms_m": float(np.sqrt(np.mean(np.concatenate([_error(block) ** 2 for _, _, block in blocks])))),
        "predicted_rms_m": float(
            np.sqrt(
                np.mean(np.concatenate([np.diag(_covariance(block, len(_error(block)))) for _, _, block in blocks]))
            )
        ),
        "status": "descriptive_consistency_report",
        "claim_limit": "This report does not establish independent six-state orbit covariance accuracy.",
    }


def fit_and_apply(
    training_blocks: Sequence[Mapping[str, Any]],
    confirmation_packet: Mapping[str, Any],
    *,
    spacecraft: str,
    policy: str,
    lares: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convenience owner for a frozen-development/future-confirmation replay."""
    calibration = (
        fit_lares_forecast_calibration(training_blocks, spacecraft=spacecraft, policy=policy)
        if lares
        else fit_slr_session_calibration(training_blocks, spacecraft=spacecraft, policy=policy)
    )
    applied = apply_forecast_calibration(confirmation_packet, calibration)
    return calibration.to_mapping(), score_forecast_calibration(applied, calibration)


__all__ = [
    "CALIBRATION_APPLICATION",
    "LARES_COMPONENTS",
    "LARES_SCHEMA",
    "LARESForecastCalibration",
    "LareSForecastCalibration",
    "SESSION_COMPONENTS",
    "SESSION_SCHEMA",
    "SlrForecastCalibrationError",
    "SlrSessionForecastCalibration",
    "apply_forecast_calibration",
    "fit_and_apply",
    "fit_lares_forecast_calibration",
    "fit_slr_session_calibration",
    "score_forecast_calibration",
]
