"""Runtime-safe representation of the pooled SLR covariance calibration.

The v1.6 SLR qualification estimates six positive component scales on fit-only
contrasts and then replays the *full* joint covariance in a conditional GLS
forecast.  This module owns only the frozen calibration record.  It contains
no estimator and intentionally exposes no diagonal or sequential approximation:
the production entry point in :mod:`sim.pro_slr_od.pooled_forecast` consumes
all six factors together with the process, station, session, and coordinate
cross-time terms.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA = "oel.slr_pooled_covariance.v1"
APPLICATION = "joint_conditional_gls_v1"
COMPONENT_NAMES = (
    "fixed",
    "process",
    "excess_sampling",
    "station",
    "session",
    "station_coordinate",
)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _date_list(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError("SLR covariance training_days must be a list of ISO dates.")
    values = tuple(str(item) for item in value)
    try:
        parsed = tuple(date.fromisoformat(item).isoformat() for item in values)
    except ValueError as exc:
        raise ValueError("SLR covariance training_days must contain ISO dates.") from exc
    if parsed != values or len(set(values)) != len(values):
        raise ValueError("SLR covariance training_days must be canonical and unique.")
    return values


def _digest_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"SLR covariance {field} must be a lowercase SHA-256 digest.")
    return value


@dataclass(frozen=True)
class SlrPooledCovariance:
    """Frozen positive scale factors for the exact pooled GLS replay.

    ``scales`` map one-to-one to :data:`COMPONENT_NAMES`.  They are applied to
    the corresponding full matrices, not to their diagonals.  Cross-time and
    cross-station terms therefore remain part of the conditional covariance.
    """

    scales: tuple[float, ...]
    training_sha256: str
    training_days: tuple[str, ...]
    policy: str
    application: str = APPLICATION
    schema: str = SCHEMA
    forecast_process_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise ValueError(f"SLR covariance schema must be {SCHEMA!r}.")
        if self.application != APPLICATION:
            raise ValueError(f"SLR covariance application must be {APPLICATION!r}.")
        multiplier = self.forecast_process_multiplier
        if type(multiplier) not in (int, float) or not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("forecast_process_multiplier must be a finite positive number")
        _date_list(self.training_days)
        values = np.asarray(self.scales, dtype=float)
        if values.shape != (len(COMPONENT_NAMES),) or np.any(~np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError(f"SLR covariance scales must contain {len(COMPONENT_NAMES)} positive finite values.")
        if not isinstance(self.policy, str) or not self.policy.strip():
            raise ValueError("SLR covariance policy must be non-empty.")
        _digest_string(self.training_sha256, "training_sha256")
        if not self.training_days:
            raise ValueError("SLR covariance training_days must be non-empty.")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> SlrPooledCovariance:
        if not isinstance(value, Mapping):
            raise ValueError("SLR covariance calibration must be an object.")
        raw = dict(value)
        allowed = {"schema", "application", "scales", "training_sha256", "training_days", "policy"}
        allowed.add("forecast_process_multiplier")
        extra = sorted(set(raw) - allowed)
        if extra:
            raise ValueError(f"Unknown SLR covariance fields: {extra}.")
        if raw.get("schema") != SCHEMA:
            raise ValueError(f"SLR covariance schema must be {SCHEMA!r}.")
        try:
            scales = tuple(float(item) for item in raw["scales"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("SLR covariance scales must be finite numbers.") from exc
        return cls(
            scales=scales,
            training_sha256=_digest_string(raw.get("training_sha256"), "training_sha256"),
            training_days=_date_list(raw.get("training_days")),
            policy=raw.get("policy"),
            forecast_process_multiplier=raw.get("forecast_process_multiplier", 1.0),
            application=str(raw.get("application", APPLICATION)),
            schema=str(raw.get("schema")),
        )

    @classmethod
    def from_json(cls, path: str) -> SlrPooledCovariance:
        with open(path, encoding="utf-8") as stream:
            value = json.load(stream, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
        return cls.from_mapping(value)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "application": self.application,
            "scales": [float(value) for value in self.scales],
            "training_sha256": self.training_sha256,
            "training_days": list(self.training_days),
            "policy": self.policy,
            **(
                {"forecast_process_multiplier": float(self.forecast_process_multiplier)}
                if self.forecast_process_multiplier != 1.0
                else {}
            ),
        }

    @property
    def digest(self) -> str:
        return _digest(self.to_mapping())

    @property
    def component_scales(self) -> dict[str, float]:
        """Return the ordered scale mapping used by the joint replay."""
        return {name: float(value) for name, value in zip(COMPONENT_NAMES, self.scales, strict=True)}

    @property
    def process_scale(self) -> float:
        return float(self.scales[1])

    def process_spectral_density(self, values: Sequence[float]) -> tuple[float, ...]:
        """Scale process metadata; the joint path scales its full matrix."""
        spectral = np.asarray(values, dtype=float)
        if spectral.ndim != 1 or np.any(~np.isfinite(spectral)) or np.any(spectral < 0.0):
            raise ValueError("SLR covariance cannot scale an invalid process spectral density.")
        return tuple(float(value * self.process_scale) for value in spectral)


__all__ = ["APPLICATION", "COMPONENT_NAMES", "SCHEMA", "SlrPooledCovariance"]
