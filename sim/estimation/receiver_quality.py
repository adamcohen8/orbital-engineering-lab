"""Opt-in GNSS receiver signal-quality covariance models.

The default GNSS estimator uses the covariance declared by :class:`SignalPair`.
This module provides a small, serializable policy for experiments that have a
receiver-reported signal-quality observable such as RINEX ``S2W``.  A policy is
never inferred from the observations and is never enabled implicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


def _finite(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class GNSSSignalQualityModel:
    """Map reported signal quality into code measurement covariance.

    ``baseline_multiplier`` scales each signal's existing code variance.
    ``band_variances_m2`` adds a signal-specific diagonal term for each quality
    band. ``shared_variance_m2`` is a receiver-common code term and therefore
    appears in every off-diagonal code covariance within an epoch.  The model
    can optionally reject signals below ``minimum_quality_dbhz``.  All values
    are supplied by the caller so a qualification result cannot silently add
    private calibration constants to the public estimator.
    """

    baseline_multiplier: float = 1.0
    shared_variance_m2: float = 0.0
    band_variances_m2: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    bin_edges_dbhz: tuple[float, ...] = (20.0, 25.0, 30.0)
    minimum_quality_dbhz: float | None = None
    quality_field: str = "S2W"
    version: str = "oel.gnss.signal_quality.v1"

    def __post_init__(self) -> None:
        baseline = _finite("baseline_multiplier", self.baseline_multiplier)
        shared = _finite("shared_variance_m2", self.shared_variance_m2)
        bands = tuple(_finite("band variance", v) for v in self.band_variances_m2)
        edges = tuple(_finite("quality bin edge", v) for v in self.bin_edges_dbhz)
        if baseline <= 0 or shared < 0 or len(bands) != len(edges) + 1 or any(v < 0 for v in bands):
            raise ValueError("GNSS quality covariance coefficients must be positive or zero")
        if any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError("quality bin edges must be strictly increasing")
        minimum = (
            None if self.minimum_quality_dbhz is None else _finite("minimum_quality_dbhz", self.minimum_quality_dbhz)
        )
        field = str(self.quality_field).strip()
        version = str(self.version).strip()
        if version != "oel.gnss.signal_quality.v1" or not field or (minimum is not None and minimum < 0):
            raise ValueError("invalid GNSS quality field, minimum or version")
        object.__setattr__(self, "baseline_multiplier", baseline)
        object.__setattr__(self, "shared_variance_m2", shared)
        object.__setattr__(self, "band_variances_m2", bands)
        object.__setattr__(self, "bin_edges_dbhz", edges)
        object.__setattr__(self, "minimum_quality_dbhz", minimum)
        object.__setattr__(self, "quality_field", field)
        object.__setattr__(self, "version", version)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> GNSSSignalQualityModel:
        """Construct a model from a JSON-compatible mapping."""
        if not isinstance(mapping, Mapping):
            raise TypeError("GNSS quality model must be a mapping")
        values = dict(mapping)
        # Accept the validation packet's descriptive name while keeping the
        # production API independent of the private validation module.
        if "signal_variances_m2" in values:
            if "band_variances_m2" in values:
                raise ValueError("provide band_variances_m2 or signal_variances_m2, not both")
            values["band_variances_m2"] = values.pop("signal_variances_m2")
        allowed = {
            "baseline_multiplier",
            "shared_variance_m2",
            "band_variances_m2",
            "bin_edges_dbhz",
            "minimum_quality_dbhz",
            "quality_field",
            "version",
        }
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"unknown GNSS quality model fields: {', '.join(unknown)}")
        return cls(
            **{
                key: values[key]
                for key in (
                    "baseline_multiplier",
                    "shared_variance_m2",
                    "band_variances_m2",
                    "bin_edges_dbhz",
                    "minimum_quality_dbhz",
                    "quality_field",
                    "version",
                )
                if key in values
            }
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "quality_field": self.quality_field,
            "bin_edges_dbhz": list(self.bin_edges_dbhz),
            "baseline_multiplier": self.baseline_multiplier,
            "shared_variance_m2": self.shared_variance_m2,
            "band_variances_m2": list(self.band_variances_m2),
            "minimum_quality_dbhz": self.minimum_quality_dbhz,
        }

    def quality_dbhz(self, signal: Mapping[str, Any]) -> float:
        """Return the receiver-reported quality field for one signal."""
        if not isinstance(signal, Mapping):
            raise TypeError("GNSS signal must be a mapping")
        candidates = [signal.get(self.quality_field), signal.get("signal_quality_dbhz")]
        native = signal.get("native")
        if isinstance(native, Mapping):
            raw = native.get(self.quality_field)
            if isinstance(raw, Mapping):
                raw = raw.get("value")
            candidates.append(raw)
        for candidate in candidates:
            if candidate is not None:
                quality = _finite(self.quality_field, candidate)
                if quality < 0:
                    raise ValueError(f"{self.quality_field} quality must be nonnegative")
                return quality
        raise ValueError(f"GNSS signal is missing required {self.quality_field} quality")

    def band_index(self, signal: Mapping[str, Any]) -> int:
        return int(np.digitize(self.quality_dbhz(signal), self.bin_edges_dbhz, right=False))

    def accepts(self, signal: Mapping[str, Any]) -> bool:
        quality = self.quality_dbhz(signal)
        return self.minimum_quality_dbhz is None or quality >= self.minimum_quality_dbhz

    def variance(self, signal: Mapping[str, Any], baseline_variance_m2: float) -> float:
        baseline = _finite("baseline_variance_m2", baseline_variance_m2)
        if baseline < 0:
            raise ValueError("baseline variance must be nonnegative")
        value = (
            self.baseline_multiplier * baseline
            + self.shared_variance_m2
            + self.band_variances_m2[self.band_index(signal)]
        )
        if not np.isfinite(value) or value <= 0:
            raise ValueError("GNSS quality variance must be positive")
        return float(value)

    def covariance(
        self,
        signals: Sequence[Mapping[str, Any]],
        baseline_variances_m2: Sequence[float],
        kinds: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Return covariance for the ordered code/phase rows of one epoch."""
        base = np.asarray(baseline_variances_m2, dtype=float).reshape(-1)
        if len(signals) != len(base) or not np.isfinite(base).all() or np.any(base < 0):
            raise ValueError("quality covariance rows and variances must match")
        labels = tuple(kinds or ("code",) * len(signals))
        if len(labels) != len(signals) or any(label not in {"code", "phase"} for label in labels):
            raise ValueError("quality covariance kinds must be code or phase")
        return self.forecast_covariance(signals, np.diag(base), kinds=labels)

    def forecast_covariance(
        self,
        signals: Sequence[Mapping[str, Any]],
        baseline_covariance_m2: Sequence[Sequence[float]] | np.ndarray,
        *,
        kinds: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Apply the quality model to a full ordered measurement covariance.

        Existing correlations are preserved and scaled by the baseline
        multiplier.  A receiver-common code term is added to every code/code
        element, including the diagonal.  Band noise is added only to each
        code diagonal.  Phase rows retain the supplied covariance and are
        excluded from the quality additions.
        """
        base = np.asarray(baseline_covariance_m2, dtype=float)
        count = len(signals)
        if (
            not count
            or base.shape != (count, count)
            or not np.isfinite(base).all()
            or not np.allclose(base, base.T, rtol=1e-10, atol=1e-14)
        ):
            raise ValueError("quality covariance matrix must be finite, square, and symmetric")
        try:
            np.linalg.cholesky(base)
        except np.linalg.LinAlgError as exc:
            raise ValueError("quality covariance matrix must be positive definite") from exc
        labels = tuple(kinds or ("code",) * count)
        if len(labels) != count or any(label not in {"code", "phase"} for label in labels):
            raise ValueError("quality covariance kinds must be code or phase")
        indices = [i for i, kind in enumerate(labels) if kind == "code"]
        scale = np.ones(count)
        scale[indices] = np.sqrt(self.baseline_multiplier)
        covariance = scale[:, None] * base * scale[None, :]
        covariance[np.ix_(indices, indices)] += self.shared_variance_m2
        for i in indices:
            covariance[i, i] += self.band_variances_m2[self.band_index(signals[i])]
        covariance = (covariance + covariance.T) / 2
        try:
            np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("quality forecast covariance is not positive definite") from exc
        return covariance


def normalize_gnss_signal_quality_model(
    model: GNSSSignalQualityModel | Mapping[str, Any] | None,
) -> GNSSSignalQualityModel | None:
    """Normalize the optional model while preserving the default path."""
    if model is None or isinstance(model, GNSSSignalQualityModel):
        return model
    if isinstance(model, Mapping):
        return GNSSSignalQualityModel.from_mapping(model)
    raise TypeError("signal_quality_model must be GNSSSignalQualityModel, mapping, or None")
