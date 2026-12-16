"""Probability regions for a frozen, correlated measurement prediction.

One draw of the scale applies to the entire block. This is distinct from
assigning independent Student t errors to the individual components.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.stats import chi2, f

from .covariance import validate_covariance
from .forecast_verification import score_correlated_innovations


@dataclass(frozen=True)
class StudentTPrediction:
    """Multivariate Student t with shape equal to a fixed multiple of the base covariance."""

    nu: float
    shape_multiplier: float

    def __post_init__(self):
        for key, lower in (("nu", 2), ("shape_multiplier", 0)):
            value = getattr(self, key)
            if isinstance(value, (str, bool)) or not np.isscalar(value) or not isfinite(value) or value <= lower:
                raise ValueError(f"{key} must be finite and greater than {lower}")
        if not isfinite(self.covariance_multiplier):
            raise ValueError("nonfinite Student t covariance multiplier")

    @property
    def covariance_multiplier(self):
        return float(self.shape_multiplier * (self.nu / (self.nu - 2)))

    def covariance(self, base):
        """Return the actual second moment about the predicted mean."""
        c = np.asarray(base, dtype=float)
        if c.ndim != 2 or not len(c):
            raise ValueError("a square prediction covariance is required")
        return validate_covariance(c * self.covariance_multiplier, len(c))

    def squared_radius(self, probability, dimension):
        """Quantile of the squared Mahalanobis radius in *base* covariance units."""
        if not (0 < probability < 1) or type(dimension) is not int or dimension < 1:
            raise ValueError("expected a probability in (0, 1) and a positive integer dimension")
        return float(self.shape_multiplier * dimension * f.ppf(probability, dimension, self.nu))

    def tails(self, q, dimension):
        """Lower and upper probabilities of the observed base quadratic form."""
        if not isfinite(q) or q < 0 or type(dimension) is not int or dimension < 1:
            raise ValueError("invalid squared radius or dimension")
        x = q / (dimension * self.shape_multiplier)
        return float(f.cdf(x, dimension, self.nu)), float(f.sf(x, dimension, self.nu))

    def gaussian_equivalent(self, q, dimension):
        lower, upper = self.tails(q, dimension)
        mapped = chi2.ppf(lower, dimension) if lower <= 0.5 else chi2.isf(upper, dimension)
        if not isfinite(mapped):
            raise ValueError("nonfinite probability transform")
        return float(mapped)


def score_prediction(*, innovations, joint_covariance, sample_ids, arc_id, model: StudentTPrediction | None = None):
    """Score one withheld vector against its original forecast and optional frozen law.

    The baseline must be supplied exactly once. A Student t prediction
    changes covariance and containment without changing the point estimate.
    """
    if model is not None and not isinstance(model, StudentTPrediction):
        raise ValueError("expected StudentTPrediction or None")
    result = score_correlated_innovations(innovations, joint_covariance, sample_ids=sample_ids, arc_id=arc_id)
    q, d = result["joint_nis"], result["dof"]
    result["base_quadratic_form"] = q
    result["distribution"] = "gaussian"
    result["covariance_multiplier"] = 1.0
    if model is not None:
        scale = model.covariance_multiplier
        lower, upper = model.tails(q, d)
        result.update(
            distribution="student_t",
            nu=model.nu,
            shape_multiplier=model.shape_multiplier,
            covariance_multiplier=scale,
            joint_nis=q / scale,
            nis_per_dof=q / (d * scale),
            lower_tail_probability=lower,
            upper_tail_probability=upper,
            two_sided_p=2 * min(lower, upper),
        )
        for key in ("marginal_z", "whitened_innovations"):
            result[key] = (np.asarray(result[key]) / np.sqrt(scale)).tolist()
    result["containment"] = []
    for n in (1, 2, 3):
        probability = float(chi2.cdf(n * n, 1))
        limit = float(chi2.ppf(probability, d)) if model is None else model.squared_radius(probability, d)
        result["containment"].append(
            dict(probability=probability, nis_limit=limit / result["covariance_multiplier"], inside=q <= limit)
        )
    return result
