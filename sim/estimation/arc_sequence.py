"""Sequential conditioning and restart for named planetary orbit estimates.

All epochs use the same study clock. The first six coordinates are inertial
km and km/s. Remaining coordinates have study-defined units. Carry future
random coefficients explicitly when they correlate with earlier intervals.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np

from .arc_calibration import _factor, calibrate_arc
from .arc_fitting import _condition_training
from .covariance import validate_covariance

_STATE = ("x", "y", "z", "vx", "vy", "vz")
_SCHEMA = "oel.arc_posterior.v1"


def _keys(values, label):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"Expected {label} sequence")
    keys = tuple(values)
    if any(not isinstance(k, str) or not k.strip() for k in keys) or len(set(keys)) != len(keys):
        raise ValueError(f"Expected unique nonempty {label}")
    return keys


def _array(value, shape, label):
    result = np.array(value, dtype=float, copy=True)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"Invalid {label}")
    result.setflags(write=False)
    return result


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ArcPosterior:
    """Joint estimate at epoch_s, conditioned through cutoff_s.

    context_id must bind the vehicle, center, frame, time origin, units
    and force/measurement conventions. A checkpoint digest detects changes
    relative to an independently retained value. It is not a signature.
    """

    context_id: str
    epoch_s: float
    names: tuple[str, ...]
    values: np.ndarray
    covariance: np.ndarray
    cutoff_s: float | None = None
    sample_ids: tuple[str, ...] = ()
    pass_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.context_id, str) or not self.context_id.strip():
            raise ValueError("Missing estimate context")
        for field in ("names", "sample_ids", "pass_ids"):
            object.__setattr__(self, field, _keys(getattr(self, field), field))
        if self.names[:6] != _STATE:
            raise ValueError("Expected Cartesian state first")
        if bool(self.sample_ids) != bool(self.pass_ids) or len(self.pass_ids) > len(self.sample_ids):
            raise ValueError("Inconsistent training ledger")
        epoch = float(self.epoch_s)
        cutoff = epoch if self.cutoff_s is None else float(self.cutoff_s)
        if not np.isfinite([epoch, cutoff]).all() or cutoff < epoch:
            raise ValueError("Invalid epoch or training cutoff")
        n = len(self.names)
        object.__setattr__(self, "epoch_s", epoch)
        object.__setattr__(self, "cutoff_s", cutoff)
        object.__setattr__(self, "values", _array(self.values, (n,), "estimate"))
        cov = validate_covariance(self.covariance, n, name="joint estimate")
        object.__setattr__(self, "covariance", _array(cov, (n, n), "covariance"))

    def checkpoint(self):
        """Return a JSON-ready snapshot and a content digest to retain separately."""
        data = dict(
            schema=_SCHEMA,
            context_id=self.context_id,
            epoch_s=self.epoch_s,
            cutoff_s=self.cutoff_s,
            names=list(self.names),
            values=self.values.tolist(),
            covariance=self.covariance.tolist(),
            sample_ids=list(self.sample_ids),
            pass_ids=list(self.pass_ids),
        )
        return data, _digest(data)

    @classmethod
    def restore(cls, data, *, context_id, expected_digest):
        if _digest(data) != expected_digest or data.get("schema") != _SCHEMA or data.get("context_id") != context_id:
            raise ValueError("Checkpoint digest, schema or context mismatch")
        return cls(**{k: v for k, v in data.items() if k != "schema"})

    def condition_pass(
        self,
        *,
        pass_id,
        sample_ids,
        starts_s,
        stops_s,
        cutoff_s,
        names,
        observed,
        computed,
        design,
        sigma=None,
        noise_covariance=None,
        linearization=None,
        huber_scale=None,
        max_reweights=15,
        weight_tolerance_sigma=1e-5,
    ):
        """Apply one independent training block, returning a new immutable estimate.

        Rows in a pass may be simultaneous. Count intervals may touch the
        previous cutoff but may not straddle it. Express dependence across
        passes through named latent parameters. For nonlinear corrections
        repeatedly call on the same original prior with updated linearization
        and recomputed ONP values. Retain only the converged result.
        """
        ids = _keys(sample_ids, "sample IDs")
        if not ids or set(ids).intersection(self.sample_ids):
            raise ValueError("Empty or previously assimilated training data")
        passes = _keys((*self.pass_ids, pass_id), "pass IDs")
        starts = _array(starts_s, (len(ids),), "count starts")
        stops = _array(stops_s, (len(ids),), "count stops")
        if (
            not np.isfinite(cutoff_s)
            or min(starts) < self.cutoff_s
            or min(stops) <= self.cutoff_s
            or np.any(starts > stops)
            or max(stops) > cutoff_s
        ):
            raise ValueError("Count violates pass chronology or cutoff")
        if tuple(names) != self.names or np.shape(observed) != (len(ids),):
            raise ValueError("Pass identities or parameter order disagree")
        trial = self.values if linearization is None else linearization
        args = (self.names, trial, self.values, self.covariance, observed, computed, design)
        if huber_scale is None:
            fit = calibrate_arc(*args, sigma=sigma, noise_covariance=noise_covariance)
        else:
            if (
                sigma is None
                or noise_covariance is not None
                or not np.isfinite(weight_tolerance_sigma)
                or weight_tolerance_sigma <= 0
                or type(max_reweights) is not int
                or max_reweights < 1
            ):
                raise ValueError("Huber weighting requires independent sigmas and positive iteration controls")
            noise = np.broadcast_to(np.asarray(sigma, dtype=float), (len(ids),))
            fit, stable = _condition_training(args, noise, huber_scale, max_reweights, weight_tolerance_sigma)
            if not stable:
                raise ValueError("Pass weights did not converge")
        return replace(
            self,
            values=fit.values,
            covariance=fit.covariance,
            cutoff_s=cutoff_s,
            sample_ids=self.sample_ids + ids,
            pass_ids=passes,
        )

    def advance(
        self, *, epoch_s, input_names, output_names, predicted, transition, process_covariance=None, linearization=None
    ):
        """Transport the complete posterior through a supplied ONP-based map.

        Use a rectangular transition to retire a completed execution error
        or introduce new interval coefficients. Add only independent noise
        generated after the input state. An optional linearization identifies
        the point at which the supplied map and derivative were evaluated.
        """
        if not np.isfinite(epoch_s) or epoch_s < self.cutoff_s or epoch_s <= self.epoch_s:
            raise ValueError("Cannot advance to an earlier or overlapping epoch")
        if tuple(input_names) != self.names:
            raise ValueError("Transition parameter order mismatch")
        names = _keys(output_names, "output names")
        m, n = len(names), len(self.names)
        f = _array(transition, (m, n), "transition")
        trial = self.values if linearization is None else _array(linearization, (n,), "linearization")
        values = _array(predicted, (m,), "prediction") + f @ (self.values - trial)
        root = f @ _factor(self.covariance)
        covariance = root @ root.T
        if process_covariance is not None:
            covariance += validate_covariance(process_covariance, m, name="independent process")
        return replace(self, epoch_s=epoch_s, cutoff_s=epoch_s, names=names, values=values, covariance=covariance)

    def advance_history(self, history, elapsed_s, *, linearization=None, retire=(), process_covariance=None):
        """Use an ArcHistory starting at epoch_s and retain all unretired parameters.

        history.names is a subset of this estimate, in its own order.
        Extra columns such as station biases persist without entering ONP.
        The history must be evaluated at the given linearization, or at the
        posterior mean when omitted.
        """
        columns = _keys(history.names, "history names")
        drop = _keys(retire, "retired names")
        if columns[:6] != _STATE or not set(columns) <= set(self.names) or not set(drop) <= set(self.names[6:]):
            raise ValueError("Unknown history or retired parameters")
        if history.times_s[0] != 0 or not 0 < elapsed_s <= history.times_s[-1]:
            raise ValueError("Epoch outside ONP history")
        trial = self.values if linearization is None else _array(linearization, self.values.shape, "linearization")
        if not np.array_equal(history.states[0], trial[:6]):
            raise ValueError("Inconsistent ONP starting state")
        keep = [i for i, k in enumerate(self.names) if k not in drop]
        transition = np.eye(len(self.names))[keep]
        transition[:6] = 0
        transition[:6, [self.names.index(k) for k in columns]] = _array(
            history.partials_at(elapsed_s), (6, len(columns)), "ONP partials"
        )
        y = trial[keep].copy()
        y[:6] = history.state_at(elapsed_s)
        return self.advance(
            epoch_s=self.epoch_s + elapsed_s,
            input_names=self.names,
            output_names=[self.names[i] for i in keep],
            predicted=y,
            transition=transition,
            linearization=trial,
            process_covariance=process_covariance,
        )
