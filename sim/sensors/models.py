from __future__ import annotations

import math
from dataclasses import dataclass, field
from operator import is_

import numpy as np

from sim.core.interfaces import SensorModel
from sim.core.models import Measurement, StateTruth
from sim.sensors.access import AccessModel, _cadence_due


def _noise_vector(value: object, field_name: str, *, allow_empty: bool) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be a one-dimensional finite numeric vector.") from exc
    if vector.ndim != 1 or (not allow_empty and vector.size == 0) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{field_name} must be a one-dimensional finite numeric vector.")
    return np.array(vector, dtype=float, copy=True)


@dataclass
class SensorNoiseConfig:
    sigma: np.ndarray
    bias: np.ndarray = field(default_factory=lambda: np.zeros(0))
    dropout_prob: float = 0.0
    latency_s: float = 0.0

    def __post_init__(self) -> None:
        sigma = _noise_vector(self.sigma, "sigma", allow_empty=False)
        bias = _noise_vector(self.bias, "bias", allow_empty=True)
        if np.any(sigma < 0.0):
            raise ValueError("sigma must be nonnegative.")
        if isinstance(self.dropout_prob, (bool, np.bool_)):
            raise ValueError("dropout_prob must be finite within [0, 1].")
        dropout = float(self.dropout_prob)
        if not np.isfinite(dropout) or not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout_prob must be finite within [0, 1].")
        if isinstance(self.latency_s, (bool, np.bool_)):
            raise ValueError("latency_s must be finite and nonnegative.")
        latency = float(self.latency_s)
        if not np.isfinite(latency) or latency < 0.0:
            raise ValueError("latency_s must be finite and nonnegative.")
        self.sigma = sigma
        self.bias = bias
        self.dropout_prob = dropout
        self.latency_s = latency


def _reduce_sensor(self, protocol):
    """Exclude transient checks from copies and pickles, preserving subclass state."""
    reduced = object.__reduce_ex__(self, protocol)
    if type(self) is not OwnStateSensor and type(self) is not RelativeSensor:
        return reduced
    if "_ordered_samples" not in vars(self):
        return reduced
    state = reduced[2].copy()
    state.pop("_ordered_samples")
    return (*reduced[:2], state, *reduced[3:])


def _ordered_samples(sensor, queue) -> bool:
    """Prove a constant-delay, nondecreasing run of nonnegative float times."""
    if type(sensor) is not OwnStateSensor and type(sensor) is not RelativeSensor:
        return False
    if type(queue) is not list or len(queue) < 2:
        return False
    known = vars(sensor).get("_ordered_samples", ())
    # A plain list may be shared, restored, or edited between any two calls.
    # Reuse only exact immutable tuples, without comparing their NumPy vectors.
    if len(known) > len(queue) or not all(map(is_, known, queue)):
        vars(sensor).pop("_ordered_samples", None)
        known = ()
    previous = known[-1][1] if known else 0.0
    delay = known[0][0] if known else None
    for i in range(len(known), len(queue)):
        item = queue[i]
        if type(item) is not tuple or len(item) != 3:
            return False
        latency_s, sample_t, _ = item
        if (
            type(latency_s) is not float or not 0.0 <= latency_s < math.inf
            or type(sample_t) is not float or not previous <= sample_t < math.inf
            or (delay is not None and latency_s != delay)
        ):
            return False
        previous, delay = sample_t, latency_s
    if len(known) != len(queue):
        sensor._ordered_samples = tuple(queue)
    return True


def _deliver_ready(
    queue: list[tuple[float, float, np.ndarray]], t_s: float, *, sensor=None
) -> Measurement | None:
    if type(queue) is list and not queue and (type(sensor) is OwnStateSensor or type(sensor) is RelativeSensor):
        vars(sensor).pop("_ordered_samples", None)
    for i, (latency_s, sample_t, vector) in enumerate(queue):
        if _cadence_due(t_s, sample_t, latency_s):
            queue.pop(i)
            if type(sensor) is OwnStateSensor or type(sensor) is RelativeSensor:
                known = vars(sensor).pop("_ordered_samples", None)
                if known and i == 0 and len(known) > 1 and type(queue) is list and queue:
                    sensor._ordered_samples = known[1:]
            return Measurement(vector=vector, t_s=sample_t)
        if (
            i == 0 and type(t_s) is float and type(sample_t) is float
            and type(latency_s) is float and _ordered_samples(sensor, queue)
        ):
            # Later samples have no more elapsed time. For samples before
            # t_s, the ordinary tolerance is identical because their ULPs
            # are bounded by ulp(t_s). The extra endpoint allowance can
            # grow, but never beyond that ULP. Scan inside that boundary.
            if t_s <= sample_t or latency_s - (t_s - sample_t) >= math.ulp(t_s):
                break
    return None


def _submit_sample(
    queue: list[tuple[float, float, np.ndarray]], vector: np.ndarray, t_s: float, latency_s: float, *, sensor=None
) -> Measurement | None:
    if latency_s == 0.0 and not queue:
        if type(sensor) is OwnStateSensor or type(sensor) is RelativeSensor:
            vars(sensor).pop("_ordered_samples", None)
        return Measurement(vector=vector, t_s=t_s)
    # Keep the original interval. Recovering it from a rounded absolute
    # deadline can add a clock step at long epochs.
    queue.append((latency_s, t_s, vector))
    return _deliver_ready(queue, t_s, sensor=sensor)


@dataclass
class OwnStateSensor(SensorModel):
    noise: SensorNoiseConfig
    rng: np.random.Generator
    access_model: AccessModel | None = None
    _latency_queue: list[tuple[float, float, np.ndarray]] = field(default_factory=list)

    __reduce_ex__ = _reduce_sensor

    def measure(self, truth: StateTruth, env: dict, t_s: float) -> Measurement | None:
        if self.access_model is not None and not self.access_model.can_update(
            truth.position_eci_km, truth.position_eci_km, t_s
        ):
            return _deliver_ready(self._latency_queue, t_s, sensor=self)
        if self.rng.random() < self.noise.dropout_prob:
            return _deliver_ready(self._latency_queue, t_s, sensor=self)

        x = np.hstack((truth.position_eci_km, truth.velocity_eci_km_s))
        bias = self._bias(len(x))
        sigma = self._sigma(len(x))
        z = x + bias + self.rng.normal(0.0, sigma, size=len(x))

        return _submit_sample(self._latency_queue, z, t_s, self.noise.latency_s, sensor=self)

    def _sigma(self, n: int) -> np.ndarray:
        if self.noise.sigma.size == n:
            return self.noise.sigma
        return np.full(n, float(self.noise.sigma[0]))

    def _bias(self, n: int) -> np.ndarray:
        if self.noise.bias.size == n:
            return self.noise.bias
        if self.noise.bias.size == 0:
            return np.zeros(n)
        return np.full(n, float(self.noise.bias[0]))


@dataclass
class RelativeSensor(SensorModel):
    target_id: str
    mode: str
    noise: SensorNoiseConfig
    rng: np.random.Generator
    access_model: AccessModel | None = None
    _latency_queue: list[tuple[float, float, np.ndarray]] = field(default_factory=list, init=False)

    __reduce_ex__ = _reduce_sensor

    def measure(self, truth: StateTruth, env: dict, t_s: float) -> Measurement | None:
        world = env.get("world_truth", {})
        target = world.get(self.target_id)
        if target is None:
            return _deliver_ready(self._latency_queue, t_s, sensor=self)

        if self.access_model is not None and not self.access_model.can_update(
            truth.position_eci_km, target.position_eci_km, t_s
        ):
            return _deliver_ready(self._latency_queue, t_s, sensor=self)
        if self.rng.random() < self.noise.dropout_prob:
            return _deliver_ready(self._latency_queue, t_s, sensor=self)

        rel_r = target.position_eci_km - truth.position_eci_km
        rel_v = target.velocity_eci_km_s - truth.velocity_eci_km_s
        rng_km = np.linalg.norm(rel_r)
        if rng_km == 0.0:
            los = np.zeros(3)
        else:
            los = rel_r / rng_km

        if self.mode == "angle_only":
            az = np.arctan2(los[1], los[0])
            el = np.arcsin(np.clip(los[2], -1.0, 1.0))
            z = np.array([az, el])
        elif self.mode == "range":
            z = np.array([rng_km])
        elif self.mode == "range_rate":
            rr = 0.0 if rng_km == 0.0 else np.dot(rel_v, los)
            z = np.array([rng_km, rr])
        else:
            raise ValueError(f"unsupported relative sensor mode: {self.mode}")

        sigma = self._sigma(len(z))
        bias = self._bias(len(z))
        z = z + bias + self.rng.normal(0.0, sigma, size=len(z))
        return _submit_sample(self._latency_queue, z, t_s, self.noise.latency_s, sensor=self)

    def _sigma(self, n: int) -> np.ndarray:
        if self.noise.sigma.size == n:
            return self.noise.sigma
        return np.full(n, float(self.noise.sigma[0]))

    def _bias(self, n: int) -> np.ndarray:
        if self.noise.bias.size == n:
            return self.noise.bias
        if self.noise.bias.size == 0:
            return np.zeros(n)
        return np.full(n, float(self.noise.bias[0]))
