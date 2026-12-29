"""Common deep-space radio and optical observation geometry.

This module is deliberately a thin observation layer around the numerical
state providers.  It does not propagate an object or silently transform a
state: every endpoint is supplied in one explicitly declared inertial frame
and time scale.  The layer owns signal-event shooting, coverage checks,
multi-leg path bookkeeping, correction provenance, count integration and the
small optical-coordinate conversions needed by the OD adapters.

The geometric model is intentionally conservative.  A correction is either
explicitly applied, explicitly pre-applied by the source data, or explicitly
excluded.  Constant applied propagation corrections are represented as path
delays; endpoint clocks and transponder delays are represented as event-time
offsets.  More detailed media and clock models can be attached by supplying a
time-varying endpoint or a future correction owner without changing this
contract.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import asin, atan2, pi
from typing import Any

import numpy as np

from .od_dynamics import _seconds
from .od_geometry import C, SignalEndpoint

_CORRECTION_NAMES = ("clock", "transponder", "propagation", "relativistic", "plasma")
_CORRECTION_STATUSES = {
    "applied",
    "model",
    "modeled",
    "modelled",
    "preapplied",
    "pre-applied",
    "excluded",
    "unmodeled",
    "unmodelled",
    "none",
    "not_applied",
}


@dataclass(frozen=True)
class ShapiroBody:
    """One point-mass body used for a first-order signal-delay correction.

    ``center`` must provide the body's barycentric state in the same frame and
    time scale as the radio endpoints.  The returned delay is an equivalent
    one-way path time and is added independently on every signal leg.
    """

    name: str
    mu_km3_s2: float
    center: DeepSpaceEndpoint

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        mu = float(self.mu_km3_s2)
        if not name:
            raise ValueError("Shapiro body name must be non-empty")
        if not np.isfinite(mu) or mu < 0.0:
            raise ValueError("Shapiro body GM must be finite and non-negative")
        if not isinstance(self.center, DeepSpaceEndpoint):
            raise ValueError("Shapiro body center must be a DeepSpaceEndpoint")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "mu_km3_s2", mu)


def shapiro_delay_s(
    emitter_km: Sequence[float],
    receiver_km: Sequence[float],
    center_km: Sequence[float],
    *,
    mu_km3_s2: float,
) -> float:
    """Return the first-order point-mass Shapiro delay for one signal leg.

    The endpoints and body center are Cartesian kilometers in one inertial
    frame.  The result is seconds.  This is a signal-propagation correction,
    separate from relativistic acceleration and from a station clock offset.
    """

    emitter = _finite_vector(emitter_km, (3,), "Shapiro emitter must be a finite three-vector")
    receiver = _finite_vector(receiver_km, (3,), "Shapiro receiver must be a finite three-vector")
    center = _finite_vector(center_km, (3,), "Shapiro center must be a finite three-vector")
    mu = float(mu_km3_s2)
    if not np.isfinite(mu) or mu < 0.0:
        raise ValueError("Shapiro body GM must be finite and non-negative")
    r1 = float(np.linalg.norm(emitter - center))
    r2 = float(np.linalg.norm(receiver - center))
    distance = float(np.linalg.norm(receiver - emitter))
    denominator = r1 + r2 - distance
    numerator = r1 + r2 + distance
    if min(r1, r2, distance, denominator) <= 0.0 or numerator <= 0.0:
        raise ValueError("Shapiro path has singular body-centered geometry")
    return float(2.0 * mu / C**3 * np.log(numerator / denominator))


@dataclass(frozen=True)
class PhaseCenterCorrection:
    """A fixed body-frame or inertial phase-center offset.

    ``rotation_at`` maps the supplied offset into the common inertial frame.
    It may return a 3x3 rotation matrix or ``(rotation, rotation_rate)`` where
    the latter is used to obtain the phase-center velocity.  The endpoint
    wrapper below records this correction in its source receipt.
    """

    offset_km: np.ndarray
    frame: str = "inertial"
    rotation_at: Callable[[float], Any] | None = None
    source: str = "caller"

    def __post_init__(self) -> None:
        offset = _freeze_array(self.offset_km, (3,), "Phase-center offset must be a finite three-vector")
        frame = str(self.frame).strip().lower()
        if frame not in {"inertial", "body"}:
            raise ValueError("Phase-center frame must be inertial or body")
        if frame == "body" and self.rotation_at is None:
            raise ValueError("Body-frame phase centers require rotation_at")
        object.__setattr__(self, "offset_km", offset)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "source", str(self.source).strip() or "caller")

    def at(self, t_s: float) -> tuple[np.ndarray, np.ndarray]:
        offset = self.offset_km
        velocity = np.zeros(3)
        if self.frame == "body":
            value = self.rotation_at(_seconds(t_s))
            if isinstance(value, tuple) and len(value) == 2:
                rotation, rotation_rate = value
                rotation_rate = _finite_vector(rotation_rate, (3, 3), "Phase-center rotation rate must be finite")
            else:
                rotation, rotation_rate = value, np.zeros((3, 3))
            rotation = _finite_vector(rotation, (3, 3), "Phase-center rotation must be finite")
            if not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0.0, atol=2.0e-8):
                raise ValueError("Phase-center rotation must be orthonormal")
            offset = rotation @ offset
            velocity = rotation_rate @ self.offset_km
        return np.asarray(offset, dtype=float), np.asarray(velocity, dtype=float)


def with_phase_center(
    endpoint: DeepSpaceEndpoint,
    offset_km: Sequence[float] | np.ndarray,
    *,
    frame: str = "inertial",
    rotation_at: Callable[[float], Any] | None = None,
    name: str | None = None,
    source: str = "caller",
) -> DeepSpaceEndpoint:
    """Return an endpoint whose state is measured at a phase center.

    The original endpoint remains unchanged.  Position and velocity are both
    shifted when a body-frame rotation-rate callback is supplied.  The helper
    refuses a body-frame offset without an explicit attitude transform.
    """

    if not isinstance(endpoint, DeepSpaceEndpoint):
        raise ValueError("with_phase_center requires a DeepSpaceEndpoint")
    correction = PhaseCenterCorrection(np.asarray(offset_km, dtype=float), frame, rotation_at, source)

    def state_at(t_s: float) -> np.ndarray:
        state = endpoint.at(t_s).copy()
        offset, velocity = correction.at(t_s)
        state[:3] += offset
        state[3:] += velocity
        return state

    return DeepSpaceEndpoint(
        name or f"{endpoint.name}:phase-center",
        endpoint.frame,
        endpoint.origin,
        endpoint.time_scale,
        endpoint.coverage_s,
        state_at,
        endpoint.partials_at,
        f"{endpoint.source};phase_center={correction.source}",
    )


def _finite_vector(value: Any, shape: tuple[int, ...], message: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(message)
    return array


def _freeze_array(value: Any, shape: tuple[int, ...], message: str) -> np.ndarray:
    array = _finite_vector(value, shape, message).copy()
    array.flags.writeable = False
    return array


def _decimal_float(value: float) -> Decimal:
    """Convert a finite float without a second rounding through decimal text."""

    value = float(value)
    if not np.isfinite(value):
        raise ValueError("Expected a finite value for compensated arithmetic")
    return Decimal.from_float(value)


def _decimal_norm(vector: np.ndarray) -> Decimal:
    values = _finite_vector(vector, (3,), "Expected a finite Cartesian vector")
    with localcontext() as context:
        context.prec = 60
        squared = sum((_decimal_float(component) ** 2 for component in values), Decimal(0))
        return squared.sqrt()


def _compensated_epoch_sum(origin_tdb_s: float, offset_s: float) -> tuple[float, float]:
    """Return a rounded epoch and the residual lost by its binary64 sum.

    The two-sum residual is useful when an absolute ephemeris epoch is much
    larger than a local signal-event offset.  The residual is exact for the
    finite binary64 operands under the usual round-to-nearest arithmetic.
    """

    epoch = origin_tdb_s + offset_s
    if not np.isfinite(epoch):
        raise ValueError("Absolute ephemeris epoch must be finite")
    virtual_offset = epoch - origin_tdb_s
    residual = (origin_tdb_s - (epoch - virtual_offset)) + (offset_s - virtual_offset)
    return float(epoch), float(residual)


def sample_ephemeris_state(
    state_at: Callable[[float], Sequence[float]],
    origin_tdb_s: float,
    offset_s: float,
) -> np.ndarray:
    """Sample a smooth absolute-epoch state without losing a local offset.

    ``state_at`` receives the representable binary64 epoch nearest to
    ``origin_tdb_s + offset_s`` and must return a finite Cartesian six-state
    in the caller's units.  The addition is evaluated with a two-sum residual.
    When the local offset is below one absolute-epoch ulp, the returned
    position is corrected to first order with the sampled velocity.  This
    preserves local light-time event precision for smooth providers such as
    ephemeris kernels.  The velocity is left unchanged, and no acceleration
    model is inferred, so callers should use this helper only over offsets for
    which a first-order state expansion is adequate.  The callback remains
    responsible for frame, time-scale, and coverage semantics.
    """

    if not callable(state_at):
        raise ValueError("state_at must be callable")
    origin = _seconds(origin_tdb_s)
    offset = _seconds(offset_s)
    epoch, residual = _compensated_epoch_sum(origin, offset)
    state = _finite_vector(state_at(epoch), (6,), "Ephemeris state must be a finite six-state").copy()
    if residual:
        state[:3] += residual * state[3:]
        if not np.isfinite(state).all():
            raise ValueError("Compensated ephemeris state must remain finite")
    return state


@dataclass(frozen=True)
class CorrectionTerm:
    """One named correction with explicit provenance and status.

    ``delay_s`` is a signed endpoint-clock offset for ``clock`` and a
    non-negative delay for the other terms.  ``preapplied`` and ``excluded``
    terms must have zero delay: retaining a numerical value while declaring
    that it is not to be applied would make double-correction audits
    ambiguous.
    """

    name: str
    status: str
    delay_s: float = 0.0
    source: str = "caller"

    def __post_init__(self) -> None:
        name = str(self.name).strip().lower()
        if name not in _CORRECTION_NAMES:
            raise ValueError(f"Unknown deep-space correction {self.name!r}")
        status = str(self.status).strip().lower()
        if status not in _CORRECTION_STATUSES:
            raise ValueError("Correction status must be applied, preapplied, or excluded")
        if status in {"model", "modeled", "modelled"}:
            status = "applied"
        elif status in {"pre-applied"}:
            status = "preapplied"
        elif status in {"unmodeled", "unmodelled", "none", "not_applied"}:
            status = "excluded"
        delay = _seconds(self.delay_s)
        if name != "clock" and delay < 0.0:
            raise ValueError(f"{name} correction delay must be non-negative")
        if status != "applied" and delay != 0.0:
            raise ValueError(f"{name} correction delay is ambiguous when status is {status}")
        source = str(self.source).strip()
        if not source:
            raise ValueError("Correction source must be non-empty")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "delay_s", delay)
        object.__setattr__(self, "source", source)


@dataclass(frozen=True)
class CorrectionLedger:
    """Complete, auditable status for all correction families."""

    terms: tuple[CorrectionTerm, ...]

    def __post_init__(self) -> None:
        terms = tuple(self.terms)
        if len(terms) != len(_CORRECTION_NAMES):
            raise ValueError("Deep-space corrections must state every correction family")
        if any(not isinstance(term, CorrectionTerm) for term in terms):
            raise ValueError("Correction ledger terms must be CorrectionTerm values")
        names = tuple(term.name for term in terms)
        if set(names) != set(_CORRECTION_NAMES) or len(set(names)) != len(names):
            raise ValueError("Deep-space corrections must contain each family exactly once")
        object.__setattr__(self, "terms", tuple(sorted(terms, key=lambda term: term.name)))

    @classmethod
    def none(cls) -> CorrectionLedger:
        """Return an explicit no-correction ledger."""

        return cls(tuple(CorrectionTerm(name, "excluded") for name in _CORRECTION_NAMES))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | CorrectionLedger | None) -> CorrectionLedger:
        if value is None:
            return cls.none()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ValueError("corrections must be a complete mapping or CorrectionLedger")
        normalized_keys = tuple(str(key).strip().lower() for key in value)
        if len(set(normalized_keys)) != len(normalized_keys):
            raise ValueError("Deep-space corrections must contain each family exactly once")
        missing = set(_CORRECTION_NAMES) - set(normalized_keys)
        extra = set(normalized_keys) - set(_CORRECTION_NAMES)
        if missing or extra:
            raise ValueError(
                "Correction status is ambiguous; provide exactly clock, transponder, "
                "propagation, relativistic, and plasma"
            )
        terms: list[CorrectionTerm] = []
        for name in _CORRECTION_NAMES:
            key = name if name in value else next(key for key in value if str(key).strip().lower() == name)
            raw = value[key]
            if isinstance(raw, CorrectionTerm):
                term = raw
                if term.name != name:
                    raise ValueError(f"Correction key {name!r} disagrees with term name")
            elif isinstance(raw, Mapping):
                if "status" not in raw:
                    raise ValueError(f"Correction {name!r} requires explicit status")
                term = CorrectionTerm(
                    name,
                    raw["status"],
                    raw.get("delay_s", 0.0),
                    raw.get("source", "caller"),
                )
            elif isinstance(raw, str):
                term = CorrectionTerm(name, raw)
            else:
                raise ValueError(f"Correction {name!r} requires a status, not an unlabelled value")
            terms.append(term)
        return cls(tuple(terms))

    def term(self, name: str) -> CorrectionTerm:
        name = str(name).strip().lower()
        for term in self.terms:
            if term.name == name:
                return term
        raise KeyError(name)

    @property
    def clock_offset_s(self) -> float:
        term = self.term("clock")
        return term.delay_s if term.status == "applied" else 0.0

    @property
    def transponder_delay_s(self) -> float:
        term = self.term("transponder")
        return term.delay_s if term.status == "applied" else 0.0

    @property
    def path_delay_s(self) -> float:
        return sum(
            term.delay_s
            for term in self.terms
            if term.status == "applied" and term.name in {"propagation", "relativistic", "plasma"}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            term.name: {
                "status": term.status,
                "delay_s": term.delay_s,
                "source": term.source,
            }
            for term in self.terms
        }


@dataclass(frozen=True)
class LegDelayCorrection:
    """A signed, time-varying correction applied to each solved signal leg.

    The callback receives the transmitter and receiver names, trial event
    epochs, and endpoint states in the common inertial frame.  Positive values
    delay the signal.  Negative values represent a phase advance or a signed
    media correction.  The callback must return seconds and remain finite.

    Set initialize_geometric for domain-limited corrections such as a limb
    delay. The solver then converges the geometric leg with any fixed delay
    before invoking time-dependent corrections. Both stages count against
    max_iterations. The final leg always includes the requested corrections.
    """

    name: str
    callback: Callable[[str, str, float, float, np.ndarray, np.ndarray], float]
    source: str = "caller"
    initialize_geometric: bool = False

    def __post_init__(self) -> None:
        if type(self.initialize_geometric) is not bool:
            raise ValueError("initialize_geometric must be boolean")
        name = str(self.name).strip()
        source = str(self.source).strip()
        if not name or not callable(self.callback) or not source:
            raise ValueError("Leg delay corrections require name, callback, and source")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "source", source)

    def evaluate(
        self,
        transmitter: str,
        receiver: str,
        transmit_s: float,
        receive_s: float,
        transmitter_state: np.ndarray,
        receiver_state: np.ndarray,
    ) -> float:
        value = float(
            self.callback(
                transmitter,
                receiver,
                transmit_s,
                receive_s,
                transmitter_state.copy(),
                receiver_state.copy(),
            )
        )
        if not np.isfinite(value):
            raise ValueError("Time-varying leg delay must be finite")
        return value


@dataclass(frozen=True)
class DsnRangeUnitCalibration:
    """Explicit DSN sequential-range RU calibration and ambiguity branch.

    ``range_unit_s`` is the round-trip light-time represented by one DSN
    range unit.  It is deliberately supplied by the tracking-data adapter:
    the RU definition depends on the configured uplink band/code and must not
    be inferred from a nominal carrier in the observation layer.  A positive
    ``range_modulus_ru`` requests modulo wrapping; zero records the DSN
    unambiguous convention.  ``ambiguity_count`` is an optional selected
    integer branch; leaving it unset preserves the wrapped observable and
    marks the result ambiguous instead of silently selecting a branch.
    """

    range_unit_s: float
    range_modulus_ru: int | None = None
    ambiguity_count: int | None = None
    source: str = "caller"
    band: str | None = None
    uplink_frequency_hz: float | None = None

    def __post_init__(self) -> None:
        unit = _seconds(self.range_unit_s)
        if unit <= 0.0:
            raise ValueError("DSN range_unit_s must be positive")
        modulus = self.range_modulus_ru
        if modulus is not None:
            if isinstance(modulus, (bool, np.bool_)) or not isinstance(modulus, (int, np.integer)):
                raise ValueError("DSN range_modulus_ru must be an integer")
            modulus = int(modulus)
            if modulus < 0:
                raise ValueError("DSN range_modulus_ru must be non-negative")
        ambiguity = self.ambiguity_count
        if ambiguity is not None:
            if isinstance(ambiguity, (bool, np.bool_)) or not isinstance(ambiguity, (int, np.integer)):
                raise ValueError("DSN ambiguity_count must be an integer")
            ambiguity = int(ambiguity)
            if modulus in (None, 0):
                raise ValueError("DSN ambiguity_count requires range_modulus_ru")
        source = str(self.source).strip()
        if not source:
            raise ValueError("DSN range calibration source must be non-empty")
        band = None if self.band is None else str(self.band).strip().upper()
        if band == "":
            band = None
        frequency = self.uplink_frequency_hz
        if frequency is not None:
            frequency = _seconds(frequency)
            if frequency <= 0.0:
                raise ValueError("DSN uplink_frequency_hz must be positive")
        object.__setattr__(self, "range_unit_s", unit)
        object.__setattr__(self, "range_modulus_ru", modulus)
        object.__setattr__(self, "ambiguity_count", ambiguity)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "band", band)
        object.__setattr__(self, "uplink_frequency_hz", frequency)

    @property
    def ru_seconds(self) -> float:
        """Alias used by DSN data adapters when describing an RU period."""

        return self.range_unit_s

    def resolve(self, raw_ru: float) -> tuple[float, str, float]:
        """Apply modulo and an optional ambiguity branch to a raw RU value."""

        raw = _seconds(raw_ru)
        if self.range_modulus_ru in (None, 0):
            return raw, "unambiguous", raw
        wrapped = float(raw % self.range_modulus_ru)
        if self.ambiguity_count is None:
            return wrapped, "ambiguous", wrapped
        return wrapped + float(self.ambiguity_count * self.range_modulus_ru), "resolved", wrapped

    def to_dict(self) -> dict[str, Any]:
        return {
            "range_unit_s": self.range_unit_s,
            "range_modulus_ru": self.range_modulus_ru,
            "ambiguity_count": self.ambiguity_count,
            "source": self.source,
            "band": self.band,
            "uplink_frequency_hz": self.uplink_frequency_hz,
        }


@dataclass(frozen=True)
class DeepSpaceEndpoint:
    """A state provider in an explicitly common inertial representation.

    ``origin`` identifies the physical reference represented by the state;
    it does not alter the coordinates.  Thus a spacecraft, Earth center, and
    Mars center may be separate endpoints while all remain in SSB/J2000/TDB.
    """

    name: str
    frame: str
    origin: str
    time_scale: str
    coverage_s: tuple[float, float]
    state_at: Callable[[float], Sequence[float]]
    partials_at: Callable[[float], Any] | None = None
    source: str = "caller"

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        frame = str(self.frame).strip()
        origin = str(self.origin).strip()
        scale = str(self.time_scale).strip().upper()
        if not name or not frame or not origin:
            raise ValueError("Deep-space endpoints require name, frame, and origin")
        if "J2000" not in frame:
            raise ValueError("Deep-space endpoints require a J2000 inertial frame")
        if scale not in {"TDB", "TT", "TAI"}:
            raise ValueError("Deep-space endpoint time_scale must be TDB, TT, or TAI")
        frame_scale = frame.rsplit("/", 1)[-1].strip().upper()
        if frame_scale in {"TDB", "TT", "TAI", "UTC", "UT1", "TCG", "TCB", "ET"} and frame_scale != scale:
            raise ValueError("Deep-space endpoint frame and time scale differ")
        if not callable(self.state_at):
            raise ValueError("Deep-space endpoint state_at must be callable")
        try:
            coverage_lower, coverage_upper = self.coverage_s
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid deep-space endpoint coverage") from exc
        lower = _seconds(coverage_lower)
        upper = _seconds(coverage_upper)
        if lower >= upper:
            raise ValueError("Invalid deep-space endpoint coverage")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "time_scale", scale)
        object.__setattr__(self, "coverage_s", (lower, upper))
        object.__setattr__(self, "source", str(self.source).strip() or "caller")

    def at(self, t_s: float) -> np.ndarray:
        t = _seconds(t_s)
        if not self.coverage_s[0] <= t <= self.coverage_s[1]:
            raise ValueError(f"Missing signal coverage for {self.name} at {t:g} s")
        state = _finite_vector(self.state_at(t), (6,), "Deep-space endpoint must return a six-state")
        if np.linalg.norm(state[3:]) >= C:
            raise ValueError(f"Invalid signal endpoint speed for {self.name}")
        return state

    def partials(self, t_s: float, parameter_count: int) -> tuple[np.ndarray, np.ndarray]:
        if parameter_count < 0 or type(parameter_count) is not int:
            raise ValueError("parameter_count must be a non-negative integer")
        if parameter_count == 0:
            return np.zeros((3, 0)), np.zeros((3, 0))
        if self.partials_at is None:
            return np.zeros((3, parameter_count)), np.zeros((3, parameter_count))
        value = np.asarray(self.partials_at(_seconds(t_s)), dtype=float)
        if value.shape == (3, parameter_count):
            position, velocity = value, np.zeros((3, parameter_count))
        elif value.shape == (6, parameter_count):
            position, velocity = value[:3], value[3:]
        else:
            raise ValueError("Deep-space endpoint partials must have shape (3,n) or (6,n)")
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite deep-space endpoint partials")
        return position, velocity

    @classmethod
    def from_signal_endpoint(
        cls,
        endpoint: SignalEndpoint,
        *,
        origin: str = "SSB",
        time_scale: str | None = None,
        source: str = "od_geometry.SignalEndpoint",
    ) -> DeepSpaceEndpoint:
        if not isinstance(endpoint, SignalEndpoint):
            raise ValueError("from_signal_endpoint requires a SignalEndpoint")
        scale = time_scale or (endpoint.frame.rsplit("/", 1)[-1] if "/" in endpoint.frame else "TDB")
        return cls(
            endpoint.name,
            endpoint.frame,
            origin,
            scale,
            endpoint.coverage_s,
            endpoint.state_at,
            endpoint.partials_at,
            source,
        )


def endpoint_from_callable(
    name: str,
    state_at: Callable[[float], Sequence[float]],
    *,
    coverage_s: tuple[float, float],
    origin: str = "SSB",
    frame: str = "SSB/J2000/TDB",
    time_scale: str = "TDB",
    partials_at: Callable[[float], Any] | None = None,
    source: str = "caller",
) -> DeepSpaceEndpoint:
    """Create an endpoint while keeping the common-frame contract explicit."""

    return DeepSpaceEndpoint(
        name,
        frame,
        origin,
        time_scale,
        coverage_s,
        state_at,
        partials_at,
        source,
    )


def validate_deep_space_endpoints(endpoints: Sequence[DeepSpaceEndpoint]) -> tuple[DeepSpaceEndpoint, ...]:
    values = tuple(endpoints)
    if len(values) < 2:
        raise ValueError("A deep-space signal path requires at least two endpoints")
    if any(not isinstance(endpoint, DeepSpaceEndpoint) for endpoint in values):
        raise ValueError("Deep-space signal paths require DeepSpaceEndpoint values")
    if len({endpoint.name for endpoint in values}) != len(values):
        raise ValueError("Deep-space endpoint names must be unique")
    if len({endpoint.frame for endpoint in values}) != 1:
        raise ValueError("Deep-space endpoint frames differ")
    if len({endpoint.time_scale for endpoint in values}) != 1:
        raise ValueError("Deep-space endpoint time scales differ; provide an explicit clock conversion")
    return values


@dataclass(frozen=True)
class DeepSpaceOccultor:
    center: DeepSpaceEndpoint
    radius_km: float
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.center, DeepSpaceEndpoint):
            raise ValueError("Occultor center must be a DeepSpaceEndpoint")
        radius = _seconds(self.radius_km)
        if radius <= 0.0:
            raise ValueError("Occultor radius must be positive")
        object.__setattr__(self, "radius_km", radius)
        object.__setattr__(self, "name", str(self.name or self.center.name))


@dataclass(frozen=True)
class DeepSpaceLeg:
    transmitter: str
    receiver: str
    transmit_s: float
    receive_s: float
    distance_km: float
    sightline: np.ndarray
    delay_s: float
    transmit_time_factor: float
    receive_time_factor: float
    transmit_time_partials: np.ndarray
    distance_partials_km: np.ndarray
    distance_decimal_km: Decimal | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sightline", _freeze_array(self.sightline, (3,), "Invalid leg sightline"))
        object.__setattr__(
            self,
            "transmit_time_partials",
            _freeze_array(
                self.transmit_time_partials,
                (len(self.transmit_time_partials),),
                "Invalid leg event partials",
            ),
        )
        object.__setattr__(
            self,
            "distance_partials_km",
            _freeze_array(
                self.distance_partials_km,
                (len(self.distance_partials_km),),
                "Invalid leg distance partials",
            ),
        )
        decimal_distance = _decimal_float(self.distance_km)
        if self.distance_decimal_km is None:
            decimal_distance = decimal_distance
        elif not isinstance(self.distance_decimal_km, Decimal) or self.distance_decimal_km <= 0:
            raise ValueError("Invalid compensated leg distance")
        else:
            decimal_distance = self.distance_decimal_km
        object.__setattr__(self, "distance_decimal_km", decimal_distance)


@dataclass(frozen=True)
class DeepSpacePath:
    legs: tuple[DeepSpaceLeg, ...]
    reported_receive_s: float
    receive_s: float
    available_s: float
    geometric_km: float
    total_delay_s: float
    turnaround_s: float
    partials_km: dict[str, float]
    corrections: CorrectionLedger
    dynamic_delay: dict[str, str] | None = None

    @property
    def distance_km(self) -> float:
        return self.geometric_km

    @property
    def geometric_decimal_km(self) -> Decimal:
        """Return the geometric path length without float cancellation."""

        with localcontext() as context:
            context.prec = 60
            return sum((leg.distance_decimal_km for leg in self.legs), Decimal(0))

    @property
    def range_rate_km_s(self) -> float:
        return float(self._range_rate_km_s)

    # Dataclasses permit a private computed field without changing the public
    # constructor used by downstream adapters.
    _range_rate_km_s: float = 0.0

    @property
    def event_times_s(self) -> tuple[float, ...]:
        if not self.legs:
            return ()
        # A relay has distinct receive and transmit events when its
        # turnaround is nonzero.  Preserve both while retaining the historic
        # de-duplicated sequence for a zero-delay relay.
        events = [self.legs[0].transmit_s, self.legs[0].receive_s]
        for leg in self.legs[1:]:
            if leg.transmit_s != events[-1]:
                events.append(leg.transmit_s)
            if leg.receive_s != events[-1]:
                events.append(leg.receive_s)
        return tuple(events)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reported_receive_s": self.reported_receive_s,
            "receive_s": self.receive_s,
            "available_s": self.available_s,
            "geometric_km": self.geometric_km,
            "total_delay_s": self.total_delay_s,
            "turnaround_s": self.turnaround_s,
            "range_rate_km_s": self.range_rate_km_s,
            "partials_km": dict(self.partials_km),
            "corrections": self.corrections.to_dict(),
            "dynamic_delay": dict(self.dynamic_delay or {}),
            "legs": [
                {
                    "transmitter": leg.transmitter,
                    "receiver": leg.receiver,
                    "transmit_s": leg.transmit_s,
                    "receive_s": leg.receive_s,
                    "distance_km": leg.distance_km,
                    "distance_decimal_km": str(leg.distance_decimal_km),
                    "delay_s": leg.delay_s,
                }
                for leg in self.legs
            ],
        }


@dataclass(frozen=True)
class DeepSpaceObservation:
    kind: str
    value: float | np.ndarray
    units: str
    path: DeepSpacePath
    partials: dict[str, float]
    direction: np.ndarray | None = None
    right_ascension_rad: float | None = None
    declination_rad: float | None = None
    azimuth_rad: float | None = None
    elevation_rad: float | None = None
    frame_representation: str = "geometric"
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.value, np.ndarray):
            value = _freeze_array(self.value, self.value.shape, "Invalid observation value")
            object.__setattr__(self, "value", value)
        if self.direction is not None:
            object.__setattr__(self, "direction", _freeze_array(self.direction, (3,), "Invalid optical direction"))

    @property
    def range_km(self) -> float:
        return self.path.geometric_km

    @property
    def range_rate_km_s(self) -> float:
        return self.path.range_rate_km_s

    def to_dict(self) -> dict[str, Any]:
        value: Any = self.value.tolist() if isinstance(self.value, np.ndarray) else float(self.value)
        return {
            "kind": self.kind,
            "value": value,
            "units": self.units,
            "range_km": self.range_km,
            "range_rate_km_s": self.range_rate_km_s,
            "direction": None if self.direction is None else self.direction.tolist(),
            "right_ascension_rad": self.right_ascension_rad,
            "declination_rad": self.declination_rad,
            "azimuth_rad": self.azimuth_rad,
            "elevation_rad": self.elevation_rad,
            "frame_representation": self.frame_representation,
            "metadata": dict(self.metadata or {}),
            "path": self.path.to_dict(),
        }


@dataclass(frozen=True)
class StationClockPair:
    """Station clock mappings in seconds with a common coordinate epoch.

    Both offsets are coordinate time minus station time. Evaluate the
    receiver mapping at the station tag and the transmitter mapping at the
    solved coordinate event. They can represent different ground stations.
    """

    receive_offset_s: Callable[[float], float]
    transmit_offset_s: Callable[[float], float]
    source: str

    def __post_init__(self) -> None:
        if not callable(self.receive_offset_s) or not callable(self.transmit_offset_s):
            raise ValueError("Station clocks require two offset functions")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("Station clocks require a source")


@dataclass(frozen=True)
class DopplerCountResult:
    value_hz: float
    cycles_difference: float
    count_start_s: float
    count_stop_s: float
    first: DeepSpaceObservation
    last: DeepSpaceObservation
    station_clock_receipt: dict[str, Any] | None = None
    geometric_partials_hz: np.ndarray | None = None

    def __iter__(self):
        # Match od_geometry.integrated_doppler's convenient tuple contract.
        yield self.value_hz
        yield self.first.path
        yield self.last.path


def _normalise_turnarounds(turnaround_s: float | Sequence[float], relay_count: int) -> tuple[float, ...]:
    if relay_count == 0:
        if isinstance(turnaround_s, Sequence) and not isinstance(turnaround_s, (str, bytes)):
            values = tuple(turnaround_s)
            if values:
                raise ValueError("A one-way path cannot have turnaround delays")
        elif _seconds(turnaround_s) != 0.0:
            raise ValueError("A one-way path cannot have a turnaround delay")
        return ()
    if isinstance(turnaround_s, Sequence) and not isinstance(turnaround_s, (str, bytes)):
        values = tuple(_seconds(value) for value in turnaround_s)
        if len(values) != relay_count:
            raise ValueError("One turnaround delay is required for each relay")
    else:
        value = _seconds(turnaround_s)
        values = (value,) * relay_count
    if any(value < 0.0 for value in values):
        raise ValueError("Turnaround delays must be non-negative")
    return values


def _normalise_occultors(
    occultors: Sequence[DeepSpaceOccultor | tuple[DeepSpaceEndpoint, float]],
    frame: str,
    time_scale: str,
) -> tuple[DeepSpaceOccultor, ...]:
    result: list[DeepSpaceOccultor] = []
    for item in occultors:
        value = item if isinstance(item, DeepSpaceOccultor) else DeepSpaceOccultor(*item)
        if value.center.frame != frame or value.center.time_scale != time_scale:
            raise ValueError("Occultor must use the path's common frame and time scale")
        result.append(value)
    return tuple(result)


def _retarded_leg(
    transmitter: DeepSpaceEndpoint,
    receiver: DeepSpaceEndpoint,
    receive_s: float,
    *,
    delay_s: float,
    delay_at: Callable[[float, float, np.ndarray, np.ndarray], float] | None = None,
    tolerance_s: float,
    max_iterations: int,
    initialize_geometric: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, float, float]:
    tau = delay_s
    initializing = initialize_geometric and delay_at is not None
    receiver_state = receiver.at(receive_s)
    for _ in range(max_iterations):
        transmit_s = receive_s - tau
        transmitter_state = transmitter.at(transmit_s)
        delta = receiver_state[:3] - transmitter_state[:3]
        distance = float(np.linalg.norm(delta))
        if distance <= 0.0 or not np.isfinite(distance):
            raise ValueError("Undefined deep-space signal direction")
        dynamic_delay = (
            0.0
            if initializing or delay_at is None
            else float(delay_at(transmit_s, receive_s, transmitter_state, receiver_state))
        )
        if not np.isfinite(dynamic_delay):
            raise ValueError("Signal path correction must be finite")
        updated = delay_s + dynamic_delay + distance / C
        if updated <= 0.0:
            raise ValueError("Signal path correction makes the light-time non-positive")
        if abs(updated - tau) <= tolerance_s:
            if not initializing:
                return transmit_s, transmitter_state, delta, distance, dynamic_delay
            initializing = False
        tau = updated
    raise ValueError("Deep-space light-time iteration did not converge")


def _segment_clear(
    transmitter_state: np.ndarray,
    receiver_state: np.ndarray,
    transmitter_s: float,
    receiver_s: float,
    occultor: DeepSpaceOccultor,
) -> None:
    center_tx = occultor.center.at(transmitter_s)[:3]
    center_rx = occultor.center.at(receiver_s)[:3]
    start = transmitter_state[:3] - center_tx
    end = receiver_state[:3] - center_rx
    segment = end - start
    length2 = float(segment @ segment)
    fraction = 0.0 if length2 == 0.0 else float(np.clip(-start @ segment / length2, 0.0, 1.0))
    miss_km = float(np.linalg.norm(start + fraction * segment))
    if miss_km < occultor.radius_km:
        raise ValueError(f"Occulted signal by {occultor.name}")


def _solve_path(
    endpoints: Sequence[DeepSpaceEndpoint],
    receive_s: float,
    *,
    available_s: float | None,
    turnaround_s: float | Sequence[float],
    corrections: CorrectionLedger,
    parameters: Sequence[str],
    occultors: Sequence[DeepSpaceOccultor | tuple[DeepSpaceEndpoint, float]],
    shapiro_bodies: Sequence[ShapiroBody],
    leg_delay_correction: LegDelayCorrection | Callable[..., float] | None,
    tolerance_s: float,
    max_iterations: int,
) -> DeepSpacePath:
    values = validate_deep_space_endpoints(endpoints)
    if _seconds(tolerance_s) <= 0.0 or type(max_iterations) is not int or max_iterations <= 0:
        raise ValueError("Invalid deep-space light-time iteration limits")
    names = tuple(str(name) for name in parameters)
    if len(set(names)) != len(names) or any(not name.strip() for name in names):
        raise ValueError("Deep-space parameter names must be unique and non-empty")
    relay_delays = _normalise_turnarounds(turnaround_s, len(values) - 2)
    reported_receive = _seconds(receive_s)
    physical_receive = _seconds(reported_receive + corrections.clock_offset_s)
    if available_s is None:
        available = physical_receive
    else:
        available = _seconds(available_s)
    if available < physical_receive:
        raise ValueError("Deep-space signal availability precedes the physical receive epoch")
    occultor_values = _normalise_occultors(occultors, values[0].frame, values[0].time_scale)
    parameter_count = len(names)
    current_receive = physical_receive
    current_receive_partials = np.zeros(parameter_count)
    current_receive_factor = 1.0
    legs_reverse: list[DeepSpaceLeg] = []
    path_partials = np.zeros(parameter_count)
    range_rate = 0.0
    path_delay = corrections.path_delay_s
    if leg_delay_correction is None:
        dynamic_receipt: dict[str, str] = {}
        media_callback = None
    elif isinstance(leg_delay_correction, LegDelayCorrection):
        dynamic_receipt = {"name": leg_delay_correction.name, "source": leg_delay_correction.source}
        if leg_delay_correction.initialize_geometric:
            dynamic_receipt["initialization"] = "geometric"
        media_callback = leg_delay_correction.evaluate
    elif callable(leg_delay_correction):
        dynamic_receipt = {"name": "callback", "source": "caller"}
        media_callback = leg_delay_correction
    else:
        raise ValueError("leg_delay_correction must be a LegDelayCorrection or callable")
    relay_total = corrections.transponder_delay_s * (len(values) - 2)
    for leg_index in reversed(range(len(values) - 1)):
        transmitter = values[leg_index]
        receiver = values[leg_index + 1]

        def dynamic_delay(
            transmit_s,
            receive_s,
            transmitter_state,
            receiver_state,
            *,
            _transmitter_name=transmitter.name,
            _receiver_name=receiver.name,
        ):
            total = 0.0
            for body in shapiro_bodies:
                if body.center.frame != values[0].frame or body.center.time_scale != values[0].time_scale:
                    raise ValueError("Shapiro body must use the path's common frame and time scale")
                center_tx = body.center.at(transmit_s)[:3]
                center_rx = body.center.at(receive_s)[:3]
                # A body moves during a light-time leg.  The first-order model
                # evaluates the center at each corresponding endpoint epoch.
                total += shapiro_delay_s(
                    transmitter_state[:3],
                    receiver_state[:3],
                    0.5 * (center_tx + center_rx),
                    mu_km3_s2=body.mu_km3_s2,
                )
            if media_callback is not None:
                total += float(
                    media_callback(
                        _transmitter_name,
                        _receiver_name,
                        transmit_s,
                        receive_s,
                        transmitter_state.copy(),
                        receiver_state.copy(),
                    )
                )
            return total

        transmit_s, transmitter_state, delta, distance, dynamic_delay_s = _retarded_leg(
            transmitter,
            receiver,
            current_receive,
            delay_s=path_delay,
            initialize_geometric=(
                isinstance(leg_delay_correction, LegDelayCorrection) and leg_delay_correction.initialize_geometric
            ),
            delay_at=dynamic_delay if (shapiro_bodies or media_callback is not None) else None,
            tolerance_s=_seconds(tolerance_s),
            max_iterations=max_iterations,
        )
        receiver_state = receiver.at(current_receive)
        for occultor in occultor_values:
            _segment_clear(transmitter_state, receiver_state, transmit_s, current_receive, occultor)
        unit_tx_to_rx = delta / distance
        sightline = -unit_tx_to_rx
        transmitter_position_partials, transmitter_velocity_partials = transmitter.partials(transmit_s, parameter_count)
        receiver_position_partials, receiver_velocity_partials = receiver.partials(current_receive, parameter_count)
        numerator = (C - float(unit_tx_to_rx @ receiver_state[3:])) * current_receive_partials
        numerator -= unit_tx_to_rx @ (receiver_position_partials - transmitter_position_partials)
        denominator = C - float(unit_tx_to_rx @ transmitter_state[3:])
        if denominator <= 0.0 or not np.isfinite(denominator):
            raise ValueError("Deep-space light-time derivative is singular")
        transmit_partials = numerator / denominator
        distance_partials = unit_tx_to_rx @ (
            receiver_position_partials
            + receiver_state[3:, None] * current_receive_partials
            - transmitter_position_partials
            - transmitter_state[3:, None] * transmit_partials
        )
        local_transmit_factor = (C - float(unit_tx_to_rx @ receiver_state[3:])) / denominator
        transmit_factor = local_transmit_factor * current_receive_factor
        receive_factor = float(current_receive_factor)
        if parameter_count:
            path_partials += distance_partials
        range_rate += float(
            unit_tx_to_rx @ (receiver_state[3:] * receive_factor - transmitter_state[3:] * transmit_factor)
        )
        legs_reverse.append(
            DeepSpaceLeg(
                transmitter.name,
                receiver.name,
                transmit_s,
                current_receive,
                distance,
                sightline,
                path_delay + dynamic_delay_s,
                transmit_factor,
                receive_factor,
                transmit_partials,
                distance_partials,
                distance_decimal_km=_decimal_norm(delta),
            )
        )
        current_receive = transmit_s
        current_receive_partials = transmit_partials
        current_receive_factor = transmit_factor
        if leg_index > 0:
            relay = relay_delays[leg_index - 1] + corrections.transponder_delay_s
            current_receive -= relay
    legs = tuple(reversed(legs_reverse))
    if not legs:
        raise ValueError("Deep-space path did not produce a signal leg")
    if not np.isfinite(path_partials).all() or not np.isfinite(range_rate):
        raise ValueError("Nonfinite deep-space signal derivative")
    return DeepSpacePath(
        legs,
        reported_receive,
        physical_receive,
        available,
        float(sum(leg.distance_km for leg in legs)),
        float(sum(leg.delay_s for leg in legs) + sum(relay_delays) + relay_total),
        float(sum(relay_delays) + relay_total),
        dict(zip(names, path_partials.tolist(), strict=True)),
        corrections,
        dynamic_receipt,
        _range_rate_km_s=float(range_rate),
    )


def predict_deep_space_observation(
    endpoints: Sequence[DeepSpaceEndpoint],
    receive_s: float,
    *,
    kind: str = "range",
    available_s: float | None = None,
    turnaround_s: float | Sequence[float] = 0.0,
    corrections: Mapping[str, Any] | CorrectionLedger | None = None,
    parameters: Sequence[str] = (),
    frequency_hz: float | None = None,
    ratio: float = 1.0,
    nominal_frequency_hz: float | None = None,
    occultors: Sequence[DeepSpaceOccultor | tuple[DeepSpaceEndpoint, float]] = (),
    shapiro_bodies: Sequence[ShapiroBody] = (),
    leg_delay_correction: LegDelayCorrection | Callable[..., float] | None = None,
    tolerance_s: float = 1.0e-10,
    max_iterations: int = 30,
) -> DeepSpaceObservation:
    """Predict one radio or astrometric observation at a receive epoch.

    ``kind`` is ``range``, ``range_rate``, or ``doppler``.  Optical
    observations use :func:`predict_optical_observation`, which keeps
    coordinate semantics separate from radio scalar observables.
    """

    normalized_kind = str(kind).strip().lower()
    if normalized_kind not in {"range", "range_rate", "doppler"}:
        raise ValueError("kind must be range, range_rate, or doppler")
    ledger = CorrectionLedger.from_mapping(corrections)
    bodies = tuple(shapiro_bodies)
    if any(not isinstance(body, ShapiroBody) for body in bodies):
        raise ValueError("shapiro_bodies must contain ShapiroBody values")
    if bodies and ledger.term("relativistic").status != "applied":
        raise ValueError("Shapiro bodies require an applied relativistic correction ledger term")
    shapiro_receipt = [
        {"name": body.name, "mu_km3_s2": body.mu_km3_s2, "source": body.center.source} for body in bodies
    ]
    path = _solve_path(
        endpoints,
        receive_s,
        available_s=available_s,
        turnaround_s=turnaround_s,
        corrections=ledger,
        parameters=parameters,
        occultors=occultors,
        shapiro_bodies=bodies if ledger.term("relativistic").status == "applied" else (),
        leg_delay_correction=leg_delay_correction,
        tolerance_s=tolerance_s,
        max_iterations=max_iterations,
    )
    if normalized_kind == "range":
        return DeepSpaceObservation(
            "range",
            path.geometric_km,
            "km",
            path,
            dict(path.partials_km),
            metadata={"observable": "geometric path length", "shapiro_bodies": shapiro_receipt},
        )
    if normalized_kind == "range_rate":
        return DeepSpaceObservation(
            "range_rate",
            path.range_rate_km_s,
            "km/s",
            path,
            {},
            metadata={"observable": "receive-time derivative of geometric path", "shapiro_bodies": shapiro_receipt},
        )
    if frequency_hz is None:
        raise ValueError("doppler requires a positive frequency_hz")
    try:
        frequency = _seconds(frequency_hz)
    except ValueError as exc:
        raise ValueError("doppler requires a positive frequency_hz") from exc
    if frequency <= 0.0:
        raise ValueError("doppler requires a positive frequency_hz")
    ratio_value = _seconds(ratio)
    if ratio_value <= 0.0:
        raise ValueError("Doppler turnaround ratio must be positive")
    if nominal_frequency_hz is None:
        nominal = ratio_value * frequency
    else:
        try:
            nominal = _seconds(nominal_frequency_hz)
        except ValueError as exc:
            raise ValueError("nominal_frequency_hz must be positive and finite") from exc
    if not np.isfinite(nominal) or nominal <= 0.0:
        raise ValueError("nominal_frequency_hz must be positive and finite")
    received = ratio_value * frequency * (1.0 - path.range_rate_km_s / C)
    return DeepSpaceObservation(
        "doppler",
        received - nominal,
        "Hz",
        path,
        {},
        metadata={
            "received_frequency_hz": received,
            "nominal_frequency_hz": nominal,
            "ratio": ratio_value,
            "derivative_status": "range-rate derivatives require endpoint velocity partials",
            "shapiro_bodies": shapiro_receipt,
        },
    )


def predict_deep_space_range(
    endpoints: Sequence[DeepSpaceEndpoint],
    receive_s: float,
    **kwargs: Any,
) -> DeepSpaceObservation:
    """Convenience wrapper for a geometric one-, two-, or multi-leg range."""

    return predict_deep_space_observation(endpoints, receive_s, kind="range", **kwargs)


def predict_sequential_range(
    endpoints: Sequence[DeepSpaceEndpoint],
    receive_s: float,
    *,
    path_scale: float | None = None,
    range_bias_km: float = 0.0,
    code_delay_s: float = 0.0,
    dsn_calibration: DsnRangeUnitCalibration | None = None,
    **kwargs: Any,
) -> DeepSpaceObservation:
    """Predict a receive-tagged sequential range observable.

    ``path_scale`` is one for one-way ranging and one half for a two-way
    path.  If omitted it is inferred from the number of endpoints.  A code
    delay and range bias are explicit calibration terms and are included in
    the returned value and metadata, while the underlying geometric path is
    retained unchanged for auditability.  When ``dsn_calibration`` is
    supplied, the result is the DSN sequential-range observable in RU.  The
    calibration must provide the configured RU light-time and source; a
    modulo is applied only when explicitly declared, and an unresolved
    branch remains marked ``ambiguous``.
    """

    if path_scale is None:
        scale = 1.0 if len(endpoints) == 2 else 0.5
    else:
        try:
            scale = _seconds(path_scale)
        except ValueError as exc:
            raise ValueError("path_scale must be finite and in (0,1]") from exc
    bias = _seconds(range_bias_km)
    code_delay = _seconds(code_delay_s)
    if not np.isfinite(scale) or not 0.0 < scale <= 1.0:
        raise ValueError("path_scale must be finite and in (0,1]")
    if not np.isfinite(bias) or not np.isfinite(code_delay) or code_delay < 0.0:
        raise ValueError("Sequential range bias and code delay must be finite")
    if dsn_calibration is not None and not isinstance(dsn_calibration, DsnRangeUnitCalibration):
        raise ValueError("dsn_calibration must be a DsnRangeUnitCalibration")
    observation = predict_deep_space_observation(endpoints, receive_s, kind="range", **kwargs)
    scale_decimal = _decimal_float(scale)
    bias_decimal = _decimal_float(bias)
    code_delay_decimal = _decimal_float(code_delay)
    light_time_distance = observation.path.geometric_decimal_km + _decimal_float(C) * (
        _decimal_float(observation.path.total_delay_s) + code_delay_decimal
    )
    scaled_range_decimal = scale_decimal * light_time_distance + bias_decimal
    scaled_range_km = float(scaled_range_decimal)
    metadata = dict(observation.metadata or {})
    metadata.update(
        {
            "observable": "sequential range",
            "path_scale": scale,
            "range_bias_km": bias,
            "code_delay_s": code_delay,
        }
    )
    if dsn_calibration is None:
        value = scaled_range_km
        units = "km"
        partials = {name: scale * partial for name, partial in observation.partials.items()}
        metadata["range_units"] = "km"
    else:
        raw_ru_decimal = scaled_range_decimal / (
            scale_decimal * _decimal_float(C) * _decimal_float(dsn_calibration.range_unit_s)
        )
        raw_ru = float(raw_ru_decimal)
        value, ambiguity_status, wrapped_ru = dsn_calibration.resolve(raw_ru)
        units = "RU"
        # ``path.partials_km`` differentiates the full geometric path.  The
        # explicit DSN path scale cancels when converting the one-way-equivalent
        # range back to round-trip RU, leaving this stable form.
        ru_denominator = _decimal_float(C) * _decimal_float(dsn_calibration.range_unit_s)
        partials = {
            name: float(_decimal_float(partial) / ru_denominator)
            for name, partial in observation.partials.items()
        }
        metadata.update(
            {
                "range_units": "RU",
                "dsn_range_calibration": dsn_calibration.to_dict(),
                "raw_range_km": scaled_range_km,
                "raw_range_ru": raw_ru,
                "wrapped_range_ru": wrapped_ru,
                "range_modulus_ru": dsn_calibration.range_modulus_ru,
                "ambiguity_count": dsn_calibration.ambiguity_count,
                "ambiguity_status": ambiguity_status,
                "calibration_source": dsn_calibration.source,
            }
        )
    return DeepSpaceObservation(
        "sequential_range",
        value,
        units,
        observation.path,
        partials,
        metadata=metadata,
    )


def predict_deep_space_range_rate(
    endpoints: Sequence[DeepSpaceEndpoint],
    receive_s: float,
    **kwargs: Any,
) -> DeepSpaceObservation:
    """Convenience wrapper for the receive-time geometric range rate."""

    return predict_deep_space_observation(endpoints, receive_s, kind="range_rate", **kwargs)


def predict_deep_space_doppler(
    endpoints: Sequence[DeepSpaceEndpoint],
    receive_s: float,
    *,
    frequency_hz: float,
    **kwargs: Any,
) -> DeepSpaceObservation:
    """Convenience wrapper for an instantaneous carrier Doppler residual."""

    return predict_deep_space_observation(
        endpoints,
        receive_s,
        kind="doppler",
        frequency_hz=frequency_hz,
        **kwargs,
    )


def predict_optical_observation(
    endpoints: Sequence[DeepSpaceEndpoint],
    receive_s: float,
    *,
    representation: str = "astrometric",
    available_s: float | None = None,
    corrections: Mapping[str, Any] | CorrectionLedger | None = None,
    occultors: Sequence[DeepSpaceOccultor | tuple[DeepSpaceEndpoint, float]] = (),
    shapiro_bodies: Sequence[ShapiroBody] = (),
    leg_delay_correction: LegDelayCorrection | Callable[..., float] | None = None,
    tolerance_s: float = 1.0e-10,
    max_iterations: int = 30,
) -> DeepSpaceObservation:
    """Return a retarded optical direction as astrometric or apparent RA/Dec.

    The endpoints are ordered target then observer.  ``astrometric`` is the
    retarded geometric direction.  ``apparent`` adds first-order observer
    aberration in the same inertial frame and is intentionally tagged as a
    different representation in the result.
    """

    values = validate_deep_space_endpoints(endpoints)
    if len(values) != 2:
        raise ValueError("Optical direction requires exactly target and observer endpoints")
    mode = str(representation).strip().lower()
    if mode not in {"astrometric", "apparent"}:
        raise ValueError("Optical representation must be astrometric or apparent")
    optical_ledger = CorrectionLedger.from_mapping(corrections)
    bodies = tuple(shapiro_bodies)
    if any(not isinstance(body, ShapiroBody) for body in bodies):
        raise ValueError("shapiro_bodies must contain ShapiroBody values")
    if bodies and optical_ledger.term("relativistic").status != "applied":
        raise ValueError("Shapiro bodies require an applied relativistic correction ledger term")
    shapiro_receipt = [
        {"name": body.name, "mu_km3_s2": body.mu_km3_s2, "source": body.center.source} for body in bodies
    ]
    path = _solve_path(
        values,
        receive_s,
        available_s=available_s,
        turnaround_s=0.0,
        corrections=optical_ledger,
        parameters=(),
        occultors=occultors,
        shapiro_bodies=bodies,
        leg_delay_correction=leg_delay_correction,
        tolerance_s=tolerance_s,
        max_iterations=max_iterations,
    )
    leg = path.legs[0]
    direction = leg.sightline.copy()
    if mode == "apparent":
        observer_state = values[1].at(path.receive_s)
        velocity = observer_state[3:] / C
        direction = direction + velocity - direction * float(direction @ velocity)
        direction = direction / np.linalg.norm(direction)
    ra = float(atan2(float(direction[1]), float(direction[0])) % (2.0 * pi))
    dec = float(asin(float(np.clip(direction[2], -1.0, 1.0))))
    return DeepSpaceObservation(
        "optical",
        np.array([ra, dec]),
        "rad,rad",
        path,
        {},
        direction,
        ra,
        dec,
        frame_representation=mode,
        metadata={"observer": values[1].name, "target": values[0].name, "shapiro_bodies": shapiro_receipt},
    )


def _basis_components(direction: np.ndarray, basis: Any, *, label: str) -> np.ndarray:
    matrix = _finite_vector(basis, (3, 3), f"{label} basis must be a finite 3x3 matrix")
    gram = matrix @ matrix.T
    if not np.allclose(gram, np.eye(3), rtol=0.0, atol=2.0e-8):
        raise ValueError(f"{label} basis must be orthonormal")
    components = matrix @ direction
    return components / np.linalg.norm(components)


def predict_surface_topocentric(
    endpoints: Sequence[DeepSpaceEndpoint],
    receive_s: float,
    *,
    basis_at: Callable[[float], Any],
    available_s: float | None = None,
    corrections: Mapping[str, Any] | CorrectionLedger | None = None,
    occultors: Sequence[DeepSpaceOccultor | tuple[DeepSpaceEndpoint, float]] = (),
    shapiro_bodies: Sequence[ShapiroBody] = (),
    leg_delay_correction: LegDelayCorrection | Callable[..., float] | None = None,
) -> DeepSpaceObservation:
    """Convert a retarded target direction into surface azimuth/elevation."""

    optical = predict_optical_observation(
        endpoints,
        receive_s,
        representation="astrometric",
        available_s=available_s,
        corrections=corrections,
        occultors=occultors,
        shapiro_bodies=shapiro_bodies,
        leg_delay_correction=leg_delay_correction,
    )
    components = _basis_components(optical.direction, basis_at(optical.path.receive_s), label="surface")
    azimuth = float(atan2(float(components[0]), float(components[1])) % (2.0 * pi))
    elevation = float(asin(float(np.clip(components[2], -1.0, 1.0))))
    return DeepSpaceObservation(
        "surface_topocentric",
        np.array([azimuth, elevation]),
        "rad,rad",
        optical.path,
        {},
        optical.direction,
        azimuth_rad=azimuth,
        elevation_rad=elevation,
        frame_representation="surface-topocentric",
        metadata={"basis": "east,north,up rows"},
    )


def predict_camera_bearing(
    endpoints: Sequence[DeepSpaceEndpoint],
    receive_s: float,
    *,
    camera_rotation_at: Callable[[float], Any],
    available_s: float | None = None,
    corrections: Mapping[str, Any] | CorrectionLedger | None = None,
    occultors: Sequence[DeepSpaceOccultor | tuple[DeepSpaceEndpoint, float]] = (),
    shapiro_bodies: Sequence[ShapiroBody] = (),
    leg_delay_correction: LegDelayCorrection | Callable[..., float] | None = None,
) -> DeepSpaceObservation:
    """Convert a retarded direction into a camera-frame bearing."""

    optical = predict_optical_observation(
        endpoints,
        receive_s,
        representation="astrometric",
        available_s=available_s,
        corrections=corrections,
        occultors=occultors,
        shapiro_bodies=shapiro_bodies,
        leg_delay_correction=leg_delay_correction,
    )
    camera = _basis_components(optical.direction, camera_rotation_at(optical.path.receive_s), label="camera")
    azimuth = float(atan2(float(camera[0]), float(camera[2])))
    elevation = float(asin(float(np.clip(camera[1], -1.0, 1.0))))
    return DeepSpaceObservation(
        "camera_bearing",
        np.array([azimuth, elevation]),
        "rad,rad",
        optical.path,
        {},
        optical.direction,
        azimuth_rad=azimuth,
        elevation_rad=elevation,
        frame_representation="camera",
        metadata={"basis": "camera-frame rows"},
    )


def integrate_deep_space_doppler(
    endpoints: Sequence[DeepSpaceEndpoint],
    start_s: float,
    stop_s: float,
    *,
    frequency_segments: Sequence[Sequence[float]],
    ratio: float = 1.0,
    nominal_frequency_hz: float | None = None,
    available_s: float | None = None,
    turnaround_s: float | Sequence[float] = 0.0,
    corrections: Mapping[str, Any] | CorrectionLedger | None = None,
    shapiro_bodies: Sequence[ShapiroBody] = (),
    leg_delay_correction: LegDelayCorrection | Callable[..., float] | None = None,
    occultors: Sequence[DeepSpaceOccultor | tuple[DeepSpaceEndpoint, float]] = (),
    tolerance_s: float = 1.0e-10,
    max_iterations: int = 30,
    frequency_epoch: str = "receive",
    station_clocks: StationClockPair | None = None,
    parameters: Sequence[str] = (),
) -> DopplerCountResult:
    """Integrate phase-continuous Doppler across explicit count changes.

    Frequency segment times are receive/count epochs by default.  Set
    ``frequency_epoch="transmit"`` when the schedule is a physical
    transmitter-clock history, as with DSN ramp records.  In that mode the
    solved first-leg transmit epochs at the two count boundaries define the
    integration interval.  Segments must be contiguous and cover that full
    interval; every endpoint is evaluated through the same retarded path.
    For transmit ramps, parameters requests the geometric count derivative
    using endpoint partials. Correction and station clock terms are held
    fixed in the derivative but recomputed in the nonlinear value.
    """

    start = _seconds(start_s)
    stop = _seconds(stop_s)
    if stop <= start:
        raise ValueError("Doppler count interval must be increasing")
    ratio_value = _seconds(ratio)
    if ratio_value <= 0.0:
        raise ValueError("Doppler turnaround ratio must be positive")
    epoch_mode = str(frequency_epoch).strip().lower()
    if epoch_mode not in {"receive", "transmit"}:
        raise ValueError("frequency_epoch must be receive or transmit")
    normalized: list[tuple[float, float, float, float]] = []
    for row in frequency_segments:
        if len(row) not in (3, 4):
            raise ValueError("Each frequency segment must be (start_s, stop_s, Hz[, rate_hz_s])")
        left, right, frequency = (_seconds(value) for value in row[:3])
        rate = 0.0 if len(row) == 3 else _seconds(row[3])
        end_frequency = frequency + rate * (right - left)
        if (
            right <= left
            or frequency <= 0.0
            or not np.isfinite(end_frequency)
            or end_frequency <= 0.0
        ):
            raise ValueError("Invalid Doppler frequency segment")
        # A picosecond gap or overlap changes the integrated phase at GHz
        # carriers. Require one shared boundary for adjacent ramp segments.
        if normalized and normalized[-1][1] != left:
            raise ValueError("Doppler frequency segments must be contiguous")
        normalized.append((left, right, frequency, rate))
    if not normalized:
        raise ValueError("Missing Doppler count coverage")
    if nominal_frequency_hz is None:
        nominal = ratio_value * normalized[0][2]
    else:
        try:
            nominal = _seconds(nominal_frequency_hz)
        except ValueError as exc:
            raise ValueError("nominal_frequency_hz must be positive and finite") from exc
    if not np.isfinite(nominal) or nominal <= 0.0:
        raise ValueError("nominal_frequency_hz must be positive and finite")
    ledger = CorrectionLedger.from_mapping(corrections)
    receive_offsets = (0.0, 0.0)
    transmit_offsets = (0.0, 0.0)
    if station_clocks is not None:
        if not isinstance(station_clocks, StationClockPair) or epoch_mode != "transmit":
            raise ValueError("StationClockPair requires a transmit frequency schedule")
        if ledger.term("clock").status != "applied" or ledger.clock_offset_s != 0:
            raise ValueError("Station clocks require an applied clock ledger with zero static offset")
        receive_offsets = tuple(_seconds(station_clocks.receive_offset_s(t)) for t in (start, stop))
        if stop + receive_offsets[1] <= start + receive_offsets[0]:
            raise ValueError("Station clock mapping must preserve increasing receive epochs")
        if available_s is not None:
            available_s = _seconds(available_s)
            if available_s < stop:
                raise ValueError("Signal availability precedes the receiver count stop")
            available_s += _seconds(station_clocks.receive_offset_s(available_s))
    if parameters and epoch_mode != "transmit":
        raise ValueError("Count partials require a transmit frequency schedule")
    first = predict_deep_space_observation(
        endpoints,
        start + receive_offsets[0],
        kind="range",
        parameters=parameters,
        available_s=available_s,
        turnaround_s=turnaround_s,
        corrections=ledger,
        shapiro_bodies=shapiro_bodies,
        leg_delay_correction=leg_delay_correction,
        occultors=occultors,
        tolerance_s=tolerance_s,
        max_iterations=max_iterations,
    )
    last = predict_deep_space_observation(
        endpoints,
        stop + receive_offsets[1],
        kind="range",
        parameters=parameters,
        available_s=available_s,
        turnaround_s=turnaround_s,
        corrections=ledger,
        shapiro_bodies=shapiro_bodies,
        leg_delay_correction=leg_delay_correction,
        occultors=occultors,
        tolerance_s=tolerance_s,
        max_iterations=max_iterations,
    )
    clock_receipt = None
    if station_clocks is not None:
        transmit_offsets = tuple(
            _seconds(station_clocks.transmit_offset_s(obs.path.legs[0].transmit_s)) for obs in (first, last)
        )
        clock_receipt = {
            "source": station_clocks.source,
            "coordinate_minus_receiver_s": receive_offsets,
            "coordinate_minus_transmitter_s": transmit_offsets,
        }

    # A float transmit epoch can round away nanoseconds of propagation
    # change. Recover it from the received tag and the complete solved delay.
    def travel_time(path: DeepSpacePath) -> Decimal:
        return path.geometric_decimal_km / _decimal_float(C) + _decimal_float(path.total_delay_s)

    with localcontext() as context:
        context.prec = 60
        schedule_start = _decimal_float(start)
        schedule_stop = _decimal_float(stop)
        if epoch_mode == "transmit":
            schedule_start += _decimal_float(ledger.clock_offset_s) - travel_time(first.path)
            schedule_stop += _decimal_float(ledger.clock_offset_s) - travel_time(last.path)
            schedule_start += _decimal_float(receive_offsets[0]) - _decimal_float(transmit_offsets[0])
            schedule_stop += _decimal_float(receive_offsets[1]) - _decimal_float(transmit_offsets[1])
            if schedule_stop <= schedule_start:
                raise ValueError("Solved transmitter epochs must increase")
        if _decimal_float(normalized[0][0]) > schedule_start or _decimal_float(normalized[-1][1]) < schedule_stop:
            raise ValueError("Missing Doppler count coverage")
        # Keep the carrier-sized terms in decimal arithmetic until the nominal
        # reference is removed.  Subtracting two ~GHz * absolute-TDB products as
        # floats loses the ramp excess at long epochs even when the final count is
        # only a few cycles.
        nominal_decimal = _decimal_float(nominal)
        ratio_decimal = _decimal_float(ratio_value)
        count_start_decimal = _decimal_float(start)
        count_stop_decimal = _decimal_float(stop)
        count_duration_decimal = count_stop_decimal - count_start_decimal
        cycles_decimal = Decimal(0)
        for left, right, frequency, rate in normalized:
            left_decimal = _decimal_float(left)
            lo_decimal = max(schedule_start, left_decimal)
            hi_decimal = min(schedule_stop, _decimal_float(right))
            if hi_decimal <= lo_decimal:
                continue
            duration_decimal = hi_decimal - lo_decimal
            offset_hi = hi_decimal - left_decimal
            offset_lo = lo_decimal - left_decimal
            transmitted_decimal = _decimal_float(frequency) * duration_decimal + _decimal_float("0.5") * _decimal_float(
                rate
            ) * (offset_hi**2 - offset_lo**2)
            if epoch_mode == "receive":
                lo, hi = float(lo_decimal), float(hi_decimal)
                left_observation = (
                    first
                    if lo == start
                    else predict_deep_space_observation(
                        endpoints,
                        lo,
                        kind="range",
                        available_s=available_s,
                        turnaround_s=turnaround_s,
                        corrections=ledger,
                        shapiro_bodies=shapiro_bodies,
                        leg_delay_correction=leg_delay_correction,
                        occultors=occultors,
                        tolerance_s=tolerance_s,
                        max_iterations=max_iterations,
                    )
                )
                right_observation = (
                    last
                    if hi == stop
                    else predict_deep_space_observation(
                        endpoints,
                        hi,
                        kind="range",
                        available_s=available_s,
                        turnaround_s=turnaround_s,
                        corrections=ledger,
                        shapiro_bodies=shapiro_bodies,
                        leg_delay_correction=leg_delay_correction,
                        occultors=occultors,
                        tolerance_s=tolerance_s,
                        max_iterations=max_iterations,
                    )
                )
                delay_change = travel_time(right_observation.path) - travel_time(left_observation.path)
                # A receive-tagged ramp is integrated against the solved
                # transmit interval.  For a linear frequency segment and the
                # endpoint-linear light-time model used here, the delay term
                # therefore uses the segment's interval-average frequency,
                # rather than its start value.  Using the start value drops
                # the ramp x light-time cross-term from coherent counts.
                frequency_lo = _decimal_float(frequency) + _decimal_float(rate) * offset_lo
                frequency_hi = _decimal_float(frequency) + _decimal_float(rate) * offset_hi
                average_frequency = (frequency_lo + frequency_hi) / _decimal_float("2")
                transmitted_decimal -= average_frequency * delay_change
                cycles_decimal += ratio_decimal * transmitted_decimal - nominal_decimal * duration_decimal
            else:
                cycles_decimal += ratio_decimal * transmitted_decimal
        if epoch_mode == "transmit":
            cycles_decimal -= nominal_decimal * count_duration_decimal
        cycles_difference = float(cycles_decimal)
        count_duration = float(count_duration_decimal)
    partials = None
    if parameters:
        # Leibniz rule at the two moving ramp limits. Reject an ambiguous
        # derivative at a frequency step inside the schedule.
        def frequency_at(epoch):
            values = [
                f + rate * float(epoch - _decimal_float(lo))
                for lo, hi, f, rate in normalized
                if _decimal_float(lo) <= epoch <= _decimal_float(hi)
            ]
            if not values or max(values) - min(values) > 1e-5:
                raise ValueError("Undefined count derivative at ramp discontinuity")
            return values[0]

        partials = (
            ratio_value
            / count_duration
            * (
                frequency_at(schedule_stop) * last.path.legs[0].transmit_time_partials
                - frequency_at(schedule_start) * first.path.legs[0].transmit_time_partials
            )
        )
        partials.setflags(write=False)
    return DopplerCountResult(
        cycles_difference / count_duration,
        cycles_difference,
        start,
        stop,
        first,
        last,
        clock_receipt,
        partials,
    )


__all__ = [
    "C",
    "CorrectionLedger",
    "CorrectionTerm",
    "DsnRangeUnitCalibration",
    "DeepSpaceEndpoint",
    "DeepSpaceLeg",
    "DeepSpaceObservation",
    "DeepSpaceOccultor",
    "DeepSpacePath",
    "DopplerCountResult",
    "LegDelayCorrection",
    "PhaseCenterCorrection",
    "ShapiroBody",
    "StationClockPair",
    "endpoint_from_callable",
    "integrate_deep_space_doppler",
    "predict_camera_bearing",
    "predict_deep_space_observation",
    "predict_deep_space_doppler",
    "predict_deep_space_range",
    "predict_deep_space_range_rate",
    "predict_sequential_range",
    "predict_optical_observation",
    "predict_surface_topocentric",
    "sample_ephemeris_state",
    "shapiro_delay_s",
    "validate_deep_space_endpoints",
    "with_phase_center",
]
