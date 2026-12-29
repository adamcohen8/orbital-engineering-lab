"""Explicit normal-point mean noise and independent CRD-session random effects.

Noise parameters are trained/frozen before prediction. This owner constructs
covariance; it never estimates parameters from forecast observations.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class SlrSessionNoise:
    white_floor_m: float
    session_sigma_m: float
    session_drift_sigma_m_per_600s: float = 0.

    def __post_init__(self):
        if (not np.all(np.isfinite([self.white_floor_m, self.session_sigma_m,
                                   self.session_drift_sigma_m_per_600s]))
                or self.white_floor_m <= 0 or min(self.session_sigma_m, self.session_drift_sigma_m_per_600s) < 0):
            raise ValueError("SLR noise requires positive white floor and nonnegative session sigma.")

    def policy(self):
        values = asdict(self)
        if self.session_drift_sigma_m_per_600s == 0.:
            values.pop("session_drift_sigma_m_per_600s")
            return dict(schema="oel.slr_session_noise.v1", **values)
        return dict(schema="oel.slr_session_noise.v2", **values)

    @classmethod
    def from_policy(cls, value):
        if not isinstance(value, dict):
            raise ValueError("Invalid frozen SLR noise policy.")
        schema = value.get("schema")
        keys = {"schema", "white_floor_m", "session_sigma_m"}
        if schema == "oel.slr_session_noise.v2":
            keys.add("session_drift_sigma_m_per_600s")
        if schema not in {"oel.slr_session_noise.v1", "oel.slr_session_noise.v2"} or set(value) != keys:
            raise ValueError("Unsupported frozen SLR noise schema.")
        return cls(float(value["white_floor_m"]), float(value["session_sigma_m"]),
                   float(value.get("session_drift_sigma_m_per_600s", 0.)))

    def covariance_km2(self, rows):
        inputs = _SessionInputs.from_rows(rows, include_drift=bool(self.session_drift_sigma_m_per_600s))
        return inputs.covariance_km2(self)


@dataclass(frozen=True)
class _SessionInputs:
    """Row-dependent terms for a single fixed normal-point partition."""

    sem: np.ndarray
    same_session: np.ndarray
    drift_times: np.ndarray | None

    @classmethod
    def from_rows(cls, rows, *, include_drift):
        if not 1 <= len(rows) <= 1000:
            raise ValueError("SLR session covariance requires one to 1000 normal points.")
        sem, keys, drift_times = [], [], []
        references = {}
        for row in rows:
            # CRD permits an absent bin RMS. The normalized adapter retains
            # that as None; it contributes no estimated scatter, while the
            # frozen white floor still supplies a nonzero diagonal variance.
            raw_rms = row.get("bin_rms_ps")
            rms, count = (0.0 if raw_rms is None else float(raw_rms)), float(row["raw_range_count"])
            identity = str(row["measurement_id"]).split(":")
            if (not math.isfinite(rms) or not math.isfinite(count) or rms < 0 or count < 1 or count != int(count)
                    or len(identity) != 3 or not str(row["source_sha256"])):
                raise ValueError("Invalid SLR normal-point scatter, count or session identity.")
            # CRD bin RMS is single-return scatter, not the error of its mean.
            # A zero supplied scatter supplies no information; the frozen floor
            # still applies. The floor includes effects that do not average down.
            sem.append(.5 * 299792.458e-12 * rms / np.sqrt(count))
            keys.append((str(row["source_sha256"]), identity[1], str(row["station_id"])))
            if include_drift:
                reference = row.get("slr_noise_session_reference", {})
                if (reference.get("model") != "crd_h4_midpoint.v1"
                        or reference.get("source_sha256") != row["source_sha256"]):
                    raise ValueError("SLR session drift requires source-bound CRD H4 reference epochs.")
                epoch = float(reference["jd_utc"])
                if not math.isfinite(epoch) or references.setdefault(keys[-1], epoch) != epoch:
                    raise ValueError("Invalid or inconsistent SLR session reference epoch.")
                drift_times.append(((float(row["time_jd_utc"])-epoch)*86400.
                                    + float(row.get("epoch_offset_s", 0.)))/600.)
        # Encode complete session identities once, preserving observation order.
        sessions = {}
        labels = np.array([sessions.setdefault(key, len(sessions)) for key in keys])
        same_session = np.equal.outer(labels, labels).astype(float)
        return cls(np.array(sem), same_session, np.array(drift_times) if include_drift else None)

    @cached_property
    def drift_products(self) -> np.ndarray:
        return np.outer(self.drift_times, self.drift_times)

    def covariance_km2(self, model: SlrSessionNoise):
        diagonal = self.sem**2 + (model.white_floor_m/1000.)**2
        binary64 = type(model.white_floor_m) is float and type(model.session_sigma_m) is float
        if binary64 and model.session_sigma_m:
            # For the fitted binary64 scales the off-diagonal entries
            # already have their final base values. Add only the diagonal.
            result = (model.session_sigma_m/1000.)**2 * self.same_session
            np.fill_diagonal(result, diagonal + result.diagonal())
        elif binary64:
            result = np.diag(diagonal)
        else:
            # Keep NumPy's original promotion rules for nonstandard scalars.
            result = np.diag(diagonal) + (model.session_sigma_m/1000.)**2 * self.same_session
        if model.session_drift_sigma_m_per_600s:
            if self.drift_times is None or not np.all(np.isfinite(self.drift_times)):
                raise ValueError("Invalid SLR session drift epochs.")
            scale = (model.session_drift_sigma_m_per_600s/1000.)**2
            result += scale * self.drift_products * self.same_session
        return result


def bind_session_noise_epochs(rows, packets):
    """Bind a source-owned H4 midpoint, invariant under observation subsetting."""
    from copy import deepcopy

    sources = {str(p["source_sha256"]): p for p in packets}
    if len(sources) != len(packets):
        raise ValueError("Duplicate SLR session-noise source packet.")
    result = deepcopy(list(rows))
    for row in result:
        if "slr_noise_session_reference" in row:
            raise ValueError("SLR session-noise epoch is already bound.")
        try:
            _, session_index, point_index = str(row["measurement_id"]).split(":")
            session = sources[str(row["source_sha256"])]["sessions"][int(session_index)]
            point = session["normal_points"][int(point_index)]
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError("Invalid SLR session-noise source identity.") from exc
        if (session["station"]["code"].upper() != row["station_id"]
                or float(point["time_jd_utc"]) != float(row["time_jd_utc"])):
            raise ValueError("SLR session-noise observation identity mismatch.")
        start, end = float(session["start_jd_utc"]), float(session["end_jd_utc"])
        if not np.all(np.isfinite([start, end])) or end < start:
            raise ValueError("Invalid CRD H4 session interval.")
        row["slr_noise_session_reference"] = dict(model="crd_h4_midpoint.v1",
            source_sha256=row["source_sha256"], jd_utc=start+.5*(end-start))
    return result
