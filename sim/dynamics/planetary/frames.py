"""Content-bound rotation definitions; native stage evaluation uses TDB."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .resources import read_json, require_time_coverage


def _initial_tt_seconds(epoch_jd_utc: float, dat: int) -> float:
    return (epoch_jd_utc - 2451545.0) * 86400.0 + dat + 32.184


def _planetary_tai_seconds(initial_tt_s: float, elapsed_s: float) -> float:
    """Convert J2000 TT to the handoff clock measured from 1970 TAI."""
    return (2451545.0 - 2440587.5) * 86400 + initial_tt_s - 32.184 + elapsed_s


@dataclass(frozen=True)
class PreparedRotation:
    frame_id: str
    body_id: str
    definition: dict
    epoch_jd_utc: float
    receipt: object | None = None
    assumed_tai_minus_utc_s: int | None = None
    initial_tt_s: float = field(init=False)

    def __post_init__(self):
        from sim.dynamics.orbit.frame_time import parse_epoch, tai_minus_utc

        try:
            epoch_jd_utc = float(self.epoch_jd_utc)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Planetary rotation epoch_jd_utc must be finite") from exc
        if not math.isfinite(epoch_jd_utc):
            raise ValueError("Planetary rotation epoch_jd_utc must be finite")
        try:
            instant = datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(
                days=epoch_jd_utc - 2451545.0
            )
        except OverflowError as exc:
            raise ValueError("Planetary rotation epoch is outside the supported UTC calendar") from exc
        if self.assumed_tai_minus_utc_s is None:
            dat = tai_minus_utc(parse_epoch(instant.isoformat().replace("+00:00", "Z"), "UTC"))
        else:
            from sim.dynamics.orbit.frame_time import FrameTimeError
            if type(self.assumed_tai_minus_utc_s) is not int or not 0 < self.assumed_tai_minus_utc_s < 256:
                raise ValueError("Invalid assumed TAI-UTC offset")
            try:
                known = tai_minus_utc(parse_epoch(instant.isoformat().replace("+00:00", "Z"), "UTC"))
            except FrameTimeError:
                if instant.year < 1972:
                    raise
            else:
                if known != self.assumed_tai_minus_utc_s:
                    raise ValueError("Assumed TAI-UTC differs from the known epoch offset")
            dat = self.assumed_tai_minus_utc_s
        object.__setattr__(
            self,
            "initial_tt_s",
            _initial_tt_seconds(epoch_jd_utc, dat),
        )

    def native_input(self):
        d = self.definition
        pole = d["kind"] == "pole_meridian"
        if pole:
            axes = [2, 0, 2]
            values = []
            for key, scale in (
                ("ra_deg", 36525.0),
                ("dec_deg", 36525.0),
                ("meridian_deg", 1.0),
            ):
                polynomial = d[key]
                if not isinstance(polynomial, list) or not 2 <= len(polynomial) <= 3:
                    raise ValueError(
                        "Planetary rotation polynomial requires two or three coefficients"
                    )
                values += [
                    polynomial[0],
                    polynomial[1] / scale,
                    (polynomial[2] if len(polynomial) == 3 else 0.0) / scale**2,
                ]
            terms = d.get("periodic_terms", [])
        elif d["kind"] == "euler_series":
            axes = d["axes"]
            values = []
            terms = []
            for i, angle in enumerate(d["angles"]):
                values += [
                    angle["offset_deg"],
                    angle["rate_deg_day"],
                    angle.get("quadratic_deg_day2", 0.0),
                ]
                terms += [{**term, "angle": i} for term in angle.get("terms", [])]
        else:
            raise ValueError("Unsupported planetary rotation kind")
        periodic = []
        for term in terms:
            if term["trig"] not in {"sin", "cos"}:
                raise ValueError("Planetary rotation term must use sin or cos")
            periodic.append(
                [
                    float(term["angle"]),
                    term["amplitude_deg"],
                    term["phase_deg"],
                    term["rate_deg_day"],
                    float(term["trig"] == "cos"),
                ]
            )
        return axes, values, periodic, d["valid_tdb_seconds"], pole

    def elapsed_tdb_s(self, t_s):
        from .native import module

        return module().planetary_tdb_seconds(self.initial_tt_s, float(t_s))

    def evaluate(self, t_s):
        from .native import module

        r, d = module().planetary_rotation(
            self.native_input(), self.initial_tt_s, float(t_s)
        )
        return np.asarray(r).reshape(3, 3), np.asarray(d).reshape(3, 3)

    def metadata(self):
        return {
            "frame_id": self.frame_id,
            "body_id": self.body_id,
            "inertial_axes": "J2000",
            "time_scale": "TDB",
            "time_conversion": "TAI elapsed + TT + low-order TDB",
            **({"assumed_tai_minus_utc_s": self.assumed_tai_minus_utc_s} if self.assumed_tai_minus_utc_s is not None else {}),
            "time_conversion_limit": "Low-order TT-TDB approximation; does not claim SPICE ET accuracy",
            "definition": deepcopy(self.definition),
            "sha256": None if self.receipt is None else self.receipt.sha256,
        }


def rotation_resource(body_id, selection):
    from .resources import DATA_ROOT

    model = selection.get("model", "iau2000")
    path = (
        selection["data_path"]
        if model == "resource"
        else DATA_ROOT / "mars_mro120d_rotation.json"
        if model == "mro120d"
        else DATA_ROOT / f"{body_id}_{model}_rotation.json"
    )
    receipt, data = read_json(path, selection.get("sha256"))
    if not isinstance(data, dict):
        raise ValueError("Planetary rotation resource must be a JSON object")
    if data.get("body_id") != body_id or data.get("inertial_axes") != "J2000":
        raise ValueError("Planetary rotation resource body/axes mismatch")
    if (
        not isinstance(data.get("frame_id"), str)
        or not data.get("frame_id")
        or not data.get("source")
        or (isinstance(data.get("source"), str) and not data["source"].strip())
    ):
        raise ValueError("Planetary rotation requires frame identity and source")
    try:
        bounds = np.asarray(data.get("valid_tdb_seconds"), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid planetary rotation bounds in {receipt.path}") from exc
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
        raise ValueError(f"Invalid planetary rotation bounds in {receipt.path}")
    _validate_rotation_definition(data, receipt.path)
    return receipt, data


def _finite_rotation_value(value, field, path):
    if type(value) not in (int, float):
        raise ValueError(f"Invalid planetary rotation {field} in {path}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"Invalid planetary rotation {field} in {path}")


def _validate_rotation_term(term, field, path, *, angle_required):
    if not isinstance(term, dict) or term.get("trig") not in {"sin", "cos"}:
        raise ValueError(f"Invalid planetary rotation {field} in {path}")
    if angle_required:
        angle = term.get("angle")
        try:
            if isinstance(angle, bool):
                raise TypeError
            angle_value = float(angle)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid planetary rotation {field} angle in {path}") from exc
        if not math.isfinite(angle_value) or not angle_value.is_integer() or not 0 <= int(angle_value) < 3:
            raise ValueError(f"Invalid planetary rotation {field} angle in {path}")
    for name in ("amplitude_deg", "phase_deg", "rate_deg_day"):
        _finite_rotation_value(term.get(name), f"{field}.{name}", path)


def _validate_rotation_definition(data, path):
    kind = data.get("kind")
    if kind == "pole_meridian":
        for name in ("ra_deg", "dec_deg", "meridian_deg"):
            values = data.get(name)
            if not isinstance(values, list) or len(values) not in (2, 3):
                raise ValueError(f"Invalid planetary rotation {name} in {path}")
            for value in values:
                _finite_rotation_value(value, name, path)
        terms = data.get("periodic_terms", [])
        if not isinstance(terms, list):
            raise ValueError(f"Invalid planetary rotation periodic_terms in {path}")
        for term in terms:
            _validate_rotation_term(term, "periodic_terms", path, angle_required=True)
        return
    if kind == "euler_series":
        axes = data.get("axes")
        angles = data.get("angles")
        if not isinstance(axes, list) or not axes or len(axes) > 8:
            raise ValueError(f"Invalid planetary rotation axes in {path}")
        if any(isinstance(axis, bool) or not isinstance(axis, int) or axis not in (0, 2) for axis in axes):
            raise ValueError(f"Invalid planetary rotation axes in {path}")
        if not isinstance(angles, list) or len(angles) != len(axes):
            raise ValueError(f"Invalid planetary rotation angles in {path}")
        for index, angle in enumerate(angles):
            if not isinstance(angle, dict):
                raise ValueError(f"Invalid planetary rotation angles[{index}] in {path}")
            for name in ("offset_deg", "rate_deg_day"):
                _finite_rotation_value(angle.get(name), f"angles[{index}].{name}", path)
            if "quadratic_deg_day2" in angle:
                _finite_rotation_value(angle["quadratic_deg_day2"], f"angles[{index}].quadratic_deg_day2", path)
            terms = angle.get("terms", [])
            if not isinstance(terms, list):
                raise ValueError(f"Invalid planetary rotation angles[{index}].terms in {path}")
            for term in terms:
                _validate_rotation_term(term, f"angles[{index}].terms", path, angle_required=False)
        return
    raise ValueError(f"Unsupported planetary rotation kind in {path}")


def prepare_rotation(body_id, selection, epoch_jd_utc, *, duration_s=0.0, assumed_tai_minus_utc_s=None):
    receipt, data = rotation_resource(body_id, selection)
    result = PreparedRotation(data["frame_id"], body_id, data, epoch_jd_utc, receipt, assumed_tai_minus_utc_s)
    require_time_coverage(
        f"Planetary rotation {result.frame_id} ({Path(receipt.path).name})",
        data["valid_tdb_seconds"],
        (result.elapsed_tdb_s(0), result.elapsed_tdb_s(duration_s)),
    )
    r, d = result.evaluate(0.0)
    if (
        not np.all(np.isfinite(d))
        or not np.allclose(r @ r.T, np.eye(3), atol=2e-14, rtol=0.0)
        or np.linalg.det(r) < 0.999999999999
    ):
        raise ValueError("Invalid planetary rotation")
    return result
