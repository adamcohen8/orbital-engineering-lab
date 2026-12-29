"""GPS-time transmitter products. Positions in rotating terrestrial axes, meters."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from sim.data_io.precise import _validate_sp3_flags
from sim.data_io.time import parse_time
from sim.slr_tracking import C_LIGHT_KM_S

C = C_LIGHT_KM_S * 1000
OMEGA = 7.2921151467e-5
WEEK = 604800
ORIGIN = parse_time("1980-01-06T00:00:00", "GPS").tai_seconds


def gps_seconds(tag):
    return parse_time(tag, "GPS").tai_seconds - ORIGIN


@dataclass(frozen=True)
class Transmission:
    position_m: np.ndarray
    clock_s: float
    relativity_s: float
    issue_gps_s: float | None
    signal_delay_s: float = 0.0


class ProductGap(ValueError):
    """No supported, healthy product at this epoch."""


def _near_week(sow, epoch):
    return sow + WEEK * round((epoch - sow) / WEEK)


class Broadcast:
    """GPS LNAV or Galileo F/NAV E1/E5a on a GPS-aligned timeline.

    A message is usable only after its transmitted navigation frame. Archive
    replay by message time does not certify actual reception or latency.
    """

    mode = "broadcast"

    def __init__(self, document, *, cutoff_gps_s, receipt, message_duration_s=30.0):
        if (
            document.kind != "navigation"
            or not receipt
            or not math.isfinite(cutoff_gps_s)
            or not 0 <= message_duration_s <= 120
        ):
            raise ValueError("Expected identified navigation records and a finite availability cutoff")
        self.receipt = receipt
        self.cutoff = cutoff_gps_s
        self.records = {}
        self.message_duration_s = message_duration_s
        for r in document.records:
            sat = r["satellite"]
            f = r["orbit_fields"]
            if sat[0] not in "GE" or len(f) != 28 or any(f[i] is None for i in (*range(17), 18, 21, 22, 24)):
                raise ValueError("Incomplete navigation record")
            if sat[0] == "E" and (f[17] is None or not int(f[17]) & 2 or not int(f[17]) & 256):
                continue
            toc = gps_seconds(r["epoch"])
            toe = _near_week(f[8], toc)
            week = round((toe - f[8]) / WEEK)
            valid_week = f[18] == week or (sat[0] == "G" and f[18] == week % 1024)
            if not 0 <= f[8] < WEEK or not valid_week or abs(toe - toc) > 14400:
                raise ValueError("Inconsistent navigation week or time of ephemeris")
            if f[24] == 999999999 or not -WEEK <= f[24] < 2 * WEEK:
                continue
            issue = _near_week(f[24], toe) + message_duration_s
            if issue <= self.cutoff:
                self.records.setdefault(sat, []).append((issue, toe, toc, r))

    def state(self, sat, tag, offset_s=0.0):
        # Keep offsets separate from the large GPS epoch during light-time iteration.
        active = [v for v in self.records.get(sat, ()) if tag - v[0] + offset_s >= 0]
        if not active:
            raise ProductGap(f"No available navigation message for {sat}")
        issue, toe, toc, r = max(active, key=lambda item: item[0])
        f = r["orbit_fields"]
        tk = tag - toe + offset_s
        span = min(7200, 1800 * (f[25] or 4)) if sat[0] == "G" else 14400
        if f[21] != 0 or abs(tk) > span or abs(tag - toc + offset_s) > span or tag - issue + offset_s > 2 * span:
            raise ProductGap(f"Unhealthy or expired broadcast {sat}")
        e = f[5]
        a = f[7] ** 2
        if not 0 <= e < 1 or not 1e7 < a < 5e7:
            raise ValueError("Invalid GNSS broadcast ellipse")
        mu = 3.986005e14 if sat[0] == "G" else 3.986004418e14
        mean = f[3] + (math.sqrt(mu / a**3) + f[2]) * tk
        E = mean
        for _ in range(20):
            step = (E - e * math.sin(E) - mean) / (1 - e * math.cos(E))
            E -= step
            if abs(step) < 1e-14:
                break
        else:
            raise ValueError("Broadcast Kepler iteration did not converge")
        u = math.atan2(math.sqrt(1 - e * e) * math.sin(E), math.cos(E) - e) + f[14]
        c, s = math.cos(2 * u), math.sin(2 * u)
        r_m = a * (1 - e * math.cos(E)) + f[13] * c + f[1] * s
        u += f[4] * c + f[6] * s
        i = f[12] + f[16] * tk + f[9] * c + f[11] * s
        node = f[10] + (f[15] - OMEGA) * tk - OMEGA * f[8]
        x, y = r_m * math.cos(u), r_m * math.sin(u)
        pos = np.array(
            [
                x * math.cos(node) - y * math.cos(i) * math.sin(node),
                x * math.sin(node) + y * math.cos(i) * math.cos(node),
                y * math.sin(i),
            ]
        )
        dt = tag - toc + offset_s
        f0, f1, f2 = r["clock_coefficients"]
        rel = -2 * math.sqrt(mu * a) * e * math.sin(E) / C**2
        return Transmission(pos, f0 + dt * (f1 + dt * f2) + rel, rel, issue, f[22])


def _paired_coefficients(coeff, derivative):
    # The derivative has one fewer term. Padding with +0 preserves the
    # leading Horner addition of 0 * dt, including its sign for negative dt.
    packed = np.empty((9, 6))
    packed[:, :3] = np.frombuffer(coeff, dtype=float).reshape(9, 3)
    packed[:-1, 3:] = np.frombuffer(derivative, dtype=float).reshape(8, 3)
    packed[-1, 3:] = 0.0
    packed.flags.writeable = False
    return packed


def _finite_clock_pair(cv, k):
    if type(cv) is np.ndarray and cv.ndim == 1 and cv.dtype.type is np.float64 and k + 1 < cv.size:
        return math.isfinite(cv[k]) and math.isfinite(cv[k + 1])
    return np.isfinite(cv[k : k + 2]).all()


class Precise:
    """Retrospective SP3 positions and either matching CLK or embedded clocks."""

    mode = "postprocessed"

    def __init__(
        self,
        trajectories,
        *,
        receipt,
        realization,
        relativity_in_clock,
        clocks=None,
        orbit_step_s=300.0,
        clock_step_s=30.0,
    ):
        if (
            not receipt
            or not realization
            or type(relativity_in_clock) is not bool
            or not (0 < orbit_step_s <= 900 and 0 < clock_step_s <= 900)
        ):
            raise ValueError("Precise products need a frame, source, cadence and clock convention")
        self.receipt = receipt
        self.realization = realization
        self.included = relativity_in_clock
        self.step = orbit_step_s
        self.clock_step = clock_step_s if clocks is not None else orbit_step_s
        self.records = {}
        for tr in trajectories:
            sat = tr.object_id
            meta = tr.metadata
            if (
                sat in self.records
                or sat[0] not in "GE"
                or meta["sp3_time_system"] != "GPS"
                or meta["sp3_header"][46:51].strip() != realization
                or tr.center != "EARTH"
                or tr.frame != "ITRF"
            ):
                raise ValueError("Incompatible or duplicate SP3 trajectory")
            t = tr.epoch.tai_seconds - ORIGIN + tr.times_s
            if clocks is None:
                ct = t
                cv = np.array(
                    [
                        float("nan") if r["clock_microseconds"] is None else r["clock_microseconds"] * 1e-6
                        for r in meta["sp3_clock_records"]
                    ]
                )
            else:
                if sat not in clocks:
                    raise ProductGap(f"Missing precise clock {sat}")
                ct, cv = np.array(clocks[sat], dtype=float, copy=True).T
            if len(t) < 9 or len(ct) < 2 or not np.all(np.diff(t) > 0) or not np.all(np.diff(ct) > 0):
                raise ValueError("Precise interpolation needs ordered orbit and clock support")
            _validate_sp3_flags(meta["sp3_flags"], len(t), meta.get("discontinuity_sample_indices", ()))
            if np.any(np.all(tr.states[:, :3] == 0, axis=1)):
                raise ValueError("Missing SP3 position cannot enter precise interpolation support")
            if len(ct) != len(cv):
                raise ValueError("SP3 orbit, event and clock sample counts disagree")
            self.records[sat] = (t, tr.states[:, :3] * 1000, ct, cv, list(meta["sp3_flags"]))

        self._window = lru_cache(maxsize=1024)(self._window)
        self._paired = lru_cache(maxsize=128)(_paired_coefficients)

    def _window(self, sat, j):
        t, pos, _, _, flags = self.records[sat]
        window = slice(j - 4, j + 5)
        if j < 4 or j + 4 >= len(t) or np.any(np.abs(np.diff(t[window]) - self.step) > 1e-5):
            raise ProductGap(f"Insufficient continuous SP3 support for {sat}")
        if any(f.strip() and any(f[k : k + 1] in ("E", "P", "M") for k in (14, 15, 18, 19)) for f in flags[window]):
            raise ProductGap("SP3 event or predicted orbit inside interpolation support")
        # Fit once in local sample units. Differentiate this same interpolant
        # for the periodic relativistic correction.
        coeff = np.linalg.solve(np.vander(np.arange(-4, 5), increasing=True), pos[window])
        return coeff, coeff[1:] * np.arange(1, 9)[:, None]

    def state(self, sat, tag, offset_s=0.0):
        if sat not in self.records:
            raise ProductGap(f"No precise ephemeris for {sat}")
        t, _, ct, cv, _ = self.records[sat]
        # Absolute GPS seconds may round an emission offset onto a boundary.
        # Check the chosen clock bracket and nearest orbit node in local seconds.
        k = int(np.searchsorted(ct, tag + offset_s, side="right")) - 1
        if k >= 0 and tag - ct[k] + offset_s < 0:
            k -= 1
        if (
            k < 0
            or k + 1 >= len(ct)
            or ct[k + 1] - ct[k] > self.clock_step + 1e-6
            or not _finite_clock_pair(cv, k)
        ):
            raise ProductGap(f"Missing clock support for {sat}")
        half = self.step / 2
        j = int(np.searchsorted(t, tag + offset_s - half))
        if j < len(t) and tag - t[j] - half + offset_s > 0:
            j += 1
        elif j > 0 and tag - t[j - 1] - half + offset_s <= 0:
            j -= 1
        coeff, derivative = self._window(sat, j)
        dt = (tag - t[j] + offset_s) / self.step
        pv = None
        if (
            type(dt) is np.float64
            and math.isfinite(dt)
            and coeff.dtype == derivative.dtype == np.float64
            and coeff.shape == (9, 3)
            and derivative.shape == (8, 3)
        ):
            # Reuse immutable window content. Both coordinates and derivatives
            # are independent columns in one NumPy Horner pass.
            packed = self._paired(coeff.tobytes(), derivative.tobytes())
            try:
                with np.errstate(all="raise"):
                    pv = np.polynomial.polynomial.polyval(dt, packed)
            except FloatingPointError:
                # Replay exceptional inputs separately under the caller's error policy.
                pass
        if pv is None:
            p = np.polynomial.polynomial.polyval(dt, coeff)
            v = np.polynomial.polynomial.polyval(dt, derivative) / self.step
        else:
            p = pv[:3].copy()
            v = pv[3:] / self.step
        rel = 0.0 if self.included else -2 * float(p @ v) / C**2
        clock = cv[k] + (cv[k + 1] - cv[k]) * (tag - ct[k] + offset_s) / (ct[k + 1] - ct[k])
        return Transmission(p, float(clock + rel), rel, None)
