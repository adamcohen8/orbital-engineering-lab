"""Spaceborne GPS/Galileo GNSS measurements, in meters and GPS seconds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping

import numpy as np

from sim import rust_gnss_backend
from sim.estimation.gnss_products import OMEGA, C, ProductGap, gps_seconds
from sim.estimation.receiver_quality import GNSSSignalQualityModel, normalize_gnss_signal_quality_model
from sim.numeric_backend import normalize_numeric_backend

FREQUENCIES = {"G": {"1": 1575.42e6, "2": 1227.60e6, "5": 1176.45e6}, "E": {"1": 1575.42e6, "5": 1176.45e6}}


@dataclass(frozen=True)
class SignalPair:
    code: tuple[str, str]
    phase: tuple[str, str]
    sigma_code_m: float
    sigma_phase_m: float
    code_bias_m: tuple[float, float] = (0.0, 0.0)
    phase_bias_m: tuple[float, float] = (0.0, 0.0)

    def weights(self, system):
        if system not in FREQUENCIES or any(
            len(v) != 2 for v in (self.code, self.phase, self.code_bias_m, self.phase_bias_m)
        ):
            raise ValueError("Expected two frequencies per GNSS pair")
        for names, kind in ((self.code, "C"), (self.phase, "L")):
            if any(
                len(n) != 3
                or n[0] != kind
                or n[1] not in FREQUENCIES[system]
                or n[2]
                not in ({"1": "CSLXPWYMN", "2": "CDSLXPWYMN", "5": "IQX"} if system == "G" else {"1": "ABCXZ", "5": "IQX"})[n[1]]
                for n in names
            ):
                raise ValueError("Unsupported GNSS signal")
        if [x[1] for x in self.phase] != [x[1] for x in self.code] or self.code[0][1] == self.code[1][1]:
            raise ValueError("Duplicate or inconsistent frequency pair")
        if system == "G" and "1" not in {n[1] for n in self.code}:
            raise ValueError("GPS signal pairs require L1")
        if (
            min(self.sigma_code_m, self.sigma_phase_m) <= 0
            or not np.isfinite([self.sigma_code_m, self.sigma_phase_m, *self.code_bias_m, *self.phase_bias_m]).all()
        ):
            raise ValueError("Invalid GNSS noise or calibration")
        f = np.array([FREQUENCIES[system][x[1]] for x in self.code])
        return f, np.array([f[0] ** 2, -(f[1] ** 2)]) / (f[0] ** 2 - f[1] ** 2)


def _finite_pair(values):
    if type(values) is np.ndarray and values.dtype.type is np.float64:
        return values.shape == (2,) and math.isfinite(values[0]) and math.isfinite(values[1])
    return np.shape(values) == (2,) and np.isfinite(values).all()


def _validate_covariance(q):
    if not np.allclose(q, q.T) or not np.isfinite(q).all():
        raise ValueError("Invalid dual-frequency covariance")
    np.linalg.cholesky(q)


@lru_cache(maxsize=64)
def _validate_fixed_covariance(raw):
    # Code and phase observations repeat the same noise matrix many times.
    # Cache successful checks by exact content, never by mutable array identity.
    q = np.frombuffer(raw, dtype=float).reshape(2, 2)
    with np.errstate(all="raise"):
        _validate_covariance(q)


def ionosphere_free(values, covariance, weights, *, numeric_backend="rust"):
    """Apply the same linear transform to measurements and full noise covariance."""
    a = np.asarray(weights, float)
    q = np.asarray(covariance, float)
    if not _finite_pair(values) or not _finite_pair(a) or q.shape != (2, 2):
        raise ValueError("Invalid dual-frequency covariance")
    try:
        _validate_fixed_covariance(q.tobytes())
    except FloatingPointError:
        # Re-evaluate exceptional inputs under the caller's warning/error policy.
        _validate_covariance(q)
    if normalize_numeric_backend(numeric_backend) == "rust":
        return rust_gnss_backend.ionosphere_free(values, covariance, weights)
    return float(a @ values), float(a @ q @ a)


def observations(
    document, pairs, *, receipt, source_corrections, receiver_clock_applied, first=0, stop=None, cislunar=False,
    numeric_backend="rust",
):
    """Preserve native code, phase and lock flags even if a pair is incomplete."""
    if document.kind != "observation" or not receipt or type(receiver_clock_applied) is not bool:
        raise ValueError("A receiver record needs observation provenance and a clock convention")
    if type(cislunar) is not bool:
        raise ValueError("cislunar must be a boolean")
    if first < 0 or (stop is not None and stop <= first):
        raise ValueError("Invalid receiver epoch window")
    for line in document.header:
        if line[60:].strip() == "RCV CLOCK OFFS APPL" and int(line[:6]) != int(receiver_clock_applied):
            raise ValueError("Receiver clock convention disagrees with RINEX")
    config = {k: p.weights(k) for k, p in pairs.items()}
    epochs = []
    for index, record in enumerate(document.records[first:stop], first):
        if record["time_system"] != "GPS":
            raise ValueError("Receiver epochs must be explicitly GPS aligned")
        tag = gps_seconds(record["epoch"])
        epoch = dict(
            tag=tag,
            epoch=record["epoch"],
            source=receipt,
            index=index,
            flag=record["flag"],
            receiver_clock_applied=receiver_clock_applied,
            clock_hint_s=record["receiver_clock_offset_s"],
            source_corrections=source_corrections,
            signals=[],
            excluded=[],
        )
        if cislunar:
            epoch["cislunar"] = True
        seen = set()
        for sat in record["satellites"]:
            sv = sat["satellite"]
            if sv in seen:
                raise ValueError("Duplicate satellite/signal in receive epoch")
            seen.add(sv)
            native = sat["observations"]
            system = sv[0]
            pair = pairs.get(system)
            if not pair or any(native.get(k, {}).get("value") is None for k in pair.code):
                epoch["excluded"].append(dict(sv=sv, reason="unsupported or missing code pair", native=native))
                continue
            f, w = config[system]
            codes = np.array([native[k]["value"] for k in pair.code])
            if not np.isfinite(codes).all() or np.min(codes) <= 0:
                epoch["excluded"].append(dict(sv=sv, reason="invalid pseudorange", native=native))
                continue
            code, var = ionosphere_free(
                codes - pair.code_bias_m, np.eye(2) * pair.sigma_code_m**2, w,
                numeric_backend=numeric_backend,
            )
            item = dict(
                sv=sv,
                native=native,
                code_ids=list(pair.code),
                phase_ids=list(pair.phase),
                frequencies_hz=f.tolist(),
                weights=w.tolist(),
                code_m=code,
                code_var=var,
                code_bias_m=list(pair.code_bias_m),
                phase_bias_m=list(pair.phase_bias_m),
                phase_m=None,
                loss=False,
            )
            # RINEX 3.05 section 6.7 permits either zeros or blanks for missing observations.
            if all(native.get(k, {}).get("value") not in (None, 0.0) for k in pair.phase):
                lli = [int(native[k]["lli"].strip() or 0) for k in pair.phase]
                item["loss"] = any(flag & 1 for flag in lli)
                if not any(flag & 2 for flag in lli):
                    phase = np.array([native[k]["value"] for k in pair.phase]) * C / f - pair.phase_bias_m
                    item["phase_m"], item["phase_var"] = ionosphere_free(
                        phase, np.eye(2) * pair.sigma_phase_m**2, w,
                        numeric_backend=numeric_backend,
                    )
                    item["geometry_free_m"] = float(phase[0] - phase[1])
                else:
                    item["phase_exclusion"] = "unresolved half-cycle"
            else:
                item["phase_exclusion"] = "missing phase pair"
            epoch["signals"].append(item)
        epochs.append(epoch)
    if not epochs or any(b["tag"] <= a["tag"] for a, b in zip(epochs, epochs[1:])):
        raise ValueError("Expected increasing GNSS receiver epochs")
    return epochs


def path(
    product, sv, tag, receiver_m, *, receive_offset_s=0.0, transmitter_offset_m=(0.0, 0.0, 0.0), cislunar=False
):
    """Solve geometric transmit time, rotating transmit axes into receive axes."""
    if type(cislunar) is not bool:
        raise ValueError("cislunar must be a boolean")
    # Preserve the one-second Earth admission bound. Lunar paths can
    # exceed a light-second even before receiver clock and code biases.
    limit_m = (2.0 if cislunar else 1.0) * C
    transmitter_offset_m = np.asarray(transmitter_offset_m, float)
    if transmitter_offset_m.shape != (3,) or not np.isfinite(transmitter_offset_m).all():
        raise ValueError("Expected transmitter antenna offset in ECEF meters")
    tau = 0.075
    for _ in range(10):
        tx = product.state(sv, tag, receive_offset_s - tau)
        x, y, z = tx.position_m + np.asarray(transmitter_offset_m)
        a = OMEGA * tau
        co, si = math.cos(a), math.sin(a)
        delta = receiver_m - np.array([co * x + si * y, -si * x + co * y, z])
        distance = float(np.linalg.norm(delta))
        if not np.isfinite(distance) or not 1.0 < distance < limit_m:
            raise ValueError("Invalid GNSS path length")
        if abs(tau - distance / C) < 1.0e-13:
            break
        tau = distance / C
    else:
        raise ValueError("GNSS light time did not converge")
    geom = distance - float(np.linalg.norm(receiver_m - [x, y, z]))
    return (
        distance - C * tx.clock_s,
        delta / distance,
        dict(
            geometric_m=distance - geom,
            earth_rotation_m=geom,
            transmit_offset_s=receive_offset_s - tau,
            flight_time_s=tau,
            clock_m=-C * (tx.clock_s - tx.relativity_s),
            relativity_m=-C * tx.relativity_s,
            message_available_gps_s=tx.issue_gps_s,
            transmitter_ecef_m=tx.position_m.tolist(),
            transmitter_antenna_m=list(transmitter_offset_m),
            group_delay_s=tx.signal_delay_s,
        ),
    )


def code_block(epoch, product, position, clock, *, isb=0.0, allow_missing=False, numeric_backend="rust"):
    """A positive receiver clock increases pseudorange. Satellite clock is subtracted."""
    normalize_numeric_backend(numeric_backend)
    rx_offset = np.asarray(epoch.get("receiver_offset_m", [0.0, 0.0, 0.0]))
    if rx_offset.shape != (3,) or not np.isfinite(rx_offset).all():
        raise ValueError("Expected receiver antenna offset in ECEF meters")
    adjusted = position + rx_offset
    receive = 0.0 if epoch["receiver_clock_applied"] else -clock / C
    rows = []
    rejected = []
    for m in epoch["signals"]:
        sv = m["sv"]
        try:
            computed, los, ledger = path(
                product,
                sv,
                epoch["tag"],
                adjusted,
                receive_offset_s=receive,
                cislunar=epoch.get("cislunar", False),
                transmitter_offset_m=m.get("transmitter_offset_m", (0.0, 0.0, 0.0)),
            )
        except ProductGap as exc:
            if not allow_missing:
                raise
            rejected.append(dict(sv=sv, reason=str(exc), native=m["native"]))
            continue
        if epoch.get("cislunar", False):
            ledger["cislunar"] = True
        bias = isb if sv[0] == "E" else 0.0
        ledger.update(
            receiver_clock_m=clock,
            inter_system_m=bias,
            receiver_antenna_m=rx_offset.tolist(),
            signal_bias_removed_m=m["code_bias_m"],
            media="first-order ionosphere removed by dual frequency",
            product=product.receipt,
            mode=product.mode,
        )
        rows.append((m, computed + clock + bias, los, ledger))
    return rows, rejected


def acquire(
    epoch,
    product,
    *,
    initial_ecef_m=None,
    systems=("G",),
    max_condition=1e5,
    signal_quality_model: GNSSSignalQualityModel | Mapping[str, Any] | None = None,
    numeric_backend="rust",
):
    """Iterated code-only solution from an independent seed or Earth's center."""
    if systems not in (("G",), ("E",), ("G", "E")) or not np.isfinite(max_condition) or max_condition <= 1:
        raise ValueError("Invalid GNSS acquisition policy")
    if len({m["sv"] for m in epoch["signals"]}) != len(epoch["signals"]):
        raise ValueError("Duplicate GNSS observation")
    n = 5 if len(systems) == 2 else 4
    quality_model = normalize_gnss_signal_quality_model(signal_quality_model)
    x = np.zeros(n)
    if initial_ecef_m is not None:
        x[:3] = initial_ecef_m
    for iteration in range(15):
        rows, excluded = code_block(
            epoch, product, x[:3], x[3], isb=x[4] if n == 5 else 0.0,
            allow_missing=True, numeric_backend=numeric_backend,
        )
        if quality_model is not None:
            rejected = [m for m, *_ in rows if not quality_model.accepts(m)]
            excluded.extend(dict(sv=m["sv"], reason="signal-quality policy", native=m["native"]) for m in rejected)
            rows = [item for item in rows if quality_model.accepts(item[0])]
        if len(rows) < n or {r[0]["sv"][0] for r in rows} != set(systems):
            raise ValueError("Insufficient receiver geometry or unobservable inter-system bias")
        H = np.array([[*los, 1.0, float(m["sv"][0] == "E")][:n] for m, _, los, _ in rows])
        variances = [m["code_var"] for m, *_ in rows]
        v = np.array([m["code_m"] - pred for m, pred, _, _ in rows])
        if quality_model is None:
            sigma = np.sqrt(variances)
            A = H / sigma[:, None]
            weighted = v / sigma
        else:
            factor = np.linalg.cholesky(quality_model.covariance([m for m, *_ in rows], variances))
            A = np.linalg.solve(factor, H)
            weighted = np.linalg.solve(factor, v)
        dx, _, rank, s = np.linalg.lstsq(A, weighted, rcond=None)
        if rank < n or s[0] / s[-1] > max_condition:
            raise ValueError("Weak GNSS geometry")
        if np.linalg.norm(dx) < 1e-4:
            return dict(
                position_m=x[:3].tolist(),
                clock_m=float(x[3]),
                isb_m=float(x[4]) if n == 5 else None,
                rank=int(rank),
                condition=float(s[0] / s[-1]),
                iterations=iteration + 1,
                used=[m["sv"] for m, *_ in rows],
                covariance=np.linalg.inv(A.T @ A).tolist(),
                residual_m=v.tolist(),
                excluded=excluded,
            )
        x += dx
    raise ValueError("GNSS acquisition did not converge")


def segment_phase(rows, *, max_gap_s, slip_m, clock_jump_m):
    """Assign one float ambiguity to each uninterrupted dual-frequency arc.

    A phase change is a derived count, never an additional independent update.
    This detector uses the geometry-free observable, native lock indicators
    and clock solutions from current/past code only.
    """
    if min(max_gap_s, slip_m, clock_jump_m) <= 0 or not np.isfinite([max_gap_s, slip_m, clock_jump_m]).all():
        raise ValueError("Continuity thresholds must be finite and positive")
    events, arcs, jumps = [], [], []
    previous = {}
    last_clock = None
    active = set()
    for row in rows:
        t = row["time_s"]
        clock = row["solution"]["clock_m"]
        reset = row["flag"] == 1 or (last_clock is not None and abs(clock - last_clock) > clock_jump_m)
        if reset:
            jumps.append(t)
            events.append(
                dict(time_s=t, reason="clock_reset", change_m=None if last_clock is None else clock - last_clock)
            )
        last_clock = clock
        seen = set()
        for m in row["signals"]:
            if m["phase_m"] is None:
                continue
            key = (m["sv"], *m["phase_ids"])
            seen.add(key)
            last = previous.get(key)
            reasons = []
            if not last:
                reasons.append("start")
            elif key not in active or t - last[0] > max_gap_s:
                reasons.append("gap")
            elif abs(m["geometry_free_m"] - last[1]["geometry_free_m"]) > slip_m:
                reasons.append("cycle_slip")
            if reset:
                reasons.append("clock_reset")
            if m["loss"]:
                reasons.append("loss_of_lock")
            if reasons:
                arc = f"float_{m['sv']}_{len(arcs)}"
                arcs.append(arc)
                # Center an uninformative meter-domain float at the first
                # phase minus code. The code is still counted exactly once.
                m.update(arc=arc, origin_m=m["phase_m"] - m["code_m"])
                events.append(dict(time_s=t, sv=m["sv"], arc=arc, reasons=reasons, origin_m=m["origin_m"]))
            else:
                old = last[1]
                m.update(
                    arc=old["arc"],
                    origin_m=old["origin_m"],
                    interval_s=t - last[0],
                    phase_change_m=m["phase_m"] - old["phase_m"],
                    phase_counts={k: m["native"][k]["value"] - old["native"][k]["value"] for k in m["phase_ids"]},
                )
            previous[key] = (t, m)
        active = seen
    return arcs, jumps, events
