"""Forecast native measurements through OEL force, frame and signal owners."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from sim.data_io.time import parse_time
from sim.dynamics.orbit.frames import frame_context_from_mapping, transform_position
from sim.dynamics.orbit.ogp import ogp_propagate_teme
from sim.dynamics.orbit.tle import TLEElements, parse_tle_lines, tle_to_rv_eci_ogp
from sim.frame_time import epoch_julian_date
from sim.optical_tracking import los_to_ra_dec, ra_dec_to_los

from .formation_forces import configured_pair
from .fusion_measurements import number, sensor_prediction, vector
from .initial_orbit import _propagate_state, solve_gauss_angles_only_iod

_PRODUCTS = ContextVar("fusion_gnss_products", default=None)


@contextmanager
def bind_gnss_product(product, *, available_s):
    """Bind a trusted Python transmitter product for one offline analysis."""
    products = _PRODUCTS.get() or {}
    if not product.receipt or product.receipt in products:
        raise ValueError("Duplicate or missing GNSS receipt")
    token = _PRODUCTS.set({**products, product.receipt: (product, number(available_s))})
    try:
        yield
    finally:
        _PRODUCTS.reset(token)


def _mean_elements(eligible, weights):
    """One TEME sample per unique TLE epoch. Never give these samples independent prior weight."""
    from .ogp_od import fit_ogp_mean_elements_to_observations

    unique = {entry[0]: entry[-1] for entry in sorted(eligible, key=lambda x: x[:3])}
    if not 2 <= len(unique) <= 128:
        raise ValueError("Multi-epoch control requires 2..128 unique epochs")
    states = [ogp_propagate_teme(tle, 0.0) for tle in unique.values()]
    if any(s.error for s in states):
        raise ValueError("Invalid TLE epoch state")
    result = fit_ogp_mean_elements_to_observations(
        times_jd_utc=list(unique),
        positions_teme_km=[s.position_teme_km for s in states],
        velocities_teme_km_s=[s.velocity_teme_km_s for s in states],
        template_elements=list(unique.values())[-1],
        position_sigma_km=number(weights["position_sigma_km"]),
        velocity_sigma_km_s=number(weights["velocity_sigma_km_s"]),
    )
    if not result["solver"]["success"]:
        raise ValueError("Mean-element fit failed")
    return TLEElements(**result["estimated_elements"])


def gauss_seeds(rows):
    """Return all physical first/middle/last angle roots, with no catalog range."""
    points = sorted((r for r in rows if r["sensor"] == "optical"), key=lambda r: r["time_s"])
    distinct = {}
    for row in points:
        distinct.setdefault(row["time_s"], row)
    points = list(distinct.values())
    if len(points) < 3:
        return []
    triple = [
        dict(r, measurement_id=r["id"], los_eci=ra_dec_to_los(*r["values"]))
        for r in (points[0], points[len(points) // 2], points[-1])
    ]
    return [h.to_dict() for h in solve_gauss_angles_only_iod(triple)]


def independent_seed(rows, objects):
    from sim.earth_reference import EARTH_MU_KM3_S2

    states = []
    for name in objects:
        roots = gauss_seeds([r for r in rows if r["object"] == name])
        if len(roots) != 1:
            raise ValueError("Ambiguous or insufficient independent angles-only geometry")
        h = roots[0]
        state = np.asarray(h["state_eci_km_s"])
        t = h["epoch_time_s"]
        states.extend(_propagate_state(state, -t, mu_km3_s2=EARTH_MU_KM3_S2, max_step_s=10.0))
    return np.asarray(states)


def catalog_states(history, *, objects, epoch_utc, cutoff_s, times, batch=None):
    """Select latest eligible per object and keep the complete OGP trajectory."""
    jd = epoch_julian_date(parse_time(epoch_utc), "UTC")
    result, ids = [], []
    for name in objects:
        eligible = []
        for row in history:
            if row["object"] != name or number(row["available_s"]) > cutoff_s:
                continue
            elements = parse_tle_lines(*row["lines"], require_checksum=True)
            if elements.epoch_jd_utc <= jd + cutoff_s / 86400.0:
                eligible.append((elements.epoch_jd_utc, row["available_s"], row["id"], elements))
        if not eligible:
            raise ValueError("No eligible TLE")
        _, _, key, tle = max(eligible, key=lambda x: x[:3])
        if len({e[-1].norad_number for e in eligible}) != 1:
            raise ValueError("Catalog identities disagree")
        if batch is not None:
            tle = _mean_elements(eligible, batch)
        ids.append(key)
        result.append([np.concatenate(tle_to_rv_eci_ogp(tle, target_jd_utc=jd + t / 86400.0)) for t in times])
    return ids, np.concatenate(result, axis=1)


class NativeModel:
    def __init__(self, objects, epoch_utc, force_model, step_s, rows, *, feedback=None, cutoff_s=None):
        self.objects = objects
        self.cutoff_s = cutoff_s
        self.epoch = parse_time(epoch_utc)
        self.jd = epoch_julian_date(parse_time(epoch_utc), "UTC")
        end = max(number(r["time_s"]) for r in rows)
        step = number(step_s)
        if not (end > 0 and step > 0 and end / step <= 20000):
            raise ValueError("Invalid ONP duration or integration budget")
        self.times = np.unique([0.0, *(number(r["time_s"]) for r in rows)])
        if any(r["sensor"] in ("radio", "laser") for r in rows):
            if any(
                force_model.get(k, {}).get("impulses") or force_model.get(k, {}).get("burns")
                for k in ("chief", "deputy")
            ):
                raise ValueError("Signal interpolation across events is unsupported")
            # A transmit-tagged laser normal point bounces after its tag.
            # Bound the interpolation window explicitly instead of extrapolating.
            tail = 1.0 if any(r["sensor"] == "laser" and r["request"]["epoch_event"] == 2 for r in rows) else 0.0
            self.times = np.union1d(self.times, np.r_[np.arange(0.0, end + tail, step), end + tail])
        self.feedback = feedback
        if feedback:
            start = number(feedback["origin_s"])
            if len(objects) != 2 or not 0 <= start < end or any(r["sensor"] in ("radio", "laser") for r in rows):
                raise ValueError("Feedback requires a pair and geometric observations")
            self.times = np.union1d(self.times, [start])
        names = objects if len(objects) == 2 else [objects[0], "unused"]
        self.vehicles = configured_pair(force_model, epoch_utc, names, step, self.times)
        self.index = {t: i for i, t in enumerate(self.times)}

    def history(self, state):
        history = np.concatenate(
            [
                vehicle.trajectory(state[6 * i : 6 * i + 6], self.times)
                for i, vehicle in enumerate(self.vehicles[: len(self.objects)])
            ],
            axis=1,
        )

        if self.feedback:
            from sim.utils.frames import eci_relative_to_ric_rect, ric_rect_state_to_eci

            from .formation_interventions import simulate_feedback

            k = self.index[self.feedback["origin_s"]]
            x = history[k]
            rel = eci_relative_to_ric_rect(x[6:], x[:6], numeric_backend="python")
            trajectory = simulate_feedback(rel, self.times[k:], **self.feedback)
            for row, state_ric in zip(history[k:], trajectory, strict=True):
                row[6:] = ric_rect_state_to_eci(state_ric, row[:3], row[3:6], numeric_backend="python")
        return history

    def predict(self, state, rows):
        return self.sample(self.history(state), rows)

    def sample(self, history, rows):
        values, interpolators = [], {}
        for r in rows:
            body = self.objects.index(r["object"])
            t, kind = r["time_s"], r["sensor"]
            states = history[:, 6 * body : 6 * body + 6]
            x = states[self.index[t]]
            if kind == "position":
                values.extend(x[:3])
            elif kind == "optical":
                values.extend(los_to_ra_dec(x[:3] - vector(r["observer_eci_km"], 3)))
            elif kind == "gnss_code":
                from .gnss_products import ORIGIN

                c = r["calibration"]
                product, available = (_PRODUCTS.get() or {}).get(c["orbits"], (None, None))
                if product is None or self.cutoff_s is None or available > self.cutoff_s:
                    raise ValueError("Unavailable GNSS orbit and clock product")
                request = r["request"]
                epoch = request["epoch"]
                if (
                    len(epoch["signals"]) != 1
                    or abs(number(epoch["tag"]) - (self.epoch.tai_seconds - ORIGIN + t)) > 1e-6
                ):
                    raise ValueError("Expected one scheduled GNSS signal at the given GPS tag")
                frames = c["frames"]
                if "eop_path" in frames:
                    raise ValueError("Use embedded Earth orientation for fusion")
                context = frame_context_from_mapping(frames, jd_utc_start=self.jd)
                xyz = transform_position(x[:3], "eci", "ecef", t_s=t, context=context)
                packet = sensor_prediction(kind, dict(request, product=product, receiver_ecef_m=xyz * 1000), c)
                values.append(number(packet["values"][0]["value"]))
            elif kind in ("radio", "laser"):
                if body not in interpolators:
                    interpolators[body] = CubicHermiteSpline(
                        self.times, states[:, :3], states[:, 3:], extrapolate=False
                    )
                path = interpolators[body]
                request = r["request"]
                if "eop_path" in request or request.get("frame_model", "simple") != "simple":
                    raise ValueError("External frame files are unsupported in a fusion request")
                if kind == "radio":
                    if request["time_s"] != t or abs(request["time_jd_utc"] - self.jd - t / 86400.0) > 1e-8:
                        raise ValueError("Inconsistent receive epoch")
                    args = dict(spacecraft_position_km=path, epoch_jd_utc=self.jd)
                else:
                    if request["epoch_offset_s"] != t or abs(request["epoch_jd_utc"] - self.jd) > 1e-8:
                        raise ValueError("Inconsistent laser epoch")
                    args = dict(state_at_offset_s=lambda s, p=path, base=t: p(base + s))
                packet = sensor_prediction(kind, request, r["calibration"], **args)
                values.append(number(packet["values"][0]["value"]))
            else:
                raise ValueError("Unsupported measurement profile")
        return np.asarray(values)
