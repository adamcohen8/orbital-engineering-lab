"""Opt-in owner sampling. Only plain, allowlisted values cross the view boundary."""

from __future__ import annotations

import math

from .contracts import Error, names
from .views import TELEMETRY


def _ns(tag):
    return str(tag["ticks"] * tag["tick_period_ns"])


def _numbers(row, keys):
    return {k: float(row[k]) for k in keys if isinstance(row.get(k), (int, float)) and math.isfinite(row[k])} or None


def _navigation(record):
    """Only accept reported onboard estimates. No snapshot belief or truth fallback."""
    fields = {f["name"]: f["value"] for f in record["fields"]}
    tag = record["generated_at"]
    if (fields.get("representation") != "navigation_estimate" or fields.get("frame_id") != "OEL/ECI/J2000"
            or fields.get("frame_registry_version") != "frames-v1" or tag["validity"] != "valid"):
        return None
    q = [fields.get("q_" + axis) for axis in "wxyz"]
    if (not all(type(v) in (int, float) and math.isfinite(v) for v in q)
            or abs(math.hypot(*q) - 1) > 1e-5):
        return None
    return dict(q_bn_wxyz=q, generated_onboard_ns=_ns(tag), reset=str(tag["reset_counter"]),
                source="oel.navigation_state.v1", frame="OEL/ECI/J2000")


def _sensor(packet):
    if packet is None:
        return None
    sample = packet["sample"]
    return dict(source="star_tracker.v1", frame=sample["frame"]["name"],
                sample_onboard_ns=_ns(sample["sample_time"]), delivery_onboard_ns=_ns(packet["delivery"]),
                validity=packet["quality"]["validity"],
                q_sensor_from_inertial=list(sample["payload"]["quat_sensor_from_inertial"]))


class Telemetry:
    """Fixed source set per generation. No work depends on the number of readers."""

    def __init__(self, session, channels, objects):
        self.channels = names(channels)
        if not set(self.channels) <= set(TELEMETRY):
            raise Error("unknown_telemetry")
        self.session = session
        self.cfg = session.config.scenario
        self.stacks = {k: v for k, v in objects.items() if getattr(v, "flight_software", None)}
        self.outage = set()
        self._seen = {}
        self.stations = []
        if "access" in self.channels:
            from sim.dynamics.orbit.frames import frame_context_from_mapping

            sim = self.cfg.simulator
            self.stations = [s for s in self.cfg.ground_stations if s.enabled]
            if not 1 <= len(self.stations) <= 32 or sim.initial_jd_utc is None:
                raise Error("station_context_required")
            self.context = frame_context_from_mapping(dict(sim.frames or {}), jd_utc_start=sim.initial_jd_utc)

    def link(self, key, available):
        """Model a display-link outage only. The flight stack is unaffected."""
        if type(available) is not bool or key not in self.stacks or "navigation" not in self.channels:
            raise Error("navigation_unavailable")
        if available:
            self.outage.discard(key)
        else:
            self.outage.add(key)

    def _access(self, snapshot, poses):
        import numpy as np

        from sim.ground_stations import evaluate_ground_station_access

        histories, _ = evaluate_ground_station_access(
            ground_stations=self.stations, t_s=np.array([snapshot.time_s]),
            truth_hist={k: np.asarray([v[:3]]) for k, v in poses.items()},
            jd_utc_start=self.cfg.simulator.initial_jd_utc, frame_context=self.context,
        )
        return {k: [dict(station=station, visible=items["targets"][k]["access"][0],
                         elevation_deg=items["targets"][k]["elevation_deg"][0], range_km=items["targets"][k]["range_km"][0])
                    for station, items in histories.items()] for k in poses}

    def _flight(self, key, row, old, now):
        if key not in self.stacks:
            return
        if "bench" in row:
            row["bench"] = self.session.flight_software_progress(key)
        if "sensor" in row:
            row["sensor"] = _sensor(self.session.star_tracker_observation(key))
        if "navigation" not in row and "mission" not in row:
            return
        stack = self.stacks[key]
        params = stack.flight_software.params or {}
        mode = params.get("navigation_initialization", "cold" if stack.knowledge else "ideal")
        for r in self.session.flight_software_observations(key)["telemetry"]:
            if "mission" in row and r["topic"] == "fsw.attitude_reference.status":
                fields = {f["name"]: f["value"] for f in r["fields"]}
                row["mission"] = dict(mode=fields.get("adcs_operational_mode"),
                                      error_rad=fields.get("attitude_error_rad"),
                                      generated_onboard_ns=_ns(r["generated_at"]))
            if ("navigation" in row and r["topic"] == "oel.navigation_state.v1"
                    and mode != "ideal" and key not in self.outage):
                row["navigation"] = _navigation(r)
        if "navigation" not in row:
            return
        nav = row["navigation"]
        last = old.get("navigation")
        if key in self.outage and last:
            nav = dict(last)
        if nav:
            stamp = nav["reset"], nav["generated_onboard_ns"]
            prior = self._seen.get(key)
            same = prior is not None and stamp == prior[0]
            first = prior[1] if same else now
            self._seen[key] = stamp, first
            age = now - first
            if age <= 2 * self.cfg.simulator.dt_s + math.ulp(now):
                row["navigation"] = dict(nav, first_seen_s=first, held_s=age,
                                         status="stale" if same or key in self.outage else "fresh")
            else:
                row["navigation"] = None

    def capture(self, snapshot, poses, pair, previous):
        if not self.channels:
            return {}
        access = self._access(snapshot, poses) if self.stations else {}
        port = None
        if pair and "mechanism" in self.channels:
            obs = self.session.docking_observation()["current"]
            port = {k: obs[k] for k in ("phase", "gap_m", "angle_rad", "lateral_m",
                                        "normal_speed_m_s", "capture_armed", "hard_mate_requested") if k in obs}
        for key in self._seen.keys() - poses.keys():
            del self._seen[key]
        result = {}
        for key in poses:
            row = dict.fromkeys(self.channels)
            if ("actuation" in row and snapshot.step_index and key in snapshot.applied_thrust
                    and key in snapshot.applied_torque):
                a, t = snapshot.applied_thrust[key], snapshot.applied_torque[key]
                if all(map(math.isfinite, (*a, *t))):
                    row["actuation"] = dict(accel_eci_km_s2=a.tolist(), torque_body_n_m=t.tolist())
            if "mechanism" in row and key in pair:
                row["mechanism"] = port
            if "access" in row:
                row["access"] = access.get(key)
            values = snapshot.spacecraft_resources.get(key, {})
            if "resources" in row:
                row["resources"] = _numbers(values, ("battery_soc", "battery_energy_wh", "solar_generation_w"))
            if "environment" in row:
                row["environment"] = _numbers(values, ("sunlit_fraction", "solar_irradiance_w_m2"))
            self._flight(key, row, previous.fields.get(key, {}) if previous else {}, snapshot.time_s)
            result[key] = row
        return result
