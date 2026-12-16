"""Runtime facade over the separate prepared Rust planetary plan."""

from __future__ import annotations

import math

import numpy as np

from sim.dynamics.orbit.integrators import (
    AdaptiveStepInfo,
    combine_adaptive_step_info,
    integrate_adaptive,
    rk4_step_state,
)


class PlanetaryForcePlan:
    numeric_backend = "rust"

    def __init__(
        self,
        environment,
        *,
        mass_kg,
        cd=0.0,
        drag_area_m2=0.0,
        cr=0.0,
        srp_area_m2=0.0,
        detailed_forces=None,
        numeric_backend="rust",
        object_id=None,
    ):
        if numeric_backend != "rust":
            raise ValueError("Planetary ONP uses the Rust backend; select numeric_backend=rust")
        self.environment = environment
        self.object_id = object_id
        materials = environment.selections.get("yarkovsky", {})
        if materials and object_id is None:
            raise ValueError("PlanetaryForcePlan requires object_id for a per-object Yarkovsky selection")
        self.yarkovsky = materials.get(object_id)
        schedules = environment.selections.get("propulsion", {})
        if schedules and object_id is None:
            raise ValueError("PlanetaryForcePlan requires object_id for a per-object propulsion schedule")
        self.schedule = schedules.get(object_id)
        self.boundaries = sorted(
            {burn[key] for burn in (self.schedule or {}).get("burns", []) for key in ("start_s", "end_s")}
        )
        self.mass_kg, self.cd, self.drag_area_m2, self.cr, self.srp_area_m2 = map(
            float, (mass_kg, cd, drag_area_m2, cr, srp_area_m2)
        )
        if detailed_forces is not None and not callable(getattr(detailed_forces, "evaluate", None)):
            raise ValueError("detailed_forces must provide evaluate(t_s, state_km_km_s)")
        if detailed_forces is not None:
            drag_replaced = getattr(detailed_forces, "replaces_isotropic_drag", False)
            srp_replaced = getattr(detailed_forces, "replaces_isotropic_srp", False)
            if type(drag_replaced) is not bool or type(srp_replaced) is not bool:
                raise ValueError("detailed force replacement flags must be booleans")
            detailed_mass = getattr(detailed_forces, "mass_kg", None)
            if detailed_mass is not None:
                try:
                    detailed_mass = float(detailed_mass)
                except (TypeError, ValueError) as exc:
                    raise ValueError("detailed_forces.mass_kg must be finite and positive") from exc
                if not math.isfinite(detailed_mass) or detailed_mass <= 0.0:
                    raise ValueError("detailed_forces.mass_kg must be finite and positive")
                if not math.isclose(detailed_mass, self.mass_kg, rel_tol=1.0e-12, abs_tol=1.0e-12):
                    raise ValueError("detailed_forces.mass_kg must match the planetary object mass_kg")
            if drag_replaced and environment.selections["drag"]["enabled"] and self.cd * self.drag_area_m2 > 0.0:
                raise ValueError("Detailed surface drag cannot be combined with isotropic planetary drag")
            if srp_replaced and environment.selections["srp"]["enabled"] and self.cr * self.srp_area_m2 > 0.0:
                raise ValueError("Detailed surface SRP cannot be combined with isotropic planetary SRP")
        self.detailed_forces = detailed_forces
        if detailed_forces is not None:
            self.boundaries = sorted(set(self.boundaries).union(getattr(detailed_forces, "boundaries", ())))
        from .native import prepare_native_plan

        self.native = prepare_native_plan(self)

    def propulsion_interval(self, start_s, stop_s):
        """Mean thrust acceleration, scalar delta-v and peak for a retained interval."""
        impulse = np.zeros(3)
        total_dv = 0.0
        peak = 0.0
        for burn in self.schedule["burns"]:
            left = max(start_s, burn["start_s"])
            right = min(stop_s, burn["end_s"])
            if left >= right:
                continue
            if "isp_s" in burn:
                force = np.asarray(burn["thrust_j2000_n"])
                magnitude = np.linalg.norm(force)
                if magnitude == 0.0:
                    continue
                exhaust = 9.80665 * burn["isp_s"]
                fraction = magnitude * (right - left) / (exhaust * self.native.mass_at(left))
                dv = -exhaust * math.log1p(-fraction)
                impulse += (force / magnitude) * dv
                peak = max(peak, magnitude / self.native.mass_at(right))
            else:
                accel = np.asarray(burn["acceleration_j2000_m_s2"])
                magnitude = np.linalg.norm(accel)
                impulse += accel * (right - left)
                dv = magnitude * (right - left)
                peak = max(peak, magnitude)
            total_dv += dv
        average = impulse / (1000.0 * (stop_s - start_s)) if stop_s > start_s else impulse
        return average, total_dv, peak / 1000.0

    def stage(self, t_s, x):
        total, diagnostics, components = self.native.stage(float(t_s), np.asarray(x, dtype=float).tolist())
        names = ["point_mass", "harmonics", "drag", "srp"]
        names += [f"third_body_{b['target_center_id']}" for b in self.environment.selections["third_bodies"]]
        if "schwarzschild" in self.environment.selections:
            names.append("schwarzschild")
        if self.yarkovsky is not None:
            if self.yarkovsky.get("diurnal", True):
                names.append("yarkovsky")
            if self.yarkovsky.get("seasonal", False):
                names.append("seasonal_yarkovsky")
        if self.schedule:
            names.append("propulsion")
        if self.environment.additional_gravity is not None:
            names += [
                f"additional_gravity_{b['target_center_id']}" for b in self.environment.additional_gravity.sources
            ]
        force_components = dict(zip(names, components))
        if self.detailed_forces is not None:
            detailed = self.detailed_forces.evaluate(float(t_s), np.asarray(x, dtype=float))
            if not isinstance(detailed, dict) or not detailed:
                raise ValueError("detailed_forces.evaluate must return a nonempty mapping")
            for name, value in detailed.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("detailed force component names must be nonempty strings")
                if name in force_components:
                    raise ValueError(
                        f"detailed force component {name!r} conflicts with a native force component"
                    )
                vector = np.asarray(value, dtype=float)
                if vector.shape != (3,) or not np.all(np.isfinite(vector)):
                    raise ValueError(f"detailed force component {name!r} must be a finite three-vector")
                force_components[name] = vector
                total = np.asarray(total, dtype=float) + vector
        return np.asarray(total), {
            "altitude_km": diagnostics[0],
            "density_kg_m3": diagnostics[1],
            "relative_speed_m_s": diagnostics[2],
            "within_atmosphere_domain": bool(diagnostics[3]),
            "forces_km_s2": force_components,
            "evaluation_backend": "rust",
        }


class PlanetaryPropagator:
    state_frame = "planetary_inertial"
    model = "two_body"
    numeric_backend = "rust"

    def __init__(self, plan, settings):
        self.plan = plan
        self.integrator = settings.get("integrator", "rk4")
        atol, rtol = settings.get("adaptive_atol"), settings.get("adaptive_rtol")
        self.atol = 1.0e-10 if atol is None else float(atol)
        self.rtol = 1.0e-10 if rtol is None else float(rtol)
        self.last_adaptive_info = None
        substep = settings.get("orbit_substep_s")
        self.substep_s = None if substep is None else float(substep)
        if self.substep_s is not None and (not math.isfinite(self.substep_s) or self.substep_s <= 0.0):
            raise ValueError("Planetary orbit_substep_s must be positive and finite")

    def propagate(self, x, dt_s, t_s):
        self.last_adaptive_info = None
        if not math.isfinite(t_s) or not math.isfinite(dt_s) or t_s < 0.0 or dt_s < 0.0:
            raise ValueError("invalid planetary integration inputs")
        end = t_s + dt_s
        if not math.isfinite(end):
            raise ValueError("invalid planetary integration inputs")
        cuts = [edge for edge in self.plan.boundaries if t_s < edge < end]
        if cuts:
            for stop in [*cuts, end]:
                x = self._propagate_interval(x, stop - t_s, t_s, stop)
                t_s = stop
            return x
        return self._propagate_interval(x, dt_s, t_s, end)

    def _propagate_interval(self, x, dt_s, t_s, end):
        if self.substep_s is not None and dt_s > self.substep_s:
            # Anchor each substep to the arc start. Independently accumulating
            # time and remaining duration can carry the last step across a burn.
            if dt_s - self.substep_s == dt_s or end <= t_s:
                raise ValueError("Planetary orbit_substep_s is below the time resolution")
            time = float(t_s)
            index = 1
            while time < end:
                stop = t_s + index * self.substep_s
                if math.nextafter(stop, math.inf) >= end:
                    stop = end
                if stop <= time:
                    raise ValueError("Planetary orbit_substep_s is below the time resolution")
                x = self._propagate_segment(x, stop - time, time)
                time = stop
                index += 1
            return x
        return self._propagate_segment(x, dt_s, t_s)

    def _propagate_segment(self, x, dt_s, t_s):
        if self.plan.detailed_forces is not None:
            # The native Rust step cannot call Python attitude/geometry
            # callbacks.  Use the same deterministic OEL integrators around
            # the native stage and add the opt-in detailed force at each
            # derivative evaluation.
            stop = t_s + dt_s
            left_limit = stop in self.plan.boundaries and dt_s > 0

            def derivative(time, state):
                # The final RK stage belongs to the interval just integrated.
                if left_limit and time >= stop:
                    time = math.nextafter(stop, -math.inf)
                return np.r_[state[3:], self.plan.stage(time, state)[0]]

            initial = np.asarray(x, dtype=float)
            if self.integrator == "rk4":
                return rk4_step_state(derivative, float(t_s), initial, float(dt_s))
            result, info = integrate_adaptive(
                derivative,
                float(t_s),
                initial,
                float(dt_s),
                atol=self.atol,
                rtol=self.rtol,
                method=self.integrator,
                return_info=True,
            )
            segment = info
            previous = self.last_adaptive_info
            self.last_adaptive_info = (
                segment if previous is None else combine_adaptive_step_info(self.integrator, [previous, segment])
            )
            return result
        result, info = self.plan.native.propagate(
            np.asarray(x, dtype=float).tolist(),
            float(t_s),
            float(dt_s),
            self.integrator,
            self.atol,
            self.rtol,
        )
        if self.integrator != "rk4":
            segment = AdaptiveStepInfo(
                method=self.integrator,
                accepted_steps=int(info[0]),
                rejected_steps=int(info[1]),
                attempted_steps=int(info[2]),
                min_step_s=info[3],
                max_step_s=info[4],
                final_step_s=info[5],
                suggested_next_step_s=info[6],
                max_error_ratio=info[7],
            )
            previous = self.last_adaptive_info
            self.last_adaptive_info = (
                segment if previous is None else combine_adaptive_step_info(self.integrator, [previous, segment])
            )
        return np.asarray(result)

    def propagation_metadata(self):
        return {
            "propagation_method": "special",
            "propagator_family": "ONP",
            "propagator_name": "planetary",
            "state_history_frame": self.state_frame,
            "output_frame": "J2000",
            "native_frame": "J2000",
            "central_body": self.plan.environment.body.body_id,
            "origin_center_id": self.plan.environment.body.center_id,
            "numeric_backend": "rust",
            "integrator": self.integrator,
            "stage_callbacks": self.plan.detailed_forces is not None,
            "detailed_surface_forces": self.plan.detailed_forces is not None,
            "detailed_surface_force_model": (
                None
                if self.plan.detailed_forces is None
                else self._detailed_force_metadata(self.plan.detailed_forces)
            ),
            "environment": self.plan.environment.metadata(),
            "speculative_history": False,
        }

    @staticmethod
    def _detailed_force_metadata(detailed_forces):
        metadata = getattr(detailed_forces, "metadata", None)
        if metadata is None:
            return {
                "schema": "oel.detailed_surface_force_model.v1",
                "model": f"{type(detailed_forces).__module__}.{type(detailed_forces).__qualname__}",
                "metadata_available": False,
            }
        if not callable(metadata):
            raise ValueError("detailed_forces.metadata must be callable when provided")
        value = metadata()
        if not isinstance(value, dict):
            raise ValueError("detailed_forces.metadata() must return a mapping")
        return value
