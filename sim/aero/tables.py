"""Body +X forward, +Y left, +Z up. Wind axes use air-relative velocity.
Coefficients are ordered lift, drag, side, roll, pitch, yaw (SI, degrees for table keys).
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from sim.aero.core import AeroState
from sim.dynamics.orbit.atmosphere import atmosphere_state_from_model
from sim.numeric_backend import normalize_numeric_backend
from sim.utils.quaternion import quaternion_to_dcm_bn

_AXES = ("alpha_deg", "beta_deg", "mach", "log10_kn")


@lru_cache(maxsize=2)
def _flow_config(numeric_backend: str = "rust"):
    from sim.dynamics.reentry import ReentryConfig

    return ReentryConfig(numeric_backend=numeric_backend)


def _array(value, shape, label):
    a = np.array(value, dtype=float)
    if a.shape != shape or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must be finite with shape {shape}")
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class AeroLoads:
    force_eci_n: np.ndarray
    torque_body_nm: np.ndarray
    control_jacobian_nm: np.ndarray
    alpha_deg: float
    beta_deg: float
    mach: float
    log10_kn: float
    pressure_pa: float
    coefficients: np.ndarray
    lift_eci_n: np.ndarray
    drag_eci_n: np.ndarray
    wind_eci: np.ndarray


@dataclass(frozen=True)
class CoefficientTable:
    axes: tuple
    values: np.ndarray
    area: float
    lengths: np.ndarray
    reference: np.ndarray
    control: np.ndarray
    damping: np.ndarray
    source: str
    uncertainty: str

    @classmethod
    def from_spec(cls, spec):
        fields = {
            "version",
            "source",
            "uncertainty",
            "area_m2",
            "span_m",
            "chord_m",
            "reference_body_m",
            "axes",
            "coefficients",
        }
        if (
            not isinstance(spec, dict)
            or fields - spec.keys()
            or spec.keys() - fields - {"moment_per_rad", "rate_derivatives"}
            or spec["version"] != 1
        ):
            raise ValueError("Invalid or incomplete v1 coefficient table")
        if not all(isinstance(spec[k], str) and spec[k].strip() for k in ("source", "uncertainty")):
            raise ValueError("Coefficient data require source and uncertainty")
        if not isinstance(spec["axes"], dict) or set(spec["axes"]) != set(_AXES):
            raise ValueError("Expected axes " + str(_AXES))
        axes = []
        for key in _AXES:
            x = np.array(spec["axes"][key], dtype=float)
            if x.ndim != 1 or not 2 <= len(x) <= 4096 or not np.isfinite(x).all() or not np.all(np.diff(x) > 0):
                raise ValueError(f"Invalid increasing {key} knots")
            x.setflags(write=False)
            axes.append(x)
        shape = tuple(map(len, axes))
        if math.prod(shape) > 1000000:
            raise ValueError("Coefficient table exceeds one million knots")
        values = _array(spec["coefficients"], (*shape, 6), "coefficients")
        if (values[..., 1] < 0).any() or axes[2][0] < 0:
            raise ValueError("Negative drag or Mach")
        area = float(spec["area_m2"])
        lengths = _array([spec["span_m"], spec["chord_m"], spec["span_m"]], (3,), "lengths")
        if not math.isfinite(area) or area <= 0 or min(lengths) <= 0:
            raise ValueError("Positive aerodynamic dimensions required")
        return cls(
            tuple(axes),
            values,
            area,
            lengths,
            _array(spec["reference_body_m"], (3,), "reference"),
            _array(spec.get("moment_per_rad", np.zeros((3, 3))), (3, 3), "moment_per_rad"),
            _array(spec.get("rate_derivatives", np.zeros(3)), (3,), "rate_derivatives"),
            spec["source"],
            spec["uncertainty"],
        )

    def lookup(self, alpha_deg, beta_deg, mach, log10_kn):
        bounds = []
        weights = []
        for x, a, key in zip((alpha_deg, beta_deg, mach, log10_kn), self.axes, _AXES):
            if not a[0] <= x <= a[-1]:
                raise ValueError(f"Out of coefficient domain: {key}={x}")
            i = min(len(a) - 2, int(a.searchsorted(x, side="right")) - 1)
            bounds.append(slice(i, i + 2))
            weights.append((x - a[i]) / (a[i + 1] - a[i]))
        value = self.values[tuple(bounds)]
        for w in weights:
            value = value[0] + w * (value[1] - value[0])
        return value

    @staticmethod
    def flow_angles_rad(unit_body: np.ndarray) -> tuple[float, float]:
        """Return the table alpha/beta signs from a body-frame flow unit vector."""
        x, y, z = np.asarray(unit_body, dtype=float).reshape(3)
        return math.atan2(-z, x), math.asin(max(-1.0, min(1.0, y)))

    def evaluate_flow(
        self,
        state,
        flow: AeroState,
        sound_speed_m_s: float,
        surface_rad=(0.0, 0.0, 0.0),
        center_body_m=(0.0, 0.0, 0.0),
        numeric_backend: str = "rust",
    ):
        """Evaluate loads from an already-resolved atmospheric flow."""
        backend = normalize_numeric_backend(
            numeric_backend, error_message="numeric_backend must be python or rust"
        )
        rho = float(flow.density_kg_m3)
        speed = float(flow.relative_speed_m_s)
        sound = float(sound_speed_m_s)
        if not np.isfinite(rho) or rho < 0 or not np.isfinite(sound) or sound <= 0:
            raise ValueError("Invalid atmosphere for coefficient table")
        if not np.isfinite(speed) or speed < 0:
            raise ValueError("Invalid relative flow for coefficient table")
        if not speed or not rho:
            z = np.zeros(3)
            return AeroLoads(z, z, np.zeros((3, 3)), 0.0, 0.0, speed / sound, 0.0, 0.0, np.zeros(6), z, z, z)
        if backend == "rust":
            from sim.rust_vehicle_backend import rocket_table_aero_loads

            (
                force,
                moment,
                jac,
                alpha_deg,
                beta_deg,
                mach,
                log10_kn,
                pressure_pa,
                coeff,
                lift,
                drag,
                wind,
            ) = rocket_table_aero_loads(
                relative_velocity_eci_km_s=flow.relative_velocity_eci_km_s,
                attitude_quat_bn=state.attitude_quat_bn,
                density_kg_m3=rho,
                speed_m_s=speed,
                sound_speed_m_s=sound,
                pressure_pa=float(flow.dynamic_pressure_pa),
                area_m2=self.area,
                lengths=self.lengths,
                reference_body_m=self.reference,
                control=self.control,
                damping=self.damping,
                surface_rad=surface_rad,
                angular_rate_body_rad_s=state.angular_rate_body_rad_s,
                center_body_m=center_body_m,
                alpha_axis=self.axes[0],
                beta_axis=self.axes[1],
                mach_axis=self.axes[2],
                kn_axis=self.axes[3],
                coefficients=self.values,
            )
            return AeroLoads(
                force,
                moment,
                jac,
                alpha_deg,
                beta_deg,
                mach,
                log10_kn,
                pressure_pa,
                coeff,
                lift,
                drag,
                wind,
            )
        wind = np.asarray(flow.relative_velocity_eci_km_s, dtype=float).reshape(3) * (1000.0 / speed)
        body = quaternion_to_dcm_bn(state.attitude_quat_bn)
        alpha, beta = self.flow_angles_rad(body @ wind)
        # Approximate dry-air mean free path, referenced to chord.
        kn = math.log10(8.0e-8) - math.log10(rho) - math.log10(self.lengths[1])
        keys = (math.degrees(alpha), math.degrees(beta), speed / sound, kn)
        coeff = self.lookup(*keys)
        q = float(flow.dynamic_pressure_pa)
        scale = q * self.area
        normal = body.T @ np.array([math.sin(alpha), 0.0, math.cos(alpha)])
        lift = scale * coeff[0] * normal
        drag = -scale * coeff[1] * wind
        force = lift + drag + scale * coeff[2] * np.cross(normal, wind)
        jac = scale * self.lengths[:, None] * self.control
        coeff[3:] += self.control @ np.asarray(
            surface_rad
        ) + self.damping * self.lengths * state.angular_rate_body_rad_s / (2 * speed)
        moment = scale * self.lengths * coeff[3:] + np.cross(self.reference - center_body_m, body @ force)
        return AeroLoads(force, moment, jac, *keys, q, coeff, lift, drag, wind)

    @staticmethod
    def resolve_flow(state, env, numeric_backend: str | None = None) -> AeroState:
        """Resolve atmosphere and wind before applying an attitude or looking up coefficients."""
        if numeric_backend is None:
            numeric_backend = env.get("numeric_backend", "rust")
        backend = normalize_numeric_backend(
            numeric_backend, error_message="numeric_backend must be python or rust"
        )
        r, v, t = state.position_eci_km, state.velocity_eci_km_s, state.t_s
        model = env.get("atmosphere_model")
        if model:
            air = atmosphere_state_from_model(model, r, t, env=env)
        else:
            if env.get("density_kg_m3") is None:
                raise ValueError("Explicit atmosphere required for table aerodynamics")
            air = {"sound_speed_m_s": env.get("sound_speed_m_s", 340.0), "density_kg_m3": env["density_kg_m3"]}
        override = env.get("density_kg_m3")
        rho = float(air["density_kg_m3"] if override is None else override)
        sound = float(air["sound_speed_m_s"])
        if not np.isfinite(rho) or rho < 0 or not np.isfinite(sound) or sound <= 0:
            raise ValueError("Invalid atmosphere for coefficient table")
        from sim.dynamics.reentry import atmospheric_flow_for_state

        return atmospheric_flow_for_state(
            r,
            v,
            t,
            _flow_config(backend),
            {**env, "density_kg_m3": rho, "sound_speed_m_s": sound},
        )

    def evaluate(
        self,
        state,
        env,
        surface_rad=(0.0, 0.0, 0.0),
        center_body_m=(0.0, 0.0, 0.0),
        numeric_backend: str | None = None,
    ):
        """Use the same atmosphere and relative-velocity convention as heating."""
        if numeric_backend is None:
            numeric_backend = env.get("numeric_backend", "rust")
        backend = normalize_numeric_backend(
            numeric_backend, error_message="numeric_backend must be python or rust"
        )
        flow = self.resolve_flow(state, env, numeric_backend=backend)
        return self.evaluate_flow(
            state,
            flow,
            flow.sound_speed_m_s,
            surface_rad=surface_rad,
            center_body_m=center_body_m,
            numeric_backend=backend,
        )


def research_table(scale=1.0):
    """Synthetic interpolation fixture. No hardware-specific predictions."""
    axes = dict(
        alpha_deg=[-180, -90, -40, 0, 20, 30, 40, 50, 70, 90, 180],
        beta_deg=[-90, 0, 90],
        mach=[0, 15, 40, 100],
        log10_kn=[-12, -2, 1, 14],
    )
    a, b, m, k = np.meshgrid(*axes.values(), indexing="ij")
    # Symmetric lifting-body surrogate anchored at CL=1 and CD=.9 at 40 deg.
    lift = np.sin(np.deg2rad(2 * a)) / math.sin(math.radians(80))
    drag = 0.14 + 0.76 * np.sin(np.deg2rad(a)) ** 2 / math.sin(math.radians(40)) ** 2
    fraction = np.clip((k + 2) / 3, 0, 1)
    lift *= np.cos(np.deg2rad(b)) * (1 - 0.35 * fraction) * np.minimum(0.85 + m * 0.01, 1)
    drag += 0.12 * fraction + 0.15 * (1 - np.cos(np.deg2rad(b)))
    side = -0.15 * np.sin(np.deg2rad(b))
    co = np.stack([lift, drag, side, 0.002 * side, 0.0015 * lift, -0.003 * side], axis=-1) * scale
    return dict(
        version=1,
        source="Synthetic lifting body v1",
        uncertainty="Uncalibrated engineering assumptions",
        area_m2=2.0,
        span_m=2.0,
        chord_m=1.0,
        reference_body_m=[0.0, 0.0, 0.0],
        axes=axes,
        coefficients=co.tolist(),
        moment_per_rad=(np.eye(3) * 0.025).tolist(),
        rate_derivatives=[-0.3, -0.5, -0.3],
    )
