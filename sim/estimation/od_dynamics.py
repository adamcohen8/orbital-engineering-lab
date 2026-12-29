"""Single-arc Cartesian OD adapters. All integrations belong to existing engines."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from functools import partial

import numpy as np

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.cr3bp import EARTH_MOON_CR3BP, CR3BPSystem, propagate_cr3bp_reference_stm
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2, EARTH_RADIUS_KM
from sim.dynamics.orbit.frame_time import FrameTransformContext, parse_epoch, state_transform_matrix
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.dynamics.planetary.definitions import BODIES
from sim.dynamics.planetary.runtime import create_runtime
from sim.interchange.planetary_handoff import translate_state
from sim.numeric_backend import DEFAULT_RUST, normalize_numeric_backend, orbit_binary_identity, stage_receipt

from .covariance import validate_central_steps, validate_covariance
from .cr3bp_frames import CR3BPFrameTransform
from .sequential_od import SequentialODConfig, _propagate, _PropagationPrefix, _trial_batch

STEPS = (0.05, 0.05, 0.05, 1e-5, 1e-5, 1e-5)


def _central_spans(values, steps):
    # The represented endpoints can be asymmetric even with symmetric requests.
    validate_central_steps(values, steps)
    with np.errstate(over="ignore"):
        spans = (values + steps) - (values - steps)
    if not np.isfinite(spans).all():
        raise ValueError("Central difference span is not representable at the nominal value.")
    return spans


def _seconds(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
    ):
        raise ValueError("Expected finite elapsed seconds")
    return float(value)


def _vector(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (6,) or not np.isfinite(x).all():
        raise ValueError("Expected a finite Cartesian six-vector")
    return x


@dataclass(frozen=True)
class ODFrame:
    origin: str
    axes: str
    epoch: str
    elapsed_s: float
    time_scale: str
    provenance: str


@dataclass(frozen=True)
class CartesianEstimate:
    frame: ODFrame
    state: np.ndarray
    covariance: np.ndarray

    def __post_init__(self):
        if not isinstance(self.frame, ODFrame):
            raise ValueError("Explicit ODFrame required")
        _seconds(self.frame.elapsed_s)
        x = _vector(self.state).copy()
        p = validate_covariance(self.covariance, 6).copy()
        x.flags.writeable = p.flags.writeable = False
        object.__setattr__(self, "state", x)
        object.__setattr__(self, "covariance", p)

    def to_dict(self):
        return dict(
            schema="oel.cartesian_estimate.v1",
            frame=asdict(self.frame),
            components=["x", "y", "z", "vx", "vy", "vz"],
            units=["km"] * 3 + ["km/s"] * 3,
            normalization="dimensional",
            conditioning="fixed frame, clock, ephemeris and dynamics inputs",
            state=self.state.tolist(),
            covariance=self.covariance.tolist(),
        )


@dataclass(frozen=True)
class ODTransition:
    start: ODFrame
    end: ODFrame
    state: np.ndarray
    stm: np.ndarray
    boundaries_s: tuple[float, ...]
    partials: dict[str, np.ndarray]


class CartesianDynamics:
    """Native propagation with affine, epoch-bound observation coordinates."""

    def __init__(self, duration_s):
        self.duration_s = _seconds(duration_s)
        if self.duration_s <= 0:
            raise ValueError("Expected positive arc duration")
        self.boundaries = ()

    def _time(self, t):
        t = _seconds(t)
        if not 0 <= t <= self.duration_s:
            raise ValueError("Epoch outside OD dynamics coverage")
        return t

    def frame(self, t, *, axes=None, origin=None):
        f = ODFrame(
            self.origin if origin is None else origin,
            self.axes if axes is None else axes,
            self.epoch,
            self._time(t),
            self.time_scale,
            self.provenance,
        )
        if f.origin != self.origin or f.axes != self.axes:
            self._map(f)
        return f

    def _affine(self, f):
        if f == self.frame(f.elapsed_s):
            return np.eye(6), np.zeros(6)
        if replace(f, axes=self.axes, origin=self.origin) != self.frame(f.elapsed_s):
            raise ValueError("Incompatible OD epoch, scale or frame provenance")
        return self._map(f)

    def convert(self, estimate, target):
        if target.elapsed_s != estimate.frame.elapsed_s:
            raise ValueError("Frame conversion requires the same epoch")
        a, b = self._affine(estimate.frame)
        c, d = self._affine(target)
        j = np.linalg.solve(a.T, c.T).T
        return CartesianEstimate(target, j @ (estimate.state - b) + d, j @ estimate.covariance @ j.T)

    def transform_transition(self, transition, start, end):
        """Re-express a native transition with fixed frame/ephemeris inputs."""
        if transition.start != self.frame(start.elapsed_s) or transition.end != self.frame(end.elapsed_s):
            raise ValueError("Require native transition and identical endpoint epochs")
        if (
            isinstance(self, CircularEarthMoon)
            and transition.partials
            and (start != transition.start or end != transition.end)
        ):
            raise ValueError("Circular scale partials require native axes and origin")
        a, _ = self._affine(start)
        b, offset = self._affine(end)
        return replace(
            transition,
            start=start,
            end=end,
            state=b @ transition.state + offset,
            stm=np.linalg.solve(a.T, (b @ transition.stm).T).T,
            partials={k: b @ v for k, v in transition.partials.items()},
        )

    def native(self, estimate):
        return self.convert(estimate, self.frame(estimate.frame.elapsed_s))

    def _check(self, state):
        x = _vector(state)
        if np.linalg.norm(x[:3]) <= self.radius:
            raise ValueError("OD state at or inside central body")
        return x

    def propagate(self, state, start_s, end_s):
        return self._propagate_checked(state, start_s, end_s)

    def _propagate_checked(self, state, start_s, end_s, *, advance=None):
        start, end = self._time(start_s), self._time(end_s)
        if end < start:
            raise ValueError("OD epochs must increase")
        x = self._check(state).copy()
        if end == start:
            return x
        if advance is None:
            advance = self._advance
        return self._check(advance(x, start, end))

    def _linearize(self, x, start, end, steps):
        spans = _central_spans(x, steps)
        state = self.propagate(x, start, end)
        offsets = np.diag(steps)
        stm = np.column_stack(
            [
                (self.propagate(x + dx, start, end) - self.propagate(x - dx, start, end)) / span
                for dx, span in zip(offsets, spans, strict=True)
            ]
        )
        return state, stm

    def transition(self, state, start_s, end_s, *, steps=STEPS, parameters=None):
        """Native initial state and optional named central-difference step sizes."""
        start, end = self._time(start_s), self._time(end_s)
        x = self._check(state)
        steps = _vector(steps)
        if np.any(steps <= 0) or end < start:
            raise ValueError("Invalid perturbation or negative propagation interval")
        y, phi = (x.copy(), np.eye(6)) if start == end else self._linearize(x, start, end, steps)
        partials = {}
        for name, step in (parameters or {}).items():
            h = _seconds(step)
            if h <= 0:
                raise ValueError("Parameter perturbation must be positive")
            plus = self._perturb(name, h)
            minus = self._perturb(name, -h)
            # Use the actual parameter values retained by each model, including
            # any rounding in the source parameter's storage precision.
            lower = float(minus._parameter_value(name))
            upper = float(plus._parameter_value(name))
            span = upper - lower
            if not lower < float(self._parameter_value(name)) < upper or not np.isfinite(span):
                raise ValueError("Central difference perturbation is not representable at the nominal value.")
            partials[name] = _vector((plus.propagate(x, start, end) - minus.propagate(x, start, end)) / span)
        if not np.isfinite(phi).all():
            raise ValueError("Invalid OD transition")
        return ODTransition(
            self.frame(start),
            self.frame(end),
            self._check(y),
            phi,
            tuple(t for t in self.boundaries if start < t <= end),
            partials,
        )

    def _perturb(self, name, offset):
        raise ValueError(f"Unsupported OD parameter {name}")

    def arc(self, initial, epochs_s, *, parameters=None):
        """Each STM and partial is relative to the same initial condition."""
        prior = self.native(initial)
        return tuple(self.transition(prior.state, prior.frame.elapsed_s, t, parameters=parameters) for t in epochs_s)


class EarthONP(CartesianDynamics):
    origin, axes, time_scale = "NAIF:399", "EME2000", "UTC anchor + TAI seconds"
    radius = EARTH_RADIUS_KM

    def __init__(self, epoch_utc, duration_s, *, step_s=10.0, mu_km3_s2=EARTH_MU_KM3_S2,
                 numeric_backend=DEFAULT_RUST):
        super().__init__(duration_s)
        self.start = parse_epoch(epoch_utc, "UTC")
        self.epoch = epoch_utc
        self.step_s = _seconds(step_s)
        if not 1e-6 <= self.step_s or _seconds(mu_km3_s2) <= 0:
            raise ValueError("Invalid Earth step or GM")
        self.context = OrbitContext(mu_km3_s2, 100.0)
        self._requested = None if numeric_backend is DEFAULT_RUST else numeric_backend
        self.engine = OrbitPropagator(model="two_body", numeric_backend=normalize_numeric_backend(numeric_backend),
                                      integrator="rk4")
        self._paths = set()
        self.provenance = f"frame_time / two_body RK4 / GM km3/s2={mu_km3_s2!r}"

    def metadata(self):
        return dict(
            model="two_body",
            integrator="rk4",
            numeric_backend=self.engine.numeric_backend,
            numeric_stage=stage_receipt(
                "earth_onp.orbit", self._requested, self.engine.numeric_backend, self._paths,
                binding=sorted(self._paths) or None,
                binary=orbit_binary_identity() if any(p.startswith("rust") for p in self._paths) else None,
            ),
            step_s=self.step_s,
            valid_elapsed_s=[0.0, self.duration_s],
            mu_km3_s2=self.context.mu_km3_s2,
            gm_source="sim.earth_reference" if self.context.mu_km3_s2 == EARTH_MU_KM3_S2 else "supplied",
        )

    def _fit_predictor(self, state, start):
        # The checkpoint belongs to this chronological trial alone. Body
        # checks apply to the prior and requested epochs, never to substeps.
        advance = partial(self._advance, prefix=_PropagationPrefix())
        return partial(self._propagate_checked, state, start, advance=advance)

    def _advance(self, x, start, end, *, prefix=None):
        args = (x, start, end - start, self.engine, self.context, {}, self.step_s)
        state = _propagate(*args) if prefix is None else _propagate(*args, prefix=prefix)
        if self.engine.last_numeric_path:
            self._paths.add(self.engine.last_numeric_path)
        return state

    def _linearize(self, x, start, end, steps):
        if self.engine.numeric_backend != "rust":
            return super()._linearize(x, start, end, steps)
        from sim.rust_relative_backend import finite_difference_stm

        spans = _central_spans(x, steps)
        # The native trial kernel samples one shared RK4 grid, including the
        # final fractional step. Preserve body checks on every perturbed state.
        offsets = np.diag(steps)
        trials = np.vstack([x, *[self._check(x + sign * dx) for dx in offsets for sign in (1, -1)]])
        config = SequentialODConfig(integration_substep_s=self.step_s, numeric_backend="rust")
        batch = _trial_batch(trials, end - start, self.engine, self.context, config)
        if batch is None:
            raise RuntimeError("EarthONP transition requires the Rust orbit_trial_batch_bytes kernel")
        for row in batch:
            self._check(row)
        # The native reducer takes half-spans and doubles them internally.
        phi = finite_difference_stm(batch[1:].reshape(6, 12), 0.5 * spans)
        if self.engine.last_numeric_path:
            self._paths.add(self.engine.last_numeric_path)
        return batch[0], phi

    def _parameter_value(self, name):
        return getattr(self.context, name)

    def _perturb(self, name, offset):
        if name != "mu_km3_s2":
            return super()._perturb(name, offset)
        return EarthONP(self.epoch, self.duration_s, step_s=self.step_s, mu_km3_s2=self.context.mu_km3_s2 + offset,
                        numeric_backend=self.engine.numeric_backend)

    def _map(self, f):
        if f.origin != self.origin or f.axes not in ("EME2000", "GCRF", "TEME"):
            raise ValueError("Unsupported Earth origin or axes")
        epoch = replace(self.start, tai_seconds=self.start.tai_seconds + f.elapsed_s)
        return state_transform_matrix(self.axes, f.axes, context=FrameTransformContext(epoch)), np.zeros(6)

    def from_legacy_eci(self, state, covariance, elapsed_s, *, confirmed_axes, epoch_utc):
        if confirmed_axes != self.axes or epoch_utc != self.epoch:
            raise ValueError("Legacy ECI requires an explicit matching EME2000 epoch")
        return CartesianEstimate(self.frame(elapsed_s), state, covariance)


# Capture the built-in propagation hooks before callers can replace them.
_EARTH_PROPAGATE = EarthONP.propagate
_EARTH_ADVANCE = EarthONP._advance
_STEP_PROPAGATE = _propagate


def _can_resume_earth_steps():
    return (
        EarthONP.propagate is _EARTH_PROPAGATE
        and EarthONP._advance is _EARTH_ADVANCE
        and _propagate is _STEP_PROPAGATE
    )


class PlanetaryONP(CartesianDynamics):
    axes, time_scale = "J2000", "UTC JD anchor + TT seconds"

    def __init__(self, cfg, object_id, *, detailed_forces=None):
        if cfg.simulator.central_body not in ("mars", "sun", "moon") or cfg.simulator.dynamics.get("attitude", {}).get(
            "enabled"
        ):
            raise ValueError("Require a validated standalone Mars, Sun or Moon trajectory without coupled attitude")
        self._cfg, self._object_id = deepcopy(cfg), object_id
        self._detailed_forces = detailed_forces
        self.engine = create_runtime(
            object_id,
            self._cfg.objects[object_id],
            self._cfg,
            detailed_forces=detailed_forces,
        ).dynamics.orbit_propagator
        plan = self.engine.plan
        env = plan.environment
        super().__init__(env.duration_s)
        self.boundaries = tuple(plan.boundaries)
        self.origin = f"NAIF:{env.body.center_id}"
        self.epoch = str(env.initial_jd_utc)
        self.provenance = f"{env.gravity_frame.frame_id} / {env.digest} / GM km3/s2={env.gravity.mu_km3_s2!r}"
        self.radius = env.selections["impact"].get("radius_km", env.body.reference_radius_km)
        self.object_id = object_id

    def metadata(self):
        plan = self.engine.plan
        return {
            **self.engine.propagation_metadata(),
            "object_id": self.object_id,
            "valid_elapsed_s": [0.0, self.duration_s],
            "boundaries_s": list(self.boundaries),
            "vehicle": {k: getattr(plan, k) for k in ("mass_kg", "cd", "cr", "srp_area_m2", "drag_area_m2")},
        }

    def _advance(self, x, start, end):
        return self.engine.propagate(x, end - start, start)

    def _parameter_value(self, name):
        return self._cfg.objects[self._object_id].specs[name]

    def _perturb(self, name, offset):
        if name not in ("mass_kg", "cd", "cr"):
            return super()._perturb(name, offset)
        cfg = deepcopy(self._cfg)
        specs = cfg.objects[self._object_id].specs
        if name not in specs or specs[name] + offset <= 0:
            raise ValueError("Invalid planetary parameter perturbation")
        specs[name] += offset
        detailed_forces = self._detailed_forces
        if detailed_forces is not None:
            if name == "mass_kg":
                with_mass = getattr(detailed_forces, "with_mass", None)
                if not callable(with_mass):
                    raise ValueError("Detailed surface forces do not support mass perturbation")
                detailed_forces = with_mass(specs[name])
            elif name == "cd" and getattr(detailed_forces, "replaces_isotropic_drag", False):
                raise ValueError("The detailed surface model replaces isotropic drag; cd is not an OD parameter")
            elif name == "cr" and getattr(detailed_forces, "replaces_isotropic_srp", False):
                raise ValueError("The detailed surface model replaces isotropic SRP; cr is not an OD parameter")
        return PlanetaryONP(cfg, self._object_id, detailed_forces=detailed_forces)

    def _map(self, f):
        plan = self.engine.plan
        env = plan.environment
        if f.origin == self.origin and f.axes == env.gravity_frame.frame_id:
            r, d = env.gravity_frame.evaluate(f.elapsed_s)
            return np.block([[r, np.zeros((3, 3))], [d, r]]), np.zeros(6)
        if f.axes == self.axes and f.origin in ("NAIF:10", "NAIF:399", "NAIF:499", "NAIF:301"):
            return np.eye(6), translate_state(plan, np.zeros(6), env.body.center_id, int(f.origin[5:]), f.elapsed_s)
        raise ValueError("Unsupported planetary origin or axes")


class CircularEarthMoon(CartesianDynamics):
    origin, axes, time_scale = "barycenter", "rotating", "ideal model seconds"
    epoch = "model t=0"

    def __init__(self, duration_s, *, system=EARTH_MOON_CR3BP, phase_rad=0.0):
        super().__init__(duration_s)
        if not isinstance(system, CR3BPSystem) or system.name != "earth_moon":
            raise ValueError("Expected Earth-Moon CR3BP system")
        self.system = system
        self.phase = _seconds(phase_rad)
        self.provenance = f"ideal Earth-Moon {system!r} / phase rad={self.phase!r}"
        self._centers = [
            (self._map(self.frame(0, origin=origin))[1][:3], radius)
            for origin, radius in (("p1", EARTH_RADIUS_KM), ("p2", BODIES["moon"].reference_radius_km))
        ]

    def metadata(self):
        return dict(
            model="ideal_cr3bp",
            system=asdict(self.system),
            phase_rad=self.phase,
            valid_elapsed_s=[0.0, self.duration_s],
            integrator="dopri5",
            numeric_backend="rust",
        )

    def _check(self, state):
        x = _vector(state)
        for offset, radius in self._centers:
            if np.linalg.norm(x[:3] + offset) <= radius:
                raise ValueError("OD state at or inside ideal primary")
        return x

    def _map(self, f):
        transform = CR3BPFrameTransform(
            target_axes=f.axes, target_origin=f.origin, system=self.system, reference_angle_rad=self.phase
        )
        return transform.jacobian(f.elapsed_s), transform.transform_estimate(np.zeros(6), np.eye(6), f.elapsed_s)[0]

    def _advance(self, x, start, end):
        return self._linearize(x, start, end, None)[0]

    def _linearize(self, x, start, end, steps):
        return propagate_cr3bp_reference_stm(
            x,
            np.eye(6),
            end - start,
            start,
            system=self.system,
            integrator="dopri5",
            adaptive_atol=1e-12,
            adaptive_rtol=1e-12,
        )

    def _parameter_value(self, name):
        return getattr(self.system, name)

    def _perturb(self, name, offset):
        if name not in ("mu", "mean_motion_rad_s", "distance_km"):
            return super()._perturb(name, offset)
        return CircularEarthMoon(
            self.duration_s,
            system=replace(self.system, **{name: getattr(self.system, name) + offset}),
            phase_rad=self.phase,
        )
