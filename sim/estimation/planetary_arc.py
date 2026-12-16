"""Joint initial-state, physical-load and empirical-force estimation for planetary ONP.

Dynamics epochs are elapsed seconds. Observation callbacks receive an
ArcHistory and return computed values and derivatives in parameter order.
No observations are consumed in propagation or covariance prediction.
"""

from dataclasses import dataclass, replace

import numpy as np

from sim.dynamics.orbit.integrators import rk4_step_state
from sim.dynamics.planetary.orbit_forces import OrbitForces

from .batch_least_squares import solve_batch_least_squares
from .covariance import validate_covariance
from .parameters import EstimatedParameter, ParameterSet


@dataclass(frozen=True)
class ArcParameters:
    """Solve specified force multipliers and the selected RTN terms in every interval."""

    forces: OrbitForces
    scale_names: tuple[str, ...] = ()
    terms: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if len(set(self.scale_names)) != len(self.scale_names) or len(set(self.terms)) != len(self.terms):
            raise ValueError("Repeated arc parameter")
        if not set(self.scale_names) <= dict(self.forces.scales).keys():
            raise ValueError("Unknown force multiplier")
        if self.terms and self.forces.coefficients is None:
            raise ValueError("Missing empirical force intervals")
        for axis, wave in self.terms:
            if axis not in ("R", "T", "N") or wave not in ("constant", "sin", "cos"):
                raise ValueError("Invalid RTN term")

    @property
    def indices(self):
        return [
            (k, "RTN".index(a), ("constant", "sin", "cos").index(b))
            for k in range(len(self.forces.boundaries) - 1)
            for a, b in self.terms
        ]

    @property
    def names(self):
        return (
            "x",
            "y",
            "z",
            "vx",
            "vy",
            "vz",
            *self.scale_names,
            *(f"orbit_{k}_{'RTN'[i]}_{('constant', 'sin', 'cos')[j]}" for k, i, j in self.indices),
        )

    def initial(self, state):
        if np.shape(state) != (6,) or not np.isfinite(state).all():
            raise ValueError("Expected finite Cartesian six-state")
        return np.array(
            [
                *state,
                *(dict(self.forces.scales)[n] for n in self.scale_names),
                *(self.forces.coefficients[i] for i in self.indices),
            ],
            dtype=float,
        )

    def at(self, values):
        if np.shape(values) != (len(self.names),) or not np.isfinite(values).all():
            raise ValueError("Invalid arc parameters")
        scales = dict(self.forces.scales)
        scales.update(zip(self.scale_names, values[6:]))
        c = self.forces.coefficients
        if self.terms:
            c = c.copy()
            for i, v in zip(self.indices, values[6 + len(self.scale_names) :], strict=True):
                c[i] = v
        return replace(self.forces, scales=tuple(scales.items()), coefficients=c)

    def forcing(self, t_s, state):
        """Partial derivative of acceleration in km/s² per native parameter."""
        out = np.zeros((3, len(self.names)))
        if self.scale_names:
            terms = self.forces.surface.evaluate(t_s, state)
            for i, name in enumerate(self.scale_names, 6):
                out[:, i] = terms[name]
        if self.terms:
            basis = self.forces.basis(t_s, state)
            if basis is not None:
                k, rotation, wave = basis
                start = 6 + len(self.scale_names) + k * len(self.terms)
                for j, (axis, mode) in enumerate(self.terms, start):
                    out[:, j] = rotation[:, "RTN".index(axis)] * wave[("constant", "sin", "cos").index(mode)] / 1000.0
        return out


@dataclass(frozen=True)
class ArcHistory:
    names: tuple[str, ...]
    times_s: np.ndarray
    states: np.ndarray
    sensitivities: np.ndarray

    def __post_init__(self):
        from scipy.interpolate import make_interp_spline

        if self.states.shape != (len(self.times_s), 6) or self.sensitivities.shape != (
            len(self.times_s),
            6,
            len(self.names),
        ):
            raise ValueError("Arc history dimensions disagree")
        degree = 5 if len(self.times_s) >= 6 else 3
        for attr, y in (("state_at", self.states), ("partials_at", self.sensitivities)):
            spline = make_interp_spline(self.times_s, y, k=degree)
            spline.extrapolate = False
            object.__setattr__(self, attr, spline)

    def covariance_at(self, t_s, parameter_covariance):
        """Apply the complete fit-epoch covariance exactly once, retaining cross terms."""
        n = len(self.names)
        p = validate_covariance(parameter_covariance, n, name="parameter covariance")
        h = self.partials_at(t_s)
        if h.shape != (6, n) or not np.isfinite(h).all():
            raise ValueError("Outside arc history")
        return h @ p @ h.T


def propagate_arc(
    model,
    layout,
    values,
    times_s,
    *,
    state_steps=(0.01,) * 3 + (1e-5,) * 3,
    variational_step_s=15.0,
    freeze_load_gradient=False,
):
    """Propagate the nonlinear ONP trajectory and first-order variational equations.

    Uses the same ONP acceleration plan for centered state partials. The
    explicit frozen-load approximation omits state gradients of the additional
    forces only. Their nominal values and solve-for partials are retained.
    The output grid must resolve the orbit and all load discontinuities.
    """
    from scipy.interpolate import make_interp_spline

    t = np.asarray(times_s, dtype=float)
    steps = np.asarray(state_steps, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 4
        or not np.isfinite(t).all()
        or t[0] != 0
        or np.any(np.diff(t) <= 0)
        or t[-1] > model.duration_s
    ):
        raise ValueError("Invalid propagation epochs")
    if (
        steps.shape != (6,)
        or not np.isfinite(steps).all()
        or min(steps) <= 0
        or not np.isfinite(variational_step_s)
        or variational_step_s <= 0
    ):
        raise ValueError("Invalid variational steps")
    engine = model.engine
    plan = engine.plan
    if plan.detailed_forces is not layout.forces:
        raise ValueError("Layout must describe the actual ONP force model")
    if not np.array_equal(layout.initial(values[:6]), values):
        raise ValueError("ONP force parameters differ from estimate")
    t = np.union1d(t, [v for v in plan.boundaries if 0 < v < t[-1]])
    history = [np.array(values[:6], dtype=float)]
    for a, b in zip(t[:-1], t[1:]):
        history.append(engine.propagate(history[-1], float(b - a), float(a)))
    history = np.array(history)
    path = make_interp_spline(t, history, k=5 if len(t) >= 6 else 3)
    n = len(layout.names)
    mats = [np.eye(6, n)]

    def acceleration(time, x):
        if freeze_load_gradient:
            return np.asarray(plan.native.stage(float(time), x.tolist())[0])
        return plan.stage(time, x)[0]

    def generator(time):
        state = path(time)
        A = np.column_stack(
            [
                (acceleration(time, state + v) - acceleration(time, state - v)) / (2 * h)
                for h, v in zip(steps, np.diag(steps))
            ]
        )
        return A, layout.forcing(time, state)

    cache = {}

    def derivative(time, y):
        if time not in cache:
            cache[time] = generator(time)
        A, B = cache[time]
        return np.vstack((y[3:], A @ y + B))

    boundaries = set(plan.boundaries)
    for a, b in zip(t[:-1], t[1:]):
        y = mats[-1]
        grid = np.linspace(a, b, 1 + int(np.ceil((b - a) / variational_step_s)))

        def local(time, state, a=a, b=b):
            return derivative(np.nextafter(b, a) if b in boundaries and time >= b else time, state)

        for lo, hi in zip(grid[:-1], grid[1:]):
            y = rk4_step_state(local, lo, y, hi - lo)
        mats.append(y)
        cache = {b: cache[b]} if b in cache else {}
    return ArcHistory(layout.names, t, history, np.array(mats))


@dataclass(frozen=True)
class ArcFit:
    values: np.ndarray
    history: ArcHistory
    covariance: np.ndarray
    residual: np.ndarray
    rms_history: tuple[float, ...]
    converged: bool
    data_rank: int
    condition_number: float


def fit_planetary_arc(
    layout,
    initial_state,
    prior_sigma,
    observed,
    sigma,
    propagate,
    observe,
    *,
    max_updates=4,
    relative_cost_tolerance=1.0e-6,
):
    """Iterated differential correction with a fixed diagonal parameter prior.

    propagate(layout_at_trial, values) returns ArcHistory. observe(history)
    returns (computed, design) for training observations only. The returned
    covariance is conditional on the caller's independent sigmas and priors.
    """
    mean = layout.initial(initial_state)
    v = mean.copy()
    prior = np.asarray(prior_sigma, dtype=float)
    data = np.asarray(observed, dtype=float)
    noise = np.broadcast_to(np.asarray(sigma, dtype=float), data.shape)
    if (
        prior.shape != mean.shape
        or not np.isfinite(prior).all()
        or min(prior) <= 0
        or data.ndim != 1
        or not data.size
        or not np.isfinite([data, noise]).all()
        or min(noise) <= 0
    ):
        raise ValueError("Expected finite observations with positive uncertainties")
    if type(max_updates) is not int or max_updates < 1 or not 0 < relative_cost_tolerance < 1:
        raise ValueError("Invalid iteration limits")
    rms = []
    last_cost = None
    best = None
    for j in range(max_updates + 1):
        active = replace(layout, forces=layout.at(v))
        history = propagate(active, v.copy())
        if history.names != layout.names:
            raise ValueError("Parameter order changed during propagation")
        y, H = map(lambda a: np.asarray(a, dtype=float), observe(history))
        if (
            y.shape != data.shape
            or H.shape != (len(data), len(v))
            or not np.isfinite(y).all()
            or not np.isfinite(H).all()
        ):
            raise ValueError("Invalid prediction or sensitivity matrix")
        residual = data - y
        rms.append(float(np.mean(residual**2) ** 0.5))
        r = residual / noise
        offset = (mean - v) / prior
        cost = r @ r + offset @ offset
        A = H * prior / noise[:, None]
        augmented = np.vstack((A, np.eye(len(v))))
        _, sv, vt = np.linalg.svd(augmented, full_matrices=False)
        root = prior[:, None] * vt.T / sv
        converged = last_cost is not None and abs(last_cost - cost) <= relative_cost_tolerance * max(1.0, last_cost)
        if best is None or cost < best[0]:
            best = (
                cost,
                ArcFit(
                    v.copy(),
                    history,
                    root @ root.T,
                    residual.copy(),
                    (),
                    False,
                    int(np.linalg.matrix_rank(A)),
                    float(sv[0] / sv[-1]),
                ),
            )
        if converged or j == max_updates or (last_cost is not None and cost > last_cost):
            return replace(best[1], rms_history=tuple(rms), converged=bool(converged))
        params = ParameterSet(
            EstimatedParameter(name, 0.0, 1.0, lower=-v[i] / prior[i] if name in layout.scale_names else -np.inf)
            for i, name in enumerate(layout.names)
        )
        rhs = np.r_[r, offset]
        fit = solve_batch_least_squares(
            params,
            lambda delta, rhs=rhs, augmented=augmented: rhs - augmented @ delta,
            jacobian_scheme="central",
            jacobian_step_native=np.ones(len(v)),
            covariance_scale_policy="absolute",
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        v = v + fit.x_native * prior
        last_cost = cost


@dataclass(frozen=True)
class HeldCounts:
    """Point predictions issued without observed values, in declared count order."""

    sample_ids: tuple[str, ...]
    values: np.ndarray
    covariance: np.ndarray
    training_cutoff_s: float
    minimum_gap_s: float
    fit_converged: bool

    def score(self, observations, *, arc_id):
        """Require exactly one tagged observation per issued prediction."""
        from .forecast_verification import score_correlated_innovations

        if set(observations) != set(self.sample_ids):
            raise ValueError("Observation identities differ from the issued prediction")
        observed = np.array([observations[k] for k in self.sample_ids], dtype=float)
        if observed.shape != self.values.shape:
            raise ValueError("Expected scalar observations")
        result = score_correlated_innovations(
            observed - self.values, self.covariance, sample_ids=self.sample_ids, arc_id=arc_id
        )
        result["fit_converged"] = self.fit_converged
        result["rms"] = float(np.mean((observed - self.values) ** 2) ** 0.5)
        return result


def issue_held_counts(
    *,
    fit,
    training_stops_s,
    forecast_starts_s,
    cutoff_s,
    guard_s,
    predicted,
    prediction_partials,
    measurement_covariance,
):
    """Bind full count boundaries to unique IDs and preserve cross-count covariance.

    The two mappings use string sample IDs and the same elapsed clock. The
    predicted vector, derivative rows and noise matrix follow the insertion
    order of forecast_starts_s. Simultaneous stations are allowed. The fit
    must contain one scalar training residual per ID.
    """
    from .forecast_verification import joint_innovation_covariance_from_initial_partials

    ids = tuple(forecast_starts_s)
    if not ids or not training_stops_s or len(training_stops_s) != len(fit.residual):
        raise ValueError("Missing count identities")
    if any(not isinstance(k, str) or not k.strip() for k in (*ids, *training_stops_s)) or set(ids) & set(
        training_stops_s
    ):
        raise ValueError("Expected disjoint nonempty count identities")
    train = np.array(list(training_stops_s.values()), dtype=float)
    test = np.array(list(forecast_starts_s.values()), dtype=float)
    if not np.isfinite([*train, *test, guard_s, cutoff_s]).all() or guard_s < 0:
        raise ValueError("Invalid count times")
    if max(train) > cutoff_s or min(test) <= cutoff_s or min(test) - cutoff_s < guard_s:
        raise ValueError("A count violates the cutoff or guard")
    y = np.array(predicted, dtype=float, copy=True)
    if (
        y.shape != (len(ids),)
        or not np.isfinite(y).all()
        or np.shape(prediction_partials) != (len(ids), len(fit.values))
    ):
        raise ValueError("Inconsistent count predictions")
    covariance = joint_innovation_covariance_from_initial_partials(
        fit.covariance, prediction_partials, measurement_covariance
    )
    covariance.setflags(write=False)
    y.setflags(write=False)
    return HeldCounts(ids, y, covariance, float(cutoff_s), float(min(test) - cutoff_s), fit.converged)
