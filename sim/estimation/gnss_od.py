"""Dynamic spaceborne receiver OD on the shared ONP, batch and EKF/RTS owners."""

from __future__ import annotations

import copy
from typing import Any, Mapping

import numpy as np
from scipy.linalg import block_diag

from sim.estimation.augmented_dynamics import AugmentedONPDynamics
from sim.estimation.batch_least_squares import solve_batch_least_squares
from sim.estimation.gnss_measurements import acquire, code_block, segment_phase
from sim.estimation.gnss_products import OMEGA, C
from sim.estimation.parameters import EstimatedParameter, ParameterSet
from sim.estimation.partitioning import validate_selected_observations
from sim.estimation.receiver_quality import GNSSSignalQualityModel, normalize_gnss_signal_quality_model
from sim.estimation.sequential_od import SequentialODConfig, run_sequential_orbit_od
from sim.numeric_backend import normalize_numeric_backend
from sim.observations import ObservationPacket


class ReceiverDynamics:
    """Orbit in km, receiver clock in meters, optional constant system and phase biases."""

    def __init__(self, orbit, mixed, arcs, jumps, clock_noise):
        if orbit.parameters or orbit.events:
            raise ValueError("GNSS requires a six-state ONP orbit without dynamics events")
        self.orbit = orbit
        self.mixed = mixed
        self.jumps = jumps
        self.clock_noise = clock_noise
        # A satellite contributes at most one dual-frequency phase per epoch.
        # Reuse its slot only after cutting all covariance ties at a new arc.
        slots = sorted({f"float_{ev['sv']}" for ev in arcs})
        self.state_names = (
            *orbit.state_names,
            "clock_m",
            "drift_m_s",
            *(["galileo_minus_gps_m"] if mixed else []),
            *slots,
        )
        self.state_units = (*orbit.state_units, "m", "m/s", *(["m"] * (len(slots) + int(mixed))))
        self.arc_indices = {ev["arc"]: self.state_names.index("float_" + ev["sv"]) for ev in arcs}
        self.resets = {}
        for ev in arcs:
            self.resets.setdefault(ev["time_s"], []).append(self.arc_indices[ev["arc"]])

    def identity(self):
        return dict(
            orbit=self.orbit.identity(),
            names=self.state_names,
            arc_resets=list(self.resets.items()),
            jumps=list(self.jumps.items()),
            clock_noise=self.clock_noise,
        )

    def update_mask(self, t):
        return np.ones(len(self.state_names), bool)

    def boundary_at(self, t, previous_t):
        return any(previous_t < event <= t for event in self.jumps)

    stabilize = AugmentedONPDynamics.stabilize

    def predict(self, state, time_s, dt_s):
        orbit, F, Q = self.orbit.predict(state[:6], time_s, dt_s)
        x = state.copy()
        x[:6] = orbit
        phi = np.eye(len(x))
        noise = np.zeros_like(phi)
        phi[:6, :6], noise[:6, :6] = F, Q
        x[6] += dt_s * x[7]
        phi[6, 7] = dt_s
        a, b = self.clock_noise
        noise[6:8, 6:8] = [[a * dt_s + b * dt_s**3 / 3, b * dt_s**2 / 2], [b * dt_s**2 / 2, b * dt_s]]
        if self.boundary_at(time_s + dt_s, time_s):
            # A new receiver clock has no statistical tie to the previous segment.
            epoch = max(t for t in self.jumps if time_s < t <= time_s + dt_s)
            x[6:8] = [self.jumps[epoch], 0.0]
            phi[6:8] = 0.0
            noise[6:8, 6:8] = np.diag([1e12, 1e4])
        for epoch, indices in self.resets.items():
            if time_s < epoch <= time_s + dt_s:
                x[indices] = 0.0
                phi[indices] = 0.0
                noise[indices, indices] = 1e8
        return x, phi, noise


class ReceiverModel:
    def __init__(self, product, dynamics, mode, signal_quality_model=None):
        self.product = product
        self.dynamics = dynamics
        self.mode = mode
        self.signal_quality_model = normalize_gnss_signal_quality_model(signal_quality_model)
        orbit = getattr(dynamics, "orbit", None)
        propagator = getattr(orbit, "propagator", None)
        self.numeric_backend = normalize_numeric_backend(getattr(propagator, "numeric_backend", "rust"))

    def _accepted(self, signal):
        model = self.signal_quality_model
        return model is None or model.accepts(signal)

    def evaluate(self, row, state):
        rotation = np.asarray(row["eci_to_fixed"])
        position = rotation @ state[:3] * 1000.0
        # The integrated state is at the nominal GPS tag. Move both ends
        # to physical reception for an uncorrected millisecond receiver tag.
        position_mode = self.mode == "positions"
        bias = row["solution"]["clock_m"] if position_mode else state[6]
        offset = 0.0 if row["receiver_clock_applied"] else -bias / C
        if abs(offset) > 0.01:
            raise ValueError("Receiver clock offset outside 10 ms linearization support")
        velocity = rotation @ state[3:6] * 1000.0 - OMEGA * np.array([-position[1], position[0], 0.0])
        position += offset * velocity
        partial = np.pad(rotation * 1000, ((0, 0), (0, len(state) - 3)))
        partial[:, 3:6] = rotation * (1000 * offset)
        if not position_mode and not row["receiver_clock_applied"]:
            partial[:, 6] = -velocity / C
        if position_mode:
            sol = row["solution"]
            return dict(
                observed=np.array(sol["position_m"]),
                predicted=position,
                innovation=sol["position_m"] - position,
                jacobian=partial,
                covariance=np.array(sol["covariance"])[:3, :3],
            ), []
        mixed = self.dynamics.mixed
        values, _ = code_block(
            row,
            self.product,
            position,
            state[6],
            isb=state[8] if mixed else 0.0,
            numeric_backend=self.numeric_backend,
        )
        observed, predicted, design, variance, records = [], [], [], [], []
        if self.signal_quality_model is not None:
            retained = []
            for item in values:
                if self._accepted(item[0]):
                    retained.append(item)
            values = retained
        if not values:
            raise ValueError("GNSS signal-quality policy rejected every code measurement")
        quality_rows = []
        quality_kinds = []
        for m, code, los, ledger in values:
            effective_code_variance = (
                m["code_var"]
                if self.signal_quality_model is None
                else self.signal_quality_model.variance(m, m["code_var"])
            )
            h = los @ partial
            h[6] += 1.0
            if mixed and m["sv"][0] == "E":
                h[8] = 1.0
            observed.append(m["code_m"])
            predicted.append(code)
            design.append(h)
            variance.append(m["code_var"])
            quality_rows.append(m)
            quality_kinds.append("code")
            record = dict(
                sv=m["sv"],
                ledger=ledger,
                code_m=m["code_m"],
                predicted_m=code,
                code_residual_m=m["code_m"] - code,
                native=m["native"],
                phase_exclusion=m.get("phase_exclusion"),
                frequencies_hz=m["frequencies_hz"],
                weights=m["weights"],
                code_ids=m["code_ids"],
                variance_m2=effective_code_variance,
            )
            if self.mode == "phase" and m.get("arc") in self.dynamics.arc_indices:
                idx = self.dynamics.arc_indices[m["arc"]]
                phase_h = h.copy()
                phase_h[idx] = 1.0
                prediction = code + m["origin_m"] + state[idx]
                observed.append(m["phase_m"])
                predicted.append(prediction)
                design.append(phase_h)
                variance.append(m["phase_var"])
                quality_rows.append(m)
                quality_kinds.append("phase")
                record.update(
                    phase_bias_removed_m=m["phase_bias_m"],
                    slot=idx,
                    arc=m["arc"],
                    phase_ids=m["phase_ids"],
                    phase_m=m["phase_m"],
                    phase_prediction_m=prediction,
                    ambiguity_m=m["origin_m"] + state[idx],
                    phase_variance_m2=m["phase_var"],
                    interval_s=m.get("interval_s"),
                    phase_counts=m.get("phase_counts"),
                    phase_change_m=m.get("phase_change_m"),
                )
            records.append(record)
        z, p = np.array(observed), np.array(predicted)
        covariance = np.diag(variance)
        if self.signal_quality_model is not None:
            covariance = self.signal_quality_model.covariance(quality_rows, variance, quality_kinds)
        return dict(
            observed=z,
            predicted=p,
            innovation=z - p,
            jacobian=np.asarray(design),
            covariance=covariance,
        ), records

    def __call__(self, row, state):
        return self.evaluate(row, state)[0]


def _batch(rows, model, orbit, seed):
    """Initialize using code-derived endpoint positions, then fit the raw measurements."""
    mixed = model.dynamics.mixed
    positions = model.mode == "positions"
    t = rows[-1]["time_s"]

    def position(row):
        return np.asarray(row["eci_to_fixed"]).T @ row["solution"]["position_m"] / 1000

    if seed is None:
        start, end = position(rows[0]), position(rows[-1])
        orbit_seed = np.r_[start, (end - start) / t]
        # Shoot the endpoint with the ONP transition, without a truth velocity.
        for _ in range(3):
            pred, phi, _ = orbit.predict(orbit_seed, 0.0, t)
            orbit_seed[3:] += np.linalg.solve(phi[:3, 3:], end - pred[:3])
    else:
        orbit_seed = np.asarray(seed, float)
        if orbit_seed.shape != (6,) or not np.isfinite(orbit_seed).all():
            raise ValueError("Expected a finite six-component ECI prior")
    x0 = list(orbit_seed)
    if not positions:
        first = rows[0]["solution"]
        x0.extend([first["clock_m"], (rows[-1]["solution"]["clock_m"] - first["clock_m"]) / t])
        if mixed:
            x0.append(first["isb_m"])
    scales = [1.0] * 3 + [0.01] * 3 + [100.0, 1.0, 100.0]
    steps = [1e-4] * 3 + [1e-6] * 3 + [0.01, 0.001, 0.01]
    params = ParameterSet(
        EstimatedParameter(model.dynamics.state_names[i], v, scale=scales[i]) for i, v in enumerate(x0)
    )

    def residual(values):
        x = values.copy()
        clock = 0.0
        parts = []
        for row in rows:
            dt = row["time_s"] - clock
            if dt:
                x[:6] = orbit.propagate_mean(x[:6], clock, dt)
                if not positions:
                    x[6] += x[7] * dt
            clock = row["time_s"]
            v = model(row, x)
            parts.append(np.linalg.solve(np.linalg.cholesky(v["covariance"]), v["innovation"]))
        return np.concatenate(parts)

    result = solve_batch_least_squares(
        params, residual, jacobian_step_native=steps[: len(x0)], covariance_scale_policy="absolute"
    )
    if (
        not result.success
        or result.covariance_native is None
        or not result.diagnostics["observability"]["data_full_rank"]
    ):
        raise ValueError("GNSS acquisition batch did not converge at full rank")
    return result


def recover(
    epochs,
    product,
    orbit,
    rotation_at,
    *,
    fit_count,
    acquisition_count=6,
    mode="code",
    systems=("G",),
    prior_eci=None,
    clock_noise=(0.1, 0.0001),
    gate_probability=0.999,
    object_id="receiver",
    max_gap_s=15.0,
    slip_m=1.0,
    clock_jump_m=1.0e5,
    signal_quality_model: GNSSSignalQualityModel | Mapping[str, Any] | None = None,
):
    """Disjoint batch prefix, EKF updates, backward smoothing and forward-only scoring."""
    if (
        mode not in {"code", "positions", "phase"}
        or not 3 <= acquisition_count <= fit_count - 3
        or fit_count >= len(epochs)
    ):
        raise ValueError("GNSS requires acquisition, filter and withheld epochs")
    if len(clock_noise) != 2 or min(clock_noise) < 0 or not np.isfinite(clock_noise).all():
        raise ValueError("Invalid clock spectral densities")
    quality_model = normalize_gnss_signal_quality_model(signal_quality_model)
    rows = copy.deepcopy(epochs)
    fit, hold = rows[:fit_count], rows[fit_count:]
    validate_selected_observations(fit, fitting=True)
    validate_selected_observations(hold, fitting=False)
    if product.mode == "broadcast" and product.cutoff > fit[-1]["tag"]:
        raise ValueError("Broadcast availability cutoff is later than forecast origin")
    for i, row in enumerate(rows):
        if type(row["receiver_clock_applied"]) is not bool:
            raise ValueError("receiver_clock_applied must be a boolean")
        row["time_s"] = row["tag"] - rows[0]["tag"]
        if (
            row["source"] != rows[0]["source"]
            or row["receiver_clock_applied"] != rows[0]["receiver_clock_applied"]
            or row["source_corrections"] != rows[0]["source_corrections"]
            or not row["signals"]
            or any(m["sv"][0] not in systems for m in row["signals"])
            or len({m["sv"] for m in row["signals"]}) != len(row["signals"])
        ):
            raise ValueError("Inconsistent receiver provenance, systems or duplicate signals")
        if i and row["tag"] <= rows[i - 1]["tag"]:
            raise ValueError("Unordered receiver epochs")
        R = np.asarray(rotation_at(row["time_s"]))
        if R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3), atol=1e-10, rtol=0.0) or np.linalg.det(R) < 0:
            raise ValueError("Invalid ECI to terrestrial rotation")
        row["eci_to_fixed"] = R.tolist()
        if i < fit_count:
            sol = acquire(
                row,
                product,
                systems=systems,
                signal_quality_model=quality_model,
                numeric_backend=getattr(orbit.propagator, "numeric_backend", "rust"),
            )
            row["excluded"].extend(sol["excluded"])
            row["signals"] = [m for m in row["signals"] if m["sv"] in sol["used"]]
            row["solution"] = sol
    _, prefix_jumps, _ = segment_phase(
        copy.deepcopy(fit[:acquisition_count]), max_gap_s=max_gap_s, slip_m=slip_m, clock_jump_m=clock_jump_m
    )
    if any(t > 0 for t in prefix_jumps):
        raise ValueError("Clock discontinuity inside acquisition. Start a new batch.")
    updates = fit[acquisition_count:]
    # Detect a reset across the handoff even if the receiver did not set a flag.
    jump = abs(updates[0]["solution"]["clock_m"] - fit[acquisition_count - 1]["solution"]["clock_m"]) > clock_jump_m
    if jump:
        updates[0]["flag"] = 1
    arcs, jumps, events = segment_phase(updates, max_gap_s=max_gap_s, slip_m=slip_m, clock_jump_m=clock_jump_m)
    if mode != "phase":
        arcs = []
        events = [ev for ev in events if "sv" not in ev]
    elif not arcs:
        raise ValueError("Phase processing requires at least one complete signal pair")
    if mode == "positions":
        jumps = []
    mixed = len(systems) == 2 and mode != "positions"
    arc_events = [ev for ev in events if "arc" in ev]
    # Recenter at the new code clock with diffuse covariance. In particular,
    # do not linearize a millisecond reset at the old transmit epoch.
    reset_centers = {e["time_s"]: e["solution"]["clock_m"] for e in updates if e["time_s"] in jumps}
    dynamics = ReceiverDynamics(orbit, mixed, arc_events, reset_centers, clock_noise)
    model = ReceiverModel(product, dynamics, mode, quality_model)
    initial = fit[:acquisition_count]
    updates = fit[acquisition_count:]
    batch = _batch(initial, model, orbit, prior_eci)
    x = batch.x_native.copy()
    p = batch.covariance_native.copy()
    if mode == "positions":
        x = np.r_[x, 0.0, 0.0]
        p = block_diag(p, np.eye(2))
    if arcs:
        slots = len(dynamics.state_names) - len(x)
        x = np.r_[x, np.zeros(slots)]
        p = block_diag(p, np.eye(slots) * 1e8)

    def advance(x, p, t, stop):
        x, phi, q = dynamics.predict(x, t, stop - t)
        return x, dynamics.stabilize(phi @ p @ phi.T + q)

    t = 0.0
    for row in fit[1 : acquisition_count + 1]:
        x, p = advance(x, p, t, row["time_s"])
        t = row["time_s"]
    result = run_sequential_orbit_od(
        ObservationPacket({"object_id": object_id, "frame": "ECI", "observations": updates}),
        initial_state_eci_km_s=x,
        initial_covariance=p,
        config=SequentialODConfig(
            reinitialize_after_maneuver=False,
            integration_substep_s=orbit.step_s,
            innovation_gate_probability=gate_probability,
            numeric_backend=orbit.propagator.numeric_backend,
        ),
        propagator=orbit.propagator,
        orbit_context=orbit.context,
        measurement_model=model,
        measurement_model_id="oel.gnss." + mode + ".v1",
        dynamics_model=dynamics,
    )
    result["measurements"] = [
        dict(
            epoch=row["epoch"],
            time_s=row["time_s"],
            source_index=row["index"],
            terms=model.evaluate(row, np.array(record["predicted_state"]))[1],
        )
        for row, record in zip(updates, result["records"], strict=True)
    ]
    terminal = result["records"][-1]
    x, p, t = np.array(terminal["filtered_state"]), np.array(terminal["filtered_covariance"]), terminal["time_s"]
    forecasts = []
    for row in hold:
        x, p = advance(x, p, t, row["time_s"])
        t = row["time_s"]
        forecast = dict(time_s=t, state=x.tolist(), covariance=p.tolist(), assimilated=False)
        if mode != "positions":
            v, terms = model.evaluate(row, x)
            s = v["jacobian"] @ p @ v["jacobian"].T + v["covariance"]
            forecast.update(
                terms=terms,
                innovation=v["innovation"].tolist(),
                innovation_covariance=s.tolist(),
                nis=float(v["innovation"] @ np.linalg.solve(s, v["innovation"])),
            )
        forecasts.append(forecast)
    product_info = (
        dict(cutoff_gps_s=product.cutoff, message_duration_s=product.message_duration_s)
        if product.mode == "broadcast"
        else dict(
            realization=product.realization,
            orbit_step_s=product.step,
            clock_step_s=product.clock_step,
            relativity_in_clock=product.included,
        )
    )
    result.update(
        mode=mode,
        product_info=product_info,
        continuity=dict(max_gap_s=max_gap_s, slip_m=slip_m, clock_jump_m=clock_jump_m),
        source=rows[0]["source"],
        product=product.receipt,
        product_mode=product.mode,
        source_corrections=rows[0]["source_corrections"],
        systems=list(systems),
        batch=dict(
            state=batch.x_native.tolist(),
            covariance=batch.covariance_native.tolist(),
            nfev=batch.nfev,
            observability=batch.diagnostics["observability"],
            residual=batch.residual.tolist(),
            epochs=acquisition_count,
        ),
        acquisition=[r["solution"] for r in fit],
        events=events,
        holdout=forecasts,
        receiver_clock_applied=rows[0]["receiver_clock_applied"],
        epoch_gps_s=rows[0]["tag"],
        forecast_origin_gps_s=fit[-1]["tag"],
        excluded=[dict(epoch=r["epoch"], records=r["excluded"]) for r in rows if r["excluded"]],
    )
    if quality_model is not None:
        result["signal_quality_model"] = quality_model.to_mapping()
    return result
