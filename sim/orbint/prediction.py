"""Fit fixed Cartesian model variants and forecast with the existing OD and ONP owners."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.linalg import block_diag

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.forecast_verification import joint_innovation_covariance
from sim.estimation.measurement_evidence import PV
from sim.estimation.tracking_estimator import (
    DynamicsStep,
    FrameContract,
    JointODProblem,
    JointStateLayout,
    ObservationRecord,
    filter_estimate,
)
from sim.estimation.tracking_events import SCHEMA as CONTROL
from sim.pro_tracking_od.continuous import validate_problem


def gaussian_log_score(nis, covariance):
    """Normalized Gaussian log density in the declared native measurement units."""
    return gaussian_log_terms(nis, covariance)[0]


def gaussian_log_terms(nis, covariance):
    """Return the score and log determinant from the same Cholesky factor."""
    root = np.linalg.cholesky(covariance)
    half_logdet = np.log(root.diagonal()).sum()
    result = -0.5 * (nis + len(root) * np.log(2 * np.pi)) - half_logdet
    if not np.isfinite(result):
        raise ValueError("Nonfinite Gaussian score")
    return float(result), float(2 * half_logdet)


def _transition(base, changed, start, stop, state, t, end):
    # Each ONP step maps the preceding state, including any process increments.
    if changed is None:
        return DynamicsStep(*base.predict(state, t, end - t))
    phi, q = np.eye(6), np.zeros((6, 6))
    for until in [*[b for b in (start, stop) if t < b < end], end]:
        model = changed if start <= t < stop else base
        state, f, noise = model.predict(state, t, until - t)
        phi, q = f @ phi, f @ q @ f.T + noise
        t = until
    return DynamicsStep(state, phi, q)


def _nuisance_uncertainty(p, model, variant, records, transitions, arcs):
    from .refinement import project_uncertainty

    start = variant["at_s"]
    if variant["kind"] == "bias":
        names = ["x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"]

        def increments(state, t, end):
            return 0, np.eye(6) if end >= start else 0
    else:
        names = ["density_factor"]
        # p already contains the fitted density. Perturb relative to that
        # value and differentiate with respect to the original multiplier.
        perturbed = []
        for multiplier in (1.01, 0.99):
            q = deepcopy(p)
            q["scenario"]["simulator"]["environment"]["density_kg_m3"] *= multiplier
            perturbed.append(validate_problem(q)[2])
        stop = variant["until_s"]

        def increments(state, t, end):
            if end <= start or t >= stop:
                return 0, 0
            high, low = [_transition(model, m, start, stop, state, t, end).state for m in perturbed]
            return ((high - low) / (0.02 * variant["factor"]))[:, None], 0

    root, increment = project_uncertainty(records, transitions, arcs, len(names), increments)
    return dict(
        parameter_order=names, covariance=(root @ root.T).tolist(), scope="Local to the selected interval."
    ), increment


def fit_variant(problem, variant, times, *, refine=False, joint=False, future=(), smooth=False, forecast_density=None):
    """Condition the common initial prior on every discovery row, without gating."""
    p = deepcopy(problem)
    start, stop = variant.get("at_s", 0.0), variant.get("until_s", 0.0)
    if variant["kind"] == "impulse":
        command = dict(id="trial", origin="inferred", time_s=start, delta_v_eci_km_s=variant["delta_v_km_s"])
        p["maneuver_control"] = dict(schema=CONTROL, commands=[command])
    sequence = variant["kind"] in ("sequence", "recurrence")
    if sequence or (future and variant["kind"] == "passive"):
        events = [*variant.get("events", []), *future]
        if variant["kind"] == "recurrence":
            events.append(variant["next_event"])
        p["maneuver_control"] = dict(
            schema=CONTROL,
            commands=[
                dict(id=f"trial-{i}", origin="inferred", time_s=e["at_s"], delta_v_eci_km_s=e["delta_v_km_s"])
                for i, e in enumerate(events)
            ],
        )
    rows, _, model, _, _ = validate_problem(p)
    identities = [canonical_digest(model.identity())]
    changed = None
    if forecast_density is not None:
        if variant["kind"] not in ("passive", "sequence") or not 0.01 <= forecast_density <= 100:
            raise ValueError("Forecast density requires a passive or reconstructed discovery history")
        start, stop = rows[-1]["time_s"], times[-1]
    if variant["kind"] == "density" or forecast_density is not None:
        env = p["scenario"]["simulator"]["environment"]
        env["density_kg_m3"] *= variant["factor"] if forecast_density is None else forecast_density
        changed = validate_problem(p)[2]
        identities.append(canonical_digest(changed.identity()))

    def advance(state, t, end):
        return _transition(model, changed, start, stop, state, t, end)

    def observable(state, t, observation=None):
        if variant["kind"] == "bias" and t >= start:
            return state + variant["offset_km_km_s"], np.eye(6)
        return state, np.eye(6)

    observations = tuple(
        ObservationRecord(
            epoch_s=r["time_s"],
            value=r["vector"],
            covariance=r["covariance"],
            object_id=p["object_id"],
            measurement_id=r["measurement_id"],
        )
        for r in rows
    )
    fit = filter_estimate(
        JointODProblem(
            initial_epoch_s=0,
            initial_state=p["initial_state"],
            initial_covariance=p["initial_covariance"],
            layout=JointStateLayout((p["object_id"],)),
            dynamics=advance,
            measurement_model=observable,
            observations=observations,
            frame=FrameContract(
                origin="Earth",
                axes=p["inertial_frame"],
                epoch=p["epoch_jd_utc"],
                time_scale="UTC",
                component_order=PV,
                units=("km",) * 3 + ("km/s",) * 3,
            ),
        ),
        smooth=smooth,
    )
    fit_score = 0.0
    for record in fit.records[1:]:
        v, s = record.innovation, record.innovation_covariance
        fit_score += gaussian_log_score(v @ np.linalg.solve(s, v), s)

    t, state = rows[-1]["time_s"], fit.filtered_state
    predictions, transitions, noise = [], [], []
    forecast_arcs = []
    for end in times:
        forecast_arcs.append((state, t, end))
        step = advance(state, t, end)
        state, t = step.state, end
        predictions.append(observable(state, t)[0].tolist())
        transitions.append(step.transition)
        noise.append(step.process_noise)
    # Measurement precision is fixed at issue. Future data cannot tune it.
    covariance = joint_innovation_covariance(
        fit.filtered_covariance,
        transitions,
        noise,
        [np.eye(6)] * len(times),
        block_diag(*([rows[-1]["covariance"]] * len(times))),
    )
    extra = {}
    if sequence or ((refine or joint) and variant["kind"] == "impulse"):
        from .refinement import impulse_uncertainty

        uncertainty, increment = impulse_uncertainty(
            p, model, fit.records, variant, transitions, timing=refine, forecast_arcs=forecast_arcs
        )
        extra = dict(impulse_uncertainty=uncertainty, conditional_joint_covariance=covariance.tolist())
        covariance = covariance + increment
    elif joint and variant["kind"] in ("density", "bias"):
        uncertainty, increment = _nuisance_uncertainty(p, model, variant, fit.records, transitions, forecast_arcs)
        extra = dict(parameter_uncertainty=uncertainty, conditional_joint_covariance=covariance.tolist())
        covariance = covariance + increment
    if sequence:
        extra["discovery_nis"] = float(
            sum(r.innovation @ np.linalg.solve(r.innovation_covariance, r.innovation) for r in fit.records[1:])
        )
    if smooth:
        extra["history_states"] = [x.tolist() for x in fit.smoothed_states[1:]]
    return dict(
        **extra,
        variant=variant,
        dynamics_sha256=identities,
        fit_log_score=fit_score,
        filtered_state=fit.filtered_state.tolist(),
        filtered_covariance=fit.filtered_covariance.tolist(),
        predictions=predictions,
        joint_covariance=covariance.tolist(),
    )
