"""Batch companion to continuous tracking OD, using the same measurements/ONP."""

from __future__ import annotations

import numpy as np

from sim.estimation.batch_least_squares import solve_batch_least_squares
from sim.estimation.maneuver_detection import chi_square_threshold
from sim.estimation.measurement_evidence import slr_visibility
from sim.estimation.parameters import EstimatedParameter, ParameterSet


def batch_policy(problem):
    raw = problem.get("batch_policy", {})
    if not isinstance(raw, dict) or set(raw) - {"use_initial_prior", "robust_loss", "robust_f_scale"}:
        raise ValueError("Unknown batch policy")
    policy = dict(dict(use_initial_prior=False, robust_loss="linear", robust_f_scale=1.0), **raw)
    prior, loss, scale = policy["use_initial_prior"], policy["robust_loss"], policy["robust_f_scale"]
    if (
        type(prior) is not bool
        or loss not in ("linear", "huber", "soft_l1", "cauchy", "arctan")
        or isinstance(scale, (bool, np.bool_))
        or type(scale) not in (int, float)
        or not np.isfinite(scale)
        or scale <= 0
        or (prior and loss != "linear")
    ):
        raise ValueError("Invalid batch policy or robust loss on a parameter prior")
    return policy


def fit_tracking_batch(problem, *, output_path=None, max_nfev=40):
    from sim.pro_tracking_od.continuous import validate_problem, verify_sources, write

    _rows, groups, dynamics, measurement, _duplicates = validate_problem(problem)
    report = _fit_groups(problem, groups, dynamics, measurement, max_nfev=max_nfev)
    report["duplicate_rows_ignored"] = _duplicates
    if report["success"]:
        from sim.estimation.residual_audit import tracking_audit

        evidence = report["measurement_evidence"]
        audit = [(v, None, "fit" if part == "fit" else "withheld") for part, values in evidence.items() for v in values]
        report["tracking_audit"] = tracking_audit(measurement, audit, report.pop("_states", {}), sequential=False)
    verify_sources(problem.get("sources", []))
    if output_path is not None:
        write(output_path, report)
    return report


def _fit_groups(problem, groups, dynamics, measurement, *, max_nfev):
    if any(event["parameters"] for event in dynamics.events) or any(p.model != "constant" for p in dynamics.parameters):
        raise ValueError(
            "batch companion estimates constant parameters only; stochastic histories require sequential OD"
        )
    if np.any(dynamics.spectral_density):
        raise ValueError("batch companion does not substitute deterministic fitting for stochastic orbit dynamics")
    if dynamics.schedule and any(np.any(q) for _, _, q in dynamics.schedule.jumps.values()):
        raise ValueError("Impulse disturbance covariance requires sequential OD")
    active = np.flatnonzero([True] * 6 + [p.estimate for p in dynamics.parameters])
    initial = np.asarray(problem["initial_state"], dtype=float)
    covariance = np.asarray(problem["initial_covariance"])
    parameters = ParameterSet(
        EstimatedParameter(
            dynamics.state_names[i],
            initial[i],
            scale=max(np.sqrt(covariance[i, i]), dynamics.steps[i]),
            unit=dynamics.state_units[i],
            lower=1e-6 if i >= 6 and dynamics.parameters[i - 6].kind in {"cd_scale", "srp_scale"} else -np.inf,
        )
        for i in active
    )
    fit = [g for g in groups if g["time_s"] <= problem["fit_through_s"]]

    def residual(values):
        x = initial.copy()
        x[active] = values
        states = {}
        t = 0.0
        for row in fit:
            x = dynamics.propagate_mean(x, t, row["time_s"] - t)
            t = row["time_s"]
            states[t] = x.copy()
        return measurement.batch_residual(fit, states.__getitem__)

    policy = batch_policy(problem)
    use_prior = policy["use_initial_prior"]
    result = solve_batch_least_squares(
        parameters,
        residual,
        max_nfev=max_nfev,
        prior_mean_native=initial[active] if use_prior else None,
        prior_covariance_native=covariance[np.ix_(active, active)] if use_prior else None,
        robust_loss=policy["robust_loss"],
        robust_f_scale=policy["robust_f_scale"],
        covariance_scale_policy="absolute",
        # The scaled tracking Jacobian comes from finite differences of ONP
        # predictions. Resolve directions to the same relative floor as the filter.
        rank_rtol=1e-8,
        jacobian_step_native=dynamics.steps[active],
    )
    # Replay the final deterministic estimate in chronological order. Holdout
    # observations have no route into the objective or its derivatives.
    evidence = {"fit": [], "holdout": []}
    states = {}
    if result.success:
        x = initial.copy()
        x[active] = result.x_native
        t = 0.0
        states[0.0] = (x.copy(), None)
        for group in groups:
            x = dynamics.propagate_mean(x, t, group["time_s"] - t)
            t = group["time_s"]
            states[t] = (x.copy(), None)
            partition = "fit" if t <= problem["fit_through_s"] else "holdout"
            evidence[partition].append(measurement.evaluate(group, x))
    return {
        **({"_states": states} if result.success and measurement.side else {}),
        "parameter_scaling": result.diagnostics["parameter_scaling"],
        "robust_processing": result.diagnostics["robust_processing"],
        "batch_policy": policy,
        "fixed_parameters": [p.name for p in dynamics.parameters if not p.estimate],
        "correlation_matrix": result.diagnostics["correlation_matrix"],
        "whitened_component_weights": result.residual_weights[
            : result.diagnostics["observability"]["data_residual_count"]
        ].tolist(),
        "measurement_evidence": evidence,
        "slr_visibility": slr_visibility(evidence),
        "schema": "oel.tracking_od_batch.v1",
        "success": bool(result.success),
        "nfev": int(result.nfev),
        "observability": dict(result.diagnostics["observability"], rank_rtol=1e-8),
        "parameter_names": parameters.names,
        "values": result.x_native.tolist(),
        "covariance": None if result.covariance_native is None else result.covariance_native.tolist(),
        "data_covariance": None if result.data_covariance_native is None else result.data_covariance_native.tolist(),
        "covariance_evidence": result.covariance_evidence,
        "residual": result.residual.tolist(),
        "physics": dynamics.identity(),
        "empirically_calibrated": False,
    }


def validate_slr_acquisition(problem, fit, dynamics):
    """Require an overdetermined, whole-epoch prefix and a disjoint filter arc."""
    policy = problem["slr_acquisition"]
    if not isinstance(policy, dict) or set(policy) != {"epochs", "max_condition_number"}:
        raise ValueError("slr_acquisition requires epochs and max_condition_number")
    count = policy["epochs"]
    limit = policy["max_condition_number"]
    if type(count) is not int or not 3 <= count <= len(fit) - 3:
        raise ValueError("SLR acquisition and subsequent filter each need at least three fit epochs")
    if isinstance(limit, (bool, np.bool_)) or type(limit) not in (int, float) or not np.isfinite(limit) or limit < 1:
        raise ValueError("SLR acquisition needs a finite condition limit of at least one")
    if problem.get("slr_min_elevation_deg") is None:
        raise ValueError("SLR acquisition requires an explicit slr_min_elevation_deg")
    if dynamics.events or dynamics.parameters or np.any(dynamics.spectral_density):
        raise ValueError("SLR acquisition requires deterministic six-state ONP")
    prefix = [row for group in fit[:count] for row in group["epoch_rows"]]
    if len(prefix) <= 6 or any(r["kind"] != "slr" for r in prefix):
        raise ValueError("SLR acquisition requires more than six laser observations")


def acquire_slr(problem, fit, dynamics, measurement):
    """Fit only the acquisition prefix, then transport its full covariance to the first EKF tag."""
    policy = problem["slr_acquisition"]
    count = policy["epochs"]
    prefix = fit[:count]
    batch = _fit_groups(problem, prefix, dynamics, measurement, max_nfev=40)
    if not batch["success"] or batch["data_covariance"] is None:
        raise ValueError("SLR acquisition failed to converge with a finite data covariance")
    obs = batch["observability"]
    condition = obs["data_condition_number"]
    if (
        not obs["data_full_rank"]
        or condition is None
        or not np.isfinite(condition)
        or condition > policy["max_condition_number"]
    ):
        raise ValueError("SLR acquisition geometry failed rank or condition limit")
    residual = np.asarray(batch["residual"])
    statistic = float(residual @ residual)
    dof = len(residual) - 6
    limit = chi_square_threshold(dof, problem.get("gate_probability", 0.999))
    if not np.isfinite(statistic) or statistic > limit:
        raise ValueError("SLR acquisition residuals failed the fit consistency gate")
    x, p = np.asarray(batch["values"]), np.asarray(batch["data_covariance"])
    np.linalg.cholesky(p)
    # Reproduce the batch integration boundaries. The sequential estimator
    # takes its prior at the first row it consumes, not at the problem epoch.
    t = 0.0
    for group in fit[1 : count + 1]:
        x, phi, q = dynamics.predict(x, t, group["time_s"] - t)
        p = dynamics.stabilize(phi @ p @ phi.T + q)
        t = group["time_s"]
    np.linalg.cholesky(p)
    return {
        "policy": dict(policy),
        "batch": batch,
        "fit_chi_square": statistic,
        "degrees_of_freedom": dof,
        "threshold": limit,
        "first_filter_epoch_s": t,
        "first_filter_state": x.tolist(),
        "first_filter_covariance": p.tolist(),
    }


def compare_tracking_refits(problem, *, fix=(), withhold=(), interval_offsets_s=(), toggle_prior=False):
    """Compare explicit alternatives on fit data only. No winner is promoted."""
    from copy import deepcopy

    from sim.pro_tracking_od.continuous import normalize_rows

    if withhold and "withhold_station" in problem.get("editing", {}):
        raise ValueError("Station control would overwrite an existing exclusion")
    base = deepcopy(problem)
    stop = base["fit_through_s"]
    rows, _ = normalize_rows(base["measurements"])
    base["measurements"] = [r for r in rows if r["time_s"] <= stop]
    base["epoch_covariances"] = {k: v for k, v in base.get("epoch_covariances", {}).items() if float(k) <= stop}
    base["closed_through_s"] = stop

    def alternatives():
        yield "baseline", base
        for name in fix:
            case = deepcopy(base)
            params = [p for p in case.get("parameters", []) if p["name"] == name and p.get("estimate", True)]
            if len(params) != 1:
                raise ValueError("Expected one estimated parameter to fix")
            params[0]["estimate"] = False
            yield "fixed/" + name, case
        for station in withhold:
            case = deepcopy(base)
            policy = case.setdefault("editing", {})
            if not any(r.get("station_id") == station for r in case["measurements"]):
                raise ValueError("Unknown fit station")
            # Apply the frozen edits first. A trial must never restore a rejected row.
            policy["withhold_station"] = station
            yield "without/" + station, case
        for shift in interval_offsets_s:
            case = deepcopy(base)
            counts = [r for r in case["measurements"] if r["kind"] == "radio" and r["observable"] == "doppler"]
            if (
                not counts
                or not np.isfinite(shift)
                or not shift
                or any("source_sha256" in r or "record_sha256" in r for r in counts)
            ):
                raise ValueError("Interval controls require inline radio counts and a finite nonzero shift")
            for r in counts:
                r["integration_interval_s"] += shift
            yield f"interval/{shift:+g}", case
        if toggle_prior:
            case = deepcopy(base)
            case.setdefault("batch_policy", {})["use_initial_prior"] = not batch_policy(base)["use_initial_prior"]
            yield "prior_toggle", case

    result = {}
    reference = None
    for label, case in alternatives():
        fit = fit_tracking_batch(case)
        obs = fit["observability"]
        eligible = fit["success"] and obs["data_full_rank"] and all(p["identifiable"] for p in obs["parameters"])
        values = dict(zip(fit["parameter_names"], fit["values"], strict=True))
        record = dict(
            success=fit["success"],
            data_rank=obs["data_rank"],
            dimension=obs["parameter_count"],
            prior=fit["batch_policy"]["use_initial_prior"],
            values=values,
            identifiable=eligible,
        )
        result[label] = record
        if not fit["success"]:
            continue
        scored = {
            d["measurement_id"]: d for d in fit["tracking_audit"]["rows"] if d["decision"] in ("fit", "predict_only")
        }
        if label == "baseline":
            reference = {k for k, v in scored.items() if v["decision"] == "fit"}
        if reference is None:
            continue
        if not reference <= scored.keys():
            raise ValueError("Refit dropped reference rows")
        withheld = {k: d["normalized"] for k, d in scored.items() if k in reference and d["decision"] == "predict_only"}
        errors = [z for k, d in scored.items() if k in reference for z in d["normalized"]]
        record.update(
            reference_rows=len(reference),
            orbit_shift_from_baseline=[values[k] - result["baseline"]["values"][k] for k in fit["parameter_names"][:6]],
            reference_marginal_rms=float(np.sqrt(np.mean(np.square(errors)))),
            withheld=withheld,
            first_discrepancy=fit["tracking_audit"]["fit"]["first_discrepancy"],
        )
    return dict(
        trials=result,
        attribution="unresolved" if all(r["identifiable"] for r in result.values()) else "withheld",
        score="same fit rows, marginal measurement sigmas, includes station predictions",
    )
