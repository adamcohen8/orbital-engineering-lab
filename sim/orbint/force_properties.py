"""Estimate model-conditional effective force coefficients from Cartesian tracking."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.stats import chi2

from sim.estimation.augmented_dynamics import canonical_digest, log_force_partials
from sim.estimation.force_fit import ForceFit
from sim.estimation.measurement_evidence import PV
from sim.estimation.orbit_od_parameters import EFFECTIVE_FORCES as FORCES
from sim.estimation.orbit_od_parameters import PROPERTY_PARAMETERS as NAMES
from sim.estimation.physical_observability import analyze_physical_observability
from sim.estimation.property_dynamics import PropertyArc
from sim.estimation.uncertainty_propagation import (
    JointUncertaintyForecast,
    build_uncertainty_packet,
    score_uncertainty_prediction,
)
from sim.estimation.weighting import prepare_covariance_whitener

from .competition import _fields, _number
from .delivery import _open, _seal

SCHEMA = "oel.orbint.force_properties.v1"
COMPONENTS = ["log_area_scale", "log_mass_scale", "log_density_scale", "log_cd_scale", "log_cr_scale"]


def _numbers(values, shape):
    a = np.asarray(values, dtype=object)
    if a.shape != shape:
        raise ValueError(f"Expected numeric array of shape {shape}")
    for value in a.flat:
        _number(value)
    return a.astype(float)


def _validate(request):
    required = "times_s states measurement_ids fit_through_s covariance models bounds profile_points delta_chi2"
    _fields(request, required + " " + " ".join(k for k in ("prior", "max_nfev") if k in request))
    times = request["times_s"]
    if not isinstance(times, list) or not 4 <= len(times) <= 96:
        raise ValueError("Provide 4 to 96 ordered Cartesian epochs")
    n = len(times)
    t = _numbers(times, (n,))
    if t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Require nonnegative increasing epochs")
    cutoff = _number(request["fit_through_s"])
    split = int(np.searchsorted(t, cutoff, side="right"))
    if not 3 <= split < n:
        raise ValueError("Require three discovery epochs and a reserved later arc")
    ids = request["measurement_ids"]
    if (
        not isinstance(ids, list)
        or len(ids) != n
        or any(not isinstance(i, str) or not i.strip() for i in ids)
        or len(set(ids)) != n
    ):
        raise ValueError("Require one unique identifier per epoch")
    y = _numbers(request["states"], (n, 6))
    raw = request["covariance"]
    covariance = np.diag(_numbers(raw, (6 * n,))) if np.ndim(raw) == 1 else _numbers(raw, (6 * n, 6 * n))
    prepare_covariance_whitener(covariance, dimension=6 * n)
    _fields(request["bounds"], " ".join(NAMES))
    for key in NAMES:
        _numbers(request["bounds"][key], (2,))
    prior = request.get("prior", {})
    if not isinstance(prior, dict) or set(prior) - set(FORCES):
        raise ValueError("Only independent effective force priors are supported")
    for pair in prior.values():
        mean, sigma = _numbers(pair, (2,))
        if sigma <= 0 or mean <= 0:
            raise ValueError("Positive prior mean and standard deviation required")
    for count, low, high in [(request["profile_points"], 7, 61), (request.get("max_nfev", 30), 1, 100)]:
        if type(count) is not int or not low <= count <= high:
            raise ValueError("Invalid profile or fit budget")
    if not 0 < _number(request["delta_chi2"]) <= 100:
        raise ValueError("Invalid profile threshold")
    if not isinstance(request["models"], list) or not 1 <= len(request["models"]) <= 8:
        raise ValueError("Specify one to eight physical contexts")
    names = set()
    for m in request["models"]:
        _fields(m, "id dynamics assumptions")
        if (
            not isinstance(m["assumptions"], list)
            or not m["assumptions"]
            or any(not isinstance(v, str) or not v.strip() for v in [m["id"], *m["assumptions"]])
            or m["id"] in names
        ):
            raise ValueError("Require distinct context IDs and explicit conditioning assumptions")
        names.add(m["id"])
    return split, y, covariance


def _observability(design, best, fit, packet, model, digest):
    order = packet["metadata"]["order"]
    common = dict(row_ids=order, source_digest=digest, u2_packet=packet, model=model, nuisance_names=[NAMES[2]])
    effective = analyze_physical_observability(
        dict(
            common,
            design=design.tolist(),
            parameter_names=list(NAMES),
            parameter_units=fit.parameters.units,
            parameter_scales=fit.span.tolist(),
        )
    )
    # Chain rule for common multiplicative departures from this context.
    primitive = np.column_stack([log_force_partials(design[:, :2], *best["values"][:2]), design[:, 2]])
    components = analyze_physical_observability(
        dict(
            common,
            design=primitive.tolist(),
            parameter_names=COMPONENTS + [NAMES[2]],
            parameter_units=["1"] * 5 + ["km"],
            parameter_scales=[1.0] * 5 + [float(fit.span[-1])],
        )
    )
    return effective, components


def _diagnostics(fit, design):
    scaled = fit.whiten(design) * fit.span
    _, singular, v = np.linalg.svd(scaled, full_matrices=False)
    # Conditional profile widths are measured after projecting away both other columns.
    sigmas = []
    for i in (0, 1):
        other = np.delete(scaled, i, axis=1)
        projected = scaled[:, i] - other @ np.linalg.lstsq(other, scaled[:, i], rcond=1e-10)[0]
        sigmas.append(fit.span[i] / max(1.0, np.linalg.norm(projected)))
    corr = None
    if singular[-1] > singular[0] * 1e-10:
        cov = (v.T / singular**2) @ v
        std = np.sqrt(np.diag(cov))
        corr = (cov / np.outer(std, std)).tolist()
    return sigmas, corr


def _fit_context(request, model, split, y, covariance, packet, discovery):
    times = request["times_s"][:split]
    digest = canonical_digest(dict(discovery=discovery, context=model))
    fit = ForceFit(
        PropertyArc(model["dynamics"], times),
        y[:split],
        covariance[: 6 * split, : 6 * split],
        request["bounds"],
        request.get("max_nfev", 30),
    )
    starts = fit.multistart()
    best = starts[0]
    center = np.array(best["values"])
    prior = fit.solve(center[:2], prior=request["prior"]) if request.get("prior") else None
    design, errors = fit.derivatives(best)
    u3, components = _observability(design, best, fit, packet, model, digest)
    sigmas, correlation = _diagnostics(fit, design)
    upper = float(chi2.sf(best["chi2"], fit.y.size - u3["data_only"]["rank"]))
    refinement = fit.arc.predict(*center[:2], refinement=2).reshape(-1)
    drift = float(np.max(np.abs(fit.whiten(refinement - fit.predict(*center[:2])))))
    common = []
    if not all(t["converged"] for t in starts):
        common.append("exhausted_search")
    if upper < 0.001:
        common.append("inadequate_fit")
    if drift > 0.25:
        common.append("integration_step_sensitive")
    fractions = (center - fit.bounds[:, 0]) / fit.span
    if min(fractions[2], 1.0 - fractions[2]) <= 1e-5:
        common.append("nuisance_bound")
    profiles = {}
    estimates = {}
    threshold = request["delta_chi2"]
    for i, key in enumerate(FORCES):
        profile = fit.profile(i, best, request["profile_points"], threshold, sigmas[i])
        profiles[key] = profile
        reasons = list(common)
        if key not in u3["data_only"]["individually_supported_parameters"]:
            reasons.append("rank_deficient")
        if errors[i] > 0.02:
            reasons.append("unstable_partial")
        if not all(t["converged"] for t in profile["points"]):
            reasons.append("profile_budget")
        if profile["minimum_objective"] < best["chi2"] - 1e-3:
            reasons.append("better_profile_solution")
        interval = profile["interval"]
        if interval is None:
            reasons.append(profile["status"])
        elif (interval[1] - interval[0]) > 0.8 * fit.span[i]:
            reasons.append("weak_geometry")
        if min(fractions[i], 1.0 - fractions[i]) <= 1e-5:
            reasons.append("parameter_bound")
        if any(
            t["chi2"] <= best["chi2"] + threshold
            and abs(t["values"][i] - center[i]) > max(1e-5 * fit.span[i], sigmas[i] * np.sqrt(threshold))
            for t in starts[1:]
        ):
            reasons.append("separated_starts")
        estimates[key] = dict(
            status="withheld" if reasons else "conditional",
            unit="m2/kg",
            value=None if reasons else float(center[i]),
            interval=None if reasons else interval,
            reasons=reasons,
            observability_sha256=canonical_digest(u3),
            source_sha256=digest,
        )
    return dict(
        id=model["id"],
        assumptions=model["assumptions"],
        dynamics=model["dynamics"],
        source_sha256=digest,
        measurement_order=packet["metadata"]["order"],
        starts=starts,
        prior_fit=prior,
        parameters=list(NAMES),
        correlation=correlation,
        step_refinement_relative=errors,
        maximum_integration_difference_sigma=drift,
        fit_upper_tail=upper,
        profiles=profiles,
        observability=u3,
        component_observability=components,
        properties=estimates,
    )


def _holdout(request, result, split, y, cov):
    """Predict reserved rows, conditioning shared measurement errors on the fit residual."""
    arc = PropertyArc(result["dynamics"], request["times_s"])
    drag, solar, bias = result["starts"][0]["values"]
    predicted = arc.predict(drag, solar).copy()
    predicted[:, 0] += bias
    n = 6 * split
    link = np.linalg.solve(cov[:n, :n], cov[:n, n:]).T
    correction = link @ (y[:split] - predicted[:split]).ravel()
    forecast = predicted[split:].ravel() + correction
    residual = y[split:].ravel() - forecast
    conditional = cov[n:, n:] - link @ cov[:n, n:]
    ids = [f"{key}/{c}" for key in request["measurement_ids"][split:] for c in PV]
    score = score_uncertainty_prediction(residual, conditional, sample_ids=ids, arc_id="reserved")
    return dict(
        context=result["id"],
        ids=ids,
        predicted=forecast.tolist(),
        residual=residual.tolist(),
        joint_nis=score["joint_nis"],
        upper_tail=score["upper_tail_probability"],
        scope="Conditional on the fitted trajectory. Measurement noise only. Parameter uncertainty excluded.",
    )


def _combine(results, key):
    # Never rank alternatives by the reserved observations.
    adequate = [r for r in results if r["fit_upper_tail"] >= 0.001]
    candidates = [r["properties"][key] for r in adequate]
    reasons = sorted({reason for c in candidates for reason in c["reasons"]})
    if not adequate:
        reasons = [
            "no_adequate_context",
            *sorted({reason for r in results for reason in r["properties"][key]["reasons"]}),
        ]
    if any(not all(t["converged"] for t in r["starts"]) for r in results):
        reasons.append("incomplete_context_search")
    if len(adequate) > 1 and not reasons:
        reasons.append("multiple_adequate_contexts")
    chosen = candidates[0] if len(adequate) == 1 and not reasons else None
    return dict(
        status="conditional" if chosen else "withheld",
        reasons=reasons,
        unit="m2/kg",
        value=chosen["value"] if chosen else None,
        interval=chosen["interval"] if chosen else None,
        context_id=adequate[0]["id"] if chosen else None,
        receipts=[r["properties"][key]["observability_sha256"] for r in results],
    )


def infer_forces(request):
    """Return conditional effective estimates, ambiguity witnesses and a separate reserved-arc check."""
    split, y, cov = _validate(request)
    ids = request["measurement_ids"][:split]
    order = [f"{i}/{c}" for i in ids for c in PV]
    packet = build_uncertainty_packet(
        forecast=JointUncertaintyForecast(cov[: 6 * split, : 6 * split], "cartesian_measurement"),
        metadata=dict(order=order, units=(["km"] * 3 + ["km/s"] * 3) * split),
    )
    discovery = dict(
        measurement_ids=ids,
        states=y[:split].tolist(),
        times_s=request["times_s"][:split],
        fit_through_s=request["fit_through_s"],
        uncertainty_digest=packet["digest"],
        bounds=request["bounds"],
        profile_points=request["profile_points"],
        delta_chi2=request["delta_chi2"],
        prior=request.get("prior", {}),
        max_nfev=request.get("max_nfev", 30),
    )
    results = [_fit_context(request, m, split, y, cov, packet, discovery) for m in request["models"]]
    properties = {name: _combine(results, name) for name in FORCES}
    holdout = [_holdout(request, r, split, y, cov) for r in results]
    return _seal(
        deepcopy(
            dict(
                schema=SCHEMA,
                request_sha256=canonical_digest(request),
                discovery=discovery,
                uncertainty=packet,
                models=results,
                properties=properties,
                holdout=holdout,
                component_claims=dict(
                    status="withheld",
                    parameters=COMPONENTS,
                    equivalent_scale_examples=[dict(area=2.0, mass=2.0), dict(density=2.0, cd=0.5)],
                    needed="Independent physical scale, density, orientation or coefficient evidence.",
                ),
                scope="Conditional effective coefficients for fixed initial state and supplied contexts.",
                calibrated=False,
                intent_established=False,
            )
        )
    )


def verify_forces(request, receipt, *, expected_sha256):
    """Replay against original inputs and a separately retained receipt digest."""
    if not expected_sha256:
        raise ValueError("Pin the original force receipt")
    data = _open(receipt, SCHEMA, expected_sha256)
    if data["request_sha256"] != canonical_digest(request) or infer_forces(request)["sha256"] != expected_sha256:
        raise ValueError("Force evidence replay mismatch")
    return True


def validate_force_claim(request, receipt, *, expected_sha256, property_name, context_id=None):
    """Extract only an observable effective quantity after exact, pinned replay."""
    if property_name not in FORCES:
        raise ValueError("Individual area, mass, density and optical or drag coefficients are not supported")
    verify_forces(request, receipt, expected_sha256=expected_sha256)
    body = receipt["data"]
    if context_id is not None:
        body = next((m for m in body["models"] if m["id"] == context_id), None)
        if body is None:
            raise ValueError("Unknown physical context")
    result = body["properties"][property_name]
    if result["status"] != "conditional":
        raise ValueError("Property withheld under the selected assumptions")
    return dict(deepcopy(result), context_id=context_id or result["context_id"])
