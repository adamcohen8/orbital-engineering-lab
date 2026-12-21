"""Frozen physical geometry comparisons on independent Cartesian arcs."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
from scipy.linalg import block_diag

from sim.data_io.time import parse_time
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.forecast_verification import score_correlated_innovations
from sim.estimation.formation_arcs import array, covariance

from .comparison_contract import digest, text
from .competition import _fields, _number
from .delivery import _open, _seal
from .prediction import gaussian_log_score

FIT = "oel.orbint.structure_fit.v1"
FRAMES = {"formation": "RIC", "cislunar": "Earth-Moon barycentric rotating"}
ROUTES = {
    "inspect_structure_library": (
        "read",
        "domain",
        "system",
        "List supported formation geometries or Earth-Moon halo sections.",
    ),
    "project_formation_arc": (
        "compute",
        "request expected_sha256",
        "",
        "Project a continuous two-spacecraft history and its joint covariance to one relative observation arc.",
    ),
    "correct_halo": (
        "compute",
        "branch",
        "z_offset_km",
        "Correct a local halo member on a symmetric section and check full-period closure.",
    ),
    "verify_halo": (
        "compute",
        "member expected_sha256",
        "samples",
        "Check full-period closure, variational propagation, reversibility and conservation.",
    ),
    "continue_halo": (
        "compute",
        "branch offsets_km",
        "",
        "Correct successive local section offsets and expose rejected steps.",
    ),
    "trace_halo": (
        "compute",
        "branch step_km steps",
        "direction",
        "Follow a local family with pseudo-arclength continuation.",
    ),
    "inspect_periodic_catalog_row": (
        "compute",
        "record expected_sha256",
        "row_index request source_sha256 rights",
        "Check a frozen catalog response, its normalization, metadata and one candidate orbit offline.",
    ),
    "fit_structure": (
        "compute",
        "request expected_sha256",
        "",
        "Freeze discovery forecasts. Use settings.onp for configured Earth forces, separate vehicle properties and fixed commands.",
    ),
    "compare_structures": (
        "compute",
        "fit observations expected_sha256 observations_sha256",
        "",
        "Score the full scheduled held-out PV arc against each frozen prediction.",
    ),
}


def library(domain, system=None):
    from sim.estimation.periodic_orbits import BRANCHES, SYSTEM
    from sim.estimation.structure_fits import formation_bases

    expected = {"formation": "earth", "cislunar": "earth_moon"}.get(domain)
    if not expected or system not in (None, expected):
        return dict(status="unsupported", domain=domain, system=system)
    lunar = domain == "cislunar"
    return dict(
        schema="oel.orbint.structure_library.v1",
        domain=domain,
        system=expected,
        frame=FRAMES[domain],
        units=["km", "km/s"],
        epoch_scale="UTC",
        elapsed_scale="SI seconds from epoch",
        reference="Earth-Moon barycenter" if lunar else "first object as chief",
        propagation="CR3BP" if lunar else "HCW",
        phase="cycles from signed symmetry section modulo one"
        if lunar
        else "radial cosine/sine phase in radians at epoch",
        parameters=["phase_s", "z_offset_km"] if lunar else ["initial RIC basis coefficients"],
        search=dict(phase_grid=64, max_local_minima=6, z_offset_km=[-100, 100]) if lunar else dict(exhaustive=True),
        forecast_limit_s=40 * 86400,
        families=["halo"] if lunar else list(formation_bases(1.0)),
        branches=sorted(BRANCHES) if lunar else [],
        constants=asdict(SYSTEM) if lunar else None,
        limitations="Local synthetic halo controls with mirrored z sections. No external catalog qualification."
        if lunar
        else "Circular chief HCW, rectangular RIC with rotating velocity. Projected circles use the in-track/cross-track plane.",
    )


def _arc(arc, *, domain, objects, epoch):
    correlated = isinstance(arc, dict) and "joint_covariance" in arc
    _fields(arc, "frame epoch_utc objects units rows" + (" joint_covariance" if correlated else ""))
    if (
        arc["epoch_utc"] != epoch
        or arc["objects"] != objects
        or arc["frame"] != FRAMES[domain]
        or arc["units"] != ["km", "km/s"]
    ):
        raise ValueError("Changed object order, epoch, frame or PV units")
    rows = arc["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 128:
        raise ValueError("Use 1 to 128 independent PV epochs")
    for row in rows:
        _fields(row, "id time_s available_s state covariance")
        if _number(row["available_s"]) < _number(row["time_s"]):
            raise ValueError("Delivery precedes observation")
    if len({text(r["id"]) for r in rows}) != len(rows):
        raise ValueError("Repeated measurement ID")
    times = np.array([r["time_s"] for r in rows], float)
    if np.min(np.diff(times), initial=1) <= 0:
        raise ValueError("Use strictly increasing epochs")
    states = array([r["state"] for r in rows], (len(rows), 6))
    noise = block_diag(*[covariance(r["covariance"], 6) for r in rows])
    if correlated:
        joint = covariance(arc["joint_covariance"], 6 * len(rows))
        for i in range(0, len(joint), 6):
            if not np.allclose(joint[i : i + 6, i : i + 6], noise[i : i + 6, i : i + 6], rtol=1e-10, atol=0):
                raise ValueError("Joint and individual PV covariance disagree")
        noise = joint
    try:
        np.linalg.cholesky(noise)
    except np.linalg.LinAlgError as exc:
        raise ValueError("PV errors require a positive definite covariance") from exc
    return times, states, noise


def project_formation_arc(request, expected_sha256):
    """Map a Markov error sequence into a correlated PV arc without dropping shared errors."""
    from sim.estimation.formation_arcs import inspect_joint_arcs

    if digest(expected_sha256) != canonical_digest(request):
        raise ValueError("Changed joint arc request")
    if not 1 <= len(request["arcs"]) <= 128:
        raise ValueError("Use 1 to 128 joint rows")
    projected = inspect_joint_arcs(request)
    if projected["output_frame"] != "RIC" or projected["deferred_arcs"]:
        raise ValueError("Use a complete released RIC segment")
    rows = []
    noise = np.zeros((6 * len(request["arcs"]),) * 2)
    cross = np.empty((12, 0))
    for i, (entry, record) in enumerate(zip(request["arcs"], projected["rows"], strict=True)):
        rel = record["relative"]
        boundary = entry["boundary"]
        if record["boundary"] not in {"initial", "continuous"} or "cross" in boundary:
            raise ValueError("Require a continuous segment with independent process increments")
        rows.append(
            dict(
                id=record["id"],
                time_s=record["time_s"],
                available_s=record["available_s"],
                state=rel["state"],
                covariance=rel["covariance"],
            )
        )
        jac = np.asarray(rel["jacobian"])
        k = 6 * i
        if i:
            # Cov(x_i,y_<i) = F_i Cov(x_{i-1},y_<i) for white process noise.
            cross = np.asarray(boundary["transition"]) @ cross
            noise[k : k + 6, :k] = jac @ cross
            noise[:k, k : k + 6] = noise[k : k + 6, :k].T
        local = np.asarray(record["joint_covariance"]) @ jac.T
        cross = np.hstack((cross, local))
        noise[k : k + 6, k : k + 6] = rel["covariance"]
    arc = dict(
        objects=projected["objects"],
        frame="RIC",
        epoch_utc=projected["epoch_utc"],
        rows=rows,
        units=["km", "km/s"],
        joint_covariance=noise.tolist(),
    )
    _arc(arc, domain="formation", objects=arc["objects"], epoch=arc["epoch_utc"])
    return _seal(
        dict(
            schema="oel.orbint.projected_formation.v1",
            request_sha256=expected_sha256,
            arc=arc,
            source_rows=[r["source_sha256"] for r in projected["rows"]],
            limitations="First-order rotating-axis projection with independent process increments. Use a separate independent arc for confirmation.",
        )
    )


def fit_structure(request, expected_sha256):
    from sim.estimation.structure_fits import fit_formation, fit_halos, policy_candidate

    if digest(expected_sha256) != canonical_digest(request):
        raise ValueError("Changed discovery arc or design")
    _fields(request, "schema domain discovery cutoff_s future_s settings min_margin_nats min_upper_tail")
    domain = request["domain"]
    if request["schema"] != "oel.orbint.structure_request.v1" or domain not in FRAMES:
        raise ValueError("Require a supported structure domain and version")
    arc = request["discovery"]
    objects = arc["objects"]
    if (
        not isinstance(objects, list)
        or len(objects) != (2 if domain == "formation" else 1)
        or len(set(map(text, objects))) != len(objects)
    ):
        raise ValueError("Identify each spacecraft and declare the chief first for a formation")
    parse_time(arc["epoch_utc"])
    cutoff = _number(request["cutoff_s"])
    times, states, noise = _arc(arc, domain=domain, objects=objects, epoch=arc["epoch_utc"])
    future = array(request["future_s"], (len(request["future_s"]),))
    if (
        len(times) < 3
        or times[0] != 0
        or max(r["available_s"] for r in arc["rows"]) > cutoff
        or not 1 <= len(future) <= 128
        or np.any(np.diff(np.r_[cutoff, future]) <= 0)
        or future[-1] > 40 * 86400
    ):
        raise ValueError(
            "Require discovery starting at zero, all rows available at issue and a later ordered forecast window"
        )
    if _number(request["min_margin_nats"]) <= 0 or not 0 < _number(request["min_upper_tail"]) < 1:
        raise ValueError("Declare positive separation and a tail gate between zero and one")
    settings = request["settings"]
    catalog = library(domain)
    if domain == "formation" and isinstance(settings, dict) and "onp" in settings:
        from .formation_forces import fit_forces

        results = fit_forces(settings, times, states, noise, future, arc, catalog)
    elif domain == "formation":
        _fields(settings, "mean_motion_rad_s policy")
        n = settings["mean_motion_rad_s"]
        results = fit_formation(times, states, noise, future, n)
        if settings["policy"] is not None:
            _fields(settings["policy"], "target_ric max_accel_km_s2 navigation_bias")
            if _number(settings["policy"]["max_accel_km_s2"]) <= 0:
                raise ValueError("Expected positive controller authority")
            if results[0]["status"] == "fitted":
                results.append(policy_candidate(results[0], n, cutoff, future, settings["policy"]))
    else:
        _fields(settings, "branches refine_member members" if "members" in settings else "branches refine_member")
        results = fit_halos(times, states, noise, future, **settings)
    return _seal(
        dict(
            schema=FIT,
            request=request,
            request_sha256=expected_sha256,
            models=results,
            library=catalog,
            discovery_ids=[r["id"] for r in arc["rows"]],
            status="issued" if all(r["status"] == "fitted" for r in results) else "review_required",
            limitations=catalog["limitations"],
            intent_established=False,
        )
    )


def compare_structures(fit, observations, expected_sha256, observations_sha256):
    data = _open(fit, FIT, digest(expected_sha256))
    if digest(observations_sha256) != canonical_digest(observations):
        raise ValueError("Changed confirmation evidence")
    request = data["request"]
    discovery = request["discovery"]
    times, states, noise = _arc(
        observations, domain=request["domain"], objects=discovery["objects"], epoch=discovery["epoch_utc"]
    )
    ids = [r["id"] for r in observations["rows"]]
    if times.tolist() != request["future_s"] or set(ids).intersection(r["id"] for r in discovery["rows"]):
        raise ValueError("Require all and only independent forecast rows in the scheduled order")
    if data["status"] != "issued":
        return dict(status="review_required", reason="Incomplete structure comparison")
    scores = []
    for row in data["models"]:
        residual = states - np.asarray(row["predictions"])
        p = noise + np.asarray(row["prediction_covariance"])
        checks = score_correlated_innovations(
            residual.ravel(), p, arc_id="structure_test", sample_ids=[f"{k}/{i}" for k in ids for i in range(6)]
        )
        scores.append(
            dict(
                id=row["id"],
                log_score=gaussian_log_score(checks["joint_nis"], p),
                adequate=checks["upper_tail_probability"] >= request["min_upper_tail"],
                upper_tail=checks["upper_tail_probability"],
                residuals=residual.tolist(),
                row_ids=ids,
                **({k: row[k] for k in ("geometry", "force_id")} if "force_id" in row else {}),
            )
        )
    scores.sort(key=lambda r: -r["log_score"])
    best = scores[0]
    free = next(r for r in scores if r.get("geometry", r["id"]) == "free")
    strongest_structure = next(r for r in scores if r.get("geometry", r["id"]) != "free")
    if "force_id" in best:
        controls = {r["force_id"]: r for r in scores if r["geometry"] == "free"}
        for row in scores:
            control = controls[row["force_id"]]
            row["matched_control"] = control["id"]
            row["gain_over_matched_free_nats"] = row["log_score"] - control["log_score"]
    best_adequate = next((r for r in scores if r["adequate"]), None)
    alternatives = [
        s["id"]
        for s in scores
        if s["adequate"] and best_adequate["log_score"] - s["log_score"] < request["min_margin_nats"]
    ]
    outcome = "ambiguous" if alternatives else "no_supported_hypothesis"
    if best["adequate"] and len(alternatives) == 1:
        outcome = "free_state_preferred" if best == free else "supported_within_model_set"
    model = next(row for row in data["models"] if row["id"] == best["id"])
    if (
        any(
            row["nis"] - model["fit_nis"] < 2 * request["min_margin_nats"] for row in model.get("phase_profile", [])[1:]
        )
        and best["adequate"]
    ):
        outcome = "ambiguous"
    return _seal(
        dict(
            schema="oel.orbint.structure_comparison.v1",
            best_adequate=best_adequate["id"] if best_adequate else None,
            compatible_geometries=[
                r["id"]
                for r in scores
                if r["adequate"] and r.get("geometry", r["id"]) not in {"free", "formation_feedback"}
            ],
            strongest_structure=strongest_structure["id"],
            status="complete",
            outcome=outcome,
            best_tested=best["id"],
            alternatives=alternatives,
            scores=scores,
            gain_over_free_nats=strongest_structure["log_score"] - free["log_score"],
            margin_nats=best["log_score"] - scores[1]["log_score"],
            fit_sha256=expected_sha256,
            observations_sha256=observations_sha256,
            intent_established=False,
            limitations="Independent discovery and confirmation arcs. Within-arc PV errors independent unless joint covariance supplied. Conditional model check. No claim of long-term stability or deliberate intervention.",
        )
    )


def dispatch(name, args):
    from sim.estimation.periodic_orbits import (
        continue_family,
        correct_member,
        ingest_jpl_catalog,
        pseudo_arclength_continue,
        verify_member,
    )

    if name == "verify_halo":
        if digest(args["expected_sha256"]) != args["member"]["sha256"]:
            raise ValueError("Changed member")
        return verify_member(args["member"], samples=args.get("samples", 257))
    if name == "continue_halo":
        if not isinstance(args["offsets_km"], list) or len(args["offsets_km"]) > 128:
            raise ValueError("Supply at most 128 section offsets per request")
        return continue_family(**args)
    if name == "trace_halo":
        return pseudo_arclength_continue(**args)
    if name == "inspect_periodic_catalog_row":
        if digest(args["expected_sha256"]) != canonical_digest(args["record"]):
            raise ValueError("Changed catalog document")
        return ingest_jpl_catalog(**{k: v for k, v in args.items() if k != "expected_sha256"})

    return {
        "inspect_structure_library": library,
        "correct_halo": correct_member,
        "project_formation_arc": project_formation_arc,
        "fit_structure": fit_structure,
        "compare_structures": compare_structures,
    }[name](**args)
