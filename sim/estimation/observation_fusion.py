"""Issue and verify matched catalog, independent and combined native forecasts."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

from sim.numeric_backend import normalize_numeric_backend

from .augmented_dynamics import canonical_digest
from .forecast_verification import score_correlated_innovations
from .formation_arcs import project_relative_state
from .fusion_measurements import UNITS, freeze_rows, joint_noise, number, vector
from .fusion_prediction import NativeModel, catalog_states, independent_seed
from .weighting import _safe_symmetric, validate_covariance_block

SCHEMA = "oel.observation_fusion.v1"
_SCHEDULE = set(
    "id time_s object station night pass_id sensor units covariance shared parents observer_eci_km request calibration".split()
)


def seal(data):
    return {"data": data, "sha256": canonical_digest(data)}


def open_packet(packet, expected):
    if packet["sha256"] != expected or canonical_digest(packet["data"]) != expected:
        raise ValueError("Changed issue or missing external pin")
    return packet["data"]


def _values(rows):
    return np.concatenate([vector(r["values"], len(UNITS[r["sensor"]])) for r in rows])


def difference(rows, a, b):
    result = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    offset = 0
    for r in rows:
        if r["sensor"] == "optical":
            result[offset] = (result[offset] + 180.0) % 360.0 - 180.0
        offset += len(r["units"])
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite native prediction")
    return result


def _jacobian(predict, state, rows):
    steps = np.tile([1e-3] * 3 + [1e-6] * 3, len(state) // 6)
    return np.column_stack(
        [
            difference(rows, predict(state + d), predict(state - d)) / (2 * h)
            for d, h in zip(np.diag(steps), steps, strict=True)
        ]
    )


def _whiten_measurements(innovation, design, noise, *, numeric_backend="rust"):
    """Whiten a measurement block after scaling each native noise unit."""
    scales = np.sqrt(np.diag(noise))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        normalized_noise = _safe_symmetric(noise / np.outer(scales, scales))
    factor = np.linalg.cholesky(normalized_noise)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        values = np.asarray(innovation, dtype=float).reshape(-1) / scales
        matrix = np.asarray(design, dtype=float) / scales[:, np.newaxis]
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(matrix)):
        raise ValueError("scaled measurement system is nonfinite")
    if normalize_numeric_backend(numeric_backend, field_name="numeric_backend") == "rust":
        from sim.rust_joint_backend import whiten_joint_block_matrix

        return whiten_joint_block_matrix(values, matrix, factor)
    return (
        solve_triangular(factor, values, lower=True),
        solve_triangular(factor, matrix, lower=True),
    )


def _scaled_state_coordinates(innovation, design, prior):
    """Prepare a whitened fusion system in coordinates scaled by the prior."""
    scales = np.sqrt(np.diag(prior))
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
        raise ValueError("prior must have finite positive marginal scales")
    scale_outer = np.outer(scales, scales)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        normalized_prior = _safe_symmetric(prior / scale_outer)
    prior_factor = np.linalg.cholesky(normalized_prior)
    prior_whitener = solve_triangular(
        prior_factor, np.eye(prior.shape[0]), lower=True
    )
    values = np.asarray(innovation, dtype=float).reshape(-1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        scaled_design = np.asarray(design, dtype=float) * scales[np.newaxis, :]
    if not np.all(np.isfinite(scaled_design)) or not np.all(np.isfinite(values)):
        raise ValueError("scaled fusion system is nonfinite")
    return scales, prior_whitener, scaled_design, values


def _unscale_solution(scales, triangular, transformed_rhs):
    """Solve and unscale a square-root information system."""
    scaled_correction = solve_triangular(
        triangular, transformed_rhs, lower=False
    )
    inverse_triangular = solve_triangular(
        triangular, np.eye(triangular.shape[0]), lower=False
    )
    # Transform the inverse factor before multiplying it by its transpose.
    # Forming inv(R) @ inv(R).T first can underflow for a well-constrained
    # scaled coordinate even when its physical covariance is representable.
    with np.errstate(over="ignore", invalid="ignore"):
        correction = scales * scaled_correction
        physical_inverse_factor = scales[:, np.newaxis] * inverse_triangular
        covariance = physical_inverse_factor @ physical_inverse_factor.T
    if not np.all(np.isfinite(correction)) or not np.all(np.isfinite(covariance)):
        raise ValueError("fusion posterior is nonfinite")
    return correction, _safe_symmetric(covariance)


def _state_space_update(innovation, design, prior):
    """Condition a state in scaled coordinates with a square-root QR solve.

    Scaling by the prior's marginal standard deviations keeps the augmented
    least-squares system well-scaled when state components have very different
    native uncertainties.  The covariance is transformed back only after the
    solve, avoiding both the Joseph-form cancellation in the sequential path
    and an overflow while symmetrizing a large result.
    """
    scales, prior_whitener, scaled_design, values = _scaled_state_coordinates(
        innovation, design, prior
    )
    design_augmented = np.vstack((prior_whitener, scaled_design))
    rhs_augmented = np.concatenate((np.zeros(prior.shape[0]), values))
    orthogonal, triangular = np.linalg.qr(design_augmented, mode="reduced")
    return _unscale_solution(scales, triangular, orthogonal.T @ rhs_augmented)


def _append_information_row(triangular, transformed_rhs, row, value):
    """Append one least-squares row using in-place Givens rotations."""
    remaining = np.asarray(row, dtype=float).copy()
    residual = float(value)
    for index in range(triangular.shape[0]):
        pivot = triangular[index, index]
        entry = remaining[index]
        if entry == 0.0:
            continue
        radius = np.hypot(pivot, entry)
        if not np.isfinite(radius) or radius == 0.0:
            raise ValueError("nonfinite sequential fusion factor")
        cosine = pivot / radius
        sine = entry / radius
        old_factor_row = triangular[index, index:].copy()
        triangular[index, index:] = (
            cosine * old_factor_row + sine * remaining[index:]
        )
        remaining[index:] = (
            -sine * old_factor_row + cosine * remaining[index:]
        )
        old_rhs = transformed_rhs[index]
        transformed_rhs[index] = cosine * old_rhs + sine * residual
        residual = -sine * old_rhs + cosine * residual
    return triangular, transformed_rhs


def linear_update(innovation, design, noise, prior, *, sequential, numeric_backend="rust"):
    """Matched linear control. Whiten the joint block before conditioning."""
    p = validate_covariance_block(prior, dimension=len(prior)).copy()
    r = validate_covariance_block(noise, dimension=len(innovation))
    # Reject missing rows or columns before NumPy can repeat them during
    # measurement whitening or prior scaling.
    expected = (r.shape[0], p.shape[0])
    if np.shape(design) != expected:
        raise ValueError(f"design must have shape {expected}.")
    y, h = _whiten_measurements(innovation, design, r, numeric_backend=numeric_backend)
    if sequential:
        return _sequential(y, h, p)
    return _state_space_update(y, h, p)


def _sequential(y, h, p):
    # The scalar Joseph recurrence is algebraically valid but can lose many
    # digits when the prior spans hundreds of orders of magnitude.  Maintain a
    # square-root information factor instead: QR-factor the normalized prior
    # once, then insert each whitened row with Givens rotations.  This keeps
    # the row-by-row conditioning contract without forming a fragile normal
    # matrix or delegating to the batch path.
    scales, prior_whitener, scaled_design, values = _scaled_state_coordinates(
        y, h, p
    )
    _, triangular = np.linalg.qr(prior_whitener, mode="reduced")
    transformed_rhs = np.zeros(p.shape[0])
    for row, value in zip(scaled_design, values, strict=True):
        triangular, transformed_rhs = _append_information_row(
            triangular, transformed_rhs, row, value
        )
    return _unscale_solution(scales, triangular, transformed_rhs)


def _fit(model, rows, seed, noise, prior=None):
    factor = np.linalg.cholesky(noise)
    observed = _values(rows)
    if prior is not None:
        center, covariance = prior
        lp = np.linalg.cholesky(covariance)

    def predict(x):
        return model.predict(x, rows)

    def residual(x):
        data = solve_triangular(factor, difference(rows, observed, predict(x)), lower=True)
        return data if prior is None else np.r_[data, solve_triangular(lp, center - x, lower=True)]

    def jac(x):
        data = -solve_triangular(factor, _jacobian(predict, x, rows), lower=True)
        return data if prior is None else np.vstack(
            (data, -solve_triangular(lp, np.eye(lp.shape[0]), lower=True))
        )

    solution = least_squares(residual, seed, jac=jac, x_scale="jac", max_nfev=24)
    data = solution.jac[: len(observed)]
    rank = int(np.linalg.matrix_rank(data))
    diag = dict(
        rank=rank,
        parameters=len(seed),
        evaluations=solution.nfev,
        condition=float(np.linalg.cond(data)) if rank == len(seed) else None,
        residuals=difference(rows, observed, predict(solution.x)).tolist(),
        whitened=solution.fun[: len(observed)].tolist(),
    )
    if not solution.success or rank < len(seed) or diag["condition"] > 1e10:
        return dict(diag, status="insufficient_geometry")
    if prior is not None:
        # Condition at the converged linearization using one correlated block.
        # The pre-whitened data Jacobian has the residual's sign.
        correction = solution.fun[: len(observed)] - data @ (solution.x - center)
        dx, check = _sequential(correction, -data, covariance)
        diag["sequential_state"] = (center + dx).tolist()
        diag["sequential_covariance"] = check.tolist()
        if np.max(np.abs(solution.fun[: len(observed)])) > 8.0:
            return dict(diag, status="prior_or_measurement_conflict")
    _, s, v = np.linalg.svd(solution.jac, full_matrices=False)
    covariance = (v.T / s**2) @ v
    return dict(
        diag, status="estimated", state=solution.x.tolist(), covariance=((covariance + covariance.T) / 2).tolist()
    )


def _forecast(model, rows, arm):
    if "state" not in arm:
        return arm
    state = np.asarray(arm["state"])
    p = validate_covariance_block(arm["covariance"], dimension=len(state))

    def predict(x):
        return model.predict(x, rows)

    h = _jacobian(predict, state, rows)
    cov = h @ p @ h.T + joint_noise(rows)
    arm.update(
        predicted=predict(state).tolist(),
        forecast_covariance=((cov + cov.T) / 2).tolist(),
        sigma=np.sqrt(cov.diagonal()).tolist(),
    )
    if len(state) == 12:
        arm["relative"] = project_relative_state(state[:6], state[6:], p)
    return arm


def _identity(rows):
    ids, parents = set(), set()
    for r in rows:
        if (
            not r["id"]
            or r["id"] in ids
            or not r["station"]
            or not r["night"]
            or not r["pass_id"]
            or not isinstance(r["parents"], list)
            or not r["parents"]
            or not all(isinstance(k, str) and k for k in r["parents"])
            or parents.intersection(r["parents"])
            or len(set(r["parents"])) != len(r["parents"])
        ):
            raise ValueError("Missing lineage or duplicate source measurement")
        ids.add(r["id"])
        parents.update(r["parents"])
    return parents


def _has_answer(item):
    if isinstance(item, dict):
        return bool(
            set(item)
            & {
                "native",
                "observed",
                "code_m",
                "phase_m",
                "values",
                "ra_deg",
                "dec_deg",
                "observed_time_of_flight_s",
                "observed_two_way_range_km",
            }
        ) or any(_has_answer(v) for v in item.values())
    return isinstance(item, list) and any(_has_answer(v) for v in item)


def _partition(fit, later, cutoff):
    parents = _identity(fit + later)
    for k in ("night", "pass_id"):
        if {r[k] for r in fit} & {r[k] for r in later}:
            raise ValueError("Split pass or station-night")
    if {k for r in fit for k in r["shared"]} & {k for r in later for k in r["shared"]}:
        raise ValueError("Holdout shares an error source")
    for r in later:
        if _has_answer(r) or set(r) - _SCHEDULE or number(r["time_s"]) <= cutoff:
            raise ValueError("Provide only a future measurement schedule")
    return parents


def issue_fusion(problem, *, sensitivities=True):
    """No holdout values are accepted. All states refer to one ECI epoch, km and km/s."""
    p = deepcopy(problem)
    objects, cutoff = p["objects"], number(p["cutoff_s"])
    if p["schema"] != SCHEMA or not 1 <= len(objects) <= 2 or len(set(objects)) != len(objects):
        raise ValueError("Expected one object or an ordered pair")
    fit, rejected = freeze_rows(p["measurements"], cutoff_s=cutoff)
    later = p["schedule"]
    if not fit or not later:
        raise ValueError("Missing training or forecast opportunities")
    _partition(fit, later, cutoff)
    calibration = {k for r in fit for k in r.get("calibration_parents", [])}
    if calibration & _identity(fit):
        raise ValueError("A calibration standard cannot also be a fit observation")
    train = _identity(fit) | calibration
    test = _identity(later)
    if train & test:
        raise ValueError("Calibration leakage")
    if not all(r["object"] in objects for r in fit + later):
        raise ValueError("Unknown participant")
    n = len(objects) * 6
    noise = joint_noise(fit)
    joint_noise(later)
    if p.get("feedback") and number(p["feedback"]["origin_s"]) < cutoff:
        raise ValueError("Feedback must start at or after issue")
    model = NativeModel(
        objects, p["epoch_utc"], p["forces"], p["step_s"], fit + later, feedback=p.get("feedback"), cutoff_s=cutoff
    )
    prior = p["catalog"]
    if number(prior["available_s"]) > cutoff or prior["epoch_utc"] != p["epoch_utc"]:
        raise ValueError("Catalog unavailable at issue or wrong state epoch")
    if set(prior["parents"]) & test:
        raise ValueError("Catalog includes evaluation observations")
    covariance = validate_covariance_block(prior["covariance"], dimension=n)
    ogp = None
    if "history" in prior:
        ids, trajectory = catalog_states(
            prior["history"], objects=objects, epoch_utc=p["epoch_utc"], cutoff_s=cutoff, times=model.times
        )
        center = trajectory[0]
        ogp = dict(
            ids=ids,
            predicted=model.sample(trajectory, later).tolist(),
            onp_transition_error=(model.history(center) - trajectory).tolist(),
            times_s=model.times.tolist(),
        )
        if "batch" in prior:
            _, batch = catalog_states(
                prior["history"],
                objects=objects,
                epoch_utc=p["epoch_utc"],
                cutoff_s=cutoff,
                times=model.times,
                batch=prior["batch"],
            )
            ogp["multi_epoch_predicted"] = model.sample(batch, later).tolist()
            ogp["multi_epoch_initial_state"] = batch[0].tolist()
    else:
        center = vector(prior["state"], n)
    arms = {"catalog": dict(status="catalog_onp", state=center.tolist(), covariance=covariance.tolist())}
    assisted = any(r["association"] != "independent" for r in fit)
    if assisted:
        arms["observations"] = dict(status="catalog_assisted_association")
    else:
        try:
            if "seed" in p:
                seed = p["seed"]
                if (
                    seed["origin"] != "independent"
                    or number(seed["available_s"]) > cutoff
                    or set(seed["parents"]) & (set(prior["parents"]) | test)
                    or not seed["parents"]
                ):
                    raise ValueError("No independent seed")
                initial = vector(seed["state"], n)
            else:
                initial = independent_seed(fit, objects)
            arms["observations"] = _fit(model, fit, initial, noise)
        except (ValueError, np.linalg.LinAlgError):
            arms["observations"] = dict(status="insufficient_independent_initialization")
    overlap = sorted(set(prior["parents"]) & train)
    independent = (
        prior["ancestry_complete"] is True
        and bool(prior["parents"])
        and not overlap
        and not assisted
        and all(r.get("ancestry_complete") is True for r in fit)
    )
    arms["initialization_only"] = _fit(model, fit, center, noise)
    if independent:
        arms["fused"] = _fit(model, fit, center, noise, (center, covariance))
        if sensitivities:
            arms["weak_prior"] = _fit(model, fit, center, noise, (center, covariance * 100))
            arms["double_shared_sigma"] = _fit(
                model, fit, center, joint_noise(fit, shared_scale=2), (center, covariance)
            )
    else:
        arms["fused"] = dict(status="withheld_dependent_or_unknown")
    for arm in arms.values():
        _forecast(model, later, arm)
    visible = dict(p, measurements=fit, catalog={k: v for k, v in prior.items() if k != "history"})
    if "history" in prior:
        visible["catalog"]["history"] = [r for r in prior["history"] if r["available_s"] <= cutoff]
    if "seed" in p and p["seed"]["available_s"] > cutoff:
        visible.pop("seed")
    return seal(
        dict(
            schema=SCHEMA,
            cutoff_s=cutoff,
            epoch_utc=p["epoch_utc"],
            objects=objects,
            force_model=p["forces"],
            step_s=p["step_s"],
            inputs_sha256=canonical_digest(visible),
            fit_ids=[r["id"] for r in fit],
            excluded=rejected,
            schedule=later,
            arms=arms,
            shared_prior_parents=overlap,
            ogp=ogp,
            gain_claim=False,
        )
    )


def score_fusion(issue, observations, *, expected_sha256):
    packet = open_packet(issue, expected_sha256)
    schedule = packet["schedule"]
    if len(observations) != len(schedule):
        raise ValueError("Score the entire scheduled block")
    ids = []
    for r, actual in zip(schedule, observations, strict=True):
        if (
            set(actual) != {"id", "values", "available_s"}
            or r["id"] != actual["id"]
            or number(actual["available_s"]) < r["time_s"]
        ):
            raise ValueError("Mismatched or premature holdout")
        ids.extend(f"{r['id']}/{j}" for j in range(len(r["units"])))
    truth = _values([dict(r, values=o["values"]) for r, o in zip(schedule, observations, strict=True)])
    scores = {}
    # Retain the arrays for this call only. Re-parsing a full nested
    # covariance per pass would cost O(passes * components**2) per arm.
    covariances = {}
    for name, arm in packet["arms"].items():
        if "predicted" not in arm:
            scores[name] = dict(status=arm["status"])
            continue
        errors = difference(schedule, truth, arm["predicted"])
        cov = np.asarray(arm["forecast_covariance"])
        covariances[name] = cov
        score = score_correlated_innovations(errors, cov, sample_ids=ids, arc_id=expected_sha256)
        scores[name] = dict(
            score,
            residuals=errors.tolist(),
            coverage_95=float(np.mean(np.abs(score["marginal_z"]) <= 1.959964)),
            nll=float((score["joint_nis"] + np.linalg.slogdet(cov)[1] + len(errors) * np.log(2 * np.pi)) / 2),
        )
    if packet["ogp"]:
        scores["ogp"] = dict(residuals=difference(schedule, truth, packet["ogp"]["predicted"]).tolist())
        if "multi_epoch_predicted" in packet["ogp"]:
            scores["multi_epoch_ogp"] = dict(
                residuals=difference(schedule, truth, packet["ogp"]["multi_epoch_predicted"]).tolist()
            )
    opportunities = {}
    for key in sorted({r["pass_id"] for r in schedule}):
        mask = np.repeat([r["pass_id"] == key for r in schedule], [len(r["units"]) for r in schedule])
        comparisons = {}
        block = np.ix_(mask, mask)
        for name, full_covariance in covariances.items():
            cov = full_covariance[block]
            residual = np.asarray(scores[name]["residuals"])[mask]
            comparisons[name] = float(
                (
                    residual @ np.linalg.solve(cov, residual)
                    + np.linalg.slogdet(cov)[1]
                    + len(residual) * np.log(2 * np.pi)
                )
                / 2
            )
        opportunities[key] = dict(
            marginal_nll=comparisons,
            delta_from_catalog={k: v - comparisons["catalog"] for k, v in comparisons.items()}
            if "catalog" in comparisons
            else {},
        )
    return seal(
        dict(
            issue_sha256=expected_sha256,
            observations_sha256=canonical_digest(observations),
            by_pass=opportunities,
            passes=dict(Counter(r["pass_id"] for r in schedule)),
            arms=scores,
            gain_claim=False,
        )
    )


def source_removal(problem):
    """Omit each station and sensor in turn without changing the scoring schedule."""
    visible, _ = freeze_rows(problem["measurements"], cutoff_s=problem["cutoff_s"])
    results = {}
    for field in ("station", "sensor"):
        for key in sorted({r[field] for r in visible}):
            subset = [r for r in visible if r[field] != key]
            results[f"{field}/{key}"] = (
                issue_fusion(dict(problem, measurements=subset), sensitivities=False)
                if subset
                else dict(status="no_observations")
            )
    return results
