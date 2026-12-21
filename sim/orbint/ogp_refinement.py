"""Matched differentiable OGP refinement for ORBINT investigations.

This owner is intentionally a thin adapter around
``sim.estimation.ogp_od.fit_ogp_mean_elements_to_observations``.  It does not
implement another propagator or turn an element fit into an interpretation of
operator intent.  A request declares one OGP hypothesis (or a bounded family
of element variants); the owner runs the same observations through the
finite-difference and native-Jacobian paths and reports both fit and untouched
holdout evidence.

The adapter is useful to both ORBINT search modes:

* ``targeted`` evaluates the explicitly named hypotheses;
* ``brute_force``/``exhaustive`` expands a declared Cartesian parameter grid
  (or evaluates an explicit, bounded candidate list).

The two methods are paired, not substituted for one another.  In particular,
an analytic run that is unavailable on an installed wheel is returned as an
explicit unsupported candidate; it is never silently relabelled as an
analytic result after falling back to finite differences.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sim.dynamics.orbit.ogp import ogp_regime_for_elements
from sim.dynamics.orbit.tle import (
    TLEElements,
    ogp_mean_elements_from_mapping,
    ogp_mean_elements_to_mapping,
    parse_tle_lines,
)
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.ogp_od import fit_ogp_mean_elements_to_observations
from sim.estimation.weighting import validate_covariance_block
from sim.orbint.delivery import _seal

REQUEST_SCHEMA = "oel.orbint.ogp_refinement_request.v1"
PLAN_SCHEMA = "oel.orbint.ogp_refinement_plan.v1"
RESULT_SCHEMA = "oel.orbint.ogp_refinement.v1"
SUPPORT_SCHEMA = "oel.orbint.ogp_refinement_support.v1"
MAX_CANDIDATES = 4096
MAX_OBSERVATIONS = 4096

_FORBIDDEN_KEYS = {
    "module",
    "modules",
    "import",
    "imports",
    "callable",
    "factory",
    "plugin",
    "plugins",
    "python",
    "code",
    "eval",
    "exec",
    "class",
}

# These are the only fit controls intentionally exposed through this JSON
# owner.  ``jacobian_mode`` is owned by the paired comparison and ``output_dir``
# is deliberately absent: an ORBINT action must not write an arbitrary path.
_FIT_OPTION_KEYS = {
    "position_sigma_km",
    "velocity_sigma_km_s",
    "covariance_blocks",
    "parameterization",
    "estimate_bstar",
    "bstar_prior_sigma",
    "estimate_epoch_offset",
    "epoch_offset_prior_sigma_s",
    "max_nfev",
    "robust_loss",
    "robust_f_scale",
    "sigma_clip_threshold",
    "validation_reference",
    "propagation_backend",
}

_ELEMENT_FIELDS = {name for name in TLEElements.__dataclass_fields__ if name not in {"line1", "line2"}}
_VARIANT_FIELDS = {
    "epoch_jd_utc",
    "mean_motion_derivative_rev_per_day2",
    "mean_motion_second_derivative_rev_per_day3",
    "bstar",
    "ephemeris_type",
    "element_number",
    "inclination_deg",
    "raan_deg",
    "eccentricity",
    "argp_deg",
    "mean_anomaly_deg",
    "mean_motion_rev_per_day",
    "revolution_number",
}


# Four-tuples are consumed by sim.orbint.interface in exactly this form:
# mode, required names, optional names, description.
ROUTES: dict[str, tuple[str, str, str, str]] = {
    "inspect_ogp_refinement": (
        "read",
        "",
        "regime backend",
        "Inspect installed near-Earth and deep-space differentiable OGP support and its limits.",
    ),
    "inspect_ogp_support": (
        "read",
        "",
        "regime backend",
        "Inspect installed near-Earth and deep-space differentiable OGP support and its limits.",
    ),
    "plan_ogp_refinement": (
        "read",
        "request",
        "",
        "Validate a bounded targeted or brute-force OGP refinement design without fitting or scoring the supplied rows.",
    ),
    "refine_ogp": (
        "compute",
        "request",
        "",
        "Run matched finite-difference and native-Jacobian OGP fits with untouched out-of-sample validation.",
    ),
    "run_ogp_refinement": (
        "compute",
        "request",
        "",
        "Run matched finite-difference and native-Jacobian OGP fits with untouched out-of-sample validation.",
    ),
    "compare_ogp_refinement": (
        "read",
        "result",
        "",
        "Summarize a completed matched refinement result without rerunning its fits.",
    ),
}


def _guard(value: Any, path: str = "inputs") -> None:
    """Reject executable values and non-JSON objects at the action boundary."""

    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key)
            if key.lower() in _FORBIDDEN_KEYS or key.startswith("__"):
                raise ValueError(f"{path}.{key} cannot contain executable input")
            _guard(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _guard(item, f"{path}[{index}]")
        return
    if value is None or isinstance(value, (str, int, float, bool)):
        return
    raise ValueError(f"{path} must contain JSON values only")


def _json_request(value: Any, name: str = "request") -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _guard(value, name)
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be strict JSON") from exc
    return dict(value)


def _finite(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite numeric data") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite numeric data")
    return number


def _normalise_observations(request: Mapping[str, Any]) -> dict[str, Any]:
    raw = request.get("observations")
    if not isinstance(raw, Mapping):
        raise ValueError("request.observations must be an object")
    raw = dict(raw)

    rows = raw.get("rows")
    covariance_from_rows = None
    if rows is not None:
        if not isinstance(rows, list) or not rows:
            raise ValueError("observations.rows must be a nonempty list")
        times: list[float] = []
        positions: list[list[float]] = []
        velocities: list[list[float]] = []
        row_covariance: list[Any] = []
        saw_covariance = False
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"observations.rows[{index}] must be an object")
            missing = {"jd_utc", "position_teme_km", "velocity_teme_km_s"} - set(row)
            if missing:
                raise ValueError(f"observations.rows[{index}] missing {sorted(missing)}")
            times.append(_finite(row["jd_utc"], f"observations.rows[{index}].jd_utc"))
            positions.append(
                [_finite(v, f"observations.rows[{index}].position_teme_km") for v in row["position_teme_km"]]
            )
            velocities.append(
                [_finite(v, f"observations.rows[{index}].velocity_teme_km_s") for v in row["velocity_teme_km_s"]]
            )
            if "covariance" in row:
                saw_covariance = True
                row_covariance.append(row["covariance"])
            else:
                row_covariance.append(None)
        if saw_covariance and any(item is None for item in row_covariance):
            raise ValueError("Either every observation row supplies covariance or none does")
        covariance_from_rows = row_covariance if saw_covariance else None
    else:
        missing = {"times_jd_utc", "positions_teme_km", "velocities_teme_km_s"} - set(raw)
        if missing:
            raise ValueError(f"observations missing {sorted(missing)}")
        times = [_finite(v, "observations.times_jd_utc") for v in raw["times_jd_utc"]]
        positions = [list(row) for row in raw["positions_teme_km"]]
        velocities = [list(row) for row in raw["velocities_teme_km_s"]]

    if not 3 <= len(times) <= MAX_OBSERVATIONS:
        raise ValueError(f"Declare between 3 and {MAX_OBSERVATIONS} observations")
    epochs = np.asarray(times, dtype=float)
    pos = np.asarray(positions, dtype=float)
    vel = np.asarray(velocities, dtype=float)
    if pos.shape != (len(times), 3) or vel.shape != (len(times), 3):
        raise ValueError("TEME positions and velocities must each have shape (N, 3)")
    if not np.isfinite(epochs).all() or not np.isfinite(pos).all() or not np.isfinite(vel).all():
        raise ValueError("OGP observations must be finite")
    if np.any(np.diff(epochs) <= 0.0):
        raise ValueError("OGP observation epochs must be strictly increasing")

    boundary = raw.get("fit_until_jd_utc", request.get("fit_until_jd_utc"))
    if boundary is None:
        raise ValueError("Declare observations.fit_until_jd_utc to preserve out-of-sample validation")
    boundary = _finite(boundary, "observations.fit_until_jd_utc")
    fit_count = int(np.count_nonzero(epochs <= boundary + 1.0e-12))
    holdout_count = int(np.count_nonzero(epochs > boundary + 1.0e-12))
    if fit_count < 2 or holdout_count < 1:
        raise ValueError("Require at least two fit samples and one untouched holdout sample")

    covariance = raw.get("covariance_blocks")
    if covariance is not None and covariance_from_rows is not None:
        raise ValueError("Specify covariance_blocks or row covariance, not both")
    if covariance is None:
        covariance = covariance_from_rows
    if covariance is not None:
        covariance_array = np.asarray(covariance, dtype=float)
        if covariance_array.shape not in {(6, 6), (len(times), 6, 6)}:
            raise ValueError("covariance_blocks must have shape (6, 6) or (N, 6, 6)")
        if not np.isfinite(covariance_array).all():
            raise ValueError("covariance_blocks must be finite")
        blocks = (
            covariance_array if covariance_array.ndim == 3 else np.broadcast_to(covariance_array, (len(times), 6, 6))
        )
        for index, block in enumerate(blocks):
            validate_covariance_block(block, dimension=6, field_name=f"OGP observation {index} covariance")
        covariance = covariance_array.tolist()

    result = {
        "times_jd_utc": epochs.tolist(),
        "positions_teme_km": pos.tolist(),
        "velocities_teme_km_s": vel.tolist(),
        "fit_until_jd_utc": boundary,
        "fit_sample_count": fit_count,
        "holdout_sample_count": holdout_count,
    }
    if covariance is not None:
        result["covariance_blocks"] = covariance
    return result


def _parse_template(raw: Mapping[str, Any], *, name: str = "template") -> TLEElements:
    if "template_tle" in raw:
        tle = raw["template_tle"]
        if (
            not isinstance(tle, Mapping)
            or set(tle) - {"line1", "line2", "require_checksum"}
            or not {"line1", "line2"} <= set(tle)
        ):
            raise ValueError(f"{name}_tle must contain line1 and line2")
        return parse_tle_lines(
            str(tle["line1"]),
            str(tle["line2"]),
            require_checksum=bool(tle.get("require_checksum", False)),
        )
    if "template_elements" in raw:
        elements = raw["template_elements"]
        if not isinstance(elements, Mapping):
            raise ValueError(f"{name}_elements must be an object")
        return ogp_mean_elements_from_mapping(dict(elements))
    raise ValueError(f"{name} requires template_tle or template_elements")


def _candidate_elements(base: TLEElements, candidate: Mapping[str, Any]) -> TLEElements:
    dynamics = str(candidate.get("dynamics", "ogp")).strip().lower()
    if dynamics not in {"ogp", "ogp_sgp4", "ogp_sdp4", "sgp4", "sdp4"}:
        raise ValueError("Only registered OGP dynamics are supported by this owner")
    if "template_tle" in candidate or "template_elements" in candidate:
        elements = _parse_template(candidate, name="candidate")
    else:
        elements = base
    overrides = candidate.get("overrides", {})
    if not isinstance(overrides, Mapping):
        raise ValueError("candidate.overrides must be an object")
    unknown = set(overrides) - _VARIANT_FIELDS
    if unknown:
        raise ValueError(f"Unsupported OGP candidate field(s): {sorted(unknown)}")
    if overrides:
        values = ogp_mean_elements_to_mapping(elements)
        values.update(dict(overrides))
        elements = ogp_mean_elements_from_mapping(values)
    if elements.ephemeris_type not in {"", "0"}:
        raise ValueError("Only ordinary OGP ephemeris type 0 is supported")
    if dynamics in {"ogp_sgp4", "sgp4"} and ogp_regime_for_elements(elements) != "sgp4":
        raise ValueError("Candidate dynamics ogp_sgp4 does not match deep-space mean elements")
    if dynamics in {"ogp_sdp4", "sdp4"} and ogp_regime_for_elements(elements) != "sdp4":
        raise ValueError("Candidate dynamics ogp_sdp4 does not match near-Earth mean elements")
    declared_regime = candidate.get("regime")
    if declared_regime is not None:
        expected = {"near_earth": "sgp4", "deep_space": "sdp4"}.get(
            str(declared_regime).lower(), str(declared_regime).lower()
        )
        if expected != ogp_regime_for_elements(elements):
            raise ValueError("Candidate regime does not match its OGP mean elements")
    return elements


def _grid_values(grid: Any) -> list[dict[str, Any]]:
    if grid is None:
        return [{}]
    if not isinstance(grid, Mapping) or not grid:
        raise ValueError("parameter_grid must be a nonempty object")
    keys = sorted(str(key) for key in grid)
    unknown = set(keys) - _VARIANT_FIELDS
    if unknown:
        raise ValueError(f"Unsupported parameter_grid field(s): {sorted(unknown)}")
    values: list[list[Any]] = []
    for key in keys:
        options = grid[key]
        if not isinstance(options, list) or not options:
            raise ValueError(f"parameter_grid.{key} must be a nonempty list")
        if len(options) > 128:
            raise ValueError("Each parameter_grid axis is limited to 128 values")
        values.append(options)
    return [dict(zip(keys, combination)) for combination in itertools.product(*values)]


def _prepare(request_value: Any) -> dict[str, Any]:
    request = _json_request(request_value)
    if request.get("schema") != REQUEST_SCHEMA:
        raise ValueError(f"Expected request schema {REQUEST_SCHEMA}")
    mode = str(request.get("mode", "targeted")).strip().lower()
    if mode == "exhaustive":
        mode = "brute_force"
    if mode not in {"targeted", "brute_force"}:
        raise ValueError("mode must be targeted or brute_force")
    observations = _normalise_observations(request)
    base = _parse_template(request)
    raw_candidates = request.get("hypotheses", request.get("candidates"))
    if raw_candidates is None:
        raw_candidates = [{"id": "base"}]
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("Declare at least one hypothesis")
    if len(raw_candidates) > MAX_CANDIDATES:
        raise ValueError(f"Declare no more than {MAX_CANDIDATES} hypotheses")
    if mode == "targeted" and request.get("parameter_grid") is not None:
        raise ValueError("targeted mode requires explicit hypotheses; use brute_force for parameter_grid")
    grid = _grid_values(request.get("parameter_grid")) if mode == "brute_force" else [{}]

    budget = request.get("budget", {})
    if budget is None:
        budget = {}
    if not isinstance(budget, Mapping):
        raise ValueError("budget must be an object")
    raw_limit = budget.get(
        "max_candidates", request.get("max_candidates", MAX_CANDIDATES if mode == "targeted" else 64)
    )
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or not 1 <= raw_limit <= MAX_CANDIDATES:
        raise ValueError(f"budget.max_candidates must be an integer from 1 to {MAX_CANDIDATES}")
    declarations: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_candidates):
        if not isinstance(raw, Mapping):
            raise ValueError(f"hypotheses[{index}] must be an object")
        raw = dict(raw)
        candidate_id = str(raw.get("id", f"hypothesis-{index + 1}")).strip()
        if not candidate_id:
            raise ValueError("Every hypothesis requires a nonempty id")
        if candidate_id in seen_ids:
            raise ValueError(f"Repeated hypothesis id {candidate_id!r}")
        seen_ids.add(candidate_id)
        concept_id = str(raw.get("concept_id", candidate_id)).strip()
        parent = raw.get("parent_hypothesis")
        # Resolve the base candidate once so malformed variants fail in the
        # plan, before any solver has started.
        base_elements = _candidate_elements(base, raw)
        declared_overrides = dict(raw.get("overrides", {}) or {})
        if len(grid) > 1 and ("template_tle" in raw or "template_elements" in raw):
            raise ValueError("parameter_grid variants require one shared request template")
        for variant_index, extra in enumerate(grid):
            merged = dict(declared_overrides)
            overlap = set(merged) & set(extra)
            if overlap:
                raise ValueError(f"Hypothesis {candidate_id} repeats grid field(s): {sorted(overlap)}")
            merged.update(extra)
            variant = dict(raw)
            variant["overrides"] = merged
            # A template override is incompatible with a Cartesian element
            # grid; the check above leaves the error explicit rather than
            # silently applying the grid to a different template.
            if variant_index or merged != declared_overrides or "overrides" in raw:
                elements = _candidate_elements(base, variant)
            else:
                elements = base_elements
            variant_id = candidate_id if len(grid) == 1 else f"{candidate_id}/v{variant_index:04d}"
            declarations.append(
                dict(
                    id=variant_id,
                    concept_id=concept_id,
                    parent_hypothesis=parent,
                    declaration=variant,
                    elements=elements,
                    regime=ogp_regime_for_elements(elements),
                )
            )
    if len(declarations) > raw_limit:
        scheduled = declarations[:raw_limit]
        deferred = declarations[raw_limit:]
    else:
        scheduled, deferred = declarations, []
    fit_options = request.get("fit_options", {})
    if not isinstance(fit_options, Mapping):
        raise ValueError("fit_options must be an object")
    unknown_options = set(fit_options) - _FIT_OPTION_KEYS
    if unknown_options:
        raise ValueError(f"Unsupported fit option(s): {sorted(unknown_options)}")
    fit_options = dict(fit_options)
    if "covariance_blocks" in fit_options and "covariance_blocks" in observations:
        raise ValueError("Specify covariance_blocks in observations or fit_options, not both")
    if "max_nfev" in fit_options:
        max_nfev = fit_options["max_nfev"]
        if isinstance(max_nfev, bool) or not isinstance(max_nfev, int) or not 1 <= max_nfev <= 10000:
            raise ValueError("fit_options.max_nfev must be an integer from 1 to 10000")
    return dict(
        request=request,
        request_sha256=canonical_digest(request),
        mode=mode,
        base=base,
        observations=observations,
        fit_options=fit_options,
        declarations=scheduled,
        deferred=deferred,
        budget=dict(budget, max_candidates=raw_limit),
    )


def _public_elements(elements: TLEElements) -> dict[str, Any]:
    return ogp_mean_elements_to_mapping(elements)


def _plan_data(prepared: Mapping[str, Any]) -> dict[str, Any]:
    declarations = prepared["declarations"]
    return dict(
        schema=PLAN_SCHEMA,
        status="planned" if not prepared["deferred"] else "budget_exhausted",
        request_sha256=prepared["request_sha256"],
        mode=prepared["mode"],
        counts={
            "declared": len(declarations) + len(prepared["deferred"]),
            "scheduled": len(declarations),
            "deferred": len(prepared["deferred"]),
            "fit_samples": prepared["observations"]["fit_sample_count"],
            "holdout_samples": prepared["observations"]["holdout_sample_count"],
        },
        candidates=[
            dict(
                id=row["id"],
                concept_id=row["concept_id"],
                parent_hypothesis=row["parent_hypothesis"],
                regime=row["regime"],
                elements=_public_elements(row["elements"]),
            )
            for row in declarations
        ],
        deferred_ids=[row["id"] for row in prepared["deferred"]],
        observation_partition={
            "fit_until_jd_utc": prepared["observations"]["fit_until_jd_utc"],
            "fit_sample_count": prepared["observations"]["fit_sample_count"],
            "holdout_sample_count": prepared["observations"]["holdout_sample_count"],
            "selection_uses": "fit rows only",
            "confirmation_uses": "untouched holdout rows after both fits are frozen",
        },
        matched_methods={
            "original": "finite_difference",
            "refined": "analytic native OGP Jacobian",
            "same_fit_options": True,
            "same_budget": True,
        },
        fit_options=prepared["fit_options"],
        limitations=[
            "A candidate variant changes continuous mean elements; a distinct variant is not independent evidence.",
            "The fit is conditional on OGP-WGS72 TEME dynamics and supplied measurement covariance.",
            "No route in this owner infers operator intent or converts B* to a physical drag coefficient.",
        ],
    )


def plan_ogp_refinement(request: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and cost a refinement design without invoking the estimator."""

    prepared = _prepare(request)
    return _seal(_plan_data(prepared))


def _metric(report: Mapping[str, Any], part: str) -> dict[str, Any] | None:
    metrics = report.get("state_space_metrics", {}).get(part)
    return None if not isinstance(metrics, Mapping) or metrics.get("status") == "not_evaluated" else dict(metrics)


def _fit_summary(report: Mapping[str, Any], requested_mode: str) -> dict[str, Any]:
    solver = report.get("solver", {})
    derivatives = report.get("fit_derivatives") or []
    derivative = derivatives[-1] if derivatives else None
    return {
        "status": "complete" if solver.get("success") else "failed",
        "requested_jacobian": requested_mode,
        "used_jacobian": None if derivative is None else derivative.get("used"),
        "fallback_reason": None if derivative is None else derivative.get("fallback_reason"),
        "fit_whitened_rms": report.get("state_space_metrics", {}).get("fit_whitened_rms"),
        "holdout_whitened_rms": report.get("state_space_metrics", {}).get("holdout_whitened_rms"),
        "final_fit": _metric(report, "final_fit"),
        "final_holdout": _metric(report, "final_holdout"),
        "solver_success": bool(solver.get("success")),
        "solver_calls": solver.get("nfev"),
        "start_elements": report.get("template_elements"),
        "estimated_elements": report.get("estimated_elements"),
        "regime_classification": report.get("regime_classification"),
        "rejected_observations": sum(not bool(row.get("accepted", True)) for row in solver.get("decision_records", [])),
        "solver_decision_count": len(solver.get("decision_records", [])),
        "data_rank": None if derivative is None else derivative.get("data_rank"),
        "augmented_rank": None if derivative is None else derivative.get("augmented_rank"),
    }


def _fit_candidate(
    elements: TLEElements, observations: Mapping[str, Any], options: Mapping[str, Any], method: str
) -> dict[str, Any]:
    requested = "finite_difference" if method == "original" else "analytic"
    kwargs: dict[str, Any] = dict(
        times_jd_utc=observations["times_jd_utc"],
        positions_teme_km=observations["positions_teme_km"],
        velocities_teme_km_s=observations["velocities_teme_km_s"],
        template_elements=elements,
        fit_until_jd_utc=observations["fit_until_jd_utc"],
        jacobian_mode=requested,
    )
    for key in (
        "position_sigma_km",
        "velocity_sigma_km_s",
        "covariance_blocks",
    ):
        if key in observations:
            kwargs[key] = observations[key]
    kwargs.update(dict(options))
    # The paired comparison owns this setting.  A caller cannot accidentally
    # make the original and refined paths use different derivative methods.
    kwargs["jacobian_mode"] = requested
    try:
        report = fit_ogp_mean_elements_to_observations(**kwargs)
    except (RuntimeError, ValueError, ImportError) as exc:
        message = str(exc)
        unsupported = requested == "analytic" and (
            "unavailable" in message.lower()
            or "requires" in message.lower()
            or "unsupported" in message.lower()
            or "jacobian" in message.lower()
        )
        return {
            "status": "unsupported" if unsupported else "failed",
            "requested_jacobian": requested,
            "reason": message,
            "exception_type": type(exc).__name__,
            "report": None,
            "summary": None,
        }
    return {
        "status": "complete" if report.get("solver", {}).get("success") else "failed",
        "requested_jacobian": requested,
        "reason": None if report.get("solver", {}).get("success") else report.get("solver", {}).get("message"),
        "exception_type": None,
        "report": report,
        "summary": _fit_summary(report, requested),
    }


def _comparison(original: Mapping[str, Any], refined: Mapping[str, Any]) -> dict[str, Any]:
    if original.get("status") != "complete" or refined.get("status") != "complete":
        return {
            "status": "incomplete",
            "fit_equivalence": "not_evaluated",
            "out_of_sample": "not_evaluated",
            "reason": "Both original and refined fits must converge before comparison",
        }
    first = original["summary"]
    second = refined["summary"]
    fit_a = float(first["fit_whitened_rms"])
    fit_b = float(second["fit_whitened_rms"])
    hold_a = first.get("holdout_whitened_rms")
    hold_b = second.get("holdout_whitened_rms")
    fit_scale = max(1.0, abs(fit_a), abs(fit_b))
    fit_delta = fit_b - fit_a
    equivalent = abs(fit_delta) <= 1.0e-8 * fit_scale
    if hold_a is None or hold_b is None:
        out_of_sample = "not_evaluated"
    else:
        hold_delta = float(hold_b) - float(hold_a)
        hold_scale = max(1.0, abs(float(hold_a)), abs(float(hold_b)))
        if abs(hold_delta) <= 1.0e-8 * hold_scale:
            out_of_sample = "tie"
        elif hold_delta < 0.0:
            out_of_sample = "improved"
        else:
            out_of_sample = "degraded"
    # This is a solver comparison, not a post-hoc selection using holdout.
    # ``fit_only`` makes that boundary machine-readable to downstream agents.
    return {
        "status": "complete",
        "fit_whitened_rms_delta_refined_minus_original": fit_delta,
        "holdout_whitened_rms_delta_refined_minus_original": None
        if hold_a is None or hold_b is None
        else float(hold_b) - float(hold_a),
        "fit_equivalence": "equivalent" if equivalent else ("refined_lower" if fit_delta < 0.0 else "original_lower"),
        "out_of_sample": out_of_sample,
        "refinement_decision": "accepted_for_fit_parity" if fit_delta <= 1.0e-8 * fit_scale else "review_required",
        "selection_metric": "fit_whitened_rms_only",
        "holdout_is_confirmation_only": True,
        "fresh_model_evaluation_before_acceptance": True,
        "branch_changes": {
            "status": "fixed_ogp_regime",
            "changed": first.get("regime_classification") != second.get("regime_classification"),
            "original": first.get("regime_classification"),
            "refined": second.get("regime_classification"),
        },
        "rejected_steps": {
            "status": "not_exposed_by_batch_least_squares_owner",
            "count": None,
        },
    }


def _run_pair(row: Mapping[str, Any], prepared: Mapping[str, Any]) -> dict[str, Any]:
    original = _fit_candidate(row["elements"], prepared["observations"], prepared["fit_options"], "original")
    refined = _fit_candidate(row["elements"], prepared["observations"], prepared["fit_options"], "refined")
    return {
        "id": row["id"],
        "concept_id": row["concept_id"],
        "parent_hypothesis": row["parent_hypothesis"],
        "regime": row["regime"],
        "template_elements": _public_elements(row["elements"]),
        "matched_inputs": {
            "request_sha256": prepared["request_sha256"],
            "fit_until_jd_utc": prepared["observations"]["fit_until_jd_utc"],
            "fit_sample_count": prepared["observations"]["fit_sample_count"],
            "holdout_sample_count": prepared["observations"]["holdout_sample_count"],
            "fit_options": prepared["fit_options"],
            "original_budget_nfev": prepared["fit_options"].get("max_nfev", 120),
            "refined_budget_nfev": prepared["fit_options"].get("max_nfev", 120),
        },
        "original": original,
        "refined": refined,
        "comparison": _comparison(original, refined),
    }


def _selection(pairs: Sequence[Mapping[str, Any]], method: str) -> dict[str, Any]:
    rows = [p for p in pairs if p[method]["status"] == "complete"]
    if not rows:
        return {"status": "no_complete_fit", "method": method, "selected_id": None, "candidate_ids": []}
    rows = sorted(rows, key=lambda p: (float(p[method]["summary"]["fit_whitened_rms"]), p["id"]))
    return {
        "status": "selected_on_fit_only",
        "method": method,
        "selected_id": rows[0]["id"],
        "candidate_ids": [p["id"] for p in rows],
        "holdout_used": False,
    }


def run_ogp_refinement(request: Mapping[str, Any]) -> dict[str, Any]:
    """Run matched original/refined fits for a bounded OGP candidate family."""

    prepared = _prepare(request)
    pairs = [_run_pair(row, prepared) for row in prepared["declarations"]]
    original_complete = sum(pair["original"]["status"] == "complete" for pair in pairs)
    refined_complete = sum(pair["refined"]["status"] == "complete" for pair in pairs)
    data = {
        "schema": RESULT_SCHEMA,
        "status": "complete" if original_complete else "review_required",
        "request_sha256": prepared["request_sha256"],
        "mode": prepared["mode"],
        "counts": {
            "scheduled": len(pairs),
            "deferred": len(prepared["deferred"]),
            "original_complete": original_complete,
            "refined_complete": refined_complete,
            "original_failed": sum(pair["original"]["status"] == "failed" for pair in pairs),
            "refined_failed": sum(pair["refined"]["status"] == "failed" for pair in pairs),
            "refined_unsupported": sum(pair["refined"]["status"] == "unsupported" for pair in pairs),
        },
        "candidates": pairs,
        "selection": {
            "original": _selection(pairs, "original"),
            "refined": _selection(pairs, "refined"),
        },
        "observation_partition": {
            "fit_until_jd_utc": prepared["observations"]["fit_until_jd_utc"],
            "fit_sample_count": prepared["observations"]["fit_sample_count"],
            "holdout_sample_count": prepared["observations"]["holdout_sample_count"],
            "selection_uses": "fit rows only",
            "confirmation_uses": "holdout rows evaluated after all candidates are frozen",
            "hidden_rows_can_change_fit": False,
        },
        "matched_methods": {
            "original": "finite_difference",
            "refined": "analytic native OGP Jacobian",
            "same_inputs": True,
            "same_fit_options": True,
            "same_evaluation_budget": True,
        },
        "limitations": [
            "This is an OGP-WGS72 TEME fit, not a precise-orbit or operational TLE product.",
            "An analytic candidate marked unsupported is not a finite-difference substitute.",
            "Continuous variants of one hypothesis are parameter variants, not independent concepts or evidence.",
            "The result does not identify an operator, intent, physical drag coefficient or causal mechanism.",
            "Deep-space analytic derivatives remain unavailable when the installed native wheel does not advertise them.",
        ],
        "intent_established": False,
    }
    return _seal(data)


def compare_ogp_refinement(result: Mapping[str, Any]) -> dict[str, Any]:
    """Read and summarize a previously returned refinement packet."""

    if not isinstance(result, Mapping):
        raise ValueError("result must be an object")
    if set(result) == {"data", "sha256"}:
        if not isinstance(result["data"], Mapping) or canonical_digest(result["data"]) != result["sha256"]:
            raise ValueError("result schema or digest mismatch")
        data = dict(result["data"])
    else:
        data = dict(result)
    if data.get("schema") != RESULT_SCHEMA:
        raise ValueError(f"Expected {RESULT_SCHEMA}")
    pairs = data.get("candidates")
    if not isinstance(pairs, list):
        raise ValueError("result.candidates must be a list")
    return {
        "schema": "oel.orbint.ogp_refinement_comparison.v1",
        "status": data.get("status"),
        "request_sha256": data.get("request_sha256"),
        "mode": data.get("mode"),
        "counts": data.get("counts"),
        "selection": data.get("selection"),
        "pairs": [
            {
                "id": row.get("id"),
                "concept_id": row.get("concept_id"),
                "regime": row.get("regime"),
                "original": row.get("original", {}).get("summary"),
                "refined": row.get("refined", {}).get("summary"),
                "comparison": row.get("comparison"),
            }
            for row in pairs
        ],
        "holdout_is_confirmation_only": True,
        "intent_established": False,
    }


def _native_support() -> dict[str, Any]:
    try:
        from sim.rust_orbit_backend import _extension

        native = _extension()
        location = str(getattr(native, "__file__", "")) or None
        observation_batch = getattr(native, "OGPObservationBatch", None)
        return {
            "extension_available": True,
            "extension_module": location,
            "ogp_observation_batch": observation_batch is not None,
            "residual_jacobian": bool(
                observation_batch is not None and hasattr(observation_batch, "residual_jacobian_bytes")
            ),
            "deep_space_derivatives": bool(getattr(native, "OGP_DEEP_SPACE_DERIVATIVES", False)),
        }
    except (ImportError, RuntimeError, OSError) as exc:
        return {
            "extension_available": False,
            "extension_module": None,
            "ogp_observation_batch": False,
            "residual_jacobian": False,
            "deep_space_derivatives": False,
            "reason": f"{type(exc).__name__}: {exc}",
        }


def inspect_ogp_refinement(regime: str | None = None, backend: str | None = None) -> dict[str, Any]:
    """Return the installed support matrix without executing a fit."""

    selected = None if regime is None else str(regime).strip().lower()
    aliases = {"near_earth": "sgp4", "deep_space": "sdp4"}
    selected = aliases.get(selected, selected)
    if selected is not None and selected not in {"sgp4", "sdp4"}:
        raise ValueError("regime must be sgp4, sdp4, near_earth or deep_space")
    native = _native_support()
    rows = []
    for current in ("sgp4", "sdp4"):
        analytic = bool(native["residual_jacobian"] and (current == "sgp4" or native["deep_space_derivatives"]))
        rows.append(
            {
                "regime": current,
                "parameterizations": ["classical_delta", "equinoctial_nonsingular"],
                "finite_difference": {
                    "supported": True,
                    "backends": ["scalar_reference", "accelerated"]
                    + (["rust"] if native["extension_available"] else []),
                },
                "analytic": {
                    "supported": analytic,
                    "backend": "rust_fused" if analytic else None,
                    "reason": None
                    if analytic
                    else (
                        "installed native wheel does not advertise OGP-dSDP4 derivatives"
                        if current == "sdp4"
                        else "full native OGP observation Jacobian is unavailable"
                    ),
                },
                "limits": [
                    "Fixed OGP epoch and WGS72 mean-element model.",
                    "Epoch adjustment is withheld from the analytic path.",
                    "Singular classical angles and branch-local resonance samples are withheld.",
                ],
            }
        )
    if selected is not None:
        rows = [row for row in rows if row["regime"] == selected]
    result = {
        "schema": SUPPORT_SCHEMA,
        "status": "ready"
        if all(row["analytic"]["supported"] for row in rows)
        else "partial"
        if any(row["analytic"]["supported"] for row in rows)
        else "finite_difference_only",
        "native": native,
        "backend_filter": backend,
        "regimes": rows,
        "ordinary_ogp_preserved": True,
        "intent_established": False,
        "limitations": [
            "Support is installed-wheel capability, not independent state or gradient qualification.",
            "Deep-space analytic support must be qualified separately from near-Earth dSGP4.",
            "External derivative references and operational tracking calibration are not supplied by this route.",
        ],
    }
    return result


def dispatch(name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch one JSON-shaped ORBINT operation to this owner."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    if not isinstance(args, Mapping):
        raise ValueError("args must be an object")
    _guard(args)
    name = name.strip()
    if name not in ROUTES:
        return {"status": "unsupported", "reason": f"Unknown operation {name!r}", "available_actions": sorted(ROUTES)}
    if name in {"inspect_ogp_refinement", "inspect_ogp_support"}:
        return inspect_ogp_refinement(**dict(args))
    if name == "plan_ogp_refinement":
        return plan_ogp_refinement(args["request"])
    if name in {"refine_ogp", "run_ogp_refinement"}:
        return run_ogp_refinement(args["request"])
    if name == "compare_ogp_refinement":
        return compare_ogp_refinement(args["result"])
    raise AssertionError(f"Unhandled OGP refinement action {name}")


__all__ = [
    "PLAN_SCHEMA",
    "REQUEST_SCHEMA",
    "RESULT_SCHEMA",
    "ROUTES",
    "SUPPORT_SCHEMA",
    "compare_ogp_refinement",
    "dispatch",
    "inspect_ogp_refinement",
    "plan_ogp_refinement",
    "run_ogp_refinement",
]
