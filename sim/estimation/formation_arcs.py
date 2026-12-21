"""Joint Cartesian formation products and multi-arc engineering replay.

The functions in this module deliberately operate on already estimated states
and covariance blocks.  They do not perform orbit determination or fill gaps:
that boundary keeps a read-only ORBINT inspection from silently turning a
missing arc into a smoothed trajectory.  The small JSON contract implemented by
``inspect_joint_arcs`` is useful to an agent because source identities,
reference roles, event boundaries and uncertainty are kept with every row.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import numpy as np

from sim.utils.frames import eci_relative_to_ric_rect

from .augmented_dynamics import canonical_digest


def array(value, shape):
    """Return a finite floating-point array with exactly ``shape``.

    ``array`` is intentionally the shared validation helper for the ORBINT
    structure and formation owners.  In particular, it does not flatten input
    silently: an incorrectly ordered covariance or state is a contract error.
    """

    expected = (shape,) if isinstance(shape, int) else tuple(shape)
    try:
        a = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Require finite numerical array of shape {expected}") from exc
    if a.shape != expected or a.dtype.kind not in "iuf" or not np.all(np.isfinite(a)):
        raise ValueError(f"Require finite numerical array of shape {expected}")
    return a.astype(float, copy=True)


def covariance(value, size):
    """Validate and return a symmetric positive-semidefinite covariance."""

    a = array(value, (size, size))
    scale = max(float(np.max(np.abs(a))), 1e-25)
    symmetry_tolerance = 1e-10 * scale
    if np.max(np.abs(a - a.T)) > symmetry_tolerance:
        raise ValueError("Invalid joint covariance")
    try:
        minimum = float(np.linalg.eigvalsh(a)[0])
    except np.linalg.LinAlgError as exc:
        raise ValueError("Invalid joint covariance") from exc
    if minimum < -1e-12 * scale:
        raise ValueError("Invalid joint covariance")
    return (a + a.T) / 2.0


def _scalar(value, label):
    try:
        return float(array(value, ()))
    except ValueError as exc:
        raise ValueError(f"joint_arcs requires a finite scalar {label}") from exc


def _state_pair(value, label="state"):
    if not isinstance(value, Mapping) or set(value) != {"chief", "deputy"}:
        raise ValueError(f"joint_arcs requires {label} with chief and deputy PV states")
    return array(value["chief"], (6,)), array(value["deputy"], (6,))


def _json_value(value, label):
    """Check optional metadata is JSON-safe without changing caller data."""

    try:
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"joint_arcs {label} must contain JSON values") from exc
    return value


def _source_metadata(item):
    sources = item.get("sources")
    if (
        not isinstance(sources, list)
        or not sources
        or len(set(sources)) != len(sources)
        or not all(isinstance(source, str) and source.strip() for source in sources)
    ):
        raise ValueError("joint_arcs arcs need distinct immutable source identities")
    source_roles = item.get("source_roles", {})
    if not isinstance(source_roles, Mapping) or not all(
        isinstance(key, str) and key in sources and isinstance(value, str) and value.strip()
        for key, value in source_roles.items()
    ):
        raise ValueError("joint_arcs source_roles must bind each declared source to a role")
    nuisance = item.get("nuisance", {})
    if not isinstance(nuisance, Mapping):
        raise ValueError("joint_arcs nuisance metadata must be a mapping")
    _json_value(source_roles, "source_roles")
    _json_value(nuisance, "nuisance")
    return sources, dict(source_roles), dict(nuisance)


def _boundary_details(boundary, kind):
    details = {"kind": kind}
    for key in ("parent", "participant", "reason", "event_id", "parameter_reset"):
        if key in boundary:
            _json_value(boundary[key], f"boundary {key}")
            details[key] = boundary[key]
    if kind in {"continuous", "impulse", "finite_burn"}:
        details["transition"] = array(boundary["transition"], (12, 12)).tolist()
        details["noise"] = covariance(boundary["noise"], 12).tolist()
        if "cross" in boundary:
            details["cross"] = array(boundary["cross"], (12, 12)).tolist()
    return details


def _project_pre_state(item, boundary, covariance_before, *, frame):
    # A boundary may carry the state immediately before an event.  Keeping it
    # optional preserves the compact continuous-arc form, while making event
    # replays lossless when the producer has supplied both sides.
    raw = item.get("pre_state", boundary.get("pre_state"))
    if raw is None:
        return None
    if covariance_before is None:
        raise ValueError("joint_arcs pre_state needs a preceding covariance")
    chief, deputy = _state_pair(raw, "pre_state")
    return project_relative_state(chief, deputy, covariance_before, frame=frame)


def project_relative_state(chief, deputy, joint_covariance, *, frame="RIC"):
    """Project an ordered chief/deputy Cartesian state and covariance.

    The input is ordered ``[chief PV, deputy PV]``.  EME2000 is a linear
    subtraction.  RIC is nonlinear because the chief defines the axes; its
    Jacobian is evaluated around the supplied chief/deputy state, so chief
    uncertainty and chief/deputy cross-covariance both contribute.
    """

    state = np.concatenate([array(chief, (6,)), array(deputy, (6,))])
    p = covariance(joint_covariance, 12)
    if frame == "EME2000":
        jac = np.hstack((-np.eye(6), np.eye(6)))
        value = jac @ state
    elif frame == "RIC":

        def transform(x):
            chief_rv = x[:6]
            if np.linalg.norm(np.cross(chief_rv[:3], chief_rv[3:6])) < 1e-12:
                raise ValueError("Undefined chief orbit normal")
            return eci_relative_to_ric_rect(x[6:], chief_rv, numeric_backend="python")

        value = transform(state)
        # Position and velocity use different scales.  The steps are large
        # enough to avoid cancellation in the frame transform, but small
        # relative to an orbital state; this is the same local derivative used
        # by the covariance transform and is verified with nonlinear draws.
        steps = 1e-6 * np.maximum(1.0, np.abs(state))
        steps[[0, 1, 2, 6, 7, 8]] = np.maximum(steps[[0, 1, 2, 6, 7, 8]], 1e-3)
        jac = np.empty((6, 12), dtype=float)
        for index, step in enumerate(steps):
            delta = np.zeros(12, dtype=float)
            delta[index] = step
            jac[:, index] = (transform(state + delta) - transform(state - delta)) / (2.0 * step)
    else:
        raise ValueError("Use RIC or EME2000")
    projected = jac @ p @ jac.T
    # Numerical differencing can introduce a tiny antisymmetric component.
    projected = (projected + projected.T) / 2.0
    return dict(
        frame=frame,
        state=value.tolist(),
        covariance=projected.tolist(),
        jacobian=jac.tolist(),
        units=["km"] * 3 + ["km/s"] * 3,
        scope=(
            "First-order joint propagation. Chief-defined RIC axes and fixed-plane "
            "angular rate; chief uncertainty is included through the local Jacobian."
            if frame == "RIC"
            else "First-order joint propagation in the fixed EME2000 frame."
        ),
    )


def transport_boundary(joint_covariance, transition, noise, *, cross=None):
    """Transport a boundary with correlated state and process errors.

    ``cross`` is :math:`Cov(x_k,w_k)` for ``x_{k+1}=F x_k+w_k``.  Therefore
    the direct block calculation is ``F P Fᵀ + F C + Cᵀ Fᵀ + Q``.  Validating
    the full block covariance catches cross terms that would otherwise produce
    a nonphysical post-event covariance.
    """

    p = covariance(joint_covariance, 12)
    f = array(transition, (12, 12))
    q = covariance(noise, 12)
    c = np.zeros_like(p) if cross is None else array(cross, (12, 12))
    block = np.block([[p, c], [c.T, q]])
    covariance(block, 24)
    result = f @ p @ f.T + f @ c + c.T @ f.T + q
    return (result + result.T) / 2.0


def _validate_roles(objects, roles):
    if roles is None:
        return {"chief": objects[0], "deputy": objects[1]}
    if not isinstance(roles, Mapping) or set(roles) != {"chief", "deputy"}:
        raise ValueError("joint_arcs roles must declare chief and deputy")
    if roles["chief"] != objects[0] or roles["deputy"] != objects[1]:
        raise ValueError("joint_arcs roles must match the declared covariance object order")
    return {"chief": objects[0], "deputy": objects[1]}


def _validate_boundary(boundary, *, kind, objects, previous_id):
    if not isinstance(boundary, Mapping) or boundary.get("kind") != kind:
        raise ValueError("joint_arcs each arc needs a declared boundary kind")
    if kind in {"initial", "gap", "reset"}:
        if "parent" in boundary:
            raise ValueError("joint_arcs initial, gap and reset boundaries do not use a parent")
        if kind == "initial" and previous_id is not None:
            raise ValueError("joint_arcs requires exactly one initial boundary")
        if kind != "initial" and previous_id is None:
            raise ValueError("joint_arcs gap or reset requires a preceding arc")
    elif kind in {"continuous", "impulse", "finite_burn"}:
        if previous_id is None or boundary.get("parent") != previous_id:
            raise ValueError("joint_arcs transition must extend its predecessor")
        if "transition" not in boundary or "noise" not in boundary:
            raise ValueError("joint_arcs transition boundary needs transition and noise")
        if kind != "continuous" and boundary.get("participant") not in (*objects, "both"):
            raise ValueError("joint_arcs maneuver boundary must identify its participant")
    else:
        raise ValueError(f"Unsupported joint_arcs boundary kind {kind!r}")


def inspect_joint_arcs(request: dict[str, Any]) -> dict:
    """Replay supplied formation arcs without interpolating across gaps.

    Required arc rows contain post-boundary chief/deputy states and a joint
    covariance.  Transition rows instead carry ``transition`` and ``noise``
    in their boundary; the previous row's covariance is transported.  An
    optional ``pre_state`` preserves the state on the other side of an event.
    """

    required = {"schema", "epoch_utc", "frame", "objects", "arcs", "cutoff_s"}
    optional = {"roles", "output_frame", "source_catalog", "metadata"}
    if not isinstance(request, Mapping) or set(request) - required - optional or not required <= set(request):
        raise ValueError("Require oel.joint_arcs.v1 with EME2000 PV in km and km/s")
    if request["schema"] != "oel.joint_arcs.v1" or request["frame"] != "EME2000":
        raise ValueError("Require oel.joint_arcs.v1 with EME2000 PV in km and km/s")
    from sim.data_io.time import parse_time

    try:
        parse_time(request["epoch_utc"])
    except Exception as exc:  # the public contract always reports joint_arcs errors
        raise ValueError("joint_arcs epoch_utc must be an absolute time") from exc
    ids = request["objects"]
    if (
        not isinstance(ids, list)
        or len(ids) != 2
        or not all(isinstance(k, str) and k.strip() for k in ids)
        or ids[0] == ids[1]
    ):
        raise ValueError("joint_arcs must declare distinct chief and deputy in covariance order")
    roles = _validate_roles(ids, request.get("roles"))
    output_frame = request.get("output_frame", "RIC")
    if output_frame not in {"RIC", "EME2000"}:
        raise ValueError("joint_arcs output_frame must be RIC or EME2000")
    if "source_catalog" in request:
        if not isinstance(request["source_catalog"], Mapping):
            raise ValueError("joint_arcs source_catalog must be a mapping")
        _json_value(request["source_catalog"], "source_catalog")
    if "metadata" in request:
        _json_value(request["metadata"], "metadata")
    arcs = request["arcs"]
    if not isinstance(arcs, list):
        raise ValueError("joint_arcs arcs must be a list")
    cutoff = _scalar(request["cutoff_s"], "cutoff_s")
    rows = []
    previous_time = None
    previous_id = None
    previous_covariance = None
    seen = set()
    missing_intervals = []
    reset_intervals = []
    deferred = []
    for item in arcs:
        if not isinstance(item, Mapping):
            raise ValueError("joint_arcs arc rows must be mappings")
        try:
            item_id = item["id"]
            item_objects = item["objects"]
            available = _scalar(item["available_s"], "available_s")
            time_s = _scalar(item["time_s"], "time_s")
        except (KeyError, ValueError) as exc:
            raise ValueError("joint_arcs arc rows need id, objects, time_s and available_s") from exc
        if not isinstance(item_id, str) or not item_id.strip() or item_id in seen:
            raise ValueError("joint_arcs each arc needs an immutable unique ID")
        seen.add(item_id)
        if item_objects != ids:
            raise ValueError("joint_arcs object order must match the declared chief/deputy order")
        if available < time_s:
            raise ValueError("joint_arcs delivery cannot precede its observation")
        if available > cutoff:
            deferred.append(dict(id=item_id, time_s=time_s, available_s=available))
            continue
        if previous_time is not None and time_s <= previous_time:
            raise ValueError("joint_arcs accepted arc times must be strictly increasing")
        sources, source_roles, nuisance = _source_metadata(item)
        boundary = item.get("boundary")
        if not isinstance(boundary, Mapping):
            raise ValueError("joint_arcs each arc needs a boundary mapping")
        kind = boundary.get("kind")
        _validate_boundary(boundary, kind=kind, objects=ids, previous_id=previous_id)
        try:
            chief = array(item["chief"], (6,))
            deputy = array(item["deputy"], (6,))
        except (KeyError, ValueError) as exc:
            raise ValueError("joint_arcs accepted arcs need finite chief and deputy PV states") from exc
        covariance_before = previous_covariance
        if kind in {"initial", "gap", "reset"}:
            try:
                post_covariance = covariance(item["joint_covariance"], 12)
            except (KeyError, ValueError) as exc:
                raise ValueError("joint_arcs initial, gap and reset arcs need a joint covariance") from exc
            if kind in {"gap", "reset"}:
                if kind == "gap":
                    missing_intervals.append(dict(start_s=previous_time, end_s=time_s, kind="missing_data"))
                else:
                    reset_intervals.append(dict(start_s=previous_time, end_s=time_s, kind="parameter_reset"))
        else:
            if "joint_covariance" in item:
                raise ValueError("joint_arcs transition rows derive covariance from their predecessor")
            try:
                post_covariance = transport_boundary(
                    previous_covariance,
                    boundary["transition"],
                    boundary["noise"],
                    cross=boundary.get("cross"),
                )
            except (KeyError, ValueError) as exc:
                raise ValueError("joint_arcs transition boundary has invalid covariance terms") from exc
        if covariance_before is not None and "pre_joint_covariance" in boundary:
            supplied_pre = covariance(boundary["pre_joint_covariance"], 12)
            if not np.allclose(supplied_pre, covariance_before, rtol=1e-9, atol=1e-12):
                raise ValueError("joint_arcs pre_joint_covariance does not match the predecessor")
        projection = project_relative_state(chief, deputy, post_covariance, frame=output_frame)
        try:
            source_hash = canonical_digest(item)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("joint_arcs arc rows must contain JSON values") from exc
        row = dict(
            id=item_id,
            objects=list(ids),
            roles=dict(roles),
            time_s=time_s,
            available_s=available,
            source_sha256=source_hash,
            sources=list(sources),
            source_roles=source_roles,
            nuisance=nuisance,
            boundary=kind,
            boundary_details=_boundary_details(boundary, kind),
            pre_joint_covariance=None if covariance_before is None else covariance_before.tolist(),
            joint_covariance=post_covariance.tolist(),
            relative=projection,
        )
        pre_projection = _project_pre_state(item, boundary, covariance_before, frame=output_frame)
        if pre_projection is not None:
            row["pre_relative"] = pre_projection
        rows.append(row)
        previous_time = time_s
        previous_id = item_id
        previous_covariance = post_covariance
    # ``unsupported_intervals`` was present in the first draft of this owner.
    # Keep it as a compatibility alias while the typed fields distinguish a
    # missing delivery from a declared parameter reset.
    discontinuities = missing_intervals + reset_intervals
    return dict(
        schema="oel.joint_arc_projection.v1",
        objects=list(ids),
        roles=roles,
        epoch_utc=request["epoch_utc"],
        frame=request["frame"],
        output_frame=output_frame,
        cutoff_s=cutoff,
        status="complete" if rows else "no_data",
        rows=rows,
        missing_intervals=missing_intervals,
        reset_intervals=reset_intervals,
        unsupported_intervals=discontinuities,
        deferred_arcs=deferred,
        assumptions=(
            "Supplied post-event states and joint transitions. Source, clock and station "
            "metadata are preserved but not estimated. No interpolation, OD or maneuver attribution."
        ),
    )
