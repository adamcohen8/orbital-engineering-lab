"""Compare bounded ensembles using the same draws across objects and epochs."""

from __future__ import annotations

import numpy as np

from .uncertainty_propagation import UncertaintyLedger, build_uncertainty_packet


def compare_draws(
    *,
    ledger: UncertaintyLedger,
    sampled,
    analytic=(),
    draws,
    order,
    units,
    limits,
    weights=None,
    weight_basis=None,
    numerical_bounds=None,
):
    """Evaluate per-coordinate upper limits and their union on complete joint draws.

    Each draw is one independent history from a declared law or a single
    deterministic sensitivity case. Preserve paired outcomes across forecasts.
    Do not assign a probability to an unweighted grid or a numerical error bound.
    """
    if not isinstance(ledger, UncertaintyLedger):
        raise ValueError("Declare an uncertainty ledger")
    roles = ledger.assert_single_use({"sampled": sampled, "analytic": analytic})
    if not roles["sampled"] or set(ledger.source_ids) != set(roles["sampled"] + roles["analytic"]):
        raise ValueError("Declare every source treatment exactly once")
    if (
        not isinstance(draws, dict)
        or not 2 <= len(draws) <= 100000
        or any(not isinstance(key, str) or not key.strip() for key in draws)
    ):
        raise ValueError("Provide 2 to 100000 named joint draws")
    if (
        not isinstance(order, list)
        or not isinstance(units, list)
        or len(order) != len(units)
        or not 1 <= len(order) <= 512
        or any(not isinstance(k, str) or not k.strip() for k in order + units)
        or len(set(order)) != len(order)
    ):
        raise ValueError("Provide distinct output coordinates and matching units")
    ids = sorted(draws)
    n = len(order)
    values = np.asarray([draws[k] for k in ids], dtype=float)
    limits = np.asarray(limits, dtype=float)
    bounds = np.zeros(n) if numerical_bounds is None else np.asarray(numerical_bounds, dtype=float)
    if (
        values.shape != (len(ids), n)
        or limits.shape != (n,)
        or bounds.shape != (n,)
        or not all(np.isfinite(x).all() for x in (values, limits, bounds))
        or np.any(bounds < 0)
    ):
        raise ValueError("Expected finite complete draws, limits and nonnegative numerical bounds")
    output = dict(
        draw_ids=ids,
        order=order,
        units=units,
        limits=limits.tolist(),
        numerical_bounds=bounds.tolist(),
        source_roles={k: list(v) for k, v in roles.items()},
        draws=values.tolist(),
        minimum=values.min(axis=0).tolist(),
        maximum=values.max(axis=0).tolist(),
        qualification="unqualified",
        probability=None,
    )
    if weights is not None:
        if (
            not isinstance(weights, dict)
            or weights.keys() != draws.keys()
            or not isinstance(weight_basis, str)
            or not weight_basis.strip()
            or roles["analytic"]
            or any(ledger.source(k).treatment in {"alternative", "numerical"} for k in sampled)
        ):
            raise ValueError("Probability requires complete justified weights and all stochastic inputs in the draws")
        w = np.asarray([weights[key] for key in ids], dtype=float)
        if w.shape != (len(ids),) or np.any(w < 0) or not np.isclose(w.sum(), 1.0, rtol=0, atol=1e-12):
            raise ValueError("Weights must be nonnegative and sum to one")
        mean = w @ values
        centered = values - mean
        output.update(
            weights=w.tolist(),
            weight_basis=weight_basis,
            mean=mean.tolist(),
            joint_covariance=((centered.T * w) @ centered).tolist(),
            probability=dict(
                event="any coordinate strictly exceeds its upper limit",
                lower=float(w @ np.any(values - bounds > limits, axis=1)),
                upper=float(w @ np.any(values + bounds > limits, axis=1)),
            ),
        )
    return build_uncertainty_packet(ledger=ledger, metadata=output)
