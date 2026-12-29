from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sim.estimation.covariance import validate_covariance


def _safe_symmetric(matrix: np.ndarray) -> np.ndarray:
    """Average a finite square matrix without overflowing or halving equal subnormals."""
    with np.errstate(over="ignore", under="ignore"):
        total = matrix + matrix.T
        if np.isfinite(total).all():
            return total * 0.5
        return np.where(np.isfinite(total), total * 0.5, matrix * 0.5 + matrix.T * 0.5)


def validate_covariance_block(
    covariance: Sequence[Sequence[float]] | np.ndarray,
    *,
    dimension: int,
    field_name: str = "covariance",
    require_positive_definite: bool = True,
) -> np.ndarray:
    cov = np.asarray(covariance, dtype=float)
    expected = (int(dimension), int(dimension))
    if cov.shape != expected:
        raise ValueError(f"{field_name} must have shape {expected}.")
    if not np.all(np.isfinite(cov)):
        raise ValueError(f"{field_name} must be finite.")
    exactly_symmetric = np.array_equal(cov, cov.T)
    if not exactly_symmetric and not np.allclose(cov, cov.T, rtol=1.0e-10, atol=1.0e-14):
        raise ValueError(f"{field_name} must be symmetric.")
    # A native-unit absolute tolerance can hide an entire correlation or a
    # negative variance in a small angular or velocity block.
    if not require_positive_definite or not exactly_symmetric:
        validate_covariance(cov, int(dimension), name=field_name)
    symmetric = cov.copy() if exactly_symmetric else _safe_symmetric(cov)
    if require_positive_definite:
        diagonal = np.diag(symmetric)
        if np.any(diagonal <= 0.0):
            raise ValueError(f"{field_name} must be positive definite for whitening.")
        scales = np.sqrt(diagonal)
        with np.errstate(over="ignore", under="ignore"):
            normalized = symmetric / np.outer(scales, scales)
        # Finite entries can imply an overflowing correlation. Keep infinities
        # out of LAPACK and require an explicitly positive spectrum.
        if not np.isfinite(normalized).all() or not np.all(np.linalg.eigvalsh(normalized) > 0.0):
            raise ValueError(f"{field_name} must be positive definite for whitening.")
    return symmetric


def whiten_residual_block(
    residual: Sequence[float] | np.ndarray,
    covariance: Sequence[Sequence[float]] | np.ndarray,
    *,
    field_name: str = "covariance",
) -> np.ndarray:
    vector = np.asarray(residual, dtype=float).reshape(-1)
    factor = prepare_covariance_whitener(
        covariance,
        dimension=vector.size,
        field_name=field_name,
    )
    return whiten_residual_with_factor(vector, factor, field_name=field_name)


def prepare_covariance_whitener(
    covariance: Sequence[Sequence[float]] | np.ndarray,
    *,
    dimension: int,
    field_name: str = "covariance",
) -> np.ndarray:
    """Validate and factor an immutable covariance block once.

    Optimizer residual functions may call :func:`whiten_residual_with_factor`
    repeatedly with the returned factor.  Validation remains at the ingestion
    boundary instead of being silently bypassed inside the hot loop.
    """

    cov = validate_covariance_block(
        covariance,
        dimension=dimension,
        field_name=field_name,
        require_positive_definite=True,
    )
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{field_name} could not be factored for whitening.") from exc


def whiten_residual_with_factor(
    residual: Sequence[float] | np.ndarray,
    factor: Sequence[Sequence[float]] | np.ndarray,
    *,
    field_name: str = "covariance",
) -> np.ndarray:
    """Whiten one residual with a previously validated Cholesky factor."""

    vector = np.asarray(residual, dtype=float).reshape(-1)
    if not np.all(np.isfinite(vector)):
        raise ValueError("residual block must be finite.")
    matrix = np.asarray(factor, dtype=float)
    if matrix.shape != (vector.size, vector.size):
        raise ValueError(f"{field_name} factor must have shape {(vector.size, vector.size)}.")
    from scipy.linalg import solve_triangular

    result = solve_triangular(matrix, vector, lower=True, check_finite=True)
    if not np.isfinite(result).all():
        raise ValueError("whitened residuals must contain only finite values")
    return result


def covariance_from_sigmas(sigmas: Sequence[float] | np.ndarray) -> np.ndarray:
    values = np.asarray(sigmas, dtype=float).reshape(-1)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("sigma values must be finite and positive.")
    with np.errstate(over="ignore", under="ignore"):
        variances = values * values
    if not np.all(np.isfinite(variances)) or np.any(variances <= 0.0):
        raise ValueError("sigma values must yield finite and positive variances.")
    return np.diag(variances)


def observation_covariance(
    observation: Mapping[str, Any],
    *,
    sigmas: Sequence[float] | np.ndarray,
    dimension: int,
) -> tuple[np.ndarray, str]:
    uncertainty = dict(observation.get("uncertainty", {}) or {})
    matrix = uncertainty.get("matrix")
    if uncertainty.get("representation") == "covariance" and matrix is not None:
        matrix_array = np.asarray(matrix, dtype=float)
        # Dynamics OD explicitly falls back to a position-only fit when a
        # packet mixes position and PV rows.  A PV row's 6x6 covariance still
        # carries the valid marginal position covariance in its leading block;
        # use that block for the 3D residual instead of rejecting the packet
        # after ingestion has accepted the documented fallback.
        if int(dimension) == 3 and matrix_array.shape == (6, 6):
            matrix = matrix_array[:3, :3]
        cov = validate_covariance_block(
            matrix,
            dimension=dimension,
            field_name="observation uncertainty covariance",
            require_positive_definite=True,
        )
        return cov, str(uncertainty.get("source", "provided_covariance"))
    return covariance_from_sigmas(sigmas), "diagonal_sigmas"


def robust_weights(
    residual: Sequence[float] | np.ndarray,
    *,
    loss: str,
    f_scale: float,
) -> np.ndarray:
    values = np.asarray(residual, dtype=float).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("residual values must be finite.")
    scale = float(f_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("robust f_scale must be finite and positive.")
    key = str(loss or "linear").strip().lower()
    supported = {"linear", "soft_l1", "huber", "cauchy", "arctan"}
    if key not in supported:
        raise ValueError(f"robust loss must be one of {sorted(supported)}.")
    z = np.abs(values) / scale
    if key == "linear":
        return np.ones_like(values)
    if key == "soft_l1":
        return 1.0 / np.sqrt(1.0 + z * z)
    if key == "huber":
        return np.where(z <= 1.0, 1.0, 1.0 / np.maximum(z, 1.0e-15))
    if key == "cauchy":
        return 1.0 / (1.0 + z * z)
    return 1.0 / (1.0 + z**4)


def _tracking_noise(row):
    kind = row["kind"]
    if kind == "ground":
        return row["uncertainty"]["matrix"]
    if kind == "optical":
        return row["angular_covariance_deg2"]
    if kind in ("radio", "slr"):
        sigma = row["sigma" if kind == "radio" else "sigma_range_km"]
        if sigma <= 0:
            raise ValueError("Expected positive measurement sigma")
        return [[sigma**2]]
    if kind not in ("gnss", "pv"):
        raise ValueError("unsupported tracking observable")
    return row["covariance"]


def _plain_tracking_inputs(*inputs):
    """Rule selectors must stay fixed through row access and covariance coercion."""
    pending = list(inputs)
    seen = set()
    while pending:
        value = pending.pop()
        kind = type(value)
        if value is None or kind is str or kind is float or kind is int or kind is bool:
            continue
        if kind is not dict and kind is not list and kind is not tuple:
            return False
        if id(value) in seen:
            continue
        seen.add(id(value))
        if kind is dict:
            if any(type(key) is not str for key in value):
                return False
            pending.extend(value.values())
        else:
            pending.extend(value)
    return True


def prepare_tracking_groups(groups, editing, fit_stop):
    """Subset joint blocks by principal indices and scale both covariance axes."""
    from scipy.linalg import block_diag

    from sim.estimation.ground_systematics import elevation_weighted_covariance, tracking_elevation_policy
    from sim.estimation.measurement_evidence import components
    from sim.estimation.partitioning import _index_tracking_rules, tracking_decision, tracking_rules

    if not isinstance(editing, dict) or set(editing) - {"rules", "elevation", "withhold_station"}:
        raise ValueError("Unknown tracking editing policy")
    if "withhold_station" in editing and (
        not isinstance(editing["withhold_station"], str) or not editing["withhold_station"]
    ):
        raise ValueError("Expected station to withhold")
    rules = tracking_rules(editing.get("rules", []))
    model = tracking_elevation_policy(editing["elevation"]) if "elevation" in editing else {}
    if (len(rules) >= 16 and np.geterrcall() is None
            and _plain_tracking_inputs(groups, editing, fit_stop, rules, model)):
        rules = _index_tracking_rules(rules)
    selected, side, ledger = [], [], {}
    for group in groups:
        rows = group["epoch_rows"]
        blocks = [
            validate_covariance_block(
                _tracking_noise(r), dimension=len(components(r)[0]), field_name="measurement covariance"
            )
            for r in rows
        ]
        size = sum(map(len, blocks))
        if "epoch_covariance" in group:
            joint = validate_covariance_block(group["epoch_covariance"], dimension=size, field_name="epoch covariance")
        elif group["independent_measurements"]:
            joint = block_diag(*blocks)
        else:
            raise ValueError("simultaneous rows require cross covariance or explicit independence")
        scales = np.ones(size)
        take, forecast = [], []
        start = 0
        for row, block in zip(rows, blocks, strict=True):
            d = tracking_decision(row, rules, fit_stop)
            if (
                "withhold_station" in editing
                and d["station_id"] == editing["withhold_station"]
                and d["prefit"] in ("keep", "downweight")
            ):
                d.update(prefit="predict_only", override="station ablation")
            ledger[row["measurement_id"]] = d
            stop = start + len(block)
            sl = slice(start, stop)
            if "original_sigma_range_km" in row:
                d.update(source_sigma=[row["original_sigma_range_km"]], session_noise=row["session_noise"])
            if row["kind"] == "ground":
                adjusted, d["geometry"] = elevation_weighted_covariance(np.eye(len(block)), row=row, model=model)
                scales[sl] = np.sqrt(np.diag(adjusted))
                d["elevation_deg"] = row["values"].get("elevation_deg")
            scales[sl] /= np.sqrt(d["weight"])
            sigma = np.sqrt(np.diag(joint)[sl])
            d.update(
                components=components(row)[0],
                units=components(row)[1],
                original_sigma=sigma.tolist(),
                effective_sigma=(sigma * scales[sl]).tolist(),
            )
            used = d["prefit"] in ("keep", "downweight")
            d["resulting_weight"] = (
                scales[sl] ** -2 if used and d["partition"] == "fit" else np.zeros(len(block))
            ).tolist()
            if used or d["prefit"] == "predict_only":
                (take if used else forecast).append((row, range(start, stop)))
            start = stop
        for subset, target in ((take, selected), (forecast, side)):
            if subset:
                idx = [i for _, indices in subset for i in indices]
                cov = joint[np.ix_(idx, idx)] * np.outer(scales[idx], scales[idx])
                target.append(dict(group, epoch_rows=[row for row, _ in subset], epoch_covariance=cov.tolist()))
    return selected, side, ledger
