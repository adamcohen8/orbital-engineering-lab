"""Fixed-epoch WGS-72 OGP sensitivities and local TEME uncertainty products."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from sim.dynamics.orbit.tle import TLEElements

AXES = (
    "mean_motion_rev_day",
    "eccentricity",
    "inclination_deg",
    "raan_deg",
    "argp_deg",
    "mean_anomaly_deg",
    "bstar_per_earth_radius",
)
FIELDS = ("mean_motion_rev_per_day", *AXES[1:6], "bstar")
UNITS = ("rev/day", "1", "deg", "deg", "deg", "deg", "1/earth_radius")
SCALES = (1.0, 0.01, 1.0, 1.0, 1.0, 1.0, 0.0001)
OUTPUTS = ("x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s")
OUTPUT_SCALES = (1.0, 1.0, 1.0, 0.001, 0.001, 0.001)
SCHEMA = "oel.ogp.sensitivity.v1"
BASIS = "ogp.wgs72.improved.kozai.v1"


def _array(value, shape, name):
    raw = np.asarray(value)
    if raw.shape != shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
        raise ValueError(f"{name} must be finite numeric data of shape {shape}")
    return raw.astype(float)


def _vector(value, n, name):
    return None if value is None else _array(value, (n,), name).tolist()


def _covariance(matrix):
    """Test PSD in correlation coordinates so small physical axes stay visible."""
    p = _array(matrix, (7, 7), "mean-element covariance")
    diag = p.diagonal()
    if (diag < 0).any() or np.any(p[diag == 0]) or np.any(p[:, diag == 0]):
        raise ValueError("Covariance must be positive semidefinite")
    std = np.sqrt(np.where(diag > 0, diag, 1.0))
    with np.errstate(over="ignore"):
        corr = p / std[:, None] / std
    if not np.isfinite(corr).all() or not np.allclose(corr, corr.T, atol=1e-12, rtol=1e-12):
        raise ValueError("Covariance must be finite and symmetric")
    if np.abs(corr).max() > 1 + 1e-12:
        raise ValueError("Covariance must be positive semidefinite")
    eig, u = np.linalg.eigh((corr + corr.T) / 2)
    if eig[0] < -1e-12:
        raise ValueError("Covariance must be positive semidefinite")
    # Factor in correlation coordinates so a small variance in one unit
    # cannot be lost to a much larger variance in a different unit.
    # The unit divisor on a fixed axis only protects the normalization.
    # Restore its zero scale so roundoff in null eigenvectors cannot
    # introduce uncertainty in that element.
    factor = np.sqrt(diag)[:, None] * u * np.sqrt(np.maximum(eig, 0))
    return p / 2 + p.T / 2, factor, int(np.count_nonzero(eig > 1e-12))


class OGPSensitivities:
    """Reuse one native initialization for an arbitrary sequence of elapsed minutes."""

    def __init__(self, elements: TLEElements):
        from sim.rust_ogp_backend import RustOGPSensitivityContext

        if str(elements.ephemeris_type).strip() not in ("", "0"):
            raise ValueError("Expected ordinary SGP4 mean elements")
        self._elements = elements
        self._native = RustOGPSensitivityContext(elements)

    def _basis(self):
        epoch, *center = self._native.values
        return dict(
            basis=BASIS, frame="TEME", epoch_jd_utc=epoch, center=center, input_axes=list(AXES), input_units=list(UNITS)
        )

    def sample(self, minutes: float, *, columns=None, direction=None, loss_gradient=None, probes=()) -> dict:
        """Return a JSON-ready state, selected J columns, dy/dminute, Jd and/or Jᵀg.

        Column names affect only the returned matrix. Directions always use
        all seven physical axes and gradients use all six TEME output axes.
        """
        names = list(AXES if columns is None else columns)
        if not names or any(k not in AXES for k in names) or len(set(names)) != len(names):
            raise ValueError("Expected distinct named OGP columns")
        direction = _vector(direction, 7, "direction")
        loss_gradient = _vector(loss_gradient, 6, "loss_gradient")
        probes = tuple(probes)
        result = self._native.sample(
            minutes,
            columns=[AXES.index(k) for k in names],
            direction=direction,
            loss_gradient=loss_gradient,
            probes=probes,
        )
        return dict(
            schema=SCHEMA,
            **self._basis(),
            input_scales=list(SCALES),
            output_axes=list(OUTPUTS),
            output_scales=list(OUTPUT_SCALES),
            output_units=["km"] * 3 + ["km/s"] * 3,
            minutes=float(minutes),
            time_coordinate="minutes_since_fixed_utc_epoch",
            seed_basis="physical_unit_vectors",
            columns=names,
            direction=direction,
            loss_gradient=loss_gradient,
            probe_count=len(probes),
            **result,
        )

    def covariance_input(self, matrix, *, source_id: str) -> dict:
        """Label a supplied physical 7×7 covariance at this numeric center. No catalog default."""
        p, _, _ = _covariance(matrix)
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("Supply a covariance source_id")
        return dict(schema="oel.ogp.mean_covariance.v1", **self._basis(), source_id=source_id, matrix=p.tolist())

    def _smooth(self, minutes, probes=()):
        s = self._native.sample(minutes, probes=probes)
        if s["jacobian"] is None:
            raise ValueError(
                f"Unsupported OGP linearization at {minutes} min ({s['reason']}, probe {s['rejected_probe']})"
            )
        return np.array(s["state"]), np.array(s["jacobian"]), s["trace"]

    def transport(self, covariance: dict, minutes: float, other_minutes: float | None = None) -> dict:
        """Joint linear transport from a single shared source, including cross-time terms."""
        from sim.rust_ogp_backend import RustOGPContext, _validate_ogp_minutes

        expected = dict(schema="oel.ogp.mean_covariance.v1", **self._basis())
        if not isinstance(covariance, dict) or set(covariance) != set(expected) | {"source_id", "matrix"}:
            raise ValueError("Expected an explicit mean-element covariance packet")
        if any(covariance[k] != v for k, v in expected.items()):
            raise ValueError("Incompatible covariance schema, frame, center, epoch, basis, axes or units")
        source = covariance["source_id"]
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Supply a covariance source_id")
        _, factor, rank = _covariance(covariance["matrix"])
        scales = np.asarray(SCALES)
        out = np.asarray(OUTPUT_SCALES)
        # Left singular vectors are principal directions of the scaled input covariance.
        u, sigma, _ = np.linalg.svd(factor / scales[:, None])
        offsets = (3 * sigma[:, None] * u.T) * scales
        center = np.array(self._native.values[1:])
        deltas = [sign * d for d in offsets if d.any() for sign in (-1, 1)]
        trials = [replace(self._elements, **dict(zip(FIELDS, center + d))) for d in deltas]
        offsets_min = [minutes] if other_minutes is None else [minutes, other_minutes]
        _validate_ogp_minutes(offsets_min)
        times = [float(t) for t in offsets_min]
        maps, errors = [], []
        ordinary = None
        for t in times:
            state, j, trace = self._smooth(t, trials)
            if ordinary is None:
                ordinary = [RustOGPContext(point) for point in trials]
            projected = (j @ factor) / out[:, None]
            rms = np.linalg.norm(projected)
            # A large along-track spread can hide a nonlinear error in a
            # tightly constrained component of an eccentric deep-space arc.
            marginal = np.linalg.norm(projected, axis=1) if "resonance" in trace else None
            worst = 0.0
            for context, d in zip(ordinary, deltas):
                r, v = context.propagate(t)
                remainder = (np.concatenate((r, v)) - state - j @ d) / out
                error = np.linalg.norm(remainder)
                # Subtraction loses a few ulps even for a negligible spread.
                floor = 256 * np.finfo(float).eps * max(1.0, np.linalg.norm(state / out))
                if not np.isfinite(error) or error > 0.1 * rms + floor or (
                    marginal is not None and np.any(np.abs(remainder) > 0.1 * marginal + floor)
                ):
                    raise ValueError(f"Nonlinear covariance probes at {t} min exceed the local error budget")
                worst = max(worst, float(error))
            errors.append(dict(max_scaled_error=float(worst), scaled_rms=float(rms)))
            maps.append(j)
        # Factor once to preserve all shared-source terms and numerical PSD.
        joint = np.vstack(maps) @ factor
        matrix = joint @ joint.T
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite transported covariance")
        return dict(
            schema="oel.ogp.teme_covariance.v1",
            frame="TEME",
            source_id=source,
            epoch_jd_utc=expected["epoch_jd_utc"],
            minutes=times,
            axes=list(OUTPUTS),
            input_rank=rank,
            rank=int(np.linalg.matrix_rank(matrix / np.tile(out, len(times))[:, None] / np.tile(out, len(times)))),
            joint=matrix.tolist(),
            cross=matrix[:6, 6:].tolist() if len(times) == 2 else None,
            status="local_linearization",
            probe_sigma=3,
            probes=errors,
            calibrated=False,
        )

    def state_transition(self, reference_min: float, minutes: float) -> dict:
        """Solve Φ J₆(reference) = J₆(t) at fixed B* in scaled TEME coordinates."""
        out = np.array(OUTPUT_SCALES)

        def scaled_map(t):
            _, j, _ = self._smooth(t)
            return j[:, :6] * SCALES[:6] / out[:, None]

        start = scaled_map(reference_min)
        condition = float(np.linalg.cond(start))
        if not np.isfinite(condition) or condition > 1e8 or np.linalg.matrix_rank(start) < 6:
            raise ValueError("Singular or ill-conditioned six-element reference map")
        end = scaled_map(minutes)
        phi = np.linalg.solve(start.T, end.T).T * out[:, None] / out
        if not np.isfinite(phi).all():
            raise ValueError("Non-finite state transition")
        return dict(
            schema="oel.ogp.teme_stm.v1",
            frame="TEME",
            axes=list(OUTPUTS),
            reference_min=float(reference_min),
            minutes=float(minutes),
            epoch_jd_utc=self._native.values[0],
            fixed_bstar=self._native.values[-1],
            reference_condition=condition,
            matrix=phi.tolist(),
        )


def ogp_sensitivity_teme(elements: TLEElements, tsince_min: float, **products) -> dict:
    """Single-sample convenience API. Use OGPSensitivities to reuse initialization."""
    return OGPSensitivities(elements).sample(tsince_min, **products)
