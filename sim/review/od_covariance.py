"""Recompute uncertainty against realized OD errors without refitting any arc."""

from __future__ import annotations

import numpy as np

from sim.estimation.covariance_coverage import CoverageProtocol, assess_coverage


def compare_state_uncertainty(errors, covariances, *, protocol, unit_ids, evidence_class, **reference):
    """Compare Cartesian [km, km/s] differences with their expected scatter.

    A vector RMS is compared to sqrt(mean(trace(P))) over independent units.
    The denominator includes reference uncertainty and dependence whenever
    supplied. The ratio includes any systematic bias, reported separately.
    """
    report = assess_coverage(
        errors, covariances, protocol=protocol, unit_ids=unit_ids, evidence_class=evidence_class, **reference
    )
    if "mean_nees" not in report:
        return report
    delta = np.asarray(errors, dtype=float)
    if delta.shape != (len(unit_ids), 6):
        raise ValueError("state comparison requires six Cartesian components per unit")
    effective = np.asarray(covariances, dtype=float)
    if reference.get("reference_covariances") is not None:
        effective = effective + np.asarray(reference["reference_covariances"])
    if reference.get("cross_covariances") is not None:
        cross = np.asarray(reference["cross_covariances"])
        effective = effective - cross - cross.swapaxes(-1, -2)
    for name, selected, unit in (("position", slice(0, 3), "m"), ("velocity", slice(3, 6), "m/s")):
        observed = 1000 * delta[:, selected]
        rms = np.sqrt(np.mean(np.sum(observed**2, axis=1)))
        expected = 1000 * np.sqrt(np.mean(np.trace(effective[:, selected, selected], axis1=1, axis2=2)))
        report[name] = dict(
            unit=unit,
            realized_rms=float(rms),
            predicted_rms=float(expected),
            realized_to_predicted=float(rms / expected),
            bias=observed.mean(axis=0).tolist(),
        )
    return report


def review_covariance_trials(path):
    """Score each arc epoch and forecast independently under one error budget."""
    from sim.estimation.od_covariance_trials import STATE_COMPONENTS, STATE_UNITS, read_trial_packet

    data = read_trial_packet(path)
    declaration = data["protocol"]
    times = np.asarray(declaration["arc_times_s"], dtype=float)
    offsets = np.asarray(declaration["forecast_horizons_s"], dtype=float)
    if (
        not np.all(np.isfinite(times))
        or not np.all(np.isfinite(offsets))
        or np.any(np.diff(times) <= 0)
        or np.any(np.diff(offsets) <= 0)
        or times[-1] != declaration["issue_time_s"]
        or np.any(offsets <= 0)
        or not np.array_equal(times[-1] + offsets, declaration["forecast_epochs_s"])
    ):
        raise ValueError("trial epochs and durations are inconsistent")
    # Six coordinates and a probability-matched ellipsoid,
    # at each of three levels, plus one mean NEES test. Budget for dependence across all tests.
    family = 22 * len(data["regimes"]) * (2 * len(times) + len(offsets))
    groups = []
    for block in data["regimes"]:
        scope = block["regime"]
        for key in ("issue_time_s", "arc_times_s", "forecast_horizons_s", "forecast_epochs_s"):
            if block[key] != declaration[key]:
                raise ValueError("trial epochs disagree with protocol")
        if block.get("state_components") != STATE_COMPONENTS:
            raise ValueError("trial state components must be x, y, z, vx, vy, vz")
        if block.get("state_units") != STATE_UNITS:
            raise ValueError("trial state units must be km and km/s")
        # The smoother preserves the last filtered row exactly. Both forecasts
        # use that same row and propagator, so scoring just one requires agreement.
        for field in ("errors", "covariances"):
            terminal = [arc[-1] for arc in block[f"filtered_arc_{field}"]]
            if terminal != [arc[-1] for arc in block[f"smoothed_arc_{field}"]]:
                raise ValueError(f"trial terminal filter and smoother {field} disagree")
            if block[f"filtered_forecast_{field}"] != block[f"smoothed_forecast_{field}"]:
                raise ValueError(f"trial forecast filter and smoother {field} disagree")
        for phase, epochs in (("filtered_arc", times), ("smoothed_arc", times), ("filtered_forecast", offsets)):
            errors = np.asarray(block[phase + "_errors"])
            cov = np.asarray(block[phase + "_covariances"])
            if errors.shape[1] != len(epochs) or cov.shape[1] != len(epochs):
                raise ValueError("trial arrays must cover all declared epochs")
            for i, epoch in enumerate(epochs):
                protocol = CoverageProtocol(
                    regime=f"{scope['id']}/{phase}/{epoch:.17g}s",
                    dimension=6,
                    alpha_family=declaration["alpha"],
                    family_test_count=family,
                    minimum_independent_members=100,
                    ellipsoid_mode="marginal_probability",
                )
                score = compare_state_uncertainty(
                    errors[:, i],
                    cov[:, i],
                    protocol=protocol,
                    unit_ids=block["member_ids"],
                    evidence_class="known_synthetic_truth",
                )
                groups.append(
                    dict(
                        regime=scope["id"],
                        phase=phase,
                        epoch_s=float(times[-1] + epoch if phase == "filtered_forecast" else epoch),
                        horizon_s=float(epoch) if phase == "filtered_forecast" else None,
                        matched_model=scope["measurement_fault"] == "none"
                        and scope["truth_force_model"] == scope["estimator_force_model"],
                        assessment=score,
                    )
                )
    return dict(
        schema="oel.od_trial_review.v1",
        source_packet_sha256=data["packet_sha256"],
        evidence_class="known_synthetic_truth",
        groups=groups,
        interpretation="Each epoch reuses the same arcs. The terminal smoother and filter have the same information.",
    )
