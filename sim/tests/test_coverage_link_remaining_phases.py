from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from sim.analysis.communications_coverage import (
    CommunicationsCoverageConfig,
    EarthTerminalProfile,
    estimate_communications_coverage_resources,
    evaluate_communications_coverage,
    write_communications_coverage_artifacts,
)
from sim.analysis.coverage_aggregation import (
    ConstellationCoverageConfig,
    evaluate_constellation_coverage,
    write_constellation_coverage_artifacts,
)
from sim.analysis.coverage_queries import CoverageRegionMask, evaluate_coverage_queries
from sim.analysis.coverage_sensitivity import (
    CoverageSensitivityCriteria,
    evaluate_coverage_sensitivity,
    write_coverage_sensitivity_evidence,
)
from sim.analysis.coverage_tasking import (
    CoverageTaskingConfig,
    TaskingConstraints,
    TaskOpportunity,
    optimize_coverage_tasking,
    write_coverage_tasking_artifacts,
)
from sim.analysis.directed_link import (
    BOLTZMANN_J_K,
    SPEED_OF_LIGHT_M_S,
    DirectedLinkConfig,
    LinkEndpointHistory,
    LinkTerminal,
    TerminalPattern,
    _link_windows,
    evaluate_directed_link,
    evaluate_directed_link_sample,
    fixed_wgs84_site_history,
    free_space_link_ledger,
    recompute_directed_link_semantic_sha256,
    spacecraft_endpoint_history,
    write_directed_link_artifacts,
)
from sim.analysis.directed_link_runtime import (
    AuthorizedLinkRuntimeMonitor,
    RuntimeLinkEvaluation,
    RuntimeLinkMonitorConfig,
)
from sim.analysis.event_refinement import availability_intervals, refine_availability_transitions
from sim.analysis.global_coverage import GlobalCoverageConfig, evaluate_global_coverage, summarize_sampled_coverage_mask
from sim.analysis.healpix import healpix_npix, healpix_wgs84_centers
from sim.dynamics.orbit.frames import (
    FrameContext,
    eci_to_ecef_rotation_context,
    transform_state,
)
from sim.utils.geodesy import WGS84_A_KM
from sim.utils.quaternion import dcm_to_quaternion_bn


def _identity_terminal(
    terminal_id: str,
    asset_id: str,
    *,
    parent_frame: str = "body",
    pattern: TerminalPattern | None = None,
    mounting: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> LinkTerminal:
    return LinkTerminal(
        terminal_id=terminal_id,
        asset_id=asset_id,
        parent_frame=parent_frame,
        quat_parent_from_terminal=mounting,
        pattern=pattern or TerminalPattern("constant", 0.0),
    )


def _link_config(
    tx: LinkTerminal,
    rx: LinkTerminal,
    *,
    required_eb_n0_db: float = -100.0,
    min_elevation_rad: float | None = None,
) -> DirectedLinkConfig:
    return DirectedLinkConfig(
        analysis_id="link_fixture",
        link_id="tx_to_rx",
        tx_terminal=tx,
        rx_terminal=rx,
        carrier_frequency_hz=2.2e9,
        tx_power_w=10.0,
        data_rate_bps=1.0e6,
        system_noise_temperature_k=500.0,
        required_eb_n0_db=required_eb_n0_db,
        tx_line_loss_db=1.0,
        rx_line_loss_db=2.0,
        misc_loss_db=3.0,
        min_fixed_site_elevation_rad=min_elevation_rad,
    )


def _spacecraft_history(
    asset_id: str,
    positions: np.ndarray,
    *,
    attitudes: np.ndarray | None = None,
) -> object:
    times = np.array([0.0, 10.0, 20.0])
    return spacecraft_endpoint_history(
        asset_id=asset_id,
        state_provider_id=f"{asset_id}.truth",
        times_s=times,
        positions_eci_km=np.broadcast_to(positions, (times.size, 3)).copy(),
        velocities_eci_km_s=np.zeros((times.size, 3)),
        attitudes_quat_bn=attitudes,
        attitude_source_kind="not_required" if attitudes is None else "achieved",
        attitude_provider_id=None if attitudes is None else f"{asset_id}.attitude",
    )


def _attitude_for_boresight_eci(boresight_eci: np.ndarray) -> np.ndarray:
    body_z = np.asarray(boresight_eci, dtype=float)
    body_z /= np.linalg.norm(body_z)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, body_z))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    body_x = np.cross(reference, body_z)
    body_x /= np.linalg.norm(body_x)
    body_y = np.cross(body_z, body_x)
    return dcm_to_quaternion_bn(np.vstack((body_x, body_y, body_z)))


def _fixed_ecef_spacecraft_evidence(
    times: np.ndarray,
    *,
    position_ecef: np.ndarray,
    boresight_ecef: np.ndarray,
) -> tuple[FrameContext, np.ndarray, np.ndarray]:
    context = FrameContext(jd_utc_start=2451545.0)
    positions = []
    attitudes = []
    for time_s in times:
        rotation = eci_to_ecef_rotation_context(float(time_s), context)
        positions.append(rotation.T @ position_ecef)
        attitudes.append(_attitude_for_boresight_eci(rotation.T @ boresight_ecef))
    return context, np.asarray(positions), np.asarray(attitudes)


def test_free_space_ledger_matches_independent_hand_calculation_and_scaling() -> None:
    ranges = np.array([1000.0, 2000.0])
    ledger = free_space_link_ledger(
        ranges,
        carrier_frequency_hz=2.2e9,
        tx_power_w=10.0,
        tx_gain_dbi=6.0,
        rx_gain_dbi=12.0,
        data_rate_bps=1.0e6,
        system_noise_temperature_k=500.0,
        required_eb_n0_db=9.6,
        tx_line_loss_db=1.0,
        rx_line_loss_db=2.0,
        misc_loss_db=3.0,
    )
    path_loss = 20.0 * math.log10(4.0 * math.pi * 1.0e6 * 2.2e9 / SPEED_OF_LIGHT_M_S)
    tx_power_dbw = 10.0 * math.log10(10.0)
    eirp = tx_power_dbw + 6.0 - 1.0
    received = eirp + 12.0 - path_loss - 2.0 - 3.0
    noise_density = 10.0 * math.log10(BOLTZMANN_J_K * 500.0)
    expected_margin = received - noise_density - 10.0 * math.log10(1.0e6) - 9.6
    assert ledger.margin_db[0] == pytest.approx(expected_margin, abs=1.0e-12)
    assert ledger.free_space_path_loss_db[1] - ledger.free_space_path_loss_db[0] == pytest.approx(
        20.0 * math.log10(2.0),
        abs=1.0e-12,
    )
    zero_margin = free_space_link_ledger(
        np.array([1000.0]),
        carrier_frequency_hz=2.2e9,
        tx_power_w=10.0,
        tx_gain_dbi=6.0,
        rx_gain_dbi=12.0,
        data_rate_bps=1.0e6,
        system_noise_temperature_k=500.0,
        required_eb_n0_db=float(ledger.eb_n0_db[0]),
        tx_line_loss_db=1.0,
        rx_line_loss_db=2.0,
        misc_loss_db=3.0,
    )
    assert zero_margin.margin_db[0] == pytest.approx(0.0, abs=1.0e-12)
    assert bool(zero_margin.margin_pass[0]) is True


def test_free_space_ledger_has_expected_power_loss_temperature_and_rate_monotonicity() -> None:
    common = dict(
        range_km=np.array([1000.0]),
        carrier_frequency_hz=2.2e9,
        tx_power_w=10.0,
        tx_gain_dbi=6.0,
        rx_gain_dbi=12.0,
        data_rate_bps=1.0e6,
        system_noise_temperature_k=500.0,
        required_eb_n0_db=9.6,
    )
    baseline = free_space_link_ledger(**common).margin_db[0]
    assert free_space_link_ledger(**{**common, "tx_power_w": 20.0}).margin_db[0] > baseline
    assert free_space_link_ledger(**{**common, "tx_gain_dbi": 7.0}).margin_db[0] > baseline
    assert free_space_link_ledger(**{**common, "misc_loss_db": 1.0}).margin_db[0] < baseline
    assert free_space_link_ledger(
        **{**common, "system_noise_temperature_k": 1000.0}
    ).margin_db[0] < baseline
    assert free_space_link_ledger(**{**common, "data_rate_bps": 2.0e6}).margin_db[0] < baseline


def test_directed_link_requires_distinct_assets_even_with_different_terminals() -> None:
    tx = _identity_terminal("a.tx", "sat")
    rx = _identity_terminal("a.rx", " sat ")
    with pytest.raises(ValueError, match="different assets"):
        _link_config(tx, rx)

    # Scenario object and station identifiers occupy separate namespaces.
    config = _link_config(tx, replace(rx, parent_frame="enu"))
    assert config.rx_terminal.asset_id == config.tx_terminal.asset_id == "sat"


def test_directed_link_spacecraft_geometry_directional_mounting_and_occultation() -> None:
    identity_attitudes = np.tile([1.0, 0.0, 0.0, 0.0], (3, 1))
    body_from_terminal = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
    )
    mounting = tuple(float(value) for value in dcm_to_quaternion_bn(body_from_terminal))
    tx_terminal = _identity_terminal(
        "tx.directional",
        "tx",
        pattern=TerminalPattern("axisymmetric_hard_cone", 6.0, np.deg2rad(1.0)),
        mounting=mounting,
    )
    rx_terminal = _identity_terminal("rx.constant", "rx")
    tx_history = _spacecraft_history(
        "tx",
        np.array([7000.0, 0.0, 0.0]),
        attitudes=identity_attitudes,
    )
    rx_history = _spacecraft_history("rx", np.array([7000.0, 1000.0, 0.0]))
    clear = evaluate_directed_link(
        _link_config(tx_terminal, rx_terminal),
        tx_history=tx_history,
        rx_history=rx_history,
        frame_context=FrameContext(jd_utc_start=2451545.0),
    )
    np.testing.assert_array_equal(clear.samples.available, True)
    np.testing.assert_allclose(clear.samples.tx_off_axis_rad, 0.0, atol=1.0e-12)

    occulted_rx = _spacecraft_history("rx", np.array([-7000.0, 0.0, 0.0]))
    occulted = evaluate_directed_link(
        _link_config(_identity_terminal("tx.constant", "tx"), rx_terminal),
        tx_history=_spacecraft_history("tx", np.array([7000.0, 0.0, 0.0])),
        rx_history=occulted_rx,
        frame_context=FrameContext(jd_utc_start=2451545.0),
    )
    np.testing.assert_array_equal(occulted.samples.available, False)
    assert set(occulted.samples.primary_reason) == {"earth_occulted"}

    tangent = evaluate_directed_link(
        _link_config(_identity_terminal("tx.constant", "tx"), rx_terminal),
        tx_history=_spacecraft_history("tx", np.array([WGS84_A_KM, -1000.0, 0.0])),
        rx_history=_spacecraft_history("rx", np.array([WGS84_A_KM, 1000.0, 0.0])),
        frame_context=FrameContext(jd_utc_start=2451545.0),
    )
    assert set(tangent.samples.primary_reason) == {"earth_occulted"}

    with pytest.raises(ValueError, match="inside WGS84"):
        evaluate_directed_link(
            _link_config(_identity_terminal("tx.constant", "tx"), rx_terminal),
            tx_history=_spacecraft_history("tx", np.array([0.0, 0.0, 0.0])),
            rx_history=_spacecraft_history("rx", np.array([7000.0, 1000.0, 0.0])),
            frame_context=FrameContext(jd_utc_start=2451545.0),
        )


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_directed_link_occultation_is_independent_of_segment_length(backend: str) -> None:
    config = _link_config(_identity_terminal("tx.constant", "tx"), _identity_terminal("rx.constant", "rx"))
    for x, half_length, clear in ((7000.0, 0.00005, True), (WGS84_A_KM, 40000.0, False)):
        result = evaluate_directed_link(
            replace(config, numeric_backend=backend),
            tx_history=_spacecraft_history("tx", np.array([x, -half_length, 0.0])),
            rx_history=_spacecraft_history("rx", np.array([x, half_length, 0.0])),
            frame_context=FrameContext(jd_utc_start=2451545.0),
        )
        np.testing.assert_array_equal(result.samples.earth_clear, clear)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_directed_link_resolves_small_angle_near_boresight(backend: str) -> None:
    tx = _identity_terminal("tx.cone", "tx", pattern=TerminalPattern("axisymmetric_hard_cone", 0.0, 1e-9))
    config = _link_config(tx, _identity_terminal("rx.constant", "rx"))
    result = evaluate_directed_link(
        replace(config, numeric_backend=backend),
        tx_history=_spacecraft_history(
            "tx", np.array([7000.0, 0.0, 0.0]), attitudes=np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
        ),
        rx_history=_spacecraft_history("rx", np.array([7000.0, 5e-7, 100.0])),
        frame_context=FrameContext(jd_utc_start=2451545.0),
    )
    np.testing.assert_allclose(result.samples.tx_off_axis_rad, 5e-9, atol=1e-12)
    np.testing.assert_array_equal(result.samples.tx_pattern_pass, False)


def test_directed_link_window_sample_boundaries_and_nearest_fallback() -> None:
    times = np.array([0.0, 1.0, 2.0, 3.0 - 1.0e-12, 3.0, 4.0, 5.0])
    available = np.array([True, False, True, True, False, True, True])
    reasons = tuple("available" if ok else "earth_occulted" for ok in available)
    intervals = availability_intervals(times, available, reasons)
    samples = SimpleNamespace(
        time_s=times,
        available=available,
        margin_db=np.array([8.0, 99.0, 3.0, 77.0, 99.0, 4.0, 6.0]),
        range_km=np.array([22.0, 1.0, 15.0, 8.0, 1.0, 14.0, 11.0]),
        fixed_site_elevation_rad=np.array([np.nan, 1.0, 0.3, 0.9, 1.0, np.nan, 0.4]),
    )
    first, middle, final = _link_windows(samples, intervals, 10.0)
    assert first.start_censored and math.isnan(first.maximum_fixed_site_elevation_rad)
    # The epoch exactly at end - epsilon is excluded from an uncensored pass.
    assert middle.mean_margin_db == 3.0
    assert middle.minimum_range_km == 15.0
    assert middle.maximum_fixed_site_elevation_rad == 0.3
    assert final.end_censored and final.maximum_fixed_site_elevation_rad == 0.4
    assert (final.minimum_margin_db, final.mean_margin_db, final.maximum_margin_db) == (4.0, 5.0, 6.0)
    assert final.minimum_range_km == 11.0

    # A refined loss can leave a window with no available samples. Use the earliest nearest
    # sample on ties without mutating the parent availability mask.
    gap = replace(intervals[1], start_s=0.75, end_s=1.25, duration_s=0.5)
    (fallback,) = _link_windows(samples, (gap,), 10.0)
    assert fallback.mean_margin_db == 8.0
    assert fallback.estimated_delivered_data_bits == 5.0
    assert not available[1]
    empty = SimpleNamespace(time_s=times, available=np.zeros_like(available))
    with pytest.raises(RuntimeError, match="no supporting available sample"):
        _link_windows(empty, (gap,), 10.0)


def test_directed_link_scalar_runtime_and_batch_samples_have_exact_parity() -> None:
    context = FrameContext(jd_utc_start=2451545.0)
    config = _link_config(
        _identity_terminal("tx.constant", "tx"),
        _identity_terminal("rx.constant", "rx"),
    )
    batch = evaluate_directed_link(
        config,
        tx_history=_spacecraft_history("tx", np.array([7000.0, 0.0, 0.0])),
        rx_history=_spacecraft_history("rx", np.array([7000.0, 1000.0, 0.0])),
        frame_context=context,
    )
    scalar_tx = spacecraft_endpoint_history(
        asset_id="tx",
        state_provider_id="tx.truth",
        times_s=np.array([0.0]),
        positions_eci_km=np.array([[7000.0, 0.0, 0.0]]),
        velocities_eci_km_s=np.zeros((1, 3)),
        attitudes_quat_bn=None,
        attitude_source_kind="not_required",
        attitude_provider_id=None,
    )
    scalar_rx = spacecraft_endpoint_history(
        asset_id="rx",
        state_provider_id="rx.truth",
        times_s=np.array([0.0]),
        positions_eci_km=np.array([[7000.0, 1000.0, 0.0]]),
        velocities_eci_km_s=np.zeros((1, 3)),
        attitudes_quat_bn=None,
        attitude_source_kind="not_required",
        attitude_provider_id=None,
    )
    scalar = evaluate_directed_link_sample(
        config,
        tx_history=scalar_tx,
        rx_history=scalar_rx,
        frame_context=context,
    )
    for field_name in batch.samples.__dataclass_fields__:
        batch_value = getattr(batch.samples, field_name)
        scalar_value = getattr(scalar.samples, field_name)
        if isinstance(batch_value, tuple):
            assert scalar_value == batch_value[:1]
        else:
            np.testing.assert_array_equal(scalar_value, batch_value[:1])


@pytest.mark.parametrize("available", [["false", "true"], [0, 2]])
def test_directed_link_semantic_hash_rejects_nonbinary_availability(available) -> None:
    with pytest.raises(ValueError, match="boolean or 0/1"):
        recompute_directed_link_semantic_sha256(
            normalized_config={"contract_version": "oel.directed-link-analysis.v0.1"},
            input_evidence_sha256="a" * 64,
            time_s=np.array([0.0, 1.0]),
            range_km=np.array([1.0, 1.0]),
            margin_db=np.array([0.0, 0.0]),
            available=available,
            primary_reason=("available", "available"),
            intervals=(),
            transitions=(),
            refinement_provider_id=None,
        )


def test_directed_link_fixed_site_zenith_elevation_boundary() -> None:
    times = np.array([0.0, 10.0, 20.0])
    context = FrameContext(jd_utc_start=2451545.0)
    site = fixed_wgs84_site_history(
        asset_id="site",
        state_provider_id="site.wgs84",
        times_s=times,
        geodetic_latitude_deg=0.0,
        longitude_deg=0.0,
        ellipsoidal_height_km=0.0,
        frame_context=context,
    )
    spacecraft_ecef = np.array([WGS84_A_KM + 500.0, 0.0, 0.0])
    positions = []
    velocities = []
    attitudes = []
    for time_s in times:
        position, velocity = transform_state(
            spacecraft_ecef,
            np.zeros(3),
            "ecef",
            "eci",
            t_s=float(time_s),
            context=context,
        )
        rotation = eci_to_ecef_rotation_context(float(time_s), context)
        positions.append(position)
        velocities.append(velocity)
        attitudes.append(_attitude_for_boresight_eci(rotation.T @ np.array([-1.0, 0.0, 0.0])))
    spacecraft = spacecraft_endpoint_history(
        asset_id="spacecraft",
        state_provider_id="spacecraft.truth",
        times_s=times,
        positions_eci_km=np.asarray(positions),
        velocities_eci_km_s=np.asarray(velocities),
        attitudes_quat_bn=np.asarray(attitudes),
        attitude_source_kind="achieved",
        attitude_provider_id="spacecraft.attitude",
    )
    result = evaluate_directed_link(
        _link_config(
            _identity_terminal(
                "spacecraft.tx",
                "spacecraft",
                pattern=TerminalPattern("axisymmetric_hard_cone", 6.0, np.deg2rad(5.0)),
            ),
            _identity_terminal("site.rx", "site", parent_frame="enu"),
            min_elevation_rad=0.5 * np.pi,
        ),
        tx_history=spacecraft,
        rx_history=site,
        frame_context=context,
    )
    np.testing.assert_array_equal(result.samples.available, True)
    np.testing.assert_allclose(result.samples.fixed_site_elevation_rad, 0.5 * np.pi, atol=1.0e-10)

    # The same relative samples twelve hours later need a new inertial site history.
    with pytest.raises(ValueError, match="UTC epoch"):
        evaluate_directed_link(
            result.config,
            tx_history=spacecraft,
            rx_history=site,
            frame_context=FrameContext(jd_utc_start=2451545.5),
        )


def test_event_refinement_converges_and_sample_bounded_fallback_is_explicit() -> None:
    times = np.array([0.0, 10.0])
    available = np.array([False, True])
    reasons = ("beyond_max_range", "available")
    sample_bounded = refine_availability_transitions(times, available, reasons)
    assert sample_bounded[0].disposition == "sample_bounded"
    refined = refine_availability_transitions(
        times,
        available,
        reasons,
        evaluator_at_time=lambda time_s: (
            time_s >= 4.0,
            "available" if time_s >= 4.0 else "beyond_max_range",
        ),
        time_tolerance_s=1.0e-4,
        max_iterations=64,
    )
    assert refined[0].disposition == "provider_refined"
    assert refined[0].time_s == pytest.approx(4.0, abs=1.0e-4)
    intervals = availability_intervals(times, available, reasons, transitions=refined)
    assert intervals[0].start_s == pytest.approx(4.0, abs=1.0e-4)
    assert intervals[0].end_censored is True


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_event_refinement_provider_failure_preserves_sample_bounded_evidence(backend: str) -> None:
    def unavailable(_time_s: float) -> tuple[bool, str]:
        raise RuntimeError("provider epoch unavailable")

    transitions = refine_availability_transitions(
        np.array([0.0, 10.0]),
        np.array([False, True]),
        ("beyond_max_range", "available"),
        evaluator_at_time=unavailable,
        time_tolerance_s=0.1,
        max_iterations=16,
        numeric_backend=backend,
    )
    assert transitions[0].disposition == "sample_bounded"
    assert transitions[0].time_s == 10.0
    assert transitions[0].bracket_start_s == 0.0
    assert transitions[0].bracket_end_s == 10.0
    assert transitions[0].iterations == 0


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("pair", [tuple, list])
def test_event_refinement_normalizes_provider_pairs(backend: str, pair) -> None:
    def evaluator(time_s: float):
        available = np.bool_(time_s >= 4.0)
        return pair((available, " available " if available else " blocked "))

    transition, = refine_availability_transitions(
        np.array([0.0, 10.0]),
        np.array([False, True]),
        ("initially_blocked", "finally_available"),
        evaluator_at_time=evaluator,
        time_tolerance_s=0.1,
        max_iterations=16,
        numeric_backend=backend,
    )
    assert transition.disposition == "provider_refined"
    assert transition.bracket_start_s < 4.0 <= transition.bracket_end_s
    assert transition.bracket_end_s - transition.bracket_start_s <= 0.1
    assert (transition.reason_before, transition.reason_after) == ("blocked", "available")


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_event_refinement_rejects_malformed_provider_result_consistently(backend: str) -> None:
    transitions = refine_availability_transitions(
        np.array([0.0, 10.0]),
        np.array([False, True]),
        ("beyond_max_range", "available"),
        evaluator_at_time=lambda _time_s: ("false", "available"),
        time_tolerance_s=0.1,
        max_iterations=16,
        numeric_backend=backend,
    )
    assert transitions[0].disposition == "sample_bounded"
    assert transitions[0].time_s == 10.0
    assert transitions[0].bracket_start_s == 0.0
    assert transitions[0].bracket_end_s == 10.0
    assert transitions[0].iterations == 0


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_coverage_refinement_counts_failed_calls_and_restores_sampled_windows(backend: str) -> None:
    times = np.array([0.0, 10.0])
    cell_ids = np.array([0, healpix_npix(5) - 1])
    cells = healpix_wgs84_centers(5, cell_ids)
    frame = FrameContext(jd_utc_start=2451545.0)
    positions, attitudes = [], []
    for i, t in enumerate(times):
        rotation = eci_to_ecef_rotation_context(t, frame)
        normal = cells.outward_normal_ecef[i]
        positions.append(rotation.T @ (cells.ecef_km[i] + 500.0 * normal))
        attitudes.append(_attitude_for_boresight_eci(rotation.T @ -normal))
    calls = []

    def unavailable(time_s, indices):
        calls.append((int(indices[0]), time_s))
        if time_s != 5.0:
            raise RuntimeError("provider unavailable after first bisection")
        return np.array([True]), ("intermediate",)

    config = GlobalCoverageConfig(
        "coverage", "sat", "state", "achieved", "attitude", "sensor", 5, 0.01,
        (1.0, 0.0, 0.0, 0.0), transition_time_tolerance_s=0.1, transition_max_iterations=2,
        numeric_backend=backend,
    )
    inputs = dict(
        times_s=times, positions_eci_km=np.array(positions), attitudes_quat_bn=np.array(attitudes),
        frame_context=frame, evaluator_at_time=unavailable,
    )
    result = evaluate_global_coverage(config, **inputs)
    assert result.summary["transition_refinement"]["evaluator_call_count"] == len(calls) == 4
    assert [row.transition_kind for row in result.refined_transitions] == ["loss", "acquisition"]
    for row in result.refined_transitions:
        assert (row.bracket_start_s, row.time_s, row.bracket_end_s) == (0.0, 10.0, 10.0)
        assert row.disposition == "sample_bounded" and row.iterations == 0
        assert {row.reason_before, row.reason_after} == {"available", "not_covered"}
    calls.clear()
    with pytest.raises(ValueError, match="evaluation limit"):
        evaluate_global_coverage(replace(config, max_transition_refinement_evaluations=2), **inputs)
    assert len(calls) == 2


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_coverage_refinement_rejects_malformed_provider_mask_consistently(backend: str) -> None:
    times = np.array([0.0, 10.0])
    cell_ids = np.array([0, healpix_npix(5) - 1])
    cells = healpix_wgs84_centers(5, cell_ids)
    frame = FrameContext(jd_utc_start=2451545.0)
    positions, attitudes = [], []
    for index, time_s in enumerate(times):
        rotation = eci_to_ecef_rotation_context(time_s, frame)
        normal = cells.outward_normal_ecef[index]
        positions.append(rotation.T @ (cells.ecef_km[index] + 500.0 * normal))
        attitudes.append(_attitude_for_boresight_eci(rotation.T @ -normal))

    def malformed(_time_s, _indices):
        return np.array(["false"]), ("available",)

    config = GlobalCoverageConfig(
        "coverage", "sat", "state", "achieved", "attitude", "sensor", 5, 0.01,
        (1.0, 0.0, 0.0, 0.0), transition_time_tolerance_s=0.1, transition_max_iterations=2,
        numeric_backend=backend,
    )
    result = evaluate_global_coverage(
        config,
        times_s=times,
        positions_eci_km=np.asarray(positions),
        attitudes_quat_bn=np.asarray(attitudes),
        frame_context=frame,
        evaluator_at_time=malformed,
    )
    assert result.refined_transitions
    assert {row.disposition for row in result.refined_transitions} == {"sample_bounded"}
    assert {row.time_s for row in result.refined_transitions} == {10.0}


@pytest.mark.parametrize("bad", [np.nan, 2.0, -1.0, "false"])
def test_availability_rejects_nonbinary_samples(bad) -> None:
    with pytest.raises(ValueError, match="boolean"):
        availability_intervals(np.array([0.0, 1.0]), np.array([0, bad]), ["blocked", "available"])


def test_refined_intervals_preserve_boundary_reasons_and_reject_mismatched_evidence() -> None:
    times = np.array([0.0, 10.0])
    available = np.array([False, True])
    reasons = ("earth_occulted", "available")
    refined = refine_availability_transitions(
        times,
        available,
        reasons,
        evaluator_at_time=lambda time_s: (
            time_s >= 4.0,
            "available" if time_s >= 4.0 else "tx_outside_pattern",
        ),
        time_tolerance_s=1.0e-4,
        max_iterations=64,
    )
    interval = availability_intervals(times, available, reasons, transitions=refined)[0]
    assert interval.acquisition_reason == "tx_outside_pattern"
    malformed = replace(refined[0], transition_kind="loss")
    with pytest.raises(ValueError, match="kind"):
        availability_intervals(times, available, reasons, transitions=(malformed,))


def test_directed_link_endpoint_history_rejects_unvalidated_frame_evidence() -> None:
    with pytest.raises(ValueError, match="shape"):
        LinkEndpointHistory(
            asset_id="spacecraft",
            state_provider_id="truth",
            endpoint_kind="spacecraft",
            times_s=np.array([0.0]),
            position_eci_km=np.zeros((1, 2)),
            velocity_eci_km_s=np.zeros((1, 3)),
            dcm_parent_from_eci=None,
            attitude_source_kind="not_required",
            attitude_provider_id=None,
        )
    with pytest.raises(ValueError, match="orthonormal"):
        LinkEndpointHistory(
            asset_id="spacecraft",
            state_provider_id="truth",
            endpoint_kind="spacecraft",
            times_s=np.array([0.0]),
            position_eci_km=np.array([[7000.0, 0.0, 0.0]]),
            velocity_eci_km_s=np.zeros((1, 3)),
            dcm_parent_from_eci=np.zeros((1, 3, 3)),
            attitude_source_kind="achieved",
            attitude_provider_id="attitude",
        )


def test_authorized_runtime_monitor_delays_delivery_to_prevent_zero_time_loop() -> None:
    monitor = AuthorizedLinkRuntimeMonitor(
        RuntimeLinkMonitorConfig(
            monitor_id="link_monitor",
            link_id="spacecraft_to_site",
            authorized_consumer_id="mission.downlink_logic",
            link_config_semantic_sha256="b" * 64,
            task_period_s=5.0,
        )
    )
    event = monitor.evaluate_after_state_commit(
        0.0,
        lambda _time_s: RuntimeLinkEvaluation(
            available=True,
            margin_db=3.0,
            primary_reason="available",
            link_config_semantic_sha256="b" * 64,
            evidence_sha256="c" * 64,
        ),
    )
    assert event is not None and event.eligible_delivery_time_s == 5.0
    assert monitor.deliver_due(0.0, consumer_id="mission.downlink_logic") == ()
    with pytest.raises(PermissionError, match="authorized consumer"):
        monitor.deliver_due(5.0, consumer_id="different.consumer")
    delivered = monitor.deliver_due(5.0, consumer_id="mission.downlink_logic")
    assert delivered == (event,)


def test_runtime_monitor_short_period_cannot_deliver_or_run_twice_at_commit() -> None:
    monitor = AuthorizedLinkRuntimeMonitor(RuntimeLinkMonitorConfig("monitor", "link", "logic", "b" * 64, 1e-12))

    def evaluator(_):
        return RuntimeLinkEvaluation(True, 3.0, "available", "b" * 64, "c" * 64)

    event = monitor.evaluate_after_state_commit(0.0, evaluator)
    assert monitor.deliver_due(0.0, consumer_id="logic") == ()
    assert monitor.evaluate_after_state_commit(0.0, evaluator) is None
    assert monitor.deliver_due(1e-12, consumer_id="logic") == (event,)
    invalid = AuthorizedLinkRuntimeMonitor(replace(monitor.config, start_time_s=1.0e12))
    with pytest.raises(ValueError, match="advance"):
        invalid.evaluate_after_state_commit(1.0e12, evaluator)


def test_runtime_monitor_rejects_unbound_or_inconsistent_link_evidence() -> None:
    config = RuntimeLinkMonitorConfig(
        monitor_id="link_monitor",
        link_id="spacecraft_to_site",
        authorized_consumer_id="mission.downlink_logic",
        link_config_semantic_sha256="b" * 64,
        task_period_s=5.0,
    )
    monitor = AuthorizedLinkRuntimeMonitor(config)
    with pytest.raises(ValueError, match="not bound"):
        monitor.evaluate_after_state_commit(
            0.0,
            lambda _time_s: RuntimeLinkEvaluation(
                available=True,
                margin_db=3.0,
                primary_reason="available",
                link_config_semantic_sha256="d" * 64,
                evidence_sha256="c" * 64,
            ),
        )
    with pytest.raises(ValueError, match="inconsistent"):
        RuntimeLinkEvaluation(
            available=False,
            margin_db=3.0,
            primary_reason="available",
            link_config_semantic_sha256="b" * 64,
            evidence_sha256="c" * 64,
        )


def test_runtime_link_margin_agrees_with_primary_reason() -> None:
    boundary = -1.0e-10
    below = np.nextafter(boundary, -np.inf)
    for available, margin, reason in (
        (True, -20.0, "available"),
        (True, below, "available"),
        (False, boundary, "negative_margin"),
        (False, 3.0, "negative_margin"),
    ):
        with pytest.raises(ValueError, match="margin_db"):
            RuntimeLinkEvaluation(available, margin, reason, "b" * 64, "c" * 64)
    assert RuntimeLinkEvaluation(True, boundary, "available", "b" * 64, "c" * 64).available
    assert not RuntimeLinkEvaluation(False, below, "negative_margin", "b" * 64, "c" * 64).available
    assert not RuntimeLinkEvaluation(False, 3.0, "earth_occulted", "b" * 64, "c" * 64).available


def _communications_config(
    *,
    analysis_id: str = "comm_a",
    required_eb_n0_db: float = -100.0,
    chunk_size: int = 777,
) -> CommunicationsCoverageConfig:
    return CommunicationsCoverageConfig(
        analysis_id=analysis_id,
        service_id="global_s_band_downlink",
        source_asset_id="spacecraft",
        state_provider_id="spacecraft.truth",
        attitude_source_kind="achieved",
        attitude_provider_id="spacecraft.attitude",
        source_terminal_id="spacecraft.s_band_tx",
        source_terminal_pattern=TerminalPattern(
            "axisymmetric_hard_cone",
            6.0,
            np.deg2rad(25.0),
        ),
        quat_body_from_terminal=(1.0, 0.0, 0.0, 0.0),
        earth_terminal_profile=EarthTerminalProfile(
            profile_id="notional_s_band_rx",
            provenance="test fixture v1",
            pattern=TerminalPattern("constant", 12.0),
            minimum_elevation_rad=0.0,
        ),
        direction="spacecraft_to_earth",
        order=5,
        carrier_frequency_hz=2.2e9,
        tx_power_w=10.0,
        data_rate_bps=1.0e6,
        system_noise_temperature_k=500.0,
        required_eb_n0_db=required_eb_n0_db,
        chunk_size=chunk_size,
    )


def test_native_communications_tile_respects_memory_budget(monkeypatch) -> None:
    from sim import rust_coverage_backend

    config = replace(_communications_config(chunk_size=8192), numeric_backend="rust")
    estimate = estimate_communications_coverage_resources(config, 1000)
    # Even the native ledger alone exceeds the default budget at 8192 cells.
    assert estimate["chunk_size"] * 1000 * 81 <= estimate["estimated_peak_working_bytes"]
    assert estimate["estimated_peak_working_bytes"] <= config.max_working_memory_bytes

    times = np.arange(4.0)
    context, positions, attitudes = _fixed_ecef_spacecraft_evidence(
        times, position_ecef=np.array([WGS84_A_KM + 500.0, 0.0, 0.0]),
        boresight_ecef=np.array([-1.0, 0.0, 0.0]),
    )
    config = replace(config, max_working_memory_bytes=5 * 1024**2)
    estimate = estimate_communications_coverage_resources(config, len(times))
    assert 0 < estimate["chunk_size"] < config.chunk_size
    seen = []
    original = rust_coverage_backend.try_communications_geometry_tile

    def capture_tile(sources, rotations, centers, normals, **kwargs):
        seen.append(len(centers))
        return original(sources, rotations, centers, normals, **kwargs)

    monkeypatch.setattr(rust_coverage_backend, "try_communications_geometry_tile", capture_tile)
    result = evaluate_communications_coverage(
        config, times_s=times, positions_eci_km=positions,
        attitudes_quat_bn=attitudes, frame_context=context,
    )
    assert max(seen) == estimate["chunk_size"]
    assert sum(seen) == healpix_npix(config.order)
    assert result.resource_estimate == estimate
    assert result.interval_semantic_sha256


def test_global_communications_coverage_requires_rf_closure_and_query_compatibility() -> None:
    times = np.array([0.0, 60.0, 120.0])
    context, positions, attitudes = _fixed_ecef_spacecraft_evidence(
        times,
        position_ecef=np.array([WGS84_A_KM + 500.0, 0.0, 0.0]),
        boresight_ecef=np.array([-1.0, 0.0, 0.0]),
    )
    passing = evaluate_communications_coverage(
        _communications_config(),
        times_s=times,
        positions_eci_km=positions,
        attitudes_quat_bn=attitudes,
        frame_context=context,
    )
    failing = evaluate_communications_coverage(
        _communications_config(analysis_id="comm_fail", required_eb_n0_db=1000.0),
        times_s=times,
        positions_eci_km=positions,
        attitudes_quat_bn=attitudes,
        frame_context=context,
    )
    assert np.all(passing.covered_cell_count > 0)
    np.testing.assert_array_equal(failing.covered_cell_count, 0)
    assert failing.summary["primary_reason_total"]["negative_margin"] > 0
    query = evaluate_coverage_queries(
        passing,
        region_masks=[
            CoverageRegionMask(
                region_id="whole_earth",
                mask_version="v1",
                provenance="all canonical cells",
                cell_indices=tuple(range(healpix_npix(5))),
            )
        ],
    )
    np.testing.assert_array_equal(query.regions[0].covered_cell_count, passing.covered_cell_count)


def test_communications_direct_cosine_mode_is_opt_in_and_provenanced() -> None:
    times = np.array([0.0, 60.0, 120.0])
    context, positions, attitudes = _fixed_ecef_spacecraft_evidence(
        times,
        position_ecef=np.array([WGS84_A_KM + 500.0, 0.0, 0.0]),
        boresight_ecef=np.array([-1.0, 0.0, 0.0]),
    )
    exact = evaluate_communications_coverage(
        _communications_config(analysis_id="comm_exact"),
        times_s=times,
        positions_eci_km=positions,
        attitudes_quat_bn=attitudes,
        frame_context=context,
    )
    optimized = evaluate_communications_coverage(
        _communications_config(analysis_id="comm_cosine"),
        times_s=times,
        positions_eci_km=positions,
        attitudes_quat_bn=attitudes,
        frame_context=context,
        pattern_gate_mode="direct_cosine",
    )
    np.testing.assert_array_equal(optimized.covered_cell_count, exact.covered_cell_count)
    assert "pattern_gate" not in exact.summary
    assert optimized.summary["pattern_gate"] == {
        "mode": "direct_cosine",
        "equivalence": "rounding_level",
        "provenance": "explicit_analysis_call",
    }


def test_constant_communications_terminal_does_not_require_attitude_evidence() -> None:
    times = np.array([0.0, 60.0])
    context, positions, attitudes = _fixed_ecef_spacecraft_evidence(
        times,
        position_ecef=np.array([WGS84_A_KM + 500.0, 0.0, 0.0]),
        boresight_ecef=np.array([-1.0, 0.0, 0.0]),
    )
    constant_pattern = TerminalPattern("constant", 6.0)
    baseline = CommunicationsCoverageConfig(
        **{
            **_communications_config(analysis_id="constant_with_attitude").__dict__,
            "source_terminal_pattern": constant_pattern,
        }
    )
    attitude_free = CommunicationsCoverageConfig(
        **{
            **baseline.__dict__,
            "analysis_id": "constant_without_attitude",
            "attitude_source_kind": "not_required",
            "attitude_provider_id": None,
        }
    )

    with_attitude = evaluate_communications_coverage(
        baseline,
        times_s=times,
        positions_eci_km=positions,
        attitudes_quat_bn=attitudes,
        frame_context=context,
    )
    without_attitude = evaluate_communications_coverage(
        attitude_free,
        times_s=times,
        positions_eci_km=positions,
        attitudes_quat_bn=None,
        frame_context=context,
    )

    np.testing.assert_array_equal(without_attitude.covered_cell_count, with_attitude.covered_cell_count)
    np.testing.assert_allclose(without_attitude.cell_best_margin_db, with_attitude.cell_best_margin_db)
    assert without_attitude.config.attitude_provider_id is None


def test_directional_communications_terminal_rejects_attitude_free_mode() -> None:
    with pytest.raises(ValueError, match="attitude-independent"):
        CommunicationsCoverageConfig(
            **{
                **_communications_config().__dict__,
                "attitude_source_kind": "not_required",
                "attitude_provider_id": None,
            }
        )


def test_earth_to_spacecraft_communications_binds_reverse_rf_roles() -> None:
    times = np.array([0.0, 60.0])
    context, positions, attitudes = _fixed_ecef_spacecraft_evidence(
        times,
        position_ecef=np.array([WGS84_A_KM + 500.0, 0.0, 0.0]),
        boresight_ecef=np.array([-1.0, 0.0, 0.0]),
    )
    reverse = evaluate_communications_coverage(
        CommunicationsCoverageConfig(
            **{
                **_communications_config(analysis_id="uplink").__dict__,
                "direction": "earth_to_spacecraft",
            }
        ),
        times_s=times,
        positions_eci_km=positions,
        attitudes_quat_bn=attitudes,
        frame_context=context,
    )
    assert reverse.summary["direction"] == "earth_to_spacecraft"
    assert reverse.summary["rf_roles"] == {
        "transmitter": "earth_terminal",
        "receiver": "source_terminal",
        "tx_gain_dbi": 12.0,
        "rx_gain_dbi": 6.0,
    }
    assert np.all(reverse.covered_cell_count > 0)


def test_communications_coverage_chunk_and_artifact_semantics_are_deterministic(tmp_path) -> None:
    times = np.array([0.0, 60.0])
    context, positions, attitudes = _fixed_ecef_spacecraft_evidence(
        times,
        position_ecef=np.array([WGS84_A_KM + 500.0, 0.0, 0.0]),
        boresight_ecef=np.array([-1.0, 0.0, 0.0]),
    )
    first = evaluate_communications_coverage(
        _communications_config(chunk_size=257),
        times_s=times,
        positions_eci_km=positions,
        attitudes_quat_bn=attitudes,
        frame_context=context,
    )
    second = evaluate_communications_coverage(
        _communications_config(chunk_size=4096),
        times_s=times,
        positions_eci_km=positions,
        attitudes_quat_bn=attitudes,
        frame_context=context,
    )
    np.testing.assert_array_equal(first.covered_cell_count, second.covered_cell_count)
    assert first.interval_semantic_sha256 == second.interval_semantic_sha256
    # Execution chunking remains manifest provenance but does not redefine scientific identity.
    artifacts = write_communications_coverage_artifacts(first, tmp_path / "communications")
    manifest = json.loads(artifacts.manifest_json.read_text(encoding="utf-8"))
    assert manifest["semantic_sha256"] == first.interval_semantic_sha256


def test_cadence_sensitivity_packet_is_source_bound_and_limit_gated(tmp_path) -> None:
    context, baseline_positions, baseline_attitudes = _fixed_ecef_spacecraft_evidence(
        np.array([0.0, 120.0]),
        position_ecef=np.array([WGS84_A_KM + 500.0, 0.0, 0.0]),
        boresight_ecef=np.array([-1.0, 0.0, 0.0]),
    )
    _, refined_positions, refined_attitudes = _fixed_ecef_spacecraft_evidence(
        np.array([0.0, 60.0, 120.0]),
        position_ecef=np.array([WGS84_A_KM + 500.0, 0.0, 0.0]),
        boresight_ecef=np.array([-1.0, 0.0, 0.0]),
    )
    baseline = evaluate_communications_coverage(
        _communications_config(analysis_id="cadence_baseline"),
        times_s=np.array([0.0, 120.0]),
        positions_eci_km=baseline_positions,
        attitudes_quat_bn=baseline_attitudes,
        frame_context=context,
    )
    refined = evaluate_communications_coverage(
        _communications_config(analysis_id="cadence_refined"),
        times_s=np.array([0.0, 60.0, 120.0]),
        positions_eci_km=refined_positions,
        attitudes_quat_bn=refined_attitudes,
        frame_context=context,
    )
    result = evaluate_coverage_sensitivity(
        comparison_id="cadence_fixture",
        comparison_kind="cadence",
        baseline=baseline,
        refined=refined,
        criteria=CoverageSensitivityCriteria(0.0, 0.0),
    )
    assert result.passed is True
    packet = write_coverage_sensitivity_evidence(result, tmp_path / "cadence.json")
    assert json.loads(packet.read_text(encoding="utf-8"))["semantic_sha256"] == result.semantic_sha256
    assert len(result.matched_assumptions_sha256) == 64

    changed_service = replace(
        refined,
        config=replace(refined.config, required_eb_n0_db=refined.config.required_eb_n0_db + 1.0),
    )
    with pytest.raises(ValueError, match="non-refinement scientific assumptions"):
        evaluate_coverage_sensitivity(
            comparison_id="changed_service",
            comparison_kind="cadence",
            baseline=baseline,
            refined=changed_service,
            criteria=CoverageSensitivityCriteria(1.0, 1.0),
        )

    shifted_times = np.array([0.0, 30.0, 50.0, 120.0])
    _, shifted_positions, shifted_attitudes = _fixed_ecef_spacecraft_evidence(
        shifted_times,
        position_ecef=np.array([WGS84_A_KM + 500.0, 0.0, 0.0]),
        boresight_ecef=np.array([-1.0, 0.0, 0.0]),
    )
    shifted_epochs = evaluate_communications_coverage(
        _communications_config(analysis_id="cadence_shifted"),
        times_s=shifted_times,
        positions_eci_km=shifted_positions,
        attitudes_quat_bn=shifted_attitudes,
        frame_context=context,
    )
    with pytest.raises(ValueError, match="retain every baseline epoch"):
        evaluate_coverage_sensitivity(
            comparison_id="shifted_epochs",
            comparison_kind="cadence",
            baseline=refined,
            refined=shifted_epochs,
            criteria=CoverageSensitivityCriteria(1.0, 1.0),
        )


def _synthetic_coverage(analysis_id: str, mask: np.ndarray, times: np.ndarray | None = None) -> object:
    order = 5
    centers = healpix_wgs84_centers(order)
    if times is None:
        times = np.array([0.0, 10.0, 20.0])
    metrics = summarize_sampled_coverage_mask(mask, times)
    return SimpleNamespace(
        config=SimpleNamespace(analysis_id=analysis_id, order=order),
        times_s=times,
        covered_cell_count=np.count_nonzero(mask, axis=1),
        instantaneous_covered_fraction=np.count_nonzero(mask, axis=1) / mask.shape[1],
        cell_geodetic_latitude_deg=np.rad2deg(centers.geodetic_latitude_rad),
        cell_longitude_deg=np.rad2deg(centers.longitude_rad),
        cell_metrics=metrics,
        summary={
            "status": "complete",
            "domain_disposition": "global_earth",
            "analysis_id": analysis_id,
            "grid_identity": "healpix_nest_wgs84_authalic_v1",
            "order": order,
            "sample_count": times.size,
            "horizon_start_s": float(times[0]),
            "horizon_end_s": float(times[-1]),
        },
        interval_semantic_sha256=("1" if analysis_id == "member_a" else "2") * 64,
    )


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_constellation_and_query_durations_promote_narrow_epochs(backend: str) -> None:
    config = ConstellationCoverageConfig(
        analysis_id="baseline",
        member_analysis_ids=("member_a", "member_b"),
        order=5,
        service_definition_id="synthetic_geometric_coverage_v1",
        numeric_backend=backend,
    )

    def aggregate(name, times):
        mask = np.zeros((times.size, healpix_npix(5)), dtype=bool)
        mask[(times < 75) | (times == 100)] = True
        return evaluate_constellation_coverage(
            replace(config, analysis_id=name),
            [_synthetic_coverage(member, mask, times) for member in config.member_analysis_ids],
        )

    # All epochs fit in int8, but the 200 s horizon and 175 s first step do not.
    # The last acquisition closes a complete gap and contributes no dwell.
    baseline = aggregate("baseline", np.array([-100, 75, 100], dtype=np.int8))
    refined = aggregate("refined", np.array([-100.0, 0.0, 75.0, 100.0]))
    region = CoverageRegionMask(
        region_id="cell", mask_version="v1", provenance="synthetic", cell_indices=(0,)
    )
    query = evaluate_coverage_queries(baseline, region_masks=[region]).regions[0]
    comparison = evaluate_coverage_sensitivity(
        comparison_id="integer_epochs",
        comparison_kind="cadence",
        baseline=baseline,
        refined=refined,
        criteria=CoverageSensitivityCriteria(0.0, 0.0, 0.0),
    )
    assert baseline.summary["sampled_dwell_s"]["mean"] == 175.0
    assert baseline.summary["max_complete_revisit_gap_s"]["mean"] == 25.0
    assert baseline.summary["time_weighted_mean_covered_fraction"] == 0.875
    assert query.summary["horizon_duration_s"] == 200.0
    assert query.summary["time_weighted_mean_covered_fraction"] == 0.875
    assert comparison.passed


@pytest.mark.parametrize("sparse", [False, True])
def test_constellation_mask_recovers_exact_sample_bytes(sparse: bool) -> None:
    from sim.analysis.coverage_aggregation import _dense_mask

    # Multiple blocks, skipped cells, repeated visits, both censored edges,
    # final-only samples and always/never covered cells.
    times = np.arange(51, dtype=float)
    cells = np.arange(healpix_npix(5))
    mask = (times[:, None] + cells) % 9 < 3
    mask[:, ::5] = False
    mask[:, 1] = True
    mask[:, 2] = False
    mask[-1, 2] = True
    if sparse:
        mask[:, 3:] = False
    metrics = summarize_sampled_coverage_mask(mask, times)
    intervals = metrics.intervals
    intervals = replace(
        intervals,
        interval_offset=intervals.interval_offset.astype(np.uint64),
        start_sample_index=intervals.start_sample_index.astype(np.uint32),
        end_sample_index_exclusive=intervals.end_sample_index_exclusive.astype(np.uint64),
    )
    member = SimpleNamespace(
        config=SimpleNamespace(order=5),
        times_s=times,
        cell_metrics=replace(metrics, intervals=intervals),
    )
    actual = _dense_mask(member)
    assert actual.dtype == mask.dtype
    assert actual.shape == mask.shape
    assert actual.tobytes() == mask.tobytes()
    intervals.end_sample_index_exclusive[-1] = times.size + 1
    with pytest.raises(ValueError, match="invalid sparse interval"):
        _dense_mask(member)


@pytest.mark.parametrize("field", ["interval_offset", "start_sample_index", "end_sample_index_exclusive"])
def test_constellation_sparse_masked_index_retains_scalar_error(field: str) -> None:
    from sim.analysis.coverage_aggregation import _dense_mask

    mask = np.zeros((3, healpix_npix(5)), dtype=bool)
    mask[1, :64] = True
    member = _synthetic_coverage("member_a", mask)
    intervals = member.cell_metrics.intervals
    assert 64 <= intervals.interval_count < mask.size // 512
    values = np.ma.array(getattr(intervals, field), copy=True)
    values[1] = np.ma.masked
    member.cell_metrics = replace(member.cell_metrics, intervals=replace(intervals, **{field: values}))
    with pytest.raises(np.ma.MaskError):
        _dense_mask(member)


def test_constellation_sparse_short_visits_reconstruct_half_open_ranges() -> None:
    from sim.analysis.coverage_aggregation import _dense_mask

    times = np.arange(64, dtype=float)
    mask = np.zeros((times.size, healpix_npix(5)), dtype=bool)
    # Separated, variable-length visits, including first and last samples.
    for i, cell in enumerate(range(1, 1500, 7)):
        mask[: 1 + i % 5, cell] = True
        mask[10 + i % 8 : 22, cell] = True
        mask[-1, cell] = True
    metrics = summarize_sampled_coverage_mask(mask, times)
    intervals = metrics.intervals
    assert 64 <= intervals.interval_count < mask.size // 512
    intervals = replace(
        intervals,
        interval_offset=intervals.interval_offset.astype(np.uint64),
        start_sample_index=intervals.start_sample_index.astype(np.uint16),
        end_sample_index_exclusive=intervals.end_sample_index_exclusive.astype(np.uint32),
    )
    member = SimpleNamespace(
        config=SimpleNamespace(order=5), times_s=times, cell_metrics=replace(metrics, intervals=intervals)
    )
    actual = _dense_mask(member)
    assert actual.dtype == mask.dtype and actual.shape == mask.shape
    assert actual.tobytes() == mask.tobytes()
    intervals.end_sample_index_exclusive[10] = intervals.start_sample_index[10]
    with pytest.raises(ValueError, match="invalid sparse interval"):
        _dense_mask(member)


def test_constellation_aggregation_has_exact_union_overlap_and_failed_cells(tmp_path) -> None:
    cells = healpix_npix(5)
    mask_a = np.zeros((3, cells), dtype=bool)
    mask_b = np.zeros((3, cells), dtype=bool)
    mask_a[:, 0] = True
    mask_a[0, 1] = True
    mask_b[:, 0] = True
    mask_b[1:, 2] = True
    member_a = _synthetic_coverage("member_a", mask_a)
    member_b = _synthetic_coverage("member_b", mask_b)
    union = evaluate_constellation_coverage(
        ConstellationCoverageConfig(
            analysis_id="constellation_union",
            member_analysis_ids=("member_b", "member_a"),
            order=5,
            service_definition_id="synthetic_geometric_coverage_v1",
        ),
        [member_b, member_a],
    )
    np.testing.assert_array_equal(union.covered_cell_count, [2, 2, 2])
    assert union.max_multiplicity_per_cell[0] == 2
    assert union.summary["never_service_qualified_cell_count"] == cells - 3
    double = evaluate_constellation_coverage(
        ConstellationCoverageConfig(
            analysis_id="constellation_double",
            member_analysis_ids=("member_a", "member_b"),
            order=5,
            service_definition_id="synthetic_geometric_coverage_v1",
            required_multiplicity=2,
        ),
        [member_a, member_b],
    )
    np.testing.assert_array_equal(double.covered_cell_count, [1, 1, 1])
    artifacts = write_constellation_coverage_artifacts(union, tmp_path / "constellation")
    assert artifacts.manifest_json.is_file()

    communications_member = SimpleNamespace(
        **{
            **vars(member_b),
            "summary": {
                "status": "complete",
                "domain_disposition": "global_earth_communications_service",
                "analysis_id": "member_b",
                "grid_identity": "healpix_nest_wgs84_authalic_v1",
                "order": 5,
                "sample_count": 3,
                "horizon_start_s": 0.0,
                "horizon_end_s": 20.0,
                "service_id": "notional_link",
            },
        }
    )
    with pytest.raises(ValueError, match="one coverage domain disposition"):
        evaluate_constellation_coverage(
            ConstellationCoverageConfig(
                analysis_id="invalid_mixed_service",
                member_analysis_ids=("member_a", "member_b"),
                order=5,
                service_definition_id="invalid_mixed_service",
            ),
            [member_a, communications_member],
        )


def test_constellation_aggregation_checks_absolute_epochs(tmp_path) -> None:
    mask = np.zeros((3, healpix_npix(5)), dtype=bool)
    mask[:, 0] = True
    member_a = _synthetic_coverage("member_a", mask)
    member_b = _synthetic_coverage("member_b", mask)
    epoch = 2461041.5
    member_a.frame_metadata = {"jd_utc_start": epoch}
    member_config = ConstellationCoverageConfig(
        analysis_id="first_constellation",
        member_analysis_ids=("member_a", "member_b"),
        order=5,
        service_definition_id="synthetic_geometric_coverage_v1",
        numeric_backend="python",
    )

    with pytest.raises(ValueError, match="identical analysis epochs"):
        evaluate_constellation_coverage(member_config, [member_a, member_b])
    member_b.frame_metadata = {"jd_utc_start": epoch + 1}
    with pytest.raises(ValueError, match="identical analysis epochs"):
        evaluate_constellation_coverage(member_config, [member_a, member_b])

    member_b.frame_metadata = {"jd_utc_start": epoch}
    first = evaluate_constellation_coverage(member_config, [member_a, member_b])
    assert first.summary["epoch_jd_utc"] == epoch
    artifact = write_constellation_coverage_artifacts(first, tmp_path / "constellation")
    assert json.loads(artifact.summary_json.read_text())["epoch_jd_utc"] == epoch

    member_a.frame_metadata = member_b.frame_metadata = {"jd_utc_start": epoch + 1}
    second = evaluate_constellation_coverage(
        replace(member_config, analysis_id="second_constellation"), [member_a, member_b]
    )
    nested_config = replace(
        member_config,
        analysis_id="nested_constellation",
        member_analysis_ids=("first_constellation", "second_constellation"),
    )
    with pytest.raises(ValueError, match="identical analysis epochs"):
        evaluate_constellation_coverage(nested_config, [first, second])

    member_a.frame_metadata = member_b.frame_metadata = {"jd_utc_start": epoch}
    second = evaluate_constellation_coverage(
        replace(member_config, analysis_id="second_constellation"), [member_a, member_b]
    )
    nested = evaluate_constellation_coverage(nested_config, [first, second])
    assert nested.summary["epoch_jd_utc"] == epoch
    np.testing.assert_array_equal(nested.maximum_multiplicity_by_sample, [2, 2, 2])


def _opportunity(
    opportunity_id: str,
    kind: str,
    start_s: float,
    end_s: float,
    value: float,
    storage_delta: float,
    pointing: tuple[float, float, float],
) -> TaskOpportunity:
    return TaskOpportunity(
        opportunity_id=opportunity_id,
        source_product_sha256="a" * 64,
        asset_id="spacecraft",
        kind=kind,
        start_s=start_s,
        end_s=end_s,
        objective_value=value,
        storage_delta_bytes=storage_delta,
        energy_cost_wh=2.0,
        pointing_unit_eci=pointing,
    )


def test_tasking_exactly_respects_slew_duty_storage_power_and_source_binding(tmp_path) -> None:
    config = CoverageTaskingConfig(
        analysis_id="tasking_fixture",
        asset_id="spacecraft",
        constraints=TaskingConstraints(
            horizon_start_s=0.0,
            horizon_end_s=100.0,
            maximum_slew_rate_rad_s=np.pi / 100.0,
            settling_time_s=0.0,
            maximum_payload_duty_cycle=0.2,
            storage_capacity_bytes=100.0,
            initial_storage_bytes=0.0,
            energy_budget_wh=4.0,
        ),
    )
    opportunities = [
        _opportunity("obs_a", "observation", 0.0, 10.0, 10.0, 100.0, (1.0, 0.0, 0.0)),
        _opportunity("obs_b", "observation", 11.0, 20.0, 12.0, 100.0, (-1.0, 0.0, 0.0)),
        _opportunity("downlink", "downlink", 21.0, 30.0, 2.0, -100.0, (-1.0, 0.0, 0.0)),
    ]
    result = optimize_coverage_tasking(config, reversed(opportunities))
    assert result.selected_opportunity_ids == ("obs_b", "downlink")
    assert result.objective_value == pytest.approx(14.0)
    assert result.final_storage_bytes == pytest.approx(0.0)
    assert result.energy_used_wh == pytest.approx(4.0)
    assert result.rejected_opportunity_reasons["obs_a"].startswith("slew_or_settling_conflict")
    artifacts = write_coverage_tasking_artifacts(result, tmp_path / "tasking")
    manifest = json.loads(artifacts.manifest_json.read_text(encoding="utf-8"))
    assert manifest["schedule_semantic_sha256"] == result.schedule_semantic_sha256
    with pytest.raises(ValueError, match="does not belong to asset"):
        optimize_coverage_tasking(
            config,
            [replace(opportunities[0], asset_id="different_spacecraft")],
        )


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_tasking_resolves_identical_and_nearby_pointings(backend: str) -> None:
    config = CoverageTaskingConfig(
        "slew", "spacecraft", TaskingConstraints(0.0, 2.0, 0.1, 0.0, 1.0, 1.0, 0.0, 4.0),
    )
    same = (1.0 / np.sqrt(2), 1.0 / np.sqrt(2), 0.0)
    first = _opportunity("a", "observation", 0.0, 1.0, 1.0, 0.0, same)
    second = _opportunity("b", "observation", 1.0, 2.0, 2.0, 0.0, same)
    result = optimize_coverage_tasking(config, [first, second], numeric_backend=backend)
    assert result.selected_opportunity_ids == ("a", "b")
    first = replace(first, pointing_unit_eci=(1.0, 0.0, 0.0))
    second = replace(second, pointing_unit_eci=(1.0, 1e-9, 0.0))
    result = optimize_coverage_tasking(config, [first, second], numeric_backend=backend)
    assert result.selected_opportunity_ids == ("b",)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_tasking_resource_limits_preserve_signed_prefixes(backend: str) -> None:
    constraints = TaskingConstraints(0.0, 4.0, None, 0.0, 1.0, 0.9, 0.0, 0.9)
    tasks = [
        replace(
            _opportunity(str(i), "observation", i, i + 1, 1.0, cost, (1.0, 0.0, 0.0)),
            energy_cost_wh=cost,
        )
        for i, cost in enumerate((0.2, 0.4, 0.3))
    ]

    def solve(limits: TaskingConstraints, opportunities: list[TaskOpportunity]):
        config = CoverageTaskingConfig("limits", "spacecraft", limits)
        return optimize_coverage_tasking(config, opportunities, numeric_backend=backend)

    # Exact binary sum is 0.9. Sequential addition gives 0.9000000000000001.
    result = solve(constraints, tasks)
    assert result.objective_value == 3.0
    assert result.final_storage_bytes == result.energy_used_wh == 0.9
    assert result.selected_tasks[-1].cumulative_energy_wh == 0.9
    assert result.selected_tasks[-1].storage_after_bytes == 0.9
    lower = math.nextafter(0.9, 0.0)
    assert solve(replace(constraints, energy_budget_wh=lower), tasks).objective_value == 2.0
    assert solve(replace(constraints, storage_capacity_bytes=lower), tasks).objective_value == 2.0

    # The exact excess is nonzero even if a correctly rounded total equals its limit.
    small = replace(tasks[0], storage_delta_bytes=1.0, energy_cost_wh=1.0)
    tail = replace(tasks[1], storage_delta_bytes=2.0**-54, energy_cost_wh=2.0**-54)
    limits = replace(constraints, storage_capacity_bytes=1.0, energy_budget_wh=2.0)
    assert solve(limits, [small, tail]).objective_value == 1.0
    limits = replace(constraints, storage_capacity_bytes=2.0, energy_budget_wh=1.0)
    assert solve(limits, [small, tail]).objective_value == 1.0

    # A rounded balance alone would accept a debit one unit too large.
    large = 2.0**54
    limits = replace(constraints, initial_storage_bytes=large, storage_capacity_bytes=large)
    debits = [
        replace(task, kind="downlink", storage_delta_bytes=delta)
        for task, delta in zip(tasks[:2], (-1.0, -large), strict=True)
    ]
    assert solve(limits, debits).objective_value == 1.0
    credit = replace(tasks[2], start_s=1.0, end_s=2.0, storage_delta_bytes=1.0)
    last = replace(debits[1], start_s=2.0, end_s=3.0)
    drained = solve(limits, [debits[0], credit, last])
    assert drained.objective_value == 3.0
    assert drained.final_storage_bytes == 0.0


@pytest.mark.parametrize("cost, limit", [(0.375, 1.125), (0.1, 0.35)])
def test_tasking_skips_unambiguous_resource_resums(cost, limit, monkeypatch) -> None:
    from sim.analysis import coverage_tasking

    config = CoverageTaskingConfig(
        "guard", "spacecraft", TaskingConstraints(0.0, 6.0, None, 0.0, 1.0, limit, 0.0, limit),
    )
    tasks = [
        TaskOpportunity(str(i), "0" * 64, "spacecraft", "other", i, i + 1, 1.0, cost, cost)
        for i in range(6)
    ]
    original = math.fsum
    residuals = []

    def record(values):
        terms = tuple(values)
        if terms and terms[0] == -limit:
            residuals.append(terms)
        return original(terms)

    monkeypatch.setattr(coverage_tasking.math, "fsum", record)
    result = optimize_coverage_tasking(config, tasks, numeric_backend="python")
    assert result.selected_opportunity_ids == ("0", "1", "2")
    assert not residuals


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_tasking_fractional_prefixes_preserve_extremes_and_near_ties(backend: str) -> None:
    # Ten 0.1 charges round down in a running sum, but exceed one exactly.
    limits = TaskingConstraints(0.0, 10.0, None, 0.0, 1.0, 1.0, 0.0, 1.0)
    tasks = [
        TaskOpportunity(str(i), "0" * 64, "spacecraft", "other", i, i + 1, 1.0, 0.1, 0.1)
        for i in range(10)
    ]
    config = CoverageTaskingConfig("rounded", "spacecraft", limits)
    result = optimize_coverage_tasking(config, tasks, numeric_backend=backend)
    assert result.selected_opportunity_ids == tuple(str(i) for i in range(9))

    tiny = math.ulp(0.0)
    largest = math.nextafter(math.inf, 0.0)
    for limit, first, second in (
        (1.0, 1.0, 2.0**-53),  # half the upward spacing at a power of two
        (0.3, 0.1, 0.2),
        (tiny, tiny, tiny),
        (largest, largest, tiny),
        (largest, largest, largest),
    ):
        for storage in (False, True):
            limits = TaskingConstraints(0.0, 2.0, None, 0.0, 1.0, limit, 0.0, limit)
            tasks = [
                TaskOpportunity(
                    str(i), "0" * 64, "spacecraft", "other", i, i + 1,
                    1.0 if i == 0 else math.nextafter(1.0, math.inf),
                    cost if storage else 0.0, 0.0 if storage else cost,
                )
                for i, cost in enumerate((first, second))
            ]
            config = CoverageTaskingConfig("boundary", "spacecraft", limits)
            result = optimize_coverage_tasking(config, tasks, numeric_backend=backend)
            assert result.selected_opportunity_ids == ("1",)
            assert result.final_storage_bytes + result.energy_used_wh == second


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_tasking_reuses_pointing_pairs_only_within_one_solve(backend, monkeypatch) -> None:
    from sim.analysis import coverage_tasking

    config = CoverageTaskingConfig(
        "slew", "spacecraft", TaskingConstraints(0.0, 60.0, 1.0, 0.0, 1.0, 12.0, 0.0, 8.0),
    )
    vectors = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    tasks = [
        _opportunity(str(i), "observation", 5 * i, 5 * i + 1, 1.0, 1.0, vectors[i % 2])
        for i in range(8)
    ]
    original = coverage_tasking._transition_required_s
    calls = []

    def record(previous, following, constraints):
        calls.append((previous.pointing_unit_eci, following.pointing_unit_eci))
        return original(previous, following, constraints)

    monkeypatch.setattr(coverage_tasking, "_transition_required_s", record)
    for rate in (1.0, 0.01):
        case = replace(config, constraints=replace(config.constraints, maximum_slew_rate_rad_s=rate))
        with np.errstate(under="warn"):
            reference = optimize_coverage_tasking(case, tasks, numeric_backend=backend)
        assert len(calls) > 4
        calls.clear()
        with np.errstate(under="ignore"):
            result = optimize_coverage_tasking(case, tasks, numeric_backend=backend)
        assert result == reference
        assert len(calls) == len(set(calls)) == 4
        calls.clear()


def test_tasking_uses_exact_objective_and_resource_inequalities() -> None:
    config = CoverageTaskingConfig(
        analysis_id="exact_inequalities",
        asset_id="spacecraft",
        constraints=TaskingConstraints(
            horizon_start_s=0.0,
            horizon_end_s=10.0,
            maximum_slew_rate_rad_s=None,
            settling_time_s=0.0,
            maximum_payload_duty_cycle=1.0,
            storage_capacity_bytes=1.0,
            initial_storage_bytes=0.0,
            energy_budget_wh=4.0,
        ),
    )
    lower = _opportunity("a", "observation", 0.0, 1.0, 0.0, 0.0, (1.0, 0.0, 0.0))
    higher = _opportunity("b", "observation", 0.0, 1.0, 5.0e-13, 0.0, (1.0, 0.0, 0.0))
    assert optimize_coverage_tasking(config, [lower, higher]).selected_opportunity_ids == ("b",)

    invalid_storage = replace(
        lower,
        opportunity_id="negative_storage",
        kind="downlink",
        objective_value=1.0,
        storage_delta_bytes=-5.0e-10,
    )
    assert optimize_coverage_tasking(config, [invalid_storage]).selected_opportunity_ids == ()
    invalid_energy = replace(
        lower,
        opportunity_id="excess_energy",
        objective_value=1.0,
        energy_cost_wh=4.0 + 5.0e-13,
    )
    assert optimize_coverage_tasking(config, [invalid_energy]).selected_opportunity_ids == ()


def test_link_artifacts_include_auditable_ledger_windows_packet_and_plot(tmp_path) -> None:
    result = evaluate_directed_link(
        _link_config(
            _identity_terminal("tx.constant", "tx"),
            _identity_terminal("rx.constant", "rx"),
        ),
        tx_history=_spacecraft_history("tx", np.array([7000.0, 0.0, 0.0])),
        rx_history=_spacecraft_history("rx", np.array([7000.0, 1000.0, 0.0])),
        frame_context=FrameContext(jd_utc_start=2451545.0),
    )
    artifacts = write_directed_link_artifacts(
        result,
        tmp_path / "link",
        include_margin_plot=True,
    )
    assert artifacts.margin_plot_png is not None and artifacts.margin_plot_png.stat().st_size > 1000
    packet = json.loads(artifacts.evidence_packet_json.read_text(encoding="utf-8"))
    assert packet["semantic_sha256"] == result.semantic_sha256
    assert packet["citations"][0]["rows"] == 3
    transitions = json.loads(artifacts.transitions_json.read_text(encoding="utf-8"))
    assert transitions["transitions"] == [asdict(row) for row in result.transitions]
    assert result.windows[0].estimated_delivered_data_bits == pytest.approx(20.0e6)
    assert result.summary["estimated_delivered_data_bits"] == pytest.approx(20.0e6)


def test_validation_fails_closed_for_ambiguous_profiles_resources_and_opportunities() -> None:
    with pytest.raises(ValueError, match="terminal profile"):
        CommunicationsCoverageConfig(
            **{
                **_communications_config().__dict__,
                "earth_terminal_profile": None,
            }
        )
    with pytest.raises(ValueError, match="maximum_candidates"):
        TaskingConstraints(
            horizon_start_s=0.0,
            horizon_end_s=1.0,
            maximum_slew_rate_rad_s=None,
            settling_time_s=0.0,
            maximum_payload_duty_cycle=1.0,
            storage_capacity_bytes=0.0,
            initial_storage_bytes=0.0,
            energy_budget_wh=0.0,
            maximum_candidates=25,
        )
    with pytest.raises(ValueError, match="SHA-256"):
        TaskOpportunity(
            opportunity_id="bad",
            source_product_sha256="not-a-hash",
            asset_id="spacecraft",
            kind="other",
            start_s=0.0,
            end_s=1.0,
            objective_value=1.0,
            storage_delta_bytes=0.0,
            energy_cost_wh=0.0,
        )
    with pytest.raises(ValueError, match="outside WGS84"):
        evaluate_communications_coverage(
            _communications_config(),
            times_s=np.array([0.0, 1.0]),
            positions_eci_km=np.zeros((2, 3)),
            attitudes_quat_bn=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
            frame_context=FrameContext(jd_utc_start=2451545.0),
        )


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_tasking_does_not_lose_small_objectives_or_prune_a_tie(backend: str) -> None:
    config = CoverageTaskingConfig(
        "accurate", "spacecraft", TaskingConstraints(0.0, 3.0, None, 0.0, 1.0, 1.0, 0.0, 6.0),
    )
    pointing = (1.0, 0.0, 0.0)
    chain = [
        _opportunity("a", "observation", 0.0, 1.0, 1e16, 0.0, pointing),
        _opportunity("b", "observation", 1.0, 2.0, 1.0, 0.0, pointing),
        _opportunity("c", "observation", 2.0, 3.0, 1.0, 0.0, pointing),
    ]
    alternate = _opportunity("z", "observation", 0.0, 3.0, 1e16 + 2.0, 0.0, pointing)
    for options in (chain, [*chain, alternate]):
        result = optimize_coverage_tasking(config, options, numeric_backend=backend)
        assert result.selected_opportunity_ids == ("a", "b", "c")
        assert result.objective_value == 1e16 + 2.0
