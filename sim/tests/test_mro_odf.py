from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sim.estimation.mro_odf import (
    MROODFError,
    MROStudyBlocked,
    TRK218Error,
    TRK218Ramp,
    integrate_trk218_ramp_phase,
    mro_study_status,
    read_mro_odf,
    read_trk218_ramps,
    records_by_type,
    require_estimation_ready,
    screen_two_way_doppler_block,
    two_way_doppler_spans,
)
from sim.estimation.mro_study import synthetic_mars_cartesian_od


def _set_bits(word: int, start: int, width: int, value: int, total: int = 96) -> int:
    shift = total - start - width + 1
    return word | (int(value) << shift)


def _record(seconds: int, milliseconds: int, *, station: int, observable: float, type_id: int = 12) -> bytes:
    raw = bytearray(36)
    raw[0:4] = int(seconds).to_bytes(4, "big")
    raw[4:8] = ((int(milliseconds) << 22) | 0).to_bytes(4, "big")
    integer = int(observable)
    fractional = int(round((observable - integer) * 1e9))
    raw[8:12] = integer.to_bytes(4, "big", signed=True)
    raw[12:16] = fractional.to_bytes(4, "big", signed=True)
    fields = 0
    for start, width, value in ((1, 3, 2), (4, 7, station), (11, 7, 0), (20, 6, type_id), (40, 10, 74)):
        fields = _set_bits(fields, start, width, value)
    fields = _set_bits(fields, 51, 22, 428134)
    fields = _set_bits(fields, 73, 24, 5915056)
    raw[16:28] = fields.to_bytes(12, "big")
    # Item 21: one-second compression interval in hundredths of a second.
    ancillary = 100 << (64 - 21 - 22 + 1)
    raw[28:36] = ancillary.to_bytes(8, "big")
    return bytes(raw)


def _ramp_record(
    start_s: float,
    stop_s: float,
    *,
    station: int,
    start_hz: float,
    rate_hz_s: float,
) -> bytes:
    """Pack the TRK-2-18 ramp columns used by the native-reader fixture."""

    raw = bytearray(36)

    def split(value: float) -> tuple[int, int]:
        integer = int(value)
        fraction = int(round((value - integer) * 1.0e9))
        if fraction == 1_000_000_000:
            integer += 1
            fraction = 0
        return integer, fraction

    start_integer, start_fraction = split(start_s)
    stop_integer, stop_fraction = split(stop_s)
    rate_integer, rate_fraction = split(rate_hz_s)
    ghz = int(start_hz // 1.0e9)
    frequency_integer, frequency_fraction = split(start_hz - ghz * 1.0e9)
    raw[0:4] = start_integer.to_bytes(4, "big")
    raw[4:8] = start_fraction.to_bytes(4, "big")
    raw[8:12] = rate_integer.to_bytes(4, "big", signed=True)
    raw[12:16] = rate_fraction.to_bytes(4, "big", signed=True)
    raw[16:20] = ((ghz << 10) | station).to_bytes(4, "big")
    raw[20:24] = frequency_integer.to_bytes(4, "big")
    raw[24:28] = frequency_fraction.to_bytes(4, "big")
    raw[28:32] = stop_integer.to_bytes(4, "big")
    raw[32:36] = stop_fraction.to_bytes(4, "big")
    return bytes(raw)


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    odf = tmp_path / "mro.odf"
    label = tmp_path / "mro.lbl"
    odf.write_bytes(
        b"\x00" * 36 + _record(1, 500, station=14, observable=-20.25) + _record(2, 500, station=45, observable=11.125)
    )
    label.write_text(
        "\n".join(
            (
                "PDS_VERSION_ID = PDS3",
                "RECORD_TYPE = FIXED_LENGTH",
                "RECORD_BYTES = 36",
                "FILE_RECORDS = 3",
                'PRODUCT_ID = "TEST_MRO.ODF"',
                'TARGET_NAME = "MARS"',
                'MISSION_NAME = "MARS RECONNAISSANCE ORBITER"',
                "DSN_STATION_NUMBER = {14,45}",
                "START_TIME = 1950-001T00:00:01",
                "STOP_TIME = 1950-001T00:00:02",
                '^ODF3C_TABLE = ("TEST_MRO.ODF",2)',
                "OBJECT = ODF3C_TABLE",
                "  ROWS = 2",
                "END_OBJECT = ODF3C_TABLE",
            )
        )
        + "\n",
        encoding="ascii",
    )
    return odf, label


def _ramp_fixture(tmp_path: Path) -> tuple[Path, Path]:
    odf = tmp_path / "ramp.odf"
    label = tmp_path / "ramp.lbl"
    odf.write_bytes(
        b"\x00" * 36
        + _ramp_record(100.0, 102.0, station=14, start_hz=1000.0, rate_hz_s=2.0)
        + _ramp_record(102.0, 106.0, station=14, start_hz=1004.0, rate_hz_s=-1.0)
        + _ramp_record(200.0, 201.0, station=45, start_hz=2000.0, rate_hz_s=0.5)
    )
    label.write_text(
        "\n".join(
            (
                "PDS_VERSION_ID = PDS3",
                "RECORD_TYPE = FIXED_LENGTH",
                "RECORD_BYTES = 36",
                "FILE_RECORDS = 4",
                '^ODF4B14_TABLE = ("RAMP.ODF",2)',
                '^ODF4B45_TABLE = ("RAMP.ODF",4)',
                "OBJECT = ODF4B14_TABLE",
                "  ROWS = 2",
                "END_OBJECT = ODF4B14_TABLE",
                "OBJECT = ODF4B45_TABLE",
                "  ROWS = 1",
                "END_OBJECT = ODF4B45_TABLE",
            )
        )
        + "\n",
        encoding="ascii",
    )
    return odf, label


def test_mro_odf_reader_preserves_native_records_and_checks(tmp_path):
    odf, label = _fixture(tmp_path)
    document = read_mro_odf(odf, label_path=label)
    assert document.audit()["passed"]
    assert document.summary()["decoded_records"] == 2
    assert document.summary()["observable_counts"] == {"two_way_doppler": 2}
    assert [row.receiving_station_id for row in document.records] == [14, 45]
    assert document.records[0].observable == pytest.approx(-20.25)
    assert document.records[0].reference_frequency_hz == pytest.approx(7_182_902_510.0)
    assert document.records[0].compression_interval_s == pytest.approx(1.0)
    assert len(records_by_type(document, [12])) == 2
    status = mro_study_status(document)
    assert status["status"] == "structural_admission_only"
    assert not status["estimation_ready"]
    with pytest.raises(MROStudyBlocked):
        require_estimation_ready(document)


def test_mro_odf_rejects_changed_file_length(tmp_path):
    odf, label = _fixture(tmp_path)
    odf.write_bytes(odf.read_bytes() + b"x")
    with pytest.raises(MROODFError, match="byte length"):
        read_mro_odf(odf, label_path=label)


def test_trk218_reader_preserves_ramp_identity_and_analytic_phase(tmp_path: Path):
    odf, label = _ramp_fixture(tmp_path)
    ramps = read_trk218_ramps(odf, label_path=label, station_id=14)
    assert [r.source_record for r in ramps] == [2, 3]
    assert [r.station_id for r in ramps] == [14, 14]
    assert ramps[0].start_hz == pytest.approx(1000.0)
    assert ramps[1].stop_hz == pytest.approx(1000.0)
    result = integrate_trk218_ramp_phase(ramps, 100.5, 104.0, reference_hz=1000.0, ratio=2.0)
    assert result.phase_cycles == pytest.approx(19.5)
    assert result.duration_s == pytest.approx(3.5)
    assert [piece.source_record for piece in result.intervals] == [2, 3]
    assert read_trk218_ramps(odf, label_path=label, station_id=45)[0].start_s == pytest.approx(200.0)


def test_trk218_local_origin_keeps_large_epoch_and_rejects_two_nanosecond_gap():
    origin = 1_830_830_000.0
    origin_ns = int(origin * 1.0e9)
    first = TRK218Ramp(
        source_record=1,
        table_station_id=14,
        station_id=14,
        start_s=origin - 430.0,
        stop_s=origin - 400.0,
        start_hz=7_183_223_122.505929947,
        rate_hz_s=-14.983659999,
        start_ns_since_1950=origin_ns - 430_000_000_000,
        stop_ns_since_1950=origin_ns - 400_000_000_000,
    )
    query_start = -403.9792590256964
    query_stop = -402.9792896217657
    result = integrate_trk218_ramp_phase(
        (first,),
        query_start,
        query_stop,
        reference_hz=7_182_937_713.0,
        ratio=880.0 / 749.0,
        time_origin_s=origin,
    )
    assert result.intervals[0].start_s == pytest.approx(query_start)
    assert result.intervals[0].stop_s == pytest.approx(query_stop)
    second = replace(
        first,
        source_record=2,
        start_s=origin - 399.999999998,
        stop_s=origin - 300.0,
        start_ns_since_1950=origin_ns - 399_999_999_998,
        stop_ns_since_1950=origin_ns - 300_000_000_000,
    )
    with pytest.raises(TRK218Error, match="gap"):
        integrate_trk218_ramp_phase(
            (first, second),
            -401.0,
            -399.0,
            reference_hz=7_182_937_713.0,
            ratio=1.0,
            time_origin_s=origin,
        )


@pytest.mark.parametrize("failure", ["gap", "overlap", "late", "empty"])
def test_trk218_phase_rejects_incomplete_or_ambiguous_history(tmp_path: Path, failure: str):
    odf, label = _ramp_fixture(tmp_path)
    ramps = list(read_trk218_ramps(odf, label_path=label, station_id=14))
    if failure == "gap":
        ramps[1] = replace(ramps[1], start_s=103.0, start_ns_since_1950=None)
        query = (100.5, 104.0)
    elif failure == "overlap":
        ramps[1] = replace(ramps[1], start_s=101.5, start_ns_since_1950=None)
        query = (100.5, 104.0)
    elif failure == "late":
        query = (99.0, 101.0)
    else:
        query = (106.0, 107.0)
    with pytest.raises(TRK218Error):
        integrate_trk218_ramp_phase(ramps, *query)


def test_trk218_reader_rejects_packed_station_mismatch(tmp_path: Path):
    odf, label = _ramp_fixture(tmp_path)
    raw = bytearray(odf.read_bytes())
    raw[36 + 19] = 45
    odf.write_bytes(raw)
    with pytest.raises(TRK218Error, match="disagrees"):
        read_trk218_ramps(odf, label_path=label)


def test_trk218_reader_rejects_station_ids_outside_native_range(tmp_path: Path):
    odf, label = _ramp_fixture(tmp_path)
    raw = bytearray(odf.read_bytes())
    packed = int.from_bytes(raw[36 + 16 : 36 + 20], "big")
    raw[36 + 16 : 36 + 20] = (packed & ~0x3FF).to_bytes(4, "big")
    odf.write_bytes(raw)
    with pytest.raises(TRK218Error, match=r"packed station ID .* outside 1\.\.127"):
        read_trk218_ramps(odf, label_path=label)
    with pytest.raises(TRK218Error, match=r"1\.\.127"):
        read_trk218_ramps(odf, label_path=label, station_id=128)


def test_mro_odf_accepts_calendar_date_labels_and_reports_missing_station_declaration(tmp_path):
    odf, label = _fixture(tmp_path)
    label.write_text(
        label.read_text(encoding="ascii")
        .replace("1950-001", "1950-01-01")
        .replace("DSN_STATION_NUMBER = {14,45}\n", ""),
        encoding="ascii",
    )
    document = read_mro_odf(odf, label_path=label)
    assert document.audit()["passed"]
    status = mro_study_status(document)
    assert "does not declare DSN station IDs" in status["blockers"][0]


def test_synthetic_mars_od_uses_disjoint_holdout():
    result = synthetic_mars_cartesian_od(duration_s=180.0, fit_end_s=90.0, sample_step_s=30.0)
    assert result.solver_success
    assert result.fit_epochs_s == (30.0, 60.0, 90.0)
    assert result.holdout_epochs_s == (120.0, 150.0, 180.0)
    assert result.fit_position_rms_km < 1e-3
    assert result.holdout_position_rms_km < 1e-3
    assert np.linalg.norm(result.posterior_state - result.truth_state) < 1e-3


def test_ramp_fractional_origin_and_invalid_packed_fields(tmp_path):
    odf, label = _ramp_fixture(tmp_path)
    ramp = read_trk218_ramps(odf, label_path=label, station_id=14)[0]
    epoch = 1_830_834_000
    ramp = replace(
        ramp,
        start_s=epoch,
        stop_s=epoch + 2,
        start_ns_since_1950=epoch * 10**9,
        stop_ns_since_1950=(epoch + 2) * 10**9,
    )
    phase = integrate_trk218_ramp_phase((ramp,), -0.125, 0.875, time_origin_s=epoch + 0.125)
    assert phase.phase_cycles == 1001.0
    raw = bytearray(odf.read_bytes())
    raw[40:44] = (10**9).to_bytes(4, "big")
    odf.write_bytes(raw)
    with pytest.raises(TRK218Error, match="subfield"):
        read_trk218_ramps(odf, label_path=label)


def test_two_way_screen_keeps_valid_flagged_saturation_and_stops_at_gaps(tmp_path):
    from datetime import timedelta

    odf, _ = _fixture(tmp_path)
    r = read_mro_odf(odf).records[0]
    bad = replace(
        r,
        epoch_utc=r.epoch_utc + timedelta(seconds=1),
        source_record=r.source_record + 1,
        observable_integer=-(2**31),
        observable=float(-(2**31)),
    )
    assert screen_two_way_doppler_block([r, bad], max_step_hz=1000) == {
        r.source_record: ("step_after",),
        bad.source_record: ("integer_limit", "step_before"),
    }
    assert bad.data_validity_indicator == 0
    with pytest.raises(ValueError, match="contiguous"):
        screen_two_way_doppler_block([r, r], max_step_hz=1000)
    with pytest.raises(ValueError, match="homogeneous"):
        screen_two_way_doppler_block([r, replace(bad, receiving_station_id=20)], max_step_hz=1000)


def test_second_difference_screen_preserves_linear_frequency_sweep_and_locates_triplet(tmp_path):
    from datetime import timedelta

    odf, _ = _fixture(tmp_path)
    r = read_mro_odf(odf).records[0]
    rows = [
        replace(r, source_record=i, epoch_utc=r.epoch_utc + timedelta(seconds=i), observable=30.0 * i)
        for i in (1, 2, 3)
    ]
    assert not screen_two_way_doppler_block(rows, max_step_hz=100, max_second_difference_hz=10)
    rows[1] = replace(rows[1], observable=69.0)
    assert not screen_two_way_doppler_block(rows, max_step_hz=100)
    assert screen_two_way_doppler_block(rows, max_step_hz=100, max_second_difference_hz=10) == {
        1: ("curvature_after",),
        2: ("curvature_center",),
        3: ("curvature_before",),
    }
    with pytest.raises(ValueError, match="second difference"):
        screen_two_way_doppler_block(rows, max_step_hz=100, max_second_difference_hz=0)


def test_doppler_midpoint_tags_define_count_support_across_midnight(tmp_path):
    from datetime import datetime, timezone

    odf, _ = _fixture(tmp_path)
    record = read_mro_odf(odf).records[0]
    midnight = datetime(2026, 1, 2, tzinfo=timezone.utc)
    for kind in (11, 12, 13):
        row = replace(record, epoch_utc=midnight, observable_type_id=kind, compression_interval_s=60.0)
        assert row.doppler_interval_utc() == (
            datetime(2026, 1, 1, 23, 59, 30, tzinfo=timezone.utc),
            datetime(2026, 1, 2, 0, 0, 30, tzinfo=timezone.utc),
        )
    with pytest.raises(ValueError, match="positive compression"):
        replace(row, compression_interval_s=None).doppler_interval_utc()
    with pytest.raises(ValueError, match="Doppler record"):
        replace(row, observable_type_id=37).doppler_interval_utc()


def test_two_way_spans_use_support_and_metadata_only(tmp_path):
    from datetime import timedelta

    odf, _ = _fixture(tmp_path)
    r = read_mro_odf(odf).records[0]

    def row(i, **kw):
        return replace(r, source_record=i, epoch_utc=r.epoch_utc + timedelta(seconds=i), **kw)

    rows = [row(1), row(2, observable=1e8), row(3, reference_frequency_hz=1.0),
            row(4, data_validity_indicator=1), row(5), row(7), row(8, uplink_delay_ns=5)]
    spans = two_way_doppler_spans(rows)
    assert [s.source_records for s in spans] == [(1, 2), (3,), (5,), (7,), (8,)]
    assert spans[0].duration_s == 2
    assert spans[0].start_utc == rows[0].doppler_interval_utc()[0]
    assert spans[0].stop_utc == rows[1].doppler_interval_utc()[1]
    joined = two_way_doppler_spans(rows, split_reference=False)
    assert joined[0].source_records == (1, 2, 3)
    assert joined[0].duration_s == 3
    with pytest.raises(ValueError, match="homogeneous"):
        screen_two_way_doppler_block(rows[:3], max_step_hz=1e9)


def test_two_way_spans_isolate_interleaved_links_and_reject_ambiguous_counts(tmp_path):
    from datetime import timedelta

    odf, _ = _fixture(tmp_path)
    first = replace(read_mro_odf(odf).records[0], source_record=1, compression_interval_s=0.5)
    other = replace(first, source_record=2, receiving_station_id=99, transmitting_station_id=99)
    later = replace(first, source_record=3, epoch_utc=first.epoch_utc + timedelta(seconds=0.5))
    spans = two_way_doppler_spans([first, other, later])
    assert [(s.source_records, s.duration_s) for s in spans] == [((1, 3), 1.0), ((2,), 0.5)]
    assert two_way_doppler_spans([replace(first, observable_type_id=13)]) == ()
    with pytest.raises(ValueError, match="Duplicate"):
        two_way_doppler_spans([first, first])
    with pytest.raises(ValueError, match="Overlapping"):
        two_way_doppler_spans([first, replace(later, epoch_utc=first.epoch_utc)])
    with pytest.raises(ValueError, match="unordered"):
        two_way_doppler_spans([later, first])
    with pytest.raises(ValueError, match="boolean"):
        two_way_doppler_spans([], split_reference="no")


def test_source_audit_precedes_two_way_count_aggregation(tmp_path):
    from datetime import timedelta

    from sim.estimation import TwoWayDopplerQualityIndex, aggregate_two_way_count

    row = read_mro_odf(_fixture(tmp_path)[0]).records[0]
    row = replace(row, transmitting_station_id=row.receiving_station_id, compression_interval_s=1, reference_frequency_hz=7000000000.0)
    rows = [
        replace(row, epoch_utc=row.epoch_utc + timedelta(seconds=i), source_record=i+100, observable=float(i))
        for i in range(3)
    ]
    limits = dict(duration_s=3, max_step_hz=1000, max_second_difference_hz=10)
    assert aggregate_two_way_count(rows, **limits).frequency_hz == 1
    missing = aggregate_two_way_count(rows[::2], **limits)
    assert missing.frequency_hz is None and missing.quality.boundary_indices
    for replacement in (dict(observable_integer=2**31-1), dict(reference_frequency_hz=1.0), dict(observable=99.0)):
        report = aggregate_two_way_count([rows[0], replace(rows[1], **replacement), rows[2]], **limits)
        assert report.frequency_hz is None
        assert report.source_records == (100,101,102)
    flagged = aggregate_two_way_count(rows, receiver_index=TwoWayDopplerQualityIndex([]), median_limit_hz=1, **limits)
    assert flagged.frequency_hz is None and flagged.receiver.flags == ("missing_match",)
