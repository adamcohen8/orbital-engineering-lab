from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest

from sim.estimation.source_quality import (
    SourceQualityAdapter,
    SourceStatus,
    generic_source_adapter,
    screen_mro_odf_records,
    screen_source_records,
    screen_tnf_observations,
)

UTC = timezone.utc


@dataclass(frozen=True)
class _MRO:
    source_record: int
    epoch_utc: datetime
    observable: float
    observable_integer: int = 1
    data_validity_indicator: int = 0
    spacecraft_id: int = 74
    receiving_station_id: int = 14
    transmitting_station_id: int = 0
    network_id: int = 0
    observable_type_id: int = 12
    uplink_band_id: int = 2
    downlink_band_id: int = 2
    exciter_band_id: int = 2
    receiver_independent: int = 0
    reference_frequency_hz: float = 7.1e9
    compression_interval_s: float = 1.0
    uplink_delay_ns: int = 0
    downlink_delay_ns: int = 0


@dataclass(frozen=True)
class _Metadata:
    block_epoch_utc: datetime
    spacecraft_id: int = 74
    station_stream_source: int = 1
    uplink_band: int = 2
    downlink_station_id: int = 14
    downlink_channel_number: int = 5
    predicts_mode: int = 6
    predicts_uplink_station: int = 7
    validated_uplink_station: int = 7
    validated_doppler_mode: int = 1
    validated_spacecraft_coherency: int = 1
    validated_downlink_band: int = 2
    fts_valid: int = 1
    carrier_lock_status: int = 4
    spacecraft_transponder_lock: int = 1


@dataclass(frozen=True)
class _TNF:
    sfdu_index: int
    sample_index: int
    metadata: _Metadata
    value: float
    sample_offset_s: float = 0.0
    mission_id: int = 1
    format_code: int = 6
    units: str = "cycles"
    validity_flag: int | None = 0
    prefit_residual_validity: int | None = None
    slipped_cycles: int | None = 0
    reference_frequency_hz: float | None = 7.1e9
    integration_start_utc: datetime | None = None


def _mro_rows() -> list[_MRO]:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    return [
        _MRO(1, start, 10.0),
        _MRO(2, start + timedelta(seconds=1), 10.2),
        _MRO(3, start + timedelta(seconds=3), 10.4),
        _MRO(4, start + timedelta(seconds=4), 10.6, observable_integer=2**31 - 1),
    ]


def test_mro_screen_preserves_rows_and_explains_boundaries_and_saturation():
    rows = _mro_rows()
    report = screen_mro_odf_records(rows, expected_interval_s=1.0, max_step=1.0)

    assert report.source_kind == "mro_odf"
    assert report.total == len(rows)
    assert report.reason_counts() == {
        "saturated": 1,
        "gap_after": 1,
        "gap_before": 1,
    }
    assert report.decisions[2].reasons == ("gap_before",)
    assert report.decisions[3].reasons == ("saturated",)
    assert report.accepted_records(rows) == tuple(rows[:3])
    assert report.rejected_records(rows) == (rows[3],)
    assert report.aggregation_spans(rows) == (tuple(rows[:2]), (rows[2],))
    assert rows[3].observable_integer == 2**31 - 1
    assert report.to_dict()["decisions"][2]["details"]["expected_interval_s"] == 1.0


def test_mro_status_slip_and_configuration_are_explicit():
    rows = _mro_rows()[:2]
    rows[1] = _MRO(
        2,
        rows[1].epoch_utc,
        rows[1].observable,
        data_validity_indicator=1,
        reference_frequency_hz=7.2e9,
    )
    report = screen_mro_odf_records(rows)
    assert report.decisions[0].reasons == ("configuration_change_after",)
    assert report.decisions[1].reasons == ("status_invalid", "configuration_change_before")
    assert report.decisions[1].details["status"]["data_validity_indicator"] == 1


def test_mro_stream_handoff_partitions_aggregation_without_cross_station_comparison():
    rows = _mro_rows()[:2]
    rows[1] = _MRO(2, rows[1].epoch_utc, rows[1].observable, receiving_station_id=45)
    report = screen_mro_odf_records(rows)
    assert report.reason_counts() == {}
    assert report.aggregation_spans(rows) == ((rows[0],), (rows[1],))


def test_tnf_adapter_uses_native_validity_and_slip_fields():
    start = datetime(2024, 1, 2, tzinfo=UTC)
    metadata = _Metadata(start)
    rows = [
        _TNF(10, 0, metadata, 2.0),
        _TNF(10, 1, metadata, 2.1, sample_offset_s=1.0, slipped_cycles=2),
        _TNF(10, 2, metadata, 2.2, sample_offset_s=2.0, validity_flag=1),
    ]
    report = screen_tnf_observations(rows, expected_interval_s=1.0)
    assert report.reason_counts() == {"status_invalid": 1, "slip": 1}
    assert report.decisions[1].reasons == ("slip",)
    assert report.decisions[2].reasons == ("status_invalid",)
    assert report.decisions[0].accepted


def test_tnf_adapter_reports_native_carrier_lock_status():
    start = datetime(2024, 1, 2, tzinfo=UTC)
    metadata = _Metadata(start, carrier_lock_status=3)
    row = _TNF(10, 0, metadata, 2.0)
    report = screen_tnf_observations([row])
    assert report.decisions[0].reasons == ("status_invalid",)
    assert report.decisions[0].details["status"]["carrier_lock_status"] == 3


def test_generic_mapping_screen_supports_sentinels_and_required_status():
    start = datetime(2024, 1, 3, tzinfo=UTC)
    rows = [
        {"id": "a", "epoch": start, "value": 5.0, "valid": True, "config": "A"},
        {"id": "b", "epoch": start + timedelta(seconds=1), "value": -999.0, "valid": True, "config": "A"},
        {"id": "c", "epoch": start + timedelta(seconds=2), "value": 5.2, "config": "A"},
    ]
    report = screen_source_records(
        rows,
        adapter=generic_source_adapter(),
        sentinel_values=(-999.0,),
        require_status=True,
    )
    assert report.reason_counts() == {"sentinel": 1, "status_missing": 1}
    assert report.accepted_indices == (0,)


def test_custom_adapter_reports_out_of_order_and_curvature():
    start = datetime(2024, 1, 4, tzinfo=UTC)
    rows = [(start, 0.0), (start + timedelta(seconds=1), 10.0), (start - timedelta(seconds=1), 20.0)]
    adapter = SourceQualityAdapter(
        name="pair",
        source_id=lambda row: row[0],
        epoch=lambda row: row[0],
        value=lambda row: row[1],
        status=lambda row: SourceStatus(valid=True),
    )
    report = screen_source_records(rows, adapter=adapter, max_step=100.0, max_second_difference=1.0)
    assert "out_of_order" in report.decisions[1].reasons
    assert "out_of_order" in report.decisions[2].reasons
    assert report.decisions[2].details["previous_delta_s"] == -2.0


def test_invalid_screen_limits_are_rejected():
    with pytest.raises(ValueError, match="expected_interval_s"):
        screen_mro_odf_records(_mro_rows(), expected_interval_s=0)
    with pytest.raises(ValueError, match="interval_tolerance_s"):
        screen_mro_odf_records(_mro_rows(), interval_tolerance_s=-1)
