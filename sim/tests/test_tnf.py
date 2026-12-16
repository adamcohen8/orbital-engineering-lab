from __future__ import annotations

import struct
from datetime import timezone
from pathlib import Path

import pytest

from sim.estimation.tnf import TRK234Error, _time_tag, read_tnf


def _secondary(secondary_type: int = 134) -> bytes:
    """Build the smallest complete derived-data secondary CHDO."""

    value_length = {132: 66, 133: 110, 134: 124, 135: 88, 136: 98}[secondary_type]
    raw = bytearray(4 + value_length)
    raw[0:4] = secondary_type.to_bytes(2, "big") + value_length.to_bytes(2, "big")
    if secondary_type == 132:
        raw[4:8] = bytes((48, 49, 0, 74))
        raw[16:18] = (2024).to_bytes(2, "big")
        raw[18:20] = (42).to_bytes(2, "big")
        struct.pack_into(">d", raw, 20, 3600.25)
        raw[28:30] = (42).to_bytes(2, "big")
        raw[34] = 65
        raw[35] = 2
        raw[36] = 3
        raw[37] = 4
        raw[42] = 1
    elif secondary_type == 133:
        raw[4:8] = bytes((48, 49, 0, 74))
        raw[16:18] = (2024).to_bytes(2, "big")
        raw[18:20] = (42).to_bytes(2, "big")
        struct.pack_into(">d", raw, 20, 3600.25)
        raw[28:30] = (42).to_bytes(2, "big")
        raw[34] = 65
        raw[36] = 5
        raw[37] = 6
        raw[38] = 7
        raw[39] = 2
        raw[48] = 1
        raw[49] = 4
    elif secondary_type == 134:
        raw[4:8] = bytes((49, 49, 0, 74))
        raw[8:12] = (1234).to_bytes(4, "big")
        raw[12:14] = (2024).to_bytes(2, "big")
        raw[14:16] = (42).to_bytes(2, "big")
        struct.pack_into(">d", raw, 16, 3600.25)
        raw[28] = 1
        raw[31] = 2
        raw[32] = 3
        raw[33] = 4
        raw[50] = 65
        raw[52] = 5
        raw[53] = 6
        raw[54] = 7
        raw[64] = 1
        raw[65] = 4
    elif secondary_type == 135:
        raw[4:8] = bytes((48, 49, 0, 74))
        raw[8:12] = (1234).to_bytes(4, "big")
        raw[12:14] = (2024).to_bytes(2, "big")
        raw[14:16] = (42).to_bytes(2, "big")
        struct.pack_into(">d", raw, 16, 3600.25)
        raw[24:26] = (42).to_bytes(2, "big")
        raw[31] = 65
        raw[33] = 5
        raw[34] = 6
        raw[35] = 7
        raw[72] = 1
        raw[73] = 4
    else:
        raw[4:8] = bytes((48, 49, 0, 74))
        raw[8:12] = (1234).to_bytes(4, "big")
        raw[12:14] = (2024).to_bytes(2, "big")
        raw[14:16] = (42).to_bytes(2, "big")
        struct.pack_into(">d", raw, 16, 3600.25)
        raw[24:26] = (42).to_bytes(2, "big")
        raw[30] = 65
        raw[32] = 5
        raw[33] = 6
        raw[34] = 7
        raw[52] = 1
        raw[53] = 4
        raw[56] = 65
        raw[57] = 2
        raw[58] = 3
        raw[59] = 2
    return bytes(raw)


def _data(format_code: int, *, prefit_validity: int = 1, tolerance: int = 1) -> bytes:
    if format_code == 0:
        value_length = 76
        raw = bytearray(4 + value_length)
        raw[4:16] = (1).to_bytes(4, "big") + (2).to_bytes(4, "big") + (3).to_bytes(4, "big")
        struct.pack_into(">d", raw, 16, 7.2e9)
    elif format_code == 1:
        value_length = 228
        raw = bytearray(4 + value_length)
        for i in range(10):
            raw[28 + i * 12 : 40 + i * 12] = (
                (10 + i).to_bytes(4, "big") + (20 + i).to_bytes(4, "big") + (30 + i).to_bytes(4, "big")
            )
        struct.pack_into(">d", raw, 160, 8.4e9)
        struct.pack_into(">f", raw, 168, -0.25)
        raw[176:180] = (-3).to_bytes(4, "big", signed=True)
    elif format_code == 6:
        value_length = 56
        raw = bytearray(4 + value_length)
        struct.pack_into(">f", raw, 10, -142.0)
        struct.pack_into(">d", raw, 14, 7.1e9)
        struct.pack_into(">d", raw, 34, 12.5)
        struct.pack_into(">d", raw, 42, 0.125)
        raw[55] = 0
    elif format_code == 16:
        count = 2
        value_length = 38 + 18 * count
        raw = bytearray(4 + value_length)
        struct.pack_into(">f", raw, 24, -145.0)
        raw[28:30] = count.to_bytes(2, "big")
        struct.pack_into(">f", raw, 30, 0.5)
        for i, value in enumerate((8.1e9, 8.2e9)):
            base = 34 + 18 * i
            struct.pack_into(">d", raw, base, value)
            struct.pack_into(">f", raw, base + 8, 0.01 * (i + 1))
            raw[base + 12] = prefit_validity
            raw[base + 13] = tolerance
    elif format_code == 17:
        count = 2
        value_length = 50 + 22 * count
        raw = bytearray(4 + value_length)
        struct.pack_into(">f", raw, 24, -146.0)
        raw[28:30] = count.to_bytes(2, "big")
        struct.pack_into(">f", raw, 30, 60.0)
        raw[34:36] = (2024).to_bytes(2, "big")
        raw[36:38] = (42).to_bytes(2, "big")
        struct.pack_into(">d", raw, 38, 3600.0)
        for i in range(count):
            base = 46 + 22 * i
            raw[base : base + 4] = (1 + i).to_bytes(4, "big")
            raw[base + 4 : base + 8] = (2 + i).to_bytes(4, "big")
            raw[base + 8 : base + 12] = (3 + i).to_bytes(4, "big")
            struct.pack_into(">f", raw, base + 12, 0.2 * i)
            raw[base + 16] = prefit_validity
            raw[base + 17] = tolerance
    else:
        raise AssertionError(format_code)
    raw[0:4] = (10).to_bytes(2, "big") + value_length.to_bytes(2, "big")
    return bytes(raw)


def _sfdu(format_code: int, *, secondary_type: int | None = None, data: bytes | None = None) -> bytes:
    if secondary_type is None:
        secondary_type = {0: 132, 1: 133, 6: 134, 16: 134, 17: 134}.get(format_code, 134)
    primary = (2).to_bytes(2, "big") + (4).to_bytes(2, "big") + bytes((0, 0, 28, format_code))
    secondary = _secondary(secondary_type)
    aggregate = (1).to_bytes(2, "big") + (len(primary) + len(secondary)).to_bytes(2, "big") + primary + secondary
    tracking = _data(format_code) if data is None else data
    value = aggregate + tracking
    header = b"NJPL2I00C123" + len(value).to_bytes(8, "big")
    return header + value


def _fixture(tmp_path: Path, formats: tuple[int, ...] = (0, 1, 6, 16, 17)) -> Path:
    path = tmp_path / "sample.tnf"
    path.write_bytes(b"".join(_sfdu(code) for code in formats))
    return path


def test_reader_decodes_native_supported_products_and_quality_flags(tmp_path: Path):
    path = _fixture(tmp_path)
    document = read_tnf(path)

    assert document.sfdu_count == 5
    assert document.format_counts == {0: 1, 1: 1, 6: 1, 16: 1, 17: 1}
    assert document.observation_counts == {0: 1, 1: 10, 6: 1, 16: 2, 17: 2}
    assert document.audit()["passed"]
    quality = document.receiver_quality()
    assert quality["validity_flag"] == {"not_present": 15, "0": 1}
    assert quality["slipped_cycles"] == {"records_with_field": 10, "records_nonzero": 10, "maximum_absolute": 3}
    carrier = [row for row in document.records if row.format_code == 16]
    assert carrier[0].value == pytest.approx(8.1e9)
    assert carrier[0].prefit_residual_validity == 1
    assert carrier[0].prefit_residual_tolerance == 1
    assert carrier[0].valid is True
    phase = [row for row in document.records if row.format_code == 1]
    assert phase[0].slipped_cycles == -3
    assert phase[0].doppler_pseudo_residual_hz == pytest.approx(-0.25)
    total_phase = [row for row in document.records if row.format_code == 17]
    assert [row.sample_offset_s for row in total_phase] == [0.0, 60.0]
    assert total_phase[0].integration_start_utc == _time_tag(2024, 42, 3600.0)
    assert total_phase[0].metadata.block_epoch_utc == _time_tag(2024, 42, 3600.25)
    assert total_phase[0].metadata.block_epoch_utc.tzinfo is timezone.utc
    assert total_phase[0].value == pytest.approx(4294967298.0)
    doppler = [row for row in document.records if row.format_code == 6][0]
    assert doppler.validity_flag == 0
    assert doppler.valid is True
    assert phase[0].metadata.carrier_lock_status == 4


def test_reader_preserves_invalid_prefit_and_supports_structural_only_mode(tmp_path: Path):
    path = tmp_path / "invalid.tnf"
    path.write_bytes(_sfdu(16, data=_data(16, prefit_validity=0, tolerance=0)))
    document = read_tnf(path, format_codes=[16])
    assert len(document.records) == 2
    assert all(row.valid is False for row in document.records)
    assert all(row.prefit_residual_tolerance == 0 for row in document.records)
    structural = read_tnf(path, format_codes=())
    assert structural.sfdu_count == 1
    assert structural.records == ()
    assert structural.observation_counts == {}


def test_reader_rejects_malformed_lengths_and_nested_chdos(tmp_path: Path):
    path = tmp_path / "bad.tnf"
    raw = bytearray(_sfdu(6))
    raw[12:20] = (len(raw) - 20 + 1).to_bytes(8, "big")
    path.write_bytes(raw)
    with pytest.raises(TRK234Error, match="length"):
        read_tnf(path)

    path.write_bytes(b"bad" + _sfdu(6)[3:])
    with pytest.raises(TRK234Error, match="label"):
        read_tnf(path)

    path.write_bytes(_sfdu(16, data=_data(16)[:-1]))
    with pytest.raises(TRK234Error, match="tracking CHDO|length"):
        read_tnf(path)

    path.write_bytes(_sfdu(16, secondary_type=133))
    with pytest.raises(TRK234Error, match="does not match format"):
        read_tnf(path)


@pytest.mark.parametrize("format_code, native_length", [(0, 76), (1, 228)])
def test_reader_rejects_extra_bytes_in_fixed_length_phase_chdo(
    tmp_path: Path, format_code: int, native_length: int
):
    data = bytearray(_data(format_code))
    data[2:4] = (native_length + 1).to_bytes(2, "big")
    data.append(0)
    path = tmp_path / f"phase-{format_code}.tnf"
    path.write_bytes(_sfdu(format_code, data=bytes(data)))
    with pytest.raises(TRK234Error, match="must have length"):
        read_tnf(path)


def test_reader_rejects_truncated_secondary_chdo_definition(tmp_path: Path):
    raw = bytearray(_sfdu(16))
    # Keep the aggregate and SFDU lengths self-consistent while truncating the
    # derived-data secondary CHDO before its station/quality tail.
    raw[22:24] = (72).to_bytes(2, "big")
    raw[34:36] = (60).to_bytes(2, "big")
    del raw[96:160]
    raw[12:20] = (len(raw) - 20).to_bytes(8, "big")
    path = tmp_path / "short-secondary.tnf"
    path.write_bytes(raw)
    with pytest.raises(TRK234Error, match="shorter than"):
        read_tnf(path)


def test_reader_requires_format_thirteen_filtered_secondary_chdo(tmp_path: Path):
    path = tmp_path / "format-13.tnf"
    path.write_bytes(_sfdu(13, secondary_type=134, data=_data(16)))
    with pytest.raises(TRK234Error, match="does not match format"):
        read_tnf(path)


def test_reader_rejects_bad_observation_count_and_bounds(tmp_path: Path):
    path = tmp_path / "bad_count.tnf"
    data = bytearray(_data(16))
    data[28:30] = (3).to_bytes(2, "big")
    path.write_bytes(_sfdu(16, data=data))
    with pytest.raises(TRK234Error, match="observation count"):
        read_tnf(path, format_codes=[16])

    two = tmp_path / "two.tnf"
    two.write_bytes(_sfdu(6) + _sfdu(6))
    with pytest.raises(TRK234Error, match="max_sfdus"):
        read_tnf(two, max_sfdus=1)
    with pytest.raises(TRK234Error, match="positive integer"):
        read_tnf(two, max_sfdus=0)
    with pytest.raises(TRK234Error, match="format_codes"):
        read_tnf(two, format_codes=[18])


def test_time_tag_rejects_nonleap_day_and_unrepresentable_leap_second():
    assert _time_tag(2024, 366, 86399.999999).year == 2024
    with pytest.raises(TRK234Error, match="year/day"):
        _time_tag(2023, 366, 0.0)
    with pytest.raises(TRK234Error, match="seconds-of-day"):
        _time_tag(2024, 365, 86400.0)
    with pytest.raises(TRK234Error, match="seconds-of-day"):
        _time_tag(2024, 1, float("nan"))


def test_reader_preserves_pds4_identity_and_declared_utc_interval(tmp_path: Path):
    data = tmp_path / "example.dat"
    data.write_bytes(_sfdu(16))
    label = data.with_suffix(".xml")
    xml = """<Product_Observational xmlns="http://pds.nasa.gov/pds4/pds/v1">
        <Identification_Area><logical_identifier>urn:example:tnf</logical_identifier></Identification_Area>
        <Observation_Area><Time_Coordinates>
        <start_date_time>2024-02-11T01:00:00.125Z</start_date_time>
        <stop_date_time>2024-02-11T01:00:02Z</stop_date_time>
        </Time_Coordinates></Observation_Area></Product_Observational>"""
    label.write_text(xml)
    doc = read_tnf(data, label_path=label)
    assert doc.product_id == "urn:example:tnf"
    assert doc.declared_start_utc == _time_tag(2024, 42, 3600.125)
    assert doc.declared_stop_utc == _time_tag(2024, 42, 3602.0)
    for invalid in (xml.replace("02Z", "00Z"), xml.replace("02Z", "02"), "<!DOCTYPE a>" + xml, "<a>"):
        label.write_text(invalid)
        with pytest.raises(TRK234Error):
            read_tnf(data, label_path=label)


def test_reader_still_accepts_detached_pds3_labels(tmp_path: Path):
    data = tmp_path / "example.dat"
    data.write_bytes(_sfdu(16))
    label = data.with_suffix(".lbl")
    label.write_text('PRODUCT_ID = "EXAMPLE"\nSTART_TIME = 2024-042T01:00:00\nSTOP_TIME = 2024-042T01:00:02\n')
    doc = read_tnf(data, label_path=label)
    assert doc.product_id == "EXAMPLE"
    assert doc.declared_start_utc == _time_tag(2024, 42, 3600.0)
    assert doc.declared_stop_utc == _time_tag(2024, 42, 3602.0)


def test_tnf_quality_projection_keeps_first_phase_and_other_formats(tmp_path: Path):
    data = bytearray(_data(1))
    struct.pack_into(">f", data, 172, 1.625)
    path = tmp_path / "projection.tnf"
    path.write_bytes(_sfdu(1, data=bytes(data)) + _sfdu(16) + _sfdu(1))
    full = read_tnf(path)
    projected = read_tnf(path, first_downlink_phase_only=True)
    assert full.format_counts == projected.format_counts == {1: 2, 16: 1}
    assert projected.sha256 == full.sha256
    assert projected.records == tuple(r for r in full.records if r.format_code != 1 or r.sample_index == 0)
    assert projected.observation_counts == {1: 2, 16: 2}
    assert projected.records[0].to_dict()["doppler_noise_hz"] == 1.625
    assert "doppler_noise_hz" not in projected.records[1].to_dict()
    assert projected.audit()["passed"]
    with pytest.raises(TRK234Error, match="boolean"):
        read_tnf(path, first_downlink_phase_only="yes")


def test_two_way_quality_matches_exact_count_support_and_link(tmp_path):
    from dataclasses import replace
    from datetime import timedelta

    from sim.estimation import TwoWayDopplerQualityIndex, read_mro_odf
    from sim.tests.test_mro_odf import _fixture as make_odf

    record = read_mro_odf(make_odf(tmp_path)[0]).records[0]
    record = replace(record, transmitting_station_id=record.receiving_station_id)
    sample = read_tnf(_fixture(tmp_path, (1,))).records[0]
    start, _ = record.doppler_interval_utc()
    metadata = replace(
        sample.metadata, spacecraft_id=record.spacecraft_id, block_epoch_utc=start,
        downlink_station_id=record.receiving_station_id, predicts_mode=2,
        predicts_uplink_station=record.receiving_station_id, uplink_band=record.uplink_band_id,
        carrier_lock_status=4, fts_valid=1,
    )
    first = replace(sample, metadata=metadata, doppler_pseudo_residual_hz=-4, doppler_noise_hz=0.2)
    later = replace(first, metadata=replace(metadata, block_epoch_utc=start + timedelta(seconds=1)),
                    source_offset=378, doppler_pseudo_residual_hz=2)
    block = [record, replace(record, source_record=500, epoch_utc=record.epoch_utc + timedelta(seconds=1))]
    idx = TwoWayDopplerQualityIndex([later, first, replace(first, sample_index=1)])
    good = idx.assess(block, median_limit_hz=3)
    assert good.accepted and good.median_absolute_residual_hz == 3
    assert good.maximum_absolute_residual_hz == 4 and good.median_noise_hz == 0.2
    assert good.tnf_offsets == (0, 378)
    assert idx.assess(block, median_limit_hz=2.99).flags == ("station_residual",)
    for field in ("spacecraft_id", "downlink_station_id", "predicts_mode", "predicts_uplink_station", "uplink_band"):
        wrong = replace(first, metadata=replace(metadata, **{field: 88}))
        result = TwoWayDopplerQualityIndex([wrong, later]).assess(block, median_limit_hz=10)
        assert result.flags == ("missing_match",)
        assert result.tnf_offsets == (None, 378) and result.median_absolute_residual_hz is None
    shifted = replace(first, metadata=replace(metadata, block_epoch_utc=record.epoch_utc))
    assert not TwoWayDopplerQualityIndex([shifted, later]).assess(block, median_limit_hz=10).accepted
    duplicate = TwoWayDopplerQualityIndex([first, first, later]).assess(block, median_limit_hz=10)
    assert duplicate.flags == ("ambiguous_match",)
    bad = replace(first, metadata=replace(metadata, carrier_lock_status=0, fts_valid=0),
                  doppler_pseudo_residual_hz=float("nan"))
    result = TwoWayDopplerQualityIndex([bad, later]).assess(block, median_limit_hz=10)
    assert result.flags == ("carrier_lock", "timing", "missing_residual")
    assert result.median_absolute_residual_hz is None
    with pytest.raises(ValueError, match="limit"):
        idx.assess(block, median_limit_hz=0)
    with pytest.raises(ValueError, match="one-second"):
        idx.assess([replace(record, compression_interval_s=60)], median_limit_hz=1)
    with pytest.raises(ValueError, match="contiguous"):
        idx.assess([record, replace(block[1], data_validity_indicator=1)], median_limit_hz=1)


@pytest.mark.parametrize("formats", [None, (), (1,), (1, 16)])
@pytest.mark.parametrize("first_only", [True, False])
def test_scan_tnf_matches_document_without_buffering_file(tmp_path, monkeypatch, formats, first_only):
    from sim.estimation import scan_tnf

    path = _fixture(tmp_path)
    options = dict(format_codes=formats, first_downlink_phase_only=first_only)
    doc = read_tnf(path, **options)
    monkeypatch.setattr(Path, "read_bytes", lambda _: pytest.fail("whole-file read"))
    rows = []
    assert scan_tnf(path, rows.append, **options) == doc.summary()
    assert tuple(rows) == doc.records


def test_scan_tnf_hashes_long_record_padding_and_checks_tail(tmp_path):
    import hashlib

    from sim.estimation import scan_tnf

    block = bytearray(_sfdu(1) + bytes(200000))
    block[12:20] = (len(block) - 20).to_bytes(8, "big")
    path = tmp_path / "data.tnf"
    raw = block + _sfdu(16)
    path.write_bytes(raw)
    rows = []
    summary = scan_tnf(path, rows.append)
    assert summary["sha256"] == hashlib.sha256(raw).hexdigest()
    assert rows[0].raw_sfdu_sha256 == hashlib.sha256(block).hexdigest()
    assert rows[-1].source_offset == len(block)
    path.write_bytes(raw + b"bad")
    with pytest.raises(TRK234Error, match="Trailing bytes"):
        scan_tnf(path, rows.append, format_codes=())
    with pytest.raises(TRK234Error, match="max_sfdus"):
        scan_tnf(path, rows.append, max_sfdus=1)
    with pytest.raises(TRK234Error, match="callable"):
        scan_tnf(path, None)


def test_scan_tnf_propagates_visitor_exception(tmp_path):
    from sim.estimation import scan_tnf

    def stop(record):
        raise RuntimeError("stopped by consumer")

    with pytest.raises(RuntimeError, match="stopped by consumer"):
        scan_tnf(_fixture(tmp_path), stop)
