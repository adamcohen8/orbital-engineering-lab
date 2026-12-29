from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from sim.ccsds import compare_odm, compare_oem
from sim.core.models import Command, StateTruth
from sim.data_io.api import convert, encode_data, read_data
from sim.data_io.attitude import parse_adm
from sim.data_io.catalog import encode_catalog, from_gp_fields, parse_catalog, propagate_catalog, read_catalog
from sim.data_io.common import publish, strict_json, xml_root
from sim.data_io.contracts import AttitudeHistory, DataIOError, Trajectory
from sim.data_io.navigation import encode_navigation, oem_from_trajectory, parse_navigation, read_navigation
from sim.data_io.precise import encode_sp3, read_sp3
from sim.data_io.registry import capability_catalog
from sim.data_io.rinex import encode_rinex, parse_rinex
from sim.data_io.tabular import trajectory_document, trajectory_from_document
from sim.data_io.time import parse_time
from sim.data_io.tracking import encode_tracking, parse_tracking, read_tracking
from sim.data_io.trajectory import TrajectorySampler, transform_trajectory
from sim.dynamics.ephemeris_replay import PrescribedTrajectoryDynamics

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "sim/interchange/examples"


@pytest.fixture
def trajectory():
    return Trajectory(
        "SAT",
        "EARTH",
        "EME2000",
        parse_time("2024-01-01T00:00:00"),
        [0, 30, 60],
        [[7000, 0, 0, 0, 7.5, 0], [7000, 225, 0, 0, 7.5, 0], [7000, 450, 0, 0, 7.5, 0]],
    )


@pytest.fixture
def attitude(trajectory):
    angle = np.array([0, 0.2, 0.4])
    q = np.column_stack((np.cos(angle / 2), np.zeros((3, 2)), np.sin(angle / 2)))
    return AttitudeHistory(
        "SAT", "EME2000", "SC_BODY_1", trajectory.epoch, trajectory.times_s, q, np.tile([0, 0, 0.2 / 30], (3, 1))
    )


@pytest.mark.parametrize(
    "format", ["trajectory-json", "trajectory-csv", "trajectory-parquet", "oem-kvn", "oem-xml", "stk-ephemeris"]
)
def test_trajectory_sample_roundtrips(tmp_path, trajectory, format):
    if format.endswith("parquet"):
        pytest.importorskip("pyarrow")
    raw, extra = encode_data(trajectory, format=format)
    path = tmp_path / "input"
    publish(path, raw, receipt=extra)
    result = read_data(path, format=format, options={"object_id": "SAT"})
    if format.startswith("oem"):
        from sim.data_io.navigation import trajectory_from_oem

        result = trajectory_from_oem(result)
    np.testing.assert_allclose(result.states, trajectory.states, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(result.times_s, trajectory.times_s)
    assert result.frame == trajectory.frame
    assert result.epoch.tai_seconds == trajectory.epoch.tai_seconds


@pytest.mark.parametrize("format", ["trajectory-csv", "trajectory-parquet"])
def test_trajectory_table_preserves_float_bits_and_owned_buffers(tmp_path, trajectory, format):
    if format.endswith("parquet"):
        pytest.importorskip("pyarrow")
    states = trajectory.states.copy()
    states[1] = [-0.0, np.nextafter(1.0, 2.0), 0.125, -1e-250, 7.5, 1e-250]
    original = replace(trajectory, times_s=[-0.0, 0.125, 2.5], states=states)
    raw, receipt = encode_data(original, format=format)
    path = tmp_path / "history"
    publish(path, raw, receipt=receipt)
    decoded = read_data(path, format=format)

    for actual, expected in ((decoded.times_s, original.times_s), (decoded.states, original.states)):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.flags.c_contiguous and actual.flags.owndata and not actual.flags.writeable
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize(
    ("sample", "message"),
    [("0,7000", "strictly increasing"), ("30,nan", "PV states requires finite values")],
)
def test_csv_numeric_array_still_validates_times_and_states(tmp_path, trajectory, sample, message):
    raw, receipt = encode_data(trajectory, format="trajectory-csv")
    path = tmp_path / "history.csv"
    path.write_bytes(raw.replace(b"30,7000", sample.encode()))
    with pytest.raises(DataIOError, match=message):
        read_data(path, format="trajectory-csv", options={"context": receipt["trajectory_context"]})


def test_stk_planet_fixed_axes_are_not_terrestrial(tmp_path, trajectory):
    fixed = replace(trajectory, frame="ITRF")
    raw, _ = encode_data(fixed, format="stk-ephemeris")
    path = tmp_path / "planet.e"
    path.write_bytes(raw.replace(b"CentralBody Earth", b"CentralBody Mars"))
    with pytest.raises(DataIOError, match="ITRF only for Earth"):
        read_data(path, format="stk-ephemeris", options={"object_id": "SAT"})
    with pytest.raises(DataIOError, match="ITRF only for Earth"):
        encode_data(replace(fixed, center="MARS"), format="stk-ephemeris")


def test_trajectory_contract_wraps_malformed_times_and_missing_fields(trajectory):
    with pytest.raises(DataIOError, match="Sample times must be numeric"):
        Trajectory(
            trajectory.object_id,
            trajectory.center,
            trajectory.frame,
            trajectory.epoch,
            [0.0, "bad"],
            trajectory.states,
        )
    with pytest.raises(DataIOError, match="Sample times must be numeric"):
        Trajectory(
            trajectory.object_id,
            trajectory.center,
            trajectory.frame,
            trajectory.epoch,
            [0.0, 10**1000],
            trajectory.states,
        )

    document = {
        "schema": "oel.trajectory.v1",
        "object_id": trajectory.object_id,
        "center": trajectory.center,
        "frame": trajectory.frame,
        "epoch": trajectory_document(trajectory)["epoch"],
        "time_system": "UTC",
        "time_basis": "elapsed_TAI_SI_seconds",
        "units": ["km"] * 3 + ["km/s"] * 3,
        "times_s": trajectory.times_s.tolist(),
    }
    with pytest.raises(DataIOError, match="missing required fields"):
        trajectory_from_document(document)


@pytest.mark.parametrize("format", ["oem-xml", "opm-xml", "omm-xml"])
def test_existing_officially_cross_read_profiles_preserve_semantics_in_xml(format):
    names = {
        "oem-xml": "ccsds_502_0_b_3_g13_covariance_excerpt.oem",
        "opm-xml": "oel_earth_eme2000_utc_v3.opm",
        "omm-xml": "oel_sgp4_mean_elements_v3.omm",
    }
    filename = EXAMPLES / names[format]
    if not filename.exists() and format == "opm-xml":
        filename = next(EXAMPLES.glob("*.opm"))
    original = read_navigation(filename, format=format.replace("xml", "kvn"))
    encoded = encode_navigation(original, format=format)
    recovered = parse_navigation(encoded.decode(), format=format)
    compare = compare_oem if format.startswith("oem") else compare_odm
    assert compare(original, recovered)["status"] == "equivalent"


@pytest.mark.parametrize("name", ["oel_earth_eme2000_utc_v3.opm", "oel_sgp4_mean_elements_v3.omm"])
def test_odm_user_defined_units_survive_xml_and_gp_exchange(name):
    family = name[-3:]
    text = (EXAMPLES / name).read_text(encoding="utf-8") + "\nUSER_DEFINED_DISTANCE = 2.1 [m]\n"
    original = parse_navigation(text, format=family + "-kvn")
    xml = encode_navigation(original, format=family + "-xml").decode()
    recovered = parse_navigation(xml, format=family + "-xml")
    assert recovered.units["USER_DEFINED_DISTANCE"] == "m"
    assert "USER_DEFINED_SOURCE_NOTE" not in recovered.units
    assert compare_odm(original, recovered)["status"] == "equivalent"
    if family == "omm":
        records = parse_catalog(text, format="omm-kvn")
        gp = encode_catalog(records, format="gp-json").decode()
        kvn = encode_catalog(parse_catalog(gp, format="gp-json"), format="omm-kvn").decode()
        assert "USER_DEFINED_DISTANCE = 2.1 [m]" in kvn


@pytest.mark.parametrize("format", ["opm-kvn", "opm-xml"])
def test_opm_maneuver_mapping_order_does_not_change_record_boundaries(format):
    original = read_navigation(EXAMPLES / "oel_earth_eme2000_utc_v3.opm", format="opm-kvn")
    first = dict(sorted(original.maneuvers[0].items()))
    second = dict(reversed(first.items()))
    second["MAN_EPOCH_IGNITION"] = "2024-01-01T02:00:00"
    second["MAN_DURATION"] = "20"
    # Only the first maneuver includes explicit units.
    message = replace(original, maneuvers=(first, second))
    recovered = parse_navigation(encode_navigation(message, format=format).decode(), format=format)
    assert recovered.maneuvers == message.maneuvers
    assert recovered.units == message.units
    assert all(next(iter(maneuver)) == "MAN_EPOCH_IGNITION" for maneuver in recovered.maneuvers)


@pytest.mark.parametrize(
    "name, key", [("oel_earth_eme2000_utc_v3.opm", "X"), ("oel_sgp4_mean_elements_v3.omm", "MEAN_MOTION")]
)
@pytest.mark.parametrize("version", ["2.0", "3.0"])
@pytest.mark.parametrize("separator", ["\v", "\x85", "\u2028"])
def test_odm_kvn_rejects_state_hidden_in_comment(name, key, version, separator):
    raw = (EXAMPLES / name).read_text().replace("_VERS = 3.0", f"_VERS = {version}")
    raw = raw.replace("MESSAGE_ID =", "COMMENT")
    format = name[-3:] + "-kvn"
    assert parse_navigation(raw.replace("\n", "\r\n"), format=format).metadata.object_id == "2024-001A"
    hidden = raw.replace(f"\n{key} = ", f"\nCOMMENT omit{separator}{key} = ", 1)
    with pytest.raises(ValueError, match="line breaks"):
        parse_navigation(hidden, format=format)


def test_opm_xml_comment_cannot_supply_missing_state_component(tmp_path):
    original = read_navigation(EXAMPLES / "oel_earth_eme2000_utc_v3.opm", format="opm-kvn")
    root = xml_root(encode_navigation(original, format="opm-xml").decode())
    state = root.find(".//stateVector")
    state.remove(state.find("X"))
    comment = ET.Element("COMMENT")
    comment.text = "ignore\nX = 9999 [km]"
    root.find(".//data").insert(0, comment)
    source = tmp_path / "state.xml"
    source.write_bytes(ET.tostring(root))
    with pytest.raises(DataIOError, match="Multiline"):
        read_data(source, format="opm-xml")


@pytest.mark.parametrize("attribute", ["version", "units", "parameter"])
def test_opm_xml_attributes_cannot_supply_extra_kvn_records(attribute):
    original = read_navigation(EXAMPLES / "oel_earth_eme2000_utc_v3.opm", format="opm-kvn")
    xml = encode_navigation(original, format="opm-xml").decode()
    marker = f'{attribute}="'
    assert marker in xml
    xml = xml.replace(marker, marker + "value&#10;COMMENT ignored", 1)
    with pytest.raises(DataIOError, match="Multiline"):
        parse_navigation(xml, format="opm-xml")


def test_tdm_io_roundtrips_compact_maximum_length_assignments():
    source = ROOT / "examples/tracking_od/public_reduced_geometric_azel_range.tdm"
    raw = source.read_text().replace("ORIGINATOR = OEL", "ORIGINATOR=" + "x" * 243)
    raw = raw.replace("PARTICIPANT_1 = OEL-STATION", "PARTICIPANT_1=" + "s" * 240)
    original = parse_navigation(raw, format="tdm-kvn")
    xml = encode_navigation(original, format="tdm-xml")
    recovered = parse_navigation(xml.decode(), format="tdm-xml")
    assert recovered.header == original.header
    assert recovered.segments == original.segments

    # Native tracking keeps one document-wide list of comments.
    native = parse_tracking(raw)
    encoded = encode_tracking(native, format="tdm-kvn").decode()
    assert parse_tracking(encoded) == native
    reduced = parse_navigation(encoded, format="tdm-kvn")
    assert reduced.header == original.header
    assert reduced.segments[0].metadata == original.segments[0].metadata
    assert reduced.segments[0].observations == original.segments[0].observations


def test_reduced_tdm_xml_preserves_comments_in_their_own_sections():
    source = ROOT / "examples/tracking_od/public_reduced_geometric_azel_range.tdm"
    raw = source.read_text().replace("CREATION_DATE =", "COMMENT\nCOMMENT rate = 12 [km]\nCREATION_DATE =")
    raw = raw.replace("DATA_START\n", "DATA_START\nCOMMENT RANGE = ignored\n")
    raw += raw[raw.index("META_START"):].replace("OEL-STATION", "SECOND").replace("RANGE = ignored", "other")
    original = parse_navigation(raw, format="tdm-kvn")
    xml = encode_navigation(original, format="tdm-xml").decode()
    recovered = parse_navigation(xml, format="tdm-xml")
    assert recovered.header_comments == original.header_comments
    assert recovered.segments == original.segments


@pytest.mark.parametrize("separator", ["\n", "\r", "\x85", "\u2028", "\u2029"])
def test_tdm_xml_comment_cannot_supply_an_observation(tmp_path, separator):
    source = ROOT / "examples/tracking_od/public_reduced_geometric_azel_range.tdm"
    original = read_data(source, format="tdm-kvn")
    root = xml_root(encode_tracking(original, format="tdm-xml").decode())
    node = root.find(".//data")[2]
    node.clear()
    node.tag = "COMMENT"
    node.text = f"ignore{separator}RANGE = 2000-01-01T12:00:00Z 2222.0"
    path = tmp_path / "tracking.xml"
    path.write_text(ET.tostring(root, encoding="unicode").replace("\r", "&#13;"))
    with pytest.raises(DataIOError, match="Multiline"):
        read_data(path, format="tdm-xml")
    with pytest.raises(DataIOError, match="Multiline"):
        parse_navigation(path.read_text(), format="tdm-xml")


def test_oem_xml_preserves_comments_and_rejects_unknown_structure():
    message = read_navigation(EXAMPLES / "oel_earth_eme2000_utc_v3.oem", format="oem-kvn")
    xml = encode_navigation(message, format="oem-xml").decode()
    result = parse_navigation(xml, format="oem-xml")
    assert result.header.comments == message.header.comments
    assert result.segments[0].comments == message.segments[0].comments
    with pytest.raises(DataIOError, match="Unsupported XML"):
        parse_navigation(xml.replace("</metadata>", "<UNKNOWN>1</UNKNOWN></metadata>"), format="oem-xml")


def test_oem_xml_keeps_classification_in_header_order():
    message = read_navigation(EXAMPLES / "oel_earth_eme2000_utc_v3.oem", format="oem-kvn")
    marked = replace(message, header=replace(message.header, classification="TEST"))
    xml = encode_navigation(marked, format="oem-xml").decode()
    assert xml.index("<CLASSIFICATION>TEST") < xml.index("<CREATION_DATE>")
    assert parse_navigation(xml, format="oem-xml").header == marked.header


def test_oem_trajectory_import_retains_interpolation_contract_without_sampling():
    from sim.data_io.navigation import trajectory_from_oem

    message = read_navigation(EXAMPLES / "oel_earth_eme2000_utc_v3.oem", format="oem-kvn")
    message = replace(
        message,
        segments=(
            replace(
                message.segments[0],
                metadata=replace(
                    message.segments[0].metadata,
                    interpolation="HERMITE",
                    interpolation_degree=2,
                ),
            ),
        ),
    )

    result = trajectory_from_oem(message)

    assert result.metadata["interpolation"] == "HERMITE"
    assert result.metadata["interpolation_degree"] == 2
    assert result.metadata["interpolation_applied"] is False


def test_oem_v2_is_explicitly_supported_without_v3_field_loss(trajectory):
    message = oem_from_trajectory(trajectory)
    raw = encode_navigation(message, format="oem-kvn", version="2.0")
    assert raw.startswith(b"CCSDS_OEM_VERS = 2.0")
    assert len(parse_navigation(raw.decode(), format="oem-kvn").segments[0].states) == 3
    with pytest.raises(DataIOError):
        encode_navigation(
            replace(message, header=replace(message.header, message_id="v3")), format="oem-kvn", version="2.0"
        )


@pytest.mark.parametrize("family", ["oem", "opm", "omm"])
def test_odm_v2_checks_header_fields_independently_of_spacing_and_comments(family):
    raw = next(EXAMPLES.glob("oel_*v3." + family)).read_text(encoding="utf-8")
    legacy = "\n".join(line for line in raw.splitlines() if not line.startswith("MESSAGE_ID"))
    legacy = legacy.replace("VERS = 3.0", "VERS = 2.0")
    for text in (legacy.replace("VERS =", "VERS    ="), legacy.replace("COMMENT ", "COMMENT No MESSAGE_ID. ")):
        parsed = parse_navigation(text, format=family + "-kvn")
        assert parsed.header.message_id is None
    extra = legacy.replace("CREATION_DATE =", "CLASSIFICATION   = TEST\nCREATION_DATE =")
    with pytest.raises(DataIOError, match="version 3 header"):
        parse_navigation(extra, format=family + "-kvn")


def test_covariance_correlation_survives_json_csv_and_oem(tmp_path, trajectory):
    matrix = np.eye(6) * 1e-6
    matrix[0, 3] = matrix[3, 0] = 2e-7
    trajectory = replace(trajectory, covariance_times_s=[0, 60], covariances=[matrix, matrix * 2])
    for format in ("trajectory-json", "trajectory-csv", "oem-kvn", "oem-xml"):
        raw, extra = encode_data(trajectory, format=format)
        path = tmp_path / format
        publish(path, raw, receipt=extra)
        result = read_data(path, format=format)
        if format.startswith("oem"):
            from sim.data_io.navigation import trajectory_from_oem

            result = trajectory_from_oem(result)
        np.testing.assert_array_equal(result.covariances, trajectory.covariances)
    with pytest.raises(DataIOError, match="covariance"):
        encode_data(trajectory, format="stk-ephemeris")


def test_trajectory_covariances_use_individual_scales_and_report_first_failure(trajectory):
    matrices = np.stack([np.eye(6) * 1e12, np.eye(6), np.eye(6) * 1e-16])
    matrices[1, 0, 0] = -1e-12
    matrices[2, 0, 1] = 1e-28
    accepted = replace(trajectory, covariance_times_s=trajectory.times_s, covariances=matrices)
    assert accepted.covariances.tobytes() == matrices.tobytes()
    assert not accepted.covariances.flags.writeable

    matrices[1, 0, 0] = -2e-12
    matrices[2, 0, 1] = 2e-28
    with pytest.raises(DataIOError, match="positive semidefinite"):
        replace(trajectory, covariance_times_s=trajectory.times_s, covariances=matrices)
    matrices[1, 0, 0] = 0.0
    with pytest.raises(DataIOError, match="symmetric"):
        replace(trajectory, covariance_times_s=trajectory.times_s, covariances=matrices)


def test_gp_catalog_handles_large_ids_and_fails_unrepresentable_tle(tmp_path):
    record = read_catalog(EXAMPLES / "oel_sgp4_mean_elements_v3.omm", format="omm-kvn")[0]
    fields = {**record.fields, "NORAD_CAT_ID": "123456789"}
    record = from_gp_fields(fields)
    for fmt in ("gp-json", "gp-csv", "omm-kvn", "omm-xml"):
        raw = encode_catalog([record], format=fmt)
        path = tmp_path / fmt
        path.write_bytes(raw)
        parsed = read_catalog(path, format=fmt)[0]
        assert parsed.elements.norad_number == "123456789"
        assert parsed.elements.mean_motion_rev_per_day == record.elements.mean_motion_rev_per_day
    with pytest.raises(DataIOError, match="five-digit"):
        encode_catalog([record], format="tle")


def test_gp_csv_roundtrip_preserves_optional_fields_per_record(tmp_path):
    full = read_catalog(EXAMPLES / "oel_sgp4_mean_elements_v3.omm", format="omm-kvn")[0]
    omitted = {"BSTAR", "ELEMENT_SET_NO", "GM", "MEAN_MOTION_DDOT", "MEAN_MOTION_DOT", "NORAD_CAT_ID", "REV_AT_EPOCH"}
    fields = {key: value for key, value in full.fields.items() if key not in omitted}
    sparse = from_gp_fields({**fields, "OBJECT_ID": "2024-002A"})
    source = tmp_path / "catalog.json"
    source.write_bytes(encode_catalog([full, sparse], format="gp-json"))
    output = tmp_path / "catalog.csv"

    convert(source, output, input_format="gp-json", output_format="gp-csv")
    recovered = read_catalog(output, format="gp-csv")

    assert [record.object_id for record in recovered] == [full.object_id, sparse.object_id]
    assert [record.elements for record in recovered] == [full.elements, sparse.elements]
    assert not omitted.intersection(recovered[1].fields)


@pytest.mark.parametrize(("mean_motion", "bstar"), [("", ""), ("15.25", "invalid")])
def test_gp_csv_rejects_invalid_required_or_supplied_numbers(mean_motion, bstar):
    raw = (
        "OBJECT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,BSTAR\n"
        f"2024-001A,2024-01-01T00:00:00Z,{mean_motion},0.001,51.6,22.5,10,30,{bstar}\n"
    )
    with pytest.raises(DataIOError, match="Invalid GP mean elements"):
        parse_catalog(raw, format="gp-csv")


def test_gp_provider_defaults_are_named_and_mean_elements_reach_ogp():
    record = read_catalog(EXAMPLES / "oel_sgp4_mean_elements_v3.omm", format="omm-kvn")[0]
    fields = {
        k: v
        for k, v in record.fields.items()
        if k not in {"CENTER_NAME", "REF_FRAME", "TIME_SYSTEM", "MEAN_ELEMENT_THEORY"}
    }
    with pytest.raises(DataIOError, match="Missing OMM"):
        from_gp_fields(fields, provider_profile="generic-omm")
    result = propagate_catalog(from_gp_fields(fields), start_epoch=fields["EPOCH"], duration_s=120, step_s=60)
    assert result.frame == "TEME" and result.states.shape == (3, 6)
    assert np.linalg.norm(result.states[0, :3]) > 6000


def test_gp_history_preserves_elapsed_offsets_finer_than_a_julian_date_ulp():
    from sim.dynamics.orbit.ogp import ogp_propagate_teme

    record = read_catalog(EXAMPLES / "oel_sgp4_mean_elements_v3.omm", format="omm-kvn")[0]
    result = propagate_catalog(record, start_epoch=record.fields["EPOCH"], duration_s=0.0001, step_s=0.00001)
    reference = [ogp_propagate_teme(record.elements, t / 60.0, backend="python") for t in result.times_s]

    assert np.all(np.linalg.norm(np.diff(result.states[:, :3], axis=0), axis=1) > 0.0)
    np.testing.assert_allclose(result.states[:, :3], [state.position_teme_km for state in reference], rtol=0, atol=1e-9)
    np.testing.assert_allclose(result.states[:, 3:], [state.velocity_teme_km_s for state in reference], rtol=0, atol=1e-12)
    with pytest.raises(DataIOError, match="sample limit"):
        propagate_catalog(record, start_epoch=record.fields["EPOCH"], duration_s=1e300, step_s=1e-300)


def test_tle_output_cross_reads_with_independent_sgp4(tmp_path):
    from sgp4.api import Satrec

    record = read_catalog(EXAMPLES / "oel_sgp4_mean_elements_v3.omm", format="omm-kvn")[0]
    path = tmp_path / "encoded.tle"
    path.write_bytes(encode_catalog([record], format="tle"))
    reparsed = read_catalog(path, format="tle")[0]
    sat = Satrec.twoline2rv(*path.read_text().splitlines())
    error, position, velocity = sat.sgp4(reparsed.elements.epoch_jd_utc, 0)
    assert error == 0
    from sim.dynamics.orbit.ogp import ogp_propagate_teme

    state = ogp_propagate_teme(reparsed.elements, 0, backend="python")
    # The independent library and OEL's qualified reference differ at the
    # millimetre level; encoding parity is separately tested with identical elements.
    np.testing.assert_allclose(state.position_teme_km, position, atol=5e-6, rtol=0)
    np.testing.assert_allclose(state.velocity_teme_km_s, velocity, atol=5e-9, rtol=0)


def test_tle_export_wraps_quantized_periodic_angles(tmp_path):
    sgp4_api = pytest.importorskip("sgp4.api")
    record = read_catalog(EXAMPLES / "oel_sgp4_mean_elements_v3.omm", format="omm-kvn")[0]
    angles = {key: 359.99999 for key in ("RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY")}
    record = from_gp_fields({**record.fields, **angles})
    path = tmp_path / "wrapped.tle"
    path.write_bytes(encode_catalog([record], format="tle"))

    recovered = read_catalog(path, format="tle")[0]
    assert all(recovered.fields[key] == 0.0 for key in angles)
    sat = sgp4_api.Satrec.twoline2rv(*path.read_text().splitlines())
    assert (sat.nodeo, sat.argpo, sat.mo) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("year", [2023, 2024])
def test_tle_export_carries_rounded_epoch_into_the_next_year(year):
    sgp4_api = pytest.importorskip("sgp4.api")
    template = read_catalog(EXAMPLES / "oel_sgp4_mean_elements_v3.omm", format="omm-kvn")[0]
    record = from_gp_fields({**template.fields, "EPOCH": f"{year}-12-31T23:59:59.999800Z"})
    raw = encode_catalog([record], format="tle").decode()

    assert parse_catalog(raw, format="tle")[0].fields["EPOCH"] == f"{year + 1}-01-01T00:00:00Z"
    sat = sgp4_api.Satrec.twoline2rv(*raw.splitlines())
    assert (sat.epochyr, sat.epochdays) == ((year + 1) % 100, 1.0)


def test_tle_export_rejects_epoch_rounded_past_the_valid_year_window():
    pytest.importorskip("sgp4.api")
    from sim.dynamics.orbit.epoch import datetime_to_julian_date

    template = read_catalog(EXAMPLES / "oel_sgp4_mean_elements_v3.omm", format="omm-kvn")[0]
    epoch = datetime_to_julian_date(datetime(2056, 12, 31, 23, 59, 59, 999800, tzinfo=timezone.utc))
    record = replace(template, elements=replace(template.elements, epoch_jd_utc=epoch))
    with pytest.raises(DataIOError, match="Rounded epoch is outside"):
        encode_catalog([record], format="tle")


@pytest.mark.parametrize("format", ["aem-kvn", "stk-attitude"])
def test_attitude_quaternion_direction_and_rate_units(tmp_path, attitude, format):
    raw, _ = encode_data(attitude, format=format)
    if format == "stk-attitude":
        # Independent of our reader: STK specifies degrees/second in .a files.
        assert float(raw.decode().splitlines()[-2].split()[-1]) == pytest.approx(
            np.rad2deg(attitude.rates_rad_s[-1, 2])
        )
    path = tmp_path / "attitude"
    path.write_bytes(raw)
    parsed = read_data(path, format=format, options={"object_id": "SAT"})
    np.testing.assert_allclose(parsed.quaternions, attitude.quaternions, atol=1e-14)
    np.testing.assert_allclose(parsed.rates_rad_s, attitude.rates_rad_s, atol=1e-14)
    from sim.utils.quaternion import quaternion_to_dcm_bn

    mapped = quaternion_to_dcm_bn(parsed.quaternions[-1]) @ np.array([1, 0, 0])
    np.testing.assert_allclose(mapped, [np.cos(0.4), -np.sin(0.4), 0], atol=1e-14)


def test_apm_requires_an_exact_sample(attitude):
    with pytest.raises(DataIOError, match="exactly one"):
        encode_data(attitude, format="apm-kvn")
    raw, _ = encode_data(attitude, format="apm-kvn", options={"sample_index": 2})
    parsed = parse_adm(raw.decode(), kind="apm")
    np.testing.assert_allclose(parsed.quaternions[0], attitude.quaternions[-1])
    assert parsed.epoch.tai_seconds == attitude.epoch.tai_seconds + 60


def test_apm_rejects_quaternion_and_rate_fields_outside_their_blocks(attitude):
    raw, _ = encode_data(attitude, format="apm-kvn", options={"sample_index": 2})
    text = raw.decode()
    quat_line = "Q1 = 0"
    moved_quat = text.replace(quat_line, "", 1).replace("QUAT_STOP", f"QUAT_STOP\n{quat_line}", 1)
    with pytest.raises(DataIOError, match="quaternion components belong inside"):
        parse_adm(moved_quat, kind="apm")

    raw, _ = encode_data(attitude, format="apm-kvn", options={"sample_index": 2})
    text = raw.decode()
    rate_line = "ANGVEL_X = "
    rate_start = text.index(rate_line)
    rate_end = text.index("\n", rate_start)
    rate_assignment = text[rate_start:rate_end]
    moved_rate = text[:rate_start] + text[rate_end + 1 :]
    moved_rate = moved_rate.replace("ANGVEL_STOP", f"ANGVEL_STOP\n{rate_assignment}", 1)
    with pytest.raises(DataIOError, match="angular velocity fields belong inside"):
        parse_adm(moved_rate, kind="apm")


def test_attitude_readers_wrap_malformed_numeric_fields(tmp_path, attitude):
    raw, _ = encode_data(attitude, format="apm-kvn", options={"sample_index": 2})
    with pytest.raises(DataIOError, match="ADM quaternion and angular-rate"):
        parse_adm(raw.decode().replace("Q1 = 0", "Q1 = bad"), kind="apm")

    path = tmp_path / "bad-attitude.a"
    path.write_text(
        "\n".join(
            [
                "stk.v.12.0",
                "BEGIN Attitude",
                "NumberOfAttitudePoints 1",
                "ScenarioEpoch 01 Jan 2024 00:00:00.000000",
                "CentralBody Earth",
                "CoordinateAxes J2000",
                "AttitudeTimeQuaternions",
                "0 bad 0 0 1",
                "END Attitude",
            ]
        )
        + "\n"
    )
    with pytest.raises(DataIOError, match="STK attitude rows"):
        read_data(path, format="stk-attitude", options={"object_id": "SAT"})


def test_opm_profile_frame_and_center_matching_is_case_insensitive():
    from sim.data_io.api import as_trajectory

    message = read_navigation(EXAMPLES / "oel_earth_eme2000_utc_v3.opm", format="opm-kvn")
    message = replace(
        message,
        metadata=replace(message.metadata, center_name="earth", ref_frame="eme2000"),
        covariance=replace(message.covariance, ref_frame="eme2000") if message.covariance else None,
    )

    result = as_trajectory(message)

    assert result.center == "earth"
    assert result.frame == "eme2000"


@pytest.mark.parametrize("time_system", ["utc", "gps", "tai"])
def test_sp3_velocity_units_and_clock_zero_roundtrip(tmp_path, trajectory, time_system):
    fixed = replace(
        trajectory,
        frame="ITRF",
        metadata={"sp3_clock_records": [{"clock_microseconds": 0, "clock_rate_1e4_microseconds_s": 0}] * 3},
    )
    path = tmp_path / "orbit.sp3"
    path.write_bytes(encode_sp3(fixed, satellite_id="G01", time_system=time_system))
    result = read_sp3(path, frame="ITRF", object_id="G01")
    np.testing.assert_allclose(result.states, fixed.states, atol=1e-8, rtol=0)
    np.testing.assert_array_equal(result.times_s, fixed.times_s)
    assert result.epoch.tai_seconds == fixed.epoch.tai_seconds
    assert result.metadata["sp3_clock_records"][0]["clock_rate_1e4_microseconds_s"] == 0
    assert result.metadata["sp3_time_system"] == time_system.upper()


@pytest.mark.parametrize("clock_sentinels", [("999999", "999999."), ("999999.999999", "999999.9")])
def test_sp3_missing_clock_sentinels_roundtrip_without_becoming_data(tmp_path, trajectory, clock_sentinels):
    raw = encode_sp3(replace(trajectory, frame="ITRF"), satellite_id="G01").decode()
    lines = []
    for line in raw.splitlines():
        if line.startswith("PG01"):
            line = line[:46] + f"{clock_sentinels[0]:>14}" + line[60:]
        elif line.startswith("VG01"):
            line = line[:46] + f"{clock_sentinels[1]:>14}" + line[60:]
        lines.append(line)
    path = tmp_path / "missing-clock.sp3"
    path.write_text("\n".join(lines) + "\n")

    parsed = read_sp3(path, frame="ITRF")

    np.testing.assert_allclose(parsed.states, trajectory.states, atol=1e-8, rtol=0)
    assert all(record["clock_microseconds"] is None for record in parsed.metadata["sp3_clock_records"])
    assert all(record["clock_rate_1e4_microseconds_s"] is None for record in parsed.metadata["sp3_clock_records"])


def test_sp3_explicit_none_clock_fields_roundtrip_to_sentinels(tmp_path, trajectory):
    fixed = replace(
        trajectory,
        frame="ITRF",
        metadata={"sp3_clock_records": [{"clock_microseconds": None, "clock_rate_1e4_microseconds_s": None}] * 3},
    )
    path = tmp_path / "none-clock.sp3"
    path.write_bytes(encode_sp3(fixed, satellite_id="G01"))

    parsed = read_sp3(path, frame="ITRF")

    assert path.read_text().count(f"{999999.999999:14.6f}") == 6
    assert all(record == {"clock_microseconds": None, "clock_rate_1e4_microseconds_s": None} for record in parsed.metadata["sp3_clock_records"])


@pytest.mark.parametrize(
    "records",
    [
        [{"clock_microseconds": 0, "clock_rate_1e4_microseconds_s": 0}] * 2,
        [{"clock_microseconds": 0, "clock_rate_1e4_microseconds_s": 0}] * 4,
        [None] * 3,
        [{"clock_microseconds": float("nan")}] * 3,
        [{"clock_microseconds": float("inf")}] * 3,
        [{"clock_microseconds": 10**400}] * 3,
        [{"clock_microseconds": 999999.999999}] * 3,
        [{"clock_rate_1e4_microseconds_s": 999999.9999989}] * 3,
        [{"unexpected": 0}] * 3,
    ],
)
def test_sp3_clock_records_are_validated_before_fixed_width_encoding(trajectory, records):
    fixed = replace(trajectory, frame="ITRF", metadata={})
    fixed.metadata["sp3_clock_records"] = records
    with pytest.raises(DataIOError, match="SP3 clock"):
        encode_sp3(fixed, satellite_id="G01")


def test_sp3_clock_sentinel_boundaries_preserve_negative_and_non_sentinel_values(tmp_path, trajectory):
    fixed = replace(
        trajectory,
        frame="ITRF",
        metadata={
            "sp3_clock_records": [
                {"clock_microseconds": -999999.999999, "clock_rate_1e4_microseconds_s": 999999.0},
                {"clock_microseconds": 999999.0, "clock_rate_1e4_microseconds_s": -999999.9},
                {"clock_microseconds": 999998.999999, "clock_rate_1e4_microseconds_s": 999998.999999},
            ]
        },
    )
    path = tmp_path / "clock-boundaries.sp3"
    path.write_bytes(encode_sp3(fixed, satellite_id="G01"))

    parsed = read_sp3(path, frame="ITRF")

    assert parsed.metadata["sp3_clock_records"] == fixed.metadata["sp3_clock_records"]


def test_sp3_export_rejects_unsupported_time_system_and_utc_leap_sample(trajectory):
    fixed = replace(
        trajectory,
        frame="ITRF",
        epoch=parse_time("2016-12-31T23:59:59"),
        times_s=[0, 1, 2],
    )
    with pytest.raises(DataIOError, match="must be UTC, GPS, or TAI"):
        encode_sp3(fixed, satellite_id="G01", time_system="TT")
    with pytest.raises(DataIOError, match="leap-second sample"):
        encode_sp3(fixed, satellite_id="G01", time_system="UTC")


def test_sp3_export_rejects_epochs_collapsed_by_output_precision(trajectory):
    fixed = replace(trajectory, frame="ITRF", times_s=[0, 1e-8, 2e-8])
    with pytest.raises(DataIOError, match="distinct sample epochs"):
        encode_sp3(fixed, satellite_id="G01")


@pytest.mark.parametrize("seconds", ["NaN", "invalid"])
def test_sp3_malformed_epoch_uses_data_io_error(tmp_path, trajectory, seconds):
    path = tmp_path / "bad-epoch.sp3"
    raw = encode_sp3(replace(trajectory, frame="ITRF"), satellite_id="G01").decode()
    rows = raw.splitlines()
    first_epoch = next(index for index, row in enumerate(rows) if row.startswith("*"))
    rows[first_epoch] = rows[first_epoch].rsplit(maxsplit=1)[0] + " " + seconds
    path.write_text("\n".join(rows) + "\n")

    with pytest.raises(DataIOError, match="precise-orbit epoch"):
        read_sp3(path, frame="ITRF")


def test_sp3_padded_terminator_is_valid_but_missing_terminator_is_not(tmp_path, trajectory):
    path = tmp_path / "esa.sp3"
    raw = encode_sp3(replace(trajectory, frame="ITRF"), satellite_id="G01").decode()
    path.write_text(raw.replace("EOF", "EOF" + " " * 77))
    np.testing.assert_allclose(read_sp3(path, frame="ITRF").states, trajectory.states, atol=1e-8)
    path.write_text(raw.replace("EOF", ""))
    with pytest.raises(DataIOError, match="missing EOF"):
        read_sp3(path, frame="ITRF")
    path.write_text(raw.replace("\n* ", "\nEOF\n* ", 1))
    with pytest.raises(DataIOError, match="only at the end"):
        read_sp3(path, frame="ITRF")
    path.write_text(raw.replace("\n* ", "\nEOF\n* ", 1).removesuffix("EOF\n"))
    with pytest.raises(DataIOError, match="missing EOF at the end"):
        read_sp3(path, frame="ITRF")


@pytest.mark.parametrize("zero_velocity_records", [False, True])
def test_sp3_requires_explicit_derivation_for_missing_velocity(tmp_path, trajectory, zero_velocity_records):
    path = tmp_path / "orbit.sp3"
    raw = encode_sp3(replace(trajectory, frame="ITRF"), satellite_id="G01").decode()
    lines = raw.splitlines()
    if zero_velocity_records:
        zero_vector = f"{0:14.6f}" * 3
        lines = [line[:4] + zero_vector + line[46:] if line.startswith("VG01") else line for line in lines]
    else:
        lines = [line for line in lines if not line.startswith("VG01")]
    path.write_text("\n".join(lines))
    with pytest.raises(DataIOError, match="lacks velocity"):
        read_sp3(path, frame="ITRF")
    parsed = read_sp3(path, frame="ITRF", derive_velocity=True)
    assert parsed.metadata["velocities_derived"] is True
    np.testing.assert_allclose(parsed.states[:, 3:], trajectory.states[:, 3:], atol=1e-12)
    if zero_velocity_records:
        velocity_index = next(i for i, line in enumerate(lines) if line.startswith("VG01"))
        lines.insert(velocity_index, lines[velocity_index])
        path.write_text("\n".join(lines))
        with pytest.raises(DataIOError, match="unique position record"):
            read_sp3(path, frame="ITRF", derive_velocity=True)


def test_sp3_export_rejects_velocity_that_rounds_to_missing_marker(trajectory):
    states = trajectory.states.copy()
    states[0, 3:] = [0, 1e-11, 0]
    with pytest.raises(DataIOError, match="V vector rounds to the missing-data marker"):
        encode_sp3(replace(trajectory, frame="ITRF", states=states), satellite_id="G01")


def test_pv_exports_do_not_drop_discontinuities(tmp_path, trajectory):
    trajectory = replace(trajectory, frame="ITRF", metadata={"discontinuity_sample_indices": [1]})
    with pytest.raises(DataIOError, match="trajectory discontinuity"):
        encode_sp3(trajectory, satellite_id="G01")
    with pytest.raises(DataIOError, match="trajectory discontinuities"):
        encode_data(trajectory, format="stk-ephemeris")

    native_metadata = {**trajectory.metadata, "sp3_flags": ["", " " * 18 + "M", ""]}
    path = tmp_path / "maneuver.sp3"
    path.write_bytes(encode_sp3(replace(trajectory, metadata=native_metadata), satellite_id="G01"))
    recovered = read_sp3(path, frame="ITRF")
    assert recovered.metadata["discontinuity_sample_indices"] == [1]


def test_replay_is_passive_checks_continuity_and_never_extrapolates(trajectory):
    sampler = TrajectorySampler(trajectory, max_gap_s=30)
    np.testing.assert_allclose(sampler.state_at(15), [7000, 112.5, 0, 0, 7.5, 0])
    dynamics = PrescribedTrajectoryDynamics(sampler, simulation_epoch=trajectory.epoch)
    initial = StateTruth(
        trajectory.states[0, :3], trajectory.states[0, 3:], np.array([1.0, 0, 0, 0]), np.zeros(3), 100, 0
    )
    result = dynamics.step(initial, Command.zero(), {}, 15)
    np.testing.assert_allclose(result.position_eci_km, sampler.state_at(15)[:3])
    with pytest.raises(DataIOError, match="passive"):
        dynamics.step(initial, Command(np.array([1.0, 0, 0])), {}, 15)
    with pytest.raises(DataIOError, match="outside"):
        sampler.state_at(61)
    with pytest.raises(DataIOError, match="max_gap"):
        TrajectorySampler(trajectory, max_gap_s=20).state_at(15)
    with pytest.raises(DataIOError, match="discontinuity"):
        TrajectorySampler(replace(trajectory, metadata={"discontinuity_sample_indices": [1]}), max_gap_s=30).state_at(
            15
        )


@pytest.mark.parametrize(("source", "target"), [("EME2000", "GCRF"), ("GCRF", "EME2000")])
@pytest.mark.parametrize("order", ["C", "F"])
def test_static_trajectory_frame_bias_matches_scalar_bits(trajectory, source, target, order):
    from sim.data_io.time import at
    from sim.frame_time import FrameTransformContext, transform_cartesian_state

    values = np.random.default_rng(791).normal(size=(257, 6))
    values[0] = [-0.0, 0.0, 0.0, 0.0, -0.0, -0.0]
    values[:, :3] *= 7000.0
    t = replace(trajectory, frame=source, times_s=np.arange(len(values)) * 0.25, states=values.copy(order))
    expected = []
    for time, pv in zip(t.times_s, t.states):
        context = FrameTransformContext(at(t.epoch, time))
        expected.append(np.concatenate(transform_cartesian_state(pv[:3], pv[3:], source, target, context=context)))
    result = transform_trajectory(t, target)
    assert result.states.tobytes() == np.asarray(expected).tobytes()
    assert result.states.flags.c_contiguous and result.states.flags.owndata and not result.states.flags.writeable
    assert result.metadata["frame_conversion"] == {"source": source, "target": target}


def test_static_trajectory_frame_bias_checks_shifted_epochs_and_supplied_eop(trajectory):
    from sim.frame_time import FrameTimeError

    huge = float(np.finfo(float).max)
    t = replace(trajectory, epoch=replace(trajectory.epoch, tai_seconds=huge), times_s=[0.0, 1.0, huge])
    with pytest.raises(FrameTimeError, match="Epoch TAI seconds must be finite"):
        transform_trajectory(t, "GCRF")

    class LimitedCoverage:
        def sample(self, epoch):
            if epoch.tai_seconds > trajectory.epoch.tai_seconds:
                raise ValueError("outside EOP range")

    with pytest.raises(ValueError, match="outside EOP range"):
        transform_trajectory(trajectory, "GCRF", eop_series=LimitedCoverage())


def test_canonical_frames_transform_both_state_and_correlated_covariance(trajectory):
    matrix = np.eye(6) * 1e-7
    matrix[0, 4] = matrix[4, 0] = 3e-8
    t = replace(trajectory, covariance_times_s=[0], covariances=[matrix])
    converted = transform_trajectory(t, "GCRF")
    recovered = transform_trajectory(converted, "EME2000")
    np.testing.assert_allclose(recovered.states, t.states, atol=1e-10)
    np.testing.assert_allclose(recovered.covariances, t.covariances, atol=1e-20)


def test_raw_doppler_and_radec_tdm_are_preserved_without_fake_od_readiness(tmp_path):
    raw = """CCSDS_TDM_VERS = 2.0
CREATION_DATE = 2024-01-01T00:00:00
ORIGINATOR = OEL
META_START
TIME_SYSTEM = UTC
PARTICIPANT_1 = STATION
PARTICIPANT_2 = SAT
MODE = SEQUENTIAL
PATH = 2,1
ANGLE_TYPE = RADEC
INTEGRATION_INTERVAL = 1
META_STOP
DATA_START
ANGLE_1 = 2024-01-01T00:00:00 10
ANGLE_2 = 2024-01-01T00:00:00 20
DOPPLER_INTEGRATED = 2024-01-01T00:00:01 -123.5
DATA_STOP
"""
    value = parse_tracking(raw)
    assert value.segments[0]["instantaneous_od_ready"] is False
    for misplaced in (
        raw.replace("META_STOP\n", "META_STOP\nRANGE_UNITS = km\n"),
        raw + "RANGE_UNITS = km\n",
    ):
        with pytest.raises(DataIOError, match="assignments must be inside"):
            parse_tracking(misplaced)
    for fmt in ("tdm-kvn", "tdm-xml"):
        path = tmp_path / fmt
        path.write_bytes(encode_tracking(value, format=fmt))
        parsed = read_tracking(path, format=fmt)
        assert parsed.segments == value.segments
    encoded, _ = encode_data(value, format="normalized-json")
    normalized = strict_json(encoded.decode())
    path = tmp_path / "tracking.json"
    path.write_bytes(encoded)
    assert read_data(path, format="normalized-json") == value
    normalized["segments"][0]["observations"][0]["tai_seconds"] += 1
    path.write_text(json.dumps(normalized))
    with pytest.raises(DataIOError, match="Normalized TDM"):
        read_data(path, format="normalized-json")


def _rinex_header(value, label):
    return f"{value:<60}{label}"


@pytest.mark.parametrize("version", ["3.00", "3.05"])
def test_rinex_observation_values_and_quality_indicators_roundtrip(version):
    raw = (
        "\n".join(
            [
                _rinex_header(f"     {version}           O                   G", "RINEX VERSION / TYPE"),
                _rinex_header("G    2 C1C L1C", "SYS / # / OBS TYPES"),
                _rinex_header("", "END OF HEADER"),
                "> 2024 01 01 00 00  0.0000000  0  1",
                "G01" + f"{20000000.0:14.3f}15{123456.0:14.3f} 7",
            ]
        )
        + "\n"
    )
    value = parse_rinex(raw)
    assert value.version == version
    if version == "3.00":
        for edited in (raw.replace("O                   G", "O                   M"),
                       raw.replace("O                   G", "N                   G"),
                       raw.replace("G    2", "E    2").replace("G01", "E01"),
                       raw.replace(_rinex_header("", "END OF HEADER"),
                                   _rinex_header(" " * 48 + "UTC", "TIME OF FIRST OBS")
                                   + "\n" + _rinex_header("", "END OF HEADER"))):
            with pytest.raises(DataIOError):
                parse_rinex(edited)
    obs = value.records[0]["satellites"][0]["observations"]["C1C"]
    assert obs == {"value": 20000000, "lli": "1", "ssi": "5"}
    assert parse_rinex(encode_rinex(value).decode()).records == value.records


def test_rinex_observation_header_continuations_and_time_scale():
    codes = "C1C L1C D1C S1C C1W L1W D1W S1W C2W L2W D2W S2W C5Q L5Q".split()
    gps = _rinex_header(" " * 48 + "GPS", "TIME OF FIRST OBS")
    utc = _rinex_header(" " * 48 + "UTC", "TIME OF FIRST OBS")
    source = "\n".join([
        _rinex_header("     3.05           O                   G", "RINEX VERSION / TYPE"),
        _rinex_header("G   14 " + " ".join(codes[:13]), "SYS / # / OBS TYPES"),
        _rinex_header("       L5Q", "SYS / # / OBS TYPES"),
        gps,
        _rinex_header("", "END OF HEADER"),
        "> 2024 01 01 00 00  0.0000000  0  1",
        "G01" + "".join(f"{i:14.3f}15" for i in range(1, 15)),
    ])
    value = parse_rinex(source)
    assert value.observation_types["G"] == tuple(codes)
    assert value.records[0]["satellites"][0]["observations"]["L5Q"]["value"] == 14
    assert parse_rinex(encode_rinex(value).decode()) == value
    with pytest.raises(DataIOError, match="Conflicting RINEX"):
        parse_rinex(source.replace(gps, utc + "\n" + gps))


def test_rinex_malformed_numeric_observation_is_reported_as_data_io_error():
    raw = (
        "\n".join(
            [
                _rinex_header("     3.05           O                   G", "RINEX VERSION / TYPE"),
                _rinex_header("G    1 C1C", "SYS / # / OBS TYPES"),
                _rinex_header("", "END OF HEADER"),
                "> 2024 01 01 00 00  0.0000000  0  1",
                "G01" + f"{'bad':>14}15",
            ]
        )
        + "\n"
    )

    with pytest.raises(DataIOError, match="RINEX values must be finite"):
        parse_rinex(raw)


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ("RANGE = ", "COMMENT omit\u2028RANGE = ", "printable"),
        ("RANGE = ", "COMMENT omit\vRANGE = ", "printable"),
        ("1251.430312759146", "-1e-999", "underflows"),
        ("1251.430312759146", "1_000", "numeric"),
        ("18.454853241568", "90.00000000000000001", "ANGLE_2"),
        ("180.000000000000", "-180.00000000000000001", "ANGLE_1"),
        (
            "RANGE = 2000-01-01T12:00:00Z 1251.430312759146",
            "DOPPLER_COUNT = 2000-01-01T12:00:00Z 4503599627370496.5",
            "integer count",
        ),
    ],
)
def test_native_tdm_cannot_normalize_hidden_or_rounded_observations(tmp_path, old, new, match):
    source = ROOT / "examples/tracking_od/public_reduced_geometric_azel_range.tdm"
    path = tmp_path / "observations.tdm"
    path.write_text(source.read_text().replace(old, new, 1))
    with pytest.raises(DataIOError, match=match):
        read_data(path, format="tdm-kvn")


@pytest.mark.parametrize("format", ["tdm-kvn", "tdm-xml"])
def test_native_tdm_preserves_reduced_observations_and_comments(tmp_path, format):
    source = ROOT / "examples/tracking_od/public_reduced_geometric_azel_range.tdm"
    raw = source.read_text().replace("DATA_START\n", "DATA_START\nCOMMENT note = retained\n")
    raw = raw.replace("1251.430312759146", "5e-324", 1).replace("18.454853241568", "90", 1)
    native = parse_tracking(raw.replace("\n", "\r\n"))
    path = tmp_path / format
    path.write_bytes(encode_tracking(native, format=format))
    recovered = read_data(path, format=format)
    assert recovered == native
    reduced = parse_navigation(encode_tracking(recovered, format="tdm-kvn").decode(), format="tdm-kvn")
    assert reduced.segments[0].observations == parse_navigation(raw, format="tdm-kvn").segments[0].observations


@pytest.mark.parametrize("format", ["tdm-kvn", "tdm-xml"])
def test_native_tdm_roundtrips_exact_integer_and_fractional_counts(tmp_path, format):
    source = ROOT / "examples/tracking_od/public_reduced_geometric_azel_range.tdm"
    raw = source.read_text().replace("RANGE = ", "DOPPLER_COUNT = ", 2)
    raw = raw.replace("1251.430312759146", "18446744073709551616", 1).replace("1110.616722553167", "123.125", 1)
    native = parse_tracking(raw)
    path = tmp_path / format
    path.write_bytes(encode_tracking(native, format=format))
    assert "18446744073709551616" in path.read_text()
    assert read_data(path, format=format) == native


def test_tdm_malformed_numeric_observation_is_reported_as_data_io_error():
    raw = "\n".join(
        [
            "CCSDS_TDM_VERS = 2.0",
            "CREATION_DATE = 2024-01-01T00:00:00Z",
            "ORIGINATOR = OEL",
            "META_START",
            "TIME_SYSTEM = UTC",
            "PARTICIPANT_1 = STA",
            "PARTICIPANT_2 = SAT",
            "MODE = SEQUENTIAL",
            "META_STOP",
            "DATA_START",
            "RANGE = 2024-01-01T00:00:00Z bad",
            "DATA_STOP",
        ]
    )

    with pytest.raises(DataIOError, match="TDM observation must be a finite numeric value"):
        parse_tracking(raw)


@pytest.mark.parametrize("clock", ["", "       0.000000123456"])
def test_rinex_observation_three_digit_satellite_count_roundtrip(clock):
    satellites = [f"{system}{prn:02d}" for system in "GE" for prn in range(1, 51)]
    raw = "\n".join(
        [
            _rinex_header("     3.05           O                   M", "RINEX VERSION / TYPE"),
            _rinex_header("G    1 C1C", "SYS / # / OBS TYPES"),
            _rinex_header("E    1 C1C", "SYS / # / OBS TYPES"),
            _rinex_header(f"{'':48}GPS", "TIME OF FIRST OBS"),
            _rinex_header("", "END OF HEADER"),
            "> 2024 01 01 00 00  0.0000000  1100" + clock,
            *(satellite + f"{20000000.0:14.3f}15" for satellite in satellites),
        ]
    )
    document = parse_rinex(raw)
    epoch = document.records[0]
    assert epoch["flag"] == 1
    assert [row["satellite"] for row in epoch["satellites"]] == satellites
    assert epoch["receiver_clock_offset_s"] == (float(clock) if clock else None)
    assert parse_rinex(encode_rinex(document).decode()) == document


def test_rinex_navigation_clock_and_ephemeris_fields_roundtrip():
    def f(v):
        return f"{v:19.12E}".replace("E", "D")

    raw = (
        "\n".join(
            [
                _rinex_header("     3.05           N                   G", "RINEX VERSION / TYPE"),
                _rinex_header("", "END OF HEADER"),
                "G01 2024 01 01 00 00 00" + "".join(f(v) for v in [1e-4, 1e-12, 0]),
                *["    " + "".join(f(v) for v in range(4)) for _ in range(7)],
            ]
        )
        + "\n"
    )
    value = parse_rinex(raw)
    assert value.records[0]["clock_coefficients"][0] == 1e-4
    assert parse_rinex(encode_rinex(value).decode()).records == value.records


@pytest.mark.parametrize("raw", ['{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}', '{"a":1e999}'])
def test_json_rejects_ambiguous_or_nonfinite_values(raw):
    with pytest.raises(DataIOError):
        strict_json(raw)


def test_xml_dtd_unknown_attributes_and_source_overwrite_are_rejected(tmp_path):
    for raw in ('<!DOCTYPE a [<!ENTITY x "unsafe">]><a>&x;</a>', '<oem script="x"/>'):
        with pytest.raises(DataIOError):
            xml_root(raw)
    path = tmp_path / "source"
    path.write_text("unchanged")
    with pytest.raises(DataIOError):
        publish(path, b"replace", receipt={}, sources=(path,))
    assert path.read_text() == "unchanged"


def test_csv_tampering_invalidates_its_receipt(tmp_path, trajectory):
    raw, context = encode_data(trajectory, format="trajectory-csv")
    path = tmp_path / "table.csv"
    publish(path, raw, receipt=context)
    path.write_bytes(raw.replace(b"7000", b"7001"))
    with pytest.raises(DataIOError, match="receipt"):
        read_data(path, format="trajectory-csv")


def test_csv_parses_the_same_bytes_it_verifies(tmp_path, trajectory, monkeypatch):
    raw, context = encode_data(trajectory, format="trajectory-csv")
    path = tmp_path / "table.csv"
    publish(path, raw, receipt=context)
    open_path = type(path).open
    opened = []

    def track_open(current, *args, **kwargs):
        if current == path:
            opened.append(current)
        return open_path(current, *args, **kwargs)

    monkeypatch.setattr(type(path), "open", track_open)
    result = read_data(path, format="trajectory-csv")

    assert opened == [path]
    np.testing.assert_array_equal(result.states, trajectory.states)


@pytest.mark.parametrize("receipt", ["{}", "[]", '{"output": {"sha256": "digest"}, "trajectory_context": null}'])
def test_csv_malformed_receipt_reports_an_io_error(tmp_path, trajectory, receipt):
    raw, _ = encode_data(trajectory, format="trajectory-csv")
    path = tmp_path / "table.csv"
    path.write_bytes(raw)
    path.with_name("table.csv.receipt.json").write_text(receipt)

    with pytest.raises(DataIOError, match="CSV receipt requires an output digest and trajectory context"):
        read_data(path, format="trajectory-csv")


@pytest.mark.parametrize("receipt", [[], {"schema": "oel.data-io-receipt.v1", "output": []}])
def test_convert_reports_malformed_receipts_as_data_io_errors(tmp_path, trajectory, receipt):
    raw, _ = encode_data(trajectory, format="trajectory-json")
    source = tmp_path / "source.json"
    output = tmp_path / "output.csv"
    source.write_bytes(raw)
    source.with_name("source.json.receipt.json").write_text(json.dumps(receipt))

    with pytest.raises(DataIOError, match="IO receipt"):
        convert(source, output, input_format="trajectory-json", output_format="trajectory-csv")
    assert not output.exists()


@pytest.mark.parametrize("schema", ["oel.native-tracking.v1", "oel.rinex.v1"])
def test_normalized_tracking_documents_report_missing_fields(tmp_path, schema):
    source = tmp_path / "normalized.json"
    source.write_text(json.dumps({"schema": schema}))
    with pytest.raises(DataIOError, match="Malformed normalized JSON"):
        read_data(source, format="normalized-json")


def test_registry_separates_serialization_from_fitting_and_execution():
    catalog = capability_catalog()
    assert catalog["operations"]["fit-review"]["source"] == "completed review store"
    assert len({r["format"] for r in catalog["formats"]}) == len(catalog["formats"])
    assert all("limits" in row and "profiles" in row for row in catalog["formats"])


def test_opm_cartesian_conversion_uses_trajectory_owner_and_retains_annotations(tmp_path, trajectory):
    from sim.data_io.api import convert
    from sim.data_io.products import opm_from_trajectory

    message = opm_from_trajectory(trajectory, sample_index=1)
    source = tmp_path / "source.opm"
    source.write_bytes(encode_navigation(message, format="opm-kvn"))
    result = convert(source, tmp_path / "state.oem", input_format="opm-kvn", output_format="oem-xml")
    output = read_data(tmp_path / "state.oem", format="oem-xml")
    assert len(output.segments[0].states) == 1
    assert "source_annotations" in result
    assert output.segments[0].states[0].position_km[0] == trajectory.states[1, 0]


def test_gp_refuses_other_theories_boolean_numbers_and_message_marking_loss():
    record = read_catalog(EXAMPLES / "oel_sgp4_mean_elements_v3.omm", format="omm-kvn")[0]
    for field, value in (("EPHEMERIS_TYPE", 4), ("GM", 398600.4418), ("MEAN_MOTION", True)):
        with pytest.raises(DataIOError):
            from_gp_fields({**record.fields, field: value})
    marked = from_gp_fields({**record.fields, "CLASSIFICATION": "SYNTHETIC TEST MARKING"})
    with pytest.raises(DataIOError, match="classification banner"):
        encode_catalog([marked], format="tle")


def test_sentinel_units_and_auxiliary_data_are_explicit(tmp_path):
    from sim.data_io.precise import read_sentinel_eof

    raw = '<Earth_Explorer_File><Data_Block><List_of_OSVs count="1"><OSV><UTC>UTC=2024-01-01T00:00:00</UTC><X unit="m">7000000</X><Y unit="m">0</Y><Z unit="m">0</Z><VX unit="m/s">0</VX><VY unit="m/s">7500</VY><VZ unit="m/s">0</VZ><Quality>NOMINAL</Quality></OSV></List_of_OSVs></Data_Block></Earth_Explorer_File>'
    path = tmp_path / "orbit.eof"
    path.write_text(raw)
    value = read_sentinel_eof(path, frame="ITRF", object_id="SAT")
    np.testing.assert_array_equal(value.states[0], [7000, 0, 0, 0, 7.5, 0])
    assert value.metadata["source_auxiliary_records"][0]["Quality"] == "NOMINAL"
    path.write_text(raw.replace('unit="m"', 'unit="km"'))
    with pytest.raises(DataIOError, match="requires m"):
        read_sentinel_eof(path, frame="ITRF", object_id="SAT")


def test_rinex_native_precision_and_normalized_json_roundtrip(tmp_path):
    raw = (
        "\n".join(
            [
                _rinex_header("     3.05           O                   G", "RINEX VERSION / TYPE"),
                _rinex_header("G    1 C1C", "SYS / # / OBS TYPES"),
                _rinex_header("", "END OF HEADER"),
                "> 2024 01 01 00 00  0.0000001  0  1",
                "G01" + f"{20000000.0:14.3f}15",
                "> 2024 01 01 00 00  0.0000002  0  1",
                "G01" + f"{20000001.0:14.3f}15",
            ]
        )
        + "\n"
    )
    value = parse_rinex(raw)
    data, _ = encode_data(value, format="normalized-json")
    path = tmp_path / "observations.json"
    path.write_bytes(data)
    recovered = read_data(path, format="normalized-json")
    assert recovered.records == value.records
    document = strict_json(data.decode())
    document["version"] = "3.04"
    path.write_text(json.dumps(document))
    with pytest.raises(DataIOError, match="RINEX"):
        read_data(path, format="normalized-json")
    with pytest.raises(DataIOError, match="seven fractional"):
        parse_rinex(raw.replace("0.0000001", "0.00000001"))


def test_visualization_conventions_are_explicit(trajectory):
    from sim.data_io.visualization import encode_visualization

    fixed = replace(trajectory, frame="ITRF", object_id="document")
    czml, _ = encode_visualization(fixed, format="czml")
    packets = strict_json(czml.decode())
    assert packets[1]["id"] != "document"
    assert packets[1]["position"]["referenceFrame"] == "FIXED"
    points, _ = encode_visualization(fixed, format="geojson")
    first = strict_json(points.decode())["features"][0]["geometry"]["coordinates"]
    np.testing.assert_allclose(first, [0, 0, (7000 - 6378.137) * 1000], atol=1e-6)
    kml, receipt = encode_visualization(fixed, format="kml")
    assert b"clampToGround" in kml and "ground-track" in receipt["visualization_omissions"][-1]


def test_parquet_rejects_variable_size_columns_before_materializing_rows(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from sim.data_io.tabular import COLUMNS

    path = tmp_path / "unexpected.parquet"
    pq.write_table(pa.table({name: ["0"] for name in COLUMNS}), path)
    with pytest.raises(DataIOError, match="floating-point types"):
        read_data(path, format="trajectory-parquet")
