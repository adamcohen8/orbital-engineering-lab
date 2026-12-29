from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sim.analysis.conjunction_workflow import ConjunctionAssessmentError, assess_cdm_message
from sim.interchange.ccsds_cdm import (
    MAX_CDM_BYTES,
    CcsdsCdmError,
    compare_cdm,
    inspect_cdm,
    parse_cdm_kvn,
    serialize_cdm_kvn,
)


def _cdm() -> str:
    covariance_keys = (
        "CR_R",
        "CT_R",
        "CT_T",
        "CN_R",
        "CN_T",
        "CN_N",
        "CRDOT_R",
        "CRDOT_T",
        "CRDOT_N",
        "CRDOT_RDOT",
        "CTDOT_R",
        "CTDOT_T",
        "CTDOT_N",
        "CTDOT_RDOT",
        "CTDOT_TDOT",
        "CNDOT_R",
        "CNDOT_T",
        "CNDOT_N",
        "CNDOT_RDOT",
        "CNDOT_TDOT",
        "CNDOT_NDOT",
    )
    diagonal = {"CR_R", "CT_T", "CN_N", "CRDOT_RDOT", "CTDOT_TDOT", "CNDOT_NDOT"}
    lines = [
        "CCSDS_CDM_VERS = 1.0",
        "CREATION_DATE = 2026-01-01T00:00:00",
        "ORIGINATOR = OEL",
        "TCA = 2026-01-02T00:00:00",
        "MISS_DISTANCE = 1000 [m]",
        "RELATIVE_SPEED = 10 [m/s]",
        "RELATIVE_POSITION_R = -1000 [m]",
        "RELATIVE_POSITION_T = 0 [m]",
        "RELATIVE_POSITION_N = 0 [m]",
        "RELATIVE_VELOCITY_R = 0 [m/s]",
        "RELATIVE_VELOCITY_T = -10 [m/s]",
        "RELATIVE_VELOCITY_N = 0 [m/s]",
    ]
    for number in (1, 2):
        lines += [
            f"OBJECT = OBJECT{number}",
            f"OBJECT_DESIGNATOR = 9000{number}",
            "CATALOG_NAME = SATCAT",
            f"OBJECT_NAME = SYNTHETIC-{number}",
            f"INTERNATIONAL_DESIGNATOR = 2026-00{number}A",
            "EPHEMERIS_NAME = NONE",
            "COVARIANCE_METHOD = CALCULATED",
            "MANEUVERABLE = YES",
            "REF_FRAME = EME2000",
            f"X = {7000 + number} [km]",
            "Y = 0 [km]",
            "Z = 0 [km]",
            "X_DOT = 0 [km/s]",
            f"Y_DOT = {7.49 + 0.01 * number} [km/s]",
            "Z_DOT = 0 [km/s]",
        ]
        lines += [f"{key} = {100.0 if key in diagonal else 0.0}" for key in covariance_keys]
    return "\n".join(lines) + "\n"


def test_cdm_retains_user_defined_units_for_comparison():
    def message(unit):
        return parse_cdm_kvn(_cdm() + f"USER_DEFINED_ALTITUDE = 100 [{unit}]\n")

    original = message("m")
    assert original.objects[1].user_defined["USER_DEFINED_ALTITUDE"] == "100 [m]"
    assert compare_cdm(original, parse_cdm_kvn(serialize_cdm_kvn(original)))["equivalent"]
    assert not compare_cdm(original, message("km"))["equivalent"]


def test_cdm_round_trip_is_semantically_stable() -> None:
    message = parse_cdm_kvn(_cdm())
    reparsed = parse_cdm_kvn(serialize_cdm_kvn(message))
    assert compare_cdm(message, reparsed)["equivalent"] is True
    inspection = inspect_cdm(reparsed)
    assert inspection["analysis_ready"] is True
    assert inspection["semantic_checks"]["miss_distance_minus_position_norm_m"] == pytest.approx(0.0)
    assert np.asarray(message.objects[0].covariance_rtn_si).shape == (6, 6)


def test_direct_text_parser_enforces_byte_ceiling() -> None:
    with pytest.raises(CcsdsCdmError, match="byte limit"):
        parse_cdm_kvn(" " * (MAX_CDM_BYTES + 1))


def test_cdm_assessment_recomputes_geometry_and_probability() -> None:
    evidence = assess_cdm_message(parse_cdm_kvn(_cdm()), primary_radius_m=5.0, secondary_radius_m=5.0)
    assert evidence["computed"]["miss_distance_m"] == pytest.approx(1000.0)
    assert evidence["computed"]["relative_speed_m_s"] == pytest.approx(10.0)
    assert 0.0 <= evidence["computed"]["probability"]["collision_probability"] <= 1.0


@pytest.mark.parametrize("first_center", ["", "ORBIT_CENTER = EARTH\n"])
def test_cdm_mismatched_origins_are_inspectable_but_not_assessable(first_center: str) -> None:
    text = _cdm().replace("OBJECT = OBJECT1\n", "OBJECT = OBJECT1\n" + first_center)
    text = text.replace("OBJECT = OBJECT2\n", "OBJECT = OBJECT2\nORBIT_CENTER = MOON\n")
    message = parse_cdm_kvn(text)
    assert parse_cdm_kvn(serialize_cdm_kvn(message)) == message
    inspection = inspect_cdm(message)
    assert inspection["valid"] and not inspection["analysis_ready"]
    assert any("ORBIT_CENTER" in issue for issue in inspection["analysis_ready_issues"])
    with pytest.raises(ConjunctionAssessmentError, match="ORBIT_CENTER"):
        assess_cdm_message(message, primary_radius_m=5.0, secondary_radius_m=5.0, numeric_backend="python")

    matching = parse_cdm_kvn(text.replace("ORBIT_CENTER = MOON", "ORBIT_CENTER = Earth"))
    assert inspect_cdm(matching)["analysis_ready"]


def test_cdm_rejects_wrong_declared_units() -> None:
    with pytest.raises(CcsdsCdmError, match="unit"):
        parse_cdm_kvn(_cdm().replace("MISS_DISTANCE = 1000 [m]", "MISS_DISTANCE = 1 [km]"))


def test_cdm_rejects_extended_covariance_and_non_psd_covariance() -> None:
    with pytest.raises(CcsdsCdmError, match="outside the public 6x6"):
        parse_cdm_kvn(_cdm() + "CDRG_R = 1\n")
    bad = _cdm().replace("CT_T = 100.0", "CT_T = -100.0", 1)
    with pytest.raises(CcsdsCdmError, match="not positive semidefinite"):
        parse_cdm_kvn(bad)


def test_cdm_validation_rejects_nonfinite_programmatic_scalars_and_states() -> None:
    message = parse_cdm_kvn(_cdm())
    invalid_scalar = replace(
        message,
        relative=replace(message.relative, miss_distance_m=float("nan")),
    )
    with pytest.raises(CcsdsCdmError, match="MISS_DISTANCE.*finite"):
        serialize_cdm_kvn(invalid_scalar)

    first = message.objects[0]
    invalid_state = replace(
        message,
        objects=(replace(first, state_eci_km_km_s=(float("nan"), *first.state_eci_km_km_s[1:])), message.objects[1]),
    )
    with pytest.raises(CcsdsCdmError, match="state.*finite"):
        serialize_cdm_kvn(invalid_state)


def test_cdm_validation_wraps_oversized_programmatic_scalars() -> None:
    message = parse_cdm_kvn(_cdm())
    invalid = replace(
        message,
        relative=replace(message.relative, miss_distance_m=10**1000),
    )

    with pytest.raises(CcsdsCdmError, match="MISS_DISTANCE.*finite"):
        serialize_cdm_kvn(invalid)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_cdm_singular_rtn_covariance_preserves_encounter_plane(backend) -> None:
    message = parse_cdm_kvn(_cdm())
    first, second = message.objects
    axis = [4, 3, 0, 0, 0, 0]
    first = replace(
        first,
        state_eci_km_km_s=(4200, 5600, 0, -6, 4.5, 0),
        covariance_rtn_si=tuple(map(tuple, np.outer(axis, axis))),
    )
    second = replace(
        second,
        state_eci_km_km_s=(4200 + 1 / 256, 5600, 0, -6, 4.5, 1 / 64),
        covariance_rtn_si=tuple(map(tuple, 25 * np.eye(6))),
    )
    relative = replace(
        message.relative,
        miss_distance_m=1000 / 256,
        relative_speed_m_s=1000 / 64,
        relative_position_rtn_m=(600 / 256, -800 / 256, 0),
        relative_velocity_rtn_m_s=(0, 0, 1000 / 64),
    )
    message = replace(message, objects=(first, second), relative=relative, source_sha256=None)
    restored = parse_cdm_kvn(serialize_cdm_kvn(message))
    result = assess_cdm_message(restored, primary_radius_m=1, secondary_radius_m=1, numeric_backend=backend)["computed"]
    # 4 R + 3 T = (0, 5, 0), so the combined plane variances are 25 and 50 m².
    plane = result["covariance_projection"]["encounter_plane_covariance_km2"]
    np.testing.assert_allclose(plane, np.diag([25e-6, 50e-6]), rtol=0, atol=1e-19)
    assert 0 < result["probability"]["collision_probability"] < 1


def test_cdm_position_scale_does_not_hide_impossible_velocity_correlation() -> None:
    text = (
        _cdm()
        .replace("CT_T = 100.0", "CT_T = 1e8", 1)
        .replace("CRDOT_RDOT = 100.0", "CRDOT_RDOT = 1e-6", 1)
        .replace("CTDOT_TDOT = 100.0", "CTDOT_TDOT = 1e-6", 1)
    )
    # Unit correlation is singular but valid. Twice that violates PSD even
    # though the negative eigenvalue is tiny relative to CT_T.
    good = parse_cdm_kvn(text.replace("CTDOT_RDOT = 0.0", "CTDOT_RDOT = 1e-6", 1))
    assert inspect_cdm(good)["analysis_ready"]
    with pytest.raises(CcsdsCdmError, match="OBJECT1.*positive semidefinite"):
        parse_cdm_kvn(text.replace("CTDOT_RDOT = 0.0", "CTDOT_RDOT = 2e-6", 1))


def test_cdm_inspection_revalidates_programmatic_probability() -> None:
    message = parse_cdm_kvn(_cdm())
    bad = replace(message, relative=replace(message.relative, collision_probability=1.5))
    with pytest.raises(CcsdsCdmError, match="COLLISION_PROBABILITY"):
        inspect_cdm(bad)
    with pytest.raises(CcsdsCdmError, match="COLLISION_PROBABILITY"):
        assess_cdm_message(bad, primary_radius_m=5.0, secondary_radius_m=5.0, numeric_backend="python")


@pytest.mark.parametrize("indices", [(0,), (1, 0), (0, 0), (0, 1, 0)])
def test_cdm_programmatic_assessment_requires_the_ordered_pair(indices) -> None:
    message = parse_cdm_kvn(_cdm())
    invalid = replace(message, objects=tuple(message.objects[i] for i in indices))
    with pytest.raises(CcsdsCdmError, match="OBJECT1 then OBJECT2"):
        assess_cdm_message(invalid, primary_radius_m=5.0, secondary_radius_m=5.0, numeric_backend="python")
    with pytest.raises(CcsdsCdmError, match="OBJECT1 then OBJECT2"):
        serialize_cdm_kvn(invalid)


@pytest.mark.parametrize("field", ["collision_probability", "miss_distance_m", "relative_speed_m_s"])
@pytest.mark.parametrize("value", [True, "0.5"])
def test_cdm_rejects_coercible_nonnumeric_reports(field, value) -> None:
    message = parse_cdm_kvn(_cdm())
    invalid = replace(message, relative=replace(message.relative, **{field: value}))
    with pytest.raises(CcsdsCdmError, match="finite numeric data"):
        inspect_cdm(invalid)


@pytest.mark.parametrize("value", ["1.0000000000000001", "-1e-400", "1e-400", "1e-9999999999999999999999"])
def test_cdm_probability_cannot_round_into_range_or_underflow(value) -> None:
    text = _cdm().replace("TCA =", f"COLLISION_PROBABILITY = {value}\nTCA =")
    with pytest.raises(CcsdsCdmError, match="COLLISION_PROBABILITY"):
        parse_cdm_kvn(text)


@pytest.mark.parametrize("value", ["0e-400", "5e-324", "1.0"])
def test_cdm_probability_boundaries_round_trip(value) -> None:
    text = _cdm().replace("TCA =", f"COLLISION_PROBABILITY = {value}\nTCA =")
    message = parse_cdm_kvn(text)
    restored = parse_cdm_kvn(serialize_cdm_kvn(message))
    assert restored.relative.collision_probability == float(value)


def test_cdm_negative_variance_cannot_underflow_to_signed_zero() -> None:
    with pytest.raises(CcsdsCdmError, match="CT_T.*underflows"):
        parse_cdm_kvn(_cdm().replace("CT_T = 100.0", "CT_T = -1e-400", 1))


@pytest.mark.parametrize("separator", list("\v\f\x1c\x1d\x1e\x85\u2028\u2029"))
def test_cdm_comment_cannot_supply_reported_probability(separator) -> None:
    text = _cdm().replace("TCA =", f"COMMENT ignore{separator}COLLISION_PROBABILITY = 0.5\nTCA =")
    with pytest.raises(CcsdsCdmError, match="CR or LF"):
        parse_cdm_kvn(text)


@pytest.mark.parametrize("separator", ["\r", "\n", "\r\n"])
def test_cdm_preserves_physical_records_and_unicode_comments(separator) -> None:
    text = _cdm().replace("TCA =", "COMMENT Δ COLLISION_PROBABILITY = 0.5\nTCA =")
    message = parse_cdm_kvn(text.replace("\n", separator))
    assert message.comments == ("Δ COLLISION_PROBABILITY = 0.5",)
    assert message.relative.collision_probability is None
    assert parse_cdm_kvn(serialize_cdm_kvn(message)) == message


@pytest.mark.parametrize("separator", ["\r", "\n", "\r\n", "\u2028", "\x00"])
def test_cdm_inspection_and_export_reject_multiline_fields(separator) -> None:
    message = parse_cdm_kvn(_cdm())
    first, second = message.objects
    value = f"ignore{separator}COLLISION_PROBABILITY = 0.5"
    for invalid in (
        replace(message, comments=(value,)),
        replace(message, header=replace(message.header, originator=value)),
        replace(message, relative=replace(message.relative, collision_probability_method=value)),
        replace(message, user_defined={"USER_DEFINED_NOTE": value}),
        replace(message, objects=(replace(first, metadata={**first.metadata, "OBJECT_NAME": value}), second)),
        replace(message, objects=(first, replace(second, user_defined={"USER_DEFINED_NOTE": value}))),
    ):
        for operation in (inspect_cdm, serialize_cdm_kvn):
            with pytest.raises(CcsdsCdmError, match="single-line"):
                operation(invalid)


def test_cdm_user_field_cannot_supply_standard_keyword() -> None:
    message = replace(parse_cdm_kvn(_cdm()), user_defined={"COLLISION_PROBABILITY": "0.5"})
    with pytest.raises(CcsdsCdmError, match="USER_DEFINED_"):
        inspect_cdm(message)
    with pytest.raises(CcsdsCdmError, match="USER_DEFINED_"):
        serialize_cdm_kvn(message)
