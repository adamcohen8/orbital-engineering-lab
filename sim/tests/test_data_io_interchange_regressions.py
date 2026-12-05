from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sim import ingest_observations
from sim.data_io.precise import read_sentinel_eof, read_sp3
from sim.data_io.stk import read_stk
from sim.observation_normalization import load_observation_packet


def _observations():
    return [
        {"time_s": 0.0, "position_eci_km": [7000.0, 0.0, 0.0]},
        {"time_s": 1.0, "position_eci_km": [7000.0, 7.5, 0.0]},
    ]


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("position_eci_km", [True, 0.0, 0.0], "position.*booleans"),
        ("time_s", True, "time_s.*boolean"),
        ("position_sigma_km", True, "position_sigma_km.*boolean"),
    ],
)
def test_observation_numeric_contract_rejects_booleans(field: str, value, match: str) -> None:
    rows = _observations()
    rows[0][field] = value
    with pytest.raises(ValueError, match=match):
        ingest_observations(object_id="SAT", observations=rows)


def test_observation_default_sigma_rejects_booleans() -> None:
    with pytest.raises(ValueError, match="default_position_sigma_km.*boolean"):
        ingest_observations(object_id="SAT", observations=_observations(), default_position_sigma_km=True)


def test_observation_covariance_contract_rejects_boolean_entries() -> None:
    covariances = [
        np.array([[True, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=object),
        [
            np.array([True, 0.0, 0.0], dtype=object),
            np.array([0.0, 1.0, 0.0], dtype=object),
            np.array([0.0, 0.0, 1.0], dtype=object),
        ],
    ]
    for covariance in covariances:
        rows = _observations()
        rows[0]["covariance"] = covariance
        with pytest.raises(ValueError, match="covariance.*booleans"):
            ingest_observations(object_id="SAT", observations=rows)


def test_observation_packet_loader_rejects_duplicate_and_nonfinite_json(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"packet_version": 1, "packet_version": 1}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_observation_packet(duplicate)

    nonfinite = tmp_path / "nonfinite.json"
    nonfinite.write_text('{"packet_version": NaN}')
    with pytest.raises(ValueError, match="Nonfinite JSON number"):
        load_observation_packet(nonfinite)


def test_precise_and_stk_readers_wrap_malformed_numeric_fields(tmp_path: Path) -> None:
    sp3 = tmp_path / "bad.sp3"
    sp3.write_text(
        "\n".join(
            [
                "#dP 2024 01 01 00 00 00.00000000      1 ORBIT ITRF FIT OEL ",
                "%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
                "*  2024 01 01 00 00 00.00000000",
                "PG01" + f"{'bad':>14}" + f"{0.0:14.6f}" * 3,
                "EOF",
            ]
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="SP3 state records require finite numeric fields"):
        read_sp3(sp3, frame="ITRF", object_id="G01")

    eof = tmp_path / "bad.eof"
    eof.write_text(
        "<Earth_Explorer_File><Data_Block><List_of_OSVs count=\"1\"><OSV>"
        "<UTC>UTC=2024-01-01T00:00:00</UTC><X>bad</X><Y>0</Y><Z>0</Z>"
        "<VX>0</VX><VY>7500</VY><VZ>0</VZ></OSV></List_of_OSVs></Data_Block></Earth_Explorer_File>"
    )
    with pytest.raises(ValueError, match="EOF state records require finite numeric fields"):
        read_sentinel_eof(eof, frame="ITRF", object_id="SAT")

    stk = tmp_path / "bad.e"
    stk.write_text(
        "\n".join(
            [
                "stk.v.12.0",
                "BEGIN Ephemeris",
                "NumberOfEphemerisPoints 1",
                "ScenarioEpoch 01 Jan 2024 00:00:00.000000",
                "CentralBody Earth",
                "CoordinateSystem J2000",
                "DistanceUnit Kilometers",
                "EphemerisTimePosVel",
                "0 bad 0 0 0 7.5 0",
                "END Ephemeris",
            ]
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="STK EphemerisTimePosVel fields must be finite numeric values"):
        read_stk(stk, object_id="SAT")
