"""Contract and parity checks for the standalone OD receipt adapters."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.estimation.mixed_gnss import precise_input
from sim.estimation.relative_od import sample_relative_od_observations
from sim.estimation.sequential_od import SequentialODConfig, run_sequential_orbit_od
from sim.observations import ingest_observations, observation_packet_from_dict
from sim.receipts.od_sequential import METHODS, run, validate


def _absolute_packet(path: Path, *, partitions: dict[int, str] | None = None) -> Path:
    rows = [
        {
            "time_s": 10.0 * index,
            "position_eci_km": [7000.0, 75.0 * index, 0.0],
            "position_sigma_km": 1.0e-3,
            **({"partition": partitions[index]} if partitions and index in partitions else {}),
        }
        for index in range(6)
    ]
    packet = ingest_observations(object_id="target", observations=rows)
    path.write_text(json.dumps(packet.to_dict()), encoding="utf-8")
    return path


def _sequential_settings(**extra):
    settings = {
        "initial_state_eci_km_s": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
        "initial_covariance": np.eye(6).tolist(),
        "numeric_backend": "python",
        "fit_duration_s": 30.0,
    }
    settings.update(extra)
    return settings


def test_methods_are_unique_and_validation_requires_resolved_sources(tmp_path: Path) -> None:
    assert isinstance(METHODS, tuple)
    assert len(METHODS) == len(set(METHODS))
    source = _absolute_packet(tmp_path / "observations.json")
    settings = _sequential_settings()
    validate("sequential_ekf", settings, {"observations": source})
    with pytest.raises(ValueError, match="absolute"):
        validate("sequential_ekf", settings, {"observations": Path("observations.json")})
    with pytest.raises(ValueError, match="method removed"):
        validate("sequential_ekf", {**settings, "method": "sequential_ekf"}, {"observations": source})


def test_sequential_receipt_preserves_direct_fit_and_withholds_future_rows(tmp_path: Path) -> None:
    source = _absolute_packet(tmp_path / "observations.json")
    settings = _sequential_settings()
    receipt = run("sequential_ekf", settings, {"observations": source}, tmp_path / "receipt")

    packet = observation_packet_from_dict(json.loads(source.read_text(encoding="utf-8")))
    fit_packet = packet.to_dict()
    fit_packet["observations"] = [
        {**row, "partition": "unassigned"} for row in packet.observations if row["time_s"] <= settings["fit_duration_s"]
    ]
    direct = run_sequential_orbit_od(
        observation_packet_from_dict(fit_packet),
        initial_state_eci_km_s=settings["initial_state_eci_km_s"],
        initial_covariance=settings["initial_covariance"],
        config=SequentialODConfig(estimator="ekf", numeric_backend="python"),
    )
    assert receipt["fit"]["records"] == direct["records"]
    assert receipt["boundary"]["fit_sample_ids"] == [row["observation_id"] for row in fit_packet["observations"]]
    assert receipt["holdout"]["count"] == 2
    assert all(item["assimilated"] is False for item in receipt["holdout"]["records"])
    assert {item["partition"] for item in receipt["residuals"]} == {"fit", "holdout"}
    assert receipt["covariance"]["fit"][-1]["filtered"]
    assert receipt["artifact"]["sha256"]
    assert (tmp_path / "receipt" / "od_sequential_report.json").is_file()


def test_smoother_and_ukf_are_exposed_through_the_same_contract(tmp_path: Path) -> None:
    source = _absolute_packet(tmp_path / "observations.json")
    for method in ("sequential_smoother", "sequential_ukf"):
        receipt = run(method, _sequential_settings(), {"observations": source}, tmp_path / method)
        assert receipt["fit"]["count"] == 4
        assert receipt["smoothing"]["available"] is True
        assert len(receipt["smoothing"]["records"]) == 4
        assert receipt["holdout"]["status"] == "evaluated"


def test_relative_receipt_reuses_batch_solver_and_keeps_holdout_metrics(tmp_path: Path) -> None:
    mu = 398600.4418
    mean_motion = float(np.sqrt(mu / 7000.0**3))
    truth = np.array([0.08, -0.12, 0.035, 2.0e-5, -1.0e-5, 4.0e-6])
    arc = sample_relative_od_observations(
        dynamics_model="hcw",
        initial_relative_state_ric=truth,
        times_s=np.arange(0.0, 660.0, 60.0),
        measurement_model="relative_state",
        noise_diag=np.full(6, 1.0e-8),
        mean_motion_rad_s=mean_motion,
    )
    source = tmp_path / "relative.json"
    source.write_text(
        json.dumps(
            {
                "times_s": [item.time_s for item in arc.observations],
                "measurements": [item.vector.tolist() for item in arc.observations],
                "measurement_model": arc.measurement_model,
                "noise_diag": arc.observations[0].noise_diag.tolist(),
            }
        ),
        encoding="utf-8",
    )
    settings = {
        "dynamics_model": "hcw",
        "initial_guess_ric": (truth + 0.01).tolist(),
        "fit_duration_s": 360.0,
        "holdout_duration_s": 240.0,
        "mean_motion_rad_s": mean_motion,
    }
    receipt = run("relative_od", settings, {"observations": source}, tmp_path / "relative_receipt")
    assert receipt["solver_report"]["method"] == "batch_relative_orbit_determination"
    assert receipt["fit"]["count"] == 7
    assert receipt["holdout"]["count"] == 4
    assert receipt["holdout"]["metrics"]["sample_count"] == 24
    from sim.tests.test_receipt_handoff import check_od_transfer

    check_od_transfer(tmp_path, "relative_od", settings, {"observations": source})
    assert receipt["covariance_contract"]["parameter_covariance_native"] is not None
    assert receipt["direct_solver_parity"]["holdout_assimilated"] is False


def test_sequential_receipt_rejects_declared_future_fit_and_non_eci_packets(tmp_path: Path) -> None:
    source = _absolute_packet(tmp_path / "observations.json", partitions={5: "fit"})
    with pytest.raises(ValueError, match="beyond fit_duration"):
        validate("sequential_ekf", _sequential_settings(fit_duration_s=30.0), {"observations": source})

    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "packet_version": 1,
                "observation_schema_version": 1,
                "kind": "oel.observation_packet",
                "object_id": "target",
                "frame": "ITRF",
                "normalized_units": {"position": "km", "velocity": "km/s", "time": "s"},
                "observations": [
                    {"time_s": 0.0, "position_eci_km": [7000, 0, 0]},
                    {"time_s": 10.0, "position_eci_km": [7000, 75, 0]},
                    {"time_s": 20.0, "position_eci_km": [7000, 150, 0]},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="frame"):
        validate("sequential_ekf", _sequential_settings(fit_duration_s=None), {"observations": bad})


def test_gnss_receipt_reuses_receiver_solver_and_retains_code_holdout(tmp_path: Path) -> None:
    example = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/spaceborne_gnss.py"))
    rows, product, _orbit, _truth = example["fixture"](("G",))
    rotation = example["rotation"]
    receiver = tmp_path / "receiver.json"
    precise = tmp_path / "precise.json"
    receiver.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    precise.write_text(json.dumps(precise_input(product)), encoding="utf-8")
    settings = {
        "receiver": "receiver",
        "precise": "precise",
        "product_mode": "precise",
        "fit_count": 13,
        "acquisition_count": 6,
        "systems": ["G"],
        "numeric_backend": "python",
        "rotation_matrices": [rotation(10.0 * index).tolist() for index in range(len(rows))],
        "orbit_step_s": 10.0,
    }
    receipt = run(
        "gnss_code",
        settings,
        {"receiver": receiver, "precise": precise},
        tmp_path / "gnss_receipt",
    )
    assert receipt["solver_report"]["mode"] == "code"
    assert receipt["fit"]["count"] == 7
    assert receipt["holdout"]["count"] == 2
    assert all(row["assimilated"] is False for row in receipt["holdout"]["records"])
    assert receipt["measurement_terms"]
    from sim.tests.test_receipt_handoff import check_od_transfer

    for method in ("gnss_code", "gnss_positions", "gnss_phase"):
        check_od_transfer(tmp_path, method, settings, {"receiver": receiver, "precise": precise})
    assert receipt["direct_solver_parity"]["holdout_assimilated"] is False
