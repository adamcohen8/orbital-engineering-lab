"""Synthetic two-body fit and prediction with frozen, disjoint observation epochs."""

from pathlib import Path

import numpy as np
import yaml

from sim.analysis.study_lifecycle import _semantic_sha256
from sim.api import SimulationWorkspace
from sim.dynamics.orbit import EARTH_MU_KM3_S2
from sim.estimation.epoch_evaluation import evaluate_artifact_at_epochs
from sim.estimation.orbit_determination import _state_error_metrics, solve_dynamics_orbit_determination
from sim.execution.confidence_campaign import file_digest
from sim.ingestion import build_basic_propagation_scenario, ingest_state_vector
from sim.observations import ingest_observations
from sim.scenarios import ScenarioArtifact

from .transfer_contracts import ceiling, declaration, evidence, history, required

BASE = Path("examples/engineering_confidence/od.yaml")
NAME = "synthetic_two_body_state_od"


def _default_spacecraft_specs():
    return {"mass_kg": 300.0, "drag_area_m2": 1.0, "solar_area_m2": 1.0, "cd": 2.2, "cr": 1.2}


def _synthetic_truth_payload(
    *, output_dir, duration_s, dt_s, dynamics_model, j2, initial_jd_utc, orbit_force_model=None, base_specs
):
    radius_km = 7000.0
    speed_km_s = float((EARTH_MU_KM3_S2 / radius_km) ** 0.5)
    packet = ingest_state_vector(
        object_id="target",
        role="target",
        position=[radius_km, 0.0, 0.0],
        velocity=[0.0, speed_km_s, 0.0],
        epoch_jd_utc=float(initial_jd_utc),
        source_label="public_engineering_confidence_fixture",
    )
    artifact = build_basic_propagation_scenario(
        packet,
        scenario_name="engineering_confidence_synthetic_truth",
        output_dir=output_dir / "truth_source",
        duration_s=float(duration_s),
        dt_s=float(dt_s),
        initial_jd_utc=float(initial_jd_utc),
        dynamics_model=dynamics_model,
        j2=j2,
    )
    raw = artifact.to_dict()
    raw.setdefault("objects", {}).setdefault("target", {}).setdefault("specs", {}).update(dict(base_specs))
    if orbit_force_model:
        raw.setdefault("simulator", {}).setdefault("dynamics", {}).setdefault("orbit", {}).update(orbit_force_model)
    return SimulationWorkspace().run_payload(raw)


def _observation_rows_from_truth(*, times_s, truth_state, rng, position_sigma_km, velocity_sigma_km_s):
    rows = []
    for time_s, state in zip(times_s, truth_state, strict=True):
        rows.append(
            {
                "time_s": float(time_s),
                "position_eci_km": (np.asarray(state[:3]) + rng.normal(0.0, position_sigma_km, 3)).tolist(),
                "velocity_eci_km_s": (np.asarray(state[3:6]) + rng.normal(0.0, velocity_sigma_km_s, 3)).tolist(),
                "position_sigma_km": float(position_sigma_km),
                "velocity_sigma_km_s": float(velocity_sigma_km_s),
            }
        )
    return rows


def design():
    baseline = yaml.safe_load(BASE.read_text())["baseline"]
    return {
        name: dict(
            baseline, duration_s=duration, holdout_duration_s=duration - baseline["fit_duration_s"], bias_km_s=bias
        )
        for name, duration, bias in (
            ("baseline", baseline["duration_s"], 0.0),
            ("biased", 600.0, 1e-5),
            ("long", 5400.0, 0.0),
        )
    }


def split(config):
    epochs = np.arange(0, config["duration_s"] + 1, config["dt_s"]).tolist()
    return {
        part: [t for t in epochs if (t <= config["fit_duration_s"]) == (part == "fit")] for part in ("fit", "holdout")
    }


def execute(config, root, *, holdout_offset_km=0.0):
    specs = _default_spacecraft_specs()
    jd = 2459669.5
    truth = _synthetic_truth_payload(
        output_dir=root,
        duration_s=config["duration_s"],
        dt_s=config["dt_s"],
        dynamics_model="two_body",
        j2=False,
        initial_jd_utc=jd,
        orbit_force_model={},
        base_specs=specs,
    )
    times = np.array(truth["time_s"])
    states = np.asarray(truth["truth_by_object"]["target"])[:, :6]
    rows = _observation_rows_from_truth(
        times_s=times,
        truth_state=states,
        rng=np.random.default_rng(config["rng_seed"]),
        position_sigma_km=config["position_sigma_km"],
        velocity_sigma_km_s=config["velocity_sigma_km_s"],
    )
    for row in rows:
        row["jd_utc"] = jd + row["time_s"] / 86400
        row["velocity_eci_km_s"][0] += config["bias_km_s"]
        if row["time_s"] > config["fit_duration_s"]:
            row["position_eci_km"][0] += holdout_offset_km
    packet = ingest_observations(
        object_id="target",
        observations=rows,
        source_label="synthetic_oel_truth_plus_seeded_noise",
        default_position_sigma_km=config["position_sigma_km"],
        default_velocity_sigma_km_s=config["velocity_sigma_km_s"],
        source_metadata={"rng_seed": config["rng_seed"], "truth_model": "two_body", "j2": False},
    )
    solution = solve_dynamics_orbit_determination(
        packet,
        output_dir=root / "od_fit",
        estimate="state",
        dynamics_model="two_body",
        j2=False,
        base_specs=specs,
        **{k: config[k] for k in ("fit_duration_s", "holdout_duration_s", "dt_s", "max_nfev")},
    )
    artifact = ScenarioArtifact.from_yaml(solution["materialized_prediction_config_path"])
    epochs, predicted = evaluate_artifact_at_epochs(artifact, object_id="target", epochs_s=times)
    return dict(
        config=config,
        truth=states.tolist(),
        observations=rows,
        prediction=predicted.tolist(),
        epochs=epochs.tolist(),
        truth_epochs=times.tolist(),
        success=solution["solver"]["success"],
        partition=solution["observation_partition"],
        counts={k: solution[k + "_observation_count"] for k in ("fit", "holdout")},
    )


def metrics(config, raw):
    parts = split(config)
    expected = parts["fit"] + parts["holdout"]
    if (
        raw["epochs"] != expected
        or raw["truth_epochs"] != expected
        or [r["time_s"] for r in raw["observations"]] != expected
        or raw["counts"] != {k: len(v) for k, v in parts.items()}
    ):
        raise ValueError("Observation split or epoch mismatch")
    result = {"solved": int(raw["success"])}
    for key, epochs in parts.items():
        select = np.isin(expected, epochs)
        truth = np.asarray(raw["truth"])[select]
        prediction = np.asarray(raw["prediction"])[select]
        result[key + "_rms_m"] = _state_error_metrics(prediction, truth[:, :3], truth[:, 3:6])["position_rms_m"]
    return result


def requirements():
    table = yaml.safe_load(BASE.read_text())["tolerances"]
    return [required("solved")] + [ceiling(k + "_rms_m", "m", table[k + "_rms_m"]) for k in ("fit", "holdout")]


def models(digest, c):
    return {
        "estimator": declaration(
            digest,
            "sim.estimation.orbit_od_solver.solve_dynamics_orbit_determination",
            "target",
            "two_body",
            ["solved", "fit_rms_m", "holdout_rms_m"],
            {
                "epoch": ("input", "s", "scenario", [0, c["duration_s"]]),
                "prediction_epoch": ("output", "s", "ECI ephemeris", [0, c["duration_s"]]),
            },
            "Seeded synthetic ECI states in a two-body orbit. No independent measurement.",
            end=c["duration_s"],
            gap=c["dt_s"],
        )
    }


def baseline_links(spec, model):
    source = Path("examples/engineering_confidence/transfer.md")
    for part, residual in (("fit", 1.769777), ("holdout", 2.029699)):
        key = "synthetic_" + part
        metric = part + "_rms_m"
        model["references"].append(key)
        spec["references"][key] = dict(
            scope_sha256=_semantic_sha256(model["scope"]),
            metric=metric,
            method="synthetic_truth",
            source=str(source),
            source_sha256=file_digest(source),
            tested=model["limits"],
            units="m",
            tolerance=next(r["limit"] for r in requirements() if r["metric"] == metric),
            residual=residual,
            disposition="accepted",
            valid_from="2026-12-12",
            valid_until="2026-12-12",
            supersedes=[],
        )


def extract(c, raw, models):
    values = metrics(c, raw)
    part = raw["partition"]
    if (
        part["strategy"] != "time_window"
        or part["excluded_observation_count"]
        or any(
            part[k + "_duration_s"] != c[k + "_duration_s"] or part[k + "_observation_count"] != len(v)
            for k, v in split(c).items()
        )
    ):
        raise ValueError("Inconsistent solver partition")
    rows = [
        dict(time_s=t, epoch=t, prediction_epoch=u) for t, u in zip(raw["truth_epochs"], raw["epochs"], strict=True)
    ]
    return evidence(requirements(), values, {"estimator": history(models["estimator"], rows)})
