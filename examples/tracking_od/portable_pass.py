"""First joint ORBINT increment: a reduced ground pass.

The default schedule fits through 420 s and forecasts 480 through 720 s.
Use visible=True for the earlier 120 s issue and five visible measurements
from 180 through 420 s. Both schedules withhold future observation values and
the full-file digest from the analyst. U2 is
the shared uncertainty owner and is called through
``sim.estimation.forecast_tools.propagate``.

``generate()`` returns a JSON-ready packet with a sealed B reconstruction under
``history`` and the exact U1/U2 request/result pairs.  ``replay()`` consumes
that packet only, so the packet can be relocated without the original files.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from sim.analysis.tracking_od import TrackingOdProblem
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.frames import frame_context_from_mapping
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.forecast_tools import predict, propagate
from sim.estimation.ground_station_od import solve_ground_station_measurement_od
from sim.interchange.ccsds_tdm import (
    TdmHeader,
    TdmMessage,
    TdmMetadata,
    TdmSegment,
    read_tdm_kvn,
    serialize_tdm_kvn,
)
from sim.orbint.reconstruction import reconstruct
from sim.tracking_data import normalize_tdm_tracking_dataset

ROOT = Path(__file__).resolve().parents[2]
TDM_PATH = Path(__file__).with_name("public_reduced_geometric_azel_range.tdm")
PROBLEM_PATH = Path(__file__).with_name("public_tdm_fit_holdout_problem.json")
SCHEMA = "oel.orbint.portable_pass.v1"
U1_SCHEMA = "oel.measurement_prediction.v1"
U2_SCHEMA = "oel.uncertainty_propagation.v1"
_COMPONENTS = ("azimuth_deg", "elevation_deg", "range_km")
_UNITS = ("deg", "deg", "km")
_COMMON_STATION_SIGMAS = {
    "azimuth_deg": 0.002,
    "elevation_deg": 0.002,
    "range_km": 0.005,
}


def _json(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, Mapping):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("portable packet contains a non-finite value")
    return value


def _seal(value: Mapping[str, Any]) -> dict[str, Any]:
    result = _json(value)
    result["sha256"] = canonical_digest(result)
    return result


def _verify_seal(value: Mapping[str, Any]) -> None:
    digest = value.get("sha256")
    if not isinstance(digest, str) or canonical_digest({k: v for k, v in value.items() if k != "sha256"}) != digest:
        raise ValueError("portable packet checksum mismatch")


def _truncate_tdm(message: TdmMessage, cutoff_s: float) -> TdmMessage:
    """Return a new TDM containing only records available at the cutoff."""

    if len(message.segments) != 1:
        raise ValueError("the portable fixture must contain one TDM segment")
    segment = message.segments[0]
    observations = segment.observations
    first = float(observations[0].epoch_tai_seconds)
    kept = tuple(item for item in observations if float(item.epoch_tai_seconds) - first <= cutoff_s + 1e-9)
    if not kept:
        raise ValueError("cutoff removed every TDM record")
    values = dict(segment.metadata.values)
    values["STOP_TIME"] = kept[-1].epoch_utc
    truncated_segment = TdmSegment(
        metadata=TdmMetadata(values),
        observations=kept,
        metadata_comments=segment.metadata_comments,
        data_comments=segment.data_comments,
    )
    header = TdmHeader(
        version=message.header.version,
        # The original fixture carries a later creation stamp (t=900 s).  A
        # discovery copy issued at t=420 must not claim that later availability.
        creation_date=kept[-1].epoch_utc,
        originator=message.header.originator,
        message_id=message.header.message_id,
    )
    return TdmMessage(
        header=header,
        segments=(truncated_segment,),
        header_comments=message.header_comments,
    )


def _write_discovery_inputs(root: Path, tdm_path: Path, problem_path: Path, cutoff_s: float) -> tuple[Path, Path]:
    """Materialize only the truncated B input and its manifest."""

    discovery_tdm = root / "discovery.tdm"
    text = serialize_tdm_kvn(_truncate_tdm(read_tdm_kvn(tdm_path), cutoff_s))
    discovery_tdm.write_text(text, encoding="utf-8")
    raw_problem = json.loads(problem_path.read_text(encoding="utf-8"))
    station = raw_problem["stations"][0]
    manifest = {
        "schema": "oel.orbint.sources.v1",
        "object_id": raw_problem["object_id"],
        "epoch_utc": raw_problem["initial_state_epoch_utc"],
        "gap_s": 60.0,
        "sources": [
            {
                "id": "public-pass-discovery",
                "file": discovery_tdm.name,
                "format": "tdm",
                "sha256": _bytes_sha256(discovery_tdm.read_bytes()),
                "frame": "AZEL",
                "instrument": station["station_id"],
                "native_id": raw_problem["object_id"],
                "parents": [],
                "group": "public-pass",
                "role": "fit",
                "available_s": cutoff_s,
                "errors": "declared reduced geometric sigmas",
                "corrections": "already reduced; no additional corrections",
            }
        ],
    }
    manifest_path = root / "sources.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return discovery_tdm, manifest_path


def _bytes_sha256(value: bytes) -> str:
    import hashlib

    return hashlib.sha256(value).hexdigest()


def _discovery_assessment(message: TdmMessage, problem: TrackingOdProblem, root: Path) -> list[float]:
    stations = [station.native_mapping() for station in problem.stations]
    normalized = normalize_tdm_tracking_dataset(
        message,
        stations=stations,
        measurement_semantics=problem.measurement_semantics,
        angle_sigma_deg=problem.angle_sigma_deg,
        range_sigma_km=problem.range_sigma_km,
        expected_object_id=problem.object_id,
    )
    first_tai = float(normalized["first_epoch_tai_seconds"])
    rows = []
    for row in normalized["measurement_rows"]:
        item = dict(row)
        item["time_s"] = float(row["time_tai_seconds"]) - first_tai
        rows.append(item)
    context = frame_context_from_mapping(
        {"model": problem.frame_model}, jd_utc_start=float(normalized["first_epoch_jd_utc"]), source="portable_pass"
    )
    report = solve_ground_station_measurement_od(
        rows,
        object_id=problem.object_id,
        output_dir=root / "od",
        initial_state_eci_km_s=problem.initial_state_eci_km_km_s,
        initial_state_source="public-pass-discovery-prefix",
        fit_duration_s=problem.fit_duration_s,
        holdout_duration_s=0.0,
        partition_boundary_tolerance_s=0.0,
        dt_s=problem.integration_step_s,
        dynamics_model=problem.dynamics_model,
        j2=problem.j2,
        max_nfev=problem.max_nfev,
        robust_loss=problem.robust_loss,
        robust_f_scale=problem.robust_f_scale,
        sigma_clip_threshold=problem.sigma_clip_threshold,
        frame_context=context,
        scenario_name=problem.name,
    )
    return report["fitted_state_eci_km_s"]


def _propagate_states(initial_state: list[float], times_s: tuple[float, ...]) -> list[list[float]]:
    """Propagate only the future trajectory through the maintained ONP owner."""

    propagator = OrbitPropagator(model="two_body", numeric_backend="python", integrator="rk4")
    context = OrbitContext(EARTH_MU_KM3_S2, 100.0)
    state = np.asarray(initial_state, dtype=float)
    result = []
    previous = 0.0
    for time_s in times_s:
        target = float(time_s)
        while previous < target - 1.0e-12:
            step = min(60.0, target - previous)
            state = propagator.propagate(state, step, previous, np.zeros(3), {}, context)
            previous += step
        result.append(state.tolist())
    return result


def _future_request(problem: TrackingOdProblem, state: list[float]) -> dict[str, Any]:
    station = problem.stations[0]
    sigma = [problem.angle_sigma_deg, problem.angle_sigma_deg, problem.range_sigma_km]
    requests = []
    start = int(problem.fit_duration_s // 60) + 1
    times = tuple(60.0 * i for i in range(start, start + 5))
    for index, time_s in enumerate(times, start=start):
        requests.append(
            {
                "measurement_id": f"tdm:0000:{index:08d}",
                "time_s": time_s,
                "kind": "ground",
                # This is the delivery time of the schedule.  It is not an
                # observation availability time and contains no measurement.
                "available_s": float(problem.fit_duration_s),
                "station_id": station.station_id,
                "station": station.native_mapping(),
                "components": list(_COMPONENTS),
                "units": list(_UNITS),
                "uncertainty": {"matrix": np.diag(np.square(sigma)).tolist()},
                "measurement_semantics": "reduced_geometric",
            }
        )
    return {
        "epoch_utc": problem.initial_state_epoch_utc,
        "issue_cutoff_s": float(problem.fit_duration_s),
        "trajectory": {
            "object_id": problem.object_id,
            "frame": "EME2000",
            "times_s": list(times),
            "states": _propagate_states(state, times),
        },
        "requests": requests,
        "include_jacobian": False,
    }


def _run_forecasts(request: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    prediction = predict(request)
    uncertainty_request = {"common_station_sigma": dict(_COMMON_STATION_SIGMAS)}

    uncertainty = propagate(prediction, uncertainty_request)
    return prediction, uncertainty_request, uncertainty


def _build(root: Path, tdm_path: Path, problem_path: Path, visible: bool) -> dict[str, Any]:
    cutoff_s = 120.0 if visible else 420.0
    discovery_tdm, manifest_path = _write_discovery_inputs(root, tdm_path, problem_path, cutoff_s)
    problem = TrackingOdProblem.from_mapping(json.loads(problem_path.read_text(encoding="utf-8")))
    if (
        problem.fit_duration_s != 420.0
        or problem.holdout_duration_s != 300
        or problem.dynamics_model != "two_body"
        or problem.j2
        or problem.integration_step_s != 60
        or problem.frame_model != "simple_gmst"
        or len(problem.stations) != 1
    ):
        raise ValueError("Use the published single-station two-body problem and split")
    if visible:
        problem = replace(problem, fit_duration_s=cutoff_s)
    state = _discovery_assessment(read_tdm_kvn(discovery_tdm), problem, root)
    history = reconstruct(manifest_path, cutoff_s=cutoff_s)
    if any(float(row["time_s"]) > cutoff_s for row in history["data"]["rows"]):
        raise ValueError("B history contains a post-cutoff row")
    request = _future_request(problem, state)
    prediction, uncertainty_request, uncertainty = _run_forecasts(request)
    if any(r["above_geometric_horizon"] is not visible for r in prediction["rows"]):
        raise ValueError("Unexpected geometry for this synthetic split")
    return _seal(
        {
            "schema": SCHEMA,
            "status": "completed",
            "question": "Which reduced ground-pass measurements can be predicted from the discovery history?",
            "issue_cutoff_s": cutoff_s,
            "history": history,
            "models": {"request": request, "result": prediction},
            "uncertainty": {"request": uncertainty_request, "result": uncertainty},
            "science": {
                "object_id": problem.object_id,
                "measurement_semantics": problem.measurement_semantics,
                "dynamics_model": problem.dynamics_model,
                "frame_model": problem.frame_model,
                "future_observation_values_included": False,
            },
            "limitations": [
                "This public increment uses one object, one WGS84 station and reduced geometric AZEL/range.",
                "The common station term is a declared synthetic control, not calibrated instrument covariance.",
                "All five scheduled elevations are positive on the same synthetic pass."
                if visible
                else "The five scheduled elevations are below the geometric horizon. No visible pass was verified.",
                "Prediction compatibility does not identify a unique operator intent.",
            ],
        }
    )


def generate(
    output_dir: str | Path | None = None,
    *,
    tdm_path: str | Path = TDM_PATH,
    problem_path: str | Path = PROBLEM_PATH,
    visible: bool = False,
) -> dict[str, Any]:
    """Generate the sealed B/U1/U2 packet, optionally writing a bundle."""

    if type(visible) is not bool:
        raise ValueError("Specify a boolean visible split")
    tdm = Path(tdm_path).expanduser().resolve()
    problem = Path(problem_path).expanduser().resolve()
    if output_dir is None:
        with tempfile.TemporaryDirectory(prefix="oel-portable-pass-") as temporary:
            return _build(Path(temporary), tdm, problem, visible)
    destination = Path(output_dir).expanduser()
    if destination.exists() or destination.is_symlink():
        raise ValueError("output_dir must be an absent, non-symlink path")
    destination.mkdir(parents=True)
    packet = _build(destination, tdm, problem, visible)
    (destination / "investigation.json").write_text(
        json.dumps(packet, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return packet


def replay(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Replay U1/U2 using only a relocated packet."""

    if not isinstance(packet, Mapping) or packet.get("schema") != SCHEMA:
        raise ValueError("portable packet schema mismatch")
    _verify_seal(packet)
    history = packet.get("history")
    if not isinstance(history, Mapping) or set(history) != {"data", "sha256"}:
        raise ValueError("portable packet history is not a sealed B reconstruction")
    if canonical_digest(history["data"]) != history["sha256"]:
        raise ValueError("B reconstruction checksum mismatch")
    data = history["data"]
    cutoff = packet["issue_cutoff_s"]
    if cutoff not in (120.0, 420.0) or data.get("mode") != "declared_delivery_cutoff" or data.get("cutoff_s") != cutoff:
        raise ValueError("history cutoff is inconsistent with the issued split")
    if any(float(row["time_s"]) > cutoff for row in data.get("rows", ())):
        raise ValueError("history exposes post-cutoff rows")
    models = packet.get("models")
    uncertainty = packet.get("uncertainty")
    if not isinstance(models, Mapping) or not isinstance(uncertainty, Mapping):
        raise ValueError("portable packet is missing model products")
    request = models.get("request")
    expected_prediction = models.get("result")
    uncertainty_request = uncertainty.get("request")
    expected_uncertainty = uncertainty.get("result")
    if not isinstance(request, Mapping) or not isinstance(expected_prediction, Mapping):
        raise ValueError("portable packet has invalid U1 request/result")
    if not isinstance(uncertainty_request, Mapping) or not isinstance(expected_uncertainty, Mapping):
        raise ValueError("portable packet has invalid U2 request/result")
    if request["issue_cutoff_s"] != cutoff or [r["time_s"] for r in request["requests"]] != [
        cutoff + 60 * i for i in range(1, 6)
    ]:
        raise ValueError("Unexpected forecast schedule")
    prediction = predict(request)

    propagated = propagate(prediction, uncertainty_request)
    if canonical_digest(prediction) != canonical_digest(expected_prediction):
        raise ValueError("U1 replay mismatch")
    if canonical_digest(propagated) != canonical_digest(expected_uncertainty):
        raise ValueError("U2 replay mismatch")
    return {"schema": "oel.orbint.portable_pass_replay.v1", "models": prediction, "uncertainty": propagated}


__all__ = ["SCHEMA", "U1_SCHEMA", "U2_SCHEMA", "generate", "replay"]
