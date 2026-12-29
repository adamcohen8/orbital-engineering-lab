"""Closed JSON interface for reduced Earth ground forecasts and shared station errors."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from sim.data_io.common import strict_json
from sim.data_io.time import at, parse_time
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.frame_time import epoch_julian_date, tai_minus_utc
from sim.numeric_backend import normalize_numeric_backend
from sim.utils.io import read_regular_file_nofollow

from .augmented_dynamics import AugmentedONPDynamics, canonical_digest
from .measurement_evidence import GROUND
from .measurement_prediction import SCHEMA, predict_measurements
from .tracking_measurements import TrackingMeasurementModel
from .uncertainty_propagation import (
    UncertaintyLedger,
    UncertaintySource,
    build_uncertainty_packet,
    propagate_linear_uncertainty,
)


def _fields(value, required, optional=""):
    keys = set(required.split())
    if not isinstance(value, dict) or not keys <= value.keys() or set(value) - keys - set(optional.split()):
        raise ValueError(f"Expected only declared forecast fields including {required}")


def _number(x):
    if type(x) not in (float, int) or not math.isfinite(x):
        raise ValueError("Expected finite forecast data")
    return x


def _array(x, shape):
    if not isinstance(x, list) or len(x) != shape[0]:
        raise ValueError("Invalid forecast array dimensions")
    for item in x:
        if len(shape) == 1:
            _number(item)
        else:
            _array(item, shape[1:])


def _id(x):
    if not isinstance(x, str) or not x.strip() or not x.isprintable():
        raise ValueError("Expected a forecast identifier")


def _ground(row, epoch, frame):
    _fields(
        row,
        "measurement_id time_s kind available_s station_id station components units uncertainty measurement_semantics",
        "mask partition time_jd_utc inertial_frame time_system",
    )
    station = row["station"]
    _fields(station, "id lat_deg lon_deg alt_km")
    _id(station["id"])
    _id(row["measurement_id"])
    if (
        station["id"] != row["station_id"]
        or abs(_number(station["lat_deg"])) > 90
        or abs(_number(station["lon_deg"])) > 360
    ):
        raise ValueError("Invalid geodetic station")
    _number(station["alt_km"])
    t = _number(row["time_s"])
    _number(row["available_s"])
    if row.get("time_system", "UTC") != "UTC" or row.get("inertial_frame", frame) != frame:
        raise ValueError("Inconsistent frame or time scale")
    if tai_minus_utc(at(epoch, t)) != tai_minus_utc(epoch):
        raise ValueError("Split a reduced forecast across leap boundaries")
    jd = epoch_julian_date(at(epoch, t), "UTC")
    if abs(_number(row.get("time_jd_utc", jd)) - jd) > 5e-10:
        raise ValueError("Inconsistent UTC tags")
    if row["kind"] != "ground" or row["measurement_semantics"] != "reduced_geometric":
        raise ValueError("Expected explicitly reduced geometric ground measurements")
    names = row["components"]
    if (
        not isinstance(names, list)
        or not names
        or len(names) != len(set(names))
        or set(names) - GROUND.keys()
        or row["units"] != [GROUND[name] for name in names]
    ):
        raise ValueError("Incompatible forecast components or units")
    _fields(row["uncertainty"], "matrix")
    _array(row["uncertainty"]["matrix"], (len(names), len(names)))
    return dict(row, time_jd_utc=jd, inertial_frame=frame, time_system="UTC")


def predict(request):
    """Predict an explicit schedule. The availability time is that of the plan."""
    _fields(request, "epoch_utc issue_cutoff_s trajectory requests", "include_jacobian numeric_backend")
    trajectory = request["trajectory"]
    _fields(trajectory, "object_id frame times_s states")
    _id(trajectory["object_id"])
    frame = trajectory["frame"]
    if frame not in ("EME2000", "GCRF") or type(request.get("include_jacobian", False)) is not bool:
        raise ValueError("Declare Earth inertial axes and a boolean derivative option")
    epoch = parse_time(request["epoch_utc"])
    count = len(trajectory["times_s"])
    _array(trajectory["times_s"], (count,))
    _array(trajectory["states"], (count, 6))
    rows = [_ground(row, epoch, frame) for row in request["requests"]]
    model = TrackingMeasurementModel(
        AugmentedONPDynamics(
            propagator=OrbitPropagator(numeric_backend=normalize_numeric_backend(request.get("numeric_backend"))),
            context=OrbitContext(EARTH_MU_KM3_S2, 100.0),
            environment={},
        ),
        inertial_frame=frame,
        target=trajectory["object_id"],
    )
    packet = predict_measurements(
        model,
        dict(trajectory, center="Earth", epoch=request["epoch_utc"]),
        rows,
        issue_cutoff_s=_number(request["issue_cutoff_s"]),
        include_jacobian=request.get("include_jacobian", False),
    )

    for row in packet["rows"]:
        row["above_geometric_horizon"] = None
        if row["status"] == "predicted" and "elevation_deg" in row["components"]:
            row["above_geometric_horizon"] = row["predicted"][row["components"].index("elevation_deg")] >= 0
    packet["summary"]["below_horizon"] = sum(r["above_geometric_horizon"] is False for r in packet["rows"])
    packet["schedule_sha256"] = canonical_digest(request)
    packet["sha256"] = canonical_digest({k: v for k, v in packet.items() if k != "sha256"})
    return packet


def propagate(prediction, request):
    """Condition on the retained trajectory. Add a constant random station bias once."""
    from scipy.linalg import block_diag

    _fields(request, "common_station_sigma")
    if prediction.get("schema") != SCHEMA or canonical_digest(
        {k: v for k, v in prediction.items() if k != "sha256"}
    ) != prediction.get("sha256"):
        raise ValueError("Prediction identity mismatch")
    rows = [r for r in prediction["rows"] if r["status"] == "predicted"]
    if not rows or len(rows) > 512:
        raise ValueError("Expected 1 to 512 available epochs in a station block")
    first = rows[0]
    components = first["components"]
    units = first["units"]
    station = first["provenance"]["station_id"]
    if len({r["time_s"] for r in rows}) != len(rows) or any(
        r["kind"] != "ground"
        or r["provenance"]["station_id"] != station
        or r["components"] != components
        or r["units"] != units
        for r in rows
    ):
        raise ValueError("Use one station and one ordered component block per distinct epoch")
    sigma = request["common_station_sigma"]
    _fields(sigma, " ".join(components))
    values = [_number(sigma[k]) for k in components]
    if min(values) < 0:
        raise ValueError("A standard deviation cannot be negative")
    ledger = UncertaintyLedger(
        (
            UncertaintySource(
                "station_bias",
                "bias",
                np.diag(np.square(values)),
                scope="station",
                units=tuple(units),
                provenance=station,
            ),
            UncertaintySource(
                "instrument",
                "measurement",
                block_diag(*(r["covariance"] for r in rows)),
                scope="independent_epochs",
                units=tuple(units) * len(rows),
                provenance=prediction["sha256"],
            ),
        )
    )
    identity = [np.eye(len(components))] * len(rows)
    forecast = propagate_linear_uncertainty(
        transitions=identity,
        measurement_partials=identity,
        ledger=ledger,
        initial_source_ids=["station_bias"],
        measurement_source_ids=["instrument"],
    )
    return build_uncertainty_packet(
        ledger=ledger,
        forecast=forecast,
        metadata=dict(
            prediction_sha256=prediction["sha256"],
            station_id=station,
            units=units * len(rows),
            order=[[row["measurement_id"], k] for row in rows for k in components],
            scope="conditional on the supplied trajectory and assumed independent epoch noise plus shared station bias",
            qualification="unqualified",
            numerical_error="not estimated",
        ),
    )


def main(argv=None):
    from .physical_observability import analyze_physical_observability
    from .uncertainty_verification import calibrate_uncertainty_profile, verify_uncertainty_profile

    parser = argparse.ArgumentParser(description=__doc__)
    commands = dict(
        predict=lambda **kw: predict(kw),
        observability=lambda **kw: analyze_physical_observability(kw),
        propagate=propagate,
        calibrate=calibrate_uncertainty_profile,
        verify=verify_uncertainty_profile,
    )
    parser.add_argument("command", choices=commands)
    parser.add_argument("request", type=Path)
    args = parser.parse_args(argv)
    try:
        raw = read_regular_file_nofollow(args.request, max_bytes=64 * 1024 * 1024, min_bytes=1)
        result = commands[args.command](**strict_json(raw.decode("utf-8")))
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (ArithmeticError, KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
