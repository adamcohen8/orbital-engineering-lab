"""Read-only native signal predictions used by ORBINT and engineering clients.

The functions in this module are adapters around the authoritative radio, SLR,
and GNSS measurement owners.  They deliberately return predicted values and
correction ledgers without returning the observed value from a request.  This
makes it possible to construct a forecast before a held-out measurement is
available.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from numbers import Real
from typing import Any

import numpy as np

from sim.estimation.gnss_measurements import code_block
from sim.estimation.radiometric import predict_radio as _predict_radio
from sim.slr_tracking import predict_slr_two_way_time_of_flight_s

SCHEMA = "oel.measurement_prediction.signals.v1"


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    return float(value)


_MEASUREMENT_KEYS = frozenset(
    {
        "observed",
        "source_sha256",
        "record_sha256",
        "source_record",
        "observed_time_of_flight_s",
        "observed_two_way_range_km",
        "time_of_flight_s",
        "two_way_range_km",
        "range_km",
        "doppler_hz",
        "doppler_cycles",
        "pseudorange_m",
        "native",
        "code_m",
        "phase_m",
        "phase_var",
        "geometry_free_m",
        "phase_counts",
    }
)


def _without_measurements(value: Any) -> Any:
    """Copy JSON-like request metadata without native/observed measurements."""

    if isinstance(value, Mapping):
        return {
            str(key): _without_measurements(item) for key, item in value.items() if str(key) not in _MEASUREMENT_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_without_measurements(item) for item in value]
    if isinstance(value, np.ndarray):
        return _without_measurements(value.tolist())
    if isinstance(value, np.generic):
        return _without_measurements(value.item())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _jsonable(value: Any) -> Any:
    """Convert small public request metadata to deterministic JSON values."""

    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _digest(value: Any) -> str:
    raw = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _request_identity(request: Mapping[str, Any], *, excluded: Sequence[str] = ()) -> str:
    """Digest request metadata while excluding measured values by design."""

    value = copy.deepcopy(dict(request))
    for name in excluded:
        value.pop(name, None)
    return _digest(_without_measurements(value))


def _output(*, profile: str, request_sha256: str, epoch_s: float | None, values: list[dict], ledger: Any, **extra):
    result = {
        "schema": SCHEMA,
        "profile": profile,
        "request_sha256": request_sha256,
        "epoch_s": None if epoch_s is None else _finite(epoch_s, "epoch_s"),
        "values": values,
        "corrections": copy.deepcopy(ledger),
        **extra,
    }
    result = _jsonable(result)
    result["sha256"] = _digest(result)
    return result


def predict_radio_signal(
    request: Mapping[str, Any],
    spacecraft_position_km: Callable[[float], Sequence[float]],
    *,
    epoch_jd_utc: float | None = None,
    clock_adjustments: Mapping[str, float] | None = None,
    clock_drifts: Mapping[str, float] | None = None,
    range_bias_km: float = 0.0,
    events: Sequence[Mapping[str, Any]] = (),
    bind_schedule: bool = False,
    numeric_backend: str = "rust",
) -> dict[str, Any]:
    """Predict one receive-tagged radio range or Doppler request.

    ``request`` follows ``oel.radio.v1``.  It may contain an ``observed``
    value for compatibility with the OD row contract.  That value is removed
    before validation and cannot affect the prediction or request digest.
    """

    if not isinstance(request, Mapping):
        raise ValueError("radio request must be a mapping")
    row = copy.deepcopy(dict(request))
    row["observed"] = 0.0
    try:
        value, timeline = _predict_radio(
            row,
            spacecraft_position_km,
            epoch_jd_utc=epoch_jd_utc,
            clock_adjustments=None if clock_adjustments is None else dict(clock_adjustments),
            clock_drifts=None if clock_drifts is None else dict(clock_drifts),
            range_bias_km=_finite(range_bias_km, "range_bias_km"),
            events=tuple(copy.deepcopy(events)),
            numeric_backend=numeric_backend,
        )
    except (KeyError, TypeError, IndexError, ValueError, ArithmeticError) as exc:
        raise ValueError(f"radio prediction failed: {exc}") from exc
    units = (
        "km"
        if row["observable"] == "range" and row["units"] == ["km"]
        else ("s" if row["observable"] == "range" else ("cycles" if row["units"] == ["cycles"] else "Hz"))
    )
    return _output(
        profile="radio",
        request_sha256=_request_identity(
            dict(
                request=request,
                epoch_jd_utc=epoch_jd_utc,
                clock_adjustments=clock_adjustments,
                clock_drifts=clock_drifts,
                range_bias_km=range_bias_km,
                events=events,
            )
        ),
        epoch_s=row["time_s"],
        values=[
            {
                "observable": row["observable"],
                "value": _finite(value, "predicted radio value"),
                "units": units,
                "time_s": _finite(row["time_s"], "time_s"),
                "event": row["epoch_event"],
            }
        ],
        ledger=timeline,
        participants=copy.deepcopy(row["participants"]),
        **(
            {"schedule_sha256": _request_identity(dict(request=request, epoch_jd_utc=epoch_jd_utc))}
            if bind_schedule
            else {}
        ),
    )


def predict_laser_signal(
    request: Mapping[str, Any],
    *,
    state_at_offset_s: Callable[[float], Sequence[float]] | None = None,
    state_at_jd_utc: Callable[[float], Sequence[float]] | None = None,
    bind_schedule: bool = False,
) -> dict[str, Any]:
    """Predict a passive-reflector two-way laser time of flight.

    The request uses the public SLR prediction contract.  Either an elapsed
    time state function or an absolute-JD state function must be supplied.
    The normal-point observed time is never read or returned.
    """

    if not isinstance(request, Mapping):
        raise ValueError("laser request must be a mapping")
    row = dict(request)
    epoch_jd_utc = row.get("epoch_jd_utc", row.get("time_jd_utc"))
    station_ecef_km = row.get("station_ecef_km")
    if station_ecef_km is None and isinstance(row.get("station_metadata"), Mapping):
        station_ecef_km = row["station_metadata"].get("ecef_km")
    if epoch_jd_utc is None or "epoch_event" not in row or station_ecef_km is None:
        raise ValueError("laser request requires epoch_jd_utc/time_jd_utc, epoch_event and station ECEF coordinates")
    if (state_at_offset_s is None) == (state_at_jd_utc is None):
        raise ValueError("supply exactly one laser state function")
    frame_model = row.get("frame_model", "simple")
    if frame_model == "hpop_like" and not row.get("eop_path"):
        raise ValueError("hpop_like laser prediction requires eop_path")
    epoch_offset_s = _finite(row.get("epoch_offset_s", row.get("time_s", 0.0)), "epoch_offset_s")
    kwargs = dict(
        epoch_jd_utc=_finite(epoch_jd_utc, "epoch_jd_utc"),
        epoch_event=row["epoch_event"],
        station_ecef_km=station_ecef_km,
        frame_model=frame_model,
        eop_path=row.get("eop_path"),
        aggregate_one_way_range_correction_km=_finite(
            row.get("aggregate_one_way_range_correction_km", 0.0), "aggregate_one_way_range_correction_km"
        ),
        max_iterations=row.get("max_iterations", 12),
        tolerance_s=_finite(row.get("tolerance_s", 1.0e-13), "tolerance_s"),
        clock_offset_s=_finite(row.get("clock_offset_s", 0.0), "clock_offset_s"),
        earth_shapiro_mu_km3_s2=_finite(row.get("earth_shapiro_mu_km3_s2", 0.0), "earth_shapiro_mu_km3_s2"),
    )
    if state_at_offset_s is not None:
        kwargs.update(state_at_jd_utc=None, state_at_offset_s=state_at_offset_s, epoch_offset_s=epoch_offset_s)
    else:
        kwargs["state_at_jd_utc"] = state_at_jd_utc
    try:
        result = predict_slr_two_way_time_of_flight_s(**kwargs)
    except (KeyError, TypeError, IndexError, ValueError, ArithmeticError) as exc:
        raise ValueError(f"laser prediction failed: {exc}") from exc
    return _output(
        profile="laser",
        request_sha256=_request_identity(row, excluded=("observed_time_of_flight_s", "observed_two_way_range_km")),
        epoch_s=epoch_offset_s if state_at_offset_s is not None else None,
        values=[
            {"observable": "two_way_time_of_flight", "value": result["predicted_time_of_flight_s"], "units": "s"},
            {"observable": "two_way_range", "value": result["predicted_two_way_range_km"], "units": "km"},
        ],
        ledger=result,
        epoch_event=result["epoch_event"],
        **(
            {
                "schedule_sha256": _request_identity(
                    row, excluded=("clock_offset_s", "aggregate_one_way_range_correction_km")
                )
            }
            if bind_schedule
            else {}
        ),
    )


def _gnss_schedule(epoch):
    """Project calibration and geometry before requesting any transmitter state."""
    if type(epoch.get("receiver_clock_applied")) is not bool:
        raise ValueError("Declare the receiver clock convention")
    schedule = {k: epoch[k] for k in ("receiver_clock_applied", "receiver_offset_m", "cislunar") if k in epoch}
    schedule["tag"] = _finite(epoch.get("tag"), "GNSS tag")
    schedule["signals"] = []
    seen = set()
    for signal in epoch.get("signals", ()):
        sv = signal.get("sv")
        if not isinstance(sv, str) or not sv or sv in seen:
            raise ValueError("Require unique GNSS transmitter identities")
        seen.add(sv)
        bias = np.asarray(signal.get("code_bias_m"), dtype=float)
        if bias.shape != (2,) or not np.isfinite(bias).all():
            raise ValueError("Declare both code bias corrections")
        selected = {
            k: signal[k] for k in ("sv", "transmitter_offset_m", "code_ids", "frequencies_hz", "weights") if k in signal
        }
        # The OD owner also serves observed data. Its product-gap audit
        # copies native fields, so supply an empty container for forecasts.
        schedule["signals"].append(dict(selected, code_bias_m=bias.tolist(), native={}))
    if not seen:
        raise ValueError("Provide at least one scheduled signal")
    return schedule


def predict_gnss_code(
    epoch: Mapping[str, Any],
    product: Any,
    receiver_ecef_m: Sequence[float],
    receiver_clock_m: float,
    *,
    inter_system_bias_m: float = 0.0,
    allow_missing: bool = False,
    bind_schedule: bool = False,
    numeric_backend: str = "rust",
) -> dict[str, Any]:
    """Predict ionosphere-free GNSS code rows from an as-of product.

    ``epoch`` is the normalized output of ``gnss_measurements.observations``.
    Product availability and transmitter clocks remain owned by the GNSS
    product implementation.  Native code and phase measurements are omitted
    from the result so the function is safe for held-out forecasts.
    """

    if not isinstance(epoch, Mapping):
        raise ValueError("GNSS epoch must be a mapping")
    receiver = np.asarray(receiver_ecef_m, dtype=float)
    if receiver.shape != (3,) or not np.isfinite(receiver).all():
        raise ValueError("receiver_ecef_m must contain three finite values")
    receipt = getattr(product, "receipt", None)
    if not isinstance(receipt, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}", receipt):
        raise ValueError("Use a GNSS product identifier or digest as the receipt")
    epoch = _gnss_schedule(epoch)
    clock = _finite(receiver_clock_m, "receiver_clock_m")
    bias = _finite(inter_system_bias_m, "inter_system_bias_m")
    try:
        rows, rejected = code_block(
            epoch, product, receiver, clock, isb=bias, allow_missing=allow_missing,
            numeric_backend=numeric_backend,
        )
    except (KeyError, TypeError, IndexError, ValueError, ArithmeticError) as exc:
        raise ValueError(f"GNSS prediction failed: {exc}") from exc
    values = []
    for signal, predicted, los, ledger in rows:
        values.append(
            {
                "sv": signal["sv"],
                "observable": "ionosphere_free_code",
                "value": _finite(predicted, "predicted GNSS code"),
                "units": "m",
                "line_of_sight": np.asarray(los, dtype=float).tolist(),
                "ledger": dict(ledger, product=receipt),
            }
        )
    tag = epoch.get("tag")
    safe_rejected = [_without_measurements(item) for item in rejected]
    return _output(
        profile="gnss_code",
        request_sha256=_request_identity(
            {"epoch": epoch, "receiver_ecef_m": receiver.tolist(), "receiver_clock_m": clock, "isb_m": bias}
        ),
        epoch_s=None if tag is None else _finite(tag, "GNSS tag"),
        values=values,
        ledger={"rejected": safe_rejected, "product": receipt},
        available_through_gps_s=getattr(product, "cutoff", None),
        **({"schedule_sha256": _request_identity(dict(epoch=epoch, product=receipt))} if bind_schedule else {}),
    )


def predict_camera_signal(request, *, target, observer):
    """Retarded astrometric camera angles for one declared receive-time attitude."""
    from .deep_space_tracking import predict_camera_bearing

    if (
        set(request) != {"profile", "receive_s", "rotation", "available_s", "issue_cutoff_s"}
        or request["profile"] != "camera"
    ):
        raise ValueError("Declare camera profile, receive time, rotation, availability and cutoff")
    if _finite(request["available_s"], "available_s") > _finite(request["issue_cutoff_s"], "issue_cutoff_s"):
        raise ValueError("Camera pointing unavailable at issue")
    rotation = np.asarray(request["rotation"], dtype=float)
    if (
        rotation.shape != (3, 3)
        or not np.isfinite(rotation).all()
        or not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-10)
        or np.linalg.det(rotation) < 0
    ):
        raise ValueError("Require a right-handed orthonormal camera rotation")
    receive = _finite(request["receive_s"], "receive_s")
    result = predict_camera_bearing([target, observer], receive, camera_rotation_at=lambda _: rotation)
    endpoints = [
        dict(name=e.name, frame=e.frame, origin=e.origin, time_scale=e.time_scale, source=e.source)
        for e in (target, observer)
    ]
    return _output(
        profile="camera",
        request_sha256=_digest(dict(request=request, endpoints=endpoints)),
        epoch_s=receive,
        values=[
            dict(observable=name, value=float(x), units="rad")
            for name, x in zip(("azimuth", "elevation"), result.value, strict=True)
        ],
        ledger=result.path.to_dict(),
        endpoints=endpoints,
    )


def predict_signal(request: Mapping[str, Any], **kwargs) -> dict[str, Any]:
    """Dispatch a typed radio, laser, or GNSS code prediction request."""

    if not isinstance(request, Mapping):
        raise ValueError("signal request must be a mapping")
    profile = request.get("profile") or request.get("kind")
    if profile == "camera":
        return predict_camera_signal(request, **kwargs)
    if profile in ("radio", "radiometric"):
        try:
            spacecraft_position_km = kwargs.pop("spacecraft_position_km")
        except KeyError as exc:
            raise ValueError("radio dispatch requires spacecraft_position_km") from exc
        return predict_radio_signal(request, spacecraft_position_km, **kwargs)
    if profile in ("laser", "slr"):
        return predict_laser_signal(request, **kwargs)
    if profile in ("gnss", "gnss_code"):
        try:
            epoch, product = request["epoch"], request["product"]
            return predict_gnss_code(
                epoch,
                product,
                request["receiver_ecef_m"],
                request["receiver_clock_m"],
                inter_system_bias_m=request.get("inter_system_bias_m", 0.0),
                allow_missing=request.get("allow_missing", False),
                bind_schedule=kwargs.get("bind_schedule", False),
                numeric_backend=kwargs.get("numeric_backend", "rust"),
            )
        except KeyError as exc:
            raise ValueError(f"GNSS dispatch missing {exc.args[0]}") from exc
    raise ValueError("unsupported signal profile")


__all__ = ["SCHEMA", "predict_gnss_code", "predict_laser_signal", "predict_radio_signal", "predict_signal"]
