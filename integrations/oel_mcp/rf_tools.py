"""Bounded public MCP access to OEL's deterministic single-link RF ledger.

The public communications owner consumes a declared link profile and same-epoch
geometry evidence.  This adapter keeps that boundary explicit: it reads one
authorized local profile document, validates bounded sample arrays and units,
then delegates to :func:`sim.pro_communications.link_budget.evaluate_pro_link_budget`.
It does not propagate an orbit, infer a ground site, schedule contacts, model
interference, communicate with a network, or write an evidence bundle.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from integrations.oel_mcp.contracts import ToolContract, handling_properties, object_schema
from integrations.oel_mcp.execution import cancellation_callback

RF_TOOL_IDS = ("oel.evaluate_rf_link_budget.v1",)

MAX_PROFILE_BYTES = 5_000_000
MAX_P676_TABLE_BYTES = 512_000
MAX_PROFILE_COUNT = 32
MAX_TIME_SAMPLES = 2_000

_PATH = {"type": "string", "minLength": 1, "maxLength": 2048}
_SAMPLE_ARRAY = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 2,
    "maxItems": MAX_TIME_SAMPLES,
}
_BOOLEAN_ARRAY = {
    "type": "array",
    "items": {"type": "boolean"},
    "minItems": 2,
    "maxItems": MAX_TIME_SAMPLES,
}
_OPTIONAL_SAMPLE_ARRAY = {
    "type": ["array", "null"],
    "items": {"type": "number"},
    "minItems": 2,
    "maxItems": MAX_TIME_SAMPLES,
}

_RESULT_SCHEMA = object_schema(
    {
        "status": {"const": "completed"},
        "profile": {"type": "object"},
        "source_profile_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "p676_table_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "units": {"type": "object"},
        "summary": {"type": "object"},
        "samples": {"type": "object"},
        "intervals": {"type": "array", "maxItems": MAX_TIME_SAMPLES, "items": {"type": "object"}},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=(
        "status",
        "profile",
        "source_profile_sha256",
        "units",
        "summary",
        "samples",
        "intervals",
        "hidden_truth_visible",
        "non_claims",
    ),
)

RF_TOOL_CONTRACTS: tuple[ToolContract, ...] = (
    ToolContract(
        tool_id=RF_TOOL_IDS[0],
        title="Evaluate a bounded single-link RF budget",
        description=(
            "Evaluate OEL's declared one-way spacecraft-to-fixed-site RF closure on caller-supplied "
            "same-epoch geometry samples. The result includes named losses, link margin, selected rate, "
            "Doppler evidence, and sample-bounded availability intervals."
        ),
        risk_class="R0_read",
        oel_api="sim.pro_communications.link_budget.evaluate_pro_link_budget",
        maturity="experimental",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("rf_profile", "link_geometry_evidence", "rf_link_evidence"),
        writes=False,
        input_schema=object_schema(
            handling_properties(
                {
                    "profile_path": _PATH,
                    "p676_table_path": {**_PATH, "description": "Local ITU-R P.676-13 Annex 2 Part 1 table for gaseous attenuation."},
                    "profile_id": {"type": ["string", "null"], "minLength": 1, "maxLength": 160},
                    "times_s": _SAMPLE_ARRAY,
                    "range_km": _SAMPLE_ARRAY,
                    "elevation_deg": _SAMPLE_ARRAY,
                    "range_rate_km_s": _OPTIONAL_SAMPLE_ARRAY,
                    "tx_off_axis_deg": _OPTIONAL_SAMPLE_ARRAY,
                    "rx_off_axis_deg": _OPTIONAL_SAMPLE_ARRAY,
                    "earth_clear": {**_BOOLEAN_ARRAY, "type": ["array", "null"]},
                    "minimum_elevation_deg": {"type": "number", "minimum": -90.0, "maximum": 90.0, "default": 5.0},
                    "maximum_range_km": {"type": ["number", "null"], "exclusiveMinimum": 0.0},
                    "numeric_backend": {"type": "string", "enum": ["python", "rust"], "default": "rust"},
                }
            ),
            required=("profile_path", "times_s", "range_km", "elevation_deg", "handling"),
        ),
        result_schema=_RESULT_SCHEMA,
        limits={
            "max_profile_bytes": MAX_PROFILE_BYTES,
            "max_p676_table_bytes": MAX_P676_TABLE_BYTES,
            "max_profiles": MAX_PROFILE_COUNT,
            "max_time_samples": MAX_TIME_SAMPLES,
            "max_links": 1,
            "max_terminals": 2,
            "read_only": True,
            "external_communication": False,
            "interference_inputs": False,
        },
    ),
)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _sample_array(value: Any, name: str, *, count: int | None = None) -> np.ndarray:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a finite array.")
    if not 2 <= len(value) <= MAX_TIME_SAMPLES:
        raise ValueError(f"{name} must contain between 2 and {MAX_TIME_SAMPLES} samples.")
    result = np.asarray([_finite(item, name) for item in value], dtype=float)
    if count is not None and result.size != count:
        raise ValueError(f"{name} must contain {count} samples.")
    return result


def _boolean_array(value: Any, name: str, *, count: int) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError(f"{name} must contain {count} boolean samples.")
    if any(not isinstance(item, (bool, np.bool_)) for item in value):
        raise ValueError(f"{name} must contain boolean samples.")
    return np.asarray(value, dtype=bool)


def _load_profile(handler: Any, path_value: Any, profile_id: Any = None) -> tuple[Path, bytes, Any]:
    from sim.data_io.common import strict_json

    source, payload = handler.path_policy.read_authorized_bytes(path_value, maximum=MAX_PROFILE_BYTES)
    try:
        document = strict_json(payload.decode("utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid RF profile JSON: {exc}") from exc
    if not isinstance(document, Mapping):
        raise ValueError("RF profile document must be a JSON object.")

    from sim.pro_communications.profiles import link_profile_from_mapping, link_profiles_from_mapping

    if "profiles" in document or "schema_version" in document:
        declarations = document.get("profiles")
        if isinstance(declarations, Mapping) and len(declarations) > MAX_PROFILE_COUNT:
            raise ValueError(f"RF profile file is limited to {MAX_PROFILE_COUNT} profiles.")
        profiles = link_profiles_from_mapping(document)
        selected_id = profile_id
        if selected_id is None:
            if len(profiles) != 1:
                raise ValueError("profile_id is required when the RF profile file contains multiple profiles.")
            selected_id = next(iter(profiles))
        if not isinstance(selected_id, str) or not selected_id.strip():
            raise ValueError("profile_id must identify a profile in the RF profile file.")
        if selected_id not in profiles:
            raise ValueError(f"RF profile {selected_id!r} was not found in the profile file.")
        return source, payload, profiles[selected_id]
    if profile_id is not None and str(document.get("profile_id", "")) != str(profile_id):
        raise ValueError("profile_id does not match the direct RF profile document.")
    return source, payload, link_profile_from_mapping(document)


def _profile_summary(profile: Any) -> dict[str, Any]:
    atmosphere = profile.atmosphere
    return {
        "profile_id": profile.profile_id,
        "carrier_frequency_hz": float(profile.carrier_frequency_hz),
        "transmitter_id": profile.transmitter.transmitter_id,
        "receiver_id": profile.receiver.receiver_id,
        "waveform_id": profile.waveform.waveform_id,
        "rate_policy": profile.waveform.rate_policy,
        "atmosphere_profile_id": atmosphere.profile_id,
        "atmospheric_models": {
            "gaseous": atmosphere.gaseous_model,
            "rain": atmosphere.rain_model,
            "cloud": atmosphere.cloud_model,
        },
        "profile_sha256": profile.semantic_sha256,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _sample_summary(samples: Any) -> dict[str, Any]:
    """Project the authoritative ledger without exposing a second model."""

    values = {
        "time_s": samples.time_s,
        "range_km": samples.range_km,
        "range_rate_km_s": samples.range_rate_km_s,
        "elevation_deg": np.rad2deg(samples.elevation_rad),
        "tx_off_axis_deg": np.rad2deg(samples.tx_off_axis_rad),
        "rx_off_axis_deg": np.rad2deg(samples.rx_off_axis_rad),
        "tx_gain_dbi": samples.tx_gain_dbi,
        "rx_gain_dbi": samples.rx_gain_dbi,
        "earth_clear": samples.earth_clear,
        "elevation_pass": samples.elevation_pass,
        "range_pass": samples.range_pass,
        "atmospheric_applicability_pass": samples.atmospheric_applicability_pass,
        "free_space_path_loss_db": samples.free_space_path_loss_db,
        "gaseous_loss_db": samples.gaseous_loss_db,
        "rain_loss_db": samples.rain_loss_db,
        "cloud_loss_db": samples.cloud_loss_db,
        "total_named_propagation_loss_db": samples.total_named_propagation_loss_db,
        "tx_power_dbw": samples.tx_power_dbw,
        "eirp_dbw": samples.eirp_dbw,
        "received_power_dbw": samples.received_power_dbw,
        "noise_density_dbw_hz": samples.noise_density_dbw_hz,
        "cn0_db_hz": samples.cn0_db_hz,
        "eb_n0_db": samples.eb_n0_db,
        "required_eb_n0_db": samples.required_eb_n0_db,
        "margin_db": samples.margin_db,
        "margin_pass": samples.margin_pass,
        "receiver_locked": samples.receiver_locked,
        "selected_data_rate_bps": samples.selected_data_rate_bps,
        "selected_mode_id": samples.selected_mode_id,
        "available": samples.available,
        "primary_reason": samples.primary_reason,
        "doppler_shift_hz": samples.doppler_shift_hz,
        "received_frequency_hz": samples.received_frequency_hz,
    }
    return _json_safe(values)


def _interval_summary(intervals: Any) -> list[dict[str, Any]]:
    return [
        {
            "interval_index": int(interval.interval_index),
            "start_s": float(interval.start_s),
            "end_s": float(interval.end_s),
            "duration_s": float(interval.duration_s),
            "start_censored": bool(interval.start_censored),
            "end_censored": bool(interval.end_censored),
            "acquisition_disposition": str(interval.acquisition_disposition),
            "loss_disposition": str(interval.loss_disposition),
            "acquisition_reason": str(interval.acquisition_reason),
            "loss_reason": str(interval.loss_reason),
        }
        for interval in intervals
    ]


class RfMCPHandlers:
    """Mixin-style dispatch for the public single-link RF operation."""

    def _evaluate_rf_link_budget(
        self,
        contract: ToolContract,
        arguments: dict[str, Any],
        *,
        cancel_event: Any = None,
        progress: Any = None,
    ) -> dict[str, Any]:
        check_cancelled = cancellation_callback(cancel_event)
        check_cancelled()

        source, payload, profile = _load_profile(
            self,
            arguments["profile_path"],
            arguments.get("profile_id"),
        )
        times = _sample_array(arguments["times_s"], "times_s")
        if np.any(np.diff(times) <= 0.0):
            raise ValueError("times_s must be strictly increasing.")
        count = int(times.size)
        ranges = _sample_array(arguments["range_km"], "range_km", count=count)
        if np.any(ranges <= 0.0):
            raise ValueError("range_km must contain positive values in kilometres.")
        elevation_deg = _sample_array(arguments["elevation_deg"], "elevation_deg", count=count)
        if np.any((elevation_deg < -90.0) | (elevation_deg > 90.0)):
            raise ValueError("elevation_deg must be within [-90, 90] degrees.")

        def optional_samples(name: str) -> np.ndarray | None:
            value = arguments.get(name)
            if value is None:
                return None
            return _sample_array(value, name, count=count)

        range_rate = optional_samples("range_rate_km_s")
        tx_off_axis = optional_samples("tx_off_axis_deg")
        rx_off_axis = optional_samples("rx_off_axis_deg")
        for name, values in (("tx_off_axis_deg", tx_off_axis), ("rx_off_axis_deg", rx_off_axis)):
            if values is not None and np.any((values < 0.0) | (values > 180.0)):
                raise ValueError(f"{name} must be within [0, 180] degrees.")
        earth_clear = arguments.get("earth_clear")
        clear = None if earth_clear is None else _boolean_array(earth_clear, "earth_clear", count=count)
        minimum_elevation_deg = _finite(arguments.get("minimum_elevation_deg", 5.0), "minimum_elevation_deg")
        if not -90.0 <= minimum_elevation_deg <= 90.0:
            raise ValueError("minimum_elevation_deg must be within [-90, 90] degrees.")
        maximum_range = arguments.get("maximum_range_km")
        if maximum_range is not None:
            maximum_range = _finite(maximum_range, "maximum_range_km")
            if maximum_range <= 0.0:
                raise ValueError("maximum_range_km must be positive.")

        table_path = arguments.get("p676_table_path")
        table = None
        if profile.atmosphere.gaseous_model != "none":
            from sim.pro_communications import atmosphere
            from sim.utils.io import read_regular_file_nofollow

            table_path = table_path or os.environ.get("OEL_P676_ANNEX2_PART1")
            if table_path:
                _, table = self.path_policy.read_authorized_bytes(table_path, maximum=MAX_P676_TABLE_BYTES)
            else:
                bundled = Path(atmosphere.__file__).with_name("data") / "p676-13-annex2-part1.txt"
                if not bundled.is_file():
                    raise ValueError("Supply p676_table_path within a configured read root for gaseous attenuation.")
                table = read_regular_file_nofollow(bundled, min_bytes=1, max_bytes=MAX_P676_TABLE_BYTES)
        elif table_path is not None:
            raise ValueError("A P.676 table requires a profile with gaseous attenuation enabled.")

        from sim.pro_communications.contracts import ResourceLimits
        from sim.pro_communications.link_budget import evaluate_pro_link_budget

        result = evaluate_pro_link_budget(
            profile,
            p676_table_bytes=table,
            times_s=times,
            range_km=ranges,
            elevation_rad=np.deg2rad(elevation_deg),
            tx_off_axis_rad=None if tx_off_axis is None else np.deg2rad(tx_off_axis),
            rx_off_axis_rad=None if rx_off_axis is None else np.deg2rad(rx_off_axis),
            range_rate_km_s=range_rate,
            earth_clear=clear,
            minimum_elevation_rad=np.deg2rad(minimum_elevation_deg),
            maximum_range_km=maximum_range,
            resource_limits=ResourceLimits(
                profile_id="mcp-rf-single-link",
                max_time_samples=MAX_TIME_SAMPLES,
                max_links=1,
                max_terminals=2,
            ),
            numeric_backend=str(arguments.get("numeric_backend", "rust")),
        )
        check_cancelled()
        if progress is not None:
            progress(1, 1, "Completed bounded single-link RF evaluation.")
        return {
            "status": "completed",
            "profile": _profile_summary(result.profile),
            "source_profile_sha256": hashlib.sha256(payload).hexdigest(),
            **({"p676_table_sha256": hashlib.sha256(table).hexdigest()} if table is not None else {}),
            "units": {
                "time": "s",
                "range": "km",
                "range_rate": "km/s",
                "angles": "deg",
                "frequency": "Hz",
                "power": "dBW",
                "noise_density": "dBW/Hz",
                "data_rate": "bit/s",
                "eb_n0": "dB",
                "margin": "dB",
            },
            "summary": _json_safe(result.summary),
            "samples": _sample_summary(result.samples),
            "intervals": _interval_summary(result.intervals),
            "hidden_truth_visible": False,
            "non_claims": [
                "This is same-epoch one-way engineering feasibility from declared profile and geometry samples.",
                "Availability is sample-bounded and is not continuous-contact or weather assurance.",
                "The operation does not model packet delivery, protocol behavior, scheduling, spectrum coordination, or operational communications.",
                "It does not establish calibrated hardware performance, flight qualification, or mission feasibility.",
            ],
        }


CONTRACTS = RF_TOOL_CONTRACTS


def dispatch(self, contract, arguments, *, cancel_event=None, progress=None):
    """Dispatch one registered RF contract through the host handler."""

    if contract.tool_id != RF_TOOL_IDS[0]:
        return None
    return self._envelope(
        contract=contract,
        arguments=arguments,
        operation=lambda: RfMCPHandlers._evaluate_rf_link_budget(
            self,
            contract,
            arguments,
            cancel_event=cancel_event,
            progress=progress,
        ),
        outcome_status=lambda _result: "completed",
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


__all__ = [
    "RF_TOOL_IDS",
    "RF_TOOL_CONTRACTS",
    "CONTRACTS",
    "RfMCPHandlers",
    "dispatch",
]
