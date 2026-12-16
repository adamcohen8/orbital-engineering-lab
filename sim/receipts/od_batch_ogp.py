"""OGP native-TEME mean-element batch OD receipt adapter."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from sim.dynamics.orbit.ogp import ogp_regime_for_elements
from sim.dynamics.orbit.tle import parse_tle_lines
from sim.estimation.ogp_od import OGP_PV_PACKET_CONTRACT, run_ogp_pv_packet

from .od_batch_common import (
    load_json,
    make_result,
    merge_defaults,
    nested,
    output_root,
    require_mapping,
    require_sources,
    source_name,
    value_from,
)

METHODS = ("ogp_batch",)
_SOURCE_FIELDS = ("observations", "observation_source", "packet", "source")


_DIRECT = (
    "position_sigma_km",
    "velocity_sigma_km_s",
    "covariance_blocks",
    "fit_until_jd_utc",
    "parameterization",
    "estimate_bstar",
    "bstar_prior_sigma",
    "estimate_epoch_offset",
    "epoch_offset_prior_sigma_s",
    "max_nfev",
    "robust_loss",
    "robust_f_scale",
    "sigma_clip_threshold",
    "validation_reference",
    "propagation_backend",
)


def resolve_settings(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    if method != METHODS[0]:
        raise ValueError(f"unsupported OGP batch method {method!r}")
    source_map = require_sources(sources)
    out = dict(require_mapping(settings, field="settings"))
    if "method" in out:
        raise ValueError("settings must not repeat analysis.orbit_determination.method")
    out.setdefault("observations", source_name(out, source_map, fields=_SOURCE_FIELDS))
    packet = _packet(source_map[str(out["observations"])])
    rows = list(packet.get("observations", []) or [])
    declared_fit = [row for row in rows if str(row.get("partition", "unassigned")).lower() == "fit"]
    declared_holdout = [row for row in rows if str(row.get("partition", "unassigned")).lower() == "holdout"]
    if declared_fit and declared_holdout and "fit_until_jd_utc" not in out:
        out["fit_until_jd_utc"] = float(declared_fit[-1]["jd_utc"])
    for field, value in nested(out, "fit_options").items():
        out.setdefault(field, value)
    out.setdefault("propagator", "ogp")
    out.setdefault("parameterization", "auto")
    solver = nested(out, "solver")
    out["solver"] = merge_defaults(
        solver,
        {
            "max_nfev": 120,
            "robust_loss": "linear",
            "robust_f_scale": 1.0,
            "sigma_clip_threshold": None,
        },
    )
    out.setdefault("position_sigma_km", 0.001)
    out.setdefault("velocity_sigma_km_s", 1.0e-6)
    out.setdefault("propagation_backend", "rust")
    return out


def _packet(path: Path) -> dict[str, Any]:
    raw = load_json(path)
    if not isinstance(raw, Mapping):
        raise ValueError("OGP batch observation source must be a JSON object")
    return dict(raw)


def validate(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> None:
    if method != METHODS[0]:
        raise ValueError(f"unsupported OGP batch method {method!r}")
    source_map = require_sources(sources)
    raw_settings = require_mapping(settings, field="settings")
    allowed = (
        set(_SOURCE_FIELDS)
        | set(_DIRECT)
        | {"fit", "fit_options", "fit_duration_s", "solver", "propagator", "ogp_regime"}
    )
    if unknown := set(raw_settings) - allowed:
        raise ValueError(f"unknown ogp settings: {sorted(unknown)}")
    if unknown := set(nested(raw_settings, "solver")) - {
        "max_nfev",
        "robust_loss",
        "robust_f_scale",
        "sigma_clip_threshold",
    }:
        raise ValueError(f"unknown ogp solver settings: {sorted(unknown)}")
    if unknown := set(nested(raw_settings, "fit_options")) - set(_DIRECT):
        raise ValueError(f"unknown OGP fit options: {sorted(unknown)}")

    if "method" in raw_settings:
        raise ValueError("settings must not repeat analysis.orbit_determination.method")
    name = source_name(raw_settings, source_map, fields=_SOURCE_FIELDS)
    assert name is not None
    packet = _packet(source_map[name])
    if int(packet.get("schema_version", 0) or 0) != 1:
        raise ValueError("OGP batch packet schema_version must be 1")
    if str(packet.get("kind", "") or "") != "oel.ogp_pv_observation_packet":
        raise ValueError("OGP batch packet kind must be 'oel.ogp_pv_observation_packet'")
    if str(packet.get("measurement_contract", "") or "") != OGP_PV_PACKET_CONTRACT:
        raise ValueError(f"OGP batch packet requires measurement_contract={OGP_PV_PACKET_CONTRACT!r}")
    tle = packet.get("template_tle")
    if (
        not isinstance(tle, Mapping)
        or not str(tle.get("line1", "") or "").strip()
        or not str(tle.get("line2", "") or "").strip()
    ):
        raise ValueError("OGP batch packet requires template_tle.line1 and template_tle.line2")
    try:
        template = parse_tle_lines(str(tle["line1"]), str(tle["line2"]))
        regime = ogp_regime_for_elements(template)
    except (TypeError, ValueError) as exc:
        raise ValueError("OGP batch template_tle is not a valid OGP seed") from exc
    observations = packet.get("observations")
    if not isinstance(observations, list) or len(observations) < 2:
        raise ValueError("OGP batch requires at least two observations")
    for index, row in enumerate(observations):
        if not isinstance(row, Mapping):
            raise ValueError(f"OGP observation {index} must be a mapping")
        for field in ("jd_utc", "position_teme_km", "velocity_teme_km_s"):
            if field not in row:
                raise ValueError(f"OGP observation {index} is missing {field}")
        if str(row.get("frame", "TEME") or "TEME").upper() != "TEME":
            raise ValueError("OGP batch requires native TEME observations; implicit frame conversion is unsupported")
    declared = [str(row.get("partition", "unassigned") or "unassigned").strip().lower() for row in observations]
    if any(partition not in {"fit", "holdout", "excluded", "unassigned"} for partition in declared):
        raise ValueError("OGP observation partition must be fit, holdout, excluded, or unassigned")
    if "excluded" in declared:
        raise ValueError("ogp_batch does not accept excluded observations; remove them from the packet")
    propagator = str(raw_settings.get("propagator", "ogp") or "ogp").strip().lower()
    if propagator != "ogp":
        raise ValueError("ogp_batch requires propagator='ogp'")
    requested_regime = raw_settings.get("ogp_regime")
    if requested_regime is not None and str(requested_regime).strip().lower() != regime:
        raise ValueError("ogp_regime does not match the template's regime")
    fit_boundary = raw_settings.get("fit_until_jd_utc")
    if fit_boundary is None:
        fit_boundary = nested(raw_settings, "fit").get("until_jd_utc")
    if "holdout" in declared and fit_boundary is None:
        raise ValueError("ogp_batch requires fit_until_jd_utc when the packet declares holdout observations")
    if fit_boundary is not None:
        boundary = float(fit_boundary)
        for row, partition in zip(observations, declared, strict=True):
            epoch = float(row["jd_utc"])
            if partition == "fit" and epoch > boundary + 1.0e-12:
                raise ValueError("declared fit observation lies beyond fit_until_jd_utc")
            if partition == "holdout" and epoch <= boundary + 1.0e-12:
                raise ValueError("declared holdout observation lies inside the OGP fit boundary")
    max_nfev = value_from(raw_settings, "solver", "max_nfev", 120)
    if isinstance(max_nfev, bool) or not isinstance(max_nfev, int) or not 1 <= max_nfev <= 10000:
        raise ValueError("OGP solver max_nfev must be an integer in [1, 10000]")
    robust_loss = str(value_from(raw_settings, "solver", "robust_loss", "linear") or "linear").lower()
    if robust_loss not in {"linear", "soft_l1", "huber", "cauchy", "arctan"}:
        raise ValueError("OGP solver robust_loss is unsupported")
    for field in ("position_sigma_km", "velocity_sigma_km_s"):
        value = raw_settings.get(field)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0.0
        ):
            raise ValueError(f"OGP {field} must be positive when supplied")


def _fit_options(settings: Mapping[str, Any], observations: list[Mapping[str, Any]]) -> dict[str, Any]:
    options = dict(nested(settings, "fit_options"))
    for name in _DIRECT:
        if name in settings:
            options[name] = settings[name]
    solver = nested(settings, "solver")
    for name in ("max_nfev", "robust_loss", "robust_f_scale", "sigma_clip_threshold"):
        if name not in options and name in solver:
            options[name] = solver[name]
    if "fit_until_jd_utc" not in options and "until_jd_utc" in nested(settings, "fit"):
        options["fit_until_jd_utc"] = nested(settings, "fit")["until_jd_utc"]
    if "fit_until_jd_utc" not in options:
        fit_duration = value_from(settings, "fit", "duration_s")
        if fit_duration is None:
            fit_duration = settings.get("fit_duration_s")
        if fit_duration is not None:
            first_jd = float(observations[0]["jd_utc"])
            options["fit_until_jd_utc"] = first_jd + float(fit_duration) / 86400.0
    return options


def run(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path], output_dir: Path) -> dict[str, Any]:
    validate(method, settings, sources)
    source_map = require_sources(sources)
    name = source_name(settings, source_map, fields=_SOURCE_FIELDS)
    assert name is not None
    packet = _packet(source_map[name])
    output = output_root(output_dir)
    prepared = deepcopy(packet)
    fit_options = _fit_options(settings, list(prepared.get("observations", []) or []))
    existing = dict(prepared.get("fit_options", {}) or {})
    existing.update(fit_options)
    prepared["fit_options"] = existing
    report = run_ogp_pv_packet(prepared, output_dir=output)
    fit_count = report.get("fit_sample_count")
    if not isinstance(fit_count, int):
        fit_count = None
    return make_result(
        method,
        settings,
        source_map,
        report,
        observations=list(prepared.get("observations", []) or []),
        observation_fit_count=fit_count,
        observation_time_key="jd_utc",
        adapter="ogp_mean_element_batch",
        extra={"observation_source": name},
    )
