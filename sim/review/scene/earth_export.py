"""Prepare optional Earth orientation and illumination after review selection."""

from __future__ import annotations

import json
from pathlib import Path

from sim.security.output_writes import write_output_bytes

from .codec import _digest
from .earth_context import EarthRow, decode, encode, header
from .source import _one, _rows, _units, snapshot


def _solar_environment(workspace, source):
    raw = _one(workspace, "SELECT config_json FROM run_metadata")["config_json"]
    if _digest(raw.encode()) != source.config_sha256:
        raise ValueError("Changed configuration")
    config = json.loads(raw)["simulator"]
    env = config.get("environment", {})
    overrides = {
        "sun_pos_eci_km",
        "sun_dir_eci",
        "srp_sun_dir_eci",
        "sun_ephemeris_time_s",
        "sun_ephemeris_eci_km",
        "ephemeris_callable",
        "jd_utc",
        "jd_utc_start",
    }
    if (
        not isinstance(env, dict)
        or config.get("initial_jd_utc") != source.initial_jd_utc
        or env.get("ephemeris_mode") != "analytic_enhanced"
        or overrides.intersection(env)
    ):
        raise ValueError("Sun lighting requires explicit analytic_enhanced ephemeris without Sun or epoch overrides")
    # Pass only the known provider and bound epoch. Never load operator-supplied code or paths.
    return dict(ephemeris_mode="analytic_enhanced", jd_utc_start=source.initial_jd_utc)


def _fractions(workspace, selection):
    schema = workspace.schema()
    if "spacecraft_resources" not in schema["tables"]:
        return {}
    _units(schema, "spacecraft_resources", time_s="s", sunlit_fraction="1")
    values = {}
    for oid in selection.objects:
        rows = _rows(
            workspace,
            "SELECT time_s,sunlit_fraction FROM spacecraft_resources "
            "WHERE object_id=? AND time_s BETWEEN ? AND ? ORDER BY time_s",
            (oid, *selection.interval_s),
        )
        for row in rows:
            key = (oid, row["time_s"])
            if key in values:
                raise ValueError("Ambiguous resource epoch")
            values[key] = row["sunlit_fraction"]
    return values


def export_earth_context(selection, destination, *, sunlight=False):
    """Export the supported run's rotations and optionally its modeled Sun direction."""
    from sim.dynamics.orbit.epoch import resolve_sun_position_eci_km
    from sim.dynamics.orbit.frames import eci_to_ecef_rotation

    if type(sunlight) is not bool or selection._root is None:
        raise ValueError("Use an original run selection and a boolean sunlight flag")
    meta = header(selection, sunlight)
    path = Path(destination)
    if path.is_symlink() or path.exists() or path.resolve().is_relative_to(selection._root.resolve()):
        raise ValueError("Choose a fresh Earth context path outside the completed run")
    with snapshot(selection._root, selection.source) as (w, _):
        env = _solar_environment(w, selection.source) if sunlight else None
        values = _fractions(w, selection)
        rows = []
        for sample in selection.samples:
            t = sample.time_s
            # First column of the transpose is the Greenwich equator in inertial axes.
            meridian = eci_to_ecef_rotation(t, selection.source.initial_jd_utc).T[:, 0]
            sun = resolve_sun_position_eci_km(env, t) if env is not None else None
            rows.append(
                EarthRow(
                    sample.sample_index,
                    t,
                    tuple(map(float, meridian)),
                    None if sun is None else tuple(map(float, sun)),
                    tuple(values.get((oid, t)) for oid in selection.objects),
                )
            )
        raw = encode(meta, rows)
        digest = _digest(raw)
        decode(selection, raw, digest)
    write_output_bytes(path, raw)
    return digest
