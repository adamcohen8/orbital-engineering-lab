"""Earth-centered point-mass perturbations from JPL DE440s system barycenters."""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from sim.utils.file_version import check_loaded_version, file_version, version_sha256

from .de440_hpop import (
    _EMRAT,
    _de440_tai_minus_utc,
    _eval_light_body,
    _load_de440_light,
    mjd_tt_to_mjd_tdb,
)

# DE440 system GMs (km^3/s^2), not individual planet-center GMs.
SYSTEMS = {
    "mercury": (1, 22031.868551400003),
    "venus": (2, 324858.592),
    "mars": (4, 42828.3758157561),
    "jupiter": (5, 126712764.09999998),
    "saturn": (6, 37940584.8418),
    "uranus": (7, 5794556.3999999985),
    "neptune": (8, 6836527.100580399),
    "pluto": (9, 975.5),
}
SOURCE_SHA256 = "c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2"
# Pin the arrays including each target, center, bounds and source kernel.
# Archive compression, local source path and legacy global row hints can vary.
_DIGESTS = (
    "7b8bb253ce1659f0b1ae8865d48c5229e206cc54ca1f77c213a96623f3d4aff3",
    "868cefccb6c40c7992773f64c98e08855a5c7d61856b8d72226cd30334274974",
)


def normalize_selection(value):
    if isinstance(value, str) and value.strip().lower() == "all":
        return list(SYSTEMS)[:-1]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError("third_body_planets requires 'all' or a list of planetary systems")
    names = [v.strip().lower() for v in value]
    invalid = sorted(set(names).difference(SYSTEMS))
    if invalid:
        raise ValueError(f"third_body_planets has unsupported entries {invalid}. Use 'all' or a list of systems")
    if len(set(names)) != len(names):
        raise ValueError("third_body_planets requires unique planetary systems")
    return [v for v in SYSTEMS if v in names]


@lru_cache(maxsize=8)
def _load(path, version, index):
    with np.load(path, allow_pickle=False) as data:
        h = hashlib.sha256()
        for key in sorted(data.files):
            if key not in ("source", "row_start_jd_tdb", "row_end_jd_tdb"):
                a = data[key]
                h.update(repr((key, a.shape, a.dtype.str)).encode())
                h.update(a.tobytes())
        if h.hexdigest() != _DIGESTS[index] or data["source_sha256"].item() != SOURCE_SHA256:
            raise ValueError(f"third_body_planets requires the matching DE440s 2000–2050 tables: {path}")
    light = _load_de440_light(path)
    check_loaded_version(path, version)
    return light


def _table(light, body):
    starts, ends, *axes = light["body_records"][body]
    width, segments, span = light["body_specs"][body]
    if segments != 1 or not np.array_equal(starts[1:], ends[:-1]):
        raise ValueError(f"Nonuniform DE440s table for {body}")
    return [float(starts[0] - 2451545.0), span, width, *np.hstack(axes).ravel().tolist()]


@dataclass(frozen=True)
class EarthPlanets:
    names: tuple[str, ...]
    jd_utc: float
    dat: float
    paths: tuple[str, str]
    hashes: tuple[str, str]

    @classmethod
    def prepare(cls, names, jd, duration, env):
        if (
            jd is None
            or not math.isfinite(jd)
            or not math.isfinite(duration)
            or not 2451544.5 <= jd <= jd + duration / 86400 <= 2469807.5
        ):
            raise ValueError("third_body_planets requires UTC coverage within 2000-01-01 to 2050-01-01")
        # Match the single-run environment merge. A nested fixed UTC date
        # would freeze Sun/Moon stages while the planets continue to move.
        if isinstance(env.get("atmosphere_env"), dict):
            env = {**env["atmosphere_env"], **env}
        if str(env.get("ephemeris_mode", "")).lower() not in {"de440_hpop", "de440", "hpop_de440"}:
            raise ValueError("third_body_planets requires explicit DE440 ephemeris_mode")
        if any(
            env.get(key) is not None
            for key in (
                "jd_utc",
                "sun_pos_eci_km",
                "moon_pos_eci_km",
                "sun_ephemeris_time_s",
                "moon_ephemeris_time_s",
                "sun_ephemeris_eci_km",
                "moon_ephemeris_eci_km",
                "ephemeris_callable",
                "ephemeris_body_callable",
            )
        ):
            raise ValueError("third_body_planets requires a common moving DE440 epoch and ephemeris")
        if env.get("jd_utc_start", jd) != jd:
            raise ValueError("third_body_planets requires matching initial epochs")
        dat = _de440_tai_minus_utc(jd, None, env.get("de440_tai_utc_s"))
        if not math.isfinite(dat) or dat != _de440_tai_minus_utc(jd, None, None):
            raise ValueError("third_body_planets requires the DE440 epoch TAI-UTC offset")
        if dat != _de440_tai_minus_utc(jd + duration / 86400, None, None):
            raise ValueError("third_body_planets requires splitting the arc at a leap second")
        paths = []
        for key in ("de440_coeff_path", "de440_planets_path"):
            if not isinstance(env.get(key), (str, os.PathLike)) or not os.path.isfile(env[key]):
                raise ValueError(f"third_body_planets requires environment.{key} pointing to a compact DE440s file")
            paths.append(os.path.abspath(env[key]))
        selection = tuple(normalize_selection(names))
        if not selection:
            raise ValueError("Omit the planetary force when no systems are selected")
        obj = cls(selection, jd, dat, tuple(paths), tuple(version_sha256(p, file_version(p)) for p in paths))
        obj.resources()
        return obj

    def check_environment(self, env):
        if env.get("jd_utc_start", self.jd_utc) != self.jd_utc or env.get("de440_tai_utc_s", self.dat) not in (
            None,
            self.dat,
        ):
            raise ValueError("Planetary force epoch changed, rebuild the force plan")
        for key, path in zip(("de440_coeff_path", "de440_planets_path"), self.paths):
            if key in env and os.path.abspath(env[key]) != path:
                raise ValueError(f"Planetary {key} changed, rebuild the force plan")

    def resources(self, history=None):
        tables = []
        for index, path in enumerate(self.paths):
            version = file_version(path)
            if version_sha256(path, version) != self.hashes[index]:
                raise ValueError(f"Planetary resource changed, rebuild the force plan: {path}")
            if history is not None:
                history.files[path] = version
            tables.append(_load(path, version, index))
        return tables

    def specification(self):
        base, companion = self.resources()
        tt = self.jd_utc - 2451545.0 + (32.184 + self.dat) / 86400.0
        values = [tt, *(SYSTEMS[b][1] for b in self.names)]
        tables = [_table(base, b) for b in ("earthmoon", "moon")]
        tables.extend(_table(companion, b) for b in self.names)
        return 15, values, tables

    def native_probe(self):
        from sim.rust_orbit_backend import _extension

        return _extension().ONPEarthPlanets(*self.specification()[1:])

    def positions(self, t):
        base, companion = self.resources()
        jd = mjd_tt_to_mjd_tdb(self.jd_utc - 2400000.5 + (32.184 + self.dat + t) / 86400.0) + 2400000.5
        earth = _eval_light_body(base, jd, "earthmoon") - _eval_light_body(base, jd, "moon") / (1 + _EMRAT)
        return {b: (_eval_light_body(companion, jd, b) - earth) / 1000.0 for b in self.names}

    def components(self, t, state):
        from .accelerations import accel_third_body

        return {b: accel_third_body(np.asarray(state[:3]), pos, SYSTEMS[b][1]) for b, pos in self.positions(t).items()}

    def __call__(self, t_s, x_eci, env, ctx):
        self.check_environment(env)
        return sum(self.components(t_s, x_eci).values(), np.zeros(3))

    def metadata(self):
        return dict(
            schema="oel.earth_planets.v1",
            gm_source="gm_de440.tpc",
            origin_center_id=399,
            inertial_axes="J2000",
            time_scale="TDB",
            initial_jd_utc=self.jd_utc,
            tai_minus_utc_s=self.dat,
            source_sha256=SOURCE_SHA256,
            base_sha256=self.hashes[0],
            companion_sha256=self.hashes[1],
            targets=[dict(name=b, naif_id=SYSTEMS[b][0], gm_km3_s2=SYSTEMS[b][1]) for b in self.names],
        )
