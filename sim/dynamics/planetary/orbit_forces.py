"""Additional deterministic forces for body-centred planetary ONP arcs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .force_models import DetailedSurfaceForceModel, _vector


@dataclass(frozen=True)
class MarsThermosphere:
    """Bind a Mars density provider to elapsed-time ONP surface forces.

    The provider receives (radial altitude m, east longitude rad, latitude
    rad, absolute TDB seconds past J2000), as for a Mars DTM density query.
    Neither a provider nor its ephemeris resources are loaded implicitly.
    """

    density: Callable[[float, float, float, float], float]
    inertial_to_fixed: Callable[[float], np.ndarray]
    tdb_at: Callable[[float], float]
    radius_km: float
    source: str

    def __post_init__(self):
        if (
            not self.source.strip()
            or not np.isfinite(self.radius_km)
            or self.radius_km <= 0
            or not all(callable(f) for f in (self.density, self.inertial_to_fixed, self.tdb_at))
        ):
            raise ValueError("Invalid Mars density provider")

    def __call__(self, t_s, state):
        from .force_models import _rotation

        r = _rotation(self.inertial_to_fixed(t_s)) @ _vector(state[:3], "Mars-centered position")
        altitude_m = 1000.0 * (np.linalg.norm(r) - self.radius_km)
        tdb = float(self.tdb_at(t_s))
        if altitude_m < 0 or not np.isfinite(tdb):
            raise ValueError("Invalid thermosphere altitude or epoch")
        rho = float(self.density(altitude_m, np.arctan2(r[1], r[0]), np.arctan2(r[2], np.hypot(*r[:2])), tdb))
        if not np.isfinite(rho) or rho < 0:
            raise ValueError("Invalid Mars density")
        return rho

    def metadata(self):
        return dict(source=self.source, radius_km=self.radius_km, model="mars_density_provider")


@dataclass(frozen=True)
class AtmosphericProfiles:
    """Time-tagged vertical profiles along a declared ground track.

    Interpolate log density in radial altitude and elapsed time. A caller
    supplying Mars DTM samples must generate them on the intended track.
    This model does not extrapolate or update the horizontal coordinates.
    """

    times_s: np.ndarray
    altitudes_km: np.ndarray
    density_kg_m3: np.ndarray
    radius_km: float
    source: str

    def __post_init__(self):
        if not self.source.strip() or not np.isfinite(self.radius_km) or self.radius_km <= 0:
            raise ValueError("Profiles require a positive reference radius and source")
        for key in ("times_s", "altitudes_km", "density_kg_m3"):
            a = np.array(getattr(self, key), dtype=float, copy=True)
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite atmospheric profile")
            if key != "density_kg_m3" and (a.ndim != 1 or len(a) < 2 or np.any(np.diff(a) <= 0)):
                raise ValueError("Profile axes must increase strictly")
            a.setflags(write=False)
            object.__setattr__(self, key, a)
        if self.density_kg_m3.shape != (len(self.times_s), len(self.altitudes_km)) or np.any(self.density_kg_m3 <= 0):
            raise ValueError("Expected positive density on (time, altitude) grid")
        log_density = np.log(self.density_kg_m3)
        log_density.setflags(write=False)
        object.__setattr__(self, "_log", log_density)

    def metadata(self):
        digest = hashlib.sha256()
        for a in (self.times_s, self.altitudes_km, self.density_kg_m3):
            digest.update(a.astype("<f8", copy=False).tobytes())
        return dict(
            model="log_density_profiles",
            source=self.source,
            shape=list(self.density_kg_m3.shape),
            radius_km=self.radius_km,
            sha256=digest.hexdigest(),
        )

    def __call__(self, t_s, state):
        h = np.linalg.norm(state[:3]) - self.radius_km
        t, z = self.times_s, self.altitudes_km
        if not (t[0] <= t_s <= t[-1] and z[0] <= h <= z[-1]):
            raise ValueError("Outside atmospheric profile coverage")
        k = min(t.searchsorted(t_s, side="right"), len(t) - 1)
        alpha = (t_s - t[k - 1]) / (t[k] - t[k - 1])
        return float(np.exp((1 - alpha) * np.interp(h, z, self._log[k - 1]) + alpha * np.interp(h, z, self._log[k])))


@dataclass(frozen=True)
class SolidBodyTide:
    """Instantaneous real degree-two Love response to an external body.

    The source position is relative to the central body, in J2000 km.
    The gradient is taken at fixed source position. No phase lag.
    """

    source: str
    mu_km3_s2: float
    radius_km: float
    k2: float
    position_at: Callable[[float], np.ndarray]

    def __post_init__(self):
        values = [self.mu_km3_s2, self.radius_km, self.k2]
        if (
            not self.source.strip()
            or not callable(self.position_at)
            or not np.isfinite(values).all()
            or min(values) <= 0
        ):
            raise ValueError("Invalid tidal source, GM, radius or k2")

    def acceleration(self, t_s, state):
        d = _vector(self.position_at(t_s), "tide source")
        r = _vector(state[:3], "spacecraft position")
        a, b = np.linalg.norm(d), np.linalg.norm(r)
        if min(a, b) <= self.radius_km:
            raise ValueError("Tides require exterior positions")
        u, n = d / a, r / b
        c = u @ n
        scale = 1.5 * self.k2 * self.mu_km3_s2 * self.radius_km**5 / (a**3 * b**4)
        return scale * ((1 - 5 * c * c) * n + 2 * c * u)


@dataclass(frozen=True)
class OrbitForces:
    """Scalable surface loads, solid tides and orbit-wise RTN harmonics.

    The empirical coefficient tensor has axes (interval, R/T/N, DC/sin/cos)
    in m/s². The angle is mean phase from the first boundary. Intervals
    are left-closed. After the last boundary, either stop the acceleration
    or continue the last coefficients with advancing phase.
    """

    surface: DetailedSurfaceForceModel | None = None
    tides: tuple[SolidBodyTide, ...] = ()
    scales: tuple[tuple[str, float], ...] = ()
    boundaries: tuple[float, ...] = ()
    period_s: float | None = None
    coefficients: np.ndarray | None = None
    forecast: str = "zero"

    def __post_init__(self):
        if self.surface is not None and not isinstance(self.surface, DetailedSurfaceForceModel):
            raise ValueError("Expected detailed surface forces")
        object.__setattr__(self, "tides", tuple(self.tides))
        object.__setattr__(self, "scales", tuple((k, float(v)) for k, v in self.scales))
        if self.forecast not in ("zero", "continue_last"):
            raise ValueError("Unknown empirical forecast policy")
        if len({t.source for t in self.tides}) != len(self.tides):
            raise ValueError("Duplicate tide source")
        if len(dict(self.scales)) != len(self.scales):
            raise ValueError("Duplicate force scale")
        for k, v in self.scales:
            if (
                self.surface is None
                or not self.surface.metadata()["components"].get(k, False)
                or not np.isfinite(v)
                or v < 0
            ):
                raise ValueError("Invalid surface force scale")
        if self.coefficients is None:
            if self.boundaries or self.period_s is not None:
                raise ValueError("Missing empirical coefficients")
            if not self.tides and self.surface is None:
                raise ValueError("At least one additional force is required")
            return
        edges = tuple(float(t) for t in self.boundaries)
        if len(edges) < 2 or not np.isfinite(edges).all() or min(np.diff(edges)) <= 0:
            raise ValueError("Require increasing orbit boundaries")
        if self.period_s is None or not np.isfinite(self.period_s) or self.period_s <= 0:
            raise ValueError("Require positive orbital period")
        a = np.array(self.coefficients, dtype=float, copy=True)
        if a.shape != (len(edges) - 1, 3, 3) or not np.isfinite(a).all():
            raise ValueError("Expected finite (interval, RTN, harmonic) coefficients")
        a.setflags(write=False)
        object.__setattr__(self, "coefficients", a)
        object.__setattr__(self, "boundaries", edges)

    @property
    def mass_kg(self):
        return None if self.surface is None else self.surface.mass_kg

    @property
    def replaces_isotropic_srp(self):
        return self.surface is not None and self.surface.replaces_isotropic_srp

    @property
    def replaces_isotropic_drag(self):
        return self.surface is not None and self.surface.replaces_isotropic_drag

    def with_mass(self, mass_kg):
        return self if self.surface is None else replace(self, surface=self.surface.with_mass(mass_kg))

    def basis(self, t_s, state):
        """Return active interval, RTN-to-inertial map and dimensionless harmonics."""
        from bisect import bisect_right

        k = bisect_right(self.boundaries, t_s) - 1
        if k < 0 or (k == len(self.boundaries) - 1 and self.forecast == "zero"):
            return None
        r, v = state[:3], state[3:]
        n = np.cross(r, v)
        if np.linalg.norm(n) == 0:
            raise ValueError("Degenerate RTN basis")
        radial = r / np.linalg.norm(r)
        normal = n / np.linalg.norm(n)
        theta = 2 * np.pi * (t_s - self.boundaries[0]) / self.period_s
        return (
            min(k, len(self.boundaries) - 2),
            np.column_stack([radial, np.cross(normal, radial), normal]),
            np.array([1.0, np.sin(theta), np.cos(theta)]),
        )

    def evaluate(self, t_s, state):
        terms = {} if self.surface is None else self.surface.evaluate(t_s, state)
        for key, value in self.scales:
            terms[key] = terms[key] * value
        for tide in self.tides:
            terms["tide_" + tide.source] = tide.acceleration(t_s, state)
        if self.coefficients is not None:
            basis = self.basis(t_s, state)
            acc = np.zeros(3)
            if basis is not None:
                index, rotation, wave = basis
                acc = rotation @ self.coefficients[index] @ wave / 1000.0
            terms["empirical_rtn"] = acc
        return terms

    def metadata(self):
        provider = None if self.surface is None else self.surface.density_at
        density = provider.metadata() if isinstance(provider, (AtmosphericProfiles, MarsThermosphere)) else None
        return dict(
            schema="oel.orbit_forces.v1",
            atmosphere=density,
            surface=self.surface.metadata() if self.surface else None,
            tides=[dict(source=t.source, mu_km3_s2=t.mu_km3_s2, k2=t.k2, radius_km=t.radius_km) for t in self.tides],
            scales=dict(self.scales),
            boundaries_s=list(self.boundaries),
            period_s=self.period_s,
            coefficients_m_s2=None if self.coefficients is None else self.coefficients.tolist(),
            forecast=self.forecast,
        )
