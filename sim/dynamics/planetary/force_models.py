"""Reusable spacecraft surface-force models for planetary ONP.

The native planetary plan contains the qualified isotropic ``Cd*A`` and
``Cr*A`` loads.  This module supplies an opt-in surface model for studies that
need the force to depend on attitude, articulated geometry, or the radiation
environment.  It keeps the geometric model deliberately small and explicit.

Inputs use SI units for surface properties and forces, while the returned
acceleration uses OEL's planetary ``km/s²`` convention.  Positions and
velocities are J2000 ``km`` and ``km/s``.  A body-to-inertial rotation maps
spacecraft body vectors into J2000 vectors.

The albedo and infrared terms are spherical-body disk approximations.  They
are useful for sensitivity studies and as a stable extension point.  They do
not claim a maps-based planetary radiance model.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

AU_KM = 149_597_870.7
SOLAR_FLUX_1AU_W_M2 = 1361.0
SPEED_OF_LIGHT_M_S = 299_792_458.0
STEFAN_BOLTZMANN_W_M2_K4 = 5.670374419e-8


def _vector(value: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite three-vector")
    return array


def _rotation(value: Sequence[Sequence[float]]) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3, 3) or not np.all(np.isfinite(array)):
        raise ValueError("body_to_inertial must be a finite 3x3 matrix")
    if not np.allclose(array @ array.T, np.eye(3), atol=2e-10, rtol=0.0):
        raise ValueError("body_to_inertial must be orthonormal")
    if np.linalg.det(array) <= 0.0:
        raise ValueError("body_to_inertial must be a proper rotation")
    return array


@dataclass(frozen=True)
class SurfaceFacet:
    """One flat spacecraft surface in body coordinates.

    ``normal_body`` points out of the spacecraft.  ``cd`` and ``cr`` are the
    facet's drag and radiation-pressure coefficients.  A facet contributes
    only when its outward normal faces the incoming flow or photons.
    """

    normal_body: tuple[float, float, float]
    area_m2: float
    cd: float = 2.2
    cr: float = 1.3
    articulation_at: Callable[[float, np.ndarray], Sequence[Sequence[float]]] | None = None

    # Optional specular and Lambertian fractions replace the scalar Cr law.
    optical_fractions: tuple[float, float] | None = None
    lift_coefficient: float = 0.0
    # Instant Lambertian thermal emission from the absorbing side.
    reradiate_absorbed: bool = False

    def __post_init__(self) -> None:
        if type(self.reradiate_absorbed) is not bool or (self.reradiate_absorbed and self.optical_fractions is None):
            raise ValueError("reradiate_absorbed is boolean and requires optical fractions when enabled")
        if self.optical_fractions is not None:
            fractions = tuple(map(float, self.optical_fractions))
            if len(fractions) != 2 or not np.isfinite(fractions).all() or min(fractions) < 0 or sum(fractions) > 1:
                raise ValueError("Specular and diffuse fractions must sum to at most one")
            object.__setattr__(self, "optical_fractions", fractions)
        if not math.isfinite(self.lift_coefficient):
            raise ValueError("Invalid lift coefficient")
        normal = _vector(self.normal_body, "normal_body")
        area = float(self.area_m2)
        cd = float(self.cd)
        cr = float(self.cr)
        length = float(np.linalg.norm(normal))
        if not math.isfinite(area) or area <= 0.0:
            raise ValueError("SurfaceFacet.area_m2 must be positive and finite")
        if not math.isfinite(length) or length <= 0.0:
            raise ValueError("SurfaceFacet.normal_body must be nonzero")
        if not math.isfinite(cd) or cd < 0.0 or not math.isfinite(cr) or cr < 0.0:
            raise ValueError("SurfaceFacet coefficients must be finite and nonnegative")
        if self.articulation_at is not None and not callable(self.articulation_at):
            raise ValueError("SurfaceFacet.articulation_at must be callable")
        object.__setattr__(self, "normal_body", tuple((normal / length).tolist()))
        object.__setattr__(self, "area_m2", area)
        object.__setattr__(self, "cd", cd)
        object.__setattr__(self, "cr", cr)


@dataclass(frozen=True)
class PlanetaryRadiationPanel:
    """One emitting/reflected panel on a central planetary body.

    The panel is expressed in the central-body frame.  ``normal_body`` points
    out of the body and ``center_body_km`` is the panel centroid.  The panel
    model is an opt-in Lambertian far-field approximation.  It is useful for
    a supplied panel map while retaining the spherical disk model as a
    separate, lower-fidelity option.
    """

    center_body_km: tuple[float, float, float]
    normal_body: tuple[float, float, float]
    area_m2: float
    albedo: float = 0.0
    infrared_temperature_k: float = 0.0
    infrared_emissivity: float = 0.0

    def __post_init__(self) -> None:
        center = _vector(self.center_body_km, "center_body_km")
        normal = _vector(self.normal_body, "normal_body")
        norm = float(np.linalg.norm(normal))
        area = float(self.area_m2)
        albedo = float(self.albedo)
        temperature = float(self.infrared_temperature_k)
        emissivity = float(self.infrared_emissivity)
        if norm <= 0.0 or not math.isfinite(norm):
            raise ValueError("PlanetaryRadiationPanel.normal_body must be nonzero")
        if not math.isfinite(area) or area <= 0.0:
            raise ValueError("PlanetaryRadiationPanel.area_m2 must be positive and finite")
        if not math.isfinite(albedo) or not 0.0 <= albedo <= 1.0:
            raise ValueError("PlanetaryRadiationPanel.albedo must be in [0, 1]")
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError("PlanetaryRadiationPanel.infrared_temperature_k must be nonnegative")
        if not math.isfinite(emissivity) or not 0.0 <= emissivity <= 1.0:
            raise ValueError("PlanetaryRadiationPanel.infrared_emissivity must be in [0, 1]")
        object.__setattr__(self, "center_body_km", tuple(center.tolist()))
        object.__setattr__(self, "normal_body", tuple((normal / norm).tolist()))
        object.__setattr__(self, "area_m2", area)
        object.__setattr__(self, "albedo", albedo)
        object.__setattr__(self, "infrared_temperature_k", temperature)
        object.__setattr__(self, "infrared_emissivity", emissivity)


def _readonly(array: np.ndarray) -> np.ndarray:
    """Return an immutable view of a prepared numeric array."""

    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class _PreparedSurfaceGeometry:
    """Numeric facet tables used by the explicit prepared evaluation path.

    A prepared model is still a :class:`DetailedSurfaceForceModel`; this
    private table only removes repeated Python object/attribute work from the
    hot path.  Articulation groups are declared by callback identity by
    default, or by an explicit caller-supplied key when distinct callback
    objects represent the same frame.
    """

    normals_body: np.ndarray
    areas_m2: np.ndarray
    cd: np.ndarray
    cr: np.ndarray
    lift_coefficient: np.ndarray
    optical: np.ndarray
    specular: np.ndarray
    diffuse: np.ndarray
    reradiate_absorbed: np.ndarray
    static_indices: tuple[int, ...]
    articulated_groups: tuple[tuple[tuple[int, ...], Callable[[float, np.ndarray], Sequence[Sequence[float]]]], ...]
    articulation_group_key: Callable[[SurfaceFacet], Hashable] | None


def _sum_facets(
    facets: tuple[SurfaceFacet, ...],
    rotation: np.ndarray,
    direction: np.ndarray,
    t_s: float,
    state: np.ndarray,
    *,
    windward: bool,
) -> tuple[float, float]:
    """Integrate drag area and optional lift area over forward-facing facets."""

    cd_area = 0.0
    cl_area = 0.0
    for facet in facets:
        articulation = np.eye(3) if facet.articulation_at is None else _rotation(facet.articulation_at(t_s, state))
        normal = rotation @ articulation @ np.asarray(facet.normal_body)
        incidence = float(np.dot(normal, direction))
        if incidence <= 0.0:
            continue
        area = facet.area_m2 if windward else facet.area_m2 * incidence
        cd_area += area * facet.cd
        if windward:
            cl_area += area * facet.lift_coefficient
    return cd_area, cl_area


def _prepare_surface_geometry(
    facets: tuple[SurfaceFacet, ...],
    articulation_group_key: Callable[[SurfaceFacet], Hashable] | None,
) -> _PreparedSurfaceGeometry:
    """Build immutable numeric facet tables for repeated evaluations."""

    normals_body = np.asarray([facet.normal_body for facet in facets], dtype=float)
    areas_m2 = np.asarray([facet.area_m2 for facet in facets], dtype=float)
    cd = np.asarray([facet.cd for facet in facets], dtype=float)
    cr = np.asarray([facet.cr for facet in facets], dtype=float)
    lift_coefficient = np.asarray([facet.lift_coefficient for facet in facets], dtype=float)
    optical = np.asarray([facet.optical_fractions is not None for facet in facets], dtype=bool)
    specular = np.asarray(
        [0.0 if facet.optical_fractions is None else facet.optical_fractions[0] for facet in facets],
        dtype=float,
    )
    diffuse = np.asarray(
        [0.0 if facet.optical_fractions is None else facet.optical_fractions[1] for facet in facets],
        dtype=float,
    )
    reradiate_absorbed = np.asarray([facet.reradiate_absorbed for facet in facets], dtype=bool)

    static_indices: list[int] = []
    grouped_indices: dict[Hashable, list[int]] = {}
    grouped_callbacks: dict[Hashable, Callable[[float, np.ndarray], Sequence[Sequence[float]]]] = {}
    for index, facet in enumerate(facets):
        callback = facet.articulation_at
        if callback is None:
            static_indices.append(index)
            continue
        key: Hashable = id(callback) if articulation_group_key is None else articulation_group_key(facet)
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError("articulation_group_key must return hashable values") from exc
        grouped_indices.setdefault(key, []).append(index)
        grouped_callbacks.setdefault(key, callback)

    articulated_groups = tuple(
        (tuple(indices), grouped_callbacks[key]) for key, indices in grouped_indices.items()
    )
    return _PreparedSurfaceGeometry(
        normals_body=_readonly(normals_body),
        areas_m2=_readonly(areas_m2),
        cd=_readonly(cd),
        cr=_readonly(cr),
        lift_coefficient=_readonly(lift_coefficient),
        optical=_readonly(optical),
        specular=_readonly(specular),
        diffuse=_readonly(diffuse),
        reradiate_absorbed=_readonly(reradiate_absorbed),
        static_indices=tuple(static_indices),
        articulated_groups=articulated_groups,
        articulation_group_key=articulation_group_key,
    )


@dataclass(frozen=True)
class DetailedSurfaceForceModel:
    """Attitude-dependent drag, SRP, albedo and planetary IR acceleration.

    The callback arguments make time-varying attitude, atmosphere and
    ephemeris products explicit without importing a particular propagator.
    ``density_at`` returns kg/m³ and ``wind_body_at`` returns body-fixed m/s.
    The wind is rotated into J2000 using ``body_rotation_at``.  A nonzero
    ``body_angular_rate_body_rad_s`` adds explicit atmospheric co-rotation
    through ``omega x r``.  For a fixed atmosphere, callers may provide
    numeric values via ``density_kg_m3`` and ``wind_body_m_s`` instead.
    """

    mass_kg: float
    facets: tuple[SurfaceFacet, ...]
    body_to_inertial_at: Callable[[float, np.ndarray], np.ndarray] | None = None
    density_at: Callable[[float, np.ndarray], float] | None = None
    wind_body_at: Callable[[float, np.ndarray], Sequence[float]] | None = None
    body_rotation_at: Callable[[float], np.ndarray] | None = None
    body_angular_rate_body_at: Callable[[float, np.ndarray], Sequence[float]] | None = None
    sun_position_at: Callable[[float], Sequence[float]] | None = None
    central_body_position_at: Callable[[float], Sequence[float]] | None = None
    density_kg_m3: float = 0.0
    wind_body_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    body_angular_rate_body_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    body_radius_km: float = 0.0
    albedo: float = 0.0
    infrared_temperature_k: float = 0.0
    infrared_emissivity: float = 0.0
    solar_flux_1au_w_m2: float = SOLAR_FLUX_1AU_W_M2
    shadow_factor_at: Callable[[float, np.ndarray], float] | None = None
    albedo_shadow_factor_at: Callable[[float, np.ndarray], float] | None = None
    replaces_isotropic_drag: bool = True
    replaces_isotropic_srp: bool = True
    # Appended after the legacy replacement flags to preserve positional
    # construction of the pre-panel force model.
    planetary_radiation_panels: tuple[PlanetaryRadiationPanel, ...] = ()
    planetary_panel_rotation_at: Callable[[float], Sequence[Sequence[float]]] | None = None
    # Reference area convention for coefficients defined on all windward
    # material. This differs from a projected plate model at oblique incidence.
    aerodynamic_convention: str = "projected_facets"
    # Explicitly opt-in numeric tables for repeated flight evaluations.  This
    # is deliberately private so it cannot alter serialized receipts or the
    # positional constructor contract.
    _prepared_geometry: _PreparedSurfaceGeometry | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        mass = float(self.mass_kg)
        if not math.isfinite(mass) or mass <= 0.0:
            raise ValueError("DetailedSurfaceForceModel.mass_kg must be positive and finite")
        object.__setattr__(self, "mass_kg", mass)
        facets = tuple(self.facets)
        if not facets:
            raise ValueError("DetailedSurfaceForceModel requires at least one surface facet")
        if any(not isinstance(facet, SurfaceFacet) for facet in facets):
            raise ValueError("facets must contain SurfaceFacet values")
        if self.aerodynamic_convention not in ("projected_facets", "windward_area"):
            raise ValueError("Unknown aerodynamic_convention")
        panels = tuple(self.planetary_radiation_panels)
        if any(not isinstance(panel, PlanetaryRadiationPanel) for panel in panels):
            raise ValueError("planetary_radiation_panels must contain PlanetaryRadiationPanel values")
        object.__setattr__(self, "facets", facets)
        object.__setattr__(self, "planetary_radiation_panels", panels)
        numeric = {}
        for name, value, lower in (
            ("density_kg_m3", self.density_kg_m3, 0.0),
            ("body_radius_km", self.body_radius_km, 0.0),
            ("albedo", self.albedo, 0.0),
            ("infrared_temperature_k", self.infrared_temperature_k, 0.0),
            ("infrared_emissivity", self.infrared_emissivity, 0.0),
            ("solar_flux_1au_w_m2", self.solar_flux_1au_w_m2, 0.0),
        ):
            value = float(value)
            if not math.isfinite(value) or value < lower:
                raise ValueError(f"{name} must be finite and nonnegative")
            numeric[name] = value
        for name, value in numeric.items():
            object.__setattr__(self, name, value)
        wind_body = _vector(self.wind_body_m_s, "wind_body_m_s")
        angular_rate = _vector(self.body_angular_rate_body_rad_s, "body_angular_rate_body_rad_s")
        object.__setattr__(self, "wind_body_m_s", tuple(wind_body.tolist()))
        object.__setattr__(self, "body_angular_rate_body_rad_s", tuple(angular_rate.tolist()))
        if panels:
            if self.central_body_position_at is None:
                raise ValueError("planetary radiation panels require central_body_position_at")
            if any(panel.albedo > 0 for panel in panels):
                if self.albedo > 0:
                    raise ValueError("Select a single source for reflected planetary radiation")
                if self.sun_position_at is None:
                    raise ValueError("panel albedo requires sun_position_at")
            if self.infrared_temperature_k > 0 and self.infrared_emissivity > 0 and any(
                p.infrared_temperature_k > 0 and p.infrared_emissivity > 0 for p in panels
            ):
                raise ValueError("Select a single source for infrared planetary radiation")
        if self.planetary_panel_rotation_at is not None and not callable(self.planetary_panel_rotation_at):
            raise ValueError("planetary_panel_rotation_at must be callable")
        if self.albedo > 1.0 or self.infrared_emissivity > 1.0:
            raise ValueError("albedo and infrared_emissivity must be at most one")
        if type(self.replaces_isotropic_drag) is not bool or type(self.replaces_isotropic_srp) is not bool:
            raise ValueError("replaces_isotropic_drag and replaces_isotropic_srp must be booleans")
        if self.body_radius_km > 0.0 and self.central_body_position_at is None:
            raise ValueError("body_radius_km requires central_body_position_at")
        if self.albedo > 0.0 and (self.sun_position_at is None or self.body_radius_km <= 0.0):
            raise ValueError("albedo requires sun_position_at and positive body_radius_km")
        if self.infrared_temperature_k > 0.0 and self.body_radius_km <= 0.0:
            raise ValueError("infrared_temperature_k requires positive body_radius_km")

    def _rotation(self, t_s: float, state: np.ndarray) -> np.ndarray:
        value = np.eye(3) if self.body_to_inertial_at is None else self.body_to_inertial_at(t_s, state)
        return _rotation(value)

    def with_mass(self, mass_kg: float) -> DetailedSurfaceForceModel:
        """Return the same force model scaled for a perturbed spacecraft mass."""

        clone = replace(self, mass_kg=mass_kg)
        if self._prepared_geometry is not None:
            object.__setattr__(
                clone,
                "_prepared_geometry",
                _prepare_surface_geometry(clone.facets, self._prepared_geometry.articulation_group_key),
            )
        return clone

    def prepare(
        self,
        *,
        articulation_group_key: Callable[[SurfaceFacet], Hashable] | None = None,
    ) -> DetailedSurfaceForceModel:
        """Return a model with immutable tables for repeated evaluations.

        The ordinary model remains the default.  ``prepare`` is an explicit
        performance opt-in for repeated flight fits.  The prepared model has
        exactly the same public type, callbacks, metadata and equations, but
        evaluates facet geometry with numeric arrays and calls each
        articulation callback once per group per evaluation.  By default a
        group is formed by callback identity.  A caller may provide a
        hashable ``articulation_group_key`` when distinct callbacks are known
        to return the same frame.  Such callbacks must be deterministic and
        frame-equivalent for the supplied time/state.
        """

        if articulation_group_key is not None and not callable(articulation_group_key):
            raise ValueError("articulation_group_key must be callable")
        if self._prepared_geometry is not None and self._prepared_geometry.articulation_group_key is articulation_group_key:
            return self
        clone = replace(self)
        object.__setattr__(
            clone,
            "_prepared_geometry",
            _prepare_surface_geometry(clone.facets, articulation_group_key),
        )
        return clone

    def metadata(self) -> dict[str, object]:
        """Return a callback-free receipt suitable for OD/propagation metadata."""

        metadata = {
            "schema": "oel.detailed_surface_force_model.v1",
            "model": "articulated_surface_disk_radiation",
            "mass_kg": self.mass_kg,
            "facet_count": len(self.facets),
            "facets": [
                dict(
                    normal_body=list(f.normal_body),
                    area_m2=f.area_m2,
                    cd=f.cd,
                    cr=f.cr,
                    articulated=f.articulation_at is not None,
                    lift_coefficient=f.lift_coefficient,
                    optical_fractions=f.optical_fractions,
                    **({"reradiate_absorbed": True} if f.reradiate_absorbed else {}),
                )
                for f in self.facets
            ],
            "body_radius_km": self.body_radius_km,
            "albedo": self.albedo,
            "infrared_temperature_k": self.infrared_temperature_k,
            "infrared_emissivity": self.infrared_emissivity,
            "articulated_facet_count": sum(facet.articulation_at is not None for facet in self.facets),
            "surface_area_m2": sum(facet.area_m2 for facet in self.facets),
            "components": {
                "articulated_drag": any(facet.cd > 0.0 for facet in self.facets),
                "articulated_lift": any(f.lift_coefficient for f in self.facets),
                "articulated_srp": self.sun_position_at is not None
                and any(facet.cr > 0.0 or facet.optical_fractions is not None for facet in self.facets),
                "planetary_albedo": self.albedo > 0.0,
                "planetary_infrared": self.infrared_temperature_k > 0.0 and self.infrared_emissivity > 0.0,
            },
            "replaces_isotropic": {
                "drag": self.replaces_isotropic_drag,
                "srp": self.replaces_isotropic_srp,
            },
            "callbacks": {
                "body_to_inertial": self.body_to_inertial_at is not None,
                "density": self.density_at is not None,
                "wind_body": self.wind_body_at is not None,
                "body_rotation": self.body_rotation_at is not None,
                "body_angular_rate": self.body_angular_rate_body_at is not None,
                "sun_position": self.sun_position_at is not None,
                "central_body_position": self.central_body_position_at is not None,
                "direct_shadow": self.shadow_factor_at is not None,
                "albedo_shadow": self.albedo_shadow_factor_at is not None,
            },
            "units": {
                "state": "J2000 km and km/s",
                "surface": "m2",
                "mass": "kg",
                "density": "kg/m3",
                "wind": "m/s",
                "acceleration": "km/s2",
            },
        }
        # Keep receipts emitted by the legacy spherical model byte-for-byte
        # compatible at the key level.  Add panel-specific receipt fields only
        # when the opt-in map is actually active.
        if self.planetary_radiation_panels or self.planetary_panel_rotation_at is not None:
            metadata["planetary_radiation_panel_count"] = len(self.planetary_radiation_panels)
            metadata["planetary_radiation_panels"] = [
                {
                    "center_body_km": list(panel.center_body_km),
                    "normal_body": list(panel.normal_body),
                    "area_m2": panel.area_m2,
                    "albedo": panel.albedo,
                    "infrared_temperature_k": panel.infrared_temperature_k,
                    "infrared_emissivity": panel.infrared_emissivity,
                }
                for panel in self.planetary_radiation_panels
            ]
            metadata["components"]["planetary_panel_map"] = bool(self.planetary_radiation_panels)
            metadata["callbacks"]["planetary_panel_rotation"] = self.planetary_panel_rotation_at is not None
        if self.aerodynamic_convention == "windward_area":
            metadata["aerodynamic_convention"] = self.aerodynamic_convention
        return metadata

    def _density_wind(self, t_s: float, state: np.ndarray) -> tuple[float, np.ndarray]:
        density = self.density_kg_m3 if self.density_at is None else self.density_at(t_s, state)
        if not math.isfinite(float(density)) or float(density) < 0.0:
            raise ValueError("atmospheric density must be finite and nonnegative")
        wind_body = self.wind_body_m_s if self.wind_body_at is None else self.wind_body_at(t_s, state)
        wind_body = _vector(wind_body, "wind_body_m_s")
        angular_rate = (
            self.body_angular_rate_body_rad_s
            if self.body_angular_rate_body_at is None
            else self.body_angular_rate_body_at(t_s, state)
        )
        angular_rate = _vector(angular_rate, "body_angular_rate_body_rad_s")
        if np.linalg.norm(wind_body) > 0.0 or np.linalg.norm(angular_rate) > 0.0:
            if self.body_rotation_at is None:
                raise ValueError("body-fixed wind or co-rotation requires body_rotation_at")
            wind_rotation = _rotation(self.body_rotation_at(t_s))
            # The state position is km while the atmospheric wind and
            # angular rate are SI.  Apply co-rotation in metres before
            # rotating the resulting m/s wind into J2000.
            position_body_m = wind_rotation.T @ (state[:3] * 1000.0)
            wind_body = wind_body + np.cross(angular_rate, position_body_m)
            return float(density), wind_rotation @ wind_body
        return float(density), wind_body

    def _prepared_normals(
        self,
        geometry: _PreparedSurfaceGeometry,
        rotation: np.ndarray,
        t_s: float,
        state: np.ndarray,
    ) -> np.ndarray:
        """Evaluate all facet normals, sharing each prepared frame callback."""

        normals = np.empty_like(geometry.normals_body)
        if geometry.static_indices:
            indices = list(geometry.static_indices)
            normals[indices] = (rotation @ geometry.normals_body[indices, :, None])[:, :, 0]
        for indices, callback in geometry.articulated_groups:
            articulation = _rotation(callback(t_s, state))
            frame = rotation @ articulation
            index_list = list(indices)
            normals[index_list] = (frame @ geometry.normals_body[index_list, :, None])[:, :, 0]
        return normals

    @staticmethod
    def _prepared_sum_facets(
        geometry: _PreparedSurfaceGeometry,
        normals: np.ndarray,
        direction: np.ndarray,
        *,
        windward: bool,
    ) -> tuple[float, float]:
        """Integrate drag and windward lift areas from prepared arrays."""

        incidence = normals @ direction
        if windward:
            # A sign flip at grazing incidence switches the *whole* facet.
            # Preserve scalar matrix-vector order in _prepared_normals and
            # scalar dot rounding near the discontinuity.
            for index in np.flatnonzero(np.abs(incidence) <= 16 * np.finfo(float).eps):
                incidence[index] = np.dot(normals[index], direction)
        active = incidence > 0.0
        if windward:
            weights = np.where(active, geometry.areas_m2, 0.0)
            cl_area = float(np.sum(weights * geometry.lift_coefficient))
        else:
            weights = np.where(active, geometry.areas_m2 * incidence, 0.0)
            cl_area = 0.0
        cd_area = float(np.sum(weights * geometry.cd))
        return cd_area, cl_area

    @staticmethod
    def _prepared_response(
        geometry: _PreparedSurfaceGeometry,
        normals: np.ndarray,
        incoming: np.ndarray,
        *,
        lift: bool = False,
    ) -> np.ndarray:
        """Integrate a radiation or lift response from prepared arrays."""

        cosine = -(normals @ incoming)
        active = cosine > 0.0
        if not np.any(active):
            return np.zeros(3)
        weights = np.where(active, geometry.areas_m2 * cosine, 0.0)
        if lift:
            response = -geometry.lift_coefficient[:, None] * (
                normals + cosine[:, None] * incoming[None, :]
            )
            return np.sum(weights[:, None] * response, axis=0)

        total = np.zeros(3)
        scalar = active & ~geometry.optical
        if np.any(scalar):
            total += float(np.sum(weights[scalar] * geometry.cr[scalar])) * incoming
        optical = active & geometry.optical
        if np.any(optical):
            diffuse = np.where(
                geometry.reradiate_absorbed,
                1.0 - geometry.specular,
                geometry.diffuse,
            )
            coefficient = geometry.specular * cosine + diffuse / 3.0
            response = (
                (1.0 - geometry.specular[:, None]) * incoming[None, :]
                - 2.0 * coefficient[:, None] * normals
            )
            total += np.sum(weights[optical, None] * response[optical], axis=0)
        return total

    def _response(self, rotation, incoming, t_s, state, *, lift=False):
        """Effective vector area in m². Incoming points along particle travel."""
        total = np.zeros(3)
        for facet in self.facets:
            n = np.asarray(facet.normal_body)
            if facet.articulation_at is not None:
                n = _rotation(facet.articulation_at(t_s, state)) @ n
            n = rotation @ n
            cosine = -float(n @ incoming)
            if cosine <= 0:
                continue
            if lift:
                # Project inward normal into the plane perpendicular to the flow.
                response = -facet.lift_coefficient * (n + cosine * incoming)
            elif facet.optical_fractions is None:
                response = facet.cr * incoming
            else:
                specular, diffuse = facet.optical_fractions
                if facet.reradiate_absorbed:
                    diffuse = 1.0 - specular
                response = (1 - specular) * incoming - 2 * (specular * cosine + diffuse / 3) * n
            total += facet.area_m2 * cosine * response
        return total

    def _panel_radiation(
        self,
        t_s: float,
        state: np.ndarray,
        rotation: np.ndarray,
        sun_position: np.ndarray | None,
        center: np.ndarray,
        *,
        prepared_geometry: _PreparedSurfaceGeometry | None = None,
        prepared_normals: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return panel-map albedo and infrared accelerations.

        Each panel is treated as a small Lambertian emitter.  The panel map
        is deliberately separate from the spherical disk approximation.  A
        caller may therefore supply a body-fixed map without silently
        changing the existing spherical model.
        """

        albedo_force = np.zeros(3)
        infrared_force = np.zeros(3)
        panel_shadow = (
            1.0 if self.albedo_shadow_factor_at is None else float(self.albedo_shadow_factor_at(float(t_s), state))
        )
        if not math.isfinite(panel_shadow) or not 0.0 <= panel_shadow <= 1.0:
            raise ValueError("panel albedo shadow factor must be finite in [0, 1]")
        panel_rotation = (
            np.eye(3)
            if self.planetary_panel_rotation_at is None
            else _rotation(self.planetary_panel_rotation_at(float(t_s)))
        )
        for panel in self.planetary_radiation_panels:
            panel_center = center + panel_rotation @ np.asarray(panel.center_body_km)
            panel_normal = panel_rotation @ np.asarray(panel.normal_body)
            to_spacecraft = state[:3] - panel_center
            distance_km = float(np.linalg.norm(to_spacecraft))
            if distance_km <= 0.0:
                raise ValueError("planetary radiation panel cannot contain spacecraft")
            outgoing = to_spacecraft / distance_km
            view = max(0.0, float(np.dot(panel_normal, outgoing)))
            if view <= 0.0:
                continue
            # The spacecraft receiving facets see the panel along outgoing.
            if prepared_geometry is None or prepared_normals is None:
                receiver_area = self._response(rotation, outgoing, t_s, state)
            else:
                receiver_area = self._prepared_response(prepared_geometry, prepared_normals, outgoing)
            distance_m2 = (distance_km * 1000.0) ** 2
            if panel.albedo > 0.0:
                if sun_position is None:
                    raise ValueError("panel albedo requires sun_position_at")
                panel_to_sun = sun_position - panel_center
                sun_distance_km = float(np.linalg.norm(panel_to_sun))
                if sun_distance_km <= 0.0:
                    raise ValueError("body-panel Sun distance must be positive")
                illumination = max(0.0, float(np.dot(panel_normal, panel_to_sun / sun_distance_km)))
                incident = self.solar_flux_1au_w_m2 * (AU_KM / sun_distance_km) ** 2
                flux = incident * panel.albedo * panel.area_m2 * illumination * view / math.pi / distance_m2
                albedo_force += panel_shadow * flux * receiver_area / self.mass_kg / SPEED_OF_LIGHT_M_S / 1000.0
            if panel.infrared_temperature_k > 0.0 and panel.infrared_emissivity > 0.0:
                radiance = (
                    panel.infrared_emissivity
                    * STEFAN_BOLTZMANN_W_M2_K4
                    * panel.infrared_temperature_k**4
                    * panel.area_m2
                    * view
                    / math.pi
                    / distance_m2
                )
                infrared_force += radiance * receiver_area / self.mass_kg / SPEED_OF_LIGHT_M_S / 1000.0
        return albedo_force, infrared_force

    def evaluate(self, t_s: float, state_km_km_s: Sequence[float]) -> dict[str, np.ndarray]:
        """Evaluate all selected accelerations in J2000 km/s²."""

        state = np.asarray(state_km_km_s, dtype=float)
        if state.shape != (6,) or not np.all(np.isfinite(state)):
            raise ValueError("state_km_km_s must be a finite six-vector")
        rotation = self._rotation(float(t_s), state)
        prepared_geometry = self._prepared_geometry
        prepared_normals = (
            None
            if prepared_geometry is None
            else self._prepared_normals(prepared_geometry, rotation, float(t_s), state)
        )
        result = {
            "articulated_drag": np.zeros(3),
            "articulated_srp": np.zeros(3),
            "planetary_albedo": np.zeros(3),
            "planetary_infrared": np.zeros(3),
        }
        if any(f.lift_coefficient for f in self.facets):
            result["articulated_lift"] = np.zeros(3)
        density, wind = self._density_wind(float(t_s), state)
        relative_m_s = state[3:] * 1000.0 - wind
        speed = float(np.linalg.norm(relative_m_s))
        if density > 0.0 and speed > 0.0:
            flow = relative_m_s / speed
            # flow points from the spacecraft toward the incoming source. The
            # particle velocity is -flow, and the drag acceleration is -flow.
            windward = self.aerodynamic_convention == "windward_area"
            if prepared_geometry is None or prepared_normals is None:
                cd_area, cl_area = _sum_facets(
                    self.facets, rotation, flow, float(t_s), state, windward=windward
                )
            else:
                cd_area, cl_area = self._prepared_sum_facets(
                    prepared_geometry, prepared_normals, flow, windward=windward
                )
            result["articulated_drag"] = -0.5 * density * speed * speed * cd_area * flow / self.mass_kg / 1000.0

            if windward and cl_area:
                # In the aerodynamic frame positive lift points toward -Z
                # for flow along +X. The body lateral axis determines bank.
                axis = np.cross(rotation[:, 1], flow)
                norm = float(np.linalg.norm(axis))
                if norm < 1e-12:
                    raise ValueError("Windward lift is undefined with lateral flow")
                result["articulated_lift"] = (
                    0.5 * density * speed**2 * cl_area * (axis / norm) / self.mass_kg / 1000.0
                )
            elif not windward and "articulated_lift" in result:
                lift_response = (
                    self._response(rotation, -flow, t_s, state, lift=True)
                    if prepared_geometry is None or prepared_normals is None
                    else self._prepared_response(prepared_geometry, prepared_normals, -flow, lift=True)
                )
                result["articulated_lift"] = (
                    0.5
                    * density
                    * speed**2
                    * lift_response
                    / self.mass_kg
                    / 1000
                )

        sun_position = None
        sun_distance = None
        shadow = 1.0
        if self.sun_position_at is not None:
            sun_position = _vector(self.sun_position_at(float(t_s)), "sun_position_km")
            sun_delta = state[:3] - sun_position
            sun_distance = float(np.linalg.norm(sun_delta))
            if sun_distance <= 0.0:
                raise ValueError("spacecraft-Sun distance must be positive")
            sun_direction = sun_delta / sun_distance
            shadow = 1.0 if self.shadow_factor_at is None else float(self.shadow_factor_at(float(t_s), state))
            if not math.isfinite(shadow) or not 0.0 <= shadow <= 1.0:
                raise ValueError("shadow factor must be finite in [0, 1]")
            # sun_direction is photon travel direction. A face points toward
            # the Sun, so its outward normal is opposite that direction.
            cr_area = (
                self._response(rotation, sun_direction, t_s, state)
                if prepared_geometry is None or prepared_normals is None
                else self._prepared_response(prepared_geometry, prepared_normals, sun_direction)
            )
            pressure = self.solar_flux_1au_w_m2 / SPEED_OF_LIGHT_M_S * (AU_KM / sun_distance) ** 2
            result["articulated_srp"] = shadow * pressure * cr_area / self.mass_kg / 1000.0

        if self.albedo > 0.0 or self.infrared_temperature_k > 0.0:
            if self.central_body_position_at is None:
                raise ValueError("planetary radiation requires central_body_position_at")
            center = _vector(self.central_body_position_at(float(t_s)), "central_body_position_km")
            body_delta = state[:3] - center
            body_distance = float(np.linalg.norm(body_delta))
            if body_distance <= self.body_radius_km:
                raise ValueError("planetary radiation requires an exterior spacecraft state")
            body_direction = body_delta / body_distance
            # Body radiation travels toward the spacecraft. A receiving face
            # points toward the body, opposite body_direction.
            cr_body_area = (
                self._response(rotation, body_direction, t_s, state)
                if prepared_geometry is None or prepared_normals is None
                else self._prepared_response(prepared_geometry, prepared_normals, body_direction)
            )
            disk_factor = (self.body_radius_km / body_distance) ** 2
            if self.albedo > 0.0:
                if sun_distance is None:
                    raise ValueError("planetary albedo requires sun_position_at")
                sun_from_body = _vector(self.sun_position_at(float(t_s)), "sun_position_km") - center
                sun_body_distance = float(np.linalg.norm(sun_from_body))
                if sun_body_distance <= 0.0:
                    raise ValueError("body-Sun distance must be positive")
                phase = 0.5 * (1.0 + float(np.dot(body_direction, sun_from_body / sun_body_distance)))
                phase = min(1.0, max(0.0, phase))
                albedo_shadow = (
                    1.0
                    if self.albedo_shadow_factor_at is None
                    else float(self.albedo_shadow_factor_at(float(t_s), state))
                )
                if not math.isfinite(albedo_shadow) or not 0.0 <= albedo_shadow <= 1.0:
                    raise ValueError("albedo shadow factor must be finite in [0, 1]")
                incident = self.solar_flux_1au_w_m2 * (AU_KM / sun_body_distance) ** 2
                reflected = incident * self.albedo * disk_factor * phase
                result["planetary_albedo"] = (
                    albedo_shadow * reflected * cr_body_area / self.mass_kg / SPEED_OF_LIGHT_M_S / 1000.0
                )
            if self.infrared_temperature_k > 0.0 and self.infrared_emissivity > 0.0:
                emitted = (
                    self.infrared_emissivity * STEFAN_BOLTZMANN_W_M2_K4 * self.infrared_temperature_k**4 * disk_factor
                )
                result["planetary_infrared"] = emitted * cr_body_area / self.mass_kg / SPEED_OF_LIGHT_M_S / 1000.0
        if self.planetary_radiation_panels:
            center = _vector(self.central_body_position_at(float(t_s)), "central_body_position_km")
            if np.linalg.norm(state[:3] - center) <= self.body_radius_km:
                raise ValueError("planetary radiation requires an exterior spacecraft state")
            panel_albedo, panel_infrared = self._panel_radiation(
                float(t_s),
                state,
                rotation,
                sun_position,
                center,
                prepared_geometry=prepared_geometry,
                prepared_normals=prepared_normals,
            )
            result["planetary_albedo"] += panel_albedo
            result["planetary_infrared"] += panel_infrared
        return result

    def acceleration(self, t_s: float, state_km_km_s: Sequence[float]) -> np.ndarray:
        """Return the sum of selected detailed surface accelerations."""

        return np.sum(tuple(self.evaluate(t_s, state_km_km_s).values()), axis=0)


__all__ = [
    "AU_KM",
    "SOLAR_FLUX_1AU_W_M2",
    "SPEED_OF_LIGHT_M_S",
    "SurfaceFacet",
    "PlanetaryRadiationPanel",
    "DetailedSurfaceForceModel",
]
