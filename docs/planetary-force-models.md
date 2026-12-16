# Planetary surface force models

The planetary numerical propagator has a qualified isotropic drag and solar
radiation pressure path.  Studies that need attitude-dependent projected area
can opt into `sim.dynamics.planetary.force_models.DetailedSurfaceForceModel`.
Its callbacks make the attitude, atmosphere and ephemeris products explicit.

```python
from sim.dynamics.planetary.force_models import DetailedSurfaceForceModel, SurfaceFacet
from sim.dynamics.planetary.propagation import PlanetaryForcePlan

surface = DetailedSurfaceForceModel(
    mass_kg=1100.0,
    facets=(
        SurfaceFacet((1, 0, 0), 15.0, cd=2.2, cr=1.3),
        SurfaceFacet((-1, 0, 0), 15.0, cd=2.2, cr=1.3),
    ),
    body_to_inertial_at=lambda t, state: attitude_dcm(t, state),
    density_at=lambda t, state: atmosphere_density(t, state),
    wind_body_at=lambda t, state: atmosphere_wind(t, state),
    sun_position_at=lambda t: sun_position(t),
)
plan = PlanetaryForcePlan(environment, mass_kg=1100.0, detailed_forces=surface)
```

For repeated orbit fits with many facets, call `surface = surface.prepare()`
before constructing the force plan. This returns a new model with read-only
facet tables. Each evaluation computes the current attitude and reuses one
rotation for all facets sharing the same articulation callback. Use deterministic
callbacks. If separate callbacks describe one identical frame, you can pass
`articulation_group_key` as a function from facet to a hashable frame ID.
The first callback in each group supplies its rotation at every evaluation.
Group only frames that agree for every time and state. Without a key, grouping
uses callback identity.

A mass change via `with_mass()` preserves preparation. After replacing facets
with `dataclasses.replace`, call `prepare()` on the replacement. The ordinary
scalar path remains the default. Floating-point sums can differ in the last
digits. Check against the scalar path on representative trajectories, including
shadow and windward transitions, before adopting the prepared path for a fit.

The same model can be attached explicitly to a validated planetary OD adapter;
ordinary runs remain unchanged when the keyword is omitted:

```python
from sim.estimation.od_dynamics import PlanetaryONP

od_model = PlanetaryONP(cfg, "probe", detailed_forces=surface)
receipt = od_model.metadata()["detailed_surface_force_model"]
```

The keyword is intentionally an object-level Python API rather than an
implicit YAML setting: callbacks and their external data products must be
constructed and reviewed by the caller. `PlanetaryONP` carries the model
through parameter-perturbation arcs and updates its mass for finite-difference
mass partials when the model is a `DetailedSurfaceForceModel`.

`DetailedSurfaceForceModel.evaluate` returns four named accelerations in
`km/s²`: `articulated_drag`, `articulated_srp`, `planetary_albedo`, and
`planetary_infrared`.  The latter two use a spherical-body disk approximation.
They are intended for force-model sensitivity studies.  They do not represent
a maps-based radiance product, a validated atmosphere, or a spacecraft
thermal/optical calibration.

When a detailed model is attached, `PlanetaryForcePlan.stage` includes its
components and `PlanetaryPropagator` evaluates the same callbacks at every
integrator stage.  RK4, RKF78, and DOPRI5 use the existing OEL integrator
owners.  The native Rust stage remains the owner of the base gravity, third
body, isotropic drag and isotropic SRP terms.  This opt-in path has no effect
on existing YAML scenarios.

Facet normals point outward in body coordinates. A body-to-inertial matrix
must be a proper orthonormal rotation. Each source uses the corresponding
source-facing normal: drag uses the relative-flow direction (the force is
opposite it), direct SRP uses the direction opposite photon travel (toward the
Sun), and planetary radiation uses the direction toward the central body.
`SurfaceFacet.articulation_at(t, state)` can provide a separate proper
rotation from that facet's local frame into the spacecraft body frame; this is
useful for independently articulated panels. Surface areas are m², and the
mass is kg.

Atmospheric density is kg/m³ and wind is body-fixed m/s. `body_rotation_at(t)`
must be supplied for nonzero body-fixed wind or co-rotation; it maps the
atmosphere/body-fixed frame into J2000. If
`body_angular_rate_body_rad_s` (or its callback form) is nonzero, the model
adds the explicit co-rotation velocity `ω × r` in body-frame metres before
rotating the wind into J2000. The state position is J2000 km, while the wind
and angular-rate inputs remain SI. Sun and planetary positions are J2000 km.

Direct eclipse and planetary illumination are separate inputs. `shadow_factor_at`
scales only direct SRP. Albedo uses a spherical-body Lambert phase factor and
can optionally use `albedo_shadow_factor_at` for a distinct illumination
shadow; infrared emission is not attenuated by the direct-SRP shadow callback.

The detailed drag and SRP models replace the corresponding isotropic loads by
default. `PlanetaryForcePlan` rejects a configuration that would include both
loads when the native selection is enabled, preventing silent double counting.
Set the native `cd*drag_area_m2` or `cr*srp_area_m2` to zero when attaching a
detailed model, or explicitly disable the corresponding native selection. A
disabled native selection remains disabled even if legacy object coefficients
are still present. Planetary albedo and infrared terms can be used with either
base load.

The propagation metadata contains a callback-free
`oel.detailed_surface_force_model.v1` receipt with facet count, articulated
facet count, enabled components, replacement policy, and input units. A
custom force object may provide its own `metadata()` mapping; otherwise the
runtime records its type and marks detailed metadata unavailable.

The surface model is a reusable mechanism for future articulated spacecraft
geometry and force estimation.  It has unit and integration tests, but no
flight qualification evidence.  MRO or another mission must supply attitude,
area, optical coefficients, atmospheric conditions and calibration products
before these forces are used for operational OD.
