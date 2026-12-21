# Optional planetary gravity for Earth-centered ONP

Use `simulator.dynamics.orbit.third_body_planets` to add distant point masses
to passive Earth-orbit propagation. Omit the field or use `[]` to leave
planetary gravity off. Existing presets and independent Sun and Moon switches
are unchanged. Solid Earth tides and radiation can still use the Sun or Moon
even when their direct gravity switches are off.

## Prepare local data once

Supply the JPL Solar System Dynamics DE440 short kernel
[`de440s.bsp`](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp)
(32,726,016 bytes, SHA-256
`c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2`).
Choose a new destination directory. OEL checks the kernel identity and
extracts the two tables locally. No network access is needed for extraction.

```sh
python -m sim.dynamics.orbit.prepare_de440 /path/to/de440s.bsp inputs/de440
```

The base table contains the Sun, Earth–Moon barycenter and geocentric Moon.
The optional companion is about 1.57 MiB including Pluto. Keep the two
files together. The reader checks their contents against the supported
kernel, target and center conventions and coefficient grids. A generic DE440
MAT file, a different time window or a partial archive will fail validation.

## Configure a run

Merge this fragment into a passive satellite scenario. Each active satellite
needs `runtime_profile: trajectory_only`. Use absolute paths or input paths
allowed by the scenario's path policy. The dates below are Julian UTC.

```yaml
simulator:
  initial_jd_utc: 2459669.5
  dynamics:
    attitude:
      enabled: false
    orbit:
      model: two_body
      numeric_backend: rust
      integrator: rk4
      third_body_sun: true
      third_body_moon: true
      third_body_planets: all
  environment:
    ephemeris_mode: de440
    de440_coeff_path: inputs/de440/de440_sun_moon.npz
    de440_planets_path: inputs/de440/de440_planets.npz
```

- `all` means Mercury, Venus, Mars, Jupiter, Saturn, Uranus and Neptune.
  A list such as `[venus, jupiter]` requests a subset. Include `pluto`
  explicitly if needed. Ordering is canonical. Duplicates, wildcards, Earth,
  Sun, Moon, mixed `all` and unknown names are rejected.
- The Python builder `build_basic_propagation_scenario` accepts
  `trajectory_only=True`, `initial_jd_utc`, `third_body_planets`,
  `de440_coeff_path` and `de440_planets_path`.
- The legacy `environment.third_body_planets` key alone leaves scenario
  gravity unchanged and warns. Remove it before setting the orbit field.
  Direct callers of `third_body_planets_plugin` retain their previous semantics,
  including Pluto in that plugin's wildcard selection.
- Validate the whole scenario with `python run_simulation.py --config my.yaml --validate-only`.
  The supported interval runs from 2000-01-01 through the 2050-01-01 UTC
  boundary. Split arcs at leap seconds. The forecast holds the latest known
  TAI minus UTC constant beyond the leap table. Check EOP, atmosphere and
  tide coverage separately.

## Model and limits

Each target uses the DE440 system barycenter and system GM. NAIF IDs are
1, 2, 4 through 8, and optionally 9. The origin is Earth 399, reconstructed
from the Earth–Moon barycenter and Moon. OEL evaluates geometric positions
at TDB in J2000 axes. With geocentric target vector **b** and spacecraft
position **r**, the differential acceleration is
`GM ((b − r)/|b − r|³ − b/|b|³)`. The Rust implementation rearranges this
expression to avoid cancellation at large distances. Planetary satellites
are included in their system mass. Close encounters, planetary tides,
individual satellite structure and planetary relativity are outside this model.

Use Earth-centered special ONP with RK4, RKF78 or DOPRI5. The native
extension must expose `ONP_EARTH_PLANETS_VERSION = 1`. An incompatible
wheel fails validation. Explicit `numeric_backend: python` selects the
reference path. The native path evaluates selected series at integration
stages and reuses the last exact epoch. Extra cost depends on the number
of targets and the other forces. Compare matched runs with planets off
and on, then tighten integration settings before interpreting a small change.

The selector composes with normalized Earth harmonics, drag, SRP and
[precision forces](orbit-precision-forces.md), including both tides,
Schwarzschild and Earth radiation. Use serial passive trajectories. OGP,
CR3BP, non-Earth primaries, additional gravity, control, active attitude,
lift, custom or coupled forces, collision stepping, object workers and
scenario campaigns are outside this interface.

## Inspect the result

The run summary records each object's normalized selection, applied target
IDs and GMs, time and frame conventions, source and file hashes, integrator
and actual execution path. With standard review detail, examine sampled
accelerations in km/s². These are evaluated at saved states. They are
separate from the integrator's internal stage samples.

```sh
python -m sim.review outputs/my_run --query "SELECT object_id, provenance_json FROM earth_planet_environment"
python -m sim.review outputs/my_run --query "SELECT object_id, time_s, body, ax_km_s2, ay_km_s2, az_km_s2 FROM earth_planet_acceleration ORDER BY sample_index, object_id, body LIMIT 24"
```

The `total` row sums only the selected planetary terms. Both tables are
absent when planets are disabled. The optional real-data regression tests
read `OEL_TEST_DE440_BASE` and `OEL_TEST_DE440_PLANETS` from the environment.
