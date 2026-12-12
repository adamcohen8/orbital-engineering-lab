# Atmospheric steering with ONP

Use this deterministic, single-spacecraft research adapter to compare the propellant required for a change in orbital plane and a return to a circular orbit. All coefficients, control authority, mass distribution and thermal protection data supplied by the fixture are illustrative.

## Run a matched pair

From an activated source installation, execute the following Python example. Each call validates the complete input before propagation. The evidence includes all states and commands, so large sweeps should start with screening and retain full histories for selected cases.

```python
import json
from pathlib import Path
from sim.analysis.aero_mission import run_case

for mode in ("direct", "aero", "hybrid"):
    result = run_case({"mode": mode, "mass_kg": 350.0, "target_deg": 10.0})
    with Path(f"{mode}.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    print(mode, result["summary"], result["burns"])
```

The adapter also accepts a reusable data-only vehicle definition under the
`vehicle` case field. See [reusable vehicle definitions](vehicle-definitions.md)
for the schema, content identity and the assumptions carried into the result.
Omitting `vehicle` preserves this document's synthetic lifting-body fixture.

For formal evidence and comparison dependencies see [study execution](../study-execution.md) and [bounded search](../aero-mission-search.md). The [table example](../../examples/configs/public_coefficient_table_aero.yaml) exercises loads in a general scenario. The study adapter owns its specific mission sequence and data product.

## Interpret the result

- All three strategies start at the same J2-balanced 500 km equatorial state. The target is the rotation of the orbit normal with free node longitude. Two-body osculating eccentricity can be nonzero even during a constant-radius J2 orbit.
- Direct uses a finite normal burn. Aero reserves propulsion for lowering and recovery. Hybrid also uses a finite normal burn to close the residual plane error. The recovery controller estimates transfer energy from current state, raises the opposite apsis and corrects velocity near the desired radius.
- Full propagation advances ONP RK4, attitude and mass, using [stage-dependent forces and moments](entry-aero.md), [limited control](../entry-control.md) and a [fixed-mass thermal network](spacecraft-resources.md). The default atmosphere is US Standard Atmosphere 1976. Heating is one-way. The fixture allocates a stagnation-equivalent heat input over five receivers by incidence and empirical weights, then integrates eight thermal nodes. This does not resolve a boundary layer or model ablation.
- The illustrative vehicle has 187 kg dry mass, 2 m² reference area, 0.5 m nose radius, 800 N nominal thrust and 320 s main-engine specific impulse. Inertia scales with starting mass and stays fixed within a case. Center of mass is fixed. Added propellant assumes tank capacity. Shape, structure and tanks are not redesigned by the adapter.
- Samples are interval starts. Use delivered `force_eci_n` on the half-open interval of length `dt_s`. The final sample closes the history. The main-engine Δv integral excludes torque-only control. Fuel includes that control. Heat rate is a sampled diagnostic. Use accumulated absorbed energy for comparisons to the sum across faces.
- Check `status`, `feasible`, `violations`, coast extrema and verified revolutions together. A completed pass may miss its target. A lost trajectory is never a recovered plane change. Acceptance requires 0.01° plane agreement, a 500 ±1 km coast for a full revolution in full mode and the selected study limits. These limits are assumptions. Check the actual node and actuator histories before drawing engineering conclusions.
- For deterministic sensitivity checks, `moment_scale` multiplies the three static moment coefficients, `heat_capacity_scale` multiplies the specific heat knots for all tabulated materials and `initial_speed_error_m_s` offsets initial speed along-track. These settings have no probability interpretation.
- Set `passes` from 1 to 8 and use `restore_each` to choose intermediate recovery. Rollout is triggered on the inbound altitude crossing. A trajectory above the threshold can exit without triggering it. Check the event log. All phases retain the propagated state.
- With `fidelity="screen"`, attitude is prescribed, loads are held over each step and there is no thermal history. Zero temperature and zero verified revolutions in this mode indicate missing evidence. Repropagate candidates in full mode. Refine with `step_scale` of 0.5 and 0.25. Compare against a matched direct case before claiming any fuel benefit.

## Render full mission evidence

The portable Python 3-D renderer uses the full mission JSON. Select it explicitly as shown below. The default review and MCP renderer uses a 2-D projection. The review-store recipe separately supports tabular evidence with fewer channels. The renderer requires Pillow and an ffmpeg encoder. Pass a fresh output path.

```python
from sim.review.animation_planning import (
    ReviewAnimationSpec, plan_portable_atmospheric_pass,
    render_portable_atmospheric_pass,
)

spec = ReviewAnimationSpec("atmospheric_pass_3d", "pass", fps=24,
                           max_rows=25000, extra={"renderer": "entry_film_3d"})
plan = plan_portable_atmospheric_pass("aero.json", spec)
film = render_portable_atmospheric_pass(
    "aero.json", spec, animation_plan_id=plan["animation_plan_id"], path="pass.mp4"
)
print(film.quality_path, film.contact_sheet_path)
```

The time map is nonlinear and follows actual firing intervals. Force arrows show the camera projection of square-root force relative to each vector's own peak. The mesh, Earth background and exhaust shape are illustrative. The numeric plane angle remains unscaled. Inspect the decoded movie, the contact sheet and the receipt before handoff.
