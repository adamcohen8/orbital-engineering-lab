# Scenario Covariance Analysis

OEL v1 includes local single-scenario covariance analysis. It runs the nominal
scenario, then propagates the configured six-state ECI covariance using
finite-difference state transition matrices around the nominal trajectory.

The propagation uses the same configured OEL orbit force plugins and the
nominal applied acceleration history. It does not model estimator update
covariance, controller-feedback sensitivity, maneuver execution uncertainty, or
catalog/TLE covariance. Optional collision-risk screening projects the combined
relative covariance into the encounter plane and estimates a small-hard-body
screening probability of collision. Treat the output as engineering-analysis
evidence over the assumptions in the scenario, not operational
collision-avoidance authority.

## YAML Shape

```yaml
analysis:
  enabled: true
  study_type: covariance
  covariance:
    objects:
      target:
        frame: eci
        position_sigma_km: 0.01
        velocity_sigma_km_s: 0.00001
      chaser:
        frame: eci
        diagonal:
          - 0.0001
          - 0.0001
          - 0.0001
          - 0.0000000001
          - 0.0000000001
          - 0.0000000001
    pairs:
      - deputy_id: chaser
        chief_id: target
        collision_screening:
          enabled: true
          hard_body_radius_m: 20.0
    finite_difference:
      position_step_km: 0.001
      velocity_step_km_s: 0.000001
    process_noise:
      enabled: false
      acceleration_sigma_km_s2: 0.0
```

Initial covariance is currently ECI Cartesian position/velocity only. Each
object can define either a full `covariance` 6x6 matrix, a 6-value `diagonal`,
or position/velocity sigma shortcuts. Pair products combine configured object
covariances and transform them into the pair's RIC relative frame.

`collision_screening` is optional per pair. It accepts `hard_body_radius_m` or
`hard_body_radius_km` and currently supports the `small_object` method. The
screening method finds closest approach along the saved nominal trajectory,
interpolates the combined position covariance, projects it into the plane
normal to relative velocity, and estimates `Pc` as the local 2D Gaussian density
over the hard-body disk. If the nearest point is a clipped endpoint whose
linear closest approach lies outside the saved segment, the screen retains
the measured separation and withholds the encounter plane and Pc. A single
sample or negligible relative speed also leaves Pc unavailable.

## Run

Save the scenario with its covariance configuration as `covariance.yaml` and enable standard review output.

```bash
.venv/bin/python run_simulation.py --config covariance.yaml --validate-only
.venv/bin/python run_simulation.py --config covariance.yaml
```

## Outputs

The workflow writes normal single-run artifacts plus:

- `covariance_summary.json`
- `covariance_object_history.csv`
- `covariance_pair_history.csv`
- `conjunction_screening.csv` and `conjunction_screening.json` when collision
  screening is enabled for at least one pair
- `covariance_report.md`

When `outputs.review.enabled: true`, the workflow also appends these review
tables to `review/run.sqlite`:

- `covariance_state`
- `object_state_covariance`
- `relative_covariance`
- `conjunction_screening`

Named review queries:

```bash
.venv/bin/python -m sim.review outputs/pro_covariance_rendezvous_screen \
  --saved-query object_covariance_summary --json

.venv/bin/python -m sim.review outputs/pro_covariance_rendezvous_screen \
  --saved-query object_covariance_provenance --json

.venv/bin/python -m sim.review outputs/pro_covariance_rendezvous_screen \
  --saved-query relative_covariance_summary --json

.venv/bin/python -m sim.review outputs/pro_covariance_rendezvous_screen \
  --saved-query relative_covariance_history --json

.venv/bin/python -m sim.review outputs/pro_covariance_rendezvous_screen \
  --saved-query closest_approach_screening --json
```

These are supported read-only review queries for completed covariance outputs.
They are listed only when their corresponding review tables are present; use
`--list-saved-queries` on the completed output to see the applicable set. The
ordinary bounded custom-query route remains available for an authorized reader,
and the public MCP saved-query resource advertises these names.

The query results are engineering-analysis and triage evidence over the
scenario's stated covariance assumptions. They are not calibrated estimator
covariance, catalog custody, or operational conjunction authority.

## Current Limits

- Initial covariance must be ECI Cartesian.
- The finite-difference STM is computed around the nominal trajectory.
- Nominal applied accelerations are treated as deterministic inputs.
- Estimator updates, sensor schedules, controller feedback sensitivity, and
  maneuver execution errors are not included yet.
- Collision screening uses a small-hard-body encounter-plane approximation. It
  is a triage metric, not a catalog-grade conjunction assessment calculation.

The saved covariance describes the assumptions specified in the scenario. Estimator covariance calibration requires separate evidence.
