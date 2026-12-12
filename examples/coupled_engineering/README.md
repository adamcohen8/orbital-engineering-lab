# Coupled spacecraft engineering acceptance studies

These three offline studies are small, public-safe examples for the OEL v1.4.0
coupled-engineering release. They use synthetic or illustrative inputs and
retain machine-readable summaries beside the generated evidence. They are
regression fixtures and teaching examples. They do not qualify a vehicle,
payload, orbit, link or thermal-protection system.

The examples answer three related questions.

| Study | Question | Primary evidence |
| --- | --- | --- |
| Orbital computing | How much of a fixed compute burst is served while the modeled payload stays within its thermal state? | Review store, resource history, energy ledger, protection hours, node/time extrema, margins and refinement evidence |
| Earth observation | Which planned collection and downlink activities are achievable under a fixed schedule and spacecraft resource model? | Collection and link products, schedule manifest, four scheduled-resource packets, per-activity dispositions and storage reconciliation |
| Atmospheric flight | Can the selected vehicle mode satisfy its trajectory, control and propellant criteria? | Per-mode histories, force and heat diagnostics, summary limits and explicit unavailable thermal evidence |

## Validate the inputs

From the repository root, validate the compute configuration before running it.

```bash
python run_simulation.py \
  --config examples/coupled_engineering/orbital_computing.yaml \
  --validate-only
```

The YAML is a trusted, checked-in public fixture. Do not run a configuration
from an unfamiliar source until it has passed the documented safe-validation
and trust checks.

## Run the studies

Each command requires a new or empty output directory. The study scripts write
the normalized inputs, generated evidence and a `summary.json` receipt there.

```bash
python examples/coupled_engineering/orbital_computing.py \
  --output-root outputs/coupled-engineering/orbital-computing

python examples/coupled_engineering/earth_observation.py \
  --output-root outputs/coupled-engineering/earth-observation

# A quick deterministic screen. It intentionally has no thermal history.
python examples/coupled_engineering/atmospheric_flight.py \
  --output-root outputs/coupled-engineering/atmospheric-screen \
  --fidelity screen

# Full atmospheric resource propagation. This is the more expensive exercise.
python examples/coupled_engineering/atmospheric_flight.py \
  --output-root outputs/coupled-engineering/atmospheric-full \
  --fidelity full
```

The Earth-observation chain creates synthetic collection opportunities and
directed-link products, solves a bounded fixed schedule, then passes the
retained SAT-A windows through the scheduled-resource owner four times:
thermal stress, power-limited, ample-resource and a deliberately late-delivery
threshold. Thermal stress binds the observation to a named camera load, trips
the declared thermal limit, withholds service and produces no image bytes.
The ample-resource case delivers a real retained image byte count; the late
threshold case records produced-but-undelivered bytes and reconciles them as
remaining storage. Every packet retains per-activity limiting reasons and
delivery results. It does not invent visibility windows, reschedule missed
activities or assert image quality.

The orbital-computing YAML uses a two-node payload/radiator network, a fixed
Sun, a two-body Earth-centered orbit and a 600-second high-load interval. The
script compares monitor and protected thermal-control responses and writes a
three-level timestep-refinement packet. Protection is credited only for the
observed modeled withholding and temperature difference. The report includes
protected hours, trip/restart counts, the limiting payload node and time, the
temperature margin to the named threshold, and a doubled-radiator heat-
rejection comparison. Refine only the thermal step from 1 to 0.5 to 0.25 seconds.
The retained load intervals establish the effective step. The output clock
stays at 2 seconds and the controller clock stays at 1 second.

The atmospheric screen reports `thermal_evidence: not_evaluated` because the
screen fidelity does not evaluate a thermal history. The adapter uses the
typed `aero_comparison` owner, matched resolved vehicle assumptions and its
retained result identities; it does not interpret a numeric placeholder as a
temperature. The packet therefore distinguishes comparison eligibility from
full acceptance eligibility: the direct baseline can be available for the fuel
comparison while remaining unavailable for a thermal acceptance claim. Use
`--fidelity full` for component, peak-temperature and peak-time evidence. Full
cases also report the actual 500 km coast bounds and one-revolution verification
limit, preserve a recovered case's separate plane-change shortfall and time,
and run a small aero timestep-refinement exercise. These are bounded research
acceptance studies, not flight qualification or an operational recommendation.

## Inspect the evidence

For the orbital case, inspect the saved review store with the normal OEL review
interface. The summary includes the exact review-store path and evidence
manifest. For the Earth-observation case, start with these files.

```text
sources/evidence/schedule/mission_schedule_summary.json
sources/evidence/schedule/mission_data_delivery.csv
scheduled_resources/thermal_stress/scheduled_resources_evidence.json
scheduled_resources/power_limited/scheduled_resources_evidence.json
scheduled_resources/unconstrained/scheduled_resources_evidence.json
scheduled_resources/deadline_limited/scheduled_resources_evidence.json
summary.json
```

For the atmospheric case, each mode has a complete JSON result and the
top-level summary records the mode's status, fuel, trajectory, heat-flux
diagnostic, thermal-evidence state and violations.

## Interpretation boundaries

These studies demonstrate reproducible composition of existing OEL models.
They are not claims of flight readiness, a global optimum, operational
availability, hardware performance or independent model validation. Numerical
repeatability and artifact integrity are separate from physical correctness.
The supplied assumptions, source hashes, model limits and synthetic data
remain part of every engineering conclusion.
