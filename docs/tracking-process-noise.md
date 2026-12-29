# Process-noise calibration

`sim.estimation.process_noise_calibration` provides the X1/G statistical
boundary for stochastic force and tracking-state models. It does not replace
the OEL propagator or filter. `ProcessNoiseModel.discrete_covariance` delegates
continuous-to-discrete integration to the maintained
`sim.estimation.augmented_dynamics.discrete_noise` function.

## Physical sources

`PhysicalNoiseComponent` requires a name, physical kind, injection channels,
spectral-density model and units. Supported kinds are:

- `drag`, `srp` and `empirical_acceleration`, which inject into three velocity
  derivative channels and may use a direction or a full 3×3 covariance;
- `clock_offset` and `clock_drift`, which inject into scalar clock states;
- `bias`, which injects into a scalar measurement-bias state.

Each component may be white, random-walk or first-order Gauss–Markov. A
`ProcessNoiseModel` assembles all component blocks and named full cross terms,
validates the continuous spectral density, and returns the discrete covariance
from the Rust integration of the local covariance equation. Use
`numeric_backend="python"` for the independent SciPy Van Loan calculation. The state and channel names are
explicit; an unknown center, state ordering or force owner is rejected.

## Calibration protocol

Prepare one `CalibrationArc` per independent trial. It contains chronological
innovation residuals, the baseline predictive covariance, and the covariance
contribution of each named process-noise component. Optional cross-component
blocks are retained with their square-root scale coupling. The baseline and
each final covariance must be positive definite.

Fit with:

```python
result = calibrate_process_noise(
    model,
    training_arcs,
    confirmation_arcs,
    fit_components=("drag", "srp", "clock"),
    evaluator=run_maintained_filter,
)
```

Training and confirmation arc IDs must be disjoint. The fitter reports the
design rank, singular values, condition number, optimizer status, per-arc
negative log likelihood, whitened residual diagnostics and confirmation score
against the unscaled nominal model. It rejects unidentifiable component sets,
insufficient independent arcs, non-positive covariance, missing component
blocks, incompatible cross terms and failed optimization. Every declared model
component must have a covariance contribution in each arc; components omitted
from `fit_components` stay at scale one and remain in the predictive
covariance. `evaluator` is optional but is the route for a maintained OEL
filter/propagator replay; its report is stored with the calibration result.

The returned status is descriptive only. `calibrated_with_confirmation` means
the held-out score improved over the nominal profile; it is not operational
qualification. The existing G protocol still requires independent populations,
fresh confirmation data, selected force and sensor envelopes, and the
applicable sample-count and covariance-coverage gates. A profile cannot be
applied to a development arc by ID, and unknown unsupported cases remain in
the result's `unsupported_cases` field.

The example injects covariance from drag, solar radiation pressure, empirical
acceleration, clock offset, clock drift and range bias. The design rank uses
full covariance derivatives at unit scale, whitened on both axes by the
nominal covariance. Orthogonal sources may share the same total variance.
The rank is local and does not guarantee precise parameter recovery. Check
coverage on fresh data even after a successful likelihood improvement.

Use `result.model_for_evaluation(arc_id)` to reject reuse of training or
confirmation IDs when evaluating a frozen profile. The `calibrated_model`
property also permits deliberate replay of a development case.

For coupled transport, pass the maintained propagator's deterministic local
state Jacobian as `dynamics_jacobian` to `discrete_covariance` in the
declared state order. The model adds the specified stochastic decay rates,
so omit those terms from the supplied Jacobian. This preserves the covariance
between position and velocity, or clock offset and drift, over the interval.
Omitting the Jacobian discretizes only the noise model's own dynamics.
For residual sequences within an arc, use independent innovations or encode
the full correlated sequence as a single vector with joint covariance.

## Precision GNSS receiver forecasts

`sim.estimation.precision_gnss` applies a frozen acceleration-density profile
to the maintained `AugmentedONPDynamics` owner and calls the existing GNSS
batch, sequential and holdout implementation.

It is the supported route for a receiver refit after an earlier, disjoint
calibration campaign. The profile is fixed in ECI acceleration channels, in
`km^2/s^3`, and carries its source and training digest.

```python
import json
from pathlib import Path

from sim.estimation import (
    GNSSProcessNoiseProfile,
    PrecisionGNSSConfig,
    forecast_precision_gnss,
    recover_precision_gnss,
)

profile = GNSSProcessNoiseProfile(
    name="swarm-v1.6-pooled",
    spectral_density_km2_s3=(3.51e-16,) * 3,
    source="earlier-disjoint-receiver-arcs",
    training_count=143,
)
# A retained Swarm calibration receipt can be converted without importing
# private validation code.  This uses the trace-matched isotropic ECI policy.
# profile = GNSSProcessNoiseProfile.from_swarm_calibration(
#     json.loads(Path("noise.json").read_text())
# )
config = PrecisionGNSSConfig(profile=profile, mode="code", systems=("G",))
solution = recover_precision_gnss(
    epochs, precise_product, onp_orbit, eci_to_fixed, fit_count=fit_count, config=config
)
forecast = forecast_precision_gnss(solution, onp_orbit, [90000.0, 129600.0], profile=profile)
```

The returned packet records the process profile, native force identity,
forecast origin and holdout isolation. `forecast_precision_gnss` propagates
the filtered state and covariance through the same ONP process model without
assimilating future measurements. A profile trained on the rows being scored
is invalid for qualification. The profile is conditional empirical evidence,
not a universal covariance or an automatic production default. The orbit
passed to the wrapper remains the source of physical inputs such as gravity,
ephemeris, drag, radiation and integration step. The wrapper only adds the
declared receiver process density and records its digest.
