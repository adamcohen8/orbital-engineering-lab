# Comparing navigation results

Use `sim.estimation.tracking_benchmark.compare_tracking_benchmarks` for a
numerical comparison between two implementations. Run both with the same
input packet and physical conventions. Record their versions, tolerances,
ephemerides, units, clocks, frames, force settings, observation identities,
estimation windows and editing rules. Use a digest of that common contract
as the case identifier for archived comparisons. The optional source hash
identifies the output artifact behind each packet.

```python
from sim.estimation.tracking_benchmark import compare_tracking_benchmarks

common = dict(case="station-A two-way X band 60 s", origin="SSB",
              axes="J2000", time_scale="TDB", epoch="2000-01-01T12:00:00")

def packet(name, value):
    count = dict(kind="doppler_hz", channel="A/probe/A", epoch_s=60., value=value)
    return dict(**common, producer=name, version="1", samples=[count])

result = compare_tracking_benchmarks(packet("candidate", 4.25), packet("control", 4.5))
assert result["comparisons"][0]["metrics"]["signed_mean"] == -0.25
```

Each sample uses an explicit channel and epoch offset in seconds. Include
the count duration and tag convention in the contract. Both sides must have
identical sample identities. Duplicate, missing and off-epoch samples fail.
The comparison does no interpolation, time conversion, rescaling or editing.
A packet's metadata records what its producer asserted. Verify the actual
source and modeling assumptions before interpreting the numbers.

| Kind | Value at each epoch |
|---|---|
| `acceleration_km_s2` | Three inertial components for the named force or total |
| `state_km_km_s`, `estimate_km_km_s` | Cartesian position then velocity |
| `covariance_km_km_s` | Symmetric positive definite Cartesian 6×6 matrix in the same order |
| `range_km`, `sequential_range_ru`, `doppler_hz`, `phase_cycles` | One scalar in the specified units |

The result reports position and velocity norms separately. Scalar measurement
differences retain their signed mean. The extreme generalized eigenvalues
of the candidate and reference covariances bound the variance ratio along
any common state direction. They describe agreement between two uncertainty
models. Actual coverage requires independent residuals, suitable reference
uncertainties and a [forecast protocol](tracking-forecast.md). Optional
`runtime_s` and `platform` stay in the producer metadata. Report timings
separately and compare only equivalent workloads.

## Deep-space studies

1. Choose the [planetary forces](planetary-onp.md) and specify any
   [surface forces](planetary-force-models.md). Document attitude and
   planet-fixed frame identities. Keep [reconstructed events](tracking-small-forces.md)
   separate from events known at the forecast issue.
2. Preserve source records and time tags for [ODF](tracking-mro.md) or
   [TNF](tracking-tnf.md). Check [media corrections](tracking-deep-space-media.md)
   for each leg of the [signal path](tracking-deep-space.md). A missing
   calibration needs an explicit disposition.
3. Validate the measurement model with a supplied trajectory. Freeze
   the fitting set, screening, prior, uncertainty assumptions, fit parameters,
   comparison tolerances and confirmation set before estimating. Keep all
   observation scores alongside screened results.
4. Issue the predictions and [covariance](deep-space-covariance.md) before
   scoring. Track overlap, repeated stations, related ephemerides and common
   tracking data. Assess withheld measurements separately from state truth.
   Report failures and untested quantities alongside passing checks.

Run `python -m examples.tracking_od.deep_space_doppler` from the source root
for an example with simulated observations. This exercises a local fit.
Flight use needs mission-specific data and independent validation.
