# Covariance coverage qualification

`sim.estimation.covariance_coverage` answers a narrow statistical question:
does the reported covariance cover independent-arc errors at the declared one,
two, and three sigma levels? It consumes retained error and covariance arrays.
It does not rerun an estimator and it does not validate the force or
measurement model.

## Two different coverage questions

The report keeps these events separate.

| Quantity | Event | Nominal probability |
| --- | --- | --- |
| Marginal `kσ` | One coordinate satisfies `abs(eᵢ) ≤ k√Pᵢᵢ` | `2Φ(k) − 1` |
| Simultaneous ellipsoid `kσ` | `eᵀP⁻¹e ≤ k²` | `Fχ²(d)(k²)` |

For a six-state vector, a one-sigma ellipsoid does not contain 68.27% of
states. That 68.27% figure is the one-dimensional marginal interval. The
simultaneous event is a chi-square ellipsoid with a dimension-dependent
probability. A trajectory that looks reasonable in each coordinate can still
fall outside the simultaneous ellipsoid.

The default `ellipsoid_mode="radius_sigma"` uses the literal Mahalanobis
radius `k`. Set `ellipsoid_mode="marginal_probability"` when the study wants
the ellipsoid whose probability matches the one-dimensional `kσ` probability;
the report still exposes the resulting NEES threshold. Choose this explicitly
in the frozen protocol rather than silently mixing interpretations.

Marginal coverage is evaluated per coordinate over independent arcs. The
coordinates of one state are not treated as additional independent members.
Ellipsoid coverage has one Bernoulli outcome per independent arc.

## Frozen protocol and confidence gates

Define a `CoverageProtocol` before looking at qualification outcomes. It
records the state dimension, sigma levels, independent-unit definition,
minimum member floor, family-wise alpha, missing-data policy, and optional
coverage gates. The default floor is 100 independent arcs. A thousand samples
within one arc still count as one independent member.

For each fraction the owner returns an exact Clopper–Pearson binomial
confidence interval. A declared `CoverageGate` passes only when the complete
confidence interval is inside its allowed range. A gate is separate from the
automatic nominal-consistency check, which tests whether the declared
Gaussian nominal probability lies within the interval. Results include signed
margins in probability units.

An optional `power_target` and absolute `power_effect` plan the sample count.
The family count always includes at least one test per coordinate and one
ellipsoid per level, plus a two-sided test of the mean normalized estimation
error squared (NEES). With independent centered Gaussian errors the sum has
a chi-square distribution with dimension times member count degrees of
freedom. Inspect the largest individual NEES even when all three coverage
fractions look plausible. A few large misses can dominate the mean.
The sample plan targets coverage differences in feasible directions. It
checks power again at the observed sample count because discrete power need
not increase at every step. The required count uses an exact two-sided binomial rejection region for every
marginal and ellipsoid nominal probability, after family-alpha allocation.
The search starts at the independent-member floor and checks each integer
count. Only alternatives within `[0, 1]` are physically possible.

## Independent references and dependence

An empirical state-reference result requires reference covariance. Set
`reference_dependence="independent"` only when the reference is known to have
zero cross-covariance, or use `"known_cross_covariance"` and supply one cross
matrix per arc. The effective error covariance is

```text
Perror = Pestimate + Preference − Cestimate,reference − Cestimate,referenceᵀ
```

The joint estimate/reference block is checked for positive semidefiniteness.
Unknown dependence returns `unavailable`; it is never silently treated as
zero. The empirical claim is therefore distinct from a synthetic-truth
consistency result.

## Replay and controls

Retain `protocol`, `protocol_sha256`, `unit_ids`, `errors`, `covariances`, the
reference arrays when present, dependence metadata, and `arrays_sha256`.
Replay the packet without an estimator:

```python
from sim.estimation.covariance_coverage import reconstruct_coverage_report

report = reconstruct_coverage_report(saved_packet)
```

Replay recomputes effective covariance from the retained source arrays. It
rejects changes to protocol, IDs, errors, covariance arrays, development IDs,
evidence class, or dependence metadata. It never trusts a serialized
`effective_covariances` shortcut.

Use `covariance_scale_controls` to run the same errors against nominal,
too-small, and too-large reported covariance. A correct control should pass
while both deliberately overconfident and deliberately over-conservative
controls fail the nominal coverage checks. These are negative controls, not a
claim that every real model mismatch has a scalar covariance signature.

The worked example creates a Gaussian statistical population only:

```bash
python examples/tracking_od/covariance_coverage.py outputs/covariance_coverage
python -m sim.review.od score-coverage outputs/covariance_coverage/population.json
```

Replace it with saved records from the relevant OEL estimator and fresh,
untouched observations before making an empirical forecast claim. Missing
horizons, insufficient independent arcs, unknown reference dependence, and
unsupported data remain visible as `unavailable` rather than passing.
