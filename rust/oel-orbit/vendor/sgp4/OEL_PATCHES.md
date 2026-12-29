# Pinned upstream and local changes

This is the MIT licensed sgp4 2.4.0 crate from the local Cargo registry.
The original per-file SHA-256 values are retained in UPSTREAM_SHA256.json;
LICENSE and the upstream Cargo manifests are preserved.

The OEL patch reuses paired sine/cosine evaluations in propagation. It keeps
all equations, constants, Kepler iteration limits, convergence tolerances,
error handling and AFSPC/improved mode contracts unchanged. The final
converged Kepler iteration's paired values are reused; if all ten iterations
update the angle, a fresh final pair is evaluated. Arithmetic terms
retain their original grouping.

The additive PreparedPropagation context hoists only the invariant near-Earth
inclination trig pair. The original Constants fields and serde schema are preserved
for ordinary f64 propagation. Deep-space inclination is still
evaluated per sample. Both original and prepared calls share one authoritative
propagation body; no alternate equations or convergence policy are added.

The shared propagation body returns a decay error when the corrected radius
is below one Earth radius, matching Vallado SGP4 status 6.

OEL adds src/differential.rs for fixed-width first derivatives. The original
Kozai-to-Brouwer mean-motion expression in src/lib.rs now lives in one
generic function there, instantiated for f64 and dual values. The f64 path
retains its grouping, checks and errors. Upstream hashes still describe the
unmodified 2.4.0 source. No new crate or feature is required.

The near-Earth coefficients, secular and periodic corrections, and final
TEME conversion now share generic arithmetic with f64 as the default.
The scalar Kepler loop retains
its stopping rule and clipping. The dual path differentiates the implicit
root using the final sine and cosine pair. NearEarth holds initialized
coefficients for a fixed seed basis. StepTrace records the unfloored
eccentricity, angular coordinates and solver diagnostics for OEL to check
before returning derivatives. Ordinary propagation retains its state errors.

NearEarth::propagate_seeded accepts a dual elapsed time in minutes.
The secular and short-period calculations share the same scalar type
as initialization. Epoch and discrete branch selection remain fixed.
NearEarth::propagate supplies a constant elapsed time for existing callers.

The deep-space equations in src/deep_space.rs and src/third_body.rs share
the scalar operations introduced in src/differential.rs. The resonance
coefficients in src/propagator.rs and the integration state default to f64.
DeepSpace owns a separate cursor for each seed basis, with dual longitude
and mean motion at integer steps and scalar step times. Only finite converged
updates are retained. Propagation uses the epoch-dependent lunar and solar
terms at a fixed epoch and records the active resonance, inclination and
eccentricity branches. The improved-mode elapsed-time derivative acts on
the final interpolation and periodic terms. This patch adds no dependency.

For half-day resonance, the G520 quadratic includes eccentricity 0.715,
matching Vallado's improved-mode SGP4 initialization. The upper cubic
applies only above that value. The exact switch still withholds derivatives.

Resonant deep-space propagation rejects nonpositive or non-finite interpolated
mean motion before converting it to semimajor axis. Both scalar and dual
paths return a propagation error (Vallado status 2 for nonpositive motion).

Deep-space initialization keeps the lunar mean anomaly in Vallado's
dscom evaluation order. Folding the perigee term into the coefficients
changes the rounded phase, which can shift the propagated state near
a perturbed inclination of π.
