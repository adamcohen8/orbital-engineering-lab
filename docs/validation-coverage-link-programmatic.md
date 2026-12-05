# Coverage and Directed-Link Programmatic Acceptance

**Public experimental programmatic acceptance.** Coverage has a retained
independent reference comparison. Directed-link evidence includes a bounded
independent access-chain case and deterministic kernel checks.

This record covers the deterministic kernels introduced through Coverage
Phases 1-6. It is not a release-readiness or operational-authority claim.

Canonical conical coverage and directed spacecraft-to-spacecraft or
spacecraft-to-ground-station links now also have
evidence-only scenario YAML execution, completed ONP/review and ECI OGP history
normalization, primary review-store tables, and provider-backed event
refinement. They are exposed through a supported agent task recipe, named MCP
review queries, content-bound plot recipes, run-summary/index results, and
strict-QA native figures. Bounded mission scheduling now has a content-bound
adapter for completed optical-collection and directed-link products. Bounded
constellation design now composes ONP, ideal-nadir coverage, constellation
aggregation, and fixed-site directed links for an explicit small candidate
inventory. Other rich coverage, communications coverage, and causal ONP
consumers still require separate adapters.

## Reproducible Gate

Run from an activated OEL source checkout:

```bash
MPLBACKEND=Agg python -m pytest \
  sim/tests/test_global_coverage_phase1.py \
  sim/tests/test_global_coverage_phase2.py \
  sim/tests/test_global_coverage_phase3.py \
  sim/tests/test_coverage_link_remaining_phases.py \
  sim/tests/test_constellation_design.py \
  sim/tests/test_mission_scheduling.py \
  sim/tests/test_mission_scheduling_sources.py \
  sim/tests/test_orbital_analysis_adapters.py -q
```

The acceptance fixtures cover:

- frozen conical coverage parity, HEALPix identity, sparse intervals, dwell,
  revisit, censoring, regional/point queries, and deterministic artifacts;
- independently generated Astropy HEALPix 1.0.3 identity vectors and matched
  WGS84/cone end-to-end covered-cell counts for orders 5 through 8, embedded
  as expected values in the public Phase 2 tests;
- rectangular and pushbroom hard FOVs, WGS84 sampled boundaries, explicit Sun
  evidence, service constraints, chunk parity, and plot generation;
- an independently coded scalar hand ledger, exact SI constants, range-
  doubling loss, zero-margin closure, RF monotonicity, WGS84 clear/tangent/
  occulted/inside-Earth cases, attitude and non-identity mounting, fixed-site
  elevation, scalar/batch parity, and provider-refined/sample-bounded events;
- RF-qualified global coverage with an explicit Earth-terminal profile,
  non-closing margin fixtures, Phase 2 query compatibility, resource limits,
  chunk-stable scientific identity, and deterministic artifacts;
- exact synthetic constellation union, overlap, required multiplicity, failed
  cells, dwell, revisit, uniform domain/service identity, malformed-source
  rejection, and artifact fixtures;
- analytic Walker Delta/Star/shell spacing and circular-radius checks, bounded
  ONP-to-coverage/link composition, independent recomputation of retained
  coverage and union-availability series, strict resource rejection, stable
  ranking, receipt tamper rejection, and authoritative replay;
- exact bounded task selection with source and asset bindings, slew/settling,
  duty, storage, horizon energy, downlink, stable tie behavior, and artifacts;
- exact multi-asset scheduling plus retained-source conversion from real OEL
  optical-collection and directed-link products, including shared-station
  contention, delivered-data accounting, epoch/horizon/endpoint parity,
  capacity units, tamper rejection, and authoritative source-aware replay;
- standalone authorized next-boundary monitor delivery with consumer isolation
  and exact link-configuration binding. This proves the causal adapter
  protocol, not integration with an ONP or flight-software consumer; and
- source-bound cadence sensitivity evidence with nested epochs, matched
  non-refinement assumptions, and explicit caller limits.

The margin review plot is also inspected for legibility, clipping, threshold
visibility, and legend placement. Automated plot generation alone is not
visual acceptance.

## Outstanding Scientific Gate

The OEL development archive for the matched-assumption coverage comparison is
`validation-coverage-healpix-astropy-v1.json`. It records inputs, frame,
sampling, Earth model, HEALPix identity vectors, end-to-end covered-cell counts,
discrepancies, and tolerances. The public tests replay the retained values. A separately coded access-chain reference
checks link intervals, range, and free-space RF margin on one two-body
example with matched WGS84 geometry. OEL development retains the reference
scripts, input identities, and results for that case. Broader independent
directed-link validation remains open.

Real studies must also retain their own finer-cadence and next-order sensitivity
packets. Passing the synthetic acceptance suite does not establish convergence
for a different orbit, attitude history, FOV, RF profile, or horizon.

## Claim Boundary

The accepted envelope is sampled deterministic engineering analysis. It does
not establish atmospheric or weather availability, interference performance,
hardware calibration, packet delivery, operational communications assurance,
exact footprint polygons, probabilistic availability, full attitude slew
dynamics, time-varying power/thermal behavior, or orbit-design optimality.
