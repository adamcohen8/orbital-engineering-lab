# OEL Rust numerical core

This crate contains the numerical implementations behind OEL's public Python
bindings: ONP and OGP propagation, CR3BP and relative dynamics, attitude,
estimation, controls, coverage and free-space links, spacecraft and vehicle
models, and supported standalone analysis primitives.

See [building public native source](../../docs/native-source-build.md) for
Cargo tests, wheel builds, installation, dependencies and qualification limits.
Python retains configuration, workflow and evidence authority. A native
kernel's presence does not establish a supported product workflow.

The generated public manifest builds only the public source owners. Private
source builds retain a separate `pro` feature for their additional native
owners; these owners are absent from the public repository. Both builds use
one authoritative source implementation for each shared kernel.

Orbit states use km and km/s; times use seconds. Other numeric boundaries retain
the units documented by their Python owners. The SGP4 dependency and the
NRLMSISE-00 implementation retain their upstream licenses and provenance in
`vendor/` and `src/vendor/`. Additional force-model attribution is in
[NOTICE.txt](NOTICE.txt); repository code is Apache-2.0.

## Planetary ONP

`src/planetary.rs` is a separate Rust force plan for body-centered J2000 states.
It prepares gravity and atmosphere rotations, normalized static harmonics
through degree 80 in the Mars-qualified path, bounded exponential/log-density tables, cubic Hermite
ephemerides, drag, SRP and differential external gravity. RK4/RKF78/DOPRI5
stages stay in Rust; there is no Python mirror or stage callback. Earth
`ForcePlan` codes/layouts/bindings are unchanged. Python owns configuration,
local source validation, lifecycle, serial stepping and neutral artifacts.
The native `PlanetaryGravityDomainError` distinguishes a primary harmonic
reference-sphere exit from other model failures. The planetary lifecycle
discards that serial interval for all objects and reports the last valid
sample; it does not infer physical impact or evaluate an interior field.

Build with the existing maturin workflow (`maturin develop --release` from
this crate in an activated environment), or build a wheel and install it in
the intended runtime. `cargo test --manifest-path rust/oel-orbit/Cargo.toml`
from the repository root also exercises the standalone numerical core. Do
not replace another managed runtime's installed wheel during development.
See [Planetary ONP](../../docs/planetary-onp.md) for model/data contracts and
the optional SciPy/CSPICE reference qualification command.

## Extended external fields

`src/additional_gravity.rs` composes static external spherical harmonic fields
through degree 20. Each source owns its GM, radius, normalized coefficients and
rotation; a geometric Hermite ephemeris supplies its physical center relative
to the simulation origin. The evaluator subtracts the full field at the origin
from the full field at the spacecraft, including both monopole and harmonics.
It rejects interior/singular geometry and out-of-domain stages.

`AdditionalGravityPlan` exposes optional Earth and planetary composition
bindings with RK4/RKF78/DOPRI5 integration. Earth composition consumes the
existing `ONPForceContext` and native stage preparation. An external Earth
field can also consume the existing native EOP frame context. No additional
source branch enters the ordinary Earth force evaluator or integration loops.
See [extended third-body gravity](../../docs/additional-gravity.md).

## Bounded OGP batch workers

The native batch adapter can allocate bounded object-row workers and reports
requested, allocated, and used workers. Queries within each object remain
ordered; small batches and single-object batches stay serial. Scale worker
selection remains a Pro workflow. This does not change public single-scenario
serial stepping or establish a universal throughput improvement.

## Local profile-guided builds

Profile-guided optimization (PGO) is optional. For a local timing study,
install the matching Rust tool with `rustup component add llvm-tools-preview`.
Keep the same Rust toolchain, features, interpreter and sources for both
passes. Use a new absolute working directory for each profile. The following
Bash commands assume the repository root, an active Python environment with
Maturin, and a trusted representative ONP workload in `$TRAINING_SCRIPT`.
Set `$WORK` to the working directory.

```bash
set -eu
host=$(rustc -vV | sed -n 's/^host: //p')
profdata="$(rustc --print sysroot)/lib/rustlib/$host/bin/llvm-profdata"
manifest=rust/oel-orbit/Cargo.toml
python -m maturin build --release --locked --manifest-path "$manifest" \
  --out "$WORK/instrumented" -i python -- "-Cprofile-generate=$WORK/raw"
python -m zipfile -e "$WORK"/instrumented/*.whl "$WORK/instrumented"
PYTHONPATH="$WORK/instrumented:$PWD" python "$TRAINING_SCRIPT"
"$profdata" merge -o "$WORK/combined.profdata" "$WORK/raw"
python -m maturin build --release --locked --manifest-path "$manifest" \
  --out "$WORK/optimized" -i python -- "-Cprofile-use=$WORK/combined.profdata"
```

Check the extension path during training. Verify the optimized wheel in a
fresh process against the ordinary release build with identical inputs and
full state histories. Keep compiler training outside timed runs, record
training inputs and profile identity, and label PGO timings separately.
The standard release build remains portable across its supported CPU target.

Repeated ONP histories can retain exact, state-independent epoch data.
The planetary and packed ocean-tide caches grow in blocks with a combined
row payload limit of 110 MiB per process, plus the source keys. These are
in addition to frame, geometry and solid-tide storage. Budget separately for
each worker process. A changed epoch or table requires an exact match before
reuse. Every stage still evaluates the forces for its current state.
