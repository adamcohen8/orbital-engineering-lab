# Building public native source

The public repository includes the Rust implementations used by public OEL
numeric routes and the RPO Trainer. Python owns configuration, workflows,
resource loading, event and mission policy, provenance, and evidence artifacts.
The public-source export includes the main orbit and Trainer crates, their
Cargo lockfiles, Python build manifests, and the required vendored dependency
source and licenses. It also includes a source-only precision-force library
and an [optional OGP-only extension](ogp-parallelism.md).

## Build and install

Use an activated Python environment supported by `docs/installation.md`.
Core flight-software stacks use both native wheels, including for a source install
with `.[dev]`. Build both crates for the same interpreter and pass
`--find-links dist/native` so pip can find the wheels. The `game` extra adds
Trainer dependencies.

When upgrading a source installation from OEL 1.6, rebuild the native wheels
from the new checkout before installing OEL. The orbit wheel from 1.6
(`0.18.6`) lacks the Earth planetary gravity binding. The development checkout requires the multi-arc covariance, process-noise and RTS bindings in
`oel-rust-orbit>=0.18.10,<0.19`. Use an empty wheel directory and the
constraints file for your Python version. After installation, verify that
`python -c "import oel_rust_orbit as orbit; print(orbit.ONP_EARTH_PLANETS_VERSION)"`
prints `1`. For a managed installation, follow the
[managed update procedure](installation.md) instead.

Install Rust/Cargo 1.85 or newer and Maturin, then run from the repository root.
The example uses CPython 3.14; select the matching constraints file for your
interpreter (for example, `constraints/py313.txt` for Python 3.13):

```bash
python -m pip install "maturin>=1.10,<2"
cargo test --locked --manifest-path rust/oel-orbit/Cargo.toml
cargo test --locked --manifest-path rust/oel-game/Cargo.toml
python -m maturin build --release --locked --manifest-path rust/oel-orbit/Cargo.toml --interpreter python --out dist/native
python -m maturin build --release --locked --manifest-path rust/oel-game/Cargo.toml --interpreter python --out dist/native
python -m pip install -c constraints/py314.txt --find-links dist/native ".[dev,game]"
python -m pip check
oel trainer --help
python run_simulation.py --doctor
python run_simulation.py --quickstart --validate-only
```

Cargo and pip may download declared public dependencies. To build offline,
prepare those dependencies first and add `--offline` to Cargo/Maturin commands.
The wheels are specific to the build host; a successful local build does not
establish qualification on another OS or architecture. Signed managed bundles
retain the exact host-qualified wheels and remain the supported installation
route for the qualified target described in `docs/installation.md`.

## Public implementation coverage

`rust/oel-orbit/src/` contains the shared implementations for ONP integrators
and force models, planetary ONP and external harmonic gravity, OGP-SGP4/SDP4, CR3BP, relative dynamics, attitude, estimation,
control and actuation, environment and frames, coverage and free-space links,
spacecraft and vehicle geometry, and public standalone analysis kernels.
`rust/oel-game/src/` contains the Trainer's numerical, boundary, frame,
prediction and scoring owners. Existing Python bindings select these owners;
explicit Python backend selection retains reference execution.

The native kernels support the [documented public local workflows](v1-local-workflows.md),
including local campaigns. Hosted orchestration, customer inputs, private
qualification fixtures, and external licensed datasets stay outside the
public export. The precision-force crate exposes the same numeric
implementations through a source-level Rust library.

For the new planetary and external gravity routes, also run:

```bash
python -m pytest sim/tests/test_additional_gravity.py sim/tests/test_planetary_onp.py
```
