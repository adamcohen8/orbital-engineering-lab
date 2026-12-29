<!-- Source template: tools/export_public.py copies this file to the public export root as README.md. Root-relative links below are intentional. -->
# Orbital Engineering Lab

**An open-source computational laboratory for spacecraft engineering and mission analysis.**

Orbital Engineering Lab (OEL) connects orbital motion and attitude dynamics
with sensors, flight software, power, heat transfer and communications.
Follow a mission from a controller's first command to the last byte delivered
to a ground station.

Define an experiment in [Python](docs/python-api.md) or [YAML](docs/scenario-yaml.md).
Run the deterministic simulation locally, then inspect the time histories,
events and engineering margins behind the result. No service account is required.

[Quickstart](#install-and-run) · [Engineering examples](#what-can-you-investigate) · [Validation](#how-to-check-a-result) · [AI agents](#use-oel-with-ai-agents) · [Documentation](docs/index.md)

| [Relative motion](docs/quickstart.md) | [Radar imaging](examples/imaging/README.md) | [Thermal control](examples/coupled_engineering/README.md) |
| :---: | :---: | :---: |
| [![Chaser distance falls from about 3.00 to 2.46 km over 300 seconds](https://raw.githubusercontent.com/adamcohen8/orbital-engineering-lab/b81b69991d88b91d8c3ca9c4b01d6424638524cc/docs/assets/plots/quickstart-range.png)](docs/assets/plots/quickstart-range.png) | [![Modeled stripmap SAR resolution across a coastal grid beside the satellite ground track](https://raw.githubusercontent.com/adamcohen8/orbital-engineering-lab/b81b69991d88b91d8c3ca9c4b01d6424638524cc/docs/assets/plots/coastal-sar.png)](docs/assets/plots/coastal-sar.png) | [![Payload temperature reaches its 335 K limit five times as protection cycles the load](https://raw.githubusercontent.com/adamcohen8/orbital-engineering-lab/b81b69991d88b91d8c3ca9c4b01d6424638524cc/docs/assets/plots/payload-temperature.png)](docs/assets/plots/payload-temperature.png) |

## Will the image reach the ground?

A satellite has an observation window and a ground contact scheduled
for later. Is that enough to deliver an image?

The [Earth observation study](examples/coupled_engineering/earth_observation.py)
builds a schedule for two satellites, then tests **SAT-A's observation and
downlink** under four conditions. The activity windows stay fixed.

| Modeled condition | What happened to SAT-A's image? |
| --- | --- |
| Ample resources | The camera produced 92.7 MB and the downlink delivered all of it. |
| Limited power | Both activities were interrupted. The camera produced no data. |
| Camera temperature limit | Thermal protection suspended the camera. The downlink had nothing to send. |
| Earlier delivery deadline | The camera produced 92.7 MB. All of it remained onboard at the deadline. |

Three cases delivered zero bytes. Only one left an image in storage. You can
trace the difference to individual activities in the saved results.

<details>
<summary>Reproduce the four cases from a source checkout</summary>

From the repository root in an [activated source environment](#source-installation-for-contributors),
choose a new or empty output directory.

```bash
python examples/coupled_engineering/earth_observation.py --output-root outputs/earth-observation
```

Open `outputs/earth-observation/summary.json` and compare the four
`resource_assessments`. Check the bytes produced, delivered and left in
storage alongside each activity's `limiting_reason`. The table rounds to
decimal megabytes. This synthetic example tests resource use and delivery.
It does not assess image quality or reschedule missed activities.

[Study inputs, assumptions and evidence files](examples/coupled_engineering/README.md)

</details>

## Install And Run

These managed installation steps target **macOS arm64 with CPython 3.11**.
Start with [Render in the Loop in v1.9.0](docs/ril/README.md) to observe a live
simulation or connect a local application. For [Blender replays](docs/blender.md),
follow the source installation instructions and install Blender separately.
On Windows, Linux or Intel Mac, use the
[source installation](#source-installation-for-contributors).

On Apple silicon, install CPython 3.11 first. Inspect the installer before
running it. It verifies the signed release and does not edit or overwrite a workspace.

```bash
curl --proto '=https' --tlsv1.2 -fsSLo /tmp/oel-install.sh \
  https://github.com/adamcohen8/orbital-engineering-lab/releases/latest/download/install.sh
less /tmp/oel-install.sh
sh /tmp/oel-install.sh
```

Create a workspace and run five minutes of simulated flight with two maneuvering spacecraft.

```bash
oel update status --full
oel doctor
oel workspace init my-oel-workspace
oel --workspace my-oel-workspace sim --quickstart --validate-only
oel --workspace my-oel-workspace sim --quickstart
```

Open `my-oel-workspace/outputs/quickstart_5min/index.md`. In this example,
separation drops from about 3.00 km to 2.46 km. The run completes
after 300 simulated seconds. To test a rendezvous, try the
[10 km approach](docs/validation-ric-pd-10km.md) with explicit limits on
final range, relative speed and total delta-v.

[Installation](docs/installation.md) · [Workspaces](docs/workspaces.md) · [Updates and rollback](docs/updating.md) · [Offline setup](docs/offline-installation.md)

## What can you investigate?

OEL combines orbital and attitude dynamics with sensors, estimation, flight
software, actuators and spacecraft resources. You can also reuse a completed
trajectory to compare payloads or ground networks without propagating it again.

| Engineering question | Start here |
| --- | --- |
| How closely does a fitted orbit predict observations withheld from the fit? | [Orbit determination and forecast limits](docs/tracking-qualification.md) · [Run a tracking study](docs/tracking-operations.md) |
| How does pointing error affect a rendezvous burn? | [Closed-loop rendezvous](docs/validation-ric-pd-10km.md) · [Flight software authoring](docs/fsw-authoring.md) |
| Which coastal locations can a camera or radar resolve on this pass? | [Experimental electro-optical and synthetic aperture radar models](docs/imaging-coverage.md) · [Three-mode example](examples/imaging/README.md) |
| Which constellation and ground stations meet a coverage goal? | [Constellation design](docs/constellation-design.md) · [Coverage, links and relays](docs/coverage-link-scenario-analysis.md) |
| How much computing time does a payload lose to thermal protection? | [Orbital computing study](examples/coupled_engineering/README.md) · [Power and thermal networks](docs/models/spacecraft-resources.md) |
| Can a spacecraft recover its orbit after an atmospheric pass? | [Atmospheric steering](docs/models/atmospheric-steering.md) · [Trajectory heating](docs/physical-model-coupling.md) |
| How much propellant does a powered interplanetary trajectory consume? | [Planetary encounters](docs/planetary-encounters.md) · [State handoffs](docs/oel-handoff.md) |
| What changes when tracking packets arrive late? | [Ground segment](docs/models/ground-segment.md) · [Flight software observations](docs/flight-software-observations.md) |

Explore the [examples matrix](docs/examples-matrix.md), [plot gallery](docs/plot-gallery.md)
and [local workflows](docs/v1-local-workflows.md). The [product inventory](docs/product-inventory.md)
describes the maturity and limits of individual capabilities.

## How to check a result

A repeatable calculation can still miss a mission requirement. OEL keeps the
evidence for these questions separate.

| Question | Evidence to inspect |
| --- | --- |
| Does a spacecraft meet several limits together? | [Engineering confidence](docs/engineering-confidence.md) tracks failures and missing evidence, tests numerical stability and checks statistical claims. |
| Is the orbit uncertainty credible? | [Review covariance](docs/tracking-covariance-review.md) against independent forecasts. Deep-space flight prediction and covariance remain experimental. |
| Can another engineer repeat my tracking study? | Send the [resolved YAML and declared inputs](docs/executable-receipts.md) to regenerate and compare the review evidence. |
| Can I reproduce the calculation? | [Study execution and recomputation](docs/study-execution.md) compares saved inputs and results with a fresh run. |
| Did the design meet its limits? | [Engineering margins](docs/engineering-margins.md) show the measured value, threshold, units and status, including unavailable evidence. |
| Does the answer change with a smaller time step? | [Numerical convergence](docs/numerical-convergence.md) compares the same study at multiple resolutions. |
| How does the model compare with a reference? | [SGP4 reference cases](docs/ogp-reference-accuracy.md) compare Python and Rust results with published ephemerides. [Coverage and link checks](docs/validation-coverage-link-programmatic.md) describe the tested geometries. |

The OEL Numerical Propagator (ONP) integrates a configured force model.
The OEL General Propagator (OGP) supports SGP4 and deep-space SDP4.
Initializing ONP from a TLE and propagating that TLE with OGP are different
experiments. See [orbit dynamics](docs/models/orbit-dynamics.md) and
[performance benchmarks](docs/performance-benchmarks.md) for model choices
and native Rust acceleration.

OEL supports research, education, engineering prototyping and software-in-the-loop
testing. It is not flight-qualified or an operational decision system.
Review the [validation claims](docs/validation-claims.md) and
[known limitations](docs/known-limitations.md) for your application.

<details>
<summary>Inspect the quickstart and reproduce the gallery from source</summary>

Run the [source quickstart](#source-installation-for-contributors) first. It records 61 samples in
`outputs/quickstart_5min/review/run.sqlite`. Query the first and last ranges
and render the relative-motion plot.

```bash
python -m sim.review outputs/quickstart_5min --query "SELECT time_s, range_km FROM relative_state WHERE time_s IN (0, 300) ORDER BY time_s"
python -m sim.review plot outputs/quickstart_5min --recipe relative_range --title "Chaser distance from target" --style dark --dpi 110
```

Follow the [coastal example](examples/imaging/README.md) through the stripmap
derivation, then render the resolution map.

```bash
python -m sim.review imaging map outputs/examples/coastal_three_mode_products_readme/stripmap \
  --request-json '{"metric":"coarser_axis_m","time_selector":"whole_run"}' --plot outputs/coastal-sar.png
```

Run the [orbital computing example](examples/coupled_engineering/README.md)
and plot the payload's shutdown and restart cycles.

```bash
python run_simulation.py --config examples/coupled_engineering/orbital_computing.yaml --validate-only
python examples/coupled_engineering/orbital_computing.py --output-root outputs/compute
python -m sim.review plot outputs/compute/protected --recipe spacecraft_thermal_temperature_activity \
  --title "Payload and radiator temperature" --style dark --dpi 110
```

The review plot commands save figures in each run's `review/figures/` directory.
See [review queries](docs/agent-review-queries.md) and [custom plots](docs/agent-custom-plots.md).

</details>

## Use OEL with AI agents

> Inspect the saved Earth observation study. Which cases delivered zero bytes?
> For each one, cite the activity that limited delivery and tell me how much
> data remained onboard.

An agent can help define a study, validate its inputs and explain the result.
OEL advances the simulated state and records the evidence. Ask the agent to
cite a saved artifact or a reproducible query for each conclusion.

Start with [AGENTS.md](AGENTS.md) and the [agent workflow guide](docs/oel-agents.md).
The optional [Model Context Protocol (MCP) server](docs/oel-mcp.md) exposes
typed tools for supported local workflows. Discover the active capabilities
with `oel.describe_capabilities.v1` and use the
[engineering evidence guide](docs/engineering-confidence.md) to inspect a study.

## RPO Trainer

Practice rendezvous and proximity operations (RPO). Fly a radial approach,
watch how a burn changes the relative trajectory, then review your debrief.

[![RPO Trainer showing a radial approach in two relative-motion views](docs/assets/rpo-trainer/rpo-level-03-rbar-approach.png)](docs/rpo-trainer.md)

Run `oel trainer` with the managed game profile. See the
[trainer guide](docs/rpo-trainer.md) for controls, recordings and classroom use.
The [browser duel prototype](web/rpo-duel-prototype/README.md) is a separate game.

<details>
<summary>Launch the trainer from a source installation</summary>

Reuse the virtual environment and native wheels from the source steps below.
These examples use CPython 3.14.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --find-links dist/native -c constraints\py314.txt ".[game]"
.\.venv\Scripts\python.exe run_simulation.py --doctor
.\.venv\Scripts\python.exe run_game.py
```

**macOS or Linux**

```bash
.venv/bin/python -m pip install --only-binary=:all: --find-links dist/native -c constraints/py314.txt ".[game]"
.venv/bin/python run_simulation.py --doctor
.venv/bin/python run_game.py
```

</details>

## Source Installation For Contributors

OEL supports CPython 3.10–3.14. We recommend 3.14 for source installations.
Use the [installation guide](docs/installation.md) for other Python versions,
matching constraints and the Python 3.10 dependency limitations.
Install [Rust and Cargo 1.85 or newer](docs/native-source-build.md)
before building the two native packages.

<details>
<summary>Windows PowerShell</summary>

```powershell
git clone https://github.com/adamcohen8/orbital-engineering-lab.git
Set-Location orbital-engineering-lab
py --list
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "maturin>=1.10,<2"
.\.venv\Scripts\python.exe -m maturin build --release --locked --manifest-path rust/oel-orbit/Cargo.toml --interpreter .\.venv\Scripts\python.exe --out dist/native
.\.venv\Scripts\python.exe -m maturin build --release --locked --manifest-path rust/oel-game/Cargo.toml --interpreter .\.venv\Scripts\python.exe --out dist/native
.\.venv\Scripts\python.exe -m pip install --no-index --find-links dist/native -c constraints\py314.txt oel-rust-orbit oel-rust-game
.\.venv\Scripts\python.exe -m pip install -c constraints\py314.txt --find-links dist/native ".[dev]"
.\.venv\Scripts\Activate.ps1
```

</details>

<details>
<summary>macOS or Linux</summary>

```bash
git clone https://github.com/adamcohen8/orbital-engineering-lab.git
cd orbital-engineering-lab
python3.14 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install "maturin>=1.10,<2"
.venv/bin/python -m maturin build --release --locked --manifest-path rust/oel-orbit/Cargo.toml --interpreter .venv/bin/python --out dist/native
.venv/bin/python -m maturin build --release --locked --manifest-path rust/oel-game/Cargo.toml --interpreter .venv/bin/python --out dist/native
.venv/bin/python -m pip install --no-index --find-links dist/native -c constraints/py314.txt oel-rust-orbit oel-rust-game
.venv/bin/python -m pip install -c constraints/py314.txt --find-links dist/native ".[dev]"
source .venv/bin/activate
```

</details>

From the repository root with the environment activated, run the quickstart.

```bash
python run_simulation.py --doctor
python run_simulation.py --quickstart --validate-only
python run_simulation.py --quickstart
```

Open `outputs/quickstart_5min/index.md`. The [quickstart guide](docs/quickstart.md)
walks through the outputs. For the `cross-platform` profile and optional
dependencies, see [compatibility](docs/compatibility.md).

<details>
<summary>Windows installer reference for releases with a qualified Windows bundle</summary>

Use the Windows source instructions above unless the selected release
includes a Windows bundle. For a release that ships a Windows bundle,
inspect the PowerShell installer before running it.

```powershell
Invoke-WebRequest https://github.com/adamcohen8/orbital-engineering-lab/releases/latest/download/install.ps1 -OutFile $env:TEMP\oel-install.ps1
Get-Content $env:TEMP\oel-install.ps1
& $env:TEMP\oel-install.ps1
```

</details>

## Documentation and contributions

- [Documentation index](docs/index.md) · [Physics models](docs/physics-models.md) · [Python API](docs/python-api.md)
- [Data interchange](docs/data-io.md) · [Review store](docs/review-store.md) · [Study lifecycle](docs/study-lifecycle.md)
- [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Agent feedback](docs/agent-feedback-loop.md)

For non-security bugs, use the GitHub Bug Report template. Include the
version, platform, command, minimal reproducer and expected result. For a
model discrepancy, include the reference, units and tolerance. Remove
sensitive data before sharing.

## Trust, limits and security

Only execute trusted scenarios. YAML can reference Python modules that run
code when imported. Inspect unfamiliar files with `--safe-validate` first.
Review referenced modules, plugins and paths before ordinary validation or
execution. Follow the [security policy](SECURITY.md) for vulnerability reports.

Orbital Engineering Lab is an independent personal-capacity project. It is
not an official product, program or endorsement of the Department of Defense,
Department of the Air Force, United States Space Force or any other U.S.
Government organization. Users are responsible for their own validation,
security review, export-control review, mission qualification and compliance.

Keep nonpublic government information, government-provided code, controlled
scenarios, classified information and customer data out of public submissions.
See [data handling](docs/security/data-handling.md), [supply chain](docs/security/supply-chain.md)
and [incident response](docs/security/incident-response.md).

## Hosted availability

**Closed alpha: access is not publicly available.** Local OEL is free to run
without a Hosted account. The [Hosted OEL client](docs/hosted-oel-client.md)
and package validator do not grant access. Only invited operators with a
configured profile can request offers. Settlement is simulated.

## License

OEL source is distributed under the [Apache License 2.0](LICENSE.txt).
The bundled Harris–Priester table uses a
[BSD 3-Clause license](sim/dynamics/orbit/data/LICENSE-HPOP-Harris-Priester.txt).
