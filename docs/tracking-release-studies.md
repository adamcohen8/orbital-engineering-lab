# v1.6 tracking OD demonstration studies

`examples/tracking_od/release_six_studies.py` runs the six demonstration
studies used in the v1.6 orbit-determination release review. It is a smoke
driver for a clean local installation. Each underlying example keeps its own
physics and evidence contract.

Run from a source checkout with the environment active:

```sh
python examples/tracking_od/release_six_studies.py run outputs/v160-studies
python examples/tracking_od/release_six_studies.py verify outputs/v160-studies
```

An installed build can use the same driver with its example directory and
interpreter:

```sh
python examples/tracking_od/release_six_studies.py run outputs/v160-studies \
  --python /path/to/venv/bin/python \
  --example-root /path/to/venv/share/oel/examples/tracking_od
```

The output directory contains one directory per study, command and stderr
receipts, an `assessment.json` with semantic checks, and a top-level
`summary.json`. `verify` checks the retained command-output digests and each
assessment. Re-running requires an empty output directory so an old result
cannot be mistaken for a fresh run.

The six studies are:

| Study | Demonstrates | Evidence boundary |
| --- | --- | --- |
| `receiver_forecast` | GNSS batch/filter and smoothing path | Synthetic receiver and transmitter geometry. It does not qualify a flight receiver or long-horizon covariance. |
| `tracking_network` | Exhaustive station/pass selection, stress cases, outage redesign and fresh confirmation | Synthetic station geometry, noise, costs and requirements. |
| `imaging_handoff` | Filtered orbit handoff, outage, extra-pass recovery and future-data causality | Synthetic spacecraft, maneuver and imaging target. |
| `mars_orbit` | Mars-centered range, Doppler and angle estimation with a held-out site | Synthetic Earth endpoint and Mars stations. It does not close MRO flight-data qualification. |
| `cislunar_navigation` | Joint CR3BP recovery, EKF records, model mismatch and crosslink ambiguity | Synthetic observations and idealized rotating Earth-Moon dynamics. |
| `earth_mars_continuity` | Six phases, origin handoffs, checkpoint/revision replay and withheld scoring | Synthetic state observations and shared truth/estimator dynamics. It is a continuity control, not a full physical transfer qualification. |

The script reports `completed` when all examples and their internal checks
pass. The top-level qualification is deliberately labeled
`synthetic_and_replay_controls_only`, preserving the distinction between a
reproducible study and independent flight evidence.
