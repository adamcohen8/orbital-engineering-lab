# Many views of one simulation

Can one pilot hand off a maneuver while an instructor, a recorder and a slow spectator see different parts of the same flight? Can the cockpit keep an unavailable estimate separate from simulation truth? These examples use the same [RIL ownership rules](README.md) and require no graphics engine.

## Run the examples

Use the [source installation](../installation.md) from the repository root. Inspect unfamiliar files with `--safe-validate`, check their sources, and validate the trusted examples before running them.

```sh
python run_simulation.py --config examples/configs/public_docking_pilot.yaml --validate-only
python run_simulation.py --config examples/configs/public_ril_contact.yaml --validate-only
python -m examples.ril.multiview
python -m examples.ril.multiview --worker
python -m examples.ril.contact --browser instructor
python -m examples.ril.contact --browser pilot
```

The docking demonstration uses the [local observer transport](README.md#offer-an-existing-session). The first version embeds the owner and instructor, with attached spectator and recorder. The second supervises a separate simulation process. Both hand control to a new pilot after tick 40. Expect hard mate, three ordered events and 159 intermediate poses skipped by the spectator. The recorder reads every interval. The spectator only receives the chaser's pose and has no event grant.

The station demonstration opens one local, read-only browser display for about 90 seconds. Each command starts its own run. To attach two displays to the **same** owner, create two `Monitor` instances with separate grants as shown below. To generate self-contained recordings without starting a server, use fresh output paths.

```sh
python -m examples.ril.contact --record instructor --output outputs/instructor.html
python -m examples.ril.contact --record pilot --output outputs/pilot.html
```

The controller corrects a 50° initial attitude error. The instructor sees the simulated attitude, the onboard estimate, ground geometry, battery and the stack's pointing error. The cockpit sees only the published estimate and common timing. Scrub through seconds 20–29 to see the deliberate display-link outage. The last estimate is marked stale for two ticks, then cleared. The flight software continues to receive measurements and control the vehicle. The station drops below its 60° elevation mask at the sample at 54 s. This is a geometric visibility example with synthetic hardware and a separate display outage. It makes no radio link or sensor-failure claim.

## Issue a read grant

Choose extra sources when opening the trusted session. A reader can request a subset of the owner's grant. Neither a connection nor a role name alone authorizes data. A separate [pilot writer](pilot.md) controls an explicitly designated vehicle.

```python
from examples.ril.contact import CONTACT, SOURCES, advance, grant
from sim import ril
from sim.api import SimulationConfig

with ril.Runtime.open(SimulationConfig.from_yaml(CONTACT), seed=123, telemetry=SOURCES) as host:
    with host.local_client(grant("instructor")) as view, view.fork() as slow:
        view.subscribe(objects=["bus"], channels=["navigation", "pose"])
        slow.subscribe(objects=["bus"], channels=["access"], every=5)
        for tick in range(1, 91):
            advance(host, tick)
            attitude = view.poll()
            station = slow.poll()
            if station:
                print(attitude["tick"], station["objects"][0]["access"])
```

`Publisher(session, telemetry=...)` supports an existing trusted owner. Call `capture()` after every successful external step. A supervised `Worker` accepts the same source selection and a first grant at startup. Its private owner socket also supports `listen(view_grant)`, `stop_listening(invitation)`, `navigation_link(id, available)` and `transfer_pilot(grant)`. The original pose-only `Grant` and Blender wire format continue to work.

| Role | Maximum selectable view |
|---|---|
| pilot | Published navigation attitude only |
| spectator | Named poses and optional velocity |
| instructor, recorder | Explicit subset of all available channels including engineering evidence |

A grant has one role, a fixed list of object IDs, a fixed list of permitted channels and a minimum polling interval in simulation ticks. Give different views independent invitations. Revoking one listener leaves other listeners connected. A fork has an independent cursor under the same grant and shares the same endpoint. Use separate endpoints to isolate slow connections. Each listener handles a bounded request at a time. The owner allows up to 16 simultaneous observer endpoints and one separate pilot endpoint. There is no per-observer producer queue. A program consuming samples or recording them on the owner thread must bound its own work.

## Interpret the wire contract

The `oel.ril.view.v1` profile uses the RIL 1.0 local framing and hello exchange. Its separate `view` operation returns a complete baseline, a sample, a terminal update or no new sample. Every request rechecks the grant, identity and selection. Decimal strings carry ticks, cursors, revisions and onboard nanoseconds. The common fields describe session, generation, simulation seconds, owner tick, status and monotonic publication age at read time. Each object row includes its ID and only selected fields. A null value means unavailable.

- `every` is the minimum number of elapsed owner steps since the last sample. A poll between updates returns `None`. A new baseline, pending docking event or terminal change can arrive immediately. This is a sampling policy, not a security rate limit. Polling late returns the latest complete state and `skipped` counts omitted intermediate poses, including deliberate decimation.
- The catalog covers only configured, granted objects. Baselines include membership and channel availability. `revision` is the last change tick visible in this selection. `changes` contains the latest change per affected entry since the previous revision. An inactive object's fields clear. Treat inactivity as a cut. A new selection gets a new baseline. No new physical objects are created by the display.
- Process each event once by session, generation and event ID. Save `mark = reader.bookmark()` after processing a sample. `new_reader.resume(mark)` checks the session and generation and requests retained events under the new grant. On `cursor_expired`, record a gap and explicitly subscribe again without a cursor. On `stale_generation`, acquire a new grant and baseline. Resynchronization does not recover expired events.
- The history window defaults to 64 docking events, with a maximum of 256. A single message is limited to 262,144 bytes. Reduce the selection on `invalid_length`. The latest state and bounded event window are separate from OEL's scientific history. The recorder example detects missing samples. Applications needing a permanent trace must persist their own evidence.
- To transfer control, the trusted owner calls `host.transfer_pilot(new_grant)` between steps. It returns a receipt with the last completed tick, permitted controls and grant expiry. The prior lease, invitation and queued inputs are revoked. Claim the replacement from the existing flight owner or the worker's new `pilot_invitation`. Previous commands cannot be retried against the new lease. Preserve receipts externally for long sessions. The local flight owner retains the latest 256 handoffs.

## Source map

All optional channels use the current owner sample. Selection occurs before serialization. Missing channels are denied or reported unavailable. The attitude fixture exercises each engineering field below except docking and mechanism, which use the manual docking fixture.

| Channel | Source and interpretation |
|---|---|
| pose, velocity | Snapshot truth, ECI km and km/s, passive body-from-inertial quaternion in wxyz order. Truth access required. |
| navigation | Valid, non-ideal stack navigation telemetry in OEL/ECI/J2000. The current view exposes attitude only. `generated_onboard_ns` dates the publication. `held_s` measures simulation time since first seeing that publication. Neither establishes the age of every contributing measurement. |
| sensor | Latest delivered star tracker measurement among the last 256 flight inputs. Sensor-from-inertial quaternion, reported frame, validity, sample and delivery onboard ns. Distinct from the estimate. |
| mission | Attitude reference stack's operational mode and reported pointing error in radians at the indicated onboard publication. Other mission stacks require separate adapters. |
| resources, environment | Spacecraft resource snapshot, battery fraction and Wh, generation in W, sunlit fraction and irradiance in W/m². Fields appear when modeled. |
| access | OEL passive ground station evaluator at this sample, using the scenario's Earth frame context and explicit initial UTC Julian date. Up to 32 enabled sites. Visibility, elevation in degrees and slant range in km. |
| mechanism, docking | Docking observation and ordered events, both participants required. Pair phase, gap and lateral error in m, angular error in radians, approach speed in m/s and mechanism requests where available. |
| actuation | Realized interval acceleration in ECI km/s² and torque in body N m. Unavailable at baseline tick zero. No inference of individual device commands. |

## Local browser boundary

For a single-contact fixture with the same host as above, create these monitors inside its context and keep advancing the owner while they are open.

```python
from sim.ril.browser import Monitor
import webbrowser

with Monitor(host.local_client(grant("pilot"))) as cockpit, Monitor(host.local_client(grant("instructor"))) as teacher:
    webbrowser.open(cockpit.url)
    webbrowser.open(teacher.url)
    # Run the paced owner loop here. See examples/ril/contact.py.
```

The monitor binds only IPv4 loopback on an ephemeral port. Each instance serves one fixed, single-object projection and has no control route. The page removes its URL fragment and uses a bearer header for same-origin reads. Keep URLs private and close the monitor when finished. Use a separate process and avoid sharing instructor URLs with a restricted operator. Local code with access to the host or its browser can inspect its data. Recordings include all values authorized for that display. Handle them accordingly.
