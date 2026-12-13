# Mission-state continuity

OEL phase handoffs are content-bound records. A downstream study receives a
state only when the upstream producer, object, event, epoch, units and frame
match its declared contract. Required fields that are absent or incompatible
leave the downstream claim unresolved.

The public contract lives in `sim.execution.confidence_continuity`.

```python
from sim.execution.confidence_continuity import (
    compare_states,
    make_state_bundle,
    negotiate_state,
    state_field,
)

state = make_state_bundle(
    producer_id="deployment/run",
    producer_sha256="<review digest>",
    object_id="payload",
    event_id="separation",
    epoch_s=600.0,
    epoch_jd_utc=2460310.75,
    fields={
        "position": state_field([7000.0, 0.0, 0.0], units="km", frame="ECI"),
        "velocity": state_field([0.0, 7.5, 0.0], units="km/s", frame="ECI"),
        "battery_energy": state_field(84.0, units="Wh"),
    },
)
decision = negotiate_state(
    state,
    {"position": {"units": "km", "frame": "ECI", "required": True}},
)
```

The decision records `carry`, `unavailable`, `incompatible` or an explicit
`reset`. A reset always includes a reason. The contract does not invent unit
or frame conversions and does not claim that an estimator, controller or
resource owner continued when it was restarted.

For a supported state family, compare an uninterrupted run with an equivalent
split run using `compare_states`. The comparison reports a maximum absolute
difference and the declared tolerance for every field. It is a numerical
continuity check, not independent validation of the physical model.

The initial public phase workflow carries translational ECI position,
velocity, mass and UTC epoch through the completed-run interchange adapter.
Battery, thermal, storage, attitude and estimator memory require an owning
producer and consumer that expose compatible fields. Until then, the correct
result is an explicit reset or unavailable disposition.

## Verification expectations

- Compare split and uninterrupted execution at an ordinary sample, a mode
  change and an event boundary.
- Reconcile mass, energy, storage, elapsed time and event counts separately.
- Reject stale producer digests, wrong objects, changed capacity, mismatched
  thermal topology, incompatible estimator state and stale epochs.
- Keep deployment failure, recovery failure, missing contact and unavailable
  downstream metrics distinct.
- Preserve the phase handoff manifest with the source review digest and field
  decisions so another installation can inspect it without rerunning physics.

Mission continuity does not turn a phase handoff into an operational claim.
The supported scenario, model envelope, numerical controls and validation
evidence remain part of every downstream assessment.

## Tested compatibility

| Scope | What carries | Evidence and limits |
|---|---|---|
| Completed-run translation | ECI position, velocity, consumer mass and UTC epoch | [Delivery and coast](../examples/engineering_confidence/mission.md) verify simultaneous rows. Separation creates a payload. Stack resources stay with their owner. |
| Same resource owner | Energy, thermal nodes, storage and cumulative ledgers | [Resource tests](../sim/tests/test_confidence_resource_state.py) advance the owner across regular and changing modes and compare with uninterrupted history. Matching topology, units, capacity and identity are required. |
| Compatible software components | Navigation snapshots, supported estimator memory, controller clocks and measurement RNG state | [Software tests](../sim/tests/test_confidence_software_state.py) compare a restored sequence to a cold start. Each participating owner must expose compatible restoration. |
| Arbitrary controller, actuator or plugin memory | No generic restart guarantee | Declare incompatible or unavailable, or record a deliberate reset. A quaternion or a state vector alone cannot certify future history. |

Use the [resource adapter](../sim/execution/confidence_resource_state.py)
and [software adapter](../sim/execution/confidence_software_state.py) only
for their tested owners. The linked delivery example restarts software
explicitly. Passing a component test does not restore omitted state in a
completed-run handoff.
