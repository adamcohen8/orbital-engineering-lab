# NAV018 Small Forces Files

OEL can inspect the text Small Forces File format used by JPL's NAV018
interface and turn an explicitly resolved file into the event protocol used
by augmented orbit determination. The implementation lives in
`sim.estimation.small_forces`.

```python
from sim.estimation.small_forces import (
    SmallForcesSchedule,
    attach_small_forces_schedule,
    read_nav018_sff,
)

product = read_nav018_sff("mro.sff", expected_spacecraft_id=74)
schedule = SmallForcesSchedule.from_file(
    product,
    epoch_to_seconds=my_et_to_elapsed_seconds,
    overlap_policy="reject",
)
attach_small_forces_schedule(augmented_dynamics, schedule)
```

The reader preserves the header, primary values, additional columns, source
line numbers and SHA-256 digest. It accepts NAV018 velocity records with
`RECTYPE=P` for a predicted ECI velocity change and `RECTYPE=R` for a
reconstructed delta-v over an interval. Predicted values are converted from
m/s to km/s when the schedule is built and applied as OEL jumps at `STOPTIM`.
This matches the ODP event convention even when a predicted record carries a
short source accumulation window. Reconstructed values are converted to
constant acceleration contributions over their declared intervals.

NAV018 start and stop fields are ephemeris-time strings. They are deliberately
not interpreted as UTC by the reader. The caller must provide a converter that
uses the mission's verified ET epoch and time scale. A missing converter,
non-finite epoch, inconsistent duration or unsupported `A`/`X` acceleration
record stops schedule construction.

Reconstructed intervals can overlap in an SFF. The format describes their
accumulated delta-v but does not provide a universal overlap interpretation.
OEL therefore rejects overlaps by default. A caller may select
`overlap_policy="sum"` only when mission documentation establishes that the
vectors are additive. The selected policy and overlapping source-record pairs
are included in the schedule identity, together with a canonical event digest
so a receipt stays compact even for a large flight file. No latest-record or
shortest-window heuristic is applied.

The schedule implements `acceleration(state, time_s)` and
`jump(state, epoch, direction)`, matching the OEL augmented-ONP event
protocol. `attach_small_forces_schedule` refuses to replace an existing
maneuver schedule and refreshes integration boundaries. This adapter does not
estimate missing force history, infer a different event epoch, add covariance,
or validate a spacecraft's telemetry reduction.

The reference NAV018 specification is the [JPL/PDS Small Forces File
SIS](https://pds-geosciences.wustl.edu/mro/mro-m-rss-1-magr-v1/mrors_0xxx/document/nav018-sff_jpl_ver2_2.htm).

## Reproduction

```bash
.venv/bin/pytest -q sim/tests/test_small_forces.py
```

For an actual spacecraft file, retain the source digest and the epoch
conversion receipt with the study. A real SFF should be replayed with a
mission-approved overlap policy and compared against an independent trajectory
before using it in a flight-data fit.

### Admission at forecast time

For an issued forecast use `SmallForcesSchedule.for_forecast` in place of
`from_file`. Pass the same ET converter, a `utc_to_seconds` converter for
production and generation tags, and the actual `available_s` and `issue_s`
on the same elapsed-time axis. Supply the archive edition actually in hand
when the prediction was made. File production is a lower bound on delivery.
The forecast path rejects late files and records, including a reconstruction
whose interval ends after the record was generated. A planned future impulse
is admissible when the plan was already available. The method rejects the
entire inconsistent product and includes admission times in the receipt.
For retrospective studies, `from_file` continues to allow later histories.
