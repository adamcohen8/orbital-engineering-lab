# Mars Reconnaissance Orbiter OD boundary

The following interfaces support Mars OD studies.

* `sim.estimation.mro_odf.read_mro_odf` admits a PDS3-labelled, fixed-length
  NASA/JPL DSN Orbit Data File and decodes its native 36-byte orbit-data
  records.  Every decoded row keeps its one-based source record number,
  record digest, UTC epoch, observable type, station IDs, frequency fields,
  compression interval and validity flag.  `audit_mro_odf` checks the label
  pointers and counts, file structure, format ID, chronology, station
  declarations, finite values and label time bounds.
* `sim.estimation.mro_odf.read_trk218_ramps` decodes native TRK-2-18 linear
  frequency-ramp tables, retaining source record identity and the packed
  station ID. `integrate_trk218_ramp_phase` analytically integrates a selected
  ramp history and rejects gaps, overlaps and uncovered intervals. Give it a
  local `time_origin_s` near the pass epoch and provide query limits as local
  offsets when sub-nanosecond timing fields must survive conversion from
  seconds since 1950. The phase integrator does not tolerate even a two-
  nanosecond gap. These APIs preserve native calibration data. They do not
  select a transponder ratio, Doppler sign, station model, media correction or
  estimator weight.
* `sim.estimation.od_geometry.compensated_leg_delay_s` recomputes geometric
  delay at solved signal events with sub-microsecond ephemeris rounding
  offsets. Supply geometric states from the same inertial frame and keep
  decimal precision until the two count endpoints have been differenced.
* `sim.estimation.mro_odf.screen_two_way_doppler_block` flags validity
  failures, signed integer limits and count jumps in a contiguous two-way
  block. Split at gaps and configuration changes before calling it. Choose
  `max_step_hz` for the signal dynamics and count duration. Keep raw scores
  alongside any screened scores and record the chosen rule. A step flags
  both neighbors and cannot identify a receiver fault by itself.
* `examples/tracking_od/mro_synthetic_od.py` runs a reproducible Mars-centered
  Cartesian model-closure control.  It fits only the declared fit epochs and
  scores disjoint holdout epochs with the native Mars planetary force owner.

Run the public control from the repository root with:

```bash
source .venv/bin/activate
python examples/tracking_od/mro_synthetic_od.py
pytest -q sim/tests/test_mro_odf.py
```

The synthetic control verifies that the Mars propagator, Cartesian batch fit,
frame identity and frozen holdout split are wired together.  It is not a
radio-ranging result: truth and measurements use the same OEL Mars model.

## Real ODF admission

The reader can be used with an archive product and its label without copying
the source into the public repository:

```python
from sim.estimation.mro_odf import mro_study_status, read_mro_odf

document = read_mro_odf("MROMAGR2008_007_0404XMMMV1.ODF")
print(document.audit())
print(mro_study_status(document))
```

Structural admission does not authorize an OD fit.  The ODF does not itself
bind station coordinates and antenna reference points, EOP/time products,
transponder/ramp and count-convention calibration, media and delay
corrections, observation sigmas, maneuver history, an independent Mars prior,
or a frozen withheld pass.  `require_estimation_ready` therefore raises
`MROStudyBlocked` until those products are supplied and their correction
ledger is independently checked.  In particular, a native Doppler value is
not silently converted into the reduced-geometric `radio` profile used by
Earth examples.

The development archive used for the v1.6 admission exercise contains one
PDS product (`MRO-M-RSS-1-MAGR-V1.0`, MRO 2008 day 007).  The reader verifies
the label's 34,466 orbit rows and decodes the 7,051 three-way, 23,779
two-way and 3,636 one-way Doppler records.  Those counts are structural
evidence only; no real MRO fit or held-out-pass accuracy claim is made until
the external calibration and independent trajectory products are admitted.

## A second documented Mars orbiter

The same bounded reader can structurally pilot an Odyssey product.  The
[official Odyssey Radio Science archive](https://pds-geosciences.wustl.edu/missions/odyssey/radioscience.html)
describes its files as raw, partially processed, and ancillary/supporting
DSN radio-science data; it also warns that the archive did not have a formal
Radio Science team review.  Treat that provenance as a reason to keep the
pilot structural, not as an accuracy qualification.

Acquire one product at a time.  First inspect the volume's index label and
table, choose a product and its coverage, then fetch the matching label and
binary ODF.  Do not recursively mirror a volume or run an unattended bulk
download.  For example, the [2008 Odyssey volume page](https://pds-geosciences.wustl.edu/missions/odyssey/rsvolumes_2008.html)
links the `ODRS_0137` volume; this single-file pilot uses product
`8338338A.ODF`:

```bash
base=https://pds-geosciences.wustl.edu/ody/ody-m-rss-1-raw-v1/odrs_0137
curl -fL "$base/index/index.lbl" -o index.lbl
curl -fL "$base/index/index.tab" -o index.tab
curl -fL "$base/odf/8338338A.LBL" -o 8338338A.LBL
curl -fL "$base/odf/8338338A.ODF" -o 8338338A.ODF
shasum -a 256 8338338A.LBL 8338338A.ODF
```

Before decoding, compare the downloaded byte length with
`RECORD_BYTES * FILE_RECORDS` in the product label and retain both SHA-256
digests with the run receipt.  Then use the same reader shown above:

```python
document = read_mro_odf("8338338A.ODF", label_path="8338338A.LBL")
print(document.summary())
print(document.audit())
```

The admitted Odyssey pilot decoded 1,051 one-way Doppler records from the
2008-12-03 20:25:24--23:20:24 UTC arc.  Its label did not declare a DSN
station list, while the records identify receiver 25; the reader preserves
that mismatch and the status remains structural-only.  Odyssey therefore
provides a useful independent parser/provenance case, not a second fitted
Mars orbit.  It still needs station/antenna/EOP metadata, TRK calibration and
frequency/count conventions, media and delay corrections, uncertainty and
weighting provenance, maneuver history, an independent Mars prior, and a
frozen held-out pass before OD is admissible.

An optional `max_second_difference_hz` in `screen_two_way_doppler_block`
flags all three samples when the difference between successive frequency
steps exceeds the supplied magnitude. For equally spaced counts this removes
a linear sweep from the diagnostic. The units are Hz per count squared.
It does not identify which record is wrong. A real ramp transition or a
spacecraft maneuver can also trigger the flag. Select a limit for the
specific integration time and physical model before scoring, preserve the
original records, and report the unscreened result alongside any screened
comparison. By default this check is off.

For midpoint-tagged ODF Doppler types 11, 12 and 13, use
`start, stop = record.doppler_interval_utc()` to obtain the UTC receiver
tags at the ends of the count. A 60-second record spans 30 seconds on
either side of its tag. Check actual interval overlap across files and
insert a forecast gap after the last training count. Convert each boundary
to the selected clock convention before integrating phase. UTC intervals
containing leap seconds require a mission time service.

### Checking continuous two-way support

Use `sim.estimation.mro_odf.two_way_doppler_spans` on one document in
acquisition order to measure the uninterrupted duration of type-12 data.
The function groups interleaved stations separately. It splits on gaps,
invalid records and link configuration changes. It requires unique source
record IDs and rejects overlapping intervals within a receiver stream.
Each span identifies its source counts and its full receiver interval.

By default a new frequency reference starts a new span. Set
`split_reference=False` to measure time coverage across reference updates.
Continue to split at these updates for frequency differences. Run this
check on the native samples before averaging. An averaged count must fit
wholly within one qualifying span.

A span measures coverage of recorded counts. It cannot establish
transponder lock or calibrate an oscillator. Its final duration uses
subsequent metadata. Use completed spans only for retrospective quality
reports, and restrict inputs to data already received for an issue-time
decision. Choose any duration threshold using separate development arcs.
Report both the unchanged score and the retained score, including how
many observations and entire passes the threshold excluded.
