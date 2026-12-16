# DSN TRK-2-34 TNF ingestion

`sim.estimation.tnf.read_tnf` is a bounded, native reader for DSN TRK-2-34
Tracking and Navigation Files.  It walks every SFDU, checks the SFDU,
aggregation, primary, secondary, and tracking-data CHDO lengths, and keeps
the source identity on every decoded observation.  It is an ingestion and
receiver-quality surface; it is not an orbit estimator.

```python
from sim.estimation.tnf import read_tnf

document = read_tnf(
    "tracking.tnf",
    label_path="tracking.lbl",       # optional PDS3 or PDS4 label
    format_codes=[6, 16, 17],        # optional decoded products
    max_sfdus=200_000,                # optional ingestion bound
)
print(document.summary())
print(document.receiver_quality())
```

By default the reader decodes the supported OD-relevant formats `0`, `1`,
`6`, `16`, and `17`.  Pass `format_codes=[]` for structural-only ingestion,
or select a subset to limit retained observations while still walking and
counting every SFDU.  Other format codes are counted and preserved in the
summary but are not silently interpreted as one of the supported products.

The supported products are:

| Format | Native product | Decoded rows |
| --- | --- | --- |
| 0 | Uplink carrier phase | one row per SFDU |
| 1 | Downlink carrier phase | ten 0.1-second samples per SFDU |
| 6 | Doppler count | one row per SFDU |
| 16 | Carrier-frequency observable | `num_obs` rows per SFDU |
| 17 | Total-count phase observable | `num_obs` rows per SFDU |

`TNFObservation` retains the native value and units, source byte offset and
length, SFDU index and SHA-256, mission/format identifiers, station metadata,
block epoch, sample offset, pre-fit residual flags, Doppler pseudo-residual,
reference frequency, received signal level, carrier-lock and FTS flags, and
slipped cycles when the native format provides them.  The `valid` property
only reflects a native validity flag: format 6 uses `0 = valid`, while the
format 16/17 pre-fit indicator uses `1 = valid`.  A missing flag gives
`None`, never an implicit pass.

`TNFDocument.receiver_quality()` reports counts of those native flags and
slipped-cycle values.  The report is descriptive.  It does not remove
invalid records, repair phase slips, turn out-of-tolerance residuals into
weights, or claim that a record is suitable for OD.

The reader deliberately does not infer station coordinates, antenna phase
centres, time-scale or clock corrections, media corrections, transponder
ratios, or measurement covariance.  Those products belong to the tracking
measurement model and must be supplied explicitly before estimation.  Label
timestamps and the raw-file digest are provenance only.  Malformed lengths,
invalid time tags, unsupported secondary layouts, inconsistent observable
counts, truncated nested CHDOs, and exceeded `max_sfdus` bounds raise
`TRK234Error` rather than being skipped.

Focused regression tests use synthetic native SFDUs and cover all supported
formats, invalid pre-fit flags, slipped-cycle retention, structural-only
mode, malformed length/count rejection, and the ingestion bound:

```bash
PYTHONPATH=. .venv/bin/pytest -q sim/tests/test_tnf.py
```

Those tests establish parser behavior only.  A real mission data review must
also retain the input-file and label digests, the native count table, the
receiver-quality report, and an independent ODF or other tracking-product
comparison before making an OD-performance claim.

## Comparing one-second ODF counts with station diagnostics

The station's format-1 Doppler residual and reported noise apply to an
entire one-second block. For a quality review, retain only the first
phase sample of each block. Full decoding remains the default.

```python
from sim.estimation import TwoWayDopplerQualityIndex, read_tnf

def check_counts(tnf_path, native_counts, *, limit_hz):
    station = read_tnf(tnf_path, format_codes=[1], first_downlink_phase_only=True)
    index = TwoWayDopplerQualityIndex(station.records)
    return index.assess(native_counts, median_limit_hz=limit_hz)
```

Build the index once per station product. Supply one contiguous, valid,
homogeneous block of one-second type-12 ODF records per call. Preserve the
source file hashes alongside the returned source IDs and byte offsets.
The association requires the same spacecraft, station, predicted two-way
link and uplink band. It matches the ODF interval start to the TNF block
epoch exactly, with both tags on the same receiver time scale. Resolve any
mission-specific time tag delays first. Only use the index where the band
and station codes agree across products.

Missing or ambiguous matches, missing residuals, carrier lock status other
than 4 and a frequency and timing system validity flag other than 1 all
prevent acceptance. A partial match never supplies a block median. The
reported median is the median of absolute station Doppler residuals in Hz.
The maximum absolute residual and median reported noise are diagnostics.
Inspect individual counts too, since a short disturbance can leave the
median almost unchanged.

Set the limit on separate development passes. Store the unfiltered and
retained statistics and the exclusions by reason. The receiver prediction
may share tracking data with the ODF and may have been delivered later.
This is a retrospective consistency check. It cannot verify the spacecraft
transponder state, replace an uncertainty model or establish independent
navigation accuracy.

## Scanning large station files

Both readers process one SFDU at a time. `read_tnf` retains the full set of
decoded observations. Use `scan_tnf` to retain only selected quantities.

```python
from collections import Counter
from sim.estimation import scan_tnf

by_station = Counter()

def count_block(record):
    by_station[record.metadata.downlink_station_id] += 1

summary = scan_tnf(
    "tracking.tnf", count_block,
    format_codes=[1], first_downlink_phase_only=True,
)
```

The callback runs in file order. Its output is provisional until the scan
returns, since validation of a later record or label can fail. Exceptions
propagate to the caller. The return value matches `read_tnf(...).summary()`
for the same options, including the SHA-256 digest of the entire source.
The reader bounds its own record buffer, including for padded records.
Memory used by the callback depends on what it retains.
