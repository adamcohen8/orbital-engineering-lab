# Preserve and replay a ground forecast

An investigation records what an analyst could use at a particular time.
Each revision contains its brief, assessment, a receipt and only the products
that changed. Keep the returned branch, revision and receipt SHA-256 together.
A digest pins content. Trust in its origin comes from whoever supplied the pin.

## Issue and relocate

With OEL installed, run from a source distribution. Choose two new directories.
The example fits the first eight epochs of the synthetic public pass through
420 s. It requests azimuth, elevation and range every minute from 480 to 720 s.
All five predicted elevations are negative. This synthetic check tests
geometry only. A real ground station would have no line of sight.
The prediction mask denotes a requested calculation. Inspect
`above_geometric_horizon` separately. It is null when elevation was not
requested or computed. All 15 future scalars are predictions. Only the 24 earlier scalars enter the
history. The example treats the synthetic Earth inertial axes as EME2000
and uses the simple GMST rotation. This assumption is specific to this fixture.

```sh
python examples/tracking_od/portable_investigation.py original
python -m sim.orbint investigation-inspect original
# Set PIN to the sha256 printed at issue.
python -m sim.orbint investigation-read original history --signal RANGE --limit 2 --revision 0 --sha256 "$PIN"
python -m sim.orbint investigation-export original relocated --revision 0 --sha256 "$PIN"
python -m sim.orbint investigation-replay relocated --revision 0 --sha256 "$PIN"
```

Inspection verifies bytes, product identities, citations and ancestry without
calling a solver. Unpinned inspection discovers the current head. Replay
recomputes measurement predictions and joint covariance from the retained
forecast trajectory. It cannot refit the orbit or validate its accuracy.
The estimator, input preparation and later scoring are separate operations.
Export includes all ancestors of the selected revision. Sibling branches,
later revisions and unregistered files are excluded. Never put sensitive
material into analyst prose, IDs, schedules or trajectories. Treat analyst
input as trusted. A projected record is unsuitable for sharing with someone
who lacks access to any ancestor.

## Use the engineering interfaces directly

`sim.estimation.forecast_tools.predict(request)` accepts `epoch_utc`,
`issue_cutoff_s`, an Earth-centered `trajectory` with `object_id`, `frame`
(EME2000 or GCRF), `times_s` and six-component `states` in km and km/s,
a list of `requests` and optional `include_jacobian`. Each request declares
a measurement ID, elapsed SI seconds, schedule availability, station identity,
geodetic coordinates, ordered components, units and covariance. See the
[pass example](../examples/tracking_od/portable_pass.py) for exact JSON.
Never supply observed values or use their availability as schedule availability.

`propagate(prediction, {"common_station_sigma": sigmas})` takes the prediction
packet and one standard deviation per native component. The returned joint
matrix follows `metadata.order`. It includes independent measurement noise
and a constant station bias per component, conditional on the supplied
trajectory. It supports one station, one ordered component set and up to
512 distinct predicted epochs. Masked rows remain in the prediction receipt.
An assumed noise model gives no empirical coverage guarantee.

The JSON CLI accepts the same objects. For propagation wrap the two arguments
as `{"prediction": ..., "request": ...}`. Calibration and verification take the
keyword arguments of the corresponding Python functions.

```sh
python -m sim.estimation.forecast_tools predict schedule.json
python -m sim.estimation.forecast_tools propagate station.json
python -m sim.estimation.forecast_tools calibrate training.json
python -m sim.estimation.forecast_tools verify independent.json
```

See [tracking predictions](measurement-prediction.md), [signal profiles](measurement-signals.md),
[joint uncertainty](uncertainty-propagation.md) and [independent verification](uncertainty-verification.md).
The portable forecast currently admits the reduced ground profile only.

## Update or challenge a decision

Start with the [example request](../examples/tracking_od/portable_investigation.py)
or use `investigation-save ROOT request.json`. Supply an as-of
[reconstruction](orbital-history.md) and its expected digest. Only
visible sources and history fields are admitted. The optional analysis
requires a design and the same object, epoch and cutoff. The schedule must
be known by issue and lie within the future horizon. Keep forecast inputs
independent of subsequent measurements.

```python
from sim.orbint.investigation import (
    compare_investigations, inspect_investigation, read_product, save_investigation,
)

review = inspect_investigation("original", revision=0, expected_sha256=pin["sha256"])
claim = review["claims"][0]
rows = read_product("original", pin, "history", signal="RANGE", offset=0, limit=2)
revised = dict(review["brief"], author="Reviewer", decision="Request new calibration")
child = save_investigation("original", revised, parent=pin, branch="review",
    annotations={"calibration": {"id": "new", "available_s": 410, "scope": "Changed station uncertainty"}})
changes = compare_investigations("original", pin, child)["changes"]
```

Use a parent pin and omit the branch to append to the same branch.
A replacement calibration invalidates dependent uncertainty, forecasts
and their claims. Updating the history invalidates its dependent products.
Reissue explicitly to replace stale products. Existing revisions remain
readable. A failed or abandoned trial is evidence and remains in its revision.
Claims cite product-relative JSON pointers for evidence and counterevidence.
The assessment lists unfinished work and the next test. Use the receipt's
product inventory to distinguish unavailable, withheld, inapplicable and
stale entries. Search, trial and visualization annotations are review
references. They cannot launch a search, run code or render a plot.

Use a local filesystem with atomic sibling directory renames. Limits are
512 ancestors and 256 MiB per file. Interrupted staging directories are
ignored. Retry against the last published pin after inspection. A stale
append or duplicate completion is rejected. The receipt is an integrity
check and provides no protection against replacing an unpinned history.
