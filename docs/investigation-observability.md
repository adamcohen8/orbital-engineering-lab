# Test a forecast design against an investigation

Use `forecast_observability(root, pin, design)` from
`sim.orbint.investigation_observability` to run a [local rank analysis](physical-observability.md)
against the complete visible schedule of a [portable investigation](portable-investigations.md).
The function verifies the pinned revision and recomputes the predictions
and joint covariance. It only reads the investigation.

Supply a physical design with a nonempty `model` identity. Its `row_ids`
must be the ordered pairs of measurement ID and component under
`read_product(root, pin, "uncertainty")["result"]["metadata"]["order"]`.
Add `row_units` matching the corresponding `units` array. Supply derivatives
in those units per native parameter unit. The adapter takes the covariance
and source identity from the revision. It rejects partial, reordered,
masked and below-horizon schedules.

Save the returned receipt separately and retain its original digest.
Use `verify_forecast_observability(root, pin, receipt, expected_sha256=digest)`
after relocation. The digest covers the design, assumptions, row mask,
revision, covariance and result. Replay verifies reproducibility. The
caller remains responsible for validating the derivatives and any claimed
independence of constraints. A forecast design alone establishes no measured
property.
