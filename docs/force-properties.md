# Effective force properties

`examples/tracking_od/force_properties.py` supplies open E requests for a
small Earth-orbit engineering study. The request contains Cartesian states,
one identifier per epoch, a diagonal native covariance, a fit cutoff, a
declared `PropertyArc` model, bounds, and profile settings. The synthetic
generator keeps the values used to create the observations outside the
request.

```python
from examples.tracking_od.force_properties import generate
from sim.orbint.force_properties import infer_forces, verify_forces

request = generate("nominal", seed=417)
receipt = infer_forces(request)
data = receipt["data"]
print(data["properties"]["drag_m2_kg"])
verify_forces(request, receipt, expected_sha256=receipt["sha256"])
```

The returned estimates are effective area-to-mass coefficients conditional on
the named dynamics context. The `fixed-force` model uses the OEL drag and solar
pressure owners through `sim.estimation.property_dynamics.PropertyArc`.
`measurement_order`, `uncertainty`, and each model's observability receipt bind
the fit to the same U2 rows and U3 design. `component_claims` remains withheld
until independent mass, density, geometry, or coefficient evidence is bound.

Seven fixtures exercise a long nominal arc, a short arc, a cylindrical eclipse,
uncertain density, competing attitude and density explanations, an independently
supplied attitude-area context, and a tight prior. The uncertain-density fixture
fits two density normalizations against exactly the same rows. The attitude
fixture compares three contexts: a projected-area profile generated from
`RectangularPrismGeometry.projected_area_m2`, a time-varying-density equivalent
with fixed area, and fixed density and area. It withholds a combined property
when more than one context remains adequate. The `attitude_supplied` fixture
uses the same observations with only the independently supplied projected-area
context, so both effective coefficients can be recovered conditionally. The
prior is a sensitivity control. It may change a posterior fit while the data-only
observability result remains unchanged.

An estimate has status `conditional` only when the local U3 rank, bounded
profile, derivative check, fit adequacy, and integration check pass. A
`withheld` estimate carries reasons such as `rank_deficient`, `weak_geometry`,
`regime_boundary_limited`, or `parameter_bound`. A bound or tight prior cannot
turn an unsupported property into a measurement-derived result. The reserved
arc is scored separately and does not select the model or tune its parameters.

The effective coefficients should not be read as separate area, mass, density,
drag-coefficient, or reflectivity estimates. Those components can trade while
the same Cartesian observations remain unchanged. Use an independently bound
U3 constraint before releasing a component claim. The eclipse and short-arc
fixtures are expected to withhold solar-pressure properties.
