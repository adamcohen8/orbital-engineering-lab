# Deep-space radio media

`sim.estimation.deep_space_media` provides explicit media and calibration
components for radiometric orbit determination. It is a measurement layer.
It does not propagate a spacecraft, rotate a station into an inertial frame,
or choose a correction from an observation without a caller-provided input.

## Models

The module exposes these named models.

* `saastamoinen_troposphere_delay` computes hydrostatic and wet zenith delay
  from pressure, temperature, humidity, latitude and station height. Chao
  1974 hydrostatic and wet mapping functions turn the zenith terms into a
  geometric slant delay. The supported radio elevation range starts at two
  degrees. Low-elevation records should be handled by a mission-approved
  mapping model.
* `ionosphere_delay_from_vertical_tec_m` maps vertical TEC through a 350 km
  spherical thin shell and applies the first-order group delay, `40.3 TEC/f²`.
  `ionosphere_group_delay_m` accepts already slant TEC and performs only the
  frequency conversion.
* `solar_plasma_delay_m` integrates the declared inverse-square solar-wind
  density model along a finite signal leg. The heliocentric endpoint vectors
  must be evaluated at that leg's solved transmit and receive epochs. A
  minimum impact parameter is required to keep the approximation outside its
  singular geometry.

These are explicit first-order models. A mission solution may replace them
with a calibrated weather, TEC, solar-plasma or plasma-propagation product.
The source and model choice belong in the study receipt.

## CSP calibration

`parse_csp` reads TRK-2-23 `ADJUST` commands and returns
`CSPCalibration` records. The parser retains the data type, `MODEL`, method,
UTC validity interval, DSN station or complex scope, spacecraft ID and fit
sigma. `select_csp` chooses the narrowest applicable interval. It does not
interpret the source value as metres or seconds.

`build_media_correction` performs the unit-bearing conversions. It accepts
either weather or CSP troposphere records, and either vertical TEC or a CSP
charged-particle record. Supplying both alternatives is rejected so a caller
cannot silently double-correct. CSP `CHPART` values are assumed to be the
source S-band path quantity and scale as `(2.295 GHz/frequency)²`. The
troposphere CSP `WET NUPART` and `DRY NUPART` values are mapped separately.

When an archive separates seasonal zenith delays from short-term
corrections, pass the TRIG or DTRIG records as
`seasonal_troposphere_csp` alongside `troposphere_csp`. Both tables must
cover the leg epoch with wet and dry terms. Check the returned sources.
Omit the seasonal table if the primary product already contains the total.
The DSN complex lookup includes DSS-24, 25 and 26 at Goldstone, DSS-34
at Canberra and DSS-54 at Madrid. See the [DSN Services Catalog](https://www.nasa.gov/wp-content/uploads/2023/09/dsn-services-catalog.pdf#page=61).
Complex selection supplies calibration scope only. Provide station-specific
positions, clocks and ramps, including adjacent files when an uplink
precedes the first receive epoch in a tracking file.

## Signal-path convention

Call `build_media_correction` once for each solved uplink or downlink leg.
`sum_media_legs` adds the leg delays without inserting a hidden two-way
factor. Hardware delay fields are converted with `hardware_delay_seconds` and
remain distinct from propagation delay. `MediaCorrection.total_delay_s` is
the group delay for code ranging. For carrier phase pass
`MediaCorrection.phase_delay_s` through a `LegDelayCorrection` callback.
The first-order ionospheric and solar plasma group delays become phase
advances. Troposphere and hardware retain their signs. Supply charged
particle inputs in the group-delay convention and avoid counting the same
hardware or propagation term in a static ledger and a callback. For a finite-difference
Doppler diagnostic, `media_doppler_rate_hz` uses the explicit sign
`-f d(delay)/dt`; use `carrier_phase=True` for a phase diagnostic. A coherent observable should evaluate both legs
at their own signal epochs before summing them.

The model does not provide a station coordinate, Earth orientation, clock
solution, antenna phase center, transponder turn-around, or receiver quality
decision. Those remain separate OEL inputs and must appear in the correction
ledger.

## Validation

The focused tests cover the Saastamoinen and Chao reference behavior,
thin-shell and frequency scaling, inverse-square plasma scaling, weather
interpolation and age rejection, CSP parsing and scope selection, double
correction rejection, path-leg summation and Doppler sign. They are model and
interface checks. They do not establish a flight-data accuracy claim.
