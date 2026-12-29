//! Midpoint atmospheric flux transfer. Receiver rows contain area (m²),
//! weight, absorptivity and the three components of the outward unit normal.
//! A zero normal denotes a lumped node without an incidence correction.

type Transfer = (Vec<f64>, f64, f64, f64, usize);

#[allow(clippy::too_many_arguments)]
pub fn transfer(
    flux: f64,
    dt: f64,
    previous_load: f64,
    absorption: f64,
    receivers: &[f64],
    wind_body: &[f64],
    sound_speed: f64,
    factors: &[f64],
    reference_area: Option<f64>,
    incidence_exponent: Option<f64>,
) -> Result<Transfer, String> {
    if ![flux, dt, previous_load, absorption, sound_speed]
        .iter()
        .all(|x| x.is_finite())
        || flux < 0.
        || dt <= 0.
        || previous_load < 0.
        || !(0.0..=1.0).contains(&absorption)
        || sound_speed <= 0.
        || receivers.is_empty()
        || receivers.len() % 6 != 0
        || wind_body.len() != 3
        || factors.len() != 4
        || !wind_body.iter().chain(receivers).all(|x| x.is_finite())
        || factors.iter().any(|x| !x.is_finite() || *x < 0.)
        || reference_area.is_some_and(|x| !x.is_finite() || x <= 0.)
        || incidence_exponent.is_some_and(|x| !x.is_finite() || x < 0.)
    {
        return Err("invalid atmospheric flux, interval or receiver inputs".into());
    }
    let speed = wind_body.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !speed.is_finite() {
        return Err("nonfinite relative speed".into());
    }
    let mach = speed / sound_speed.max(1e-6);
    let regime = if mach >= 5. {
        3
    } else if mach >= 1.2 {
        2
    } else if mach >= 0.8 {
        1
    } else {
        0
    };
    let mut areas = Vec::with_capacity(receivers.len() / 6);
    let mut base = 0.;
    for r in receivers.chunks_exact(6) {
        if r[0] <= 0. || r[1] < 0. || !(0.0..=1.0).contains(&r[2]) {
            return Err("invalid atmospheric receiver area, weight or absorption".into());
        }
        let area = r[0] * r[1];
        base += area;
        let incidence = match incidence_exponent {
            Some(exponent) if r[3..].iter().any(|v| *v != 0.) => {
                let mut cosine = 0.;
                let mut scale = 0.;
                if speed > 0. {
                    for (n, v) in r[3..].iter().zip(wind_body) {
                        let term = n * (v / speed);
                        cosine += term;
                        scale += term.abs();
                    }
                }
                // At grazing incidence, cancellation after normalization can
                // otherwise turn roundoff into full exposure at exponent zero.
                if cosine > 8. * f64::EPSILON * scale {
                    cosine.powf(exponent)
                } else {
                    0.
                }
            }
            _ => 1.,
        };
        areas.push(area * incidence * factors[regime] * r[2]);
    }
    let reference = reference_area.unwrap_or(base);
    let scale = if base > 0. { reference / base } else { 0. };
    for a in &mut areas {
        *a = flux * scale * (*a) * absorption;
    }
    let total = areas.iter().sum::<f64>();
    let incoming = flux * reference;
    let fraction = if incoming > 0. { total / incoming } else { 0. };
    let load = previous_load + dt * flux;
    if ![base, reference, incoming, total, fraction, load]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err("nonfinite atmospheric transfer".into());
    }
    Ok((areas, total, load, fraction, regime))
}

#[cfg(feature = "python")]
pub(super) fn register(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::prelude::*;
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn resource_atmospheric_transfer(
        flux: f64,
        dt: f64,
        previous_load: f64,
        absorption: f64,
        receivers: Vec<f64>,
        wind_body: Vec<f64>,
        sound_speed: f64,
        factors: Vec<f64>,
        reference_area: Option<f64>,
        incidence_exponent: Option<f64>,
    ) -> PyResult<Transfer> {
        transfer(
            flux,
            dt,
            previous_load,
            absorption,
            &receivers,
            &wind_body,
            sound_speed,
            &factors,
            reference_area,
            incidence_exponent,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }
    module.add_function(wrap_pyfunction!(resource_atmospheric_transfer, module)?)?;
    module.add("RESOURCE_HEAT_PORT_VERSION", 1)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::transfer;
    #[test]
    fn flux_distinguishes_incidence_area_and_areal_load() {
        let patches = [2., 1., 0.5, 1., 0., 0., 2., 1., 1., -1., 0., 0.];
        let received = transfer(
            20.,
            2.,
            5.,
            0.5,
            &patches,
            &[1500., 0., 0.],
            300.,
            &[1., 1., 1., 2.],
            Some(8.),
            Some(1.),
        )
        .unwrap();
        assert_eq!(received, (vec![40., 0.], 40., 45., 0.25, 3));
        assert!(transfer(
            -1.,
            2.,
            0.,
            1.,
            &patches,
            &[1., 0., 0.],
            1.,
            &[1.; 4],
            None,
            None
        )
        .is_err());
    }
}
