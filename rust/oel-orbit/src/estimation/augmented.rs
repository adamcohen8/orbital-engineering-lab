//! Fixed-slot augmented OD dynamics. Time, event masks and force callbacks
//! come from the host. This owner advances the frozen parameter law, builds
//! centered sensitivities, and transports each independent covariance channel.

use super::{add_in_place, ensure_len, ensure_square, matmul, transpose};

// Active slot, mean, decay rate (s^-1), driving density, optional integral slot.
pub type Slot = (usize, f64, f64, f64, Option<usize>);

pub fn check_slots(n: usize, slots: &[Slot]) -> Result<(), String> {
    let mut last = 5;
    for &(i, mean, rate, density, target) in slots {
        if i <= last
            || i >= n
            || !mean.is_finite()
            || !rate.is_finite()
            || rate < 0.
            || !density.is_finite()
            || density < 0.
            || target.is_some_and(|j| j < 6 || j >= n || j == i)
        {
            return Err("invalid active parameter slots".into());
        }
        last = i;
    }
    Ok(())
}

pub fn check_steps(steps: &[f64]) -> Result<(), String> {
    if steps.len() < 6 || steps.iter().any(|h| !h.is_finite() || *h <= 0.) {
        return Err("expected positive finite augmented steps".into());
    }
    Ok(())
}

/// Each trial contains the midpoint and endpoint. Both retain the initial
/// Cartesian components until the caller advances its actual force plan.
pub fn trials(state: &[f64], steps: &[f64], dt: f64, slots: &[Slot]) -> Result<Vec<f64>, String> {
    let n = state.len();
    if n < 6 || !dt.is_finite() {
        return Err("invalid augmented state or interval".into());
    }
    ensure_len(state, n, "state")?;
    check_slots(n, slots)?;
    if !steps.is_empty() {
        check_steps(steps)?;
        ensure_len(steps, n, "steps")?;
    }
    let count = 1 + 2 * steps.len();
    let mut out = vec![
        0.;
        count
            .checked_mul(2 * n)
            .ok_or("augmented trials overflow")?
    ];
    for (k, chunk) in out.chunks_exact_mut(2 * n).enumerate() {
        let (mid, end) = chunk.split_at_mut(n);
        mid.copy_from_slice(state);
        if k > 0 {
            let axis = (k - 1) / 2;
            mid[axis] += if k % 2 == 1 {
                steps[axis]
            } else {
                -steps[axis]
            };
        }
        end.copy_from_slice(mid);
        for &(i, mean, rate, _, _) in slots {
            let d = mid[i] - mean;
            mid[i] = mean + d * (-rate * dt / 2.).exp();
            end[i] = mean + d * (-rate * dt).exp();
        }
        for &(i, mean, rate, _, target) in slots {
            if let Some(j) = target {
                let initial = state[i]
                    + if k == 2 * i + 1 {
                        steps[i]
                    } else if k == 2 * i + 2 {
                        -steps[i]
                    } else {
                        0.
                    };
                let integral = if rate == 0. {
                    dt
                } else {
                    -(-rate * dt).exp_m1() / rate
                };
                end[j] += mean * dt + (initial - mean) * integral;
            }
        }
    }
    ensure_len(&out, out.len(), "augmented trial")?;
    Ok(out)
}

pub fn central(steps: &[f64], samples: &[f64], width: usize) -> Result<Vec<f64>, String> {
    check_steps(steps)?;
    if width == 0 {
        return Err("empty central outputs".into());
    }
    let n = steps.len();
    let stride = width.checked_mul(2).ok_or("central width overflow")?;
    ensure_len(
        samples,
        n.checked_mul(stride).ok_or("central size overflow")?,
        "paired samples",
    )?;
    let mut jac = vec![0.; width * n];
    for (axis, pair) in samples.chunks_exact(stride).enumerate() {
        for j in 0..width {
            jac[j * n + axis] = (pair[j] - pair[width + j]) / (2. * steps[axis]);
        }
    }
    ensure_len(&jac, jac.len(), "central sensitivities")?;
    Ok(jac)
}

pub fn generator(
    steps: &[f64],
    accelerations: &[f64],
    densities: [f64; 3],
    slots: &[Slot],
) -> Result<Vec<f64>, String> {
    let n = steps.len();
    check_slots(n, slots)?;
    let partials = central(steps, accelerations, 3)?;
    let size = n
        .checked_mul(n)
        .and_then(|v| v.checked_mul(2))
        .ok_or("generator size overflow")?;
    let mut out = vec![0.; size];
    let (a, q) = out.split_at_mut(n * n);
    for (i, d) in densities.into_iter().enumerate() {
        if !d.is_finite() || d < 0. {
            return Err("invalid acceleration spectral density".into());
        }
        a[i * n + 3 + i] = 1.;
        q[(i + 3) * n + i + 3] = d;
    }
    a[3 * n..6 * n].copy_from_slice(&partials);
    for &(i, _, rate, density, target) in slots {
        a[i * n + i] = -rate;
        q[i * n + i] = density;
        if let Some(j) = target {
            a[j * n + i] = 1.;
        }
    }
    Ok(out)
}

pub fn accumulate(
    n: usize,
    phi: &[f64],
    previous: &[f64],
    local: &[f64],
) -> Result<Vec<f64>, String> {
    ensure_square(phi, n, "transition")?;
    if n < 6 {
        return Err("expected six or more states".into());
    }
    let size = phi.len();
    // [cumulative transition, optional n x 3 RTN response, one or three covariances]
    let rtn = previous.len() != 2 * size;
    let cols = if rtn { 3 } else { 0 };
    let offset = n * cols;
    if rtn && n != 6 {
        return Err("RTN response requires six states".into());
    }
    ensure_len(
        previous,
        if rtn { 4 * size + offset } else { 2 * size },
        "previous interval",
    )?;
    ensure_len(local, previous.len() - size, "local interval")?;
    let mut out = matmul(phi, n, n, &previous[..size], n);
    if rtn {
        let mut s = matmul(phi, n, n, &previous[size..size + offset], cols);
        add_in_place(&mut s, &local[..offset]);
        out.extend(s);
    }
    let pt = transpose(phi, n, n);
    for (p, q) in previous[size + offset..]
        .chunks_exact(size)
        .zip(local[offset..].chunks_exact(size))
    {
        let mut next = matmul(&matmul(phi, n, n, p, n), n, n, &pt, n);
        add_in_place(&mut next, q);
        out.extend(next);
    }
    ensure_len(&out, previous.len(), "augmented transport")?;
    Ok(out)
}

#[cfg(feature = "python")]
pub(super) fn register(
    module: &pyo3::prelude::Bound<'_, pyo3::types::PyModule>,
) -> pyo3::PyResult<()> {
    use crate::numeric_bytes::{decode_f64_bytes, output_bytes};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    #[pyfunction]
    fn augmented_trials_bytes(
        py: Python<'_>,
        state: &[u8],
        steps: &[u8],
        dt: f64,
        slots: Vec<Slot>,
    ) -> PyResult<Py<PyBytes>> {
        let state = decode_f64_bytes(state)?;
        let steps = decode_f64_bytes(steps)?;
        let values = py
            .detach(|| trials(&state, &steps, dt, &slots))
            .map_err(PyValueError::new_err)?;
        output_bytes(py, &values)
    }
    #[pyfunction]
    fn augmented_transition_bytes(
        py: Python<'_>,
        steps: &[u8],
        samples: &[u8],
    ) -> PyResult<Py<PyBytes>> {
        let samples = decode_f64_bytes(samples)?;
        let steps = decode_f64_bytes(steps)?;
        let values = py
            .detach(|| central(&steps, &samples, steps.len()))
            .map_err(PyValueError::new_err)?;
        output_bytes(py, &values)
    }
    #[pyfunction]
    fn augmented_generator_bytes(
        py: Python<'_>,
        steps: &[u8],
        samples: &[u8],
        densities: [f64; 3],
        slots: Vec<Slot>,
    ) -> PyResult<Py<PyBytes>> {
        let samples = decode_f64_bytes(samples)?;
        let steps = decode_f64_bytes(steps)?;
        let values = py
            .detach(|| generator(&steps, &samples, densities, &slots))
            .map_err(PyValueError::new_err)?;
        output_bytes(py, &values)
    }
    #[pyfunction]
    fn augmented_accumulate_bytes(
        py: Python<'_>,
        n: usize,
        phi: &[u8],
        previous: &[u8],
        local: &[u8],
    ) -> PyResult<Py<PyBytes>> {
        let phi = decode_f64_bytes(phi)?;
        let previous = decode_f64_bytes(previous)?;
        let local = decode_f64_bytes(local)?;
        let values = py
            .detach(|| accumulate(n, &phi, &previous, &local))
            .map_err(PyValueError::new_err)?;
        output_bytes(py, &values)
    }
    module.add_function(wrap_pyfunction!(augmented_trials_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(augmented_transition_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(augmented_generator_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(augmented_accumulate_bytes, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clock_and_partial_order() {
        let state = [1., 2., 3., 4., 5., 6., 7., 8.];
        let slots = [(7, 0., 0., 1., Some(6))];
        let rows = trials(&state, &[0.25; 8], 3., &slots).unwrap();
        assert_eq!(rows[14], 31.);
        let endpoints: Vec<_> = rows[16..]
            .chunks_exact(16)
            .flat_map(|r| r[8..].iter().copied())
            .collect();
        let jac = central(&[0.25; 8], &endpoints, 8).unwrap();
        assert_eq!(jac[6 * 8 + 7], 3.);
        assert_eq!(jac[7 * 8 + 7], 1.);
        let a = generator(&[1.; 8], &[0.; 48], [1.; 3], &slots).unwrap();
        assert_eq!(a[6 * 8 + 7], 1.);
        assert_eq!(a[127], 1.);
        assert!(trials(&state, &[], 0., &[(7, 0., 1., 0., Some(8))]).is_err());
        assert!(accumulate(6, &[0.; 36], &[1.; 72], &[]).is_err());
        assert!(central(&[], &[], 0).is_err());
    }
}
