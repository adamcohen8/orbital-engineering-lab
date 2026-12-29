//! Integrated stochastic forcing and fixed-interval estimation.
//! Matrices are row major. The caller owns the observation and arc policies.

use super::{add_in_place, ensure_len, ensure_square, matmul, symmetrize, transpose};

/// Integrate Q' = A Q + Q A^T + D and S' = A S + B from zero.
/// Scale the generator first, then double the interval using the semigroup
/// identities. This avoids forming exp(-A^T dt) for fast decaying states.
/// Each independent diffusion channel shares the same transition.
pub fn stochastic_integrals(
    n: usize,
    a: &[f64],
    diffusion: &[f64],
    forcing: &[f64],
    dt: f64,
) -> Result<Vec<f64>, String> {
    ensure_square(a, n, "generator")?;
    if n == 0
        || diffusion.is_empty()
        || diffusion.len() % a.len() != 0
        || forcing.len() % n != 0
        || !dt.is_finite()
        || dt < 0.0
    {
        return Err("invalid noise dimensions or interval".into());
    }
    ensure_len(diffusion, diffusion.len(), "diffusion")?;
    ensure_len(forcing, forcing.len(), "forcing")?;
    let mut h = dt;
    let mut depth = 0;
    let norm = a
        .chunks_exact(n)
        .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0., f64::max);
    if !norm.is_finite() {
        return Err("generator norm overflow".into());
    }
    while norm * h > 0.5 {
        depth += 1;
        h *= 0.5;
        if depth > 60 || h == 0. {
            return Err("noise interval outside representable range".into());
        }
    }
    let scaled: Vec<_> = a.iter().map(|v| v * h).collect();
    let at = transpose(&scaled, n, n);
    let mut phi = vec![0.; a.len()];
    for i in 0..n {
        phi[i * n + i] = 1.;
    }
    let mut term = phi.clone();
    // The scaled Lyapunov operator has norm <= 1 in the max-entry norm.
    // Terms beyond 20 have absolute weight below 1/21! for unit input.
    for k in 1..=20 {
        term = matmul(&scaled, n, n, &term, n);
        for x in &mut term {
            *x /= k as f64;
        }
        add_in_place(&mut phi, &term);
        if term.iter().all(|&x| x == 0.) {
            break;
        }
    }
    let mut result: Vec<f64> = diffusion.iter().chain(forcing).map(|v| v * h).collect();
    let (noise, sensitivity) = result.split_at_mut(diffusion.len());
    let cols = forcing.len() / n;
    for q in noise.chunks_exact_mut(a.len()) {
        term.clone_from_slice(q);
        for k in 2..=20 {
            let mut next = matmul(&scaled, n, n, &term, n);
            add_in_place(&mut next, &matmul(&term, n, n, &at, n));
            for x in &mut next {
                *x /= k as f64;
            }
            if next.iter().all(|&x| x == 0.) {
                break;
            }
            add_in_place(q, &next);
            term = next;
        }
        symmetrize(q, n);
    }
    if cols > 0 {
        term = sensitivity.to_vec();
        for k in 2..=20 {
            term = matmul(&scaled, n, n, &term, cols);
            for x in &mut term {
                *x /= k as f64;
            }
            add_in_place(sensitivity, &term);
            if term.iter().all(|&x| x == 0.) {
                break;
            }
        }
    }
    for _ in 0..depth {
        let pt = transpose(&phi, n, n);
        for q in noise.chunks_exact_mut(a.len()) {
            let increment = matmul(&matmul(&phi, n, n, q, n), n, n, &pt, n);
            add_in_place(q, &increment);
            symmetrize(q, n);
        }
        if cols > 0 {
            let increment = matmul(&phi, n, n, sensitivity, cols);
            add_in_place(sensitivity, &increment);
        }
        phi = matmul(&phi, n, n, &phi, n);
    }
    ensure_len(&result, result.len(), "integrated stochastic forcing")?;
    Ok(result)
}

// Solve X P = C by partial pivoting. Only an exact zero pivot delegates to
// the caller's singular-system policy, matching the reference solve contract.
#[cfg(any(test, feature = "python"))]
fn right_solve(c: &[f64], p: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = transpose(p, n, n);
    let mut b = transpose(c, n, n);
    for i in 0..n {
        let mut pivot = i;
        for j in i + 1..n {
            if a[j * n + i].abs() > a[pivot * n + i].abs() {
                pivot = j;
            }
        }
        if a[pivot * n + i] == 0. {
            return None;
        }
        for k in 0..n {
            a.swap(i * n + k, pivot * n + k);
            b.swap(i * n + k, pivot * n + k);
        }
        for j in i + 1..n {
            let factor = a[j * n + i] / a[i * n + i];
            for k in i + 1..n {
                a[j * n + k] -= factor * a[i * n + k];
            }
            for k in 0..n {
                b[j * n + k] -= factor * b[i * n + k];
            }
        }
    }
    for i in (0..n).rev() {
        for k in 0..n {
            for j in i + 1..n {
                b[i * n + k] -= a[i * n + j] * b[j * n + k];
            }
            b[i * n + k] /= a[i * n + i];
        }
    }
    Some(transpose(&b, n, n))
}

/// Apply one backward correction. The first n values in each row are
/// the state, followed by the row-major covariance.
#[cfg(any(test, feature = "python"))]
fn correct(filtered: &[f64], predicted: &[f64], next: &[f64], gain: &[f64], n: usize) -> Vec<f64> {
    let delta: Vec<_> = next.iter().zip(predicted).map(|(x, y)| x - y).collect();
    let mut result = filtered.to_vec();
    add_in_place(&mut result[..n], &matmul(gain, n, n, &delta[..n], 1));
    let left = matmul(gain, n, n, &delta[n..], n);
    add_in_place(
        &mut result[n..],
        &matmul(&left, n, n, &transpose(gain, n, n), n),
    );
    result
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
    fn estimation_stochastic_integrals_bytes(
        py: Python<'_>,
        n: usize,
        a: &[u8],
        diffusion: &[u8],
        forcing: &[u8],
        dt: f64,
    ) -> PyResult<Py<PyBytes>> {
        let a = decode_f64_bytes(a)?;
        let diffusion = decode_f64_bytes(diffusion)?;
        let forcing = decode_f64_bytes(forcing)?;
        let result = py
            .detach(|| stochastic_integrals(n, &a, &diffusion, &forcing, dt))
            .map_err(PyValueError::new_err)?;
        output_bytes(py, &result)
    }
    module.add_function(wrap_pyfunction!(
        estimation_stochastic_integrals_bytes,
        module
    )?)?;

    // One link per adjacent pair. Mode 0 stops propagation, 1 supplies
    // the STM, 2 supplies an explicit cross covariance (e.g. sigma points).
    #[pyfunction]
    #[pyo3(signature=(n, filtered, predicted, links, modes, lag, normalize, stabilize, singular, *, with_cross=false))]
    #[allow(clippy::too_many_arguments)]
    fn estimation_rts_bytes(
        py: Python<'_>,
        n: usize,
        filtered: &[u8],
        predicted: &[u8],
        links: &[u8],
        modes: &[u8],
        lag: usize,
        normalize: bool,
        stabilize: Py<PyAny>,
        singular: Py<PyAny>,
        with_cross: bool,
    ) -> PyResult<Py<PyBytes>> {
        let filtered = decode_f64_bytes(filtered)?;
        let predicted = decode_f64_bytes(predicted)?;
        let links = decode_f64_bytes(links)?;
        let bad = || PyValueError::new_err("invalid RTS dimensions or link modes");
        let size = n.checked_mul(n).ok_or_else(bad)?;
        let width = n.checked_add(size).ok_or_else(bad)?;
        if n == 0
            || filtered.is_empty()
            || filtered.len() % width != 0
            || filtered.len() / width - 1 != modes.len()
            || modes.iter().any(|&v| v > 2)
        {
            return Err(bad());
        }
        let count = filtered.len() / width;
        ensure_len(&filtered, filtered.len(), "filtered rows").map_err(PyValueError::new_err)?;
        ensure_len(&predicted, modes.len() * width, "predicted rows")
            .map_err(PyValueError::new_err)?;
        ensure_len(&links, modes.len() * size, "smoother links").map_err(PyValueError::new_err)?;
        // Cross-time blocks are defined here only for one continuous,
        // full-interval history. Lagged targets see different evidence.
        if with_cross && (lag < count - 1 || modes.contains(&0)) {
            return Err(PyValueError::new_err(
                "cross-time RTS requires an unbroken fixed interval",
            ));
        }
        if lag == 0 {
            return output_bytes(py, &filtered);
        }
        let mut gains = Vec::with_capacity(modes.len());
        for (i, &mode) in modes.iter().enumerate() {
            if mode == 0 {
                gains.push(Vec::new());
                continue;
            }
            let link = &links[i * size..(i + 1) * size];
            let p = &filtered[i * width + n..(i + 1) * width];
            let mut cross = if mode == 1 {
                matmul(p, n, n, &transpose(link, n, n), n)
            } else {
                link.to_vec()
            };
            let mut forecast = predicted[i * width + n..(i + 1) * width].to_vec();
            let mut scales = vec![1.; n];
            if normalize {
                for j in 0..n {
                    scales[j] = forecast[j * n + j].max(f64::MIN_POSITIVE).sqrt();
                }
                for j in 0..n {
                    for k in 0..n {
                        forecast[j * n + k] /= scales[j] * scales[k];
                        cross[j * n + k] /= scales[k];
                    }
                }
            }
            ensure_len(&forecast, size, "scaled prediction").map_err(PyValueError::new_err)?;
            ensure_len(&cross, size, "scaled cross covariance").map_err(PyValueError::new_err)?;
            let mut gain = match right_solve(&cross, &forecast, n) {
                Some(value) => value,
                None => {
                    let raw = singular.call1(
                        py,
                        (output_bytes(py, &cross)?, output_bytes(py, &forecast)?),
                    )?;
                    let bytes = raw.bind(py).cast::<PyBytes>()?;
                    decode_f64_bytes(bytes.as_bytes())?.into_owned()
                }
            };
            ensure_len(&gain, size, "smoother gain").map_err(PyValueError::new_err)?;
            if normalize {
                for row in gain.chunks_exact_mut(n) {
                    for (v, s) in row.iter_mut().zip(&scales) {
                        *v /= s;
                    }
                }
            }
            gains.push(gain);
        }
        // Reuse every gain for bounded windows. For fixed intervals visit
        // each edge once, always projecting before the next correction.
        let mut result = filtered.to_vec();
        let step = |i: usize, next: &[f64]| -> PyResult<Vec<f64>> {
            let r = i * width..(i + 1) * width;
            let mut row = correct(&filtered[r.clone()], &predicted[r], next, &gains[i], n);
            ensure_len(&row, width, "RTS correction").map_err(PyValueError::new_err)?;
            let raw = stabilize.call1(py, (output_bytes(py, &row[n..])?,))?;
            let bytes = raw.bind(py).cast::<PyBytes>()?;
            let p = decode_f64_bytes(bytes.as_bytes())?;
            ensure_len(&p, size, "stabilized covariance").map_err(PyValueError::new_err)?;
            row[n..].copy_from_slice(&p);
            Ok(row)
        };
        let mut segment_end = count - 1;
        for i in (0..count - 1).rev() {
            if modes[i] == 0 {
                segment_end = i;
                continue;
            }
            let end = segment_end.min(i.saturating_add(lag));
            let row = if end == segment_end {
                step(i, &result[(i + 1) * width..(i + 2) * width])?
            } else {
                let mut next = filtered[end * width..(end + 1) * width].to_vec();
                for k in (i..end).rev() {
                    next = step(k, &next)?;
                }
                next
            };
            result[i * width..(i + 1) * width].copy_from_slice(&row);
        }
        if with_cross {
            result.try_reserve_exact(links.len()).map_err(|_| bad())?;
            for (i, gain) in gains.iter().enumerate() {
                let next = &result[(i + 1) * width + n..(i + 2) * width];
                let cross = matmul(gain, n, n, next, n);
                ensure_len(&cross, size, "smoothed cross covariance")
                    .map_err(PyValueError::new_err)?;
                result.extend(cross);
            }
        }
        output_bytes(py, &result)
    }
    module.add("RTS_CROSS_TIME_VERSION", 1)?;
    module.add_function(wrap_pyfunction!(estimation_rts_bytes, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constant_acceleration_and_decaying_state() {
        let out =
            stochastic_integrals(2, &[0., 1., 0., 0.], &[0., 0., 0., 2.], &[0., 1.], 3.).unwrap();
        assert_eq!(out, [18., 9., 9., 6., 4.5, 3.]);
        let decay = stochastic_integrals(1, &[-2.], &[4.], &[1.], 500.).unwrap();
        assert!((decay[0] - 1.).abs() < 2e-15 && (decay[1] - 0.5).abs() < 2e-15);
        assert!(stochastic_integrals(0, &[], &[], &[], 1.).is_err());
        assert!(stochastic_integrals(1, &[0.], &[1.], &[], -1.).is_err());
        assert!(stochastic_integrals(1, &[0.], &[f64::NAN], &[], 1.).is_err());
    }

    #[test]
    fn rts_pivot_and_backward_correction() {
        assert_eq!(
            right_solve(&[1., 2., 3., 4.], &[0., 1., 1., 0.], 2).unwrap(),
            [2., 1., 4., 3.]
        );
        assert!(right_solve(&[1.], &[0.], 1).is_none());
        assert_eq!(
            correct(&[1., 2.], &[3., 4.], &[5., 2.], &[0.5], 1),
            [2., 1.5]
        );
    }
}
