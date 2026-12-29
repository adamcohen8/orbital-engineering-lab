//! Batched dual-frequency GNSS combinations.
//!
//! Product interpolation and receiver policy stay in Python. This module owns
//! the small, repeated ionosphere-free measurement and covariance transform.

fn finite(values: &[f64], name: &str) -> Result<(), String> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(format!("{name} must contain only finite values"));
    }
    Ok(())
}

fn one(values: &[f64], covariance: &[f64], weights: &[f64]) -> Result<[f64; 2], String> {
    if values.len() != 2 || covariance.len() != 4 || weights.len() != 2 {
        return Err(
            "GNSS ionosphere-free rows require 2 values, 4 covariance values and 2 weights".into(),
        );
    }
    finite(values, "GNSS values")?;
    finite(covariance, "GNSS covariance")?;
    finite(weights, "GNSS weights")?;
    // Match numpy.allclose(q, q.T) used by the Python reference owner.
    if (covariance[1] - covariance[2]).abs() > 1.0e-8 + 1.0e-5 * covariance[2].abs() {
        return Err("GNSS covariance must be symmetric".into());
    }
    // numpy.linalg.cholesky uses the lower triangle for this 2x2 check.
    let determinant = covariance[0] * covariance[3] - covariance[2] * covariance[2];
    if covariance[0] <= 0.0 || determinant <= 0.0 {
        return Err("GNSS covariance must be positive definite".into());
    }
    let value = weights[0] * values[0] + weights[1] * values[1];
    let variance = weights[0] * (covariance[0] * weights[0] + covariance[1] * weights[1])
        + weights[1] * (covariance[2] * weights[0] + covariance[3] * weights[1]);
    if !variance.is_finite() {
        return Err("GNSS ionosphere-free variance is non-finite".into());
    }
    Ok([value, variance])
}

/// Apply one dual-frequency linear combination and its full covariance.
pub fn ionosphere_free(
    values: &[f64],
    covariance: &[f64],
    weights: &[f64],
) -> Result<[f64; 2], String> {
    one(values, covariance, weights)
}

/// Apply dual-frequency combinations to a row-major batch.
pub fn ionosphere_free_batch(
    values: &[f64],
    covariance: &[f64],
    weights: &[f64],
    rows: usize,
) -> Result<Vec<f64>, String> {
    if values.len()
        != rows
            .checked_mul(2)
            .ok_or_else(|| "GNSS row count overflow".to_owned())?
        || covariance.len()
            != rows
                .checked_mul(4)
                .ok_or_else(|| "GNSS row count overflow".to_owned())?
        || weights.len() != 2
    {
        return Err("GNSS batch dimensions do not match rows".into());
    }
    finite(weights, "GNSS weights")?;
    let mut output = Vec::with_capacity(rows * 2);
    for row in 0..rows {
        let result = one(
            &values[row * 2..row * 2 + 2],
            &covariance[row * 4..row * 4 + 4],
            weights,
        )?;
        output.extend_from_slice(&result);
    }
    Ok(output)
}

#[cfg(feature = "python")]
pub fn register(module: &pyo3::prelude::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use crate::numeric_bytes::{decode_f64_bytes, output_bytes};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    #[pyfunction]
    fn gnss_ionosphere_free(
        values: Vec<f64>,
        covariance: Vec<f64>,
        weights: Vec<f64>,
    ) -> PyResult<(f64, f64)> {
        one(&values, &covariance, &weights)
            .map(|result| (result[0], result[1]))
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn gnss_ionosphere_free_batch_bytes(
        py: Python<'_>,
        values: &[u8],
        covariance: &[u8],
        weights: &[u8],
        rows: usize,
    ) -> PyResult<Py<PyBytes>> {
        let values = decode_f64_bytes(values)?;
        let covariance = decode_f64_bytes(covariance)?;
        let weights = decode_f64_bytes(weights)?;
        let output = py
            .detach(|| ionosphere_free_batch(&values, &covariance, &weights, rows))
            .map_err(PyValueError::new_err)?;
        output_bytes(py, &output)
    }

    module.add_function(wrap_pyfunction!(gnss_ionosphere_free, module)?)?;
    module.add_function(wrap_pyfunction!(gnss_ionosphere_free_batch_bytes, module)?)?;
    module.add("GNSS_IONOSPHERE_FREE_VERSION", 1)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ionosphere_free, ionosphere_free_batch};

    #[test]
    fn preserves_full_covariance_transform() {
        let result = ionosphere_free(&[100.0, 102.0], &[4.0, 1.0, 1.0, 9.0], &[2.0, -1.0]).unwrap();
        assert_eq!(result, [98.0, 21.0]);
        let rows = ionosphere_free_batch(
            &[100.0, 102.0, 1.0, 3.0],
            &[4.0, 1.0, 1.0, 9.0, 1.0, 0.0, 0.0, 4.0],
            &[2.0, -1.0],
            2,
        )
        .unwrap();
        assert_eq!(rows, [98.0, 21.0, -1.0, 8.0]);
    }

    #[test]
    fn rejects_singular_and_asymmetric_covariance() {
        assert!(ionosphere_free(&[1.0, 2.0], &[1.0, 1.0, 1.0, 1.0], &[1.0, 0.0]).is_err());
        assert!(ionosphere_free(&[1.0, 2.0], &[1.0, 1.0, 0.0, 1.0], &[1.0, 0.0]).is_err());
    }
}
