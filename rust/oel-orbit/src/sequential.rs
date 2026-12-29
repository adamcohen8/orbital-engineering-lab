//! Fixed-size sequential orbit-estimation helpers.
//!
//! The sequential OD owner keeps packet validation, gating, maneuver policy,
//! and checkpoint semantics in Python.  This module owns the small repeated
//! process-noise construction that is independent of those policies.

#[cfg(feature = "python")]
use crate::numeric_bytes::{decode_f64_bytes, output_bytes};

/// Construct one Cartesian discrete process covariance.
///
/// Model 0 is white acceleration with three spectral-density values. Model 1
/// is a six-state random walk with one rate per state. The wire order is the
/// same ECI position, velocity order used by sequential OD.
pub fn process_noise(model: u8, spectral_density: &[f64], dt_s: f64) -> Result<Vec<f64>, String> {
    if !dt_s.is_finite() || dt_s < 0.0 {
        return Err("process-noise interval must be finite and nonnegative".into());
    }
    if !spectral_density
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0)
    {
        return Err("process-noise spectral density must be finite and nonnegative".into());
    }
    match model {
        0 if spectral_density.len() == 3 => {
            let mut covariance = vec![0.0; 36];
            let dt2 = dt_s * dt_s;
            let dt3 = dt2 * dt_s;
            for (axis, density) in spectral_density.iter().enumerate() {
                let position = density * dt3 / 3.0;
                let cross = density * dt2 / 2.0;
                let velocity = density * dt_s;
                covariance[axis * 6 + axis] = position;
                covariance[axis * 6 + axis + 3] = cross;
                covariance[(axis + 3) * 6 + axis] = cross;
                covariance[(axis + 3) * 6 + axis + 3] = velocity;
            }
            Ok(covariance)
        }
        1 if spectral_density.len() == 6 => {
            let mut covariance = vec![0.0; 36];
            for (axis, density) in spectral_density.iter().enumerate() {
                covariance[axis * 6 + axis] = density * dt_s;
            }
            Ok(covariance)
        }
        _ => Err("invalid sequential process-noise model or spectral density".into()),
    }
}

fn ensure_len(values: &[f64], expected: usize, name: &str) -> Result<(), String> {
    if values.len() != expected {
        return Err(format!("{name} must contain {expected} values"));
    }
    if !values.iter().all(|value| value.is_finite()) {
        return Err(format!("{name} must contain only finite values"));
    }
    Ok(())
}

fn ensure_square(values: &[f64], dimension: usize, name: &str) -> Result<(), String> {
    let expected = dimension
        .checked_mul(dimension)
        .ok_or_else(|| format!("{name} dimension overflow"))?;
    ensure_len(values, expected, name)
}

/// Apply a Joseph-form EKF update with a Schmidt mask over state rows.
///
/// The measurement owner supplies the already wrapped innovation and its
/// Jacobian.  ``update_mask`` is one byte per state: a one retains the
/// ordinary Kalman gain row and a zero freezes that state row while preserving
/// the Joseph covariance transport.  This is the native equivalent of the
/// Python ``gain = gain * mask[:, None]`` policy used for consider states.
pub fn masked_ekf_update_innovation(
    state: &[f64],
    covariance: &[f64],
    innovation: &[f64],
    measurement_matrix: &[f64],
    measurement_covariance: &[f64],
    update_mask: &[u8],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64), String> {
    let n = state.len();
    let m = innovation.len();
    if n == 0 || m == 0 {
        return Err("state and innovation dimensions must be positive".into());
    }
    ensure_len(state, n, "state")?;
    ensure_square(covariance, n, "covariance")?;
    ensure_len(innovation, m, "innovation")?;
    ensure_len(measurement_matrix, m * n, "measurement_matrix")?;
    ensure_square(measurement_covariance, m, "measurement_covariance")?;
    if update_mask.len() != n || update_mask.iter().any(|value| *value > 1) {
        return Err("update_mask must contain one binary value per state".into());
    }

    // Reuse the established estimation owner for the common all-active path.
    // This keeps its solve ordering and exact replay semantics unchanged.
    if update_mask.iter().all(|value| *value == 1) {
        return crate::estimation::ekf_update_innovation(
            state,
            covariance,
            innovation,
            measurement_matrix,
            measurement_covariance,
        );
    }

    let hp = matrix_product(measurement_matrix, m, n, covariance, n);
    let h_t = matrix_transpose(measurement_matrix, m, n);
    let mut innovation_covariance = matrix_product(&hp, m, n, &h_t, m);
    matrix_add_in_place(&mut innovation_covariance, measurement_covariance);
    matrix_symmetrize(&mut innovation_covariance, m);

    let p_h_t = matrix_product(covariance, n, n, &h_t, m);
    let lower = crate::estimation::cholesky_lower(&innovation_covariance, m)?;
    let gain_transposed = solve_spd_rhs(&lower, &matrix_transpose(&p_h_t, n, m), m, n)?;
    let mut gain = matrix_transpose(&gain_transposed, m, n);
    for row in 0..n {
        if update_mask[row] == 0 {
            for column in 0..m {
                gain[row * m + column] = 0.0;
            }
        }
    }

    let solved_innovation = solve_spd_rhs(&lower, innovation, m, 1)?;
    let nis = innovation
        .iter()
        .zip(&solved_innovation)
        .map(|(left, right)| left * right)
        .sum::<f64>();
    let correction = matrix_product(&gain, n, m, innovation, 1);
    let updated_state = state
        .iter()
        .zip(correction)
        .map(|(left, right)| left + right)
        .collect::<Vec<_>>();

    let mut identity_minus_gain_h = vec![0.0; n * n];
    for index in 0..n {
        identity_minus_gain_h[index * n + index] = 1.0;
    }
    let gain_h = matrix_product(&gain, n, m, measurement_matrix, n);
    for (target, value) in identity_minus_gain_h.iter_mut().zip(gain_h) {
        *target -= value;
    }
    let left = matrix_product(&identity_minus_gain_h, n, n, covariance, n);
    let left_right = matrix_product(
        &left,
        n,
        n,
        &matrix_transpose(&identity_minus_gain_h, n, n),
        n,
    );
    let gain_r = matrix_product(&gain, n, m, measurement_covariance, m);
    let gain_r_gain_t = matrix_product(&gain_r, n, m, &matrix_transpose(&gain, n, m), n);
    let mut updated_covariance = left_right;
    matrix_add_in_place(&mut updated_covariance, &gain_r_gain_t);
    matrix_symmetrize(&mut updated_covariance, n);
    ensure_len(&updated_state, n, "updated state")?;
    ensure_len(&updated_covariance, n * n, "updated covariance")?;
    Ok((
        updated_state,
        updated_covariance,
        innovation.to_vec(),
        innovation_covariance,
        nis,
    ))
}

fn matrix_product(
    left: &[f64],
    left_rows: usize,
    left_cols: usize,
    right: &[f64],
    right_cols: usize,
) -> Vec<f64> {
    let mut output = vec![0.0; left_rows * right_cols];
    for row in 0..left_rows {
        for inner in 0..left_cols {
            let value = left[row * left_cols + inner];
            if value == 0.0 {
                continue;
            }
            for column in 0..right_cols {
                output[row * right_cols + column] += value * right[inner * right_cols + column];
            }
        }
    }
    output
}

fn matrix_transpose(values: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut output = vec![0.0; rows * cols];
    for row in 0..rows {
        for column in 0..cols {
            output[column * rows + row] = values[row * cols + column];
        }
    }
    output
}

fn matrix_add_in_place(left: &mut [f64], right: &[f64]) {
    for (target, value) in left.iter_mut().zip(right) {
        *target += value;
    }
}

fn matrix_symmetrize(matrix: &mut [f64], dimension: usize) {
    for row in 0..dimension {
        for column in row + 1..dimension {
            let value = 0.5 * (matrix[row * dimension + column] + matrix[column * dimension + row]);
            matrix[row * dimension + column] = value;
            matrix[column * dimension + row] = value;
        }
    }
}

fn solve_spd_rhs(
    lower: &[f64],
    right: &[f64],
    dimension: usize,
    columns: usize,
) -> Result<Vec<f64>, String> {
    if lower.len() != dimension * dimension || right.len() != dimension * columns {
        return Err("incompatible positive-definite solve dimensions".into());
    }
    let mut forward = vec![0.0; dimension * columns];
    for row in 0..dimension {
        let diagonal = lower[row * dimension + row];
        if diagonal <= 0.0 || !diagonal.is_finite() {
            return Err("lower factor diagonal must be finite and positive".into());
        }
        for column in 0..columns {
            let mut value = right[row * columns + column];
            for index in 0..row {
                value -= lower[row * dimension + index] * forward[index * columns + column];
            }
            forward[row * columns + column] = value / diagonal;
        }
    }
    let mut result = vec![0.0; dimension * columns];
    for row in (0..dimension).rev() {
        let diagonal = lower[row * dimension + row];
        for column in 0..columns {
            let mut value = forward[row * columns + column];
            for index in row + 1..dimension {
                value -= lower[index * dimension + row] * result[index * columns + column];
            }
            result[row * columns + column] = value / diagonal;
        }
    }
    ensure_len(&result, dimension * columns, "positive-definite solve")?;
    Ok(result)
}

#[cfg(feature = "python")]
pub fn register(module: &pyo3::prelude::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    #[pyfunction]
    fn sequential_process_noise_bytes(
        py: Python<'_>,
        model: u8,
        spectral_density: &[u8],
        dt_s: f64,
    ) -> PyResult<Py<PyBytes>> {
        let spectral_density = decode_f64_bytes(spectral_density)?;
        let covariance = py
            .detach(|| process_noise(model, &spectral_density, dt_s))
            .map_err(PyValueError::new_err)?;
        output_bytes(py, &covariance)
    }

    module.add_function(wrap_pyfunction!(sequential_process_noise_bytes, module)?)?;
    #[pyfunction]
    fn sequential_masked_ekf_update_bytes(
        py: Python<'_>,
        state: &[u8],
        covariance: &[u8],
        innovation: &[u8],
        measurement_matrix: &[u8],
        measurement_covariance: &[u8],
        update_mask: &[u8],
    ) -> PyResult<(Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, f64)> {
        let state = decode_f64_bytes(state)?.into_owned();
        let covariance = decode_f64_bytes(covariance)?.into_owned();
        let innovation = decode_f64_bytes(innovation)?.into_owned();
        let measurement_matrix = decode_f64_bytes(measurement_matrix)?.into_owned();
        let measurement_covariance = decode_f64_bytes(measurement_covariance)?.into_owned();
        let update_mask = update_mask.to_vec();
        let (state, covariance, innovation, innovation_covariance, nis) = py
            .detach(|| {
                masked_ekf_update_innovation(
                    &state,
                    &covariance,
                    &innovation,
                    &measurement_matrix,
                    &measurement_covariance,
                    &update_mask,
                )
            })
            .map_err(PyValueError::new_err)?;
        Ok((
            output_bytes(py, &state)?,
            output_bytes(py, &covariance)?,
            output_bytes(py, &innovation)?,
            output_bytes(py, &innovation_covariance)?,
            nis,
        ))
    }

    module.add_function(wrap_pyfunction!(
        sequential_masked_ekf_update_bytes,
        module
    )?)?;
    module.add("SEQUENTIAL_PROCESS_NOISE_VERSION", 1)?;
    module.add("SEQUENTIAL_MASKED_EKF_UPDATE_VERSION", 1)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{masked_ekf_update_innovation, process_noise};

    #[test]
    fn white_acceleration_has_expected_position_velocity_blocks() {
        let result = process_noise(0, &[2.0, 3.0, 5.0], 4.0).unwrap();
        assert_eq!(result[0], 2.0 * 64.0 / 3.0);
        assert_eq!(result[3], 2.0 * 16.0 / 2.0);
        assert_eq!(result[18], result[3]);
        assert_eq!(result[21], 2.0 * 4.0);
        assert_eq!(result[7], 3.0 * 64.0 / 3.0);
        assert!(process_noise(0, &[1.0], 1.0).is_err());
        assert!(process_noise(1, &[1.0; 3], 1.0).is_err());
        assert!(process_noise(0, &[1.0; 3], -1.0).is_err());
    }

    #[test]
    fn random_walk_is_diagonal() {
        let result = process_noise(1, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2.5).unwrap();
        assert_eq!(result[0], 2.5);
        assert_eq!(result[7], 5.0);
        assert_eq!(result[35], 15.0);
        assert_eq!(result.iter().filter(|value| **value != 0.0).count(), 6);
    }

    #[test]
    fn masked_joseph_update_freezes_consider_rows() {
        let state = [1.0, 2.0, 3.0];
        let covariance = [4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0];
        let innovation = [1.0, -2.0];
        let measurement_matrix = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let measurement_covariance = [1.0, 0.0, 0.0, 2.0];
        let result = masked_ekf_update_innovation(
            &state,
            &covariance,
            &innovation,
            &measurement_matrix,
            &measurement_covariance,
            &[1, 0, 1],
        )
        .unwrap();
        assert!((result.0[0] - 1.8).abs() <= 2.0 * f64::EPSILON);
        assert_eq!(result.0[1..], state[1..]);
        assert!((result.1[0] - 0.8).abs() <= 2.0 * f64::EPSILON);
        assert_eq!(result.1[4], 5.0);
        assert_eq!(result.1[8], 6.0);
        assert_eq!(result.3, [5.0, 0.0, 0.0, 7.0]);
        assert!((result.4 - (1.0 / 5.0 + 4.0 / 7.0)).abs() <= 2.0 * f64::EPSILON);
    }

    #[test]
    fn masked_joseph_update_rejects_nonbinary_or_misaligned_masks() {
        let state = [0.0; 3];
        let covariance = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let innovation = [0.0];
        let measurement_matrix = [1.0, 0.0, 0.0];
        let measurement_covariance = [1.0];
        assert!(masked_ekf_update_innovation(
            &state,
            &covariance,
            &innovation,
            &measurement_matrix,
            &measurement_covariance,
            &[1, 2, 0],
        )
        .is_err());
        assert!(masked_ekf_update_innovation(
            &state,
            &covariance,
            &innovation,
            &measurement_matrix,
            &measurement_covariance,
            &[1, 0],
        )
        .is_err());
    }
}
