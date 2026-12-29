//! Fixed-epoch Cartesian estimate-handoff transforms.
//!
//! The Python interchange layer owns model and provenance policy.  This module
//! owns the repeated six-state affine and covariance algebra used when a
//! validated handoff crosses a central-body or frame boundary.

type Mat6 = [f64; 36];

fn ensure_finite(values: &[f64], name: &str) -> Result<(), String> {
    if !values.iter().all(|value| value.is_finite()) {
        return Err(format!("{name} must contain only finite values"));
    }
    Ok(())
}

fn mat6_transpose(value: &Mat6) -> Mat6 {
    let mut result = [0.0; 36];
    for row in 0..6 {
        for column in 0..6 {
            result[column * 6 + row] = value[row * 6 + column];
        }
    }
    result
}

fn mat6_mul(left: &Mat6, right: &Mat6) -> Mat6 {
    let mut result = [0.0; 36];
    for row in 0..6 {
        for inner in 0..6 {
            let coefficient = left[row * 6 + inner];
            if coefficient == 0.0 {
                continue;
            }
            for column in 0..6 {
                result[row * 6 + column] += coefficient * right[inner * 6 + column];
            }
        }
    }
    result
}

fn mat6_vec(matrix: &Mat6, vector: &[f64; 6]) -> [f64; 6] {
    std::array::from_fn(|row| {
        (0..6)
            .map(|column| matrix[row * 6 + column] * vector[column])
            .sum()
    })
}

fn mat6_add(left: &Mat6, right: &Mat6) -> Mat6 {
    std::array::from_fn(|index| left[index] + right[index])
}

fn mat6_symmetrize(value: &mut Mat6) {
    for row in 0..6 {
        for column in (row + 1)..6 {
            let average = 0.5 * (value[row * 6 + column] + value[column * 6 + row]);
            value[row * 6 + column] = average;
            value[column * 6 + row] = average;
        }
    }
}

fn mat6_inverse(value: &Mat6) -> Result<Mat6, String> {
    let mut augmented = [[0.0; 12]; 6];
    for row in 0..6 {
        for column in 0..6 {
            augmented[row][column] = value[row * 6 + column];
        }
        augmented[row][6 + row] = 1.0;
    }
    for column in 0..6 {
        let pivot = (column..6)
            .max_by(|left, right| {
                augmented[*left][column]
                    .abs()
                    .partial_cmp(&augmented[*right][column].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        let scale = augmented[pivot][column];
        if !scale.is_finite() || scale.abs() <= 1.0e-15 {
            return Err("handoff Jacobian is singular".into());
        }
        if pivot != column {
            augmented.swap(pivot, column);
        }
        let divisor = augmented[column][column];
        for item in &mut augmented[column] {
            *item /= divisor;
        }
        for row in 0..6 {
            if row == column {
                continue;
            }
            let factor = augmented[row][column];
            if factor == 0.0 {
                continue;
            }
            for item in 0..12 {
                augmented[row][item] -= factor * augmented[column][item];
            }
        }
    }
    let mut result = [0.0; 36];
    for row in 0..6 {
        result[row * 6..row * 6 + 6].copy_from_slice(&augmented[row][6..12]);
    }
    ensure_finite(&result, "handoff inverse")?;
    Ok(result)
}

fn fixed<const N: usize>(values: &[f64], name: &str) -> Result<[f64; N], String> {
    if values.len() != N {
        return Err(format!("{name} must contain {N} values"));
    }
    ensure_finite(values, name)?;
    Ok(values.try_into().unwrap())
}

fn matrix(values: &[f64], name: &str) -> Result<Mat6, String> {
    fixed(values, name)
}

fn rotation_matrix(rotation: &[f64]) -> Result<[[f64; 3]; 3], String> {
    if rotation.len() != 9 {
        return Err("rotation must contain 9 values".into());
    }
    ensure_finite(rotation, "rotation")?;
    Ok([
        [rotation[0], rotation[1], rotation[2]],
        [rotation[3], rotation[4], rotation[5]],
        [rotation[6], rotation[7], rotation[8]],
    ])
}

fn transpose3(value: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|row| std::array::from_fn(|column| value[column][row]))
}

fn mat3_vec(matrix: &[[f64; 3]; 3], vector: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|row| {
        (0..3)
            .map(|column| matrix[row][column] * vector[column])
            .sum()
    })
}

fn cross(left: &[f64; 3], right: &[f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

pub fn jacobian(rotation: &[f64], rate: &[f64]) -> Result<Mat6, String> {
    let rotation = rotation_matrix(rotation)?;
    let rate = fixed::<3>(rate, "rotation_rate_rad_s")?;
    let mut result = [0.0; 36];
    for row in 0..3 {
        for column in 0..3 {
            result[row * 6 + column] = rotation[row][column];
            result[(row + 3) * 6 + column + 0] = 0.0;
            result[(row + 3) * 6 + column + 3] = rotation[row][column];
        }
    }
    let skew = [
        [0.0, -rate[2], rate[1]],
        [rate[2], 0.0, -rate[0]],
        [-rate[1], rate[0], 0.0],
    ];
    for row in 0..3 {
        for column in 0..3 {
            result[(row + 3) * 6 + column] = (0..3)
                .map(|inner| skew[row][inner] * rotation[inner][column])
                .sum();
        }
    }
    ensure_finite(&result, "handoff Jacobian")?;
    Ok(result)
}

pub fn state_map(state: &[f64], transform: &Mat6, offset: &[f64]) -> Result<[f64; 6], String> {
    let state = fixed::<6>(state, "state")?;
    let offset = fixed::<6>(offset, "offset")?;
    let mapped = mat6_vec(transform, &state);
    Ok(std::array::from_fn(|index| mapped[index] + offset[index]))
}

pub fn covariance_map(
    covariance: &[f64],
    transform: &Mat6,
    mapping_covariance: Option<&Mat6>,
    mapping_cross_covariance: Option<&Mat6>,
) -> Result<Mat6, String> {
    let covariance = matrix(covariance, "covariance")?;
    let transform_t = mat6_transpose(transform);
    let mut result = mat6_mul(&mat6_mul(transform, &covariance), &transform_t);
    if let Some(mapping) = mapping_covariance {
        result = mat6_add(&result, mapping);
        if let Some(cross_term) = mapping_cross_covariance {
            result = mat6_add(&result, &mat6_mul(transform, cross_term));
            result = mat6_add(
                &result,
                &mat6_mul(&mat6_transpose(cross_term), &transform_t),
            );
        }
    }
    mat6_symmetrize(&mut result);
    ensure_finite(&result, "mapped covariance")?;
    Ok(result)
}

pub fn transition_map(transition: &[f64], start: &Mat6, end: &Mat6) -> Result<Mat6, String> {
    let transition = matrix(transition, "transition")?;
    let inverse = mat6_inverse(start)?;
    let result = mat6_mul(&mat6_mul(end, &transition), &inverse);
    ensure_finite(&result, "mapped transition")?;
    Ok(result)
}

pub fn inverse_map(
    rotation: &[f64],
    position: &[f64],
    velocity: &[f64],
    rate: &[f64],
    mapping_covariance: Option<&Mat6>,
    mapping_cross_covariance: Option<&Mat6>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let rotation = rotation_matrix(rotation)?;
    let position = fixed(position, "position_offset_km")?;
    let velocity = fixed::<3>(velocity, "velocity_offset_km_s")?;
    let rate = fixed::<3>(rate, "rotation_rate_rad_s")?;
    let inverse_rotation = transpose3(&rotation);
    let inverse_rate = {
        let mapped = mat3_vec(&inverse_rotation, &rate);
        [-mapped[0], -mapped[1], -mapped[2]]
    };
    let inverse_position = {
        let mapped = mat3_vec(&inverse_rotation, &position);
        [-mapped[0], -mapped[1], -mapped[2]]
    };
    let inverse_velocity = mat3_vec(&inverse_rotation, &{
        let cross_term = cross(&rate, &position);
        [
            cross_term[0] - velocity[0],
            cross_term[1] - velocity[1],
            cross_term[2] - velocity[2],
        ]
    });
    let rotation_flat: Vec<f64> = rotation.iter().flatten().copied().collect();
    let transform = jacobian(&rotation_flat, &rate)?;
    let (covariance, cross_covariance) = if let Some(mapping) = mapping_covariance {
        let inverse_transform = mat6_inverse(&transform)?;
        let mapped = mat6_mul(
            &mat6_mul(&inverse_transform, mapping),
            &mat6_transpose(&inverse_transform),
        );
        // For y = J x + e the inverse uses the same error, -J^-1 e.
        // Cov(y, -J^-1 e) = -(J Cov(x, e) + Cov(e)) J^-T.
        let target_cross = mapping_cross_covariance
            .map(|value| mat6_add(&mat6_mul(&transform, value), mapping))
            .unwrap_or(*mapping);
        let cross = mat6_mul(&target_cross, &mat6_transpose(&inverse_transform)).map(|v| -v);
        (mapped.to_vec(), cross.to_vec())
    } else {
        (Vec::new(), Vec::new())
    };
    Ok((
        inverse_rotation.into_iter().flatten().collect(),
        inverse_position.to_vec(),
        inverse_velocity.to_vec(),
        inverse_rate.to_vec(),
        covariance,
        cross_covariance,
    ))
}

#[cfg(feature = "python")]
pub fn register(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[pyfunction]
    fn handoff_jacobian(rotation: Vec<f64>, rate: Vec<f64>) -> PyResult<Vec<f64>> {
        jacobian(&rotation, &rate)
            .map(|value| value.to_vec())
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn handoff_state_map(
        state: Vec<f64>,
        transform: Vec<f64>,
        offset: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        let transform = matrix(&transform, "transform").map_err(PyValueError::new_err)?;
        state_map(&state, &transform, &offset)
            .map(|value| value.to_vec())
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn handoff_covariance_map(
        covariance: Vec<f64>,
        transform: Vec<f64>,
        mapping_covariance: Vec<f64>,
        mapping_cross_covariance: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        let transform = matrix(&transform, "transform").map_err(PyValueError::new_err)?;
        let mapping = if mapping_covariance.is_empty() {
            None
        } else {
            Some(matrix(&mapping_covariance, "mapping_covariance").map_err(PyValueError::new_err)?)
        };
        let cross = if mapping_cross_covariance.is_empty() {
            None
        } else {
            Some(
                matrix(&mapping_cross_covariance, "mapping_cross_covariance")
                    .map_err(PyValueError::new_err)?,
            )
        };
        covariance_map(&covariance, &transform, mapping.as_ref(), cross.as_ref())
            .map(|value| value.to_vec())
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn handoff_transition_map(
        transition: Vec<f64>,
        start: Vec<f64>,
        end: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        let start = matrix(&start, "start transform").map_err(PyValueError::new_err)?;
        let end = matrix(&end, "end transform").map_err(PyValueError::new_err)?;
        transition_map(&transition, &start, &end)
            .map(|value| value.to_vec())
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn handoff_parameter_cross_map(
        cross: Vec<f64>,
        columns: usize,
        transform: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        let transform = matrix(&transform, "transform").map_err(PyValueError::new_err)?;
        if cross.len() != columns.saturating_mul(6) {
            return Err(PyValueError::new_err(
                "parameter cross-covariance has an invalid shape",
            ));
        }
        ensure_finite(&cross, "parameter cross-covariance").map_err(PyValueError::new_err)?;
        let mut output = vec![0.0; cross.len()];
        for row in 0..6 {
            for column in 0..columns {
                output[row * columns + column] = (0..6)
                    .map(|inner| transform[row * 6 + inner] * cross[inner * columns + column])
                    .sum();
            }
        }
        Ok(output)
    }

    #[pyfunction]
    fn handoff_cross_time_map(cross_time: Vec<f64>, transform: Vec<f64>) -> PyResult<Vec<f64>> {
        let transform = matrix(&transform, "transform").map_err(PyValueError::new_err)?;
        let value = matrix(&cross_time, "cross_time_covariance").map_err(PyValueError::new_err)?;
        Ok(mat6_mul(&mat6_mul(&transform, &value), &mat6_transpose(&transform)).to_vec())
    }

    #[pyfunction]
    fn handoff_inverse(
        rotation: Vec<f64>,
        position: Vec<f64>,
        velocity: Vec<f64>,
        rate: Vec<f64>,
        mapping_covariance: Vec<f64>,
        mapping_cross_covariance: Vec<f64>,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mapping = if mapping_covariance.is_empty() {
            None
        } else {
            Some(matrix(&mapping_covariance, "mapping_covariance").map_err(PyValueError::new_err)?)
        };
        let cross = if mapping_cross_covariance.is_empty() {
            None
        } else {
            Some(
                matrix(&mapping_cross_covariance, "mapping_cross_covariance")
                    .map_err(PyValueError::new_err)?,
            )
        };
        inverse_map(
            &rotation,
            &position,
            &velocity,
            &rate,
            mapping.as_ref(),
            cross.as_ref(),
        )
        .map_err(PyValueError::new_err)
    }

    module.add_function(wrap_pyfunction!(handoff_jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(handoff_state_map, module)?)?;
    module.add_function(wrap_pyfunction!(handoff_covariance_map, module)?)?;
    module.add_function(wrap_pyfunction!(handoff_transition_map, module)?)?;
    module.add_function(wrap_pyfunction!(handoff_parameter_cross_map, module)?)?;
    module.add_function(wrap_pyfunction!(handoff_cross_time_map, module)?)?;
    module.add_function(wrap_pyfunction!(handoff_inverse, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{covariance_map, inverse_map, jacobian, mat6_inverse, state_map, transition_map};

    fn identity() -> [f64; 36] {
        let mut value = [0.0; 36];
        for index in 0..6 {
            value[index * 6 + index] = 1.0;
        }
        value
    }

    #[test]
    fn rotating_map_matches_closed_form() {
        let rotation = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let rate = [0.0, 0.0, 2.0];
        let transform = jacobian(&rotation, &rate).unwrap();
        let state = state_map(&[3.0, 4.0, 0.0, 0.0, 0.0, 0.0], &transform, &[0.0; 6]).unwrap();
        assert!((state[3] + 8.0).abs() < 1.0e-14);
        assert!((state[4] - 6.0).abs() < 1.0e-14);
    }

    #[test]
    fn covariance_and_transition_round_trip() {
        let rotation = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let transform = jacobian(&rotation, &[0.0, 0.0, 2.0]).unwrap();
        let covariance = identity();
        let mapped = covariance_map(&covariance, &transform, None, None).unwrap();
        let inverse = mat6_inverse(&transform).unwrap();
        let restored = covariance_map(&mapped, &inverse, None, None).unwrap();
        for (left, right) in restored.iter().zip(covariance.iter()) {
            assert!((left - right).abs() < 1.0e-12);
        }
        let identity = identity();
        let mapped_transition = transition_map(&identity, &transform, &transform).unwrap();
        assert!(mapped_transition
            .iter()
            .zip(identity)
            .all(|(left, right)| (left - right).abs() < 1.0e-12));
        let _ = inverse_map(
            &rotation,
            &[1.0, 2.0, 3.0],
            &[0.1, 0.2, 0.3],
            &[0.0, 0.0, 2.0],
            None,
            None,
        )
        .unwrap();
    }
}
