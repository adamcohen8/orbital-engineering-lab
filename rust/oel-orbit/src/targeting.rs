//! Native numerical kernels for Lambert transfers and bounded target studies.
//!
//! Targeting policy and trajectory evaluation stay in Python.  The routines
//! here cover the repeated universal-variable and residual arithmetic used by
//! candidate sweeps and differential correction.

#[derive(Clone, Copy, Debug)]
pub struct LambertResult {
    pub v1: [f64; 3],
    pub v2: [f64; 3],
    pub residual_s: f64,
    pub iterations: usize,
    pub converged: bool,
}

#[derive(Clone, Debug)]
pub struct MultiRevolutionLambertBranch {
    pub branch: u8,
    pub v1: [f64; 3],
    pub v2: [f64; 3],
    pub phase: f64,
    pub residual_s: f64,
    pub iterations: usize,
}

#[derive(Clone, Debug)]
pub struct MultiRevolutionLambertResult {
    pub minimum_time_s: f64,
    pub branches: Vec<MultiRevolutionLambertBranch>,
}

fn stumpff_pair(z: f64) -> (f64, f64) {
    if z > 1.0e-3 {
        let root = z.sqrt();
        let (sine, cosine) = root.sin_cos();
        ((1.0 - cosine) / z, (root - sine) / root.powi(3))
    } else if z < -1.0e-3 {
        let root = (-z).sqrt();
        (
            (root.cosh() - 1.0) / (-z),
            (root.sinh() - root) / root.powi(3),
        )
    } else {
        (
            0.5 - z / 24.0 + z * z / 720.0 - z * z * z / 40320.0,
            1.0 / 6.0 - z / 120.0 + z * z / 5040.0 - z * z * z / 362880.0,
        )
    }
}

fn norm(values: [f64; 3]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

/// Solve a zero-revolution universal-variable Lambert transfer.
pub fn solve_lambert(
    r1: [f64; 3],
    r2: [f64; 3],
    time_of_flight_s: f64,
    mu_km3_s2: f64,
    short_way: bool,
    max_iterations: usize,
    tolerance_s: f64,
) -> Result<LambertResult, String> {
    if r1.iter().chain(r2.iter()).any(|value| !value.is_finite())
        || !time_of_flight_s.is_finite()
        || !mu_km3_s2.is_finite()
        || !tolerance_s.is_finite()
    {
        return Err("Lambert inputs must be finite".into());
    }
    if time_of_flight_s <= 0.0 || mu_km3_s2 <= 0.0 || max_iterations == 0 || tolerance_s <= 0.0 {
        return Err("Lambert time, mu, iterations, and tolerance must be positive".into());
    }
    let r1_norm = norm(r1);
    let r2_norm = norm(r2);
    if r1_norm <= 0.0 || r2_norm <= 0.0 {
        return Err("Lambert endpoint position norms must be positive".into());
    }
    let cos_theta = (dot(r1, r2) / (r1_norm * r2_norm)).clamp(-1.0, 1.0);
    let mut sin_theta = norm(cross(r1, r2)) / (r1_norm * r2_norm);
    if !short_way {
        sin_theta = -sin_theta;
    }
    let one_minus_cos = 1.0 - cos_theta;
    // The half-angle branch avoids 1 - cos(theta), which may round to zero.
    if sin_theta.abs() <= 1.0e-14 {
        return Err("Lambert transfer angle is singular for the current solver".into());
    }
    // Nearly parallel endpoints lose precision in both 1-cos(theta)
    // and y. Either orientation needs an accurate transfer parameter.
    // On long arcs, cancellation near the pole can also spoil flight-time
    // precision at planetary scales. Use the gap solve for acute endpoint angles.
    let use_half_angle = cos_theta > 0.99 || (!short_way && cos_theta > 0.0);
    let (a, k, y_floor) = if use_half_angle {
        let half_angle = 0.5 * sin_theta.abs().atan2(cos_theta);
        let (root1, root2) = (r1_norm.sqrt(), r2_norm.sqrt());
        let k = 2.0 * root1 * root2 * half_angle.cos();
        let delta_root = (r1_norm - r2_norm) / (root1 + root2);
        let y_floor = delta_root.powi(2) + 4.0 * root1 * root2 * (half_angle / 2.0).sin().powi(2);
        let signed_k = if short_way { k } else { -k };
        (signed_k / 2.0_f64.sqrt(), k, y_floor)
    } else {
        (
            sin_theta * (r1_norm * r2_norm / one_minus_cos).sqrt(),
            0.0,
            0.0,
        )
    };
    if a.abs() <= 1.0e-14 {
        return Err("Lambert geometry produced a singular transfer parameter".into());
    }
    let mu_root = mu_km3_s2.sqrt();
    let norm_sum = r1_norm + r2_norm;
    let time_for_z = |z: f64| -> (f64, f64, f64, f64) {
        let (c, s) = stumpff_pair(z);
        if c <= 0.0 || !c.is_finite() || !s.is_finite() {
            return (f64::NAN, f64::NAN, c, s);
        }
        let y = if use_half_angle && short_way {
            let quarter = z.abs().sqrt() / 4.0;
            let offset = if z >= 0.0 {
                quarter.sin().powi(2)
            } else {
                -quarter.sinh().powi(2)
            };
            y_floor + 2.0 * k * offset
        } else {
            norm_sum + a * ((z * s - 1.0) / c.sqrt())
        };
        if y < 0.0 || !y.is_finite() {
            return (f64::NAN, y, c, s);
        }
        let x = (y / c).sqrt();
        let dt = (x.powi(3) * s + a * y.sqrt()) / mu_root;
        (dt, y, c, s)
    };

    // Long-way solutions can approach the first pole so closely that
    // bisection in z loses the gap itself. Above phase pi, solve for the
    // negative gap directly. Time increases on [-pi, 0), with no extra turn.
    let use_gap = use_half_angle
        && !short_way
        && time_of_flight_s >= time_for_z(std::f64::consts::PI.powi(2)).0;
    let (mut lo, mut upper) = if use_gap {
        (-std::f64::consts::PI, 0.0)
    } else {
        let mut lower = -4.0 * std::f64::consts::PI.powi(2);
        // Negative z has no Stumpff pole. Fast long-way transfers can
        // require a more negative bracket than the initial elliptic scale.
        for _ in 0..8 {
            let dt_lower = time_for_z(lower).0;
            if !dt_lower.is_finite() || dt_lower <= time_of_flight_s {
                break;
            }
            lower *= 2.0;
        }
        // Keep the zero-revolution bracket below the first positive Stumpff pole.
        // Halving the angular gap reaches long times without crossing into a later
        // revolution; the negative lower bound remains available for hyperbolic arcs.
        let mut upper = 0.0;
        let mut dt_upper = time_for_z(upper).0;
        let mut pole_gap_rad = std::f64::consts::PI;
        let mut expansion = 0;
        while (!dt_upper.is_finite() || dt_upper < time_of_flight_s) && expansion < 64 {
            let candidate_upper = (2.0 * std::f64::consts::PI - pole_gap_rad).powi(2);
            if candidate_upper <= upper {
                break;
            }
            let candidate_dt = time_for_z(candidate_upper).0;
            if !candidate_dt.is_finite() {
                break;
            }
            upper = candidate_upper;
            dt_upper = candidate_dt;
            pole_gap_rad *= 0.5;
            expansion += 1;
        }
        if !dt_upper.is_finite() || dt_upper < time_of_flight_s {
            return Err("Lambert solver could not bracket the requested time of flight".into());
        }

        (lower, upper)
    };

    let mut z = f64::NAN;
    let mut dt = f64::NAN;
    let mut y = f64::NAN;
    let mut residual = f64::INFINITY;
    let mut iterations = 0;
    for index in 1..=max_iterations {
        iterations = index;
        z = 0.5 * (lo + upper);
        if use_gap {
            let gap = -z;
            y = y_floor + 2.0 * k * (gap / 4.0).sin().powi(2);
            let scale = (0.5 * y).sqrt() / (gap / 2.0).sin();
            dt = (scale.powi(3) * (std::f64::consts::TAU - gap + gap.sin()) + a * y.sqrt())
                / mu_root;
        } else {
            (dt, y, _, _) = time_for_z(z);
        }
        if !dt.is_finite() || y < 0.0 {
            lo = z;
            continue;
        }
        residual = dt - time_of_flight_s;
        if residual.abs() <= tolerance_s {
            break;
        }
        if residual <= 0.0 {
            lo = z;
        } else {
            upper = z;
        }
    }
    if !dt.is_finite() || !y.is_finite() || y < 0.0 {
        return Err("Lambert solver did not converge to a finite transfer".into());
    }
    let f = 1.0 - y / r1_norm;
    let g = a * (y / mu_km3_s2).sqrt();
    let gdot = 1.0 - y / r2_norm;
    if g.abs() <= 1.0e-14 || !g.is_finite() {
        return Err("Lambert solver produced a singular Lagrange g coefficient".into());
    }
    let (v1, v2) = if use_gap || cos_theta < -0.99 {
        // Cancel the half-angle cosine in the Lagrange numerators and g.
        // Resolve radial and transverse components before rotating to ECI
        // so a near-complete revolution also preserves the orbital energy.
        let u1 = r1.map(|x| x / r1_norm);
        let u2 = r2.map(|x| x / r2_norm);
        let tangent = cross(cross(r1, r2), u1);
        let tangent_norm = norm(tangent);
        let tangent = tangent.map(|x| x / tangent_norm);
        let half = 0.5 * sin_theta.abs().atan2(cos_theta);
        let sign = if short_way { 1.0 } else { -1.0 };
        let scale = (2.0 * mu_km3_s2 / y).sqrt();
        let speed = sign * scale * half.sin();
        let (radial1, radial2) = if use_gap {
            let offset = 2.0 * half.sin().powi(2);
            (
                (r2_norm - r1_norm - r2_norm * offset + y) / g,
                (r2_norm - r1_norm + r1_norm * offset - y) / g,
            )
        } else {
            let phase_cos = if z >= 0.0 {
                (z.sqrt() / 2.0).cos()
            } else {
                ((-z).sqrt() / 2.0).cosh()
            };
            (
                scale * (sign * (r2_norm / r1_norm).sqrt() * half.cos() - phase_cos),
                scale * (phase_cos - sign * (r1_norm / r2_norm).sqrt() * half.cos()),
            )
        };
        let transverse1 = speed * (r2_norm / r1_norm).sqrt();
        let transverse2 = speed * (r1_norm / r2_norm).sqrt();
        (
            std::array::from_fn(|i| radial1 * u1[i] + transverse1 * tangent[i]),
            std::array::from_fn(|i| {
                let tangent2 = cos_theta * tangent[i] - sin_theta.abs() * u1[i];
                radial2 * u2[i] + transverse2 * tangent2
            }),
        )
    } else {
        (
            std::array::from_fn(|i| (r2[i] - f * r1[i]) / g),
            std::array::from_fn(|i| (gdot * r2[i] - r1[i]) / g),
        )
    };
    if v1.iter().chain(v2.iter()).any(|value| !value.is_finite()) {
        return Err("Lambert solver produced non-finite endpoint velocities".into());
    }
    Ok(LambertResult {
        v1,
        v2,
        residual_s: residual,
        iterations,
        converged: residual.abs() <= tolerance_s,
    })
}

/// Enumerate the two elliptic branches at a positive revolution count.
///
/// The phase parameter is the eccentric-anomaly increment modulo one turn.
/// This is kept separate from the zero-revolution universal-variable solver so
/// a multirevolution request cannot silently select a different branch.
pub fn solve_multi_revolution_lambert(
    r1: [f64; 3],
    r2: [f64; 3],
    time_of_flight_s: f64,
    revolutions: usize,
    mu_km3_s2: f64,
    short_way: bool,
    tolerance_s: f64,
) -> Result<MultiRevolutionLambertResult, String> {
    if revolutions == 0 {
        return Err("Multi-revolution Lambert requires a positive integer revolution count".into());
    }
    if r1.iter().chain(r2.iter()).any(|value| !value.is_finite())
        || !time_of_flight_s.is_finite()
        || !mu_km3_s2.is_finite()
        || !tolerance_s.is_finite()
        || time_of_flight_s <= 0.0
        || mu_km3_s2 <= 0.0
        || tolerance_s <= 0.0
    {
        return Err("Multi-revolution Lambert inputs must be finite and positive".into());
    }
    let n1 = norm(r1);
    let n2 = norm(r2);
    if n1 <= 0.0 || n2 <= 0.0 {
        return Err("Lambert endpoint position norms must be positive".into());
    }
    let u1 = r1.map(|value| value / n1);
    let u2 = r2.map(|value| value / n2);
    let normal = cross(u1, u2);
    let sine = norm(normal);
    if sine <= 1.0e-14 {
        return Err("Multi-revolution Lambert requires noncollinear endpoints".into());
    }
    let angle = sine.atan2(dot(u1, u2));
    let tangent_raw = cross(normal, u1);
    let tangent = tangent_raw.map(|value| value / norm(tangent_raw));
    let (root1, root2) = (n1.sqrt(), n2.sqrt());
    let delta_root = (n2 - n1) / (root1 + root2);
    let geometric_mean = root1 * root2;
    let sign = if short_way { 1.0 } else { -1.0 };
    let half_cos = (angle / 2.0).cos();
    let quarter_sin_sq = (angle / 4.0).sin().powi(2);
    let k = 2.0 * geometric_mean * half_cos;
    let y_floor = delta_root.powi(2) + 4.0 * geometric_mean * quarter_sin_sq;
    let a = sign * k / 2.0_f64.sqrt();
    let sqrt_mu = mu_km3_s2.sqrt();
    let turns = std::f64::consts::TAU * revolutions as f64;

    // Measure each root from its adjacent pole. Near 2π a rounded phase
    // loses the gap needed for both sin(phase/2) and the flight time.
    let evaluate = |distance: f64, upper: bool| {
        let (half_sin, cosine) = (distance / 2.0).sin_cos();
        let half_cos_phase = if upper { -cosine } else { cosine };
        let offset = if short_way != upper {
            (distance / 4.0).sin().powi(2)
        } else {
            (distance / 4.0).cos().powi(2)
        };
        let y = y_floor + 2.0 * k * offset;
        if y <= 0.0 || half_sin == 0.0 {
            return (f64::INFINITY, f64::NAN, y, offset);
        }
        let root_y = y.sqrt();
        let scale = root_y / (2.0_f64.sqrt() * half_sin);
        let increment = distance - distance.sin();
        let d = if upper {
            turns + std::f64::consts::TAU - increment
        } else {
            turns + increment
        };
        let time = (scale.powi(3) * d + a * root_y) / sqrt_mu;
        let dy = sign * k * half_sin / 2.0;
        let slope = 2.0 * half_sin.powi(2)
            + 1.5 * d * (dy / y - half_cos_phase / half_sin)
            + a * dy / (2.0 * root_y * scale.powi(3));
        (time, slope, y, offset)
    };

    let mut lo = 0.0;
    let mut hi = std::f64::consts::TAU;
    for _ in 0..64 {
        let mid = (lo + hi) / 2.0;
        if mid == lo || mid == hi {
            break;
        }
        if evaluate(mid, false).1 < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let minimum_phase = (lo + hi) / 2.0;
    let minimum_time = evaluate(minimum_phase, false).0;

    let make_branch = |distance: f64, upper: bool, branch: u8, iterations: usize| {
        let (actual, _, y, offset) = evaluate(distance, upper);
        // Resolve the bisector in each local frame before scaling. The
        // difference of half-angle cosines equals 2*(offset-quarter_sin_sq)
        // even when both cosines would round to one.
        let speed = sign * (2.0 * mu_km3_s2 / y).sqrt();
        let delta_cos = 2.0 * (offset - quarter_sin_sq);
        let radial1 = speed * (delta_root / root1 * half_cos + delta_cos);
        let radial2 = speed * (delta_root / root2 * half_cos - delta_cos);
        let transverse = speed * (angle / 2.0).sin();
        MultiRevolutionLambertBranch {
            branch,
            v1: std::array::from_fn(|i| {
                radial1 * u1[i] + transverse * (root2 / root1) * tangent[i]
            }),
            v2: std::array::from_fn(|i| {
                let tangent2 = angle.cos() * tangent[i] - sine * u1[i];
                radial2 * u2[i] + transverse * (root1 / root2) * tangent2
            }),
            phase: if upper {
                std::f64::consts::TAU - distance
            } else {
                distance
            },
            residual_s: actual - time_of_flight_s,
            iterations,
        }
    };

    if (minimum_time - time_of_flight_s).abs() <= tolerance_s {
        return Ok(MultiRevolutionLambertResult {
            minimum_time_s: minimum_time,
            branches: vec![make_branch(minimum_phase, false, 0, 0)],
        });
    }
    if time_of_flight_s < minimum_time {
        return Ok(MultiRevolutionLambertResult {
            minimum_time_s: minimum_time,
            branches: Vec::new(),
        });
    }

    let root = |mut right: f64, upper: bool, branch: u8| {
        let mut left = 0.0;
        for iteration in 1..=128 {
            let distance = (left + right) / 2.0;
            if distance == left || distance == right {
                break;
            }
            let error = evaluate(distance, upper).0 - time_of_flight_s;
            if error.abs() <= tolerance_s {
                return Ok(make_branch(distance, upper, branch, iteration));
            }
            if error > 0.0 {
                left = distance;
            } else {
                right = distance;
            }
        }
        Err("Lambert time tolerance is below the attainable precision on this branch".to_owned())
    };
    Ok(MultiRevolutionLambertResult {
        minimum_time_s: minimum_time,
        branches: vec![
            root(minimum_phase, false, 1)?,
            root(std::f64::consts::TAU - minimum_phase, true, 2)?,
        ],
    })
}

pub fn scaled_residual_norms(
    observed: &[f64],
    targets: &[f64],
    tolerances: &[f64],
    rows: usize,
    columns: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if rows == 0
        || columns == 0
        || observed.len() != rows * columns
        || targets.len() != columns
        || tolerances.len() != columns
    {
        return Err("target residual dimensions are inconsistent".into());
    }
    if observed
        .iter()
        .chain(targets)
        .chain(tolerances)
        .any(|value| !value.is_finite())
        || tolerances.iter().any(|value| *value <= 0.0)
    {
        return Err("target residual values must be finite with positive tolerances".into());
    }
    let mut norms = Vec::with_capacity(rows);
    let mut maxima = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut sum = 0.0;
        let mut maximum: f64 = 0.0;
        for column in 0..columns {
            let residual =
                (observed[row * columns + column] - targets[column]) / tolerances[column];
            sum += residual * residual;
            maximum = maximum.max(residual.abs());
        }
        norms.push(sum.sqrt());
        maxima.push(maximum);
    }
    Ok((norms, maxima))
}

pub fn finite_difference_jacobian(
    left: &[f64],
    right: &[f64],
    variable_steps: &[f64],
    goal_tolerances: &[f64],
    variables: usize,
    goals: usize,
) -> Result<Vec<f64>, String> {
    if variables == 0
        || goals == 0
        || left.len() != variables * goals
        || right.len() != variables * goals
        || variable_steps.len() != variables
        || goal_tolerances.len() != goals
    {
        return Err("target Jacobian dimensions are inconsistent".into());
    }
    if left
        .iter()
        .chain(right)
        .chain(variable_steps)
        .chain(goal_tolerances)
        .any(|value| !value.is_finite())
        || variable_steps.iter().any(|value| *value <= 0.0)
        || goal_tolerances.iter().any(|value| *value <= 0.0)
    {
        return Err(
            "target Jacobian values must be finite with positive steps and tolerances".into(),
        );
    }
    let mut result = vec![0.0; variables * goals];
    for variable in 0..variables {
        for goal in 0..goals {
            result[goal * variables + variable] = (right[variable * goals + goal]
                - left[variable * goals + goal])
                / variable_steps[variable]
                / goal_tolerances[goal];
        }
    }
    Ok(result)
}

#[cfg(feature = "python")]
mod python {
    use super::*;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    #[pyfunction]
    #[pyo3(signature = (r1, r2, time_of_flight_s, mu_km3_s2, short_way=true, max_iterations=100, tolerance_s=1e-7))]
    fn targeting_lambert(
        r1: Vec<f64>,
        r2: Vec<f64>,
        time_of_flight_s: f64,
        mu_km3_s2: f64,
        short_way: bool,
        max_iterations: usize,
        tolerance_s: f64,
    ) -> PyResult<(Vec<f64>, Vec<f64>, f64, usize, bool)> {
        let r1: [f64; 3] = r1
            .try_into()
            .map_err(|_| PyValueError::new_err("r1 must have three values"))?;
        let r2: [f64; 3] = r2
            .try_into()
            .map_err(|_| PyValueError::new_err("r2 must have three values"))?;
        let result = solve_lambert(
            r1,
            r2,
            time_of_flight_s,
            mu_km3_s2,
            short_way,
            max_iterations,
            tolerance_s,
        )
        .map_err(PyValueError::new_err)?;
        Ok((
            result.v1.to_vec(),
            result.v2.to_vec(),
            result.residual_s,
            result.iterations,
            result.converged,
        ))
    }

    #[pyfunction]
    #[pyo3(signature = (r1_flat, r2_flat, times, mu_km3_s2, short_way=true, max_iterations=100, tolerance_s=1e-7))]
    fn targeting_lambert_batch(
        r1_flat: Vec<f64>,
        r2_flat: Vec<f64>,
        times: Vec<f64>,
        mu_km3_s2: f64,
        short_way: bool,
        max_iterations: usize,
        tolerance_s: f64,
    ) -> PyResult<(Vec<f64>, Vec<(usize, String)>)> {
        if r1_flat.len() != r2_flat.len() || r1_flat.len() != times.len() * 3 {
            return Err(PyValueError::new_err(
                "Lambert batch arrays have inconsistent shapes",
            ));
        }
        let mut outputs = vec![f64::NAN; times.len() * 8];
        let mut errors = Vec::new();
        for index in 0..times.len() {
            let r1 = [
                r1_flat[index * 3],
                r1_flat[index * 3 + 1],
                r1_flat[index * 3 + 2],
            ];
            let r2 = [
                r2_flat[index * 3],
                r2_flat[index * 3 + 1],
                r2_flat[index * 3 + 2],
            ];
            match solve_lambert(
                r1,
                r2,
                times[index],
                mu_km3_s2,
                short_way,
                max_iterations,
                tolerance_s,
            ) {
                Ok(result) => {
                    outputs[index * 8..index * 8 + 3].copy_from_slice(&result.v1);
                    outputs[index * 8 + 3..index * 8 + 6].copy_from_slice(&result.v2);
                    outputs[index * 8 + 6] = result.residual_s;
                    outputs[index * 8 + 7] =
                        result.iterations as f64 + if result.converged { 0.0 } else { 0.5 };
                }
                Err(error) => errors.push((index, error)),
            }
        }
        Ok((outputs, errors))
    }

    #[pyfunction]
    #[pyo3(signature = (r1, r2, time_of_flight_s, revolutions, mu_km3_s2, short_way=true, tolerance_s=1e-7))]
    fn targeting_multi_lambert(
        r1: Vec<f64>,
        r2: Vec<f64>,
        time_of_flight_s: f64,
        revolutions: usize,
        mu_km3_s2: f64,
        short_way: bool,
        tolerance_s: f64,
    ) -> PyResult<(f64, Vec<(u8, Vec<f64>)>)> {
        let r1: [f64; 3] = r1
            .try_into()
            .map_err(|_| PyValueError::new_err("r1 must have three values"))?;
        let r2: [f64; 3] = r2
            .try_into()
            .map_err(|_| PyValueError::new_err("r2 must have three values"))?;
        let result = solve_multi_revolution_lambert(
            r1,
            r2,
            time_of_flight_s,
            revolutions,
            mu_km3_s2,
            short_way,
            tolerance_s,
        )
        .map_err(PyValueError::new_err)?;
        let branches = result
            .branches
            .into_iter()
            .map(|branch| {
                let mut values = Vec::with_capacity(9);
                values.extend_from_slice(&branch.v1);
                values.extend_from_slice(&branch.v2);
                values.extend([branch.phase, branch.residual_s, branch.iterations as f64]);
                (branch.branch, values)
            })
            .collect();
        Ok((result.minimum_time_s, branches))
    }

    #[pyfunction]
    fn targeting_scaled_residual_norms(
        observed: Vec<f64>,
        targets: Vec<f64>,
        tolerances: Vec<f64>,
        rows: usize,
        columns: usize,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        scaled_residual_norms(&observed, &targets, &tolerances, rows, columns)
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn targeting_finite_difference_jacobian(
        left: Vec<f64>,
        right: Vec<f64>,
        variable_steps: Vec<f64>,
        goal_tolerances: Vec<f64>,
        variables: usize,
        goals: usize,
    ) -> PyResult<Vec<f64>> {
        finite_difference_jacobian(
            &left,
            &right,
            &variable_steps,
            &goal_tolerances,
            variables,
            goals,
        )
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn targeting_scaled_residual_norms_packed<'py>(
        py: Python<'py>,
        data: &[u8],
        rows: usize,
        columns: usize,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let size = rows
            .checked_mul(columns)
            .ok_or_else(|| PyValueError::new_err("target dimensions overflow"))?;
        let expected = columns
            .checked_mul(2)
            .and_then(|n| size.checked_add(n))
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| PyValueError::new_err("target dimensions overflow"))?;
        if data.len() != expected {
            return Err(PyValueError::new_err(
                "target residual dimensions are inconsistent",
            ));
        }
        let values = crate::numeric_bytes::decode_f64_bytes(data)?;
        let (norms, maxima) = scaled_residual_norms(
            &values[..size],
            &values[size..size + columns],
            &values[size + columns..],
            rows,
            columns,
        )
        .map_err(PyValueError::new_err)?;
        Ok((
            crate::numeric_bytes::output_bytes(py, &norms)?.into_bound(py),
            crate::numeric_bytes::output_bytes(py, &maxima)?.into_bound(py),
        ))
    }

    #[pyfunction]
    fn targeting_lambert_packed<'py>(
        py: Python<'py>,
        data: &[u8],
        time_of_flight_s: f64,
        mu_km3_s2: f64,
        short_way: bool,
        max_iterations: usize,
        tolerance_s: f64,
    ) -> PyResult<(Bound<'py, PyBytes>, f64, usize, bool)> {
        if data.len() != 6 * 8 {
            return Err(PyValueError::new_err(
                "Lambert endpoints must have three values each",
            ));
        }
        let values: [f64; 6] = std::array::from_fn(|i| {
            f64::from_le_bytes(data[i * 8..(i + 1) * 8].try_into().unwrap())
        });
        let result = solve_lambert(
            values[..3].try_into().unwrap(),
            values[3..].try_into().unwrap(),
            time_of_flight_s,
            mu_km3_s2,
            short_way,
            max_iterations,
            tolerance_s,
        )
        .map_err(PyValueError::new_err)?;
        let output = [
            result.v1[0],
            result.v1[1],
            result.v1[2],
            result.v2[0],
            result.v2[1],
            result.v2[2],
        ];
        Ok((
            crate::numeric_bytes::output_bytes(py, &output)?.into_bound(py),
            result.residual_s,
            result.iterations,
            result.converged,
        ))
    }

    #[pyfunction]
    fn targeting_lambert_batch_packed<'py>(
        py: Python<'py>,
        data: &[u8],
        mu_km3_s2: f64,
        short_way: bool,
        max_iterations: usize,
        tolerance_s: f64,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<(usize, String)>)> {
        if data.len() % (7 * 8) != 0 {
            return Err(PyValueError::new_err(
                "Lambert batch arrays have inconsistent shapes",
            ));
        }
        let count = data.len() / (7 * 8);
        let values = crate::numeric_bytes::decode_f64_bytes(data)?;
        let mut outputs = vec![f64::NAN; count * 8];
        let mut errors = Vec::new();
        for i in 0..count {
            let r1 = values[i * 3..i * 3 + 3].try_into().unwrap();
            let r2 = values[count * 3 + i * 3..count * 3 + i * 3 + 3]
                .try_into()
                .unwrap();
            let output = &mut outputs[i * 8..i * 8 + 8];
            match solve_lambert(
                r1,
                r2,
                values[count * 6 + i],
                mu_km3_s2,
                short_way,
                max_iterations,
                tolerance_s,
            ) {
                Ok(result) => {
                    output[..3].copy_from_slice(&result.v1);
                    output[3..6].copy_from_slice(&result.v2);
                    output[6] = result.residual_s;
                    output[7] = result.iterations as f64 + if result.converged { 0.0 } else { 0.5 };
                }
                Err(error) => errors.push((i, error)),
            }
        }
        Ok((
            crate::numeric_bytes::output_bytes(py, &outputs)?.into_bound(py),
            errors,
        ))
    }

    pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_function(wrap_pyfunction!(
            targeting_scaled_residual_norms_packed,
            module
        )?)?;
        module.add_function(wrap_pyfunction!(targeting_lambert_packed, module)?)?;
        module.add_function(wrap_pyfunction!(targeting_lambert_batch_packed, module)?)?;
        module.add_function(wrap_pyfunction!(targeting_lambert, module)?)?;
        module.add_function(wrap_pyfunction!(targeting_lambert_batch, module)?)?;
        module.add_function(wrap_pyfunction!(targeting_multi_lambert, module)?)?;
        module.add_function(wrap_pyfunction!(targeting_scaled_residual_norms, module)?)?;
        module.add_function(wrap_pyfunction!(
            targeting_finite_difference_jacobian,
            module
        )?)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
pub use python::register;

#[cfg(test)]
mod lambert_tests {
    use super::{solve_lambert, solve_multi_revolution_lambert};

    const MU: f64 = 398600.4418;
    const TAU: f64 = 2.0 * std::f64::consts::PI;

    fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
        left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
    }

    fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
        [
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        ]
    }

    fn norm(value: [f64; 3]) -> f64 {
        dot(value, value).sqrt()
    }

    fn scale(value: [f64; 3], factor: f64) -> [f64; 3] {
        [value[0] * factor, value[1] * factor, value[2] * factor]
    }

    fn sub(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
        [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
    }

    fn first_arrival_and_period(r1: [f64; 3], v1: [f64; 3], r2: [f64; 3]) -> (f64, f64, f64, f64) {
        let r1_norm = norm(r1);
        let h = cross(r1, v1);
        let h_norm = norm(h);
        let h_hat = scale(h, 1.0 / h_norm);
        let eccentricity_vector = sub(scale(cross(v1, h), 1.0 / MU), scale(r1, 1.0 / r1_norm));
        let eccentricity = norm(eccentricity_vector);
        let e_hat = scale(eccentricity_vector, 1.0 / eccentricity);
        let q_hat = cross(h_hat, e_hat);
        let true_anomaly = |position: [f64; 3]| {
            let r_hat = scale(position, 1.0 / norm(position));
            dot(r_hat, q_hat).atan2(dot(r_hat, e_hat)).rem_euclid(TAU)
        };
        let eccentric_anomaly = |true_anomaly: f64| {
            let value = 2.0
                * ((1.0 - eccentricity).sqrt() * (0.5 * true_anomaly).sin())
                    .atan2((1.0 + eccentricity).sqrt() * (0.5 * true_anomaly).cos());
            value.rem_euclid(TAU)
        };
        let mean_anomaly = |true_anomaly: f64| {
            let eccentric_anomaly = eccentric_anomaly(true_anomaly);
            eccentric_anomaly - eccentricity * eccentric_anomaly.sin()
        };
        let specific_energy = 0.5 * dot(v1, v1) - MU / r1_norm;
        let semimajor_axis = -MU / (2.0 * specific_energy);
        let mean_motion = (MU / semimajor_axis.powi(3)).sqrt();
        let first_arrival = (mean_anomaly(true_anomaly(r2)) - mean_anomaly(true_anomaly(r1)))
            .rem_euclid(TAU)
            / mean_motion;
        let period = TAU / mean_motion;
        let semilatus_rectum = h_norm.powi(2) / MU;
        let target_radius_from_conic =
            semilatus_rectum / (1.0 + eccentricity * true_anomaly(r2).cos());
        (
            first_arrival,
            period,
            eccentricity,
            target_radius_from_conic,
        )
    }

    #[test]
    fn zero_revolution_lambert_stays_on_first_stumpff_domain() {
        let r1 = [7000.0, 0.0, 0.0];
        let r2 = [0.0, 8000.0, 0.0];
        let time_of_flight_s = 100_000.0;
        let result = solve_lambert(r1, r2, time_of_flight_s, MU, true, 100, 1.0e-7).unwrap();

        assert!(result.converged, "residual={}", result.residual_s);
        assert!(result.residual_s.abs() < 1.0e-5);
        let (first_arrival, period, eccentricity, target_radius) =
            first_arrival_and_period(r1, result.v1, r2);
        assert!(eccentricity < 1.0, "eccentricity={eccentricity}");
        assert!((target_radius - norm(r2)).abs() < 1.0e-6);
        assert!((first_arrival - time_of_flight_s).abs() < 1.0e-3);
        assert_eq!(((time_of_flight_s - first_arrival) / period).round(), 0.0);
    }

    #[test]
    fn lambert_handles_small_circular_and_fast_long_way_arcs() {
        let angle = 1.0e-4_f64;
        let r1 = [7000.0, 0.0, 0.0];
        let r2 = [7000.0 * angle.cos(), 7000.0 * angle.sin(), 0.0];
        let speed = (MU / 7000.0).sqrt();
        let time = 7000.0 * angle / speed;
        let small = solve_lambert(r1, r2, time, MU, true, 100, 1.0e-10).unwrap();
        assert!(small.converged && (small.v1[1] - speed).abs() < 1.0e-8);
        let fast = solve_lambert(r1, [0.0, 7000.0, 0.0], 200.0, MU, false, 100, 1.0e-10).unwrap();
        assert!(fast.converged && fast.v1[1] < 0.0);
    }

    #[test]
    fn lambert_approaches_one_turn_and_both_sides_of_the_antipode() {
        let r1 = [7000.0, 0.0, 0.0];
        let speed = (MU / 7000.0).sqrt();
        for angle in [
            TAU - 2.0e-7,
            TAU - 1.0e-4,
            TAU / 2.0 - 1.0e-13,
            TAU / 2.0 + 1.0e-13,
        ] {
            let r2 = [7000.0 * angle.cos(), 7000.0 * angle.sin(), 0.0];
            let time = if angle > 4.0 {
                7000.0 * angle / speed
            } else {
                4000.0
            };
            let result = solve_lambert(r1, r2, time, MU, angle < TAU / 2.0, 100, 1.0e-10).unwrap();
            assert!(result.converged && result.v1[1] > 0.0);
            if angle > 4.0 {
                assert!(norm(sub(result.v1, [0.0, speed, 0.0])) < 1.0e-8);
            } else {
                let (arrival, period, _, radius) = first_arrival_and_period(r1, result.v1, r2);
                assert!((arrival - time).abs() < 1.0e-7 && time < period);
                assert!((radius - norm(r2)).abs() < 1.0e-7);
            }
        }
    }

    #[test]
    fn hyperbolic_short_time_and_long_way_branches_remain_available() {
        let r1 = [7000.0, 0.0, 0.0];
        let quarter_turn = [0.0, 7000.0, 0.0];
        let hyperbolic = solve_lambert(r1, quarter_turn, 60.0, MU, true, 100, 1.0e-7).unwrap();
        assert!(hyperbolic.converged);
        assert!(0.5 * dot(hyperbolic.v1, hyperbolic.v1) - MU / norm(r1) > 0.0);

        let angle = 120.0_f64.to_radians();
        let r2 = [7000.0 * angle.cos(), 7000.0 * angle.sin(), 0.0];
        let short_way = solve_lambert(r1, r2, 4000.0, MU, true, 100, 1.0e-7).unwrap();
        let long_way = solve_lambert(r1, r2, 4000.0, MU, false, 100, 1.0e-7).unwrap();
        assert!(short_way.converged && long_way.converged);
        assert!(cross(r1, short_way.v1)[2] > 0.0);
        assert!(cross(r1, long_way.v1)[2] < 0.0);
    }

    #[test]
    fn multi_revolution_lambert_returns_ordered_branches() {
        let result = solve_multi_revolution_lambert(
            [1.0, 0.0, 0.0],
            [0.0, 0.8, 0.6],
            std::f64::consts::TAU * 1.25,
            1,
            1.0,
            true,
            1.0e-12,
        )
        .unwrap();
        assert_eq!(result.branches.len(), 2);
        assert_eq!(result.branches[0].branch, 1);
        assert_eq!(result.branches[1].branch, 2);
        assert!(result.branches[0].phase < result.branches[1].phase);
        assert!(result.minimum_time_s < std::f64::consts::TAU * 1.25);
    }
}
