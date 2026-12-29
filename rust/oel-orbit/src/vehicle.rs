//! Numerical kernels for the optional launch-vehicle and re-entry backends.
//!
//! The surrounding OEL Python code owns atmosphere selection, frames, guidance,
//! event handling, stage objects, and output semantics.  This module only
//! evaluates the small, repeatedly executed scalar/vector kernels.  Units are
//! explicit in the function names and comments: aerodynamic quantities use SI
//! units, while no orbital state is handled here.

const G0_M_S2: f64 = 9.80665;

fn finite(values: &[f64], name: &str) -> Result<(), String> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(format!("{name} must contain only finite values"))
    }
}

fn vec3(values: &[f64], name: &str) -> Result<[f64; 3], String> {
    if values.len() != 3 {
        return Err(format!("{name} must have three values"));
    }
    finite(values, name)?;
    Ok([values[0], values[1], values[2]])
}

fn norm3(value: [f64; 3]) -> f64 {
    value[0].hypot(value[1]).hypot(value[2])
}

fn clamp(value: f64, low: f64, high: f64) -> f64 {
    value.max(low).min(high)
}

fn cross3(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn dcm_from_quaternion_bn(quaternion: &[f64]) -> Result<[[f64; 3]; 3], String> {
    if quaternion.len() != 4 {
        return Err("attitude_quat_bn must have four values".to_owned());
    }
    // Match sim.utils.quaternion.quaternion_to_dcm_bn: malformed or zero
    // quaternions are treated as identity rather than changing the public
    // state-validation contract here.
    let (mut q0, mut q1, mut q2, mut q3) =
        (quaternion[0], quaternion[1], quaternion[2], quaternion[3]);
    let n2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
    if !n2.is_finite() || n2 <= 0.0 || !quaternion.iter().all(|value| value.is_finite()) {
        q0 = 1.0;
        q1 = 0.0;
        q2 = 0.0;
        q3 = 0.0;
    } else if n2 != 1.0 {
        let norm = n2.sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            q0 = 1.0;
            q1 = 0.0;
            q2 = 0.0;
            q3 = 0.0;
        } else {
            q0 /= norm;
            q1 /= norm;
            q2 /= norm;
            q3 /= norm;
        }
    }
    Ok([
        [
            1.0 - 2.0 * (q2 * q2 + q3 * q3),
            2.0 * (q1 * q2 + q0 * q3),
            2.0 * (q1 * q3 - q0 * q2),
        ],
        [
            2.0 * (q1 * q2 - q0 * q3),
            1.0 - 2.0 * (q1 * q1 + q3 * q3),
            2.0 * (q2 * q3 + q0 * q1),
        ],
        [
            2.0 * (q1 * q3 + q0 * q2),
            2.0 * (q2 * q3 - q0 * q1),
            1.0 - 2.0 * (q1 * q1 + q2 * q2),
        ],
    ])
}

fn matrix_vector(matrix: [[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
    [
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    ]
}

fn transpose_matrix_vector(matrix: [[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
    [
        matrix[0][0] * vector[0] + matrix[1][0] * vector[1] + matrix[2][0] * vector[2],
        matrix[0][1] * vector[0] + matrix[1][1] * vector[1] + matrix[2][1] * vector[2],
        matrix[0][2] * vector[0] + matrix[1][2] * vector[1] + matrix[2][2] * vector[2],
    ]
}

fn interpolation_cell(axis: &[f64], value: f64, name: &str) -> Result<(usize, f64), String> {
    if axis.len() < 2
        || !axis.iter().all(|item| item.is_finite())
        || axis.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err(format!(
            "{name} must be a finite increasing axis with at least two knots"
        ));
    }
    if !value.is_finite() || value < axis[0] || value > axis[axis.len() - 1] {
        return Err(format!("Out of coefficient domain: {name}={value}"));
    }
    // The Python lookup uses searchsorted(..., side="right") and clamps the
    // upper endpoint to the final cell.
    let mut index = 0usize;
    while index + 2 < axis.len() && value >= axis[index + 1] {
        index += 1;
    }
    let weight = (value - axis[index]) / (axis[index + 1] - axis[index]);
    Ok((index, weight))
}

/// Evaluate a four-dimensional coefficient table and convert coefficients to loads.
#[allow(clippy::too_many_arguments)]
pub fn table_aero_loads(
    relative_velocity_eci_km_s: &[f64],
    attitude_quat_bn: &[f64],
    density_kg_m3: f64,
    speed_m_s: f64,
    sound_speed_m_s: f64,
    pressure_pa: f64,
    area_m2: f64,
    lengths: &[f64],
    reference_body_m: &[f64],
    control: &[f64],
    damping: &[f64],
    surface_rad: &[f64],
    angular_rate_body_rad_s: &[f64],
    center_body_m: &[f64],
    alpha_axis: &[f64],
    beta_axis: &[f64],
    mach_axis: &[f64],
    kn_axis: &[f64],
    coefficients: &[f64],
) -> Result<Vec<f64>, String> {
    let velocity = vec3(relative_velocity_eci_km_s, "relative_velocity_eci_km_s")?;
    let lengths = vec3(lengths, "lengths")?;
    let reference = vec3(reference_body_m, "reference_body_m")?;
    let damping = vec3(damping, "damping")?;
    let surface = vec3(surface_rad, "surface_rad")?;
    let angular_rate = vec3(angular_rate_body_rad_s, "angular_rate_body_rad_s")?;
    let center = vec3(center_body_m, "center_body_m")?;
    if control.len() != 9 {
        return Err("control must contain nine values".to_owned());
    }
    finite(control, "control")?;
    finite(
        &[
            density_kg_m3,
            speed_m_s,
            sound_speed_m_s,
            pressure_pa,
            area_m2,
        ],
        "table aerodynamic inputs",
    )?;
    if density_kg_m3 < 0.0 || speed_m_s < 0.0 || sound_speed_m_s <= 0.0 || area_m2 <= 0.0 {
        return Err("invalid table aerodynamic inputs".to_owned());
    }
    let shape = [
        alpha_axis.len(),
        beta_axis.len(),
        mach_axis.len(),
        kn_axis.len(),
    ];
    let knot_count = shape
        .iter()
        .try_fold(1usize, |product, size| product.checked_mul(*size))
        .ok_or_else(|| "coefficient table shape overflows usize".to_owned())?;
    if knot_count > 1_000_000 || coefficients.len() != knot_count * 6 {
        return Err("coefficient table has an invalid size".to_owned());
    }
    finite(coefficients, "coefficients")?;
    let body = dcm_from_quaternion_bn(attitude_quat_bn)?;
    if speed_m_s == 0.0 || density_kg_m3 == 0.0 {
        return Ok(vec![0.0; 35]);
    }
    let wind = [
        velocity[0] * 1000.0 / speed_m_s,
        velocity[1] * 1000.0 / speed_m_s,
        velocity[2] * 1000.0 / speed_m_s,
    ];
    let body_wind = matrix_vector(body, wind);
    let alpha = (-body_wind[2]).atan2(body_wind[0]);
    let beta = body_wind[1].clamp(-1.0, 1.0).asin();
    let alpha_deg = alpha.to_degrees();
    let beta_deg = beta.to_degrees();
    let mach = speed_m_s / sound_speed_m_s;
    let log10_kn = (8.0e-8_f64).log10() - density_kg_m3.log10() - lengths[1].log10();
    let (alpha_cell, alpha_weight) = interpolation_cell(alpha_axis, alpha_deg, "alpha_deg")?;
    let (beta_cell, beta_weight) = interpolation_cell(beta_axis, beta_deg, "beta_deg")?;
    let (mach_cell, mach_weight) = interpolation_cell(mach_axis, mach, "mach")?;
    let (kn_cell, kn_weight) = interpolation_cell(kn_axis, log10_kn, "log10_kn")?;
    let weights = [alpha_weight, beta_weight, mach_weight, kn_weight];
    let cells = [alpha_cell, beta_cell, mach_cell, kn_cell];
    let mut coefficient = [0.0; 6];
    for corner in 0..16usize {
        let mut index = 0usize;
        let mut weight = 1.0;
        for axis in 0..4usize {
            let upper = (corner >> axis) & 1 == 1;
            let knot = cells[axis] + if upper { 1 } else { 0 };
            index = index * shape[axis] + knot;
            weight *= if upper {
                weights[axis]
            } else {
                1.0 - weights[axis]
            };
        }
        let base = index * 6;
        for component in 0..6usize {
            coefficient[component] += weight * coefficients[base + component];
        }
    }
    let normal = transpose_matrix_vector(body, [alpha.sin(), 0.0, alpha.cos()]);
    let scale = pressure_pa * area_m2;
    let lift = [
        scale * coefficient[0] * normal[0],
        scale * coefficient[0] * normal[1],
        scale * coefficient[0] * normal[2],
    ];
    let drag = [
        -scale * coefficient[1] * wind[0],
        -scale * coefficient[1] * wind[1],
        -scale * coefficient[1] * wind[2],
    ];
    let side = cross3(normal, wind);
    let force = [
        lift[0] + drag[0] + scale * coefficient[2] * side[0],
        lift[1] + drag[1] + scale * coefficient[2] * side[1],
        lift[2] + drag[2] + scale * coefficient[2] * side[2],
    ];
    let mut control_jacobian = [0.0; 9];
    for row in 0..3usize {
        for column in 0..3usize {
            control_jacobian[row * 3 + column] = scale * lengths[row] * control[row * 3 + column];
        }
    }
    for row in 0..3usize {
        coefficient[3 + row] += control[row * 3] * surface[0]
            + control[row * 3 + 1] * surface[1]
            + control[row * 3 + 2] * surface[2]
            + damping[row] * lengths[row] * angular_rate[row] / (2.0 * speed_m_s);
    }
    let body_force = matrix_vector(body, force);
    let offset = [
        reference[0] - center[0],
        reference[1] - center[1],
        reference[2] - center[2],
    ];
    let offset_moment = cross3(offset, body_force);
    let moment = [
        scale * lengths[0] * coefficient[3] + offset_moment[0],
        scale * lengths[1] * coefficient[4] + offset_moment[1],
        scale * lengths[2] * coefficient[5] + offset_moment[2],
    ];
    let mut result = Vec::with_capacity(35);
    result.extend_from_slice(&force);
    result.extend_from_slice(&moment);
    result.extend_from_slice(&control_jacobian);
    result.extend_from_slice(&[alpha_deg, beta_deg, mach, log10_kn, pressure_pa]);
    result.extend_from_slice(&coefficient);
    result.extend_from_slice(&lift);
    result.extend_from_slice(&drag);
    result.extend_from_slice(&wind);
    Ok(result)
}

/// Evaluate Sutton-Graves heat flux in W/m2.
pub fn sutton_graves_heat_rate_w_m2(
    density_kg_m3: f64,
    speed_m_s: f64,
    nose_radius_m: f64,
    coefficient: f64,
) -> Result<f64, String> {
    finite(
        &[density_kg_m3, speed_m_s, nose_radius_m, coefficient],
        "Sutton-Graves inputs",
    )?;
    let rho = density_kg_m3.max(0.0);
    let radius = nose_radius_m.max(1.0e-9);
    Ok(coefficient * (rho / radius).sqrt() * speed_m_s.max(0.0).powi(3))
}

/// Compute the canonical rocket aerodynamic state.
///
/// The returned row is `[rho, pressure, temperature, sound_speed, q, speed,
/// mach, alpha, beta]`, matching the fields of `RocketAeroState` in Python.
pub fn aero_state(
    rho_kg_m3: f64,
    pressure_pa: f64,
    temperature_k: f64,
    sound_speed_m_s: f64,
    v_rel_body_m_s: &[f64],
    alpha_limit_deg: f64,
    beta_limit_deg: f64,
) -> Result<[f64; 9], String> {
    finite(
        &[
            rho_kg_m3,
            pressure_pa,
            temperature_k,
            sound_speed_m_s,
            alpha_limit_deg,
            beta_limit_deg,
        ],
        "aerodynamic inputs",
    )?;
    let velocity = vec3(v_rel_body_m_s, "v_rel_body_m_s")?;
    let speed = norm3(velocity);
    let q = 0.5 * rho_kg_m3 * speed * speed;
    let (mut alpha, mut beta, mut mach) = (0.0, 0.0, 0.0);
    if speed > 1.0e-12 {
        alpha = velocity[2].atan2(velocity[0].max(1.0e-12));
        beta = (velocity[1] / speed).clamp(-1.0, 1.0).asin();
        mach = speed / sound_speed_m_s.max(1.0e-6);
    }
    let alpha_limit = alpha_limit_deg.to_radians();
    let beta_limit = beta_limit_deg.to_radians();
    alpha = clamp(alpha, -alpha_limit, alpha_limit);
    beta = clamp(beta, -beta_limit, beta_limit);
    Ok([
        rho_kg_m3.max(0.0),
        pressure_pa.max(0.0),
        temperature_k.max(1.0),
        sound_speed_m_s.max(1.0e-3),
        q.max(0.0),
        speed.max(0.0),
        mach.max(0.0),
        alpha,
        beta,
    ])
}

/// Evaluate the rocket coefficient and load model.
///
/// The returned row is `[force(3), moment(3), force_coeff(3),
/// moment_coeff(3), cd]`, all in the same SI units as the Python model.
pub fn aero_loads(
    v_rel_body_m_s: &[f64],
    atmosphere: &[f64],
    enabled: bool,
    reference_area_m2: f64,
    reference_length_m: f64,
    cp_offset_body_m: &[f64],
    cd_base: f64,
    cd_alpha2: f64,
    cd_supersonic: f64,
    transonic_peak_cd: f64,
    transonic_mach: f64,
    transonic_width: f64,
    cl_alpha_per_rad: f64,
    cy_beta_per_rad: f64,
    cm_alpha_per_rad: f64,
    cn_beta_per_rad: f64,
    cl_roll_per_rad: f64,
) -> Result<[f64; 13], String> {
    if atmosphere.len() != 9 {
        return Err("atmosphere must contain nine values".to_owned());
    }
    finite(atmosphere, "atmosphere")?;
    finite(
        &[
            reference_area_m2,
            reference_length_m,
            cd_base,
            cd_alpha2,
            cd_supersonic,
            transonic_peak_cd,
            transonic_mach,
            transonic_width,
            cl_alpha_per_rad,
            cy_beta_per_rad,
            cm_alpha_per_rad,
            cn_beta_per_rad,
            cl_roll_per_rad,
        ],
        "aerodynamic coefficients",
    )?;
    let velocity = vec3(v_rel_body_m_s, "v_rel_body_m_s")?;
    let cp_offset = vec3(cp_offset_body_m, "cp_offset_body_m")?;
    let q = atmosphere[4];
    let mach = atmosphere[6];
    let alpha = atmosphere[7];
    let beta = atmosphere[8];
    if !enabled || q <= 0.0 {
        return Ok([0.0; 13]);
    }
    let m = mach.max(0.0);
    let cd_m = if m <= 1.0 {
        cd_base
    } else {
        cd_base + (cd_supersonic - cd_base) * (1.0 - (-(m - 1.0)).exp())
    };
    let width = transonic_width.max(1.0e-3);
    let bump = transonic_peak_cd * (-0.5 * ((m - transonic_mach) / width).powi(2)).exp();
    let cd = (cd_m + bump + cd_alpha2 * alpha * alpha).max(0.0);
    let speed = norm3(velocity);
    let flow_hat = if speed <= 1.0e-12 {
        [0.0; 3]
    } else {
        [
            velocity[0] / speed,
            velocity[1] / speed,
            velocity[2] / speed,
        ]
    };
    let cl = cl_alpha_per_rad * alpha;
    let cy = -cy_beta_per_rad * beta;
    let coeff_force = [
        -cd * flow_hat[0],
        -cd * flow_hat[1] + cy,
        -cd * flow_hat[2] - cl,
    ];
    let force = [
        q * reference_area_m2 * coeff_force[0],
        q * reference_area_m2 * coeff_force[1],
        q * reference_area_m2 * coeff_force[2],
    ];
    let coeff_moment = [
        cl_roll_per_rad * beta,
        cm_alpha_per_rad * alpha,
        cn_beta_per_rad * beta,
    ];
    let moment_coeff = q * reference_area_m2 * reference_length_m;
    let moment_base = [
        moment_coeff * coeff_moment[0],
        moment_coeff * coeff_moment[1],
        moment_coeff * coeff_moment[2],
    ];
    let offset_moment = [
        cp_offset[1] * force[2] - cp_offset[2] * force[1],
        cp_offset[2] * force[0] - cp_offset[0] * force[2],
        cp_offset[0] * force[1] - cp_offset[1] * force[0],
    ];
    let moment = [
        moment_base[0] + offset_moment[0],
        moment_base[1] + offset_moment[1],
        moment_base[2] + offset_moment[2],
    ];
    let mut result = [0.0; 13];
    result[0..3].copy_from_slice(&force);
    result[3..6].copy_from_slice(&moment);
    result[6..9].copy_from_slice(&coeff_force);
    result[9..12].copy_from_slice(&coeff_moment);
    result[12] = cd;
    Ok(result)
}

/// Interpolate stage thrust and specific impulse between sea-level and vacuum.
pub fn stage_engine_perf(
    pressure_pa: f64,
    sea_level_thrust_n: f64,
    vacuum_thrust_n: f64,
    sea_level_isp_s: f64,
    vacuum_isp_s: f64,
) -> Result<[f64; 2], String> {
    finite(
        &[
            pressure_pa,
            sea_level_thrust_n,
            vacuum_thrust_n,
            sea_level_isp_s,
            vacuum_isp_s,
        ],
        "stage performance inputs",
    )?;
    let p = clamp(pressure_pa, 0.0, 101325.0);
    let sea_weight = p / 101325.0;
    let vacuum_weight = 1.0 - sea_weight;
    let thrust = (sea_weight * sea_level_thrust_n + vacuum_weight * vacuum_thrust_n).max(0.0);
    let isp = (sea_weight * sea_level_isp_s + vacuum_weight * vacuum_isp_s).max(1.0e-9);
    Ok([thrust, isp])
}

/// Advance the propellant and mass portion of one rocket engine interval.
///
/// The row is `[thrust_n, isp_s, dm_prop_kg, burn_fraction, mass_for_thrust_kg,
/// remaining_prop_kg, remaining_mass_kg]`.  Dry-stage separation is deliberately
/// left to Python's event/state owner.
pub fn propellant_step(
    propellant_left_kg: f64,
    throttle: f64,
    pressure_pa: f64,
    dt_s: f64,
    mass_start_kg: f64,
    sea_level_thrust_n: f64,
    vacuum_thrust_n: f64,
    sea_level_isp_s: f64,
    vacuum_isp_s: f64,
) -> Result<[f64; 7], String> {
    finite(
        &[
            propellant_left_kg,
            throttle,
            pressure_pa,
            dt_s,
            mass_start_kg,
            sea_level_thrust_n,
            vacuum_thrust_n,
            sea_level_isp_s,
            vacuum_isp_s,
        ],
        "propellant-step inputs",
    )?;
    if propellant_left_kg < 0.0 || dt_s < 0.0 {
        return Err("propellant_left_kg and dt_s must be nonnegative".to_owned());
    }
    let perf = stage_engine_perf(
        pressure_pa,
        sea_level_thrust_n,
        vacuum_thrust_n,
        sea_level_isp_s,
        vacuum_isp_s,
    )?;
    let throttle = clamp(throttle, 0.0, 1.0);
    let full_thrust = throttle * perf[0];
    let mdot = full_thrust / (perf[1] * G0_M_S2).max(1.0e-9);
    let full_dm = mdot * dt_s;
    let dm = propellant_left_kg.min(full_dm);
    let burn_fraction = if full_dm <= 0.0 { 0.0 } else { dm / full_dm };
    let thrust = full_thrust * burn_fraction;
    let mass_for_thrust = (mass_start_kg - 0.5 * dm).max(1.0e-9);
    Ok([
        thrust,
        perf[1],
        dm,
        burn_fraction,
        mass_for_thrust,
        propellant_left_kg - dm,
        (mass_start_kg - dm).max(0.0),
    ])
}

/// Evaluate the scalar re-entry loads and trapezoidal heat accumulation.
///
/// The row is `[dynamic_pressure_pa, drag_decel_m_s2, lift_accel_m_s2,
/// lift_to_drag, g_load, heat_rate_w_m2, heat_load_j_m2]`.
pub fn reentry_metrics(
    density_kg_m3: f64,
    speed_m_s: f64,
    mass_kg: f64,
    drag_area_m2: f64,
    cd: f64,
    lift_area_m2: f64,
    cl: f64,
    nose_radius_m: f64,
    coefficient: f64,
    dt_s: f64,
    previous_heat_load_j_m2: f64,
    previous_heat_rate_w_m2: f64,
) -> Result<[f64; 7], String> {
    finite(
        &[
            density_kg_m3,
            speed_m_s,
            mass_kg,
            drag_area_m2,
            cd,
            lift_area_m2,
            cl,
            nose_radius_m,
            coefficient,
            dt_s,
            previous_heat_load_j_m2,
        ],
        "re-entry inputs",
    )?;
    if !previous_heat_rate_w_m2.is_nan() && !previous_heat_rate_w_m2.is_finite() {
        return Err("previous_heat_rate_w_m2 must be finite or NaN".to_owned());
    }
    let rho = density_kg_m3.max(0.0);
    let speed = speed_m_s.max(0.0);
    let q = 0.5 * rho * speed * speed;
    let mass = mass_kg.max(1.0e-12);
    let drag = q * cd.max(0.0) * drag_area_m2.max(0.0) / mass;
    let lift = q * lift_area_m2.max(0.0) * cl.abs() / mass;
    let lift_to_drag = if drag <= 0.0 { f64::NAN } else { lift / drag };
    let heat_rate = coefficient * (rho / nose_radius_m.max(1.0e-9)).sqrt() * speed.powi(3);
    let prior_rate = if previous_heat_rate_w_m2.is_nan() {
        heat_rate
    } else {
        previous_heat_rate_w_m2.max(0.0)
    };
    let heat_load =
        previous_heat_load_j_m2.max(0.0) + dt_s.max(0.0) * 0.5 * (prior_rate + heat_rate.max(0.0));
    Ok([
        q,
        drag,
        lift,
        lift_to_drag,
        (drag.hypot(lift) / G0_M_S2),
        heat_rate,
        heat_load,
    ])
}

#[cfg(feature = "python")]
mod python {
    use super::{
        aero_loads as compute_aero_loads, aero_state as compute_aero_state,
        propellant_step as compute_propellant_step, reentry_metrics as compute_reentry_metrics,
        stage_engine_perf as compute_stage_engine_perf,
        sutton_graves_heat_rate_w_m2 as compute_sutton_graves_heat_rate_w_m2,
        table_aero_loads as compute_table_aero_loads,
    };
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[pyfunction]
    fn rocket_aero_state(
        rho_kg_m3: f64,
        pressure_pa: f64,
        temperature_k: f64,
        sound_speed_m_s: f64,
        v_rel_body_m_s: Vec<f64>,
        alpha_limit_deg: f64,
        beta_limit_deg: f64,
    ) -> PyResult<Vec<f64>> {
        compute_aero_state(
            rho_kg_m3,
            pressure_pa,
            temperature_k,
            sound_speed_m_s,
            &v_rel_body_m_s,
            alpha_limit_deg,
            beta_limit_deg,
        )
        .map(|values| values.to_vec())
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn rocket_aero_loads(
        v_rel_body_m_s: Vec<f64>,
        atmosphere: Vec<f64>,
        enabled: bool,
        reference_area_m2: f64,
        reference_length_m: f64,
        cp_offset_body_m: Vec<f64>,
        cd_base: f64,
        cd_alpha2: f64,
        cd_supersonic: f64,
        transonic_peak_cd: f64,
        transonic_mach: f64,
        transonic_width: f64,
        cl_alpha_per_rad: f64,
        cy_beta_per_rad: f64,
        cm_alpha_per_rad: f64,
        cn_beta_per_rad: f64,
        cl_roll_per_rad: f64,
    ) -> PyResult<Vec<f64>> {
        compute_aero_loads(
            &v_rel_body_m_s,
            &atmosphere,
            enabled,
            reference_area_m2,
            reference_length_m,
            &cp_offset_body_m,
            cd_base,
            cd_alpha2,
            cd_supersonic,
            transonic_peak_cd,
            transonic_mach,
            transonic_width,
            cl_alpha_per_rad,
            cy_beta_per_rad,
            cm_alpha_per_rad,
            cn_beta_per_rad,
            cl_roll_per_rad,
        )
        .map(|values| values.to_vec())
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn rocket_stage_engine_perf(
        pressure_pa: f64,
        sea_level_thrust_n: f64,
        vacuum_thrust_n: f64,
        sea_level_isp_s: f64,
        vacuum_isp_s: f64,
    ) -> PyResult<Vec<f64>> {
        compute_stage_engine_perf(
            pressure_pa,
            sea_level_thrust_n,
            vacuum_thrust_n,
            sea_level_isp_s,
            vacuum_isp_s,
        )
        .map(|values| values.to_vec())
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn rocket_propellant_step(
        propellant_left_kg: f64,
        throttle: f64,
        pressure_pa: f64,
        dt_s: f64,
        mass_start_kg: f64,
        sea_level_thrust_n: f64,
        vacuum_thrust_n: f64,
        sea_level_isp_s: f64,
        vacuum_isp_s: f64,
    ) -> PyResult<Vec<f64>> {
        compute_propellant_step(
            propellant_left_kg,
            throttle,
            pressure_pa,
            dt_s,
            mass_start_kg,
            sea_level_thrust_n,
            vacuum_thrust_n,
            sea_level_isp_s,
            vacuum_isp_s,
        )
        .map(|values| values.to_vec())
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn reentry_metrics(
        density_kg_m3: f64,
        speed_m_s: f64,
        mass_kg: f64,
        drag_area_m2: f64,
        cd: f64,
        lift_area_m2: f64,
        cl: f64,
        nose_radius_m: f64,
        coefficient: f64,
        dt_s: f64,
        previous_heat_load_j_m2: f64,
        previous_heat_rate_w_m2: f64,
    ) -> PyResult<Vec<f64>> {
        compute_reentry_metrics(
            density_kg_m3,
            speed_m_s,
            mass_kg,
            drag_area_m2,
            cd,
            lift_area_m2,
            cl,
            nose_radius_m,
            coefficient,
            dt_s,
            previous_heat_load_j_m2,
            previous_heat_rate_w_m2,
        )
        .map(|values| values.to_vec())
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        relative_velocity_eci_km_s, attitude_quat_bn, density_kg_m3, speed_m_s,
        sound_speed_m_s, pressure_pa, area_m2, lengths, reference_body_m, control,
        damping, surface_rad, angular_rate_body_rad_s, center_body_m, alpha_axis,
        beta_axis, mach_axis, kn_axis, coefficients, *, packed_f64_le=false
    ))]
    fn rocket_table_aero_loads(
        relative_velocity_eci_km_s: Vec<f64>,
        attitude_quat_bn: Vec<f64>,
        density_kg_m3: f64,
        speed_m_s: f64,
        sound_speed_m_s: f64,
        pressure_pa: f64,
        area_m2: f64,
        lengths: Vec<f64>,
        reference_body_m: Vec<f64>,
        control: Vec<f64>,
        damping: Vec<f64>,
        surface_rad: Vec<f64>,
        angular_rate_body_rad_s: Vec<f64>,
        center_body_m: Vec<f64>,
        alpha_axis: Vec<f64>,
        beta_axis: Vec<f64>,
        mach_axis: Vec<f64>,
        kn_axis: Vec<f64>,
        coefficients: &Bound<'_, PyAny>,
        packed_f64_le: bool,
    ) -> PyResult<Vec<f64>> {
        // A bare bytes object was already valid as a sequence of integers.
        // Only decode packed values when the caller explicitly opts in.
        let coefficients = if packed_f64_le {
            let bytes = coefficients.cast::<pyo3::types::PyBytes>()?;
            crate::numeric_bytes::decode_f64_bytes(bytes.as_bytes())?
        } else {
            std::borrow::Cow::Owned(coefficients.extract::<Vec<f64>>()?)
        };
        compute_table_aero_loads(
            &relative_velocity_eci_km_s,
            &attitude_quat_bn,
            density_kg_m3,
            speed_m_s,
            sound_speed_m_s,
            pressure_pa,
            area_m2,
            &lengths,
            &reference_body_m,
            &control,
            &damping,
            &surface_rad,
            &angular_rate_body_rad_s,
            &center_body_m,
            &alpha_axis,
            &beta_axis,
            &mach_axis,
            &kn_axis,
            &coefficients,
        )
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn sutton_graves_heat_rate_w_m2(
        density_kg_m3: f64,
        speed_m_s: f64,
        nose_radius_m: f64,
        coefficient: f64,
    ) -> PyResult<f64> {
        compute_sutton_graves_heat_rate_w_m2(density_kg_m3, speed_m_s, nose_radius_m, coefficient)
            .map_err(PyValueError::new_err)
    }

    pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_function(wrap_pyfunction!(rocket_aero_state, module)?)?;
        module.add_function(wrap_pyfunction!(rocket_aero_loads, module)?)?;
        module.add_function(wrap_pyfunction!(rocket_stage_engine_perf, module)?)?;
        module.add_function(wrap_pyfunction!(rocket_propellant_step, module)?)?;
        module.add_function(wrap_pyfunction!(reentry_metrics, module)?)?;
        module.add("ROCKET_TABLE_F64_LE", true)?;
        module.add_function(wrap_pyfunction!(rocket_table_aero_loads, module)?)?;
        module.add_function(wrap_pyfunction!(sutton_graves_heat_rate_w_m2, module)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        aero_loads, aero_state, propellant_step, reentry_metrics, stage_engine_perf,
        sutton_graves_heat_rate_w_m2, table_aero_loads,
    };

    #[test]
    fn aero_zero_flow_is_finite_and_zero_load() {
        let state = aero_state(1.0, 101325.0, 288.15, 340.0, &[0.0; 3], 20.0, 20.0).unwrap();
        assert_eq!(state[4], 0.0);
        let loads = aero_loads(
            &[0.0; 3], &state, true, 10.0, 30.0, &[0.0; 3], 0.2, 0.1, 0.28, 0.22, 1.0, 0.22, 0.15,
            0.15, -0.02, -0.02, -0.01,
        )
        .unwrap();
        assert!(loads.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn stage_and_propellant_are_monotonic() {
        let perf = stage_engine_perf(0.0, 100.0, 120.0, 250.0, 300.0).unwrap();
        assert_eq!(perf, [120.0, 300.0]);
        let step = propellant_step(10.0, 1.0, 0.0, 1.0, 100.0, 100.0, 120.0, 250.0, 300.0).unwrap();
        assert!(step[2] > 0.0 && step[5] < 10.0 && step[6] < 100.0);
    }

    #[test]
    fn reentry_heat_load_accumulates() {
        let first = reentry_metrics(
            1.0,
            1000.0,
            100.0,
            2.0,
            2.0,
            2.0,
            0.2,
            0.5,
            1.83e-4,
            1.0,
            0.0,
            f64::NAN,
        )
        .unwrap();
        let second = reentry_metrics(
            1.0, 1000.0, 100.0, 2.0, 2.0, 2.0, 0.2, 0.5, 1.83e-4, 1.0, first[6], first[5],
        )
        .unwrap();
        assert!(second[6] > first[6]);
    }

    #[test]
    fn table_aero_loads_interpolates_and_converts_coefficients() {
        let leaf = [1.0, 0.5, 0.1, 0.2, 0.3, 0.4];
        let coefficients = leaf.repeat(16);
        let result = table_aero_loads(
            &[1.0, 0.0, 0.0],
            &[1.0, 0.0, 0.0, 0.0],
            1.0e-5,
            1000.0,
            100.0,
            5.0,
            2.0,
            &[1.0, 1.0, 1.0],
            &[0.0, 0.0, 0.0],
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[-10.0, 10.0],
            &[-1.0, 1.0],
            &[0.0, 20.0],
            &[-12.0, 1.0],
            &coefficients,
        )
        .unwrap();
        assert_eq!(result.len(), 35);
        for (actual, expected) in result[0..3].iter().zip([-5.0, 1.0, 10.0]) {
            assert!((*actual - expected).abs() < 1.0e-12);
        }
        for (actual, expected) in result[3..6].iter().zip([2.0, 3.0, 4.0]) {
            assert!((*actual - expected).abs() < 1.0e-12);
        }
        for (actual, expected) in result[15..18].iter().zip([0.0, 0.0, 10.0]) {
            assert!((*actual - expected).abs() < 1.0e-12);
        }
        assert!((result[18] - (8.0e-8_f64 / 1.0e-5).log10()).abs() < 1.0e-14);
        assert!((result[19] - 5.0).abs() < 1.0e-12);
        for (actual, expected) in result[20..26].iter().zip(leaf) {
            assert!((*actual - expected).abs() < 1.0e-12);
        }
    }

    #[test]
    fn sutton_graves_kernel_matches_reference_formula() {
        let value = sutton_graves_heat_rate_w_m2(1.0e-5, 7500.0, 0.5, 1.83e-4).unwrap();
        let expected = 1.83e-4 * (1.0e-5_f64 / 0.5).sqrt() * 7500.0_f64.powi(3);
        assert!((value - expected).abs() <= 1.0e-12 * expected.abs());
    }
}

#[cfg(feature = "python")]
pub use python::register;
