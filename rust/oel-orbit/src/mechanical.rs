//! Fused point-mass orbit and rigid attitude stepping for the maintained
//! mechanical model. Gravity-gradient torque uses the same translational
//! midpoint and attitude substep ordering as OrbitalAttitudeDynamics.

use crate::{attitude, OrbitParameters, State};

const MIN_MECHANICAL_SUBSTEP_S: f64 = 1e-9;
const MAX_MECHANICAL_SUBSTEPS: f64 = 1_000_000.0;

pub struct MechanicalContext {
    pub mu: f64,
    pub inertia: [[f64; 3]; 3],
    pub gravity_gradient: bool,
    pub magnetic_enabled: bool,
    pub magnetic_dipole: [f64; 3],
    pub magnetic_field: [f64; 3],
    pub magnetic_field_provided: bool,
}

// Docking owns a synchronized two-body state rather than two independent
// object histories.  Keep the pair and mated kernels next to the maintained
// mechanical owner so both paths use the same rigid-body derivative and
// guardrail implementation as ordinary spacecraft dynamics.
type DockingPairState = [f64; 26];
type DockingMatedState = [f64; 13];
type DockingMatrix = [[f64; 3]; 3];

#[derive(Clone, Copy)]
pub struct DockingPairContext {
    pub mu: f64,
    pub masses: [f64; 2],
    pub inertias: [DockingMatrix; 2],
}

#[derive(Clone, Copy)]
pub struct DockingMatedContext {
    pub mu: f64,
    pub masses: [f64; 2],
    /// Object offsets expressed in the reference composite body frame.
    pub offsets_m: [[f64; 3]; 2],
    /// Object-body to reference-body rotation matrices.
    pub body_axes: [DockingMatrix; 2],
    pub inertia: DockingMatrix,
}

fn docking_transpose(matrix: DockingMatrix) -> DockingMatrix {
    std::array::from_fn(|row| std::array::from_fn(|column| matrix[column][row]))
}

fn docking_mat_mul(left: DockingMatrix, right: DockingMatrix) -> DockingMatrix {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            (0..3).map(|index| left[row][index] * right[index][column]).sum()
        })
    })
}

fn docking_mat_vec(matrix: DockingMatrix, value: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|row| {
        (0..3).map(|column| matrix[row][column] * value[column]).sum()
    })
}

fn docking_row_mat(value: [f64; 3], matrix: DockingMatrix) -> [f64; 3] {
    std::array::from_fn(|column| {
        (0..3).map(|row| value[row] * matrix[row][column]).sum()
    })
}

fn docking_cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn docking_dot(value: [f64; 3], other: [f64; 3]) -> f64 {
    value[0] * other[0] + value[1] * other[1] + value[2] * other[2]
}

fn docking_add(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|index| left[index] + right[index])
}

fn docking_scale(value: [f64; 3], scale: f64) -> [f64; 3] {
    std::array::from_fn(|index| value[index] * scale)
}

fn docking_identity() -> DockingMatrix {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn docking_solve3(matrix: DockingMatrix, rhs: [f64; 3]) -> Option<[f64; 3]> {
    let determinant = matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]);
    if !determinant.is_finite() || determinant == 0.0 {
        return None;
    }
    let mut result = [0.0; 3];
    for column in 0..3 {
        let mut replaced = matrix;
        for row in 0..3 {
            replaced[row][column] = rhs[row];
        }
        let numerator = replaced[0][0]
            * (replaced[1][1] * replaced[2][2] - replaced[1][2] * replaced[2][1])
            - replaced[0][1]
                * (replaced[1][0] * replaced[2][2] - replaced[1][2] * replaced[2][0])
            + replaced[0][2]
                * (replaced[1][0] * replaced[2][1] - replaced[1][1] * replaced[2][0]);
        result[column] = numerator / determinant;
    }
    Some(result)
}

fn docking_validate_pair_context(context: DockingPairContext) -> Result<(), String> {
    if !context.mu.is_finite() || context.mu <= 0.0 {
        return Err("docking mu must be finite and positive".to_string());
    }
    if !context.masses.iter().all(|mass| mass.is_finite() && *mass > 0.0) {
        return Err("docking masses must be finite and positive".to_string());
    }
    if !context
        .inertias
        .iter()
        .flatten()
        .flatten()
        .all(|value| value.is_finite())
    {
        return Err("docking inertias must be finite".to_string());
    }
    Ok(())
}

fn docking_pair_derivative(
    context: DockingPairContext,
    stage: DockingPairState,
    wrench: [f64; 12],
) -> Result<(DockingPairState, [i64; 6]), String> {
    if !stage.iter().all(|value| value.is_finite()) || !wrench.iter().all(|value| value.is_finite()) {
        return Err("docking stage and wrench must be finite".to_string());
    }
    let mut derivative = [0.0; 26];
    let mut counts = [0_i64; 6];
    for object in 0..2 {
        let offset = object * 13;
        let position: [f64; 3] = stage[offset..offset + 3].try_into().unwrap();
        let radius2 = docking_dot(position, position);
        if !radius2.is_finite() || radius2 <= 0.0 {
            return Err("docking position must be finite and nonzero".to_string());
        }
        let radius = radius2.sqrt();
        let gravity = docking_scale(position, -context.mu / (radius * radius2));
        let force = [wrench[object * 3], wrench[object * 3 + 1], wrench[object * 3 + 2]];
        let applied = docking_scale(force, 1.0 / context.masses[object] / 1000.0);
        let acceleration = docking_add(gravity, applied);
        derivative[offset..offset + 3].copy_from_slice(&stage[offset + 3..offset + 6]);
        derivative[offset + 3..offset + 6].copy_from_slice(&acceleration);
        let quaternion: [f64; 4] = stage[offset + 6..offset + 10].try_into().unwrap();
        let omega: [f64; 3] = stage[offset + 10..offset + 13].try_into().unwrap();
        let torque: [f64; 3] = [
            wrench[6 + object * 3],
            wrench[6 + object * 3 + 1],
            wrench[6 + object * 3 + 2],
        ];
        let (q_dot, omega_dot, stats) =
            attitude::rigid_body_derivatives(quaternion, omega, context.inertias[object], torque);
        for index in 0..6 {
            counts[index] += stats[index];
        }
        derivative[offset + 6..offset + 10].copy_from_slice(&q_dot);
        derivative[offset + 10..offset + 13].copy_from_slice(&omega_dot);
    }
    if !derivative.iter().all(|value| value.is_finite()) {
        return Err("docking derivative is non-finite".to_string());
    }
    Ok((derivative, counts))
}

fn docking_pair_step<F>(
    context: DockingPairContext,
    state: DockingPairState,
    start_time_s: f64,
    dt_s: f64,
    mut wrench_at: F,
) -> Result<(DockingPairState, [i64; 6]), String>
where
    F: FnMut(f64, DockingPairState) -> Result<[f64; 12], String>,
{
    docking_validate_pair_context(context)?;
    if !state.iter().all(|value| value.is_finite())
        || !start_time_s.is_finite()
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || !(start_time_s + dt_s).is_finite()
        || start_time_s + dt_s <= start_time_s
    {
        return Err("docking state and timestep must be finite and advance time".to_string());
    }
    let k1_wrench = wrench_at(start_time_s, state)?;
    let (k1, mut counts) = docking_pair_derivative(context, state, k1_wrench)?;
    let stage2 = std::array::from_fn(|index| state[index] + 0.5 * dt_s * k1[index]);
    let k2_wrench = wrench_at(start_time_s + 0.5 * dt_s, stage2)?;
    let (k2, stats) = docking_pair_derivative(context, stage2, k2_wrench)?;
    for index in 0..6 {
        counts[index] += stats[index];
    }
    let stage3 = std::array::from_fn(|index| state[index] + 0.5 * dt_s * k2[index]);
    let k3_wrench = wrench_at(start_time_s + 0.5 * dt_s, stage3)?;
    let (k3, stats) = docking_pair_derivative(context, stage3, k3_wrench)?;
    for index in 0..6 {
        counts[index] += stats[index];
    }
    let stage4 = std::array::from_fn(|index| state[index] + dt_s * k3[index]);
    let k4_wrench = wrench_at(start_time_s + dt_s, stage4)?;
    let (k4, stats) = docking_pair_derivative(context, stage4, k4_wrench)?;
    for index in 0..6 {
        counts[index] += stats[index];
    }
    let mut result = std::array::from_fn(|index| {
        state[index] + (dt_s / 6.0) * (k1[index] + 2.0 * k2[index] + 2.0 * k3[index] + k4[index])
    });
    for object in 0..2 {
        let offset = object * 13 + 6;
        let quaternion: [f64; 4] = result[offset..offset + 4].try_into().unwrap();
        result[offset..offset + 4].copy_from_slice(&attitude::normalize_quaternion(quaternion));
    }
    if !result.iter().all(|value| value.is_finite()) {
        return Err("docking pair step produced a non-finite state".to_string());
    }
    Ok((result, counts))
}

fn docking_mated_derivative(
    context: DockingMatedContext,
    stage: DockingMatedState,
    actuation: [f64; 12],
) -> Result<(DockingMatedState, [i64; 6]), String> {
    if !stage.iter().all(|value| value.is_finite()) || !actuation.iter().all(|value| value.is_finite()) {
        return Err("mated stage and actuation must be finite".to_string());
    }
    let quaternion: [f64; 4] = stage[6..10].try_into().unwrap();
    let q = attitude::normalize_quaternion(quaternion);
    let c_bn = attitude::quaternion_to_dcm_bn(q);
    let c_nb = docking_transpose(c_bn);
    let mut accelerations = [[0.0; 3]; 2];
    for object in 0..2 {
        let offset_eci_m = docking_row_mat(context.offsets_m[object], c_bn);
        let position = [
            stage[0] + offset_eci_m[0] / 1000.0,
            stage[1] + offset_eci_m[1] / 1000.0,
            stage[2] + offset_eci_m[2] / 1000.0,
        ];
        let radius2 = docking_dot(position, position);
        if !radius2.is_finite() || radius2 <= 0.0 {
            return Err("mated position must be finite and nonzero".to_string());
        }
        let gravity = docking_scale(position, -context.mu / (radius2.sqrt() * radius2));
        let applied = [
            actuation[object * 3],
            actuation[object * 3 + 1],
            actuation[object * 3 + 2],
        ];
        accelerations[object] = docking_add(gravity, applied);
    }
    let total_mass = context.masses[0] + context.masses[1];
    let net_acceleration = docking_scale(
        docking_add(
            docking_scale(accelerations[0], context.masses[0]),
            docking_scale(accelerations[1], context.masses[1]),
        ),
        1.0 / total_mass,
    );
    let mut torque = [0.0; 3];
    for object in 0..2 {
        let differential_force_n = docking_scale(
            docking_add(accelerations[object], docking_scale(net_acceleration, -1.0)),
            context.masses[object] * 1000.0,
        );
        let differential_force_body = docking_row_mat(differential_force_n, c_nb);
        torque = docking_add(torque, docking_cross(context.offsets_m[object], differential_force_body));
        let body_torque = [
            actuation[6 + object * 3],
            actuation[6 + object * 3 + 1],
            actuation[6 + object * 3 + 2],
        ];
        torque = docking_add(torque, docking_mat_vec(context.body_axes[object], body_torque));
    }
    let omega: [f64; 3] = stage[10..13].try_into().unwrap();
    let (q_dot, omega_dot, counts) =
        attitude::rigid_body_derivatives(q, omega, context.inertia, torque);
    let mut derivative = [0.0; 13];
    derivative[..3].copy_from_slice(&stage[3..6]);
    derivative[3..6].copy_from_slice(&net_acceleration);
    derivative[6..10].copy_from_slice(&q_dot);
    derivative[10..13].copy_from_slice(&omega_dot);
    if !derivative.iter().all(|value| value.is_finite()) {
        return Err("mated derivative is non-finite".to_string());
    }
    Ok((derivative, counts))
}

fn docking_mated_step<F>(
    context: DockingMatedContext,
    state: DockingMatedState,
    start_time_s: f64,
    dt_s: f64,
    mut actuation_at: F,
) -> Result<(DockingMatedState, [i64; 6]), String>
where
    F: FnMut(f64, DockingMatedState) -> Result<[f64; 12], String>,
{
    if !context.mu.is_finite()
        || context.mu <= 0.0
        || !context.masses.iter().all(|mass| mass.is_finite() && *mass > 0.0)
        || !context.offsets_m.iter().flatten().all(|value| value.is_finite())
        || !context.body_axes.iter().flatten().flatten().all(|value| value.is_finite())
        || !context.inertia.iter().flatten().all(|value| value.is_finite())
    {
        return Err("mated context must contain finite valid mass properties".to_string());
    }
    if !state.iter().all(|value| value.is_finite())
        || !start_time_s.is_finite()
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || !(start_time_s + dt_s).is_finite()
        || start_time_s + dt_s <= start_time_s
    {
        return Err("mated state and timestep must be finite and advance time".to_string());
    }
    let k1_actuation = actuation_at(start_time_s, state)?;
    let (k1, mut counts) = docking_mated_derivative(context, state, k1_actuation)?;
    let stage2 = std::array::from_fn(|index| state[index] + 0.5 * dt_s * k1[index]);
    let k2_actuation = actuation_at(start_time_s + 0.5 * dt_s, stage2)?;
    let (k2, stats) = docking_mated_derivative(context, stage2, k2_actuation)?;
    for index in 0..6 {
        counts[index] += stats[index];
    }
    let stage3 = std::array::from_fn(|index| state[index] + 0.5 * dt_s * k2[index]);
    let k3_actuation = actuation_at(start_time_s + 0.5 * dt_s, stage3)?;
    let (k3, stats) = docking_mated_derivative(context, stage3, k3_actuation)?;
    for index in 0..6 {
        counts[index] += stats[index];
    }
    let stage4 = std::array::from_fn(|index| state[index] + dt_s * k3[index]);
    let k4_actuation = actuation_at(start_time_s + dt_s, stage4)?;
    let (k4, stats) = docking_mated_derivative(context, stage4, k4_actuation)?;
    for index in 0..6 {
        counts[index] += stats[index];
    }
    let raw = std::array::from_fn(|index| {
        state[index] + (dt_s / 6.0) * (k1[index] + 2.0 * k2[index] + 2.0 * k3[index] + k4[index])
    });
    let mut result = raw;
    result[6..10].copy_from_slice(&attitude::normalize_quaternion(raw[6..10].try_into().unwrap()));
    if !result.iter().all(|value| value.is_finite()) {
        return Err("mated step produced a non-finite state".to_string());
    }
    Ok((result, counts))
}

fn docking_mated_lock_kernel(
    pair: DockingPairState,
    masses: [f64; 2],
    inertias: [DockingMatrix; 2],
) -> Result<([[f64; 3]; 2], [DockingMatrix; 2], DockingMatrix, DockingMatedState), String> {
    if !pair.iter().all(|value| value.is_finite())
        || !masses.iter().all(|mass| mass.is_finite() && *mass > 0.0)
        || !inertias.iter().flatten().flatten().all(|value| value.is_finite())
    {
        return Err("mated lock inputs must be finite and valid".to_string());
    }
    let total_mass = masses[0] + masses[1];
    let relative_m = docking_scale(
        [pair[0] - pair[13], pair[1] - pair[14], pair[2] - pair[15]],
        1000.0,
    );
    let offsets_eci = [
        docking_scale(relative_m, masses[1] / total_mass),
        docking_scale(relative_m, -masses[0] / total_mass),
    ];
    let com = [
        pair[13] - offsets_eci[1][0] / 1000.0,
        pair[14] - offsets_eci[1][1] / 1000.0,
        pair[15] - offsets_eci[1][2] / 1000.0,
    ];
    let velocity = docking_scale(
        docking_add(
            docking_scale([pair[3], pair[4], pair[5]], masses[0]),
            docking_scale([pair[16], pair[17], pair[18]], masses[1]),
        ),
        1.0 / total_mass,
    );
    let axes = [
        docking_transpose(attitude::quaternion_to_dcm_bn(pair[6..10].try_into().unwrap())),
        docking_transpose(attitude::quaternion_to_dcm_bn(pair[19..23].try_into().unwrap())),
    ];
    let reference = axes[1];
    let reference_t = docking_transpose(reference);
    let body_axes = [
        docking_mat_mul(reference_t, axes[0]),
        docking_mat_mul(reference_t, axes[1]),
    ];
    let mut total_inertia_eci = [[0.0; 3]; 3];
    for object in 0..2 {
        let spin_inertia = docking_mat_mul(docking_mat_mul(axes[object], inertias[object]), docking_transpose(axes[object]));
        let offset = offsets_eci[object];
        let offset_sq = docking_dot(offset, offset);
        for row in 0..3 {
            for column in 0..3 {
                let parallel = masses[object]
                    * (offset_sq * docking_identity()[row][column] - offset[row] * offset[column]);
                total_inertia_eci[row][column] += spin_inertia[row][column] + parallel;
            }
        }
    }
    let total_inertia = docking_mat_mul(docking_mat_mul(reference_t, total_inertia_eci), reference);
    let mut momentum = [0.0; 3];
    for object in 0..2 {
        let angular_momentum = docking_mat_vec(
            axes[object],
            docking_mat_vec(inertias[object], [pair[10 + object * 13], pair[11 + object * 13], pair[12 + object * 13]]),
        );
        let velocity_difference = docking_scale(
            [
                pair[3 + object * 13] - velocity[0],
                pair[4 + object * 13] - velocity[1],
                pair[5 + object * 13] - velocity[2],
            ],
            masses[object] * 1000.0,
        );
        momentum = docking_add(momentum, docking_add(angular_momentum, docking_cross(offsets_eci[object], velocity_difference)));
    }
    let omega = docking_solve3(total_inertia, docking_mat_vec(reference_t, momentum))
        .ok_or_else(|| "mated inertia must be nonsingular".to_string())?;
    let mut state = [0.0; 13];
    state[..3].copy_from_slice(&com);
    state[3..6].copy_from_slice(&velocity);
    state[6..10].copy_from_slice(&pair[19..23]);
    state[10..13].copy_from_slice(&omega);
    Ok((
        [
            docking_row_mat(offsets_eci[0], reference),
            docking_row_mat(offsets_eci[1], reference),
        ],
        body_axes,
        total_inertia,
        state,
    ))
}

fn effective_substep(dt: f64, requested: Option<f64>) -> f64 {
    requested.map_or(dt, |value| value.max(MIN_MECHANICAL_SUBSTEP_S).min(dt))
}

fn exceeds_step_budget(dt: f64, requested: Option<f64>) -> bool {
    dt / effective_substep(dt, requested) > MAX_MECHANICAL_SUBSTEPS
}

fn substeps(dt: f64, requested: Option<f64>) -> impl Iterator<Item = f64> {
    let h = effective_substep(dt, requested);
    let n = if h >= dt {
        1
    } else {
        (dt / h).floor() as usize
    };
    let remainder = if h >= dt { 0.0 } else { dt - n as f64 * h };
    let count = n + usize::from(remainder > 1e-12);
    (0..count).map(move |i| if i < n { h } else { remainder })
}

impl MechanicalContext {
    pub fn step(
        &self,
        state: [f64; 13],
        dt: f64,
        orbit_substep: Option<f64>,
        attitude_substep: Option<f64>,
        command: [f64; 3],
        torque: [f64; 3],
    ) -> Result<([f64; 13], [i64; 6]), &'static str> {
        self.step_zonal(state, dt, orbit_substep, attitude_substep, command, torque, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_zonal(
        &self,
        state: [f64; 13],
        dt: f64,
        orbit_substep: Option<f64>,
        attitude_substep: Option<f64>,
        command: [f64; 3],
        torque: [f64; 3],
        include_j2: bool,
    ) -> Result<([f64; 13], [i64; 6]), &'static str> {
        if !dt.is_finite()
            || dt <= 0.0
            || !self.mu.is_finite()
            || self.mu <= 0.0
            || [orbit_substep, attitude_substep]
                .into_iter()
                .flatten()
                .any(|h| !h.is_finite() || h <= 0.0)
            || exceeds_step_budget(dt, orbit_substep)
            || exceeds_step_budget(dt, attitude_substep)
        {
            return Err("invalid mechanical timestep or central mu");
        }
        let initial: [f64; 6] = state[..6].try_into().unwrap();
        let mut orbit = State::from_array(initial)?;
        let mut q: [f64; 4] = state[6..10].try_into().unwrap();
        let mut w: [f64; 3] = state[10..13].try_into().unwrap();
        let mut counts = [0; 6];
        let mut count = |stats: [i64; 6]| {
            for i in 0..6 {
                counts[i] += stats[i];
            }
        };
        // Preserve guardrail observations made by command-only attitude
        // predictions, including those discarded by the mechanical owner.
        count(attitude::propagate_attitude_rate_guardrails(q, w, self.inertia, torque, 0.5 * dt).1);
        let (mut q_command, mut w_command) = (q, w);
        let parameters = OrbitParameters {
            mu_km3_s2: self.mu,
            include_j2,
            command_accel_eci_km_s2: command,
        };
        for h in substeps(dt, orbit_substep) {
            count(
                attitude::propagate_attitude_rate_guardrails(
                    q_command,
                    w_command,
                    self.inertia,
                    torque,
                    0.5 * h,
                )
                .1,
            );
            orbit = crate::rk4_step(orbit, h, parameters)?;
            let (next_w, stats) = attitude::propagate_attitude_rate_guardrails(
                q_command,
                w_command,
                self.inertia,
                torque,
                h,
            );
            // The discarded prediction produces a finite normalized quaternion.
            // Its value cannot affect this point-mass context or later counts.
            q_command = [1.0, 0.0, 0.0, 0.0];
            w_command = next_w;
            count(stats);
        }
        let next_orbit = orbit.as_array();
        let midpoint = std::array::from_fn(|i| 0.5 * (initial[i] + next_orbit[i]));
        for h in substeps(dt, attitude_substep) {
            let disturbance = attitude::builtin_disturbance_torque(
                q,
                midpoint,
                self.inertia,
                self.mu,
                [
                    i64::from(self.gravity_gradient),
                    i64::from(self.magnetic_enabled),
                    0,
                    0,
                ],
                self.magnetic_dipole,
                self.magnetic_field,
                self.magnetic_field_provided,
                0.0,
                [0.0; 3],
                0.0,
                0,
                0.0,
                0.0,
                [0.0; 3],
                &[],
                &[],
                &[],
                &[],
                [0.0; 3],
                0.0,
                0,
                0.0,
                [0.0; 3],
                &[],
                &[],
                &[],
            );
            let total = std::array::from_fn(|i| torque[i] + disturbance[i]);
            let (next_q, next_w, stats) =
                attitude::propagate_attitude_exponential_map(q, w, self.inertia, total, h);
            q = next_q;
            w = next_w;
            count(stats);
        }
        let mut result = [0.0; 13];
        result[..6].copy_from_slice(&next_orbit);
        result[6..10].copy_from_slice(&q);
        result[10..13].copy_from_slice(&w);
        Ok((result, counts))
    }

    /// Propagate an immutable sequence of mechanical widths and return the
    /// packed state history plus aggregate guardrail counters.
    ///
    /// This helper intentionally accepts only Rust-owned values.  The Python
    /// binding can therefore detach the GIL for the complete history rather
    /// than reacquiring it once per width.
    pub fn history(
        &self,
        mut current: [f64; 13],
        widths: &[f64],
        orbit_substep: Option<f64>,
        attitude_substep: Option<f64>,
        command: [f64; 3],
        torque: [f64; 3],
    ) -> Result<(Vec<u8>, [i64; 6]), &'static str> {
        State::from_array(current[..6].try_into().unwrap())?;
        let mut counts = [0_i64; 6];
        let mut bytes = Vec::with_capacity((widths.len() + 1) * 13 * 8);
        let mut record = |value: [f64; 13]| {
            for item in value {
                bytes.extend_from_slice(&item.to_le_bytes());
            }
        };
        record(current);
        for &width in widths {
            let (next, stats) = self.step(
                current,
                width,
                orbit_substep,
                attitude_substep,
                command,
                torque,
            )?;
            current = next;
            for i in 0..6 {
                counts[i] += stats[i];
            }
            let mut sample = current;
            sample[6..10].copy_from_slice(&attitude::normalize_quaternion(
                current[6..10].try_into().unwrap(),
            ));
            record(sample);
        }
        Ok((bytes, counts))
    }
}

#[cfg(test)]
mod tests {
    use super::{effective_substep, exceeds_step_budget, substeps, MechanicalContext};

    fn context() -> MechanicalContext {
        MechanicalContext {
            mu: 398600.4415,
            inertia: [[120.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 80.0]],
            gravity_gradient: false,
            magnetic_enabled: false,
            magnetic_dipole: [0.0; 3],
            magnetic_field: [0.0; 3],
            magnetic_field_provided: false,
        }
    }

    fn state() -> [f64; 13] {
        [
            7000.0, 0.0, 0.0, 0.0, 7.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
    }

    #[test]
    fn coupled_step_rejects_unrepresentable_time_increments_before_dispatch() {
        let mut initial = [0.0; 14];
        initial[..13].copy_from_slice(&state());
        initial[13] = 200.0;
        for duration in [0.01, 4.0] {
            let result = super::coupled_integrate(
                initial,
                1.0e16,
                duration,
                0.01,
                100.0,
                |_, _, _| panic!("invalid step must not evaluate a derivative"),
                |message| message,
            );
            assert!(result.unwrap_err().contains("cannot advance"));
        }
    }

    #[test]
    fn positive_subnanosecond_substeps_are_clamped_and_accepted() {
        let context = context();
        let (actual, _) = context
            .step(
                state(),
                2e-9,
                Some(0.5e-9),
                Some(0.5e-9),
                [0.0; 3],
                [0.0; 3],
            )
            .unwrap();
        let (clamped, _) = context
            .step(state(), 2e-9, Some(1e-9), Some(1e-9), [0.0; 3], [0.0; 3])
            .unwrap();
        assert_eq!(actual, clamped);
    }

    #[test]
    fn subnanosecond_outer_interval_is_not_overshot() {
        let dt = 0.5e-9;
        let steps: Vec<_> = substeps(dt, Some(0.25e-9)).collect();
        assert_eq!(steps, [dt]);
        assert_eq!(steps.iter().sum::<f64>(), dt);

        let context = context();
        let (requested, _) = context
            .step(
                state(),
                dt,
                Some(0.25e-9),
                Some(0.25e-9),
                [0.0; 3],
                [0.0; 3],
            )
            .unwrap();
        let (outer_interval, _) = context
            .step(state(), dt, None, None, [0.0; 3], [0.0; 3])
            .unwrap();
        assert_eq!(requested, outer_interval);
    }

    #[test]
    fn million_step_guard_uses_effective_substep() {
        let requested = Some(0.5e-9);
        assert_eq!(effective_substep(1e-3, requested), 1e-9);
        assert!(!exceeds_step_budget(1e-3, requested));
        assert!(exceeds_step_budget(1.000_001e-3, requested));

        let dt = 0.5e-9;
        assert_eq!(effective_substep(dt, Some(0.25e-9)), dt);
        assert!(!exceeds_step_budget(dt, Some(0.25e-9)));
    }
}

fn coupled_quaternion_rate(q: [f64; 4], w: [f64; 3]) -> [f64; 4] {
    let matrix = [
        [0.0, -w[0], -w[1], -w[2]],
        [w[0], 0.0, w[2], -w[1]],
        [w[1], -w[2], 0.0, w[0]],
        [w[2], w[1], -w[0], 0.0],
    ];
    matrix.map(|row| 0.5 * row.iter().zip(q).map(|(a, b)| a * b).sum::<f64>())
}

#[allow(clippy::too_many_arguments)]
impl MechanicalContext {
    pub fn coupled_step(
        &self,
        state: [f64; 14],
        start_time_s: f64,
        dt_s: f64,
        maximum_step_s: f64,
        force_eci: [f64; 3],
        force_body: [f64; 3],
        mass_flow: f64,
        minimum_mass: f64,
        command_torque: [f64; 3],
        enabled: [i64; 4],
        magnetic_dipole: [f64; 3],
        magnetic_field: [f64; 3],
        magnetic_field_provided: bool,
    ) -> Result<([f64; 14], [i64; 6]), &'static str> {
        if !state
            .iter()
            .chain(force_eci.iter())
            .chain(force_body.iter())
            .chain(command_torque.iter())
            .all(|v| v.is_finite())
            || !start_time_s.is_finite()
            || !dt_s.is_finite()
            || dt_s <= 0.0
            || !maximum_step_s.is_finite()
            || maximum_step_s <= 0.0
            || !mass_flow.is_finite()
            || mass_flow < 0.0
            || !minimum_mass.is_finite()
            || minimum_mass < 0.0
            || !self.mu.is_finite()
            || self.mu <= 0.0
            || state[13] <= 0.0
            || dt_s / maximum_step_s > 1_000_000.0
            || enabled[2] != 0
            || enabled[3] != 0
        {
            return Err(
                "coupled state, command, mass and time must be finite with valid dimensions",
            );
        }
        let input_q: [f64; 4] = state[6..10].try_into().unwrap();
        let input_norm = input_q.iter().map(|x| x * x).sum::<f64>().sqrt();
        if (input_norm - 1.0).abs() > 1e-10 {
            return Err("attitude_quat_bn must be normalized within 1e-10");
        }
        let derivative = |_time: f64,
                          stage: [f64; 10],
                          raw_q: [f64; 4]|
         -> Result<([f64; 10], [f64; 4], [i64; 6]), &'static str> {
            if !stage.iter().all(|v| v.is_finite()) || stage[9] <= 0.0 {
                return Err("coupled stage mass and state must be finite and positive");
            }
            // CoupledSatelliteState normalizes every stage independently.
            let stage_q = attitude::normalize_quaternion(raw_q);
            let c = attitude::quaternion_to_dcm_bn(stage_q);
            let available = stage[9] > minimum_mass + 1e-12;
            let force_on = available || mass_flow == 0.0;
            let physical: [f64; 3] = std::array::from_fn(|axis| {
                let rotated = (0..3)
                    .map(|j| c[j][axis] * if force_on { force_body[j] } else { 0.0 })
                    .sum::<f64>();
                (if force_on { force_eci[axis] } else { 0.0 }) + rotated
            });
            let radius2 = stage[..3].iter().map(|x| x * x).sum::<f64>();
            let scale = if radius2 == 0.0 {
                0.0
            } else {
                -self.mu / (radius2.sqrt() * radius2)
            };
            let disturbance = attitude::builtin_disturbance_torque(
                stage_q,
                stage[..3].try_into().unwrap(),
                self.inertia,
                self.mu,
                enabled,
                magnetic_dipole,
                magnetic_field,
                magnetic_field_provided,
                0.0,
                [0.0; 3],
                0.0,
                0,
                0.0,
                0.0,
                [0.0; 3],
                &[],
                &[],
                &[],
                &[],
                [0.0; 3],
                0.0,
                0,
                0.0,
                [0.0; 3],
                &[],
                &[],
                &[],
            );
            let total = std::array::from_fn(|i| command_torque[i] + disturbance[i]);
            let w = stage[6..9].try_into().unwrap();
            let (_, w_dot, stats) =
                attitude::rigid_body_derivatives(stage_q, w, self.inertia, total);
            let mut dz = [0.0; 10];
            dz[..3].copy_from_slice(&stage[3..6]);
            for i in 0..3 {
                dz[3 + i] = scale * stage[i] + physical[i] / stage[9] / 1e3;
            }
            dz[6..9].copy_from_slice(&w_dot);
            dz[9] = if available { -mass_flow } else { -0.0 };
            let q_dot = coupled_quaternion_rate(stage_q, w);
            if !dz.iter().chain(q_dot.iter()).all(|v| v.is_finite()) {
                return Err("coupled stage callback returned invalid derivatives");
            }
            Ok((dz, q_dot, stats))
        };
        coupled_integrate(
            state,
            start_time_s,
            dt_s,
            maximum_step_s,
            minimum_mass,
            derivative,
            |message| message,
        )
    }

    /// Propagate a sequence of coupled mechanical intervals in one native call.
    ///
    /// Each width is passed through the same stage-consistent RK4 owner as
    /// [`coupled_step`].  This keeps the state and guardrail semantics of the
    /// ordinary outer-step path while avoiding one Python/native transition per
    /// output interval.
    #[allow(clippy::too_many_arguments)]
    pub fn coupled_history(
        &self,
        mut current: [f64; 14],
        start_time_s: f64,
        widths: &[f64],
        maximum_step_s: f64,
        force_eci: [f64; 3],
        force_body: [f64; 3],
        mass_flow: f64,
        minimum_mass: f64,
        command_torque: [f64; 3],
        enabled: [i64; 4],
        magnetic_dipole: [f64; 3],
        magnetic_field: [f64; 3],
        magnetic_field_provided: bool,
    ) -> Result<(Vec<u8>, [i64; 6]), &'static str> {
        if !start_time_s.is_finite() || !maximum_step_s.is_finite() || maximum_step_s <= 0.0 {
            return Err("coupled history time and substep must be finite and positive");
        }
        let mut time_s = start_time_s;
        let mut counts = [0_i64; 6];
        let mut bytes = Vec::with_capacity((widths.len() + 1) * 14 * 8);
        let mut record = |value: [f64; 14]| {
            for item in value {
                bytes.extend_from_slice(&item.to_le_bytes());
            }
        };
        record(current);
        for &width_s in widths {
            let (next, stats) = self.coupled_step(
                current,
                time_s,
                width_s,
                maximum_step_s,
                force_eci,
                force_body,
                mass_flow,
                minimum_mass,
                command_torque,
                enabled,
                magnetic_dipole,
                magnetic_field,
                magnetic_field_provided,
            )?;
            current = next;
            for i in 0..6 {
                counts[i] += stats[i];
            }
            record(current);
            time_s += width_s;
            if !time_s.is_finite() {
                return Err("coupled history end time must be finite");
            }
        }
        Ok((bytes, counts))
    }
}

fn coupled_integrate<E>(
    state: [f64; 14],
    start_time_s: f64,
    dt_s: f64,
    maximum_step_s: f64,
    minimum_mass: f64,
    mut derivative: impl FnMut(f64, [f64; 10], [f64; 4]) -> Result<([f64; 10], [f64; 4], [i64; 6]), E>,
    error: impl Fn(&'static str) -> E,
) -> Result<([f64; 14], [i64; 6]), E> {
    if !(start_time_s + dt_s).is_finite() {
        return Err(error("coupled end time must be finite"));
    }
    if start_time_s + dt_s <= start_time_s {
        return Err(error("coupled duration cannot advance the clock"));
    }
    let mut q = attitude::normalize_quaternion(state[6..10].try_into().unwrap());
    let mut z = [0.0; 10];
    z[..6].copy_from_slice(&state[..6]);
    z[6..9].copy_from_slice(&state[10..13]);
    z[9] = state[13];
    let mut t = start_time_s;
    let end = start_time_s + dt_s;
    let mut counts = [0_i64; 6];
    while t < end - 1e-14 {
        let h = maximum_step_s.min(end - t);
        if t + h <= t {
            return Err(error("coupled substep cannot advance the clock"));
        }
        let stage = |slope: [f64; 10], width: f64| std::array::from_fn(|i| z[i] + width * slope[i]);
        let stage_q = |previous: [f64; 4], rate: [f64; 3], width: f64| {
            let dq = coupled_quaternion_rate(previous, rate);
            attitude::normalize_quaternion(std::array::from_fn(|i| q[i] + width * dq[i]))
        };
        let (k1, dq1, c1) = derivative(t, z, q)?;
        let q2 = stage_q(q, z[6..9].try_into().unwrap(), 0.5 * h);
        let z2 = stage(k1, 0.5 * h);
        let (k2, dq2, c2) = derivative(t + 0.5 * h, z2, q2)?;
        let q3 = stage_q(q2, z2[6..9].try_into().unwrap(), 0.5 * h);
        let z3 = stage(k2, 0.5 * h);
        let (k3, dq3, c3) = derivative(t + 0.5 * h, z3, q3)?;
        let q4 = stage_q(q3, z3[6..9].try_into().unwrap(), h);
        let z4 = stage(k3, h);
        let (k4, dq4, c4) = derivative(t + h, z4, q4)?;
        z = std::array::from_fn(|i| z[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
        let raw = std::array::from_fn(|i| {
            q[i] + (h / 6.0) * (dq1[i] + 2.0 * dq2[i] + 2.0 * dq3[i] + dq4[i])
        });
        q = attitude::normalize_quaternion(attitude::normalize_quaternion(raw));
        if !z.iter().chain(q.iter()).all(|v| v.is_finite()) || z[9] <= 0.0 {
            return Err(error(
                "coupled propagation produced a non-finite or non-positive state",
            ));
        }
        for i in 0..6 {
            counts[i] += c1[i] + c2[i] + c3[i] + c4[i];
        }
        t += h;
    }
    let mut result = [0.0; 14];
    result[..6].copy_from_slice(&z[..6]);
    result[6..10].copy_from_slice(&q);
    result[10..13].copy_from_slice(&z[6..9]);
    result[13] = z[9].max(minimum_mass);
    Ok((result, counts))
}

#[cfg(feature = "python")]
pub fn register(module: &pyo3::prelude::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes, wrap_pyfunction};
    fn fixed<const N: usize>(v: Vec<f64>) -> PyResult<[f64; N]> {
        v.try_into()
            .map_err(|_| PyValueError::new_err(format!("expected {N} values")))
    }
    fn matrix_pair(v: Vec<f64>) -> PyResult<[DockingMatrix; 2]> {
        let values: [f64; 18] = v
            .try_into()
            .map_err(|_| PyValueError::new_err("expected 18 inertia values"))?;
        Ok([
            [
                values[0..3].try_into().unwrap(),
                values[3..6].try_into().unwrap(),
                values[6..9].try_into().unwrap(),
            ],
            [
                values[9..12].try_into().unwrap(),
                values[12..15].try_into().unwrap(),
                values[15..18].try_into().unwrap(),
            ],
        ])
    }
    fn matrix_pair_flat(values: [DockingMatrix; 2]) -> Vec<f64> {
        values.into_iter().flatten().flatten().collect()
    }
    #[pyclass(name = "DockingPairContext")]
    struct NativeDockingPairContext {
        context: DockingPairContext,
    }
    #[pymethods]
    impl NativeDockingPairContext {
        #[new]
        fn new(mu: f64, masses: Vec<f64>, inertias: Vec<f64>) -> PyResult<Self> {
            let masses: [f64; 2] = fixed(masses)?;
            let context = DockingPairContext {
                mu,
                masses,
                inertias: matrix_pair(inertias)?,
            };
            docking_validate_pair_context(context).map_err(PyValueError::new_err)?;
            Ok(Self { context })
        }

        fn step(
            &self,
            state: Vec<f64>,
            start_time_s: f64,
            dt_s: f64,
            callback: &Bound<'_, PyAny>,
        ) -> PyResult<(Vec<f64>, Vec<i64>)> {
            let state: DockingPairState = fixed(state)?;
            let callback_wrench = |time_s: f64, stage: DockingPairState| {
                let values: Vec<f64> = callback
                    .call1((time_s, stage.to_vec()))
                    .map_err(|error| error.to_string())?
                    .extract::<Vec<f64>>()
                    .map_err(|error| error.to_string())?;
                let values: [f64; 12] = values
                    .try_into()
                    .map_err(|_| "docking callback must return 12 finite values".to_string())?;
                if !values.iter().all(|value| value.is_finite()) {
                    return Err("docking callback must return 12 finite values".to_string());
                }
                Ok(values)
            };
            let (next, counts) = docking_pair_step(
                self.context,
                state,
                start_time_s,
                dt_s,
                callback_wrench,
            )
            .map_err(PyValueError::new_err)?;
            Ok((next.to_vec(), counts.to_vec()))
        }
    }

    #[pyclass(name = "DockingMatedContext")]
    struct NativeDockingMatedContext {
        context: DockingMatedContext,
    }
    #[pymethods]
    impl NativeDockingMatedContext {
        #[new]
        fn new(
            mu: f64,
            masses: Vec<f64>,
            offsets_m: Vec<f64>,
            body_axes: Vec<f64>,
            inertia: Vec<f64>,
        ) -> PyResult<Self> {
            let masses: [f64; 2] = fixed(masses)?;
            let offsets: [f64; 6] = offsets_m
                .try_into()
                .map_err(|_| PyValueError::new_err("expected 6 mated offsets"))?;
            let axes: [f64; 18] = body_axes
                .try_into()
                .map_err(|_| PyValueError::new_err("expected 18 mated body-axis values"))?;
            let inertia: [f64; 9] = fixed(inertia)?;
            let context = DockingMatedContext {
                mu,
                masses,
                offsets_m: [
                    offsets[0..3].try_into().unwrap(),
                    offsets[3..6].try_into().unwrap(),
                ],
                body_axes: [
                    [
                        axes[0..3].try_into().unwrap(),
                        axes[3..6].try_into().unwrap(),
                        axes[6..9].try_into().unwrap(),
                    ],
                    [
                        axes[9..12].try_into().unwrap(),
                        axes[12..15].try_into().unwrap(),
                        axes[15..18].try_into().unwrap(),
                    ],
                ],
                inertia: [
                    inertia[0..3].try_into().unwrap(),
                    inertia[3..6].try_into().unwrap(),
                    inertia[6..9].try_into().unwrap(),
                ],
            };
            Ok(Self { context })
        }

        fn step(
            &self,
            state: Vec<f64>,
            start_time_s: f64,
            dt_s: f64,
            callback: &Bound<'_, PyAny>,
        ) -> PyResult<(Vec<f64>, Vec<i64>)> {
            let state: DockingMatedState = fixed(state)?;
            let callback_actuation = |time_s: f64, stage: DockingMatedState| {
                let values: Vec<f64> = callback
                    .call1((time_s, stage.to_vec()))
                    .map_err(|error| error.to_string())?
                    .extract::<Vec<f64>>()
                    .map_err(|error| error.to_string())?;
                let values: [f64; 12] = values
                    .try_into()
                    .map_err(|_| "mated callback must return 12 finite values".to_string())?;
                if !values.iter().all(|value| value.is_finite()) {
                    return Err("mated callback must return 12 finite values".to_string());
                }
                Ok(values)
            };
            let (next, counts) = docking_mated_step(
                self.context,
                state,
                start_time_s,
                dt_s,
                callback_actuation,
            )
            .map_err(PyValueError::new_err)?;
            Ok((next.to_vec(), counts.to_vec()))
        }
    }

    #[pyfunction]
    fn docking_mated_lock(
        pair: Vec<f64>,
        masses: Vec<f64>,
        inertias: Vec<f64>,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let pair: DockingPairState = fixed(pair)?;
        let masses: [f64; 2] = fixed(masses)?;
        let inertias = matrix_pair(inertias)?;
        let (offsets, body_axes, inertia, state) =
            docking_mated_lock_kernel(pair, masses, inertias).map_err(PyValueError::new_err)?;
        Ok((
            offsets.into_iter().flatten().collect(),
            matrix_pair_flat(body_axes),
            inertia.into_iter().flatten().collect(),
            state.to_vec(),
        ))
    }
    #[pyclass(name = "MechanicalContext")]
    struct NativeMechanicalContext {
        context: MechanicalContext,
    }
    #[pymethods]
    impl NativeMechanicalContext {
        #[new]
        fn new(mu: f64, inertia: Vec<f64>, gravity_gradient: bool) -> PyResult<Self> {
            let a: [f64; 9] = fixed(inertia)?;
            Ok(Self {
                context: MechanicalContext {
                    mu,
                    inertia: [
                        a[..3].try_into().unwrap(),
                        a[3..6].try_into().unwrap(),
                        a[6..].try_into().unwrap(),
                    ],
                    gravity_gradient,
                    magnetic_enabled: false,
                    magnetic_dipole: [0.0; 3],
                    magnetic_field: [0.0; 3],
                    magnetic_field_provided: false,
                },
            })
        }
        #[staticmethod]
        fn with_magnetic(
            mu: f64,
            inertia: Vec<f64>,
            gravity_gradient: bool,
            dipole: Vec<f64>,
            field: Vec<f64>,
            field_provided: bool,
        ) -> PyResult<Self> {
            let dipole: [f64; 3] = fixed(dipole)?;
            let field: [f64; 3] = fixed(field)?;
            if !dipole.iter().chain(&field).all(|v| v.is_finite()) {
                return Err(PyValueError::new_err(
                    "magnetic dipole and field must be finite",
                ));
            }
            let mut result = Self::new(mu, inertia, gravity_gradient)?;
            result.context.magnetic_enabled = true;
            result.context.magnetic_dipole = dipole;
            result.context.magnetic_field = field;
            result.context.magnetic_field_provided = field_provided;
            Ok(result)
        }
        #[allow(clippy::too_many_arguments)]
        fn step(
            &self,
            py: Python<'_>,
            state: Vec<f64>,
            dt: f64,
            orbit_substep: Option<f64>,
            attitude_substep: Option<f64>,
            command: Vec<f64>,
            torque: Vec<f64>,
        ) -> PyResult<(Vec<f64>, Vec<i64>)> {
            let state = fixed(state)?;
            let command = fixed(command)?;
            let torque = fixed(torque)?;
            let (next, counts) = py
                .detach(|| {
                    self.context
                        .step(state, dt, orbit_substep, attitude_substep, command, torque)
                })
                .map_err(PyValueError::new_err)?;
            Ok((next.to_vec(), counts.to_vec()))
        }
        /// Use the same RK4 zonal kernel as the split orbit owner. The
        /// command, disturbance midpoints and guardrail counts are unchanged.
        #[allow(clippy::too_many_arguments)]
        fn step_with_j2(
            &self,
            py: Python<'_>,
            state: Vec<f64>,
            dt: f64,
            orbit_substep: Option<f64>,
            attitude_substep: Option<f64>,
            command: Vec<f64>,
            torque: Vec<f64>,
        ) -> PyResult<(Vec<f64>, Vec<i64>)> {
            let state = fixed(state)?;
            let command = fixed(command)?;
            let torque = fixed(torque)?;
            let (next, counts) = py
                .detach(|| {
                    self.context.step_zonal(
                        state, dt, orbit_substep, attitude_substep, command, torque, true,
                    )
                })
                .map_err(PyValueError::new_err)?;
            Ok((next.to_vec(), counts.to_vec()))
        }
        #[allow(clippy::too_many_arguments)]
        fn coupled_step(
            &self,
            py: Python<'_>,
            state: Vec<f64>,
            start_time_s: f64,
            dt_s: f64,
            maximum_step_s: f64,
            force_eci: Vec<f64>,
            force_body: Vec<f64>,
            mass_flow: f64,
            minimum_mass: f64,
            command_torque: Vec<f64>,
            enabled: Vec<i64>,
            magnetic_dipole: Vec<f64>,
            magnetic_field: Vec<f64>,
            magnetic_field_provided: bool,
        ) -> PyResult<(Vec<f64>, Vec<i64>)> {
            let enabled: [i64; 4] = enabled
                .try_into()
                .map_err(|_| PyValueError::new_err("expected 4 disturbance flags"))?;
            let state = fixed(state)?;
            let force_eci = fixed(force_eci)?;
            let force_body = fixed(force_body)?;
            let command_torque = fixed(command_torque)?;
            let magnetic_dipole = fixed(magnetic_dipole)?;
            let magnetic_field = fixed(magnetic_field)?;
            let (next, counts) = py
                .detach(|| {
                    self.context.coupled_step(
                        state,
                        start_time_s,
                        dt_s,
                        maximum_step_s,
                        force_eci,
                        force_body,
                        mass_flow,
                        minimum_mass,
                        command_torque,
                        enabled,
                        magnetic_dipole,
                        magnetic_field,
                        magnetic_field_provided,
                    )
                })
                .map_err(PyValueError::new_err)?;
            Ok((next.to_vec(), counts.to_vec()))
        }

        #[allow(clippy::too_many_arguments)]
        fn coupled_history<'py>(
            &self,
            py: Python<'py>,
            state: Vec<f64>,
            start_time_s: f64,
            widths: &[u8],
            maximum_step_s: f64,
            force_eci: Vec<f64>,
            force_body: Vec<f64>,
            mass_flow: f64,
            minimum_mass: f64,
            command_torque: Vec<f64>,
            enabled: Vec<i64>,
            magnetic_dipole: Vec<f64>,
            magnetic_field: Vec<f64>,
            magnetic_field_provided: bool,
        ) -> PyResult<(Bound<'py, PyBytes>, Vec<i64>)> {
            if widths.len() % 8 != 0 || widths.len() / 8 > 1_000_000 {
                return Err(PyValueError::new_err("invalid coupled history widths"));
            }
            let state = fixed(state)?;
            let widths: Vec<f64> = widths
                .chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            let force_eci = fixed(force_eci)?;
            let force_body = fixed(force_body)?;
            let command_torque = fixed(command_torque)?;
            let enabled: [i64; 4] = enabled
                .try_into()
                .map_err(|_| PyValueError::new_err("expected 4 disturbance flags"))?;
            let magnetic_dipole = fixed(magnetic_dipole)?;
            let magnetic_field = fixed(magnetic_field)?;
            let (bytes, counts) = py
                .detach(|| {
                    self.context.coupled_history(
                        state,
                        start_time_s,
                        &widths,
                        maximum_step_s,
                        force_eci,
                        force_body,
                        mass_flow,
                        minimum_mass,
                        command_torque,
                        enabled,
                        magnetic_dipole,
                        magnetic_field,
                        magnetic_field_provided,
                    )
                })
                .map_err(PyValueError::new_err)?;
            Ok((PyBytes::new(py, &bytes), counts.to_vec()))
        }

        #[allow(clippy::too_many_arguments)]
        fn coupled_force_step(
            &self,
            state: Vec<f64>,
            start_time_s: f64,
            dt_s: f64,
            maximum_step_s: f64,
            force_eci: Vec<f64>,
            force_body: Vec<f64>,
            mass_flow: f64,
            minimum_mass: f64,
            command_torque: Vec<f64>,
            force_context: PyRef<'_, crate::force_context::NativeForcePlanContext>,
            disturbance_context: PyRef<'_, crate::attitude::BuiltinDisturbanceContext>,
            stage_callback: &Bound<'_, PyAny>,
        ) -> PyResult<(Vec<f64>, Vec<i64>)> {
            let state: [f64; 14] = fixed(state)?;
            let force_eci: [f64; 3] = fixed(force_eci)?;
            let force_body: [f64; 3] = fixed(force_body)?;
            let command_torque: [f64; 3] = fixed(command_torque)?;
            if !state
                .iter()
                .chain(&force_eci)
                .chain(&force_body)
                .chain(&command_torque)
                .all(|v| v.is_finite())
                || !start_time_s.is_finite()
                || !dt_s.is_finite()
                || dt_s <= 0.0
                || !(start_time_s + dt_s).is_finite()
                || !maximum_step_s.is_finite()
                || maximum_step_s <= 0.0
                || dt_s / maximum_step_s > 1_000_000.0
                || state[13] <= 0.0
                || !mass_flow.is_finite()
                || mass_flow < 0.0
                || !minimum_mass.is_finite()
                || minimum_mass < 0.0
            {
                return Err(PyValueError::new_err(
                    "coupled state, command, mass and time must be finite with valid dimensions",
                ));
            }
            let norm = state[6..10].iter().map(|v| v * v).sum::<f64>().sqrt();
            if (norm - 1.0).abs() > 1e-10 {
                return Err(PyValueError::new_err(
                    "attitude_quat_bn must be normalized within 1e-10",
                ));
            }
            let derivative = |time: f64,
                              stage: [f64; 10],
                              raw_q: [f64; 4]|
             -> PyResult<([f64; 10], [f64; 4], [i64; 6])> {
                if !stage.iter().all(|v| v.is_finite()) || stage[9] <= 0.0 {
                    return Err(PyValueError::new_err(
                        "coupled stage mass and state must be finite and positive",
                    ));
                }
                let q = attitude::normalize_quaternion(raw_q);
                let c = attitude::quaternion_to_dcm_bn(q);
                let available = stage[9] > minimum_mass + 1e-12;
                let force_on = available || mass_flow == 0.0;
                let command = std::array::from_fn(|axis| {
                    let rotated: f64 = (0..3)
                        .map(|j| c[j][axis] * if force_on { force_body[j] } else { 0.0 })
                        .sum();
                    ((if force_on { force_eci[axis] } else { 0.0 }) + rotated) / stage[9] / 1e3
                });
                let state6: [f64; 6] = stage[..6].try_into().unwrap();
                let inputs: Vec<f64> = stage_callback.call1((time, state6.to_vec()))?.extract()?;
                if inputs.len() != 32 || !inputs.iter().all(|v| v.is_finite()) {
                    return Err(PyValueError::new_err(
                        "coupled stage inputs must have 32 finite values",
                    ));
                }
                let environment =
                    crate::force_plan::StageInputs::from_flat(inputs[..19].try_into().unwrap())
                        .map_err(PyValueError::new_err)?;
                let acceleration = force_context.plan().acceleration_with_mass(
                    state6,
                    &environment,
                    command,
                    stage[9],
                ).map_err(PyValueError::new_err)?;
                let disturbance = disturbance_context.torque_for_stage(
                    q,
                    stage[..3].try_into().unwrap(),
                    inputs[19..].try_into().unwrap(),
                );
                let total = std::array::from_fn(|i| command_torque[i] + disturbance[i]);
                let w = stage[6..9].try_into().unwrap();
                let (_, w_dot, counts) =
                    attitude::rigid_body_derivatives(q, w, self.context.inertia, total);
                let mut dz = [0.0; 10];
                dz[..3].copy_from_slice(&stage[3..6]);
                dz[3..6].copy_from_slice(&acceleration);
                dz[6..9].copy_from_slice(&w_dot);
                dz[9] = if available { -mass_flow } else { -0.0 };
                let dq = coupled_quaternion_rate(q, w);
                if !dz.iter().chain(&dq).all(|v| v.is_finite()) {
                    return Err(PyValueError::new_err(
                        "coupled stage callback returned invalid derivatives",
                    ));
                }
                Ok((dz, dq, counts))
            };
            let (next, counts) = coupled_integrate(
                state,
                start_time_s,
                dt_s,
                maximum_step_s,
                minimum_mass,
                derivative,
                PyValueError::new_err,
            )?;
            Ok((next.to_vec(), counts.to_vec()))
        }

        #[allow(clippy::too_many_arguments)]
        fn history<'py>(
            &self,
            py: Python<'py>,
            state: Vec<f64>,
            widths: &[u8],
            orbit_substep: Option<f64>,
            attitude_substep: Option<f64>,
            command: Vec<f64>,
            torque: Vec<f64>,
        ) -> PyResult<(Bound<'py, PyBytes>, Vec<i64>)> {
            if widths.len() % 8 != 0 || widths.len() / 8 > 1_000_000 {
                return Err(PyValueError::new_err("invalid history widths"));
            }
            let current: [f64; 13] = fixed(state)?;
            let widths: Vec<f64> = widths
                .chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            let command = fixed(command)?;
            let torque = fixed(torque)?;
            let (bytes, counts) = py
                .detach(|| {
                    self.context.history(
                        current,
                        &widths,
                        orbit_substep,
                        attitude_substep,
                        command,
                        torque,
                    )
                })
                .map_err(PyValueError::new_err)?;
            Ok((PyBytes::new(py, &bytes), counts.to_vec()))
        }
    }
    module.add_class::<NativeMechanicalContext>()?;
    module.add_class::<NativeDockingPairContext>()?;
    module.add_class::<NativeDockingMatedContext>()?;
    module.add_function(wrap_pyfunction!(docking_mated_lock, module)?)?;
    Ok(())
}
