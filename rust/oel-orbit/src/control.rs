//! Native numerical kernels for OEL guidance and actuator allocation.
//!
//! This module deliberately owns only dense numerical loops.  Controller policy,
//! command sequencing, saturation diagnostics, and Python plug-ins remain in
//! the Python façade.  Matrices are row-major and all values use the units of
//! the caller.

fn finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

fn mat_vec(matrix: &[f64], rows: usize, cols: usize, vector: &[f64]) -> Vec<f64> {
    (0..rows)
        .map(|row| {
            matrix[row * cols..row * cols + cols]
                .iter()
                .zip(vector)
                .map(|(left, right)| left * right)
                .sum()
        })
        .collect()
}

/// Project a sequence of controls onto independent Euclidean norm balls.
pub fn project_sequence(
    controls: &[f64],
    horizon: usize,
    control_dim: usize,
    max_norm: f64,
) -> Result<Vec<f64>, String> {
    if horizon == 0 || control_dim == 0 || controls.len() != horizon * control_dim {
        return Err("control sequence dimensions are inconsistent".into());
    }
    if !max_norm.is_finite() || max_norm < 0.0 || !finite(controls) {
        return Err("control projection requires finite controls and a non-negative limit".into());
    }
    let mut result = controls.to_vec();
    for step in 0..horizon {
        let start = step * control_dim;
        let norm = result[start..start + control_dim]
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if max_norm == 0.0 {
            result[start..start + control_dim].fill(0.0);
        } else if norm > max_norm {
            let scale = max_norm / norm;
            for value in &mut result[start..start + control_dim] {
                *value *= scale;
            }
        }
    }
    Ok(result)
}

/// Apply a dense matrix to a vector without allocating an intermediate
/// matrix object at the Python boundary.
pub fn mat_vec_clip(
    matrix: &[f64],
    rows: usize,
    columns: usize,
    vector: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<Vec<f64>, String> {
    if rows == 0
        || columns == 0
        || matrix.len() != rows * columns
        || vector.len() != columns
        || lower.len() != rows
        || upper.len() != rows
        || !finite(matrix)
        || !finite(vector)
        || !finite(lower)
        || !finite(upper)
    {
        return Err("matrix-vector dimensions or values are inconsistent".into());
    }
    if (0..rows).any(|row| lower[row] > upper[row]) {
        return Err("matrix-vector lower bound exceeds upper bound".into());
    }
    Ok(mat_vec(matrix, rows, columns, vector)
        .into_iter()
        .enumerate()
        .map(|(row, value)| value.clamp(lower[row], upper[row]))
        .collect())
}

/// Apply a dense matrix-vector map without clipping.
pub fn mat_vec_native(
    matrix: &[f64],
    rows: usize,
    columns: usize,
    vector: &[f64],
) -> Result<Vec<f64>, String> {
    if rows == 0
        || columns == 0
        || matrix.len() != rows * columns
        || vector.len() != columns
        || !finite(matrix)
        || !finite(vector)
    {
        return Err("matrix-vector dimensions or values are inconsistent".into());
    }
    Ok(mat_vec(matrix, rows, columns, vector))
}

/// Roll out a linear discrete model and evaluate the quadratic MPC objective.
/// Returns `(states, cost, analytic_gradient)` where states includes `x_0`.
fn mpc_rollout(
    x0: &[f64],
    target: &[f64],
    a: &[f64],
    b: &[f64],
    q: &[f64],
    terminal: &[f64],
    r: &[f64],
    rd: &[f64],
    previous_control: &[f64],
    controls: &[f64],
    state_dim: usize,
    control_dim: usize,
    compute_gradient: bool,
) -> Result<(Vec<f64>, f64, Vec<f64>), String> {
    if state_dim == 0
        || control_dim == 0
        || x0.len() != state_dim
        || target.len() != state_dim
        || a.len() != state_dim * state_dim
        || b.len() != state_dim * control_dim
        || q.len() != state_dim
        || terminal.len() != state_dim
        || r.len() != control_dim
        || rd.len() != control_dim
        || previous_control.len() != control_dim
        || controls.is_empty()
        || controls.len() % control_dim != 0
    {
        return Err("MPC dimensions are inconsistent".into());
    }
    let horizon = controls.len() / control_dim;
    if ![
        x0,
        target,
        a,
        b,
        q,
        terminal,
        r,
        rd,
        previous_control,
        controls,
    ]
    .iter()
    .all(|values| finite(values))
        || q.iter().any(|value| *value < 0.0)
        || terminal.iter().any(|value| *value < 0.0)
        || r.iter().any(|value| *value < 0.0)
        || rd.iter().any(|value| *value < 0.0)
    {
        return Err("MPC inputs must be finite with non-negative weights".into());
    }
    let mut states = vec![0.0; (horizon + 1) * state_dim];
    states[..state_dim].copy_from_slice(x0);
    let mut cost = 0.0;
    for step in 0..horizon {
        let u = &controls[step * control_dim..(step + 1) * control_dim];
        let (known, remaining) = states.split_at_mut((step + 1) * state_dim);
        let x = &known[step * state_dim..];
        let next = &mut remaining[..state_dim];
        for index in 0..state_dim {
            let ax = a[index * state_dim..(index + 1) * state_dim]
                .iter()
                .zip(x)
                .map(|(l, r)| l * r)
                .sum::<f64>();
            let bu = b[index * control_dim..(index + 1) * control_dim]
                .iter()
                .zip(u)
                .map(|(l, r)| l * r)
                .sum::<f64>();
            next[index] = ax + bu;
        }
        cost += next
            .iter()
            .zip(target)
            .zip(q)
            .map(|((value, goal), weight)| {
                let error = value - goal;
                weight * error * error
            })
            .sum::<f64>();
        let previous = if step == 0 {
            previous_control
        } else {
            &controls[(step - 1) * control_dim..step * control_dim]
        };
        cost += u
            .iter()
            .zip(r)
            .map(|(value, weight)| weight * value * value)
            .sum::<f64>();
        cost += u
            .iter()
            .zip(previous)
            .zip(rd)
            .map(|((value, old), weight)| weight * (value - old).powi(2))
            .sum::<f64>();
    }
    let final_state = &states[horizon * state_dim..(horizon + 1) * state_dim];
    cost += final_state
        .iter()
        .zip(target)
        .zip(terminal)
        .map(|((value, goal), weight)| weight * (value - goal).powi(2))
        .sum::<f64>();

    if !compute_gradient {
        return Ok((states, cost, Vec::new()));
    }
    let mut adjoint = vec![0.0; (horizon + 1) * state_dim];
    for state_index in 1..=horizon {
        let state = &states[state_index * state_dim..(state_index + 1) * state_dim];
        for index in 0..state_dim {
            adjoint[state_index * state_dim + index] =
                2.0 * q[index] * (state[index] - target[index]);
        }
    }
    for index in 0..state_dim {
        adjoint[horizon * state_dim + index] +=
            2.0 * terminal[index] * (final_state[index] - target[index]);
    }
    let mut gradient = vec![0.0; controls.len()];
    for step in (0..horizon).rev() {
        let u = &controls[step * control_dim..(step + 1) * control_dim];
        let old = if step == 0 {
            previous_control
        } else {
            &controls[(step - 1) * control_dim..step * control_dim]
        };
        let (preceding, following) = adjoint.split_at_mut((step + 1) * state_dim);
        let next_adjoint = &following[..state_dim];
        let current_adjoint = &mut preceding[step * state_dim..];
        for index in 0..state_dim {
            current_adjoint[index] = (0..state_dim)
                .map(|row| a[row * state_dim + index] * next_adjoint[row])
                .sum::<f64>();
            if step > 0 {
                current_adjoint[index] +=
                    2.0 * q[index] * (states[step * state_dim + index] - target[index]);
            }
        }
        for index in 0..control_dim {
            gradient[step * control_dim + index] = (0..state_dim)
                .map(|row| b[row * control_dim + index] * next_adjoint[row])
                .sum::<f64>()
                + 2.0 * r[index] * u[index]
                + 2.0 * rd[index] * (u[index] - old[index]);
            if step + 1 < horizon {
                gradient[step * control_dim + index] -=
                    2.0 * rd[index] * (controls[(step + 1) * control_dim + index] - u[index]);
            }
        }
    }
    Ok((states, cost, gradient))
}

/// Preserve the full rollout/gradient API; cost-only callers share exactly
/// the same forward arithmetic without constructing the unused adjoint.
#[allow(clippy::too_many_arguments)]
pub fn mpc_rollout_cost_gradient(
    x0: &[f64],
    target: &[f64],
    a: &[f64],
    b: &[f64],
    q: &[f64],
    terminal: &[f64],
    r: &[f64],
    rd: &[f64],
    previous_control: &[f64],
    controls: &[f64],
    state_dim: usize,
    control_dim: usize,
) -> Result<(Vec<f64>, f64, Vec<f64>), String> {
    mpc_rollout(
        x0,
        target,
        a,
        b,
        q,
        terminal,
        r,
        rd,
        previous_control,
        controls,
        state_dim,
        control_dim,
        true,
    )
}

/// Evaluate several complete two-body relative-MPC trials behind one boundary.
/// The caller retains candidate generation, ordering, deadlines and acceptance.
pub fn relative_mpc_cost_batch(
    prepared: &[f64],
    controls: &[f64],
    candidates: usize,
    horizon: usize,
    dt_s: f64,
    mu_km3_s2: f64,
    max_accel_km_s2: f64,
) -> Result<Vec<f64>, String> {
    use crate::{rk4_step_validated, OrbitParameters, State};

    if prepared.len() != 45 || candidates == 0 || horizon == 0
        || controls.len() != candidates.checked_mul(horizon).and_then(|n| n.checked_mul(3))
            .ok_or("relative MPC dimensions overflow")?
        || !finite(prepared) || !finite(controls)
        || !dt_s.is_finite() || dt_s <= 0.0
        || !mu_km3_s2.is_finite() || mu_km3_s2 <= 0.0
        || !max_accel_km_s2.is_finite() || max_accel_km_s2 < 0.0
    {
        return Err("relative MPC dimensions or values are invalid".into());
    }
    let initial_chaser: [f64; 6] = prepared[0..6].try_into().expect("checked length");
    let initial_target: [f64; 6] = prepared[6..12].try_into().expect("checked length");
    let previous: [f64; 3] = prepared[12..15].try_into().expect("checked length");
    let target: [f64; 6] = prepared[15..21].try_into().expect("checked length");
    let signs: [f64; 6] = prepared[21..27].try_into().expect("checked length");
    let q: [f64; 6] = prepared[27..33].try_into().expect("checked length");
    let terminal: [f64; 6] = prepared[33..39].try_into().expect("checked length");
    let r: [f64; 3] = prepared[39..42].try_into().expect("checked length");
    let rd: [f64; 3] = prepared[42..45].try_into().expect("checked length");
    let initial_chaser = State::from_array(initial_chaser).map_err(str::to_owned)?;
    let initial_target = State::from_array(initial_target).map_err(str::to_owned)?;
    let target_params = OrbitParameters {
        mu_km3_s2, include_j2: false, command_accel_eci_km_s2: [0.0; 3],
    };
    let mut costs = Vec::with_capacity(candidates);
    for candidate in 0..candidates {
        let start = candidate * horizon * 3;
        let projected = project_sequence(&controls[start..start + horizon * 3], horizon, 3, max_accel_km_s2)?;
        let mut chaser = initial_chaser;
        let mut chief = initial_target;
        let mut old = previous;
        let mut cost = 0.0;
        let mut error = [0.0; 6];
        for step in 0..horizon {
            let u: [f64; 3] = projected[step * 3..step * 3 + 3].try_into().expect("checked length");
            chief = rk4_step_validated(chief, dt_s, target_params).map_err(str::to_owned)?;
            chaser = rk4_step_validated(chaser, dt_s, OrbitParameters {
                mu_km3_s2, include_j2: false, command_accel_eci_km_s2: u,
            }).map_err(str::to_owned)?;
            let relative = crate::relative::eci_relative_to_ric(chaser.as_array(), chief.as_array())?;
            for axis in 0..6 {
                error[axis] = signs[axis] * (relative[axis] - target[axis]);
            }
            cost += (0..6).map(|axis| q[axis] * error[axis] * error[axis]).sum::<f64>();
            cost += (0..3).map(|axis| r[axis] * u[axis] * u[axis]).sum::<f64>();
            cost += (0..3).map(|axis| {
                let difference = u[axis] - old[axis];
                rd[axis] * difference * difference
            }).sum::<f64>();
            old = u;
        }
        cost += (0..6).map(|axis| terminal[axis] * error[axis] * error[axis]).sum::<f64>();
        costs.push(cost);
    }
    Ok(costs)
}

/// Integrate J * dω/dt = motor - dry - viscous * ω for a held motor torque.
/// At a stop the dry torque changes sign or balances the motor at rest.
/// This prevents friction alone from accelerating a rotor through zero.
#[cfg(feature = "python")]
fn wheel_speed_after_drag(
    mut speed: f64,
    motor: f64,
    dry: f64,
    viscous: f64,
    inertia: f64,
    mut dt: f64,
) -> f64 {
    let mut drive = motor - dry;
    if dry != 0.0 && speed * drive < 0.0 {
        let stop = if viscous == 0.0 {
            -inertia * speed / drive
        } else {
            (-viscous * speed / drive).ln_1p() / viscous * inertia
        };
        if stop <= dt {
            dt -= stop;
            speed = 0.0;
            drive = motor - motor.clamp(-dry.abs(), dry.abs());
        }
    }
    if viscous == 0.0 {
        return speed + dt * (drive / inertia);
    }
    let exponent = -viscous * dt / inertia;
    speed * exponent.exp() - drive * (exponent.exp_m1() / viscous)
}

/// Validate the packed reaction-wheel boundary before entering the detached
/// native loop.  Keep this separate from the PyO3 adapter so the invariants
/// are unit-testable without importing Python or relying on an installed
/// extension wheel.
fn validate_reaction_wheel_inputs(
    wheels: usize,
    g: &[f64],
    maximum_torque: &[f64],
    maximum_momentum: &[f64],
    maximum_speed: &[f64],
    viscous: &[f64],
    coulomb: &[f64],
    inertia: &[f64],
    old_motor: &[f64],
    omega: &[f64],
    command: &[f64],
    dt_s: f64,
    torque_tau_s: f64,
    allow_open_speed: bool,
) -> Result<(), &'static str> {
    let dimensions_match = wheels > 0
        && g.len() == wheels.checked_mul(3).unwrap_or(usize::MAX)
        && [
            maximum_torque,
            maximum_momentum,
            maximum_speed,
            viscous,
            coulomb,
            inertia,
            old_motor,
            omega,
            command,
        ]
        .iter()
        .all(|values| values.len() == wheels);
    if !dimensions_match {
        return Err("wheel dimensions are inconsistent");
    }
    if !dt_s.is_finite()
        || dt_s < 0.0
        || !torque_tau_s.is_finite()
        || torque_tau_s < 0.0
        || !finite(g)
        || maximum_torque
            .iter()
            .chain(maximum_momentum)
            .any(|x| !x.is_finite() || *x < 0.0)
        || maximum_speed.iter().any(|x| {
            *x < 0.0 || (!x.is_finite() && !(allow_open_speed && *x == f64::INFINITY))
        })
        || viscous
            .iter()
            .chain(coulomb)
            .any(|x| !x.is_finite() || *x < 0.0)
        || inertia.iter().any(|x| !x.is_finite() || *x <= 0.0)
        || old_motor
            .iter()
            .chain(omega)
            .chain(command)
            .any(|x| !x.is_finite())
    {
        return Err("wheel limits and timestep are invalid");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate_reaction_wheel_inputs;

    fn valid_inputs() -> (
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        let one = || vec![0.1];
        (
            vec![1.0, 0.0, 0.0],
            one(),
            vec![1.0],
            vec![3.0],
            vec![1.0e-5],
            vec![1.0e-6],
            vec![0.001],
            vec![0.0],
            vec![0.2],
            one(),
        )
    }

    #[test]
    fn reaction_wheel_validation_accepts_finite_physical_inputs() {
        let (g, maximum_torque, maximum_momentum, maximum_speed, viscous, coulomb, inertia,
            old_motor, omega, command) = valid_inputs();
        assert!(validate_reaction_wheel_inputs(
            1, &g, &maximum_torque, &maximum_momentum, &maximum_speed, &viscous, &coulomb,
            &inertia, &old_motor, &omega, &command, 0.1, 0.3, false,
        )
        .is_ok());
        for (speed, allow, valid) in [
            (f64::INFINITY, false, false),
            (f64::INFINITY, true, true),
            (f64::NEG_INFINITY, true, false),
            (f64::NAN, true, false),
        ] {
            assert_eq!(validate_reaction_wheel_inputs(
                1, &g, &maximum_torque, &maximum_momentum, &[speed], &viscous, &coulomb,
                &inertia, &old_motor, &omega, &command, 0.1, 0.3, allow,
            ).is_ok(), valid);
        }
    }

    #[test]
    fn reaction_wheel_validation_rejects_malformed_boundary_inputs() {
        let (g, maximum_torque, maximum_momentum, maximum_speed, viscous, coulomb, inertia,
            old_motor, omega, command) = valid_inputs();
        let check = |g: &[f64], maximum_torque: &[f64], maximum_momentum: &[f64],
                     maximum_speed: &[f64], viscous: &[f64], coulomb: &[f64], inertia: &[f64],
                     old_motor: &[f64], omega: &[f64], command: &[f64], dt_s: f64,
                     torque_tau_s: f64| {
            validate_reaction_wheel_inputs(
                1, g, maximum_torque, maximum_momentum, maximum_speed, viscous, coulomb,
                inertia, old_motor, omega, command, dt_s, torque_tau_s, false,
            )
        };
        assert!(check(
            &g, &maximum_torque, &maximum_momentum, &maximum_speed, &viscous, &coulomb,
            &inertia, &old_motor, &omega, &command, -0.1, 0.3,
        )
        .is_err());
        assert!(check(
            &g, &maximum_torque, &maximum_momentum, &maximum_speed, &viscous, &coulomb,
            &inertia, &old_motor, &omega, &command, 0.1, -0.3,
        )
        .is_err());

        let mut malformed = g.clone();
        malformed[0] = f64::NAN;
        assert!(check(
            &malformed, &maximum_torque, &maximum_momentum, &maximum_speed, &viscous, &coulomb,
            &inertia, &old_motor, &omega, &command, 0.1, 0.3,
        )
        .is_err());
        let mut malformed = maximum_torque.clone();
        malformed[0] = f64::INFINITY;
        assert!(check(
            &g, &malformed, &maximum_momentum, &maximum_speed, &viscous, &coulomb, &inertia,
            &old_motor, &omega, &command, 0.1, 0.3,
        )
        .is_err());
        let mut malformed = viscous.clone();
        malformed[0] = f64::NAN;
        assert!(check(
            &g, &maximum_torque, &maximum_momentum, &maximum_speed, &malformed, &coulomb,
            &inertia, &old_motor, &omega, &command, 0.1, 0.3,
        )
        .is_err());
        let mut malformed = omega.clone();
        malformed[0] = f64::NAN;
        assert!(check(
            &g, &maximum_torque, &maximum_momentum, &maximum_speed, &viscous, &coulomb,
            &inertia, &old_motor, &malformed, &command, 0.1, 0.3,
        )
        .is_err());
        let mut malformed = inertia.clone();
        malformed[0] = 0.0;
        assert!(check(
            &g, &maximum_torque, &maximum_momentum, &maximum_speed, &viscous, &coulomb,
            &malformed, &old_motor, &omega, &command, 0.1, 0.3,
        )
        .is_err());
        assert!(check(
            &g[..2], &maximum_torque, &maximum_momentum, &maximum_speed, &viscous, &coulomb,
            &inertia, &old_motor, &omega, &command, 0.1, 0.3,
        )
        .is_err());
    }
}

#[cfg(feature = "python")]
mod python {
    use super::*;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    #[pyfunction]
    #[pyo3(signature = (controls, horizon, control_dim, max_norm))]
    fn control_project_sequence(
        py: Python<'_>,
        controls: Vec<f64>,
        horizon: usize,
        control_dim: usize,
        max_norm: f64,
    ) -> PyResult<Vec<f64>> {
        py.detach(|| project_sequence(&controls, horizon, control_dim, max_norm))
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (matrix, rows, columns, vector, lower, upper))]
    fn control_mat_vec_clip(
        py: Python<'_>,
        matrix: Vec<f64>,
        rows: usize,
        columns: usize,
        vector: Vec<f64>,
        lower: Vec<f64>,
        upper: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        py.detach(|| mat_vec_clip(&matrix, rows, columns, &vector, &lower, &upper))
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (matrix, rows, columns, vector))]
    fn control_mat_vec(
        py: Python<'_>,
        matrix: Vec<f64>,
        rows: usize,
        columns: usize,
        vector: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        py.detach(|| mat_vec_native(&matrix, rows, columns, &vector))
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (x0, target, a, b, q, terminal, r, rd, previous_control, controls, state_dim, control_dim))]
    fn control_mpc_rollout_cost_gradient(
        py: Python<'_>,
        x0: Vec<f64>,
        target: Vec<f64>,
        a: Vec<f64>,
        b: Vec<f64>,
        q: Vec<f64>,
        terminal: Vec<f64>,
        r: Vec<f64>,
        rd: Vec<f64>,
        previous_control: Vec<f64>,
        controls: Vec<f64>,
        state_dim: usize,
        control_dim: usize,
    ) -> PyResult<(Vec<f64>, f64, Vec<f64>)> {
        py.detach(|| {
            mpc_rollout_cost_gradient(
                &x0,
                &target,
                &a,
                &b,
                &q,
                &terminal,
                &r,
                &rd,
                &previous_control,
                &controls,
                state_dim,
                control_dim,
            )
        })
        .map_err(PyValueError::new_err)
    }

    fn decode(values: &[u8]) -> PyResult<std::borrow::Cow<'_, [f64]>> {
        crate::numeric_bytes::decode_f64_bytes(values)
    }
    fn encode<'py>(py: Python<'py>, values: &[f64]) -> PyResult<Bound<'py, PyBytes>> {
        Ok(crate::numeric_bytes::output_bytes(py, values)?.into_bound(py))
    }

    /// Immutable, Python-prepared thruster geometry. Allocation policy stays in NumPy.
    #[pyclass(frozen)]
    struct RCSGeometryContext {
        force: Vec<f64>,
        torque: Vec<f64>,
        columns: usize,
    }

    #[pymethods]
    impl RCSGeometryContext {
        #[new]
        fn new(force: &[u8], torque: &[u8], columns: usize) -> PyResult<Self> {
            let force = decode(force)?.into_owned();
            let torque = decode(torque)?.into_owned();
            if columns == 0
                || columns > 4096
                || force.len() != 3 * columns
                || torque.len() != 3 * columns
                || !finite(&force)
                || !finite(&torque)
            {
                return Err(PyValueError::new_err(
                    "invalid RCS geometry dimensions or values",
                ));
            }
            Ok(Self {
                force,
                torque,
                columns,
            })
        }

        fn achieved<'py>(
            &self,
            py: Python<'py>,
            forces: &[u8],
            body_to_eci: &[u8],
        ) -> PyResult<Bound<'py, PyBytes>> {
            let forces = decode(forces)?;
            let rotation = decode(body_to_eci)?;
            let force = mat_vec_native(&self.force, 3, self.columns, &forces)
                .map_err(PyValueError::new_err)?;
            let torque = mat_vec_native(&self.torque, 3, self.columns, &forces)
                .map_err(PyValueError::new_err)?;
            let eci = mat_vec_native(&rotation, 3, 3, &force).map_err(PyValueError::new_err)?;
            encode(py, &[force, torque, eci].concat())
        }
    }

    #[pyfunction]
    fn control_mat_vec_packed<'py>(
        py: Python<'py>,
        data: &[u8],
        rows: usize,
        columns: usize,
        clip: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let v = decode(data)?.into_owned();
        let size = rows
            .checked_mul(columns)
            .ok_or_else(|| PyValueError::new_err("matrix dimensions overflow"))?;
        let expected = size
            .checked_add(columns)
            .and_then(|n| {
                if clip {
                    rows.checked_mul(2).and_then(|bounds| n.checked_add(bounds))
                } else {
                    Some(n)
                }
            })
            .ok_or_else(|| PyValueError::new_err("matrix dimensions overflow"))?;
        if v.len() != expected {
            return Err(PyValueError::new_err(
                "matrix-vector dimensions or values are inconsistent",
            ));
        }
        let output = py
            .detach(|| {
                if clip {
                    mat_vec_clip(
                        &v[..size],
                        rows,
                        columns,
                        &v[size..size + columns],
                        &v[size + columns..size + columns + rows],
                        &v[size + columns + rows..],
                    )
                } else {
                    mat_vec_native(&v[..size], rows, columns, &v[size..])
                }
            })
            .map_err(PyValueError::new_err)?;
        encode(py, &output)
    }

    #[pyfunction]
    fn control_mpc_packed<'py>(
        py: Python<'py>,
        data: &[u8],
        state_dim: usize,
        control_dim: usize,
        compute_gradient: bool,
    ) -> PyResult<(Bound<'py, PyBytes>, f64, Bound<'py, PyBytes>)> {
        let v = decode(data)?.into_owned();
        let sizes = [
            state_dim,
            state_dim,
            state_dim
                .checked_mul(state_dim)
                .ok_or_else(|| PyValueError::new_err("MPC dimensions overflow"))?,
            state_dim
                .checked_mul(control_dim)
                .ok_or_else(|| PyValueError::new_err("MPC dimensions overflow"))?,
            state_dim,
            state_dim,
            control_dim,
            control_dim,
            control_dim,
        ];
        let required = sizes
            .iter()
            .try_fold(0_usize, |sum, &size| sum.checked_add(size))
            .ok_or_else(|| PyValueError::new_err("MPC dimensions overflow"))?;
        if v.len() <= required {
            return Err(PyValueError::new_err("MPC dimensions are inconsistent"));
        }
        let mut cursor = 0;
        let offsets = sizes.map(|size| {
            let start = cursor;
            cursor += size;
            start
        });
        let (states, cost, gradient) = py
            .detach(|| {
                mpc_rollout(
                    &v[offsets[0]..offsets[0] + sizes[0]],
                    &v[offsets[1]..offsets[1] + sizes[1]],
                    &v[offsets[2]..offsets[2] + sizes[2]],
                    &v[offsets[3]..offsets[3] + sizes[3]],
                    &v[offsets[4]..offsets[4] + sizes[4]],
                    &v[offsets[5]..offsets[5] + sizes[5]],
                    &v[offsets[6]..offsets[6] + sizes[6]],
                    &v[offsets[7]..offsets[7] + sizes[7]],
                    &v[offsets[8]..offsets[8] + sizes[8]],
                    &v[cursor..],
                    state_dim,
                    control_dim,
                    compute_gradient,
                )
            })
            .map_err(PyValueError::new_err)?;
        // The cost-only caller does not need state-history serialization.
        Ok((
            encode(py, if compute_gradient { &states } else { &[] })?,
            cost,
            encode(py, &gradient)?,
        ))
    }

    #[pyfunction]
    fn control_relative_mpc_cost_batch_packed<'py>(
        py: Python<'py>,
        data: &[u8],
        candidates: usize,
        horizon: usize,
        dt_s: f64,
        mu_km3_s2: f64,
        max_accel_km_s2: f64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let values = decode(data)?.into_owned();
        let controls = candidates.checked_mul(horizon).and_then(|n| n.checked_mul(3))
            .ok_or_else(|| PyValueError::new_err("relative MPC dimensions overflow"))?;
        let expected = 45_usize.checked_add(controls)
            .ok_or_else(|| PyValueError::new_err("relative MPC dimensions overflow"))?;
        if values.len() != expected {
            return Err(PyValueError::new_err("relative MPC packed input has invalid length"));
        }
        let costs = py.detach(|| relative_mpc_cost_batch(
            &values[..45], &values[45..], candidates, horizon, dt_s, mu_km3_s2, max_accel_km_s2,
        )).map_err(PyValueError::new_err)?;
        encode(py, &costs)
    }

    #[pyfunction(signature = (data, wheels, dt_s, torque_tau_s, allow_open_speed=false))]
    fn control_reaction_wheel_step_packed<'py>(
        py: Python<'py>,
        data: &[u8],
        wheels: usize,
        dt_s: f64,
        torque_tau_s: f64,
        allow_open_speed: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let expected = wheels
            .checked_mul(12 * 8)
            .ok_or_else(|| PyValueError::new_err("wheel dimensions overflow"))?;
        if wheels == 0 || data.len() != expected {
            return Err(PyValueError::new_err("wheel dimensions are inconsistent"));
        }
        let v = decode(data)?.into_owned();
        let g = &v[..3 * wheels];
        let mut cursor = 3 * wheels;
        let mut take = || {
            let result = &v[cursor..cursor + wheels];
            cursor += wheels;
            result
        };
        let maximum_torque = take();
        let maximum_momentum = take();
        let maximum_speed = take();
        let viscous = take();
        let coulomb = take();
        let inertia = take();
        let old_motor = take();
        let omega = take();
        let command = take();
        // Limits are prepared by the Python owner, but this public native
        // boundary must still reject malformed direct callers before using
        // clamp (which requires ordered, non-NaN bounds).
        validate_reaction_wheel_inputs(
            wheels,
            g,
            maximum_torque,
            maximum_momentum,
            maximum_speed,
            viscous,
            coulomb,
            inertia,
            old_motor,
            omega,
            command,
            dt_s,
            torque_tau_s,
            allow_open_speed,
        )
        .map_err(PyValueError::new_err)?;
        let output = py.detach(|| {
            let alpha = if torque_tau_s <= 0.0 {
                1.0
            } else {
                (dt_s / torque_tau_s).clamp(0.0, 1.0)
            };
            let mut motor = vec![0.0; wheels];
            let mut next_omega = vec![0.0; wheels];
            let mut momentum = vec![0.0; wheels];
            let mut realized = vec![0.0; wheels];
            for i in 0..wheels {
                let cmd = command[i].clamp(-maximum_torque[i], maximum_torque[i]);
                let lagged = if torque_tau_s <= 0.0 {
                    cmd
                } else {
                    old_motor[i] + alpha * (cmd - old_motor[i])
                };
                motor[i] = lagged.clamp(-maximum_torque[i], maximum_torque[i]);
                let dry = if omega[i] == 0.0 {
                    motor[i].clamp(-coulomb[i], coulomb[i])
                } else {
                    coulomb[i].copysign(omega[i])
                };
                let friction = viscous[i] * omega[i] + dry;
                let mut net = motor[i] - friction;
                let old_momentum = inertia[i] * omega[i];
                if (old_momentum >= maximum_momentum[i] && net > 0.0)
                    || (old_momentum <= -maximum_momentum[i] && net < 0.0)
                {
                    net = 0.0;
                    motor[i] = friction;
                }
                // An unsaturated wheel can still accept part of the impulse.
                // Clip its next speed below and realize the momentum change.
                if (omega[i] >= maximum_speed[i] && net > 0.0)
                    || (omega[i] <= -maximum_speed[i] && net < 0.0)
                {
                    net = 0.0;
                    motor[i] = friction;
                }
                let speed = if net == 0.0 || dt_s == 0.0 {
                    omega[i]
                } else {
                    wheel_speed_after_drag(omega[i], motor[i], dry, viscous[i], inertia[i], dt_s)
                };
                next_omega[i] = speed.clamp(-maximum_speed[i], maximum_speed[i]);
                momentum[i] =
                    (inertia[i] * next_omega[i]).clamp(-maximum_momentum[i], maximum_momentum[i]);
                next_omega[i] = momentum[i] / inertia[i];
                realized[i] = if dt_s > 0.0 {
                    (momentum[i] - old_momentum) / dt_s
                } else {
                    net
                };
            }
            let body_momentum = mat_vec(g, 3, wheels, &momentum);
            let body_torque: Vec<f64> = mat_vec(g, 3, wheels, &realized)
                .iter()
                .map(|x| -*x)
                .collect();
            let output: Vec<f64> = motor
                .iter()
                .chain(&next_omega)
                .chain(&momentum)
                .chain(&realized)
                .chain(&body_momentum)
                .chain(&body_torque)
                .copied()
                .collect();
            output
        });
        encode(py, &output)
    }

    pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<RCSGeometryContext>()?;
        module.add("CONTROL_WHEEL_OPTIONAL_SPEED", true)?;
        module.add_function(wrap_pyfunction!(
            control_reaction_wheel_step_packed,
            module
        )?)?;
        module.add_function(wrap_pyfunction!(control_mat_vec_packed, module)?)?;
        module.add_function(wrap_pyfunction!(control_mpc_packed, module)?)?;
        module.add_function(wrap_pyfunction!(control_relative_mpc_cost_batch_packed, module)?)?;
        module.add_function(wrap_pyfunction!(control_project_sequence, module)?)?;
        module.add_function(wrap_pyfunction!(control_mat_vec_clip, module)?)?;
        module.add_function(wrap_pyfunction!(control_mat_vec, module)?)?;
        module.add_function(wrap_pyfunction!(control_mpc_rollout_cost_gradient, module)?)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
pub use python::register;
