//! Spacecraft thermal, electrical and Earth-radiation numerical kernels.
//!
//! Python retains resource-spec validation, environment resolution, geometry
//! profile lookup and output dictionaries.  The native boundary receives
//! validated scalar settings and evaluates the repeated arithmetic with a
//! deterministic order matching `sim.spacecraft_resources.model`.

pub mod heating;

const EARTH_RADIUS_KM: f64 = 6378.137;
const AU_KM: f64 = 149_597_870.7;
const SIGMA: f64 = 5.670_374_419e-8;

use std::sync::{Mutex, OnceLock};

fn norm3(value: [f64; 3]) -> f64 {
    value[0]
        .mul_add(value[0], value[1].mul_add(value[1], value[2] * value[2]))
        .sqrt()
}

fn validate_vec(value: &[f64], name: &str) -> Result<(), String> {
    if !value.iter().all(|item| item.is_finite()) {
        return Err(format!("{name} must contain only finite values"));
    }
    Ok(())
}

/// Gauss-Legendre nodes and weights on [-1, 1].
///
/// The implementation follows the standard Newton iteration used by common
/// scientific libraries.  Orders are deliberately bounded by the Python
/// configuration contract (4..64).
fn legendre_gauss_uncached(order: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; order];
    let mut weights = vec![0.0; order];
    let half = (order + 1) / 2;
    for index in 0..half {
        let mut z = (std::f64::consts::PI * (index as f64 + 0.75) / (order as f64 + 0.5)).cos();
        for _ in 0..64 {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 1..=order {
                let p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j as f64 - 1.0) * z * p2 - (j as f64 - 1.0) * p3) / j as f64;
            }
            let pp = order as f64 * (z * p1 - p2) / (z * z - 1.0);
            let next = z - p1 / pp;
            if (next - z).abs() <= 3.0e-15 {
                z = next;
                break;
            }
            z = next;
        }
        let mut p1 = 1.0;
        let mut p2 = 0.0;
        for j in 1..=order {
            let p3 = p2;
            p2 = p1;
            p1 = ((2.0 * j as f64 - 1.0) * z * p2 - (j as f64 - 1.0) * p3) / j as f64;
        }
        let pp = order as f64 * (z * p1 - p2) / (z * z - 1.0);
        let weight = 2.0 / ((1.0 - z * z) * pp * pp);
        nodes[index] = -z;
        nodes[order - 1 - index] = z;
        weights[index] = weight;
        weights[order - 1 - index] = weight;
    }
    (nodes, weights)
}

fn legendre_gauss(order: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    if !(4..=64).contains(&order) {
        return Err("earth quadrature order must be in 4..64".to_owned());
    }
    static CACHE: OnceLock<Mutex<Vec<Option<(Vec<f64>, Vec<f64>)>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(vec![None; 65]));
    if let Ok(guard) = cache.lock() {
        if let Some((nodes, weights)) = &guard[order] {
            return Ok((nodes.clone(), weights.clone()));
        }
    }
    let computed = legendre_gauss_uncached(order);
    if let Ok(mut guard) = cache.lock() {
        guard[order] = Some(computed.clone());
    }
    Ok(computed)
}

/// Deterministic apparent-disk quadrature for a uniform Lambertian Earth.
///
/// Returns flattened ray directions (N*3), solid-angle weights (N), and
/// surface illumination factors (N), matching the Python reference ordering.
pub fn earth_radiation(
    position: [f64; 3],
    sun_position: [f64; 3],
    order: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    validate_vec(&position, "position")?;
    validate_vec(&sun_position, "sun_position")?;
    let distance = norm3(position);
    if !distance.is_finite() || distance <= EARTH_RADIUS_KM {
        return Err("spacecraft resources require position above the Earth surface".to_owned());
    }
    let axis = [
        -position[0] / distance,
        -position[1] / distance,
        -position[2] / distance,
    ];
    let helper = if axis[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let mut a = [
        axis[1] * helper[2] - axis[2] * helper[1],
        axis[2] * helper[0] - axis[0] * helper[2],
        axis[0] * helper[1] - axis[1] * helper[0],
    ];
    let a_norm = norm3(a);
    a = [a[0] / a_norm, a[1] / a_norm, a[2] / a_norm];
    let b = [
        axis[1] * a[2] - axis[2] * a[1],
        axis[2] * a[0] - axis[0] * a[2],
        axis[0] * a[1] - axis[1] * a[0],
    ];
    let (nodes, weights_1d) = legendre_gauss(order)?;
    let phi_count = 2 * order;
    // Every radial row uses the same azimuths. The quadrature above has
    // validated the order, so this immutable table is bounded to 4..=64.
    static AZIMUTHS: [OnceLock<Vec<(f64, f64)>>; 65] = [const { OnceLock::new() }; 65];
    let azimuths = AZIMUTHS[order].get_or_init(|| {
        (0..phi_count)
            .map(|azimuth| {
                let phi = (azimuth as f64 + 0.5) * std::f64::consts::PI / order as f64;
                phi.sin_cos()
            })
            .collect()
    });
    let mu_min = (1.0 - (EARTH_RADIUS_KM / distance).powi(2)).sqrt();
    let mut rays = Vec::with_capacity(order * phi_count * 3);
    let mut weights = Vec::with_capacity(order * phi_count);
    let mut illumination = Vec::with_capacity(order * phi_count);
    for index in 0..order {
        let mu = mu_min + (nodes[index] + 1.0) * (1.0 - mu_min) / 2.0;
        let radial = (1.0 - mu * mu).max(0.0).sqrt();
        let row_weight =
            weights_1d[index] * (1.0 - mu_min) / 2.0 * std::f64::consts::PI / order as f64;
        for &(sin_phi, cos_phi) in azimuths {
            let ray = [
                mu * axis[0] + radial * (cos_phi * a[0] + sin_phi * b[0]),
                mu * axis[1] + radial * (cos_phi * a[1] + sin_phi * b[1]),
                mu * axis[2] + radial * (cos_phi * a[2] + sin_phi * b[2]),
            ];
            let dot = ray[0] * position[0] + ray[1] * position[1] + ray[2] * position[2];
            let discriminant =
                (dot * dot - (distance * distance - EARTH_RADIUS_KM * EARTH_RADIUS_KM)).max(0.0);
            let travel = -dot - discriminant.sqrt();
            let point = [
                position[0] + ray[0] * travel,
                position[1] + ray[1] * travel,
                position[2] + ray[2] * travel,
            ];
            let normal = [
                point[0] / EARTH_RADIUS_KM,
                point[1] / EARTH_RADIUS_KM,
                point[2] / EARTH_RADIUS_KM,
            ];
            let to_sun = [
                sun_position[0] - point[0],
                sun_position[1] - point[1],
                sun_position[2] - point[2],
            ];
            let sun_distance = norm3(to_sun);
            if !sun_distance.is_finite() || sun_distance <= 0.0 {
                return Err("sun position must not coincide with a quadrature point".to_owned());
            }
            let surface_cosine =
                (normal[0] * to_sun[0] + normal[1] * to_sun[1] + normal[2] * to_sun[2])
                    / sun_distance;
            rays.extend_from_slice(&ray);
            weights.push(row_weight);
            illumination.push(surface_cosine.max(0.0) * (AU_KM / sun_distance).powi(2));
        }
    }
    Ok((rays, weights, illumination))
}

/// Return the resource rates and updated state as 22 values.
///
/// Layout: generation, demand, served, unmet, curtailed, charge, discharge,
/// battery energy, SOC, battery loss, conversion loss, electrical heat,
/// power residual, direct solar heat, albedo heat, Earth IR heat, internal
/// heat, incoming heat, temperature, radiated heat, stored heat, thermal
/// residual.  `thermal` and `power` are fixed-length settings vectors and may
/// be empty when that subsystem is disabled.  `ray_data` contains four values
/// per ray: projected area, quadrature weight, illumination, and an unused
/// reserved slot for ABI evolution.  The power settings vector is
/// `[baseline_load, capacity, charge_efficiency, discharge_efficiency,
/// conversion_efficiency, max_charge, max_discharge, load_heat_fraction,
/// solar_irradiance]`.
#[allow(clippy::too_many_arguments)]
pub fn advance(
    old_temperature: f64,
    old_battery_energy_wh: f64,
    thermal_enabled: bool,
    power_enabled: bool,
    thermal: &[f64],
    power: &[f64],
    panels: &[f64],
    sun_body: [f64; 3],
    distance_scale: f64,
    shadow: f64,
    dt_s: f64,
    direct_area_m2: f64,
    ray_data: &[f64],
) -> Result<Vec<f64>, String> {
    if !old_temperature.is_finite()
        || !old_battery_energy_wh.is_finite()
        || !distance_scale.is_finite()
        || !shadow.is_finite()
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || !direct_area_m2.is_finite()
        || direct_area_m2 < 0.0
    {
        return Err(
            "resource state and interval inputs must be finite with positive dt_s".to_owned(),
        );
    }
    validate_vec(&sun_body, "sun_body")?;
    if thermal_enabled && !matches!(thermal.len(), 9 | 10) {
        return Err("thermal settings require nine parameters and optional atmospheric power".into());
    }
    let atmospheric_heat_w = thermal.get(9).copied().unwrap_or(0.0);
    if atmospheric_heat_w < 0.0 {
        return Err("atmospheric power must be nonnegative".into());
    }
    if power_enabled && power.len() != 9 {
        return Err("power settings must contain nine values".to_owned());
    }
    if panels.len() % 5 != 0 {
        return Err("panel settings must contain five values per panel".to_owned());
    }
    if ray_data.len() % 4 != 0 {
        return Err("ray data must contain four values per ray".to_owned());
    }
    validate_vec(thermal, "thermal settings")?;
    validate_vec(power, "power settings")?;
    validate_vec(panels, "panel settings")?;
    validate_vec(ray_data, "ray data")?;
    let solar_irradiance = if thermal_enabled {
        thermal[7]
    } else if power_enabled {
        power[8]
    } else {
        0.0
    };
    if !solar_irradiance.is_finite() || solar_irradiance < 0.0 {
        return Err("solar irradiance must be finite and nonnegative".to_owned());
    }
    let solar = solar_irradiance * distance_scale * shadow;
    let mut generation = 0.0;
    let mut demand = 0.0;
    let mut served = 0.0;
    let mut unmet = 0.0;
    let mut curtailed = 0.0;
    let mut charge = 0.0;
    let mut discharge = 0.0;
    let mut battery_energy = old_battery_energy_wh;
    let mut soc = 0.0;
    let mut battery_loss = 0.0;
    let mut conversion_loss = 0.0;
    let mut electrical_heat = 0.0;
    let mut power_residual = 0.0;
    if power_enabled {
        let baseline_load = power[0];
        let capacity = power[1];
        if capacity <= 0.0 {
            return Err("battery capacity must be positive".to_owned());
        }
        let charge_efficiency = power[2];
        let discharge_efficiency = power[3];
        let conversion_efficiency = power[4];
        let max_charge = power[5];
        let max_discharge = power[6];
        let load_heat_fraction = power[7];
        let mut panel_factor = 0.0;
        for panel in panels.chunks_exact(5) {
            let normal = [panel[1], panel[2], panel[3]];
            panel_factor += panel[0]
                * panel[4]
                * (normal[0] * sun_body[0] + normal[1] * sun_body[1] + normal[2] * sun_body[2])
                    .max(0.0);
        }
        generation = solar * panel_factor * conversion_efficiency;
        demand = baseline_load;
        charge = (generation - demand)
            .max(0.0)
            .min(max_charge)
            .min((capacity - old_battery_energy_wh).max(0.0) * 3600.0 / (dt_s * charge_efficiency));
        discharge = (demand - generation)
            .max(0.0)
            .min(max_discharge)
            .min(old_battery_energy_wh.max(0.0) * 3600.0 * discharge_efficiency / dt_s);
        served = demand.min(generation + discharge);
        curtailed = (generation - served - charge).max(0.0);
        let battery_rate = charge * charge_efficiency - discharge / discharge_efficiency;
        // The rate limits enforce capacity, but integrating the rate can round past it.
        battery_energy =
            (old_battery_energy_wh + dt_s * battery_rate / 3600.0).clamp(0.0, capacity);
        soc = battery_energy / capacity;
        battery_loss =
            charge * (1.0 - charge_efficiency) + discharge * (1.0 / discharge_efficiency - 1.0);
        conversion_loss = (generation - curtailed) * (1.0 / conversion_efficiency - 1.0);
        electrical_heat = served * load_heat_fraction + battery_loss + conversion_loss;
        unmet = demand - served;
        power_residual = generation + discharge - served - charge - curtailed;
    }

    let mut direct_heat = 0.0;
    let mut albedo_heat = 0.0;
    let mut earth_ir_heat = 0.0;
    let mut internal_heat = 0.0;
    let mut incoming = 0.0;
    let mut temperature = old_temperature;
    let mut radiated = 0.0;
    let mut stored = 0.0;
    let mut thermal_residual = 0.0;
    if thermal_enabled {
        let absorptivity = thermal[0];
        let emissivity = thermal[1];
        let radiating_area = thermal[3];
        let thermal_internal = thermal[4];
        let earth_albedo = thermal[5];
        let earth_ir_w_m2 = thermal[6];
        let capacity = thermal[8];
        direct_heat = solar * direct_area_m2 * absorptivity;
        let mut weighted_area_surface = 0.0;
        let mut weighted_area_total = 0.0;
        for row in ray_data.chunks_exact(4) {
            let weighted_area = row[0] * row[1] / std::f64::consts::PI;
            weighted_area_surface += weighted_area * row[2];
            weighted_area_total += weighted_area;
        }
        albedo_heat = absorptivity * earth_albedo * solar_irradiance * weighted_area_surface;
        earth_ir_heat = emissivity * earth_ir_w_m2 * weighted_area_total;
        internal_heat = thermal_internal + electrical_heat;
        incoming = direct_heat + albedo_heat + earth_ir_heat + internal_heat + atmospheric_heat_w;
        let radiation_coefficient = emissivity * SIGMA * radiating_area;
        let rhs = old_temperature + dt_s * incoming / capacity;
        let mut lo = 0.0;
        let mut hi = rhs;
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if mid + dt_s * radiation_coefficient * mid.powi(4) / capacity > rhs {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        temperature = 0.5 * (lo + hi);
        radiated = radiation_coefficient * temperature.powi(4);
        stored = capacity * (temperature - old_temperature) / dt_s;
        thermal_residual = incoming - radiated - stored;
    }
    Ok(vec![
        generation,
        demand,
        served,
        unmet,
        curtailed,
        charge,
        discharge,
        battery_energy,
        soc,
        battery_loss,
        conversion_loss,
        electrical_heat,
        power_residual,
        direct_heat,
        albedo_heat,
        earth_ir_heat,
        internal_heat,
        incoming,
        temperature,
        radiated,
        stored,
        thermal_residual,
    ])
}

// Each conductance Laplacian row sums to zero. Apply it to temperature
// differences so the large G*T terms do not erase small heat inputs or
// Newton corrections when adjacent nodes have nearly equal temperatures.
fn conductive_outflow(laplacian: &[f64], temperature: &[f64], row: usize, width: usize) -> f64 {
    let n = temperature.len();
    let mut outflow = 0.0;
    for column in row.saturating_sub(width)..(row + width + 1).min(n) {
        outflow += laplacian[row * n + column] * (temperature[column] - temperature[row]);
    }
    outflow
}

// Validate and find the exact half-bandwidth in the same pass. A block
// whose combined magnitude bits are zero contains only finite +/-0.0.
// Inspect every entry of the remaining blocks, including partial blocks.
fn thermal_bandwidth(laplacian: &[f64], n: usize) -> Result<usize, String> {
    const BLOCK: usize = 8;
    let mut width = 0;
    for (row, entries) in laplacian.chunks_exact(n).enumerate() {
        for (block, values) in entries.chunks(BLOCK).enumerate() {
            let bits = values.iter().fold(0u64, |bits, v| bits | v.to_bits());
            if bits << 1 == 0 {
                continue;
            }
            for (offset, &value) in values.iter().enumerate() {
                if !value.is_finite() {
                    return Err(
                        "thermal conductance Laplacian must contain only finite values".to_owned(),
                    );
                }
                if value != 0.0 {
                    width = width.max(row.abs_diff(block * BLOCK + offset));
                }
            }
        }
    }
    Ok(width)
}

/// Advance a fixed-property lumped thermal network with backward-Euler
/// storage, pairwise conductive links, and one-sided Stefan-Boltzmann faces.
///
/// The Python owner validates node/link/material declarations and assembles
/// the incoming heat vector. This kernel owns the repeated nonlinear solve.
/// Inputs are row-major and all vectors have one entry per thermal node.
pub fn thermal_network_step(
    previous: &[f64],
    incoming: &[f64],
    capacity: &[f64],
    laplacian: &[f64],
    emission: &[f64],
    dt_s: f64,
) -> Result<Vec<f64>, String> {
    let n = previous.len();
    if n == 0 || incoming.len() != n || capacity.len() != n || emission.len() != n {
        return Err("thermal network vectors must have one finite value per node".to_owned());
    }
    if laplacian.len()
        != n.checked_mul(n)
            .ok_or("thermal network dimension overflow")?
    {
        return Err("thermal network Laplacian has the wrong dimensions".to_owned());
    }
    validate_vec(previous, "thermal previous temperature")?;
    validate_vec(incoming, "thermal incoming heat")?;
    validate_vec(capacity, "thermal heat capacity")?;
    let mut width = thermal_bandwidth(laplacian, n)?;
    validate_vec(emission, "thermal emission")?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err("thermal network interval must be finite and positive".to_owned());
    }
    if capacity.iter().any(|value| *value <= 0.0) || emission.iter().any(|value| *value < 0.0) {
        return Err(
            "thermal network capacities must be positive and emission nonnegative".to_owned(),
        );
    }
    // With positive starting temperatures, omitting exact zero products
    // cannot expose a signed zero correction in the updated temperature.
    // Retain full arithmetic for direct callers supplying nonpositive values
    // (also avoids skipping 0 * infinity for overflowing differences).
    if previous.iter().any(|&value| value <= 0.0) {
        width = n - 1;
    }
    solve_thermal_network(
        previous, incoming, capacity, laplacian, emission, dt_s, width,
    )
}

fn solve_thermal_network(
    previous: &[f64],
    incoming: &[f64],
    capacity: &[f64],
    laplacian: &[f64],
    emission: &[f64],
    dt_s: f64,
    mut width: usize,
) -> Result<Vec<f64>, String> {
    let n = previous.len();
    let rate: Vec<f64> = capacity.iter().map(|value| *value / dt_s).collect();
    let mut temperature = previous.to_vec();
    let mut converged = false;
    let mut rhs = vec![0.0; n];
    let mut jacobian = vec![0.0; n * n];
    let mut delta = vec![0.0; n];
    for _ in 0..100 {
        for row in 0..n {
            let t = temperature[row];
            let radiation = emission[row] * t.powi(4);
            rhs[row] = -(rate[row] * (t - previous[row]) + radiation - incoming[row]
                + conductive_outflow(laplacian, &temperature, row, width));
            let slope = rate[row] + 4.0 * emission[row] * t.powi(3);
            let start = row * n + row.saturating_sub(width);
            let end = row * n + (row + width + 1).min(n);
            for (entry, &value) in jacobian[start..end].iter_mut().zip(&laplacian[start..end]) {
                *entry = 0.0 + value;
            }
            let diagonal = row * n + row;
            jacobian[diagonal] = slope + laplacian[diagonal];
        }
        // Gaussian elimination preserves the band until a row swap. Outside
        // the band the entries are exactly zero, including any fill-in.
        for pivot in 0..n {
            let mut end = (pivot + width + 1).min(n);
            let mut selected = pivot;
            for row in pivot + 1..end {
                if jacobian[row * n + pivot].abs() > jacobian[selected * n + pivot].abs() {
                    selected = row;
                }
            }
            if jacobian[selected * n + pivot].abs() <= f64::EPSILON {
                return Err("thermal network Jacobian is singular".to_owned());
            }
            // A swap can widen the band. Non-finite pivots or right-hand
            // sides require the original zero products for error propagation.
            if width < n - 1
                && (selected != pivot
                    || !rhs[pivot].is_finite()
                    || jacobian[pivot * n + pivot..pivot * n + end]
                        .iter()
                        .any(|value| !value.is_finite()))
            {
                width = n - 1;
                end = n;
            }
            if selected != pivot {
                for column in pivot..n {
                    jacobian.swap(pivot * n + column, selected * n + column);
                }
                rhs.swap(pivot, selected);
            }
            // Work on disjoint row slices. Columns of one update are
            // independent; the pivot order and arithmetic are unchanged.
            let (head, tail) = jacobian[..end * n].split_at_mut((pivot + 1) * n);
            let pivot_row = &head[pivot * n..];
            let pivot_rhs = rhs[pivot];
            for (row, value) in tail.chunks_exact_mut(n).zip(&mut rhs[pivot + 1..end]) {
                let factor = row[pivot] / pivot_row[pivot];
                for (entry, &coefficient) in row[pivot + 1..end]
                    .iter_mut()
                    .zip(&pivot_row[pivot + 1..end])
                {
                    *entry -= factor * coefficient;
                }
                *value -= factor * pivot_rhs;
            }
        }
        for row in (0..n).rev() {
            let mut value = rhs[row];
            for column in row + 1..(row + width + 1).min(n) {
                value -= jacobian[row * n + column] * delta[column];
            }
            delta[row] = value / jacobian[row * n + row];
            if !delta[row].is_finite() {
                width = n - 1;
            }
        }
        let mut iteration_converged = true;
        for row in 0..n {
            temperature[row] += delta[row];
            if !temperature[row].is_finite() || temperature[row] < 0.0 {
                return Err("thermal network solve produced an invalid temperature".to_owned());
            }
            if delta[row].abs() > 2.0e-13 * temperature[row].max(1.0) {
                iteration_converged = false;
            }
        }
        if iteration_converged {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err("thermal network solve failed to converge".to_owned());
    }
    let mut output = Vec::with_capacity(n * 4 + 1);
    let mut residual = 0.0;
    for row in 0..n {
        let conducted = -conductive_outflow(laplacian, &temperature, row, width);
        let radiated = emission[row] * temperature[row].powi(4);
        let stored = capacity[row] * (temperature[row] - previous[row]) / dt_s;
        let balance = incoming[row] + conducted - radiated - stored;
        residual += balance;
        output.extend_from_slice(&[temperature[row], conducted, radiated, stored]);
    }
    output.push(residual);
    if !output.iter().all(|value| value.is_finite()) {
        return Err("thermal network result is non-finite".to_owned());
    }
    Ok(output)
}

// Material probes supply two dense matrices, including unused entries.
// Reduce all lanes within one matrix, retaining the order of field errors.
fn validate_material_matrix(values: &[f64], name: &str) -> Result<(), String> {
    let finite = values
        .iter()
        .fold(true, |valid, value| valid & value.is_finite());
    if !finite {
        return Err(format!("{name} must contain only finite values"));
    }
    Ok(())
}

// Wide links can put a sparse material network far outside a narrow band.
// Skip only blocks of exact signed zeros. For finite nonnegative probes
// every difference is finite, and a sum starting at +0 cannot become -0
// through addition of signed zero terms. Retain dense arithmetic for
// negative probes, where a difference can overflow and 0 * inf is NaN.
fn material_outflow(laplacian: &[f64], temperature: &[f64], row: usize, nonnegative: bool) -> f64 {
    const BLOCK: usize = 8;
    let n = temperature.len();
    if !nonnegative {
        return conductive_outflow(laplacian, temperature, row, n - 1);
    }
    let center = temperature[row];
    let mut outflow = 0.0;
    let mut weights = laplacian[row * n..(row + 1) * n].chunks_exact(BLOCK);
    let mut neighbors = temperature.chunks_exact(BLOCK);
    for (block, probes) in weights.by_ref().zip(neighbors.by_ref()) {
        let bits = block
            .iter()
            .fold(0u64, |bits, value| bits | value.to_bits());
        if bits << 1 != 0 {
            for (&weight, &probe) in block.iter().zip(probes) {
                outflow += weight * (probe - center);
            }
        }
    }
    for (&weight, &probe) in weights.remainder().iter().zip(neighbors.remainder()) {
        outflow += weight * (probe - center);
    }
    outflow
}

/// Evaluate one backward-Euler material-property balance without owning the
/// material interpolation policy.
///
/// The Python resource owner evaluates temperature-dependent heat capacities
/// and conductance matrices, then sends those values here. This keeps table
/// interpolation, range checks, and the explicit reference solver in Python
/// while moving the repeated per-node balance arithmetic into the primary
/// Rust engine. The output is residuals, signed conducted heat, radiated heat,
/// stored heat, the initial Newton scaling slope, and the total balance in
/// that order.
pub fn thermal_material_balance(
    previous: &[f64],
    temperature: &[f64],
    incoming: &[f64],
    capacity: &[f64],
    laplacian: &[f64],
    emission: &[f64],
    initial_capacity: &[f64],
    initial_laplacian: &[f64],
    dt_s: f64,
) -> Result<Vec<f64>, String> {
    let n = previous.len();
    if n == 0
        || temperature.len() != n
        || incoming.len() != n
        || capacity.len() != n
        || emission.len() != n
        || initial_capacity.len() != n
    {
        return Err("thermal material balance vectors must have one value per node".to_owned());
    }
    let matrix_len = n
        .checked_mul(n)
        .ok_or("thermal material balance dimension overflow")?;
    if laplacian.len() != matrix_len || initial_laplacian.len() != matrix_len {
        return Err("thermal material balance Laplacian has the wrong dimensions".to_owned());
    }
    validate_vec(previous, "thermal previous temperature")?;
    validate_vec(temperature, "thermal probe temperature")?;
    validate_vec(incoming, "thermal incoming heat")?;
    validate_vec(capacity, "thermal heat capacity")?;
    validate_material_matrix(laplacian, "thermal conductance Laplacian")?;
    validate_vec(emission, "thermal emission")?;
    validate_vec(initial_capacity, "thermal initial heat capacity")?;
    validate_material_matrix(initial_laplacian, "thermal initial conductance Laplacian")?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err("thermal material balance interval must be finite and positive".to_owned());
    }
    if capacity.iter().any(|value| *value <= 0.0)
        || initial_capacity.iter().any(|value| *value <= 0.0)
        || emission.iter().any(|value| *value < 0.0)
    {
        return Err(
            "thermal material balance capacities must be positive and emission nonnegative"
                .to_owned(),
        );
    }

    let nonnegative = temperature.iter().all(|&value| value >= 0.0);
    let mut output = vec![0.0; n * 5 + 1];
    let (residual, rest) = output.split_at_mut(n);
    let (conducted, rest) = rest.split_at_mut(n);
    let (radiated, rest) = rest.split_at_mut(n);
    let (stored, rest) = rest.split_at_mut(n);
    let (initial_slope, _) = rest.split_at_mut(n);
    let mut total = 0.0;
    for row in 0..n {
        let laplacian_temperature = material_outflow(laplacian, temperature, row, nonnegative);
        let conducted_value = -laplacian_temperature;
        let radiated_value = emission[row] * temperature[row].powi(4);
        let stored_value = capacity[row] * (temperature[row] - previous[row]) / dt_s;
        residual[row] = stored_value + laplacian_temperature + radiated_value - incoming[row];
        conducted[row] = conducted_value;
        radiated[row] = radiated_value;
        stored[row] = stored_value;
        initial_slope[row] = initial_capacity[row] / dt_s
            + initial_laplacian[row * n + row]
            + 4.0 * emission[row] * previous[row].powi(3);
        total += incoming[row] + conducted_value - radiated_value - stored_value;
    }
    output[5 * n] = total;

    if !output.iter().all(|value| value.is_finite()) {
        return Err("thermal material balance result is non-finite".to_owned());
    }
    Ok(output)
}

// Controlled-load event-port wire layouts.  The Python resource owner keeps
// names, records, and receiver routing; Rust owns the deterministic state
// transition and priority allocation.  State fields are, in order:
// active fraction, tripped flag, last event code/time, trip/restart counts,
// peak temperature/time, initialized flag, next tick, pending trip/restart,
// and pending event time.  Config fields are maximum/restart temperature,
// response code (monitor/throttle/suspend = 0/1/2), throttle fraction, tick,
// heater load/below threshold, priority, heat fraction, and control-present.
const CONTROL_CONFIG_FIELDS: usize = 10;
const CONTROL_STATE_FIELDS: usize = 13;
const CONTROL_REQUEST_FIELDS: usize = 3;
const CONTROL_EVENT_FIELDS: usize = 5;

fn control_clock_tolerance(time_s: f64, next_tick_s: f64, tick_s: f64) -> f64 {
    let scale = 1.0_f64
        .max(time_s.abs())
        .max(next_tick_s.abs())
        .max(tick_s.abs());
    (8.0 * scale * f64::EPSILON).max(1.0e-12)
}

fn validate_control_inputs(
    config: &[f64],
    state: &[f64],
    temperatures: &[f64],
    nominal: Option<&[f64]>,
) -> Result<usize, String> {
    if config.len() % CONTROL_CONFIG_FIELDS != 0 {
        return Err("controlled-load config has the wrong dimensions".to_owned());
    }
    let count = config.len() / CONTROL_CONFIG_FIELDS;
    if count == 0 || state.len() != count * CONTROL_STATE_FIELDS || temperatures.len() != count {
        return Err("controlled-load state and temperatures have the wrong dimensions".to_owned());
    }
    if let Some(nominal) = nominal {
        if nominal.len() != count {
            return Err("controlled-load nominal loads have the wrong dimensions".to_owned());
        }
        validate_vec(nominal, "controlled-load nominal loads")?;
        if nominal.iter().any(|value| *value < 0.0) {
            return Err("controlled-load nominal loads must be nonnegative".to_owned());
        }
    }
    validate_vec(config, "controlled-load config")?;
    validate_vec(state, "controlled-load state")?;
    validate_vec(temperatures, "controlled-load temperatures")?;
    for row in config.chunks_exact(CONTROL_CONFIG_FIELDS) {
        if row[0] <= 0.0 || row[1] <= 0.0 || !(0.0..=2.0).contains(&row[2]) || row[2].fract() != 0.0
        {
            return Err("controlled-load thermal limits or response code are invalid".to_owned());
        }
        if row[1] > row[0] || !(0.0..=1.0).contains(&row[3]) || row[4] <= 0.0 || row[5] < 0.0 {
            return Err("controlled-load hysteresis or throttle settings are invalid".to_owned());
        }
        if row[6] < -1.0 || row[7].fract() != 0.0 || !(0.0..=1.0).contains(&row[8]) {
            return Err("controlled-load heater, priority, or heat fraction is invalid".to_owned());
        }
        if !(0.0..=1.0).contains(&row[9]) || row[9].fract() != 0.0 {
            return Err("controlled-load control flag is invalid".to_owned());
        }
    }
    Ok(count)
}

fn control_apply_trip(
    state: &mut [f64],
    config: &[f64],
    time_s: f64,
) -> [f64; CONTROL_EVENT_FIELDS] {
    let response = config[2] as i32;
    state[1] = 1.0;
    state[0] = match response {
        0 => 1.0,
        1 => config[3],
        _ => 0.0,
    };
    state[2] = 1.0;
    state[3] = time_s;
    state[4] += 1.0;
    let threshold = state[12];
    [1.0, time_s, threshold, config[0], 2.0]
}

/// Apply controller-clock hysteresis and return requests/heater demand.
///
/// Output layout is `state[13*n]`, then request rows
/// `[requested, withheld, heater_requested]` and one event row per load
/// `[kind, event_time, threshold_time, value, reason_code]`.  A zero event
/// kind means no event for that load in this transition.
pub fn controlled_load_prepare(
    config: &[f64],
    state: &[f64],
    temperatures: &[f64],
    nominal: &[f64],
    time_s: f64,
) -> Result<Vec<f64>, String> {
    if !time_s.is_finite() {
        return Err("controlled-load time must be finite".to_owned());
    }
    let count = validate_control_inputs(config, state, temperatures, Some(nominal))?;
    let mut next_state = state.to_vec();
    let mut output = vec![
        0.0;
        count * CONTROL_STATE_FIELDS
            + count * CONTROL_REQUEST_FIELDS
            + count * CONTROL_EVENT_FIELDS
    ];
    output[..count * CONTROL_STATE_FIELDS].copy_from_slice(&next_state);
    let requests_offset = count * CONTROL_STATE_FIELDS;
    let events_offset = requests_offset + count * CONTROL_REQUEST_FIELDS;
    for index in 0..count {
        let c = &config[index * CONTROL_CONFIG_FIELDS..(index + 1) * CONTROL_CONFIG_FIELDS];
        let s = &mut next_state[index * CONTROL_STATE_FIELDS..(index + 1) * CONTROL_STATE_FIELDS];
        let temperature = temperatures[index];
        let mut event = [0.0; CONTROL_EVENT_FIELDS];
        if c[9] > 0.5 {
            let previous_peak = s[6];
            if temperature > previous_peak {
                s[6] = temperature;
                s[7] = time_s;
            }
            let initialized = s[8] != 0.0;
            let mut next_tick = s[9];
            if !initialized {
                s[8] = 1.0;
                next_tick = time_s + c[4];
                if !next_tick.is_finite() {
                    return Err("controlled-load next tick is non-finite".to_owned());
                }
                s[9] = next_tick;
                if temperature >= c[0] {
                    event = control_apply_trip(s, c, time_s);
                    event[4] = 1.0;
                }
            } else {
                let tolerance = control_clock_tolerance(time_s, next_tick, c[4]);
                if time_s >= next_tick - tolerance {
                    let elapsed =
                        ((time_s - next_tick) / c[4] + tolerance / c[4]).floor() as i64 + 1;
                    if elapsed <= 0 || elapsed > 1_000_000 {
                        return Err(
                            "controlled-load clock exceeded its bounded tick history".to_owned()
                        );
                    }
                    s[9] = next_tick + (elapsed as f64) * c[4];
                    let tripped = s[1] != 0.0;
                    let pending_trip = s[10] != 0.0;
                    let pending_restart = s[11] != 0.0;
                    if (pending_restart || tripped) && temperature <= c[1] {
                        s[1] = 0.0;
                        s[0] = 1.0;
                        s[2] = 2.0;
                        s[3] = time_s;
                        s[5] += 1.0;
                        s[11] = 0.0;
                        event = [2.0, time_s, s[12], temperature, 0.0];
                    } else if (pending_trip || !tripped) && temperature >= c[0] {
                        event = control_apply_trip(s, c, time_s);
                        event[4] = 2.0;
                        s[10] = 0.0;
                    } else if pending_trip && temperature < c[0] {
                        s[10] = 0.0;
                    }
                    if pending_restart && temperature > c[1] {
                        s[11] = 0.0;
                    }
                }
            }
        }
        let requested = nominal[index] * if c[9] > 0.5 { s[0] } else { 1.0 };
        let heater_requested = if c[5] > 0.0 && c[6] >= 0.0 && temperature < c[6] {
            c[5]
        } else {
            0.0
        };
        output[requests_offset + index * CONTROL_REQUEST_FIELDS] = requested;
        output[requests_offset + index * CONTROL_REQUEST_FIELDS + 1] = nominal[index] - requested;
        output[requests_offset + index * CONTROL_REQUEST_FIELDS + 2] = heater_requested;
        output[events_offset + index * CONTROL_EVENT_FIELDS
            ..events_offset + (index + 1) * CONTROL_EVENT_FIELDS]
            .copy_from_slice(&event);
    }
    output[..count * CONTROL_STATE_FIELDS].copy_from_slice(&next_state);
    Ok(output)
}

/// Allocate served power by declared priority using the same stable ordering
/// as the Python reference: baseline, controlled rows, then heaters.
pub fn controlled_load_allocate(
    config: &[f64],
    requests: &[f64],
    heaters: &[f64],
    baseline: f64,
    available: f64,
) -> Result<Vec<f64>, String> {
    if !baseline.is_finite() || baseline < 0.0 || !available.is_finite() || available < 0.0 {
        return Err("controlled-load allocation inputs must be finite and nonnegative".to_owned());
    }
    let count = config.len() / CONTROL_CONFIG_FIELDS;
    if config.len() % CONTROL_CONFIG_FIELDS != 0
        || requests.len() != count
        || heaters.len() != count
    {
        return Err("controlled-load allocation vectors have the wrong dimensions".to_owned());
    }
    validate_vec(config, "controlled-load config")?;
    validate_vec(requests, "controlled-load requests")?;
    validate_vec(heaters, "controlled-load heaters")?;
    if requests.iter().any(|value| *value < 0.0) || heaters.iter().any(|value| *value < 0.0) {
        return Err("controlled-load requests must be nonnegative".to_owned());
    }
    let mut rows: Vec<(i64, usize, f64)> = Vec::with_capacity(1 + count * 2);
    rows.push((0, 0, baseline));
    for index in 0..count {
        rows.push((
            config[index * CONTROL_CONFIG_FIELDS + 7] as i64,
            index + 1,
            requests[index],
        ));
    }
    for index in 0..count {
        rows.push((
            config[index * CONTROL_CONFIG_FIELDS + 7] as i64,
            count + index + 1,
            heaters[index],
        ));
    }
    rows.sort_by(|left, right| right.0.cmp(&left.0).then_with(|| left.1.cmp(&right.1)));
    let mut remaining = available;
    let mut output = vec![0.0; count * 2 + 1];
    for (_, row_index, requested) in rows {
        let served = requested.min(remaining);
        remaining -= served;
        if row_index == 0 {
            output[count * 2] = served;
        } else if row_index <= count {
            output[row_index - 1] = served;
        } else {
            output[count + row_index - count - 1] = served;
        }
    }
    Ok(output)
}

/// Observe interval-end threshold crossings and arm the next controller
/// action. Output layout is state, one event row per load, then crossing flag
/// and crossing time per load.
pub fn controlled_load_observe(
    config: &[f64],
    state: &[f64],
    previous_temperature: &[f64],
    temperature: &[f64],
    start_s: f64,
    end_s: f64,
) -> Result<Vec<f64>, String> {
    if !start_s.is_finite() || !end_s.is_finite() || end_s < start_s {
        return Err("controlled-load observation interval is invalid".to_owned());
    }
    let count = validate_control_inputs(config, state, previous_temperature, None)?;
    if temperature.len() != count {
        return Err("controlled-load observed temperatures have the wrong dimensions".to_owned());
    }
    validate_vec(temperature, "controlled-load observed temperatures")?;
    let mut next_state = state.to_vec();
    let mut output =
        vec![0.0; count * CONTROL_STATE_FIELDS + count * CONTROL_EVENT_FIELDS + count * 2];
    let events_offset = count * CONTROL_STATE_FIELDS;
    let crossings_offset = events_offset + count * CONTROL_EVENT_FIELDS;
    for index in 0..count {
        let c = &config[index * CONTROL_CONFIG_FIELDS..(index + 1) * CONTROL_CONFIG_FIELDS];
        let s = &mut next_state[index * CONTROL_STATE_FIELDS..(index + 1) * CONTROL_STATE_FIELDS];
        let previous = previous_temperature[index];
        let current = temperature[index];
        let mut event = [0.0; CONTROL_EVENT_FIELDS];
        let mut crossing = 0.0;
        let mut crossing_time = 0.0;
        if c[9] > 0.5 {
            let previous_peak = s[6];
            if current > previous_peak {
                s[6] = current;
            }
            if current >= s[6] {
                s[7] = end_s;
            }
            let tripped = s[1] != 0.0;
            if !tripped && previous < c[0] && current >= c[0] {
                let fraction =
                    ((c[0] - previous) / (current - previous).max(1.0e-15)).clamp(0.0, 1.0);
                crossing_time = start_s + (end_s - start_s) * fraction;
                s[10] = 1.0;
                s[12] = crossing_time;
                crossing = 1.0;
                event = [3.0, crossing_time, s[9], c[0], 0.0];
            } else if tripped && previous > c[1] && current <= c[1] {
                let fraction =
                    ((previous - c[1]) / (previous - current).max(1.0e-15)).clamp(0.0, 1.0);
                crossing_time = start_s + (end_s - start_s) * fraction;
                s[11] = 1.0;
                s[12] = crossing_time;
                crossing = 1.0;
            }
        }
        output[events_offset + index * CONTROL_EVENT_FIELDS
            ..events_offset + (index + 1) * CONTROL_EVENT_FIELDS]
            .copy_from_slice(&event);
        output[crossings_offset + index * 2] = crossing;
        output[crossings_offset + index * 2 + 1] = crossing_time;
    }
    output[..count * CONTROL_STATE_FIELDS].copy_from_slice(&next_state);
    Ok(output)
}

#[cfg(feature = "python")]
pub fn register(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::prelude::*;

    use pyo3::types::PyBytes;

    fn encode_f64_bytes(py: Python<'_>, values: &[f64]) -> PyResult<Py<PyBytes>> {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: initialized f64 slices have no padding, all bytes
            // are valid u8, and PyBytes::new synchronously copies the data.
            // The local little-endian representation is the boundary ABI.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    values.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(values),
                )
            };
            Ok(PyBytes::new(py, bytes).unbind())
        }
        #[cfg(target_endian = "big")]
        {
            Ok(PyBytes::new_with(py, values.len() * 8, |output| {
                for (bytes, value) in output.chunks_exact_mut(8).zip(values) {
                    bytes.copy_from_slice(&value.to_le_bytes());
                }
                Ok(())
            })?
            .unbind())
        }
    }

    #[pyfunction]
    fn resource_earth_radiation_bytes(
        py: Python<'_>,
        position: Vec<f64>,
        sun_position: Vec<f64>,
        order: usize,
    ) -> PyResult<(Py<PyBytes>, Py<PyBytes>, Py<PyBytes>)> {
        if position.len() != 3 || sun_position.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "position and sun_position must have three values",
            ));
        }
        let (rays, weights, illumination) = earth_radiation(
            [position[0], position[1], position[2]],
            [sun_position[0], sun_position[1], sun_position[2]],
            order,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok((
            encode_f64_bytes(py, &rays)?,
            encode_f64_bytes(py, &weights)?,
            encode_f64_bytes(py, &illumination)?,
        ))
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn resource_advance_isotropic(
        old_temperature: f64,
        old_battery_energy_wh: f64,
        thermal_enabled: bool,
        power_enabled: bool,
        thermal: Vec<f64>,
        power: Vec<f64>,
        panels: Vec<f64>,
        sun_body: Vec<f64>,
        distance_scale: f64,
        shadow: f64,
        dt_s: f64,
        direct_area_m2: f64,
        position: Vec<f64>,
        sun_position: Vec<f64>,
        order: usize,
    ) -> PyResult<Vec<f64>> {
        if sun_body.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "sun_body must have three values",
            ));
        }
        if position.len() != 3 || sun_position.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "position and sun_position must have three values",
            ));
        }
        // A constant projected area does not require a body-frame transform.
        // Retain exactly the same ray weights, order, and advance arithmetic.
        let mut ray_data = Vec::new();
        if thermal_enabled {
            let (_, weights, illumination) = earth_radiation(
                [position[0], position[1], position[2]],
                [sun_position[0], sun_position[1], sun_position[2]],
                order,
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
            ray_data.reserve(weights.len() * 4);
            for (weight, surface_sun) in weights.iter().zip(&illumination) {
                ray_data.extend_from_slice(&[direct_area_m2, *weight, *surface_sun, 0.0]);
            }
        }
        advance(
            old_temperature,
            old_battery_energy_wh,
            thermal_enabled,
            power_enabled,
            &thermal,
            &power,
            &panels,
            [sun_body[0], sun_body[1], sun_body[2]],
            distance_scale,
            shadow,
            dt_s,
            direct_area_m2,
            &ray_data,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[pyfunction]
    fn resource_earth_radiation(
        position: Vec<f64>,
        sun_position: Vec<f64>,
        order: usize,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        if position.len() != 3 || sun_position.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "position and sun_position must have three values",
            ));
        }
        earth_radiation(
            [position[0], position[1], position[2]],
            [sun_position[0], sun_position[1], sun_position[2]],
            order,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn resource_advance(
        old_temperature: f64,
        old_battery_energy_wh: f64,
        thermal_enabled: bool,
        power_enabled: bool,
        thermal: Vec<f64>,
        power: Vec<f64>,
        panels: Vec<f64>,
        sun_body: Vec<f64>,
        distance_scale: f64,
        shadow: f64,
        dt_s: f64,
        direct_area_m2: f64,
        ray_data: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        if sun_body.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "sun_body must have three values",
            ));
        }
        advance(
            old_temperature,
            old_battery_energy_wh,
            thermal_enabled,
            power_enabled,
            &thermal,
            &power,
            &panels,
            [sun_body[0], sun_body[1], sun_body[2]],
            distance_scale,
            shadow,
            dt_s,
            direct_area_m2,
            &ray_data,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[pyfunction]
    fn resource_thermal_network_bytes(
        py: Python<'_>,
        previous: &[u8],
        incoming: &[u8],
        capacity: &[u8],
        laplacian: &[u8],
        emission: &[u8],
        dt_s: f64,
    ) -> PyResult<Py<PyBytes>> {
        fn decode(value: &[u8]) -> PyResult<std::borrow::Cow<'_, [f64]>> {
            crate::numeric_bytes::decode_f64_bytes(value).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(
                    "thermal network bytes must contain complete float64 values",
                )
            })
        }
        let previous = decode(previous)?;
        let incoming = decode(incoming)?;
        let capacity = decode(capacity)?;
        let laplacian = decode(laplacian)?;
        let emission = decode(emission)?;
        let result =
            thermal_network_step(&previous, &incoming, &capacity, &laplacian, &emission, dt_s)
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        encode_f64_bytes(py, &result)
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn resource_thermal_balance_bytes(
        py: Python<'_>,
        previous: &[u8],
        temperature: &[u8],
        incoming: &[u8],
        capacity: &[u8],
        laplacian: &[u8],
        emission: &[u8],
        initial_capacity: &[u8],
        initial_laplacian: &[u8],
        dt_s: f64,
    ) -> PyResult<Py<PyBytes>> {
        let previous = crate::numeric_bytes::decode_f64_bytes(previous)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let temperature = crate::numeric_bytes::decode_f64_bytes(temperature)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let incoming = crate::numeric_bytes::decode_f64_bytes(incoming)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let capacity = crate::numeric_bytes::decode_f64_bytes(capacity)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let laplacian = crate::numeric_bytes::decode_f64_bytes(laplacian)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let emission = crate::numeric_bytes::decode_f64_bytes(emission)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let initial_capacity = crate::numeric_bytes::decode_f64_bytes(initial_capacity)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let initial_laplacian = crate::numeric_bytes::decode_f64_bytes(initial_laplacian)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let result = thermal_material_balance(
            &previous,
            &temperature,
            &incoming,
            &capacity,
            &laplacian,
            &emission,
            &initial_capacity,
            &initial_laplacian,
            dt_s,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        encode_f64_bytes(py, &result)
    }

    #[pyfunction]
    fn resource_control_prepare_bytes(
        py: Python<'_>,
        config: &[u8],
        state: &[u8],
        temperatures: &[u8],
        nominal: &[u8],
        time_s: f64,
    ) -> PyResult<Py<PyBytes>> {
        let config = crate::numeric_bytes::decode_f64_bytes(config)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let state = crate::numeric_bytes::decode_f64_bytes(state)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let temperatures = crate::numeric_bytes::decode_f64_bytes(temperatures)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let nominal = crate::numeric_bytes::decode_f64_bytes(nominal)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let result = controlled_load_prepare(&config, &state, &temperatures, &nominal, time_s)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        encode_f64_bytes(py, &result)
    }

    #[pyfunction]
    fn resource_control_allocate_bytes(
        py: Python<'_>,
        config: &[u8],
        requests: &[u8],
        heaters: &[u8],
        baseline: f64,
        available: f64,
    ) -> PyResult<Py<PyBytes>> {
        let config = crate::numeric_bytes::decode_f64_bytes(config)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let requests = crate::numeric_bytes::decode_f64_bytes(requests)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let heaters = crate::numeric_bytes::decode_f64_bytes(heaters)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let result = controlled_load_allocate(&config, &requests, &heaters, baseline, available)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        encode_f64_bytes(py, &result)
    }

    #[pyfunction]
    fn resource_control_observe_bytes(
        py: Python<'_>,
        config: &[u8],
        state: &[u8],
        previous_temperature: &[u8],
        temperature: &[u8],
        start_s: f64,
        end_s: f64,
    ) -> PyResult<Py<PyBytes>> {
        let config = crate::numeric_bytes::decode_f64_bytes(config)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let state = crate::numeric_bytes::decode_f64_bytes(state)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let previous_temperature = crate::numeric_bytes::decode_f64_bytes(previous_temperature)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let temperature = crate::numeric_bytes::decode_f64_bytes(temperature)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let result = controlled_load_observe(
            &config,
            &state,
            &previous_temperature,
            &temperature,
            start_s,
            end_s,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        encode_f64_bytes(py, &result)
    }

    module.add_function(wrap_pyfunction!(resource_earth_radiation, module)?)?;
    module.add_function(wrap_pyfunction!(resource_earth_radiation_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(resource_advance_isotropic, module)?)?;
    heating::register(module)?;
    module.add_function(wrap_pyfunction!(resource_advance, module)?)?;
    module.add_function(wrap_pyfunction!(resource_thermal_network_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(resource_thermal_balance_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(resource_control_prepare_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(resource_control_allocate_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(resource_control_observe_bytes, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        advance, controlled_load_allocate, controlled_load_observe, controlled_load_prepare,
        earth_radiation, thermal_material_balance, thermal_network_step, CONTROL_CONFIG_FIELDS,
        CONTROL_EVENT_FIELDS, CONTROL_REQUEST_FIELDS, CONTROL_STATE_FIELDS,
    };

    #[test]
    fn quadrature_solid_angle_matches_apparent_disk() {
        let (_, weights, _) =
            earth_radiation([7000.0, 0.0, 0.0], [149_597_870.7, 0.0, 0.0], 16).unwrap();
        let actual: f64 = weights.iter().sum();
        let expected =
            2.0 * std::f64::consts::PI * (1.0 - (1.0 - (6378.137_f64 / 7000.0).powi(2)).sqrt());
        assert!((actual - expected).abs() < 1e-13);
    }

    #[test]
    fn power_and_thermal_step_closes_balances() {
        let values = advance(
            290.0,
            50.0,
            true,
            true,
            &[0.3, 0.8, 1.0, 4.0, 0.0, 0.3, 237.0, 1361.0, 10_000.0],
            &[100.0, 100.0, 0.95, 0.95, 0.95, 200.0, 200.0, 1.0, 1361.0],
            &[2.0, 1.0, 0.0, 0.0, 0.3],
            [1.0, 0.0, 0.0],
            1.0,
            1.0,
            1.0,
            1.0,
            &[],
        )
        .unwrap();
        assert!(values.iter().all(|value| value.is_finite()));
        assert!(values[12].abs() < 1e-12);
        // The implicit radiation solve is a finite-precision bisection; the
        // residual is at the sub-nanowatt level after 64 iterations.
        assert!(values[21].abs() < 1e-9);
    }

    #[test]
    fn fixed_network_step_conserves_conduction_and_heat() {
        let values = thermal_network_step(
            &[300.0, 290.0],
            &[20.0, 0.0],
            &[100.0, 200.0],
            &[1.0, -1.0, -1.0, 1.0],
            &[0.0, 0.0],
            10.0,
        )
        .unwrap();
        assert_eq!(values.len(), 9);
        assert!(values[0] > 300.0);
        assert!(values[4] > 290.0);
        assert!((values[1] + values[5]).abs() < 1.0e-12);
        assert!(values[8].abs() < 1.0e-10);
    }

    #[test]
    fn stiff_link_preserves_small_heat_inputs_and_temperature_differences() {
        let g = 10_000.0;
        let laplacian = [g, -g, -g, g];
        let previous = [300.0, 300.0];
        let incoming = [1.3, 0.0];
        let capacity = [1.0, 1.0];
        let emission = [0.0, 0.0];
        let result =
            thermal_network_step(&previous, &incoming, &capacity, &laplacian, &emission, 1.0)
                .unwrap();
        // Adding and subtracting the two backward-Euler equations.
        assert!((result[0] + result[4] - 601.3).abs() < 1e-12);
        assert!((result[0] - result[4] - 1.3 / (1.0 + 2.0 * g)).abs() < 1e-12);
        assert!((result[1] - g * (result[4] - result[0])).abs() < 1e-13);
        assert!(result[8].abs() < 1e-12);

        let probe = [300.0, 300.0 + 1e-10];
        let balance = thermal_material_balance(
            &previous, &probe, &incoming, &capacity, &laplacian, &emission, &capacity, &laplacian,
            1.0,
        )
        .unwrap();
        assert!((balance[2] - g * (probe[1] - probe[0])).abs() < 1e-13);
        assert_eq!(balance[2], -balance[3]);
    }

    #[test]
    fn fixed_network_bandwidth_checks_signed_zeros_tail_and_nonfinite_values() {
        let n = 11;
        let mut matrix = vec![-0.0; n * n];
        assert_eq!(super::thermal_bandwidth(&matrix, n).unwrap(), 0);
        matrix[9] = f64::from_bits(1);
        assert_eq!(super::thermal_bandwidth(&matrix, n).unwrap(), 9);
        matrix[10 * n] = -1.0;
        assert_eq!(super::thermal_bandwidth(&matrix, n).unwrap(), 10);
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            matrix[n * n - 1] = value;
            assert_eq!(
                super::thermal_bandwidth(&matrix, n).unwrap_err(),
                "thermal conductance Laplacian must contain only finite values"
            );
        }
    }

    #[test]
    fn fixed_network_matches_full_width_bitwise() {
        let n = 16;
        let previous: Vec<_> = (0..n).map(|i| 290.0 + i as f64).collect();
        let incoming: Vec<_> = (0..n).map(|i| (i % 3) as f64 * 50.0).collect();
        let capacity = vec![100.0; n];
        let emission = vec![2.5e-8; n];
        let mut laplacian = vec![0.0; n * n];
        // Isolated nodes, a chain, a band with fill-in, then a corner link.
        for offset in [0, 1, 4, n - 1] {
            if offset > 0 {
                for i in 0..n - offset {
                    let j = i + offset;
                    laplacian[i * n + i] += 2.0;
                    laplacian[j * n + j] += 2.0;
                    laplacian[i * n + j] -= 2.0;
                    laplacian[j * n + i] -= 2.0;
                }
            }
            let result =
                thermal_network_step(&previous, &incoming, &capacity, &laplacian, &emission, 5.0)
                    .unwrap();
            let dense = super::solve_thermal_network(
                &previous,
                &incoming,
                &capacity,
                &laplacian,
                &emission,
                5.0,
                n - 1,
            )
            .unwrap();
            assert_eq!(result.len(), dense.len());
            for (actual, expected) in result.iter().zip(dense) {
                assert_eq!(actual.to_bits(), expected.to_bits(), "offset {offset}");
            }
        }
    }

    #[test]
    fn fixed_network_widens_for_pivot_swaps_and_overflow() {
        // Force a swap in a direct input. The new pivot has a nonzero
        // coefficient two columns away that must survive elimination.
        let matrix = [-1.0, 1.0, 0.0, 2.0, -3.0, 1.0, 0.0, -1.0, 1.0];
        let previous = [300.0; 3];
        let capacity = [1.0; 3];
        let emission = [0.0; 3];
        let result = thermal_network_step(
            &previous,
            &[1.0, 0.0, 1.0],
            &capacity,
            &matrix,
            &emission,
            1.0,
        )
        .unwrap();
        assert_eq!([result[0], result[4], result[8]], [300.5, 301.0, 301.0]);

        // A non-finite first pivot contaminates the next diagonal through
        // 0 * NaN. Dense execution fails on temperature, not singularity.
        let matrix = [0.0, 0.0, 0.0, -1.0];
        let result = thermal_network_step(
            &[1.0e200, 300.0],
            &[0.0; 2],
            &[1.0; 2],
            &matrix,
            &[0.0; 2],
            1.0,
        );
        assert_eq!(
            result.unwrap_err(),
            "thermal network solve produced an invalid temperature"
        );
    }

    #[test]
    fn fixed_network_rejects_invalid_inputs() {
        assert!(thermal_network_step(&[300.0], &[0.0], &[0.0], &[0.0], &[0.0], 1.0).is_err());
        assert!(thermal_network_step(&[300.0], &[0.0], &[1.0], &[0.0], &[0.0], 0.0).is_err());
        assert!(thermal_network_step(
            &[300.0, 300.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[0.0; 3],
            &[0.0, 0.0],
            1.0,
        )
        .is_err());
    }

    #[test]
    fn material_balance_returns_terms_and_initial_slope() {
        let values = thermal_material_balance(
            &[300.0, 290.0],
            &[301.0, 291.0],
            &[20.0, 0.0],
            &[100.0, 200.0],
            &[1.0, -1.0, -1.0, 1.0],
            &[0.0, 0.0],
            &[90.0, 180.0],
            &[2.0, -2.0, -2.0, 2.0],
            10.0,
        )
        .unwrap();
        assert_eq!(values.len(), 11);
        // residual = stored + L*T + radiation - incoming
        assert_eq!(values[0], 0.0);
        assert_eq!(values[1], 10.0);
        // Conducted heat is the negative Laplacian product and cancels pairwise.
        assert_eq!(values[2] + values[3], 0.0);
        assert_eq!(values[4], 0.0);
        assert_eq!(values[5], 0.0);
        assert_eq!(values[6], 10.0);
        assert_eq!(values[7], 20.0);
        assert_eq!(values[8], 11.0);
        assert_eq!(values[9], 20.0);
        assert_eq!(values[10], -10.0);
    }

    #[test]
    fn sparse_material_probes_match_dense_bits_in_wire_order() {
        for n in [1usize, 7, 8, 19, 128] {
            let previous = vec![290.0; n];
            let mut probe: Vec<_> = (0..n).map(|i| 290.0 + (i % 7) as f64 / 3.0).collect();
            probe[0] = -0.0;
            let mut matrix = vec![-0.0; n * n];
            let mut initial = vec![0.0; n * n];
            for i in 1..n {
                matrix[i * n + i - 1] = -0.75;
                matrix[i * n + (i + n / 2) % n] = -2.5;
                matrix[i * n + n - 1] = f64::from_bits(1);
                initial[i * n + i] = i as f64;
            }
            let incoming = vec![1.25; n];
            let capacity = vec![10.0; n];
            let emission = vec![2.1e-8; n];
            let values = thermal_material_balance(
                &previous, &probe, &incoming, &capacity, &matrix, &emission, &capacity, &initial,
                0.5,
            )
            .unwrap();
            let mut total = 0.0;
            assert_eq!(values.len(), 5 * n + 1);
            for i in 0..n {
                let outflow = super::conductive_outflow(&matrix, &probe, i, n - 1);
                let stored = capacity[i] * (probe[i] - previous[i]) / 0.5;
                let emitted = emission[i] * probe[i].powi(4);
                let expected = [
                    stored + outflow + emitted - incoming[i],
                    -outflow,
                    emitted,
                    stored,
                    capacity[i] / 0.5
                        + initial[i * n + i]
                        + 4.0 * emission[i] * previous[i].powi(3),
                ];
                for (field, value) in expected.iter().enumerate() {
                    assert_eq!(values[field * n + i].to_bits(), value.to_bits());
                }
                total += incoming[i] + -outflow - emitted - stored;
            }
            assert_eq!(values[5 * n].to_bits(), total.to_bits());
            assert_eq!(values[n].to_bits(), (-0.0f64).to_bits());
        }
    }

    #[test]
    fn material_probes_preserve_matrix_errors_and_overflow() {
        let mut probe = [300.0; 9];
        let mut matrix = [-0.0; 81];
        let mut initial = [0.0; 81];
        let evaluate = |probe: &[f64], matrix: &[f64], initial: &[f64]| {
            thermal_material_balance(
                &[300.0; 9],
                probe,
                &[0.0; 9],
                &[1.0; 9],
                matrix,
                &[0.0; 9],
                &[1.0; 9],
                initial,
                1.0,
            )
        };
        initial[79] = f64::NAN;
        for invalid in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            matrix[80] = invalid;
            assert_eq!(
                evaluate(&probe, &matrix, &initial).unwrap_err(),
                "thermal conductance Laplacian must contain only finite values"
            );
        }
        matrix[80] = 0.0;
        assert_eq!(
            evaluate(&probe, &matrix, &initial).unwrap_err(),
            "thermal initial conductance Laplacian must contain only finite values"
        );
        initial[79] = 0.0;
        matrix[1] = f64::from_bits(1);
        probe[1] = 301.0;
        assert_eq!(
            evaluate(&probe, &matrix, &initial).unwrap()[9].to_bits(),
            (-f64::from_bits(1)).to_bits()
        );
        matrix[1] = 0.0;
        probe[0] = -1.0;
        matrix[8] = -2.0;
        assert_eq!(evaluate(&probe, &matrix, &initial).unwrap()[9], 602.0);
        probe[0] = -f64::MAX;
        probe[1] = f64::MAX;
        matrix[8] = 0.0;
        assert!(super::material_outflow(&matrix, &probe, 0, false).is_nan());
        assert_eq!(
            evaluate(&probe, &matrix, &initial).unwrap_err(),
            "thermal material balance result is non-finite"
        );
    }

    #[test]
    fn material_balance_rejects_mismatched_inputs() {
        assert!(thermal_material_balance(
            &[300.0],
            &[301.0],
            &[0.0],
            &[1.0],
            &[0.0, 0.0, 0.0],
            &[0.0],
            &[1.0],
            &[0.0],
            1.0,
        )
        .is_err());
        assert!(thermal_material_balance(
            &[300.0],
            &[301.0],
            &[0.0],
            &[1.0],
            &[0.0],
            &[0.0],
            &[1.0],
            &[0.0],
            0.0,
        )
        .is_err());
    }

    #[test]
    fn controlled_load_port_preserves_priority_and_hysteresis() {
        let config = [300.1, 299.9, 2.0, 0.5, 1.0, 0.0, -1.0, 10.0, 1.0, 1.0];
        assert_eq!(config.len(), CONTROL_CONFIG_FIELDS);
        let initial = [
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let prepared = controlled_load_prepare(&config, &initial, &[300.0], &[20.0], 0.0).unwrap();
        assert_eq!(
            prepared.len(),
            CONTROL_STATE_FIELDS + CONTROL_REQUEST_FIELDS + CONTROL_EVENT_FIELDS
        );
        assert_eq!(prepared[CONTROL_STATE_FIELDS], 20.0);
        assert_eq!(prepared[CONTROL_STATE_FIELDS + 1], 0.0);
        let state = &prepared[..CONTROL_STATE_FIELDS];
        let observed =
            controlled_load_observe(&config, state, &[300.0], &[300.2], 0.0, 1.0).unwrap();
        let event_offset = CONTROL_STATE_FIELDS;
        assert_eq!(observed[event_offset], 3.0);
        assert!((observed[event_offset + 1] - 0.5).abs() < 1.0e-12);
        let tripped = controlled_load_prepare(
            &config,
            &observed[..CONTROL_STATE_FIELDS],
            &[300.2],
            &[20.0],
            1.0,
        )
        .unwrap();
        assert_eq!(tripped[0], 0.0);
        assert_eq!(tripped[CONTROL_STATE_FIELDS + CONTROL_REQUEST_FIELDS], 1.0);
        let allocation = controlled_load_allocate(&config, &[0.0], &[0.0], 5.0, 5.0).unwrap();
        assert_eq!(allocation[0], 0.0);
        assert_eq!(allocation[1], 0.0);
        assert_eq!(allocation[2], 5.0);
    }
}
