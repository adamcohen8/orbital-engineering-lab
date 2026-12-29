//! Optional OGP-SGP4/SDP4 propagation in native TEME coordinates.
//!
//! OEL keeps TLE parsing, frame transforms, and scenario evidence in Python.
//! The pinned MIT-licensed `sgp4` crate evaluates the general-perturbations
//! equations in Rust using OEL's WGS-72 and improved-mode conventions.

use sgp4::{Constants, MinutesSinceEpoch, Orbit, PreparedPropagation, ResonanceState, WGS72};

// Vallado's XPDOTP converts rad/min to rev/day. Divide by the same
// rounded constant for numeric Kozai input in both scalar and dual paths.
// Multiplying by pi first can move the recovered motion across a resonance.
const XPDOTP: f64 = 1440.0 / std::f64::consts::TAU;

/// Numeric OGP input independent of TLE text, so fitted mean elements use the
/// same backend without manufacturing a TLE.
#[derive(Clone, Copy, Debug)]
pub struct Elements {
    pub epoch_jd_utc: f64,
    pub mean_motion_rev_day: f64,
    pub eccentricity: f64,
    pub inclination_deg: f64,
    pub raan_deg: f64,
    pub argp_deg: f64,
    pub mean_anomaly_deg: f64,
    pub bstar: f64,
}

impl Elements {
    pub fn from_array(values: [f64; 8]) -> Result<Self, String> {
        if !values.iter().all(|value| value.is_finite()) {
            return Err("OGP elements must be finite".into());
        }
        let result = Self {
            epoch_jd_utc: values[0],
            mean_motion_rev_day: values[1],
            eccentricity: values[2],
            inclination_deg: values[3],
            raan_deg: values[4],
            argp_deg: values[5],
            mean_anomaly_deg: values[6],
            bstar: values[7],
        };
        if result.epoch_jd_utc <= 0.0 || result.mean_motion_rev_day <= 0.0 {
            return Err("OGP epoch and mean motion must be positive".into());
        }
        if !(0.0..1.0).contains(&result.eccentricity)
            || !(0.0..=180.0).contains(&result.inclination_deg)
        {
            return Err("OGP eccentricity or inclination is out of range".into());
        }
        Ok(result)
    }
}

/// WGS-72 Brouwer mean motion (rad/min) and its partials in the input
/// order of Elements after epoch. This is an initialization diagnostic
/// only, not a state Jacobian or a propagator regime decision.
pub fn mean_motion_partials(elements: Elements) -> Result<(f64, [f64; 7]), String> {
    let (orbit, _) = sensitivity::seeded(elements)?;
    let result = orbit.mean_motion;
    Ok((result.value, std::array::from_fn(|k| result.tangent[k])))
}

#[path = "ogp_sensitivity.rs"]
pub mod sensitivity;
#[path = "ogp_sensitivity_batch.rs"]
pub mod sensitivity_batch;

#[cfg(test)]
#[path = "ogp_differential_tests.rs"]
mod differential_tests;

pub struct Propagator {
    constants: PreparedPropagation,
    resonance: Option<ResonanceState>,
}

impl Propagator {
    pub fn new(elements: Elements) -> Result<Self, String> {
        let orbit = Orbit::from_kozai_elements(
            &WGS72,
            elements.inclination_deg.to_radians(),
            elements.raan_deg.to_radians(),
            elements.eccentricity,
            elements.argp_deg.to_radians(),
            elements.mean_anomaly_deg.to_radians(),
            elements.mean_motion_rev_day / XPDOTP,
        )
        .map_err(|error| error.to_string())?;
        let constants = Constants::new(
            WGS72,
            sgp4::iau_epoch_to_sidereal_time,
            (elements.epoch_jd_utc - 2_451_545.0) / 365.25,
            elements.bstar,
            orbit,
        )
        .map_err(|error| error.to_string())?
        .into_prepared();
        let resonance = constants.initial_state();
        Ok(Self {
            constants,
            resonance,
        })
    }

    pub fn propagate(&mut self, tsince_min: f64) -> Result<([f64; 3], [f64; 3]), String> {
        if !tsince_min.is_finite() {
            return Err("OGP time offset must be finite".into());
        }
        // The resonance integrator commits only complete 720-minute steps.
        // Its fractional prediction does not alter that checkpoint. Queries
        // toward epoch can therefore reuse it until they cross the checkpoint.
        let mut resonance = if self.resonance.is_some_and(|state| {
            let checkpoint = state.t();
            (checkpoint != 0.0 && checkpoint.is_sign_positive() != tsince_min.is_sign_positive())
                || tsince_min.abs() < checkpoint.abs()
        }) {
            self.constants.initial_state()
        } else {
            self.resonance
        };
        // Deep-space propagation mutates resonance state before it can return
        // an error. Keep that mutation local until the full query succeeds so
        // a failed sample cannot poison a later query on this context.
        let prediction = self
            .constants
            .propagate_from_state(MinutesSinceEpoch(tsince_min), resonance.as_mut(), false)
            .map_err(|error| error.to_string())?;
        if !prediction
            .position
            .iter()
            .chain(&prediction.velocity)
            .all(|x| x.is_finite())
        {
            return Err("Non-finite OGP state".into());
        }
        self.resonance = resonance;
        Ok((prediction.position, prediction.velocity))
    }
}

pub struct BatchPrediction {
    pub positions: Vec<f64>,
    pub velocities: Vec<f64>,
    pub errors: Vec<(usize, String)>,
    pub workers_used: usize,
}

/// Below this object/sample work count, thread startup costs dominate.
pub const MIN_PARALLEL_BATCH_SAMPLES: usize = 4096;

pub fn propagate_batch(
    numeric_elements: &[f64],
    times_min: &[f64],
    samples_per_object: usize,
) -> Result<BatchPrediction, String> {
    propagate_batch_with_workers(numeric_elements, times_min, samples_per_object, 1)
}

/// Each worker owns complete object rows, including mutable resonance state.
/// Python supplies an execution-local upper bound; no global pool is changed.
pub fn propagate_batch_with_workers(
    numeric_elements: &[f64],
    times_min: &[f64],
    samples_per_object: usize,
    requested_workers: usize,
) -> Result<BatchPrediction, String> {
    if requested_workers == 0 {
        return Err("OGP batch workers must be positive".into());
    }
    if numeric_elements.is_empty() || numeric_elements.len() % 8 != 0 || samples_per_object == 0 {
        return Err("OGP batch requires element rows and time samples".into());
    }
    let objects = numeric_elements.len() / 8;
    if Some(times_min.len()) != objects.checked_mul(samples_per_object) {
        return Err("OGP batch time grid has an inconsistent shape".into());
    }
    let output_len = times_min
        .len()
        .checked_mul(3)
        .ok_or("OGP batch output size overflow")?;
    let workers = object_workers(objects, times_min.len(), requested_workers);
    let mut result = BatchPrediction {
        positions: vec![0.0; output_len],
        velocities: vec![0.0; output_len],
        errors: Vec::new(),
        workers_used: workers,
    };
    let mut positions = result.positions.as_mut_slice();
    let mut velocities = result.velocities.as_mut_slice();
    result.errors = run_object_workers(objects, workers, |first, count| {
        let start = first * samples_per_object;
        let len = count * samples_per_object;
        let elements = &numeric_elements[first * 8..(first + count) * 8];
        let times = &times_min[start..start + len];
        let pos = take_prefix(&mut positions, len * 3);
        let vel = take_prefix(&mut velocities, len * 3);
        move || propagate_object_rows(elements, times, samples_per_object, start, pos, vel)
    })?;
    Ok(result)
}

fn object_workers(objects: usize, samples: usize, requested: usize) -> usize {
    if samples < MIN_PARALLEL_BATCH_SAMPLES {
        return 1;
    }
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    requested.min(objects).min(available)
}

fn take_prefix<'a, T>(remaining: &mut &'a mut [T], len: usize) -> &'a mut [T] {
    let (prefix, rest) = std::mem::take(remaining).split_at_mut(len);
    *remaining = rest;
    prefix
}

type RowErrors = Vec<(usize, String)>;

/// Partition disjoint output slices on the owner thread. Each job receives
/// whole objects and joins in input order, independent of completion order.
fn run_object_workers<Job>(
    objects: usize,
    workers: usize,
    mut partition: impl FnMut(usize, usize) -> Job,
) -> Result<RowErrors, String>
where
    Job: FnOnce() -> RowErrors + Send,
{
    if workers == 1 {
        return Ok(partition(0, objects)());
    }
    std::thread::scope(|scope| {
        let mut first = 0;
        let mut handles = Vec::with_capacity(workers);
        for worker in 0..workers {
            let count = objects / workers + usize::from(worker < objects % workers);
            let handle = std::thread::Builder::new()
                .name(format!("oel-ogp-{worker}"))
                .spawn_scoped(scope, partition(first, count))
                .map_err(|error| format!("OGP worker creation failed: {error}"))?;
            handles.push(handle);
            first += count;
        }
        let mut errors = Vec::new();
        for handle in handles {
            errors.extend(
                handle
                    .join()
                    .map_err(|_| "OGP worker panicked".to_owned())?,
            );
        }
        Ok(errors)
    })
}

fn propagate_object_rows(
    numeric_elements: &[f64],
    times_min: &[f64],
    samples_per_object: usize,
    sample_offset: usize,
    positions: &mut [f64],
    velocities: &mut [f64],
) -> Vec<(usize, String)> {
    let objects = numeric_elements.len() / 8;
    let mut errors = Vec::new();
    for object in 0..objects {
        let values: [f64; 8] = numeric_elements[object * 8..object * 8 + 8]
            .try_into()
            .unwrap();
        let mut propagator = match Elements::from_array(values).and_then(Propagator::new) {
            Ok(value) => value,
            Err(error) => {
                for sample in 0..samples_per_object {
                    errors.push((
                        sample_offset + object * samples_per_object + sample,
                        error.clone(),
                    ));
                }
                continue;
            }
        };
        for sample in 0..samples_per_object {
            let index = object * samples_per_object + sample;
            match propagator.propagate(times_min[index]) {
                Ok((position, velocity)) => {
                    positions[index * 3..index * 3 + 3].copy_from_slice(&position);
                    velocities[index * 3..index * 3 + 3].copy_from_slice(&velocity);
                }
                Err(error) => errors.push((sample_offset + index, error)),
            }
        }
    }
    errors
}

/// Immutable observations and validated lower Cholesky factors, prepared once
/// per fit. Only candidate elements cross the Python boundary per evaluation.
pub struct ObservationBatch {
    times_jd_utc: Vec<f64>,
    observations: Vec<f64>,
    factors: Vec<f64>,
}

impl ObservationBatch {
    pub fn new(
        times_jd_utc: Vec<f64>,
        observations: Vec<f64>,
        factors: Vec<f64>,
    ) -> Result<Self, String> {
        let count = times_jd_utc.len();
        if count == 0 || observations.len() != 6 * count || factors.len() != 36 * count {
            return Err("OGP observation batch arrays have inconsistent shapes".into());
        }
        if !times_jd_utc
            .iter()
            .chain(&observations)
            .chain(&factors)
            .all(|value| value.is_finite())
        {
            return Err("OGP observation batch values must be finite".into());
        }
        for sample in 0..count {
            let factor = &factors[sample * 36..sample * 36 + 36];
            for row in 0..6 {
                if factor[row * 6 + row] <= 0.0 {
                    return Err("OGP whitening factor diagonal must be positive".into());
                }
                for column in row + 1..6 {
                    if factor[row * 6 + column] != 0.0 {
                        return Err("OGP whitening factors must be lower triangular".into());
                    }
                }
            }
        }
        Ok(Self {
            times_jd_utc,
            observations,
            factors,
        })
    }

    pub fn residuals(&self, elements: Elements) -> Result<Vec<f64>, String> {
        let mut propagator = Propagator::new(elements)?;
        let mut result = Vec::with_capacity(self.observations.len());
        for (sample, jd_utc) in self.times_jd_utc.iter().enumerate() {
            let (position, velocity) =
                propagator.propagate((*jd_utc - elements.epoch_jd_utc) * 1440.0)?;
            let predicted = [
                position[0],
                position[1],
                position[2],
                velocity[0],
                velocity[1],
                velocity[2],
            ];
            self.whiten(
                sample,
                predicted,
                [[0.; 0]; 6],
                &mut result,
                &mut Vec::new(),
            )?;
        }
        Ok(result)
    }

    /// Whiten predicted minus observed TEME state and its seven physical
    /// columns together. One initialization covers the entire fit mask.
    pub fn residuals_and_jacobian(
        &self,
        elements: Elements,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let propagator = sensitivity::DifferentialPropagator::new(elements)?;
        let mut residuals = Vec::with_capacity(self.observations.len());
        let mut jacobian = Vec::with_capacity(self.observations.len() * 7);
        for (sample, jd) in self.times_jd_utc.iter().enumerate() {
            let s = propagator.propagate((*jd - elements.epoch_jd_utc) * 1440.)?;
            let partials = s.jacobian.ok_or_else(|| {
                format!(
                    "Unsupported OGP derivative at fit sample {sample}: {:?}",
                    s.reason
                )
            })?;
            self.whiten(sample, s.state, partials, &mut residuals, &mut jacobian)?;
        }
        Ok((residuals, jacobian))
    }

    // N=0 specializes away the tangent work for ordinary residual calls.
    fn whiten<const N: usize>(
        &self,
        sample: usize,
        predicted: [f64; 6],
        mut partials: [[f64; N]; 6],
        residuals: &mut Vec<f64>,
        jacobian: &mut Vec<f64>,
    ) -> Result<(), String> {
        let observed = &self.observations[sample * 6..sample * 6 + 6];
        let factor = &self.factors[sample * 36..sample * 36 + 36];
        let mut whitened = [0.; 6];
        for row in 0..6 {
            let mut residual = predicted[row] - observed[row];
            for column in 0..row {
                let l = factor[row * 6 + column];
                residual -= l * whitened[column];
                for k in 0..N {
                    partials[row][k] -= l * partials[column][k];
                }
            }
            let diagonal = factor[row * 6 + row];
            whitened[row] = residual / diagonal;
            if !whitened[row].is_finite() {
                return Err("OGP residual block must be finite".into());
            }
            for entry in &mut partials[row] {
                *entry /= diagonal;
                if !entry.is_finite() {
                    return Err("OGP residual Jacobian must be finite".into());
                }
            }
            jacobian.extend_from_slice(&partials[row]);
        }
        residuals.extend_from_slice(&whitened);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{propagate_batch, propagate_batch_with_workers, Elements, Propagator};

    fn high_eccentric_resonant_elements() -> Elements {
        Elements::from_array([
            2_453_911.83215444,
            2.00491383,
            0.99,
            90.0,
            279.0717,
            0.0,
            0.0,
            0.00011873,
        ])
        .unwrap()
    }

    #[test]
    fn parallel_batch_preserves_bits_resonance_queries_and_error_order() {
        let mut elements = Vec::new();
        let mut times = Vec::new();
        let queries = [2880.0, 60.0, -1440.0, -720.0, 0.0, 720.0, f64::NAN];
        for object in 0..16 {
            let mut row = [
                2_460_310.5,
                if object % 2 == 0 { 15.5 } else { 1.0027 },
                0.0001,
                0.05,
                80.0,
                10.0,
                20.0,
                0.0,
            ];
            if object == 3 || object == 11 {
                row[2] = 1.1;
            }
            elements.extend_from_slice(&row);
            times.extend((0..513).map(|sample| queries[sample % queries.len()]));
        }
        let serial = propagate_batch(&elements, &times, 513).unwrap();
        for workers in [1, 2, 4, usize::MAX] {
            let parallel = propagate_batch_with_workers(&elements, &times, 513, workers).unwrap();
            assert_eq!(parallel.positions, serial.positions);
            assert_eq!(parallel.velocities, serial.velocities);
            assert_eq!(parallel.errors, serial.errors);
            assert!(parallel.errors.windows(2).all(|pair| pair[0].0 < pair[1].0));
            assert!(parallel.workers_used <= workers.min(16));
            if workers > 1 && std::thread::available_parallelism().unwrap().get() > 1 {
                assert!(parallel.workers_used > 1);
            }
        }
    }

    #[test]
    fn parallel_batch_keeps_small_or_single_object_work_serial_and_checks_inputs() {
        let row = [2_460_310.5, 15.5, 0.0001, 51.0, 80.0, 10.0, 20.0, 0.0];
        let small = propagate_batch_with_workers(&row.repeat(8), &[0.0; 8], 1, 4).unwrap();
        assert_eq!(small.workers_used, 1);
        let long = propagate_batch_with_workers(&row, &vec![0.0; 4096], 4096, 4).unwrap();
        assert_eq!(long.workers_used, 1);
        assert!(propagate_batch_with_workers(&row, &[0.0], 1, 0).is_err());
        assert!(propagate_batch_with_workers(&row, &[0.0], 2, 4).is_err());
        assert!(propagate_batch_with_workers(&[], &[], 0, 4).is_err());
    }

    #[test]
    fn prepared_inclination_preserves_original_constants_propagation() {
        for mean_motion in [15.3, 1.0027, 2.0] {
            let orbit = sgp4::Orbit::from_kozai_elements(
                &sgp4::WGS72,
                0.4,
                1.2,
                0.001,
                0.5,
                0.7,
                mean_motion / super::XPDOTP,
            )
            .unwrap();
            let constants = sgp4::Constants::new(
                sgp4::WGS72,
                sgp4::iau_epoch_to_sidereal_time,
                (2_460_310.5 - 2_451_545.0) / 365.25,
                0.0001,
                orbit,
            )
            .unwrap();
            let prepared = constants.clone().into_prepared();
            for compatibility_mode in [false, true] {
                for time in [-2880.0, -720.0, 0.0, 60.0, 720.0, 2880.0] {
                    let actual = prepared.propagate_from_state(
                        sgp4::MinutesSinceEpoch(time),
                        prepared.initial_state().as_mut(),
                        compatibility_mode,
                    );
                    let expected = constants.propagate_from_state(
                        sgp4::MinutesSinceEpoch(time),
                        constants.initial_state().as_mut(),
                        compatibility_mode,
                    );
                    match (actual, expected) {
                        (Ok(actual), Ok(expected)) => {
                            for axis in 0..3 {
                                assert_eq!(
                                    actual.position[axis].to_bits(),
                                    expected.position[axis].to_bits()
                                );
                                assert_eq!(
                                    actual.velocity[axis].to_bits(),
                                    expected.velocity[axis].to_bits()
                                );
                            }
                        }
                        (Err(actual), Err(expected)) => {
                            assert_eq!(actual.to_string(), expected.to_string())
                        }
                        _ => panic!("prepared and original propagation must agree"),
                    }
                }
            }
        }
    }

    #[test]
    fn resonance_restarts_for_queries_toward_and_across_epoch() {
        let elements =
            Elements::from_array([2_460_310.5, 1.0027, 0.0001, 0.05, 80.0, 10.0, 20.0, 0.0])
                .unwrap();
        let mut reused = Propagator::new(elements).unwrap();
        for time in [-2880.0, -1440.0, -720.0, 0.0, 720.0, 0.0] {
            let actual = reused.propagate(time).unwrap();
            let expected = Propagator::new(elements).unwrap().propagate(time).unwrap();
            for axis in 0..3 {
                assert!((actual.0[axis] - expected.0[axis]).abs() < 1.0e-9);
                assert!((actual.1[axis] - expected.1[axis]).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn resonant_queries_toward_epoch_match_fresh_contexts_bitwise() {
        for row in [
            [2_460_310.5, 1.0027, 0.0001, 0.05, 80.0, 10.0, 20.0, 0.0],
            [2_460_310.5, 2.006, 0.74, 63.4, 120.0, 270.0, 10.0, 0.0],
        ] {
            let elements = Elements::from_array(row).unwrap();
            let mut reused = Propagator::new(elements).unwrap();
            for sign in [-1.0, 1.0] {
                let boundary = 60.0_f64 * 720.0;
                for offset in [
                    boundary + 719.5,
                    boundary + 60.0,
                    boundary,
                    f64::from_bits(boundary.to_bits() - 1),
                    boundary - 0.25,
                    0.0,
                    1441.0,
                ] {
                    let time = sign * offset;
                    let actual = reused.propagate(time).unwrap();
                    let expected = Propagator::new(elements).unwrap().propagate(time).unwrap();
                    assert_eq!(actual.0.map(f64::to_bits), expected.0.map(f64::to_bits));
                    assert_eq!(actual.1.map(f64::to_bits), expected.1.map(f64::to_bits));
                    if offset >= boundary {
                        assert_eq!(reused.resonance.unwrap().t(), sign * boundary);
                    }
                }
            }
        }
    }

    #[test]
    fn failed_resonant_query_does_not_poison_an_earlier_valid_query() {
        let elements = high_eccentric_resonant_elements();
        let mut reused = Propagator::new(elements).unwrap();

        reused.propagate(60.0).unwrap();
        let error = reused.propagate(600_000.0).unwrap_err();
        assert!(error.contains("semi-latus rectum is negative"), "{error}");

        let actual = reused.propagate(500_000.0).unwrap();
        let expected = Propagator::new(elements)
            .unwrap()
            .propagate(500_000.0)
            .unwrap();
        for axis in 0..3 {
            assert!((actual.0[axis] - expected.0[axis]).abs() < 1.0e-9);
            assert!((actual.1[axis] - expected.1[axis]).abs() < 1.0e-12);
        }
    }

    #[test]
    fn failed_resonant_batch_sample_remains_sparse_and_continues() {
        let elements = high_eccentric_resonant_elements();
        let values = [
            elements.epoch_jd_utc,
            elements.mean_motion_rev_day,
            elements.eccentricity,
            elements.inclination_deg,
            elements.raan_deg,
            elements.argp_deg,
            elements.mean_anomaly_deg,
            elements.bstar,
        ];
        let batch = propagate_batch(&values, &[60.0, 600_000.0, 500_000.0], 3).unwrap();

        assert_eq!(batch.errors.len(), 1);
        assert_eq!(batch.errors[0].0, 1);
        assert!(batch.errors[0].1.contains("semi-latus rectum is negative"));
        assert_eq!(&batch.positions[3..6], &[0.0; 3]);
        assert_eq!(&batch.velocities[3..6], &[0.0; 3]);

        let expected = Propagator::new(elements)
            .unwrap()
            .propagate(500_000.0)
            .unwrap();
        for axis in 0..3 {
            assert!((batch.positions[6 + axis] - expected.0[axis]).abs() < 1.0e-9);
            assert!((batch.velocities[6 + axis] - expected.1[axis]).abs() < 1.0e-12);
        }
    }
}
