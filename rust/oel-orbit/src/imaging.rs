//! Small, callback-free imaging response kernels.
//!
//! Workflow policy and product ledgers remain in Python.  This module owns the
//! repeated first-order response arithmetic used by optical collection and
//! calibrated SAR image-power metrics so those stages have the same strict
//! Rust admission contract as the rest of the numerical core.

fn finite(value: f64, field: &str) -> Result<f64, String> {
    if !value.is_finite() {
        return Err(format!("{field} must be finite"));
    }
    Ok(value)
}

fn positive(value: f64, field: &str) -> Result<f64, String> {
    let value = finite(value, field)?;
    if value <= 0.0 {
        return Err(format!("{field} must be positive"));
    }
    Ok(value)
}

/// First-order directional optical resolution ledger.
///
/// The returned values are, in order, diffraction-limited resolution, ground
/// sample distance, sampling-limited resolution, effective resolution, and
/// projection cosine.  Distances are metres and the input slant range is km.
pub fn optical_quality_metrics(
    slant_range_km: f64,
    incidence_angle_rad: f64,
    wavelength_m: f64,
    aperture_m: f64,
    focal_length_m: f64,
    detector_pitch_m: f64,
) -> Result<[f64; 5], String> {
    let range_km = positive(slant_range_km, "slant_range_km")?;
    let incidence = finite(incidence_angle_rad, "incidence_angle_rad")?;
    let wavelength = positive(wavelength_m, "wavelength_m")?;
    let aperture = positive(aperture_m, "aperture_m")?;
    let focal_length = positive(focal_length_m, "focal_length_m")?;
    let detector_pitch = positive(detector_pitch_m, "detector_pitch_m")?;
    let range_m = range_km * 1000.0;
    let projection = incidence.cos().max(1.0e-6);
    let diffraction = 1.22 * wavelength * range_m / aperture / projection;
    let gsd = detector_pitch * range_m / focal_length / projection;
    let sampling = 2.0 * gsd;
    let effective = diffraction.max(sampling);
    Ok([diffraction, gsd, sampling, effective, projection])
}

fn nonnegative(value: f64, field: &str) -> Result<f64, String> {
    let value = finite(value, field)?;
    if value < 0.0 {
        return Err(format!("{field} must be nonnegative"));
    }
    Ok(value)
}

fn db_from_ratio(numerator: f64, denominator: f64, field: &str) -> Result<f64, String> {
    let numerator = nonnegative(numerator, &format!("{field}.numerator"))?;
    let denominator = nonnegative(denominator, &format!("{field}.denominator"))?;
    if numerator == 0.0 && denominator == 0.0 {
        return Err(format!("{field} is undefined when both powers are zero"));
    }
    if numerator == 0.0 {
        return Ok(f64::NEG_INFINITY);
    }
    if denominator == 0.0 {
        return Ok(f64::INFINITY);
    }
    Ok(10.0 * (numerator / denominator).log10())
}

const BOLTZMANN_J_K: f64 = 1.380_649e-23;

fn optional_positive(value: Option<f64>, field: &str) -> Result<Option<f64>, String> {
    value.map(|item| positive(item, field)).transpose()
}

/// Transparent radar-equation NESZ ledger matching ``PhysicsNESZ``.
#[allow(clippy::too_many_arguments)]
pub fn sar_nesz_from_physics(
    transmit_power_w: f64,
    tx_gain_linear: f64,
    rx_gain_linear: f64,
    wavelength_m: f64,
    slant_range_m: f64,
    system_noise_temperature_k: f64,
    noise_bandwidth_hz: f64,
    resolution_cell_area_m2: f64,
    loss_linear: f64,
    processing_gain_linear: f64,
    reference_aperture_angle_rad: Option<f64>,
    aperture_gain_exponent: f64,
    pulse_energy_j: Option<f64>,
    pulse_repetition_frequency_hz: Option<f64>,
    declared_coherent_pulses: Option<f64>,
    aperture_angle_span_rad: Option<f64>,
    actual_slant_range_m: Option<f64>,
    actual_resolution_cell_area_m2: Option<f64>,
    coherent_pulses_override: Option<f64>,
    coherent_weighting_loss_linear: Option<f64>,
    slant_range_history_m: Option<Vec<f64>>,
    two_way_gain_history_linear: Option<Vec<f64>>,
    integration_sample_times_s: Option<Vec<f64>>,
    integration_sample_weights_s: Option<Vec<f64>>,
) -> Result<f64, String> {
    let transmit_power_w = positive(transmit_power_w, "transmit_power_w")?;
    let tx_gain_linear = positive(tx_gain_linear, "tx_gain_linear")?;
    let rx_gain_linear = positive(rx_gain_linear, "rx_gain_linear")?;
    let wavelength_m = positive(wavelength_m, "wavelength_m")?;
    let slant_range_m = positive(slant_range_m, "slant_range_m")?;
    let temperature = positive(system_noise_temperature_k, "system_noise_temperature_k")?;
    let noise_bandwidth_hz = positive(noise_bandwidth_hz, "noise_bandwidth_hz")?;
    let resolution_cell_area_m2 = positive(resolution_cell_area_m2, "resolution_cell_area_m2")?;
    let loss_linear = positive(loss_linear, "loss_linear")?;
    let processing_gain_base = positive(processing_gain_linear, "processing_gain_linear")?;
    let reference_aperture_angle_rad =
        optional_positive(reference_aperture_angle_rad, "reference_aperture_angle_rad")?;
    let aperture_gain_exponent = positive(aperture_gain_exponent, "aperture_gain_exponent")?;
    let pulse_energy_j = optional_positive(pulse_energy_j, "pulse_energy_j")?;
    let pulse_repetition_frequency_hz = optional_positive(
        pulse_repetition_frequency_hz,
        "pulse_repetition_frequency_hz",
    )?;
    if pulse_energy_j.is_some() != pulse_repetition_frequency_hz.is_some() {
        return Err("pulse energy and repetition frequency are required together".into());
    }
    if let (Some(energy), Some(prf)) = (pulse_energy_j, pulse_repetition_frequency_hz) {
        if (transmit_power_w - energy * prf).abs() > 1.0e-12
            && (transmit_power_w - energy * prf).abs()
                > 1.0e-9 * transmit_power_w.max((energy * prf).abs())
        {
            return Err(
                "transmit_power_w must equal pulse energy times repetition frequency".into(),
            );
        }
    }
    let declared_coherent_pulses = optional_positive(declared_coherent_pulses, "coherent_pulses")?;
    let coherent_pulses = coherent_pulses_override
        .or(declared_coherent_pulses)
        .unwrap_or(1.0);
    let coherent_pulses = positive(coherent_pulses, "coherent_pulses")?;
    let coherent_weighting_loss_linear = optional_positive(
        coherent_weighting_loss_linear,
        "coherent_weighting_loss_linear",
    )?;
    let use_waveform_energy = pulse_energy_j.is_some();
    let (signal_scale, noise_scale) = if use_waveform_energy {
        (
            pulse_energy_j.unwrap() * coherent_pulses,
            BOLTZMANN_J_K * temperature,
        )
    } else {
        (
            transmit_power_w,
            BOLTZMANN_J_K * temperature * noise_bandwidth_hz,
        )
    };
    let mut processing_gain = processing_gain_base;
    if !use_waveform_energy {
        processing_gain *= coherent_pulses;
    }
    if let Some(loss) = coherent_weighting_loss_linear {
        processing_gain *= loss;
    }
    if let Some(reference) = reference_aperture_angle_rad {
        let span = positive(
            aperture_angle_span_rad.ok_or_else(|| {
                "aperture_angle_span_rad is required for aperture-dependent NESZ".to_string()
            })?,
            "aperture_angle_span_rad",
        )?;
        processing_gain *= (span / reference).powf(aperture_gain_exponent);
    }
    let actual_range = actual_slant_range_m.unwrap_or(slant_range_m);
    let actual_range = positive(actual_range, "slant_range_m")?;
    let actual_area = actual_resolution_cell_area_m2.unwrap_or(resolution_cell_area_m2);
    let actual_area = positive(actual_area, "resolution_cell_area_m2")?;
    let ranges = slant_range_history_m;
    let gains = two_way_gain_history_linear;
    if ranges.is_none() && gains.is_some() {
        return Err("two-way gain history requires slant range history".into());
    }
    let propagation_factor = if let Some(range_values) = ranges {
        if range_values.is_empty() {
            return Err("slant_range_history_m must contain at least one sample".into());
        }
        if let Some(gain_values) = gains.as_ref() {
            if gain_values.len() != range_values.len() {
                return Err(
                    "range and two-way gain histories must have equal sample counts".into(),
                );
            }
        }
        let mut weights = Vec::with_capacity(range_values.len());
        if let Some(explicit) = integration_sample_weights_s {
            if explicit.len() != range_values.len() {
                return Err("integration weights must match range-history samples".into());
            }
            weights.extend(explicit);
        } else if let Some(times) = integration_sample_times_s {
            if times.len() != range_values.len() {
                return Err("integration times must match range-history samples".into());
            }
            if times.iter().any(|value| !value.is_finite()) {
                return Err("integration_sample_times_s must be finite".into());
            }
            if times.windows(2).any(|pair| pair[1] <= pair[0]) {
                return Err("integration times must be strictly increasing".into());
            }
            if times.len() == 1 {
                weights.push(1.0);
            } else {
                weights.push(0.5 * (times[1] - times[0]));
                for index in 1..times.len() - 1 {
                    weights.push(0.5 * (times[index + 1] - times[index - 1]));
                }
                weights.push(0.5 * (times[times.len() - 1] - times[times.len() - 2]));
            }
        } else {
            weights.resize(range_values.len(), 1.0);
        }
        if weights
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err("integration weights must be positive and finite".into());
        }
        let weight_sum: f64 = weights.iter().sum();
        if !weight_sum.is_finite() || weight_sum <= 0.0 {
            return Err("integration weights must sum to a positive finite value".into());
        }
        let mut weighted = 0.0;
        for (index, range) in range_values.iter().enumerate() {
            let range = positive(*range, "slant_range_history_m")?;
            let gain = gains
                .as_ref()
                .map(|values| positive(values[index], "two_way_gain_history_linear"))
                .transpose()?
                .unwrap_or(1.0);
            weighted += weights[index] * gain / range.powi(4);
        }
        let mut factor = weighted / weight_sum;
        if gains.is_none() {
            factor *= tx_gain_linear * rx_gain_linear;
        }
        factor
    } else {
        tx_gain_linear * rx_gain_linear / actual_range.powi(4)
    };
    let mut denominator =
        signal_scale * wavelength_m.powi(2) * actual_area * processing_gain * propagation_factor;
    denominator /= (4.0 * std::f64::consts::PI).powi(3) * loss_linear;
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err("radar-equation sigma-zero coefficient is not finite and positive".into());
    }
    let ratio = noise_scale / denominator;
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err("NESZ ratio is not finite and positive".into());
    }
    Ok(10.0 * ratio.log10())
}

#[derive(Clone, Copy, Debug)]
struct SweepEvent {
    point: f64,
    start_known: i128,
    end_known: i128,
    start_possible: i128,
    end_possible: i128,
}

fn clamp_weight(value: i128, total: i128) -> i128 {
    value.max(0).min(total)
}

fn normalize_sweep_intervals(
    values: &[f64],
    domain_start: f64,
    domain_end: f64,
) -> Result<Vec<(f64, f64)>, String> {
    if values.len() % 2 != 0 {
        return Err("weighted sweep interval rows must contain pairs".into());
    }
    let mut intervals = Vec::new();
    for pair in values.chunks_exact(2) {
        let left = pair[0].max(domain_start);
        let right = pair[1].min(domain_end);
        if !left.is_finite() || !right.is_finite() {
            return Err("weighted sweep intervals must be finite".into());
        }
        if right < left {
            continue;
        }
        intervals.push((left, right));
    }
    intervals.sort_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.total_cmp(&right.1))
    });
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(intervals.len());
    for (left, right) in intervals {
        if let Some(last) = merged.last_mut() {
            // Interval boundaries are part of the exact rolling-window
            // contract.  A one-ULP gap must remain a gap, just as it does in
            // the independent Python witness sweep.  Tolerances here would
            // silently turn a strict temporal miss into a pass.
            if left <= last.1 {
                last.1 = last.1.max(right);
                continue;
            }
        }
        merged.push((left, right));
    }
    Ok(merged)
}

/// Exact weighted coverage bounds for the continuous rolling-window sweep.
///
/// Each inner interval row is `[left, right, ...]`.  The function returns
/// decimal strings for the integer numerators so Python can preserve the
/// existing arbitrary-width exact score contract without converting through a
/// floating-point ABI.  The Python owner retains witness construction and
/// presentation; these three values are the native decision arithmetic.
pub fn weighted_sweep(
    weights: &[String],
    known: &[Vec<f64>],
    possible: &[Vec<f64>],
    domain_start: f64,
    domain_end: f64,
) -> Result<(String, String, String), String> {
    if weights.is_empty() || known.len() != weights.len() || possible.len() != weights.len() {
        return Err("weighted sweep cell dimensions are inconsistent".into());
    }
    if !domain_start.is_finite() || !domain_end.is_finite() || domain_end < domain_start {
        return Err("weighted sweep domain must be finite and ordered".into());
    }
    let mut parsed_weights = Vec::with_capacity(weights.len());
    let mut total = 0_i128;
    for value in weights {
        let weight = value
            .parse::<i128>()
            .map_err(|_| "weighted sweep weights must be signed integer strings".to_string())?;
        if weight <= 0 {
            return Err("weighted sweep weights must be positive".into());
        }
        total = total
            .checked_add(weight)
            .ok_or_else(|| "weighted sweep total weight overflow".to_string())?;
        parsed_weights.push(weight);
    }
    let mut events = Vec::new();
    for (index, weight) in parsed_weights.iter().enumerate() {
        for (values, is_known) in [(&known[index], true), (&possible[index], false)] {
            for (left, right) in normalize_sweep_intervals(values, domain_start, domain_end)? {
                let mut start = SweepEvent {
                    point: left,
                    start_known: 0,
                    end_known: 0,
                    start_possible: 0,
                    end_possible: 0,
                };
                let mut end = SweepEvent {
                    point: right,
                    start_known: 0,
                    end_known: 0,
                    start_possible: 0,
                    end_possible: 0,
                };
                if is_known {
                    start.start_known = *weight;
                    end.end_known = *weight;
                } else {
                    start.start_possible = *weight;
                    end.end_possible = *weight;
                }
                events.push(start);
                events.push(end);
            }
        }
    }
    events.push(SweepEvent {
        point: domain_start,
        start_known: 0,
        end_known: 0,
        start_possible: 0,
        end_possible: 0,
    });
    events.push(SweepEvent {
        point: domain_end,
        start_known: 0,
        end_known: 0,
        start_possible: 0,
        end_possible: 0,
    });
    events.sort_by(|left, right| left.point.total_cmp(&right.point));
    let mut current_known = 0_i128;
    let mut current_possible = 0_i128;
    let mut lower = total;
    let mut upper = total;
    let mut index = 0;
    while index < events.len() {
        let point = events[index].point;
        let mut start_known = 0_i128;
        let mut end_known = 0_i128;
        let mut start_possible = 0_i128;
        let mut end_possible = 0_i128;
        let mut next = index;
        while next < events.len() && events[next].point == point {
            start_known = start_known
                .checked_add(events[next].start_known)
                .ok_or_else(|| "weighted sweep event overflow".to_string())?;
            end_known = end_known
                .checked_add(events[next].end_known)
                .ok_or_else(|| "weighted sweep event overflow".to_string())?;
            start_possible = start_possible
                .checked_add(events[next].start_possible)
                .ok_or_else(|| "weighted sweep event overflow".to_string())?;
            end_possible = end_possible
                .checked_add(events[next].end_possible)
                .ok_or_else(|| "weighted sweep event overflow".to_string())?;
            next += 1;
        }
        let endpoint_known = current_known
            .checked_add(start_known)
            .ok_or_else(|| "weighted sweep state overflow".to_string())?;
        let endpoint_possible = current_possible
            .checked_add(start_possible)
            .ok_or_else(|| "weighted sweep state overflow".to_string())?;
        lower = lower.min(clamp_weight(endpoint_known, total));
        upper = upper.min(clamp_weight(endpoint_possible, total));
        current_known = endpoint_known
            .checked_sub(end_known)
            .ok_or_else(|| "weighted sweep state underflow".to_string())?;
        current_possible = endpoint_possible
            .checked_sub(end_possible)
            .ok_or_else(|| "weighted sweep state underflow".to_string())?;
        if next < events.len() && events[next].point > point {
            lower = lower.min(clamp_weight(current_known, total));
            upper = upper.min(clamp_weight(current_possible, total));
        }
        index = next;
    }
    Ok((lower.to_string(), upper.to_string(), total.to_string()))
}

/// Return calibrated image-power SNR, CNR, and SCR in dB.
pub fn sar_metrics_from_powers(
    signal_power_linear: f64,
    clutter_power_linear: f64,
    noise_power_linear: f64,
) -> Result<[f64; 3], String> {
    Ok([
        db_from_ratio(signal_power_linear, noise_power_linear, "snr")?,
        db_from_ratio(clutter_power_linear, noise_power_linear, "cnr")?,
        db_from_ratio(signal_power_linear, clutter_power_linear, "scr")?,
    ])
}

#[cfg(feature = "python")]
mod python {
    use super::*;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[pyfunction]
    fn imaging_optical_quality_metrics(
        slant_range_km: f64,
        incidence_angle_rad: f64,
        wavelength_m: f64,
        aperture_m: f64,
        focal_length_m: f64,
        detector_pitch_m: f64,
    ) -> PyResult<Vec<f64>> {
        optical_quality_metrics(
            slant_range_km,
            incidence_angle_rad,
            wavelength_m,
            aperture_m,
            focal_length_m,
            detector_pitch_m,
        )
        .map(|values| values.to_vec())
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn imaging_sar_metrics_from_powers(
        signal_power_linear: f64,
        clutter_power_linear: f64,
        noise_power_linear: f64,
    ) -> PyResult<Vec<f64>> {
        sar_metrics_from_powers(
            signal_power_linear,
            clutter_power_linear,
            noise_power_linear,
        )
        .map(|values| values.to_vec())
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn imaging_sar_nesz_from_physics(
        transmit_power_w: f64,
        tx_gain_linear: f64,
        rx_gain_linear: f64,
        wavelength_m: f64,
        slant_range_m: f64,
        system_noise_temperature_k: f64,
        noise_bandwidth_hz: f64,
        resolution_cell_area_m2: f64,
        loss_linear: f64,
        processing_gain_linear: f64,
        reference_aperture_angle_rad: Option<f64>,
        aperture_gain_exponent: f64,
        pulse_energy_j: Option<f64>,
        pulse_repetition_frequency_hz: Option<f64>,
        declared_coherent_pulses: Option<f64>,
        aperture_angle_span_rad: Option<f64>,
        actual_slant_range_m: Option<f64>,
        actual_resolution_cell_area_m2: Option<f64>,
        coherent_pulses_override: Option<f64>,
        coherent_weighting_loss_linear: Option<f64>,
        slant_range_history_m: Option<Vec<f64>>,
        two_way_gain_history_linear: Option<Vec<f64>>,
        integration_sample_times_s: Option<Vec<f64>>,
        integration_sample_weights_s: Option<Vec<f64>>,
    ) -> PyResult<f64> {
        sar_nesz_from_physics(
            transmit_power_w,
            tx_gain_linear,
            rx_gain_linear,
            wavelength_m,
            slant_range_m,
            system_noise_temperature_k,
            noise_bandwidth_hz,
            resolution_cell_area_m2,
            loss_linear,
            processing_gain_linear,
            reference_aperture_angle_rad,
            aperture_gain_exponent,
            pulse_energy_j,
            pulse_repetition_frequency_hz,
            declared_coherent_pulses,
            aperture_angle_span_rad,
            actual_slant_range_m,
            actual_resolution_cell_area_m2,
            coherent_pulses_override,
            coherent_weighting_loss_linear,
            slant_range_history_m,
            two_way_gain_history_linear,
            integration_sample_times_s,
            integration_sample_weights_s,
        )
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn imaging_weighted_sweep(
        weights: Vec<String>,
        known: Vec<Vec<f64>>,
        possible: Vec<Vec<f64>>,
        domain_start: f64,
        domain_end: f64,
    ) -> PyResult<(String, String, String)> {
        weighted_sweep(&weights, &known, &possible, domain_start, domain_end)
            .map_err(PyValueError::new_err)
    }

    pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_function(wrap_pyfunction!(imaging_optical_quality_metrics, module)?)?;
        module.add_function(wrap_pyfunction!(imaging_sar_metrics_from_powers, module)?)?;
        module.add_function(wrap_pyfunction!(imaging_sar_nesz_from_physics, module)?)?;
        module.add_function(wrap_pyfunction!(imaging_weighted_sweep, module)?)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
pub use python::register;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optical_metrics_match_declared_first_order_contract() {
        let values = optical_quality_metrics(500.0, 0.0, 550e-9, 0.2, 1.0, 0.000005).unwrap();
        assert!((values[0] - 1.6775).abs() < 1.0e-12);
        assert!((values[2] - 5.0).abs() < 1.0e-12);
        assert_eq!(values[3], values[2]);
        assert_eq!(values[4], 1.0);
    }

    #[test]
    fn sar_metrics_preserve_signed_infinity_and_reject_zero_zero() {
        let values = sar_metrics_from_powers(2.0, 0.0, 1.0).unwrap();
        assert_eq!(values[0], 10.0 * 2.0_f64.log10());
        assert_eq!(values[1], f64::NEG_INFINITY);
        assert_eq!(values[2], f64::INFINITY);
        assert!(sar_metrics_from_powers(0.0, 0.0, 1.0).is_err());
    }

    #[test]
    fn weighted_sweep_keeps_closed_endpoints_and_exact_numerators() {
        let result = weighted_sweep(
            &["1".to_string(), "3".to_string()],
            &[vec![0.0, 2.0], vec![1.0, 3.0]],
            &[vec![0.0, 2.0], vec![1.0, 3.0]],
            0.0,
            3.0,
        )
        .unwrap();
        assert_eq!(result.2, "4");
        assert_eq!(result.0, "1");
        assert_eq!(result.1, "1");
    }

    #[test]
    fn weighted_sweep_unions_overlapping_possible_spans_per_cell() {
        let result = weighted_sweep(
            &["1".to_string(), "1".to_string()],
            &[Vec::new(), Vec::new()],
            &[vec![0.0, 3.0, 0.0, 3.0], Vec::new()],
            0.0,
            3.0,
        )
        .unwrap();
        // One of two equal-weight cells is possible throughout, even with duplicate spans.
        assert_eq!(result, ("0".to_string(), "1".to_string(), "2".to_string()));
    }

    #[test]
    fn weighted_sweep_preserves_one_ulp_temporal_gaps() {
        let endpoint = f64::from_bits(12.0_f64.to_bits() + 1);
        let result = weighted_sweep(
            &["1".to_string()],
            &[vec![0.0, 6.0, endpoint, endpoint]],
            &[vec![0.0, 6.0, endpoint, endpoint]],
            0.0,
            endpoint - 6.0,
        )
        .unwrap();
        // The interval ending at 6.0 and the one beginning at 12.0 + 1 ULP
        // leave a strictly larger-than-six-second uncovered gap.
        assert_eq!(result, ("0".to_string(), "0".to_string(), "1".to_string()));
    }
}
