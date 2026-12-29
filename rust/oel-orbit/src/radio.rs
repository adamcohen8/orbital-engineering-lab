//! Prepared coherent-radio Doppler count arithmetic.
//!
//! Retarded endpoint geometry and media corrections remain Python-owned. The
//! Rust stage integrates already-resolved frequency ramps and clock spans.

fn finite(values: &[f64], name: &str) -> Result<(), String> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(format!("{name} must contain only finite values"));
    }
    Ok(())
}

// Keep the reduction aligned with Python's math.fsum for the small prepared
// lists used by Doppler integration.  This is the same partials algorithm used
// by the mission-schedule owner, including the final half-even correction.
fn fsum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut value in values {
        let mut used = 0;
        for index in 0..partials.len() {
            let mut part = partials[index];
            if value.abs() < part.abs() {
                std::mem::swap(&mut value, &mut part);
            }
            let high = value + part;
            let low = part - (high - value);
            if low != 0.0 {
                partials[used] = low;
                used += 1;
            }
            value = high;
        }
        partials.truncate(used);
        partials.push(value);
    }
    let Some(mut high) = partials.pop() else {
        return 0.0;
    };
    let mut low = 0.0;
    while let Some(part) = partials.pop() {
        let previous = high;
        high += part;
        low = part - (high - previous);
        if low != 0.0 {
            break;
        }
    }
    if let Some(&next) = partials.last() {
        if (low < 0.0 && next < 0.0) || (low > 0.0 && next > 0.0) {
            let correction = 2.0 * low;
            let candidate = high + correction;
            if correction == candidate - high {
                high = candidate;
            }
        }
    }
    high
}

/// Integrate one prepared Doppler count. `ramps` contains start, stop,
/// frequency and frequency-rate quadruples in transmitter-clock seconds.
pub fn doppler_count(
    ratio: f64,
    reference: f64,
    duration: f64,
    start_transmit: f64,
    end_transmit: f64,
    start_elapsed: f64,
    end_elapsed: f64,
    sign: i32,
    ramps: &[f64],
) -> Result<[f64; 4], String> {
    if ![
        ratio,
        reference,
        duration,
        start_transmit,
        end_transmit,
        start_elapsed,
        end_elapsed,
    ]
    .iter()
    .all(|value| value.is_finite())
        || ratio <= 0.0
        || reference <= 0.0
        || duration <= 0.0
        || start_transmit >= end_transmit
        || ramps.len() % 4 != 0
        || !matches!(sign, -1 | 1)
    {
        return Err("invalid prepared Doppler count inputs".into());
    }
    finite(ramps, "Doppler ramps")?;
    let mut pieces = Vec::new();
    let mut previous: Option<f64> = None;
    for ramp in ramps.chunks_exact(4) {
        let (start, stop, frequency, rate) = (ramp[0], ramp[1], ramp[2], ramp[3]);
        if stop <= start
            || frequency <= 0.0
            || frequency + rate * (stop - start) <= 0.0
            || previous.is_some_and(|value| value != start)
        {
            return Err("unordered, overlapping, nonpositive or gapped frequency ramps".into());
        }
        previous = Some(stop);
        let left = start_transmit.max(start);
        let right = end_transmit.min(stop);
        if right > left {
            let midpoint = (left - start) + (right - left) / 2.0;
            let excess = fsum([ratio * frequency, -reference, ratio * rate * midpoint]);
            pieces.push(excess * (right - left));
        }
    }
    if ramps.is_empty() || ramps[0] > start_transmit || ramps[ramps.len() - 3] < end_transmit {
        return Err("frequency history does not span the transmitted interval".into());
    }
    let motion = reference * (start_elapsed - end_elapsed);
    let mut cycles = fsum(std::iter::once(motion).chain(pieces));
    if sign < 0 {
        cycles = -cycles;
    }
    if !cycles.is_finite() {
        return Err("Doppler count is non-finite".into());
    }
    Ok([cycles, cycles / duration, reference * duration, motion])
}

#[cfg(feature = "python")]
pub fn register(module: &pyo3::prelude::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use crate::numeric_bytes::{decode_f64_bytes, output_bytes};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    #[pyfunction]
    fn radio_doppler_count_bytes(
        py: Python<'_>,
        metadata: &[u8],
        ramps: &[u8],
    ) -> PyResult<Py<PyBytes>> {
        let metadata = decode_f64_bytes(metadata)?;
        let ramps = decode_f64_bytes(ramps)?;
        if metadata.len() != 8 {
            return Err(PyValueError::new_err(
                "radio metadata must contain 8 values",
            ));
        }
        if metadata[7] != -1.0 && metadata[7] != 1.0 {
            return Err(PyValueError::new_err("radio Doppler sign must be -1 or 1"));
        }
        let output = py
            .detach(|| {
                doppler_count(
                    metadata[0],
                    metadata[1],
                    metadata[2],
                    metadata[3],
                    metadata[4],
                    metadata[5],
                    metadata[6],
                    metadata[7] as i32,
                    &ramps,
                )
            })
            .map_err(PyValueError::new_err)?;
        output_bytes(py, &output)
    }

    module.add_function(wrap_pyfunction!(radio_doppler_count_bytes, module)?)?;
    module.add("RADIO_DOPPLER_COUNT_VERSION", 1)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::doppler_count;

    #[test]
    fn constant_ramp_has_expected_count() {
        let result = doppler_count(
            1.0,
            1.0e9,
            20.0,
            10.0,
            30.0,
            20.0,
            20.0,
            1,
            &[0.0, 40.0, 1.0e9, 0.0],
        )
        .unwrap();
        assert_eq!(result, [0.0, 0.0, 20.0e9, 0.0]);
    }
}
