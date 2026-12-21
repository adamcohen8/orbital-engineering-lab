//! Ordered fixed-epoch sensitivity blocks. Both native wheels use this wire layout.
use super::sensitivity::{DifferentialPropagator, Sample, Validity};
use super::{object_workers, run_object_workers, take_prefix, Elements, RowErrors};

/// Six states, 6×7 element partials, six time partials (little-endian
/// float64), ASCII validity and reason, and a time-availability byte.
pub const ROW_BYTES: usize = 54 * 8 + 15 + 32 + 1;
type Prepared = Result<DifferentialPropagator, String>;
// Reserve space for centers, labels by reference and conversion scratch.
// Per sample include time buffers and a worst-case sparse scalar diagnostic
// (two displayed f64s plus text, Rust and Python copies and index tuples).
pub const OBJECT_BUDGET: usize = std::mem::size_of::<Prepared>() + 2048;
pub const SAMPLE_BUDGET: usize = ROW_BYTES + 2048;

pub struct SensitivityBatch {
    models: Vec<Prepared>,
    budget: usize,
}

fn check_budget(objects: usize, samples: usize, budget: usize) -> Result<usize, String> {
    if objects == 0 || samples == 0 {
        return Err("OGP sensitivities require objects and samples".into());
    }
    let bytes = samples
        .checked_mul(SAMPLE_BUDGET)
        .and_then(|size| size.checked_add(OBJECT_BUDGET))
        .and_then(|size| size.checked_mul(objects))
        .filter(|&size| size <= budget && size <= isize::MAX as usize)
        .ok_or("OGP sensitivity block exceeds memory budget")?;
    debug_assert!(bytes >= objects * samples * ROW_BYTES);
    Ok(objects * samples * ROW_BYTES)
}

impl SensitivityBatch {
    /// None denotes an unsupported ephemeris type. Numeric domain errors
    /// stay attached to their object, including across time blocks.
    pub fn new(rows: &[Option<[f64; 8]>], budget: usize) -> Result<Self, String> {
        check_budget(rows.len(), 1, budget)?;
        let models = rows
            .iter()
            .map(|row| {
                row.ok_or_else(|| "Expected ordinary SGP4 mean elements".to_owned())
                    .and_then(Elements::from_array)
                    .and_then(DifferentialPropagator::new)
            })
            .collect();
        Ok(Self { models, budget })
    }

    pub fn output_size(
        &self,
        samples: usize,
        times: usize,
        workers: usize,
    ) -> Result<usize, String> {
        let size = check_budget(self.models.len(), samples, self.budget)?;
        if workers == 0 {
            return Err("OGP batch workers must be positive".into());
        }
        if times != samples && times != samples * self.models.len() {
            return Err("OGP sensitivity time grid has an inconsistent shape".into());
        }
        Ok(size)
    }

    /// A common time axis or one complete time row per object. No sorting,
    /// even for duplicated epochs or direction changes within a block.
    pub fn evaluate(
        &self,
        times: &[f64],
        samples: usize,
        requested: usize,
        mut output: &mut [u8],
    ) -> Result<(RowErrors, usize), String> {
        let size = self.output_size(samples, times.len(), requested)?;
        if output.len() != size {
            return Err("OGP sensitivity output has an inconsistent shape".into());
        }
        let n = self.models.len();
        let workers = object_workers(n, n * samples, requested);
        let errors = run_object_workers(n, workers, |first, count| {
            let models = &self.models[first..first + count];
            let block = take_prefix(&mut output, count * samples * ROW_BYTES);
            move || {
                let mut errors = Vec::new();
                for (i, (model, rows)) in models
                    .iter()
                    .zip(block.chunks_exact_mut(samples * ROW_BYTES))
                    .enumerate()
                {
                    let start = (first + i) * samples;
                    let axis = if times.len() == samples {
                        times
                    } else {
                        &times[start..start + samples]
                    };
                    for (j, (row, &t)) in rows.chunks_exact_mut(ROW_BYTES).zip(axis).enumerate() {
                        match model
                            .as_ref()
                            .map_err(Clone::clone)
                            .and_then(|ctx| ctx.propagate(t))
                        {
                            Ok(sample) => encode(row, Some(sample), ""),
                            Err(message) => {
                                encode(
                                    row,
                                    None,
                                    if model.is_err() {
                                        "InvalidElements"
                                    } else {
                                        "PropagationError"
                                    },
                                );
                                errors.push((start + j, message));
                            }
                        }
                    }
                }
                errors
            }
        })?;
        Ok((errors, workers))
    }
}

fn encode(row: &mut [u8], sample: Option<Sample>, error: &str) {
    let (values, labels) = row.split_at_mut(54 * 8);
    labels.fill(0);
    let (state, jacobian, time) = if let Some(s) = sample {
        let validity: &[u8] = match s.validity {
            Validity::Smooth => b"Smooth",
            Validity::BranchLocal => b"BranchLocal",
            Validity::Undefined => b"Undefined",
        };
        labels[..validity.len()].copy_from_slice(validity);
        if let Some(reason) = s.reason {
            let text = format!("{reason:?}");
            labels[15..15 + text.len()].copy_from_slice(text.as_bytes());
        }
        labels[47] = u8::from(s.time_partial.is_some());
        (s.state, s.jacobian, s.time_partial)
    } else {
        labels[..5].copy_from_slice(b"Error");
        labels[15..15 + error.len()].copy_from_slice(error.as_bytes());
        ([f64::NAN; 6], None, None)
    };
    let numbers = state
        .into_iter()
        .chain(jacobian.unwrap_or([[f64::NAN; 7]; 6]).into_iter().flatten())
        .chain(time.unwrap_or([f64::NAN; 6]));
    for (cell, x) in values.chunks_exact_mut(8).zip(numbers) {
        cell.copy_from_slice(&x.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_oversize_before_allocation_or_propagation() {
        assert!(check_budget(usize::MAX, 1, usize::MAX).is_err());
        assert!(check_budget(1, usize::MAX, usize::MAX).is_err());
        let budget = OBJECT_BUDGET + SAMPLE_BUDGET;
        assert!(SensitivityBatch::new(&[None], budget - 1).is_err());
        let batch = SensitivityBatch::new(&[None], budget).unwrap();
        assert!(batch.output_size(2, 2, 1).is_err());
        assert!(batch.output_size(1, 1, 0).is_err());
        assert!(batch.output_size(1, 2, 1).is_err());
        assert!(batch.evaluate(&[0.], 1, 1, &mut []).is_err());
    }
}
