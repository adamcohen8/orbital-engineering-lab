//! Exact bounded coverage-tasking search. Python owns validation and products.

use crate::mission_schedule::compensated_sum;
use pyo3::{exceptions::PyValueError, prelude::*};

// Match _resource_guard in coverage_tasking.py. A zero guard certifies
// that every feasible prefix is represented exactly, including at equality.
fn resource_guard(limit: f64, initial: f64, rows: &[f64], column: usize) -> f64 {
    let changes = rows.chunks_exact(6).map(|row| row[column]);
    if limit < 9_007_199_254_740_992.0
        && initial.fract() == 0.0
        && changes.clone().all(|value| value.fract() == 0.0)
    {
        return 0.0;
    }
    // Keep the prior compensated path for out-of-contract native callers.
    if !(0.0..=limit).contains(&initial)
        || (column == 4 && changes.clone().any(|value| value < 0.0))
    {
        return f64::INFINITY;
    }
    let magnitude = changes
        .clone()
        .fold(limit, |max, value| max.max(value.abs()));
    if magnitude >= f64::MAX / 32.0 {
        return f64::INFINITY;
    }
    // Use the spacing *above* the limit, including at a power of two.
    let spacing = f64::from_bits(limit.abs().to_bits() + 1) - limit;
    if initial % spacing == 0.0 && changes.clone().all(|value| value % spacing == 0.0) {
        return 0.0;
    }
    // At most 24 additions plus a bound subtraction. Rounded intermediates
    // stay below 32*M for maximum input magnitude M. Budget one full ulp
    // at that scale per operation, or use the original sum for huge inputs.
    let scale = 32.0 * magnitude;
    32.0 * (f64::from_bits(scale.to_bits() + 1) - scale)
}

struct Search<'a> {
    id_bits: &'a [u32],
    selected_ids: u32,
    best_ids: u32,
    rows: &'a [f64], // start, end, value, storage, energy, observation duration
    suffix: &'a [f64],
    transitions: &'a [f64],
    initial: f64,
    storage_guard: f64,
    energy_guard: f64,
    partials: Vec<f64>,
    capacity: f64,
    budget: f64,
    duty: f64,
    horizon: f64,
    exact_integer_objective: bool,
    best_value: f64,
    best: Vec<usize>,
    evaluated: u64,
}

impl Search<'_> {
    fn better(&self, value: f64) -> bool {
        if value > self.best_value {
            return true;
        }
        if value != self.best_value {
            return false;
        }
        // Low bits are lexicographically earlier IDs. Drop the common
        // prefix, then prefer the smaller next ID or an exhausted prefix.
        let different = self.selected_ids ^ self.best_ids;
        if different == 0 {
            return false;
        }
        let shift = different.trailing_zeros();
        let left = self.selected_ids >> shift;
        let right = self.best_ids >> shift;
        if left == 0 || right == 0 {
            left < right
        } else {
            left & 1 != 0
        }
    }

    fn visit(
        &mut self,
        index: usize,
        chosen: &mut Vec<usize>,
        value: f64,
        storage: f64,
        energy: f64,
        observation: f64,
    ) {
        let n = self.id_bits.len();
        // A rounded prefix plus suffix can underestimate the best attainable
        // value. Confirm any prune and score leaves with a single accurate sum.
        if index == n || value + self.suffix[index] < self.best_value {
            let bound = if self.exact_integer_objective {
                value + self.suffix[index]
            } else {
                crate::mission_schedule::objective_fsum(
                    chosen
                        .iter()
                        .copied()
                        .chain(index..n)
                        .map(|i| self.rows[i * 6 + 2]),
                )
            };
            if bound < self.best_value {
                return;
            }
            if index == n {
                self.evaluated += 1;
                if self.better(bound) {
                    self.best_ids = self.selected_ids;
                    self.best_value = bound;
                    self.best.clone_from(chosen);
                }
                return;
            }
        }
        self.visit(index + 1, chosen, value, storage, energy, observation);
        let row = &self.rows[index * 6..index * 6 + 6];
        if let Some(&previous) = chosen.last() {
            let previous_end = self.rows[previous * 6 + 1];
            if row[0] < previous_end - 1.0e-12 {
                return;
            }
            if row[0] - previous_end + 1.0e-12 < self.transitions[previous * n + index] {
                return;
            }
        }
        let mut next_storage = storage;
        if self.storage_guard == 0.0 {
            next_storage += row[3];
            if next_storage < 0.0 || next_storage > self.capacity {
                return;
            }
        } else if row[3] != 0.0 {
            let credit = row[3] > 0.0;
            let bound = if credit { self.capacity } else { 0.0 };
            let mut excess = 0.0;
            if self.storage_guard.is_finite() {
                next_storage += row[3];
                excess = if credit {
                    next_storage - bound
                } else {
                    -next_storage
                };
            }
            if excess > self.storage_guard {
                return;
            }
            if excess >= -self.storage_guard {
                let terms = [-bound, self.initial]
                    .into_iter()
                    .chain(chosen.iter().map(|&i| self.rows[i * 6 + 3]))
                    .chain([row[3]]);
                let balance = compensated_sum(terms, &mut self.partials);
                if (credit && balance > 0.0) || (!credit && balance < 0.0) {
                    return;
                }
            }
        }
        let mut next_energy = energy;
        if self.energy_guard == 0.0 {
            next_energy += row[4];
            if next_energy > self.budget {
                return;
            }
        } else if row[4] != 0.0 {
            let mut excess = 0.0;
            if self.energy_guard.is_finite() {
                next_energy += row[4];
                excess = next_energy - self.budget;
            }
            if excess > self.energy_guard {
                return;
            }
            if excess >= -self.energy_guard {
                let terms = std::iter::once(-self.budget)
                    .chain(chosen.iter().map(|&i| self.rows[i * 6 + 4]))
                    .chain([row[4]]);
                if compensated_sum(terms, &mut self.partials) > 0.0 {
                    return;
                }
            }
        }
        let next_observation = observation + row[5];
        if next_observation / self.horizon > self.duty {
            return;
        }
        // The public API requires unique IDs. For direct native callers
        // equal IDs share a starting bit and occupy adjacent ranks. Addition
        // carries to the first free bit of the group, OR retains earlier copies.
        let previous_ids = self.selected_ids;
        self.selected_ids = previous_ids | (previous_ids + self.id_bits[index]);
        chosen.push(index);
        self.visit(
            index + 1,
            chosen,
            value + row[2],
            next_storage,
            next_energy,
            next_observation,
        );
        chosen.pop();
        self.selected_ids = previous_ids;
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn coverage_tasking_exact_search(
    py: Python<'_>,
    ids: Vec<String>,
    rows: Vec<f64>,
    suffix: Vec<f64>,
    transitions: Vec<f64>,
    initial_storage: f64,
    capacity: f64,
    budget: f64,
    duty: f64,
    horizon: f64,
) -> PyResult<(Vec<usize>, f64, u64)> {
    let n = ids.len();
    if n == 0
        || n > 24
        || rows.len() != n * 6
        || suffix.len() != n + 1
        || transitions.len() != n * n
        || rows
            .iter()
            .chain(&suffix)
            .chain(&transitions)
            .any(|v| !v.is_finite())
        || [initial_storage, capacity, budget, duty, horizon]
            .iter()
            .any(|v| !v.is_finite())
        || horizon <= 0.0
    {
        return Err(PyValueError::new_err(
            "invalid coverage tasking search inputs",
        ));
    }
    // At most 24 IDs, so every sorted selection fits in one word.
    let mut sorted_ids: Vec<_> = ids.iter().collect();
    sorted_ids.sort_unstable();
    let id_bits: Vec<u32> = ids
        .iter()
        .map(|id| 1_u32 << sorted_ids.partition_point(|other| *other < id))
        .collect();
    let mut search = Search {
        id_bits: &id_bits,
        selected_ids: 0,
        best_ids: 0,
        rows: &rows,
        suffix: &suffix,
        transitions: &transitions,
        initial: initial_storage,
        storage_guard: resource_guard(capacity, initial_storage, &rows, 3),
        energy_guard: resource_guard(budget, 0.0, &rows, 4),
        partials: Vec::with_capacity(n + 2),
        capacity,
        budget,
        duty,
        horizon,
        exact_integer_objective: suffix[0] < 9_007_199_254_740_992.0
            && rows.chunks_exact(6).all(|row| row[2].fract() == 0.0),
        best_value: -1.0,
        best: Vec::new(),
        evaluated: 0,
    };
    py.detach(|| search.visit(0, &mut Vec::new(), 0.0, initial_storage, 0.0, 0.0));
    Ok((search.best, search.best_value, search.evaluated))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(coverage_tasking_exact_search, module)?)
}
