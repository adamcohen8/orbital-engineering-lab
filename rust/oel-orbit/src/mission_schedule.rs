//! Bounded exact subset search for validated public mission opportunities.

const EPS: f64 = 1.0e-12;

#[derive(Clone, Copy)]
pub struct Asset {
    pub storage_capacity: f64,
    pub initial_storage: f64,
    pub energy_budget: f64,
    pub maximum_duty: f64,
}

#[derive(Clone, Copy)]
pub struct Opportunity {
    pub asset: usize,
    pub kind: u8, // observation=0, downlink=1, other=2
    pub start: f64,
    pub end: f64,
    pub objective: f64,
    pub energy: f64,
    pub data: f64,
    pub downlink: f64,
}

fn lexicographically_before(left: usize, right: usize, count: usize) -> bool {
    (0..count)
        .find_map(|index| {
            let bit = 1_usize << index;
            if left & bit == right & bit {
                None
            } else {
                Some(left & bit != 0)
            }
        })
        .unwrap_or(false)
}

// Bounded objectives and storage balances use the same compensated partials
// and final half-even correction as Python math.fsum.
pub(crate) fn objective_fsum(values: impl Iterator<Item = f64>) -> f64 {
    compensated_sum(values, &mut Vec::new())
}

pub(crate) fn compensated_sum(values: impl Iterator<Item = f64>, partials: &mut Vec<f64>) -> f64 {
    partials.clear();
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

#[allow(clippy::too_many_arguments)]
pub fn search(
    assets: &[Asset],
    opportunities: &[Opportunity],
    asset_orders: &[Vec<usize>],
    station_conflicts: &[usize],
    transition_conflicts: &[usize],
    minimum_observations: usize,
    require_delivery: bool,
    horizon: f64,
) -> Result<(Option<usize>, usize), String> {
    let count = opportunities.len();
    if count > 18
        || assets.is_empty()
        || asset_orders.len() != assets.len()
        || station_conflicts.len() != count
        || transition_conflicts.len() != count
        || !horizon.is_finite()
        || horizon <= 0.0
    {
        return Err("invalid bounded mission schedule dimensions".into());
    }
    let mut best_mask = None;
    let mut best_objective = 0.0;
    let mut feasible_count = 0;
    let mut time_order: Vec<usize> = (0..count).collect();
    time_order.sort_by(|&left, &right| {
        opportunities[left]
            .start
            .partial_cmp(&opportunities[right].start)
            .unwrap()
            .then_with(|| {
                opportunities[left]
                    .end
                    .partial_cmp(&opportunities[right].end)
                    .unwrap()
            })
            .then_with(|| left.cmp(&right))
    });
    // Valid integer prefixes below 2^53 need no compensated arithmetic.
    let integer_energy = opportunities.iter().all(|item| item.energy.fract() == 0.0)
        && assets.iter().all(|asset| {
            asset.energy_budget < 9_007_199_254_740_992.0 && asset.energy_budget.fract() == 0.0
        });
    // At most 18 nonnegative costs. Values on the binary grid at 32
    // times the largest cost have exactly representable prefix sums.
    // Keep the compensated path for overflow and malformed direct inputs.
    let exact_energy = integer_energy || {
        let maximum = opportunities
            .iter()
            .map(|item| item.energy)
            .fold(0.0, f64::max);
        let scale = 32.0 * maximum;
        if scale < f64::MAX
            && asset_orders.iter().all(|order| order.len() <= count)
            && assets.iter().all(|asset| asset.energy_budget >= 0.0)
        {
            let spacing = f64::from_bits(scale.to_bits() + 1) - scale;
            opportunities
                .iter()
                .all(|item| item.energy >= 0.0 && item.energy % spacing == 0.0)
        } else {
            false
        }
    };
    // Reuse bounded signed ledgers for every subset and asset.
    let mut costs = Vec::with_capacity(count + 1);
    let mut held = Vec::with_capacity(count + 1);
    let mut partials = Vec::with_capacity(count + 2);
    let mut observation_mask = 0_usize;
    let mut asset_masks = vec![0_usize; assets.len()];
    let mut station_checks = Vec::new();
    for (index, item) in opportunities.iter().enumerate() {
        let bit = 1_usize << index;
        if item.kind == 0 {
            observation_mask |= bit;
        }
        if let Some(bits) = asset_masks.get_mut(item.asset) {
            *bits |= bit;
        }
        if station_conflicts[index] != 0 {
            station_checks.push((bit, station_conflicts[index]));
        }
    }
    let subset_count = 1_usize << count;
    // Each asset's ledger and transitions depend only on its selected bits.
    // Nonempty masks identify their asset uniquely. Give empty selections
    // distinct slots so even malformed orders are checked when first reached.
    // One byte per subset (at most 2^18), plus one per asset, per call.
    let mut asset_feasible = vec![None::<bool>; subset_count + assets.len()];
    for mask in 0..subset_count {
        if ((mask & observation_mask).count_ones() as usize) < minimum_observations {
            continue;
        }
        if station_checks
            .iter()
            .any(|&(bit, conflicts)| mask & bit != 0 && mask & conflicts != 0)
        {
            continue;
        }
        let mut valid = true;
        for (asset_index, asset) in assets.iter().enumerate() {
            let local = mask & asset_masks[asset_index];
            let key = if local == 0 {
                subset_count + asset_index
            } else {
                local
            };
            if let Some(feasible) = asset_feasible[key] {
                if !feasible {
                    valid = false;
                    break;
                }
                continue;
            }
            held.clear();
            held.push(asset.initial_storage);
            let mut energy = 0.0;
            costs.clear();
            let mut observation_duration = 0.0;
            let mut previous = None;
            for &index in &asset_orders[asset_index] {
                if index >= count || opportunities[index].asset != asset_index {
                    return Err("invalid asset order".into());
                }
                if mask & (1 << index) == 0 {
                    continue;
                }
                if let Some(prior) = previous {
                    if transition_conflicts[prior] & (1 << index) != 0 {
                        valid = false;
                        break;
                    }
                }
                previous = Some(index);
                let item = opportunities[index];
                let over_budget = if exact_energy {
                    energy += item.energy;
                    // Round the signed excess once, never budget + EPS.
                    energy - asset.energy_budget > EPS
                } else {
                    costs.push(item.energy);
                    let terms = std::iter::once(-asset.energy_budget).chain(costs.iter().copied());
                    compensated_sum(terms, &mut partials) > EPS
                };
                if over_budget {
                    valid = false;
                    break;
                }
                if item.kind == 0 {
                    observation_duration += item.end - item.start;
                    if observation_duration / horizon > asset.maximum_duty + EPS {
                        valid = false;
                        break;
                    }
                    held.push(item.data);
                    let excess = compensated_sum(
                        std::iter::once(-asset.storage_capacity).chain(held.iter().copied()),
                        &mut partials,
                    );
                    if excess > EPS {
                        valid = false;
                        break;
                    }
                } else if item.kind == 1 {
                    // Preserve the full debit until the FIFO drains. Never
                    // round a partial withdrawal against a large head entry.
                    held.push(-item.downlink);
                    if compensated_sum(held.iter().copied(), &mut partials) <= 0.0 {
                        held.clear();
                        held.push(0.0);
                    }
                }
            }
            if valid && require_delivery {
                // FIFO leaves the newest data first. Ignore the initial
                // fill and peel off any individually negligible tail lots.
                for index in (1..held.len()).rev() {
                    if held[index] > EPS {
                        valid = compensated_sum(held.iter().copied(), &mut partials) <= EPS;
                        break;
                    }
                    if held[index] > 0.0 {
                        held[index] = 0.0;
                    }
                }
            }
            asset_feasible[key] = Some(valid);
            if !valid {
                break;
            }
        }
        if !valid {
            continue;
        }
        feasible_count += 1;
        let objective = objective_fsum(time_order.iter().filter_map(|&index| {
            (mask & (1 << index) != 0).then_some(opportunities[index].objective)
        }));
        let selected_count = mask.count_ones();
        let better = best_mask.is_none_or(|prior: usize| {
            objective > best_objective
                || (objective == best_objective
                    && (selected_count < prior.count_ones()
                        || (selected_count == prior.count_ones()
                            && lexicographically_before(mask, prior, count))))
        });
        if better {
            best_mask = Some(mask);
            best_objective = objective;
        }
    }
    Ok((best_mask, feasible_count))
}

#[cfg(feature = "python")]
mod python {
    use super::*;
    use pyo3::{exceptions::PyValueError, prelude::*};

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn mission_schedule_search(
        asset_rows: Vec<Vec<f64>>,
        opportunity_rows: Vec<Vec<f64>>,
        asset_orders: Vec<Vec<usize>>,
        station_conflicts: Vec<usize>,
        transition_conflicts: Vec<usize>,
        minimum_observations: usize,
        require_delivery: bool,
        horizon: f64,
    ) -> PyResult<(Option<usize>, usize)> {
        let assets: Vec<Asset> = asset_rows
            .iter()
            .map(|row| {
                if row.len() != 4 || row.iter().any(|value| !value.is_finite()) {
                    return Err(PyValueError::new_err("invalid asset row"));
                }
                Ok(Asset {
                    storage_capacity: row[0],
                    initial_storage: row[1],
                    energy_budget: row[2],
                    maximum_duty: row[3],
                })
            })
            .collect::<PyResult<_>>()?;
        let opportunities: Vec<Opportunity> = opportunity_rows
            .iter()
            .map(|row| {
                if row.len() != 8
                    || row.iter().any(|value| !value.is_finite())
                    || row[0] < 0.0
                    || row[0].fract() != 0.0
                    || row[1].fract() != 0.0
                    || !(0.0..=2.0).contains(&row[1])
                    || row[0] as usize >= assets.len()
                {
                    return Err(PyValueError::new_err("invalid opportunity row"));
                }
                Ok(Opportunity {
                    asset: row[0] as usize,
                    kind: row[1] as u8,
                    start: row[2],
                    end: row[3],
                    objective: row[4],
                    energy: row[5],
                    data: row[6],
                    downlink: row[7],
                })
            })
            .collect::<PyResult<_>>()?;
        search(
            &assets,
            &opportunities,
            &asset_orders,
            &station_conflicts,
            &transition_conflicts,
            minimum_observations,
            require_delivery,
            horizon,
        )
        .map_err(PyValueError::new_err)
    }

    pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_function(wrap_pyfunction!(mission_schedule_search, module)?)
    }
}

#[cfg(feature = "python")]
pub use python::register;

#[cfg(test)]
mod tests {
    use super::{objective_fsum, search, Asset, Opportunity};

    #[test]
    fn empty_selection_checks_each_order_only_when_reached() {
        let asset = Asset {
            storage_capacity: 1.0,
            initial_storage: 0.0,
            energy_budget: 1.0,
            maximum_duty: 1.0,
        };
        let item = Opportunity {
            asset: 0,
            kind: 0,
            start: 0.0,
            end: 1.0,
            objective: 1.0,
            energy: 2.0,
            data: 1.0,
            downlink: 0.0,
        };
        let solve = |minimum| {
            search(
                &[asset, asset],
                &[item],
                &[vec![0], vec![0]],
                &[0],
                &[0],
                minimum,
                false,
                1.0,
            )
        };
        assert_eq!(solve(0).unwrap_err(), "invalid asset order");
        // Only the nonempty subset gets through the observation minimum.
        // Its energy violation prevents reaching the invalid second order.
        assert_eq!(solve(1).unwrap(), (None, 0));
    }

    #[test]
    fn compensated_objective_preserves_small_terms() {
        assert_eq!(objective_fsum([1.0e16, 1.0, 1.0].into_iter()), 1.0e16 + 2.0);
        assert_eq!(objective_fsum([0.1, 0.2, 0.3].into_iter()), 0.6);
    }
}
