//! Prepared precision forces for the ordered ONP plan. Physics stays with its
//! existing kernel owners; this adapter supplies immutable tables and frames.

use crate::{ocean_tides::OceanTidesContext, precision_forces, solid_tides};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

type TideCoefficients = ([f64; 25], [f64; 25]);

// In the 5x5 solid field, degrees zero and one contain only positive
// zeros. Keep degrees 2..4 verbatim. The old 131072 full pairs required
// 50 MiB of coefficient storage; compact pairs use at most 45 MiB.
const SOLID_CACHE_LIMIT: usize = 196_608;
struct SolidDegrees {
    c: [f64; 15],
    s: [f64; 15],
}

impl SolidDegrees {
    fn pack((c, s): &TideCoefficients) -> Option<Self> {
        if c[..10].iter().chain(&s[..10]).any(|x| x.to_bits() != 0) {
            return None;
        }
        Some(Self {
            c: c[10..].try_into().unwrap(),
            s: s[10..].try_into().unwrap(),
        })
    }

    fn expand(&self) -> TideCoefficients {
        let mut c = [0.; 25];
        let mut s = [0.; 25];
        c[10..].copy_from_slice(&self.c);
        s[10..].copy_from_slice(&self.s);
        (c, s)
    }
}

// A fixed-size bitwise key preserves the old cache's exact-f64 semantics
// without allocating a Vec for every RK stage.  The key includes every
// state-independent input to the solid-tide coefficient calculation.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct SolidCacheKey([u64; 16]);

// Keep successive epochs adjacent without reallocating a large field.
// An index or TT hit is only a hint. Always compare all sixteen inputs,
// including convention bits, before reading any coefficients.
const SOLID_BLOCK: usize = 256;
#[derive(Default)]
struct TideCache {
    blocks: Vec<Vec<(SolidCacheKey, SolidDegrees)>>,
    by_epoch: HashMap<u64, usize>,
    len: usize,
}

impl TideCache {
    fn find(&self, key: SolidCacheKey) -> Option<TideCoefficients> {
        let lookup = |i: usize| {
            let (stored, field) = self.blocks.get(i / SOLID_BLOCK)?.get(i % SOLID_BLOCK)?;
            if *stored != key {
                return None;
            }
            NEXT_SOLID.set(i + 1);
            Some(field.expand())
        };
        lookup(NEXT_SOLID.get()).or_else(|| lookup(*self.by_epoch.get(&key.0[8])?))
    }

    fn insert(&mut self, key: SolidCacheKey, field: SolidDegrees) {
        let slot = if let Some(&i) = self.by_epoch.get(&key.0[8]) {
            // Different bodies or conventions at the same TT replace
            // just that entry. Their exact-key lookup still misses.
            i
        } else {
            if self.len == SOLID_CACHE_LIMIT {
                self.blocks.clear();
                self.by_epoch.clear();
                self.len = 0;
            }
            let i = self.len;
            self.by_epoch.insert(key.0[8], i);
            self.len += 1;
            i
        };
        if slot / SOLID_BLOCK == self.blocks.len() {
            self.blocks.push(Vec::with_capacity(SOLID_BLOCK));
        }
        let block = &mut self.blocks[slot / SOLID_BLOCK];
        if slot % SOLID_BLOCK == block.len() {
            block.push((key, field));
        } else {
            block[slot % SOLID_BLOCK] = (key, field);
        }
        NEXT_SOLID.set(slot + 1);
    }
}
static TIDE_CACHE: OnceLock<Mutex<TideCache>> = OnceLock::new();

// RK4 evaluates the same epoch for K2/K3 and the next step's K1.  This
// thread-local one-entry cache catches those exact repeats without a mutex;
// spacecraft position/gradient work remains evaluated for every K stage.
thread_local! {
    static NEXT_SOLID: Cell<usize> = const { Cell::new(0) };
    static LAST_SOLID: RefCell<Option<(SolidCacheKey, TideCoefficients)>> = const { RefCell::new(None) };
}

// Repeated batch-OD trajectories revisit identical epochs. Cache only the
// authoritative, state-independent coefficient calculation, with every numeric
// input and convention in the key. Spacecraft gradients remain uncached.
fn solid_coefficients(stage: &PrecisionStage, mu: f64, zero: bool, pole: bool,
                      sun_mu: f64, moon_mu: f64) -> Result<TideCoefficients, String> {
    let key = SolidCacheKey([
        stage.sun[0].to_bits(), stage.sun[1].to_bits(), stage.sun[2].to_bits(),
        stage.moon[0].to_bits(), stage.moon[1].to_bits(), stage.moon[2].to_bits(),
        mu.to_bits(), stage.radius.to_bits(), stage.jd_tt.to_bits(), stage.jd_ut1.to_bits(),
        stage.pole[0].to_bits(), stage.pole[1].to_bits(), sun_mu.to_bits(), moon_mu.to_bits(),
        zero as u64, pole as u64,
    ]);
    if let Some(value) = LAST_SOLID.with(|last| {
        last.borrow()
            .as_ref()
            .filter(|(cached_key, _)| *cached_key == key)
            .map(|(_, value)| *value)
    }) {
        return Ok(value);
    }
    let cache = TIDE_CACHE.get_or_init(|| Mutex::new(TideCache::default()));
    if let Some(value) = cache.lock().unwrap().find(key) {
        LAST_SOLID.with(|last| *last.borrow_mut() = Some((key, value)));
        return Ok(value);
    }
    let value = solid_tides::coefficients(stage.sun, stage.moon, mu, stage.radius,
        stage.jd_tt, stage.jd_ut1, if zero { "zero_tide" } else { "tide_free" },
        if pole { Some((stage.pole[0], stage.pole[1])) } else { None }, sun_mu, moon_mu)?;
    if let Some(packed) = SolidDegrees::pack(&value) {
        cache.lock().unwrap().insert(key, packed);
    }
    LAST_SOLID.with(|last| *last.borrow_mut() = Some((key, value)));
    Ok(value)
}

pub const RADIATION: u8 = 9;
pub const SCHWARZSCHILD: u8 = 10;
pub const SOLID: u8 = 11;
pub const OCEAN: u8 = 12;
pub const EMPIRICAL_RIC: u8 = 13;
pub const ECOM2: u8 = 14;
pub const PLANETS: u8 = 15;
pub const STAGE_WIDTH: usize = 21;
pub type Specification = (u8, Vec<f64>, Vec<Vec<f64>>);

pub enum PrecisionForce {
    Planets(Box<crate::earth_planets::Planets>),
    Radiation {
        area: f64,
        albedo: bool,
        infrared: bool,
        quadrature: Vec<Vec<f64>>,
    },
    Schwarzschild,
    Ecom2 { coefficients: [f64; 7] },
    EmpiricalRic {
        coefficients: [f64; 3],
        cosine: [f64; 3],
        sine: [f64; 3],
        omega: f64,
        reference: f64,
    },
    Solid {
        zero_tide: bool,
        pole: bool,
        sun_mu: f64,
        moon_mu: f64,
    },
    Ocean {
        context: OceanTidesContext,
        pole: bool,
    },
}

#[derive(Clone)]
pub struct PrecisionStage {
    pub rotation: [f64; 9],
    pub sun: [f64; 3],
    pub moon: [f64; 3],
    pub jd_tt: f64,
    pub jd_ut1: f64,
    pub pole: [f64; 2],
    pub elapsed: f64,
    pub radius: f64,
}

impl PrecisionStage {
    pub fn from_flat(row: &[f64]) -> Result<Self, &'static str> {
        if row.len() != STAGE_WIDTH || row.iter().any(|v| !v.is_finite()) {
            return Err("precision stage inputs must have 21 finite values");
        }
        Ok(Self {
            rotation: row[..9].try_into().unwrap(),
            sun: row[9..12].try_into().unwrap(),
            moon: row[12..15].try_into().unwrap(),
            jd_tt: row[15],
            jd_ut1: row[16],
            pole: row[17..19].try_into().unwrap(),
            elapsed: row[19],
            radius: row[20],
        })
    }
}

fn mv(rotation: &[f64; 9], vector: [f64; 3], transpose: bool) -> [f64; 3] {
    std::array::from_fn(|i| {
        let index = |j| if transpose { j * 3 + i } else { i * 3 + j };
        rotation[index(0)] * vector[0]
            + rotation[index(1)] * vector[1]
            + rotation[index(2)] * vector[2]
    })
}

impl PrecisionForce {
    pub fn new((code, values, tables): Specification) -> Result<Self, String> {
        if values
            .iter()
            .chain(tables.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err("precision force specifications must be finite".into());
        }
        match code {
            PLANETS => Ok(Self::Planets(Box::new(crate::earth_planets::Planets::new(values, tables)?))),
            RADIATION
                if values.len() == 3
                    && tables.len() == 4
                    && values[0] >= 0.0
                    && (8..=128).contains(&tables[0].len())
                    && tables[1].len() == tables[0].len()
                    && tables[2].len() == 4 * tables[0].len()
                    && tables[3].len() == tables[2].len()
                    && matches!(values[1], 0.0 | 1.0)
                    && matches!(values[2], 0.0 | 1.0)
                    && (values[1] == 1.0 || values[2] == 1.0) =>
            {
                Ok(Self::Radiation {
                    area: values[0],
                    albedo: values[1] == 1.0,
                    infrared: values[2] == 1.0,
                    quadrature: tables,
                })
            }
            SCHWARZSCHILD if values.is_empty() && tables.is_empty() => Ok(Self::Schwarzschild),
            ECOM2 if values.len() == 7 && tables.is_empty() => Ok(Self::Ecom2 { coefficients: values.try_into().unwrap() }),
            SOLID
                if values.len() == 4
                    && tables.is_empty()
                    && matches!(values[0], 0.0 | 1.0)
                    && matches!(values[1], 0.0 | 1.0)
                    && values[2] > 0.0
                    && values[3] > 0.0 =>
            {
                Ok(Self::Solid {
                    zero_tide: values[0] == 1.0,
                    pole: values[1] == 1.0,
                    sun_mu: values[2],
                    moon_mu: values[3],
                })
            }
            OCEAN
                if values.len() == 2
                    && tables.len() == 2
                    && values[0].fract() == 0.0
                    && (2.0..=20.0).contains(&values[0])
                    && matches!(values[1], 0.0 | 1.0) =>
            {
                let mut tables = tables.into_iter();
                Ok(Self::Ocean {
                    context: OceanTidesContext::new(
                        tables.next().unwrap(),
                        tables.next().unwrap(),
                        values[0] as usize,
                    )?,
                    pole: values[1] == 1.0,
                })
            }
            EMPIRICAL_RIC if values.len() == 3 && tables.is_empty() => Ok(Self::EmpiricalRic {
                coefficients: values.try_into().unwrap(),
                cosine: [0.; 3],
                sine: [0.; 3],
                omega: 0.,
                reference: 0.,
            }),
            EMPIRICAL_RIC if values.len() == 11 && tables.is_empty() && values[9] > 0. => {
                Ok(Self::EmpiricalRic {
                    coefficients: values[..3].try_into().unwrap(),
                    cosine: values[3..6].try_into().unwrap(),
                    sine: values[6..9].try_into().unwrap(),
                    omega: values[9],
                    reference: values[10],
                })
            }
            _ => Err("invalid precision force specification".into()),
        }
    }

    pub fn code(&self) -> u8 {
        match self {
            Self::Radiation { .. } => RADIATION,
            Self::Schwarzschild => SCHWARZSCHILD,
            Self::Ecom2 { .. } => ECOM2,
            Self::Planets(_) => PLANETS,
            Self::EmpiricalRic { .. } => EMPIRICAL_RIC,
            Self::Solid { .. } => SOLID,
            Self::Ocean { .. } => OCEAN,
        }
    }

    /// Share a basis only for adjacent tides with bit-identical rotations.
    /// Keep both epochs, poles, radii and force additions independent.
    pub(crate) fn tide_pair(
        forces: &[Self],
        stages: &[PrecisionStage],
        position: [f64; 3],
        mu: f64,
    ) -> Result<Option<[[f64; 3]; 2]>, String> {
        let (solid, ocean) = match forces {
            [Self::Solid { .. }, Self::Ocean { .. }, ..] => (0, 1),
            [Self::Ocean { .. }, Self::Solid { .. }, ..] => (1, 0),
            _ => return Ok(None),
        };
        let ss = &stages[solid];
        let os = &stages[ocean];
        if ss.rotation.map(f64::to_bits) != os.rotation.map(f64::to_bits) {
            return Ok(None);
        }
        let Self::Solid { zero_tide, pole, sun_mu, moon_mu } = &forces[solid] else { unreachable!() };
        let coefficients = solid_coefficients(ss, mu, *zero_tide, *pole, *sun_mu, *moon_mu)?;
        let Self::Ocean { context, pole } = &forces[ocean] else { unreachable!() };
        let fixed = mv(&ss.rotation, position, false);
        let xy = pole.then_some((os.pole[0], os.pole[1]));
        let parts = context.with_coefficients(os.jd_tt, os.jd_ut1, xy, |degree, c, s| {
            precision_forces::tidal_accelerations_fixed(fixed, mu, [
                (4, &coefficients.0, &coefficients.1, ss.radius),
                (degree, c, s, os.radius),
            ])
        })?;
        let [solid_part, ocean_part] = parts.map(|a| mv(&ss.rotation, a, true));
        Ok(Some(if solid == 0 {
            [solid_part, ocean_part]
        } else {
            [ocean_part, solid_part]
        }))
    }

    pub fn acceleration(
        &self,
        state: [f64; 6],
        stage: &PrecisionStage,
        mu: f64,
        mass: f64,
        reflectivity: f64,
    ) -> Result<[f64; 3], String> {
        if let Self::Planets(plan) = self {
            return plan.acceleration(stage.elapsed, state[..3].try_into().unwrap());
        }
        if let Self::Ecom2 { coefficients } = self {
            return crate::ecom::acceleration(state, stage.sun, *coefficients);
        }
        if let Self::EmpiricalRic {
            coefficients,
            cosine,
            sine,
            omega,
            reference,
        } = self
        {
            let (sn, cs) = (omega * (stage.elapsed - reference)).sin_cos();
            let a: [f64; 3] =
                std::array::from_fn(|i| coefficients[i] + cosine[i] * cs + sine[i] * sn);
            let r: [f64; 3] = state[..3].try_into().unwrap();
            let v: [f64; 3] = state[3..].try_into().unwrap();
            let cross = |a: [f64; 3], b: [f64; 3]| {
                [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ]
            };
            let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let h = cross(r, v);
            let rn = norm(r);
            let hn = norm(h);
            if rn <= 0. || hn <= 0. {
                return Err(
                    "Empirical RIC frame requires nonzero radius and angular momentum".into(),
                );
            }
            let radial = r.map(|x| x / rn);
            let normal = h.map(|x| x / hn);
            let transverse = cross(normal, radial);
            return Ok(std::array::from_fn(|i| {
                a[0] * radial[i] + a[1] * transverse[i] + a[2] * normal[i]
            }));
        }
        if matches!(self, Self::Schwarzschild) {
            return precision_forces::schwarzschild_acceleration(state, mu);
        }
        if let Self::Radiation {
            area,
            albedo,
            infrared,
            quadrature: q,
        } = self
        {
            if !mass.is_finite() || mass <= 0.0 || !reflectivity.is_finite() || reflectivity < 0.0 {
                return Err(
                    "Earth radiation requires positive mass and nonnegative finite area/Cr.".into(),
                );
            }
            if *area == 0.0 || reflectivity == 0.0 {
                return Ok([0.0; 3]);
            }
            let position = mv(&stage.rotation, state[..3].try_into().unwrap(), false);
            let (a, ir) = precision_forces::earth_radiation_components(
                position,
                stage.sun,
                stage.elapsed,
                6378.137,
                &q[0],
                &q[1],
                &q[2],
                &q[3],
                *albedo,
                *infrared,
                None,
                None,
            )?;
            let scale = area * reflectivity / mass / 1000.0;
            let a = mv(&stage.rotation, a, true);
            let ir = mv(&stage.rotation, ir, true);
            return Ok(std::array::from_fn(|i| a[i] * scale + ir[i] * scale));
        }
        let position = mv(&stage.rotation, state[..3].try_into().unwrap(), false);
        let fixed = match self {
            Self::Solid {
                zero_tide,
                pole,
                sun_mu,
                moon_mu,
            } => {
                let coefficients = solid_coefficients(stage, mu, *zero_tide, *pole, *sun_mu, *moon_mu)?;
                crate::perturbations::tidal_acceleration_fixed(position, &coefficients.0, &coefficients.1, 4, mu, stage.radius)?
            },
            Self::Ocean { context, pole } => context.acceleration(
                position,
                stage.jd_tt,
                stage.jd_ut1,
                if *pole {
                    Some((stage.pole[0], stage.pole[1]))
                } else {
                    None
                },
                mu,
                stage.radius,
            )?,
            _ => unreachable!(),
        };
        Ok(mv(&stage.rotation, fixed, true))
    }
}

#[cfg(test)]
mod tests {
    use super::{PrecisionForce, PrecisionStage, ECOM2, OCEAN, SOLID};

    #[test]
    fn solid_cache_requires_exact_inputs_even_at_predicted_slot() {
        use super::{SolidCacheKey, SolidDegrees, TideCache, NEXT_SOLID, SOLID_BLOCK};
        let mut cache = TideCache::default();
        let key = |epoch: u64| {
            let mut k = SolidCacheKey([0; 16]);
            k.0[8] = epoch;
            k
        };
        let field = |x| SolidDegrees {
            c: [x; 15],
            s: [-0.0; 15],
        };
        for i in 0..=SOLID_BLOCK {
            cache.insert(key(i as u64), field(i as f64));
        }
        for i in 0..=SOLID_BLOCK {
            let value = cache.find(key(i as u64)).unwrap();
            assert_eq!(value.0[10], i as f64);
            assert_eq!(value.1[10].to_bits(), (-0.0_f64).to_bits());
        }
        for index in 0..16 {
            NEXT_SOLID.set(0);
            let mut other = key(0);
            other.0[index] = (-0.0_f64).to_bits();
            assert!(cache.find(other).is_none());
            cache.insert(other, field(-1.));
            assert_eq!(cache.find(other).unwrap().0[10], -1.);
            if index != 8 {
                assert!(cache.find(key(0)).is_none());
            }
            cache.insert(key(0), field(0.));
        }
    }

    #[test]
    fn cached_solid_degrees_preserve_bits_and_reject_nonzero_prefixes() {
        let mut field = ([0.; 25], [0.; 25]);
        for i in 10..25 {
            field.0[i] = (i - 10) as f64;
            field.1[i] = -field.0[i];
        }
        let restored = super::SolidDegrees::pack(&field).unwrap().expand();
        assert_eq!(field.0.map(f64::to_bits), restored.0.map(f64::to_bits));
        assert_eq!(field.1.map(f64::to_bits), restored.1.map(f64::to_bits));
        field.1[9] = -0.;
        assert!(super::SolidDegrees::pack(&field).is_none());
        field.1[9] = 0.;
        field.0[0] = 1.;
        assert!(super::SolidDegrees::pack(&field).is_none());
    }

    #[test]
    fn shared_tide_basis_preserves_both_orders_and_separate_fields() {
        for degree in [2, 4, 6, 7, 20] {
            let count = (degree + 1) * (degree + 1);
            let mut rows = vec![0.; count * 4];
            for n in 2..=degree {
                for m in 0..=n {
                    rows[4 * (n * (degree + 1) + m)] = (n + m) as f64 * 1e-12;
                }
            }
            let mut forces = [
                PrecisionForce::new((SOLID, vec![0., 1., 1.327e11, 4902.8], vec![])).unwrap(),
                PrecisionForce::new((OCEAN, vec![degree as f64, 1.], vec![vec![1.; 6], rows])).unwrap(),
            ];
            let stage = PrecisionStage {
                rotation: [0., -1., 0., 1., 0., 0., 0., 0., 1.],
                sun: [1.49e8, 2.0e6, -1.0e6], moon: [3.7e5, -8.0e4, 3.0e4],
                jd_tt: 2459669.5, jd_ut1: 2459669.499, pole: [0.04, 0.42],
                elapsed: 0., radius: 6378.137,
            };
            let mut stages = [stage.clone(), PrecisionStage {
                jd_tt: 2459669.6, pole: [0.1, 0.3], radius: 6378., ..stage
            }];
            let mu = 398600.4418;
            for position in [[7000., -200., 400.], [0., 0., 6900.]] {
                let state = [position[0], position[1], position[2], 0., 0., 0.];
                for _ in 0..2 {
                    let pair = PrecisionForce::tide_pair(&forces, &stages, position, mu).unwrap().unwrap();
                    for i in 0..2 {
                        let single = forces[i].acceleration(state, &stages[i], mu, 1., 1.).unwrap();
                        assert_eq!(pair[i].map(f64::to_bits), single.map(f64::to_bits));
                    }
                    forces.reverse();
                    stages.reverse();
                }
            }
            stages[1].rotation[0] = -0.;
            assert!(PrecisionForce::tide_pair(&forces, &stages, [7000., 0., 0.], mu).unwrap().is_none());
        }
    }


    #[test]
    fn ecom2_plan_requires_seven_coefficients() {
        let force = PrecisionForce::new((ECOM2, vec![0.0; 7], vec![])).unwrap();
        assert_eq!(force.code(), ECOM2);
        assert!(PrecisionForce::new((ECOM2, vec![0.0; 6], vec![])).is_err());
    }
}
