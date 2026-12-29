//! Prepared DE440 planetary systems for Earth-centered ONP.
//! The table epoch is days relative to J2000. Avoid rounding a full Julian
//! date at every RK stage, especially on opposite sides of record boundaries.
use crate::environment::de440_prevalidated_position;
use crate::precision_forces::{EpochReader, EpochRows};
use std::sync::{Mutex, OnceLock};

type LastPositions = (Option<u64>, Vec<[f64; 3]>, usize);
type Positions = [[f64; 3]; 8];
static POSITIONS: OnceLock<Mutex<EpochRows<u64, Positions>>> = OnceLock::new();

struct Table {
    start: f64,
    span: f64,
    width: usize,
    rows: Vec<f64>,
}

impl Table {
    fn new(data: Vec<f64>) -> Result<Self, String> {
        if data.len() < 6 || data[1] <= 0. || !(1.0..=32.0).contains(&data[2])
            || data[2].fract() != 0. || !data.iter().all(|x| x.is_finite())
            || (data.len()-3) % (3 * data[2] as usize) != 0 {
            return Err("invalid planetary Chebyshev record layout".into());
        }
        Ok(Self { start: data[0], span: data[1], width: data[2] as usize, rows: data })
    }

    fn at(&self, day: f64) -> Result<[f64;3], String> {
        let n = self.width;
        let count = (self.rows.len()-3)/(3*n);
        let index = (((day-self.start)/self.span).ceil() as usize).saturating_sub(1);
        if index >= count || day < self.start {
            return Err(format!("planetary DE440 outside coverage at TDB day {day} from J2000"));
        }
        let row = &self.rows[3 + 3 * n * index..];
        let a = self.start + index as f64 * self.span;
        let m = de440_prevalidated_position(
            day,
            a,
            a + self.span,
            &row[..n],
            &row[n..2 * n],
            &row[2 * n..3 * n],
        )?;
        Ok(m.map(|x| x / 1000.))
    }
}

fn dot(a: [f64;3], b: [f64;3]) -> f64 {
    a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
}

/// Battin's rearrangement of differential third-body gravity. Compute
/// (|b-r|/|b|)^3 - 1 without subtracting two nearly equal numbers.
pub fn differential(r:[f64;3], b:[f64;3], gm:f64) -> Result<[f64;3],String> {
    let d = std::array::from_fn(|i| b[i]-r[i]);
    let b2 = dot(b,b);
    let d2 = dot(d,d);
    if !(b2>0. && d2>0. && gm>0.) {
        return Err("singular planetary third-body geometry or invalid GM".into());
    }
    let q = (dot(r,r)-2.*dot(r,b))/b2;
    let ratio = (d2/b2).sqrt();
    let f = q*(3.+q*(3.+q))/(1.+ratio*ratio*ratio);
    let scale = -gm/(d2*d2.sqrt());
    let a = std::array::from_fn(|i| scale*(r[i]+f*b[i]));
    if a.iter().all(|x| x.is_finite()) { Ok(a) } else { Err("nonfinite planetary force".into()) }
}

/// USNO Circular 179, eq. (2.6). The argument is Julian centuries of TT from J2000.
#[inline]
pub fn tdb_correction(tt: f64) -> f64 {
    0.001657 * (628.3076 * tt + 6.2401).sin()
        + 0.000022 * (575.3385 * tt + 4.2970).sin()
        + 0.000014 * (1256.6152 * tt + 6.1969).sin()
        + 0.000005 * (606.9777 * tt + 4.0212).sin()
        + 0.000005 * (52.9691 * tt + 0.4444).sin()
        + 0.000002 * (21.3299 * tt + 5.5431).sin()
        + 0.000010 * tt * (628.3076 * tt + 4.2490).sin()
}

#[cfg_attr(feature="python", pyo3::pyclass(name = "ONPEarthPlanets"))]
pub struct Planets {
    history: Option<EpochReader<u64, Positions>>,
    tt_start: f64,
    emb: Table,
    moon: Table,
    systems: Vec<(f64,Table)>,
    // Per immutable plan. Never cache spacecraft state or acceleration.
    last: Mutex<LastPositions>,
}

impl Planets {
    pub fn new(values: Vec<f64>, tables: Vec<Vec<f64>>) -> Result<Self,String> {
        if !(2..=9).contains(&values.len()) || tables.len()!=values.len()+1
            || values[1..].iter().any(|v| *v<=0.) {
            return Err("expected TT epoch, one to eight GMs, EMB, Moon and system tables".into());
        }
        let mut tables = tables.into_iter().map(Table::new);
        let emb = tables.next().unwrap()?;
        let moon = tables.next().unwrap()?;
        let systems = values[1..]
            .iter()
            .zip(tables)
            .map(|(&gm, table)| Ok((gm, table?)))
            .collect::<Result<Vec<_>, String>>()?;
        let sources = [&emb, &moon]
            .into_iter()
            .chain(systems.iter().map(|(_, t)| t));
        let history =
            (sources.clone().map(|t| t.rows.len() + 1).sum::<usize>() < 524_288).then(|| {
                let mut key: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
                key.insert(0, values.len() as u64);
                for table in sources {
                    key.push(table.rows.len() as u64);
                    key.extend(table.rows.iter().map(|v| v.to_bits()));
                }
                EpochRows::bind(&POSITIONS, key)
            });
        Ok(Self {
            history,
            tt_start: values[0],
            emb,
            moon,
            last: Mutex::new((None, vec![[0.; 3]; systems.len()], 0)),
            systems,
        })
    }

    fn positions(&self, time: f64) -> Result<std::sync::MutexGuard<'_, LastPositions>, String> {
        if !time.is_finite() {
            return Err("nonfinite planetary stage epoch".into());
        }
        let mut last = self.last.lock().map_err(|_| "planetary ephemeris cache unavailable")?;
        if last.0 != Some(time.to_bits()) {
            last.0 = None;
            let slot = last.2;
            let history = self
                .history
                .as_ref()
                .filter(|_| slot < crate::precision_forces::EPOCH_CAPACITY);
            if let Some(row) = history.and_then(|h| h.read(slot, time.to_bits())) {
                last.1.copy_from_slice(&row[..self.systems.len()]);
                last.0 = Some(time.to_bits());
                last.2 += 1;
                return Ok(last);
            }
            let tt = self.tt_start + time/86400.;
            let day = tt + tdb_correction(tt/36525.)/86400.;
            let emb = self.emb.at(day)?;
            let moon = self.moon.at(day)?;
            let earth: [f64;3] = std::array::from_fn(|i| emb[i]-moon[i]/(1.+81.3005682214972154));
            for ((_,table), position) in self.systems.iter().zip(&mut last.1) {
                let b = table.at(day)?;
                *position = std::array::from_fn(|i| b[i] - earth[i]);
            }
            if let Some(history) = history {
                let mut row = [[0.; 3]; 8];
                row[..self.systems.len()].copy_from_slice(&last.1);
                history.store(slot, time.to_bits(), row);
                last.2 += 1;
            }
            last.0 = Some(time.to_bits());
        }
        Ok(last)
    }

    pub fn acceleration(&self, time: f64, r: [f64;3]) -> Result<[f64;3],String> {
        let last = self.positions(time)?;
        let mut total = [0.;3];
        for ((gm,_),b) in self.systems.iter().zip(&last.1) {
            let a = differential(r,*b,*gm)?;
            for i in 0..3 { total[i] += a[i]; }
        }
        Ok(total)
    }
}

#[cfg(feature="python")]
#[pyo3::pymethods]
impl Planets {
    #[new]
    fn from_spec(values: Vec<f64>, tables: Vec<Vec<f64>>) -> pyo3::PyResult<Self> {
        Self::new(values,tables).map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Re-evaluate the same kernel at a saved state for review and external validation.
    fn sample(&self, time: f64, position: [f64;3]) -> pyo3::PyResult<Vec<([f64;3],[f64;3])>> {
        let last = self.positions(time).map_err(pyo3::exceptions::PyValueError::new_err)?;
        self.systems.iter().zip(&last.1).map(|((gm,_),b)| {
            differential(position,*b,*gm).map(|a| (*b,a)).map_err(pyo3::exceptions::PyValueError::new_err)
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distant_and_singular() {
        assert_eq!(differential([0.;3],[1.,0.,0.],1.).unwrap(), [0.;3]);
        assert!(differential([1.;3],[1.;3],1.).is_err());
        assert!(differential([1.;3],[0.;3],1.).is_err());
        let a = differential([1.,1.,0.],[1e17,0.,0.],1e34).unwrap();
        assert!((a[0]-2e-17).abs()<1e-31 && (a[1]+1e-17).abs()<1e-31);
    }
}
