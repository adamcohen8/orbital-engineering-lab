//! Built-in ONP stage assembly. Only time-dependent frames/ephemerides are
//! cached; density and atmosphere-relative velocity use every current stage.
use crate::{
    environment::{self, NativeEnvironmentContext},
    force_plan::StageInputs,
    precision_plan::{OCEAN, SCHWARZSCHILD, SOLID, STAGE_WIDTH},
};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3::{PyTraverseError, PyVisit};
use std::collections::{HashMap, VecDeque};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

type FrameSpec = (u8, Option<f64>, Vec<f64>, Vec<Vec<f64>>, String);
const IDENTITY: [f64; 9] = [1., 0., 0., 0., 1., 0., 0., 0., 1.];

struct Cache<T> {
    rows: HashMap<u64, T>,
    order: VecDeque<u64>,
}
impl<T: Clone> Cache<T> {
    fn new() -> Self {
        Self {
            rows: HashMap::new(),
            order: VecDeque::new(),
        }
    }
    fn get(&self, t: f64) -> Option<T> {
        self.rows.get(&t.to_bits()).cloned()
    }
    fn put(&mut self, t: f64, value: T, limit: usize) {
        let key = t.to_bits();
        if !self.rows.contains_key(&key) {
            self.order.push_back(key);
        }
        self.rows.insert(key, value);
        while self.order.len() > limit {
            self.rows.remove(&self.order.pop_front().unwrap());
        }
    }
}

struct Frame {
    path: String,
    mode: u8,
    jd: Option<f64>,
    values: [f64; 7],
    eop: Vec<Vec<f64>>,
    dat_intervals: Vec<(f64, f64)>,
    rotations: Mutex<Cache<[f64; 9]>>,
    derivatives: Mutex<Cache<[f64; 9]>>,
}
fn error(message: impl Into<String>) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(message.into())
}
impl Frame {
    // Identical frame slots can use one rotation cache, including the
    // derivative stencil. Numerical equality alone conflates signed zeros.
    fn same_inputs(&self, other: &Self) -> bool {
        let same = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        self.mode == other.mode
            && self.path == other.path
            && self.jd.map(f64::to_bits) == other.jd.map(f64::to_bits)
            && same(&self.values, &other.values)
            && self.eop.len() == other.eop.len()
            && self.eop.iter().zip(&other.eop).all(|(a, b)| same(a, b))
    }

    fn new((mode, jd, values, eop, path): FrameSpec) -> PyResult<Self> {
        let values: [f64; 7] = values
            .try_into()
            .map_err(|_| error("frame scalars must have seven values"))?;
        if mode > 2 || jd.is_some_and(|x| !x.is_finite()) || values.iter().any(|x| !x.is_finite()) {
            return Err(error("invalid native stage frame"));
        }
        if !eop.is_empty()
            && ((eop.len() != 5 && eop.len() != 7)
                || eop[0].is_empty()
                || eop
                    .iter()
                    .any(|row| row.len() != eop[0].len() || row.iter().any(|x| !x.is_finite()))
                || eop[0].windows(2).any(|w| w[1] <= w[0]))
        {
            return Err(error("invalid native EOP table"));
        }
        let dat_intervals = if eop.is_empty() {
            Vec::new()
        } else {
            (1..eop[0].len())
                .filter(|&i| (eop[4][i] - eop[4][i - 1]).abs() > 1e-9)
                .map(|i| (eop[0][i - 1], eop[0][i]))
                .collect()
        };
        Ok(Self {
            path,
            mode,
            jd,
            values,
            eop,
            dat_intervals,
            rotations: Mutex::new(Cache::new()),
            derivatives: Mutex::new(Cache::new()),
        })
    }
    fn elapsed_guard(&self, t: f64, interpolate: bool) -> PyResult<()> {
        if self.dat_intervals.is_empty() || self.jd.is_none() || t == 0.0 {
            return Ok(());
        }
        let start = self.jd.unwrap() - 2400000.5;
        let (lo, hi) = (t.min(0.), t.max(0.));
        for &(left, right) in &self.dat_intervals {
            let right_s = (right - start) * 86400.;
            if lo < right_s && right_s <= hi {
                return Err(error(format!(
                    "EOP-backed UTC elapsed time crosses a DAT leap-second boundary near MJD {:.9}; the current fixed-86400-second UTC conversion is not leap-second aware.",
                    right
                )));
            }
            // A scalar JD can round an interior sample onto either exact knot.
            if interpolate && (left - start) * 86400. < t && t < right_s {
                let sample_mjd = self.jd.unwrap() + t / 86400. - 2400000.5;
                if sample_mjd <= left || sample_mjd >= right {
                    return Err(error(format!("EOP DAT changes within the requested interpolation bracket [{:.9}, {:.9}]; linear DAT interpolation is unsafe across a leap-second boundary.", left, right)));
                }
            }
        }
        Ok(())
    }
    fn interp(&self, jd: f64) -> PyResult<[f64; 4]> {
        if self.eop.is_empty() {
            return Ok([
                self.values[0],
                self.values[1],
                self.values[2],
                self.values[3],
            ]);
        }
        let x = jd - 2400000.5;
        let tt = &self.eop[0];
        let last = tt.len() - 1;
        if self.mode != 2 && (x < tt[0] || x > tt[last]) {
            return Err(error(format!(
                "Requested MJD {x:.9} is outside EOP coverage [{:.9}, {:.9}] for {}. Set eop_extrapolation='hold' only when endpoint holding is intentional.",
                tt[0], tt[last], self.path
            )));
        }
        if x <= tt[0] {
            return Ok(std::array::from_fn(|a| self.eop[a + 1][0]));
        }
        if x >= tt[last] {
            return Ok(std::array::from_fn(|a| self.eop[a + 1][last]));
        }
        let right = tt.partition_point(|value| *value <= x);
        let left = right - 1;
        if x == tt[left] {
            return Ok(std::array::from_fn(|a| self.eop[a + 1][left]));
        }
        if (self.eop[4][right] - self.eop[4][left]).abs() > 1e-9 {
            return Err(error(format!("EOP DAT changes within the requested interpolation bracket [{:.9}, {:.9}]; linear DAT interpolation is unsafe across a leap-second boundary.", tt[left], tt[right])));
        }
        Ok(std::array::from_fn(|a| {
            let yy = &self.eop[a + 1];
            let slope = (yy[right] - yy[left]) / (tt[right] - tt[left]);
            slope * (x - tt[left]) + yy[left]
        }))
    }
    fn rotation(
        &self,
        py: Python<'_>,
        native: Option<&Py<NativeEnvironmentContext>>,
        t: f64,
    ) -> PyResult<[f64; 9]> {
        if let Some(row) = self.rotations.lock().unwrap().get(t) {
            return Ok(row);
        }
        let row = if self.mode == 0 {
            environment::simple_rotation(t, self.jd, 7.2921159e-5).map_err(error)?
        } else {
            let jd = self
                .jd
                .ok_or_else(|| error("IAU76/80 frame requires an absolute epoch"))?;
            self.elapsed_guard(t, true)?;
            let sample_jd = jd + t / 86400.;
            let [xp, yp, dut, dat] = self.interp(sample_jd)?;
            let mut corrections = [self.values[4], self.values[5]];
            if self.eop.len() == 7 {
                let x = sample_jd - 2400000.5;
                let tt = &self.eop[0];
                let right = tt.partition_point(|value| *value <= x).min(tt.len() - 1);
                let left = right.saturating_sub(1);
                let fraction = if right == left {
                    0.
                } else {
                    ((x - tt[left]) / (tt[right] - tt[left])).clamp(0., 1.)
                };
                for (a, correction) in corrections.iter_mut().enumerate() {
                    let yy = &self.eop[a + 5];
                    *correction += yy[left] + fraction * (yy[right] - yy[left]);
                }
            }
            native
                .ok_or_else(|| error("native environment context is required"))?
                .borrow(py)
                .rotation_iau76_80(t, jd, xp, yp, dut, dat, corrections[0], corrections[1])?
                .try_into()
                .map_err(|_| error("invalid rotation shape"))?
        };
        self.rotations.lock().unwrap().put(t, row, 512);
        Ok(row)
    }
    fn derivative(
        &self,
        py: Python<'_>,
        native: Option<&Py<NativeEnvironmentContext>>,
        t: f64,
    ) -> PyResult<[f64; 9]> {
        if let Some(row) = self.derivatives.lock().unwrap().get(t) {
            return Ok(row);
        }
        let stencil = |offsets: &[f64], weights: &[f64]| -> PyResult<[f64; 9]> {
            let mut rows = Vec::new();
            for offset in offsets {
                rows.push(self.rotation(py, native, t + offset)?);
            }
            Ok(std::array::from_fn(|a| {
                let mut sum = weights[0] * rows[0][a];
                for i in 1..rows.len() {
                    sum += weights[i] * rows[i][a];
                }
                sum / 360.
            }))
        };
        let row = match stencil(&[60., 30., -30., -60.], &[-1., 8., -8., 1.]) {
            Ok(row) => row,
            Err(first) => match stencil(&[0., 30., 60., 90., 120.], &[-25., 48., -36., 16., -3.]) {
                Ok(row) => row,
                Err(_) => stencil(&[0., -30., -60., -90., -120.], &[25., -48., 36., -16., 3.])
                    .map_err(|_| first)?,
            },
        };
        self.derivatives.lock().unwrap().put(t, row, 512);
        Ok(row)
    }
}

// Match Python resource signatures (including inode and nanosecond ctime).
#[derive(PartialEq)]
struct Resource {
    path: String,
    signature: Option<(u64, u64, i128, i128)>,
}
fn signature(path: &str) -> Option<(u64, u64, i128, i128)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = std::fs::metadata(path).ok()?;
        Some((
            m.ino(),
            m.len(),
            m.mtime() as i128 * 1_000_000_000 + m.mtime_nsec() as i128,
            m.ctime() as i128 * 1_000_000_000 + m.ctime_nsec() as i128,
        ))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}
fn mv(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[3 * i] * v[0] + m[3 * i + 1] * v[1] + m[3 * i + 2] * v[2])
}
fn mtv(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[i] * v[0] + m[i + 3] * v[1] + m[i + 6] * v[2])
}

// One entry covers K2/K3 and K4/next K1. Use bit keys (including signed
// zero), and never keep spacecraft coordinates, local time or density here.
struct SolarProjection {
    epoch: u64,
    geometry: [u64; 12],
    longitude: f64,
}

// Internal, same-host transport. Every row stores its exact epoch. A
// rounded index is only a hint, never permission to interpolate a stage.
const GEOMETRY_WIDTH: usize = 46;
const ROW_BYTES: usize = GEOMETRY_WIDTH * 8;
const MAX_GEOMETRY_ROWS: usize = (64 * 1024 * 1024) / ROW_BYTES;
struct Geometry {
    start: f64,
    spacing: f64,
    rows: Py<PyBytes>,
}
impl Geometry {
    fn at(&self, py: Python<'_>, t: f64) -> Option<[f64; GEOMETRY_WIDTH]> {
        let i = ((t - self.start) / self.spacing).round() as usize;
        let raw = self.rows.as_bytes(py).chunks_exact(ROW_BYTES).nth(i)?;
        let values =
            std::array::from_fn(|j| f64::from_ne_bytes(raw[8 * j..8 * j + 8].try_into().unwrap()));
        (values[0].to_bits() == t.to_bits()).then_some(values)
    }
}

#[pyclass(name = "ONPStageContext")]
pub(crate) struct NativeStageContext {
    native: Option<Py<NativeEnvironmentContext>>,
    frames: Vec<Arc<Frame>>,
    codes: Vec<u8>,
    density_mode: u8,
    density_values: [f64; 6],
    geodetic: bool,
    density_callback: Option<Py<PyAny>>,
    density_body_inputs: bool,
    density_frame_inputs: bool,
    shadow_frame_inputs: bool,
    precision_body_inputs: bool,
    geometry: Option<Geometry>,
    nrlmsise00_inputs: Option<(Vec<f64>, Option<f64>, Option<Py<PyAny>>)>,
    solar_projection: Option<Mutex<Option<SolarProjection>>>,
    body_callback: Option<Py<PyAny>>,
    body_mode: u8,
    jd: Option<f64>,
    fixed_jd: Option<f64>,
    dat: Option<f64>,
    de440_clock: Option<Py<PyAny>>,
    resources: Vec<Resource>,
    fallback: Option<Py<PyAny>>,
    stale: AtomicBool,
    bodies: Mutex<Cache<([f64; 3], [f64; 3])>>,
}
#[pymethods]
impl NativeStageContext {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(native, frames, codes, density_mode, density_values, geodetic, density_callback, body_callback, body_mode, jd, fixed_jd, dat, resource_paths, fallback, density_body_inputs=false, density_frame_inputs=false, nrlmsise00_inputs=None, shadow_frame_inputs=false, native_solar_time=false, precision_body_inputs=false, de440_clock=None))]
    fn new(
        native: Option<Py<NativeEnvironmentContext>>,
        frames: Vec<FrameSpec>,
        codes: Vec<u8>,
        density_mode: u8,
        density_values: Vec<f64>,
        geodetic: bool,
        density_callback: Option<Py<PyAny>>,
        body_callback: Option<Py<PyAny>>,
        body_mode: u8,
        jd: Option<f64>,
        fixed_jd: Option<f64>,
        dat: Option<f64>,
        resource_paths: Vec<String>,
        fallback: Py<PyAny>,
        density_body_inputs: bool,
        density_frame_inputs: bool,
        nrlmsise00_inputs: Option<(Vec<f64>, Option<f64>, Option<Py<PyAny>>)>,
        shadow_frame_inputs: bool,
        native_solar_time: bool,
        precision_body_inputs: bool,
        de440_clock: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if frames.len() != 5
            || density_mode > 2
            || body_mode > 4
            || (matches!(body_mode, 1..=3)
                && (native.is_none() || (jd.is_none() && fixed_jd.is_none())))
            || frames
                .iter()
                .any(|frame| frame.0 != 0 && (native.is_none() || frame.1.is_none()))
        {
            return Err(error("invalid stage context specification"));
        }
        if density_body_inputs
            && !codes.iter().any(|code| matches!(code, 3 | 4 | 5))
            && !(codes.contains(&2) && body_mode == 1 && density_mode == 2)
        {
            return Err(error(
                "density body inputs require SRP or third-body forces",
            ));
        }
        if density_frame_inputs && !density_body_inputs {
            return Err(error("density frame inputs require prepared body inputs"));
        }
        let density_values: [f64; 6] = density_values
            .try_into()
            .map_err(|_| error("density scalars must have six values"))?;
        if density_values.iter().any(|x| !x.is_finite())
            || [jd, fixed_jd, dat]
                .into_iter()
                .flatten()
                .any(|x| !x.is_finite())
        {
            return Err(error("stage scalars must be finite"));
        }
        if let Some((drivers, lst, solar)) = &nrlmsise00_inputs {
            if density_mode != 2
                || drivers.len() != 10
                || drivers.iter().any(|x| !x.is_finite())
                || lst.is_some_and(|x| !x.is_finite())
                || solar.is_none()
                || (jd.is_none() && fixed_jd.is_none())
                || body_mode != 1
            {
                return Err(error("invalid explicit NRLMSISE stage inputs"));
            }
        }
        let mut shared: Vec<Arc<Frame>> = Vec::with_capacity(frames.len());
        for spec in frames {
            let frame = Frame::new(spec)?;
            let slot = shared
                .iter()
                .find(|old| old.same_inputs(&frame))
                .cloned()
                .unwrap_or_else(|| Arc::new(frame));
            shared.push(slot);
        }
        Ok(Self {
            native,
            frames: shared,
            codes,
            density_mode,
            density_values,
            geodetic,
            density_callback,
            density_body_inputs,
            density_frame_inputs,
            shadow_frame_inputs,
            precision_body_inputs,
            geometry: None,
            nrlmsise00_inputs,
            solar_projection: native_solar_time.then(|| Mutex::new(None)),
            body_callback,
            body_mode,
            jd,
            fixed_jd,
            dat,
            de440_clock,
            resources: resource_paths
                .into_iter()
                .map(|path| Resource {
                    signature: signature(&path),
                    path,
                })
                .collect(),
            fallback: Some(fallback),
            stale: AtomicBool::new(false),
            bodies: Mutex::new(Cache::new()),
        })
    }
    #[staticmethod]
    fn _geometry_capacity() -> usize {
        MAX_GEOMETRY_ROWS
    }

    // Only the history owner requests this for pinned, uniform schedules.
    // No force, density, local solar time or vehicle state enters the payload.
    #[pyo3(signature=(start, spacing, count, *, project_batch=None))]
    fn _geometry_bytes(
        &self,
        py: Python<'_>,
        start: f64,
        spacing: f64,
        count: usize,
        project_batch: Option<Py<PyAny>>,
    ) -> PyResult<Option<Py<PyBytes>>> {
        if !self.resources.is_empty()
            || self.body_mode == 0
                && (self.precision_body_inputs || self.codes.iter().any(|x| matches!(x, 3 | 4 | 5)))
            || count > MAX_GEOMETRY_ROWS
            || !spacing.is_finite()
            || spacing <= 0.
            || !start.is_finite()
            || self.codes.contains(&2)
                && (self.nrlmsise00_inputs.is_none() || self.solar_projection.is_none())
        {
            return Ok(None);
        }
        let mut bytes = Vec::with_capacity(count * ROW_BYTES);
        let mut projections = Vec::new();
        for i in 0..count {
            let t = start + i as f64 * spacing;
            let row = self.time_row(py, t)?;
            let mut item = [0.; GEOMETRY_WIDTH];
            item[0] = t;
            item[1..10].copy_from_slice(&row[..9]);
            item[10..16].copy_from_slice(&row[13..19]);
            if let Some((_, fixed, solar)) = &self.nrlmsise00_inputs {
                let rot = self.frames[2].rotation(py, self.native.as_ref(), t)?;
                item[16..25].copy_from_slice(&rot);
                if self.frames[1].mode != 0 {
                    item[25..34].copy_from_slice(&self.frames[1].rotation(
                        py,
                        self.native.as_ref(),
                        t,
                    )?);
                    item[34..43].copy_from_slice(&self.frames[1].derivative(
                        py,
                        self.native.as_ref(),
                        t,
                    )?);
                }
                if fixed.is_none() && project_batch.is_some() {
                    for x in rot.iter().chain(&row[13..16]) {
                        projections.extend_from_slice(&x.to_ne_bytes());
                    }
                } else if fixed.is_none() {
                    let Some(value) = self.project(
                        py,
                        solar.as_ref().unwrap(),
                        t,
                        [row[13], row[14], row[15]],
                        rot,
                    )?
                    else {
                        return Ok(None);
                    };
                    item[43] = value;
                }
                let jd = self
                    .fixed_jd
                    .unwrap_or_else(|| self.jd.unwrap() + t / 86400.);
                let Some(calendar) = crate::nrlmsise00_stage::calendar(jd) else {
                    return Ok(None);
                };
                item[44..].copy_from_slice(&calendar);
            }
            for v in item {
                if !v.is_finite() {
                    return Ok(None);
                }
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
            // Preserve NumPy's matrix-vector product, amortizing the Python
            // crossing over a bounded block. Per-stage weather guards and
            // the observer longitude still run in flat() for every state.
            if !projections.is_empty() && ((i + 1) % 1024 == 0 || i + 1 == count) {
                let project = project_batch.as_ref().unwrap();
                let result = project.call1(py, (PyBytes::new(py, &projections),))?;
                if result.is_none(py) {
                    return Ok(None);
                }
                let raw = result.bind(py).cast::<PyBytes>()?.as_bytes();
                let n = projections.len() / (12 * 8);
                if raw.len() != n * 8 {
                    return Err(error("invalid solar projection block"));
                }
                let first = (i + 1 - n) * ROW_BYTES;
                for (row, angle) in bytes[first..].chunks_exact_mut(ROW_BYTES).zip(raw.chunks_exact(8)) {
                    if !f64::from_ne_bytes(angle.try_into().unwrap()).is_finite() {
                        return Ok(None);
                    }
                    row[43 * 8..44 * 8].copy_from_slice(angle);
                }
                projections.clear();
            }
        }
        Ok(Some(PyBytes::new(py, &bytes).unbind()))
    }

    fn _bind_geometry(
        &mut self,
        start: f64,
        spacing: f64,
        rows: Py<PyBytes>,
        py: Python<'_>,
    ) -> PyResult<()> {
        let len = rows.as_bytes(py).len();
        if self.geometry.is_some()
            || !self.resources.is_empty()
            || len % ROW_BYTES != 0
            || len > MAX_GEOMETRY_ROWS * ROW_BYTES
            || !start.is_finite()
            || !spacing.is_finite()
            || spacing <= 0.
        {
            return Err(error("invalid ONP geometry schedule"));
        }
        self.geometry = Some(Geometry {
            start,
            spacing,
            rows,
        });
        Ok(())
    }

    fn __call__(&self, py: Python<'_>, t: f64, state: Vec<f64>) -> PyResult<Vec<f64>> {
        let state: [f64; 6] = state
            .try_into()
            .map_err(|_| error("stage state must have six values"))?;
        Ok(self.flat(py, t, state)?.to_vec())
    }
    #[staticmethod]
    fn supports_de440_clock() -> bool {
        true
    }
    #[staticmethod]
    fn supports_drag_only_solar_time() -> bool {
        true
    }
    #[staticmethod]
    fn supports_density_body_inputs() -> bool {
        true
    }
    #[staticmethod]
    fn supports_density_frame_inputs() -> bool {
        true
    }
    #[staticmethod]
    fn supports_shadow_frame_inputs() -> bool {
        true
    }
    #[staticmethod]
    fn supports_eop_nutation() -> bool {
        true
    }
    #[staticmethod]
    fn supports_nrlmsise00_inputs() -> bool {
        true
    }
    #[staticmethod]
    fn supports_native_solar_time() -> bool {
        true
    }
    #[staticmethod]
    fn _local_solar_time(longitude_deg: f64, sun_longitude: f64) -> f64 {
        crate::nrlmsise00_stage::local_solar_time(longitude_deg, sun_longitude)
    }
    #[getter]
    fn native_nrlmsise00_inputs(&self) -> bool {
        self.nrlmsise00_inputs.is_some() && !self.using_fallback()
    }
    #[staticmethod]
    fn _nrlmsise00_packet(
        jd: f64,
        coordinates: [f64; 3],
        lst: f64,
        drivers: [f64; 10],
    ) -> PyResult<Vec<f64>> {
        crate::nrlmsise00_stage::packet(jd, coordinates, lst, &drivers)
            .map(|x| x.to_vec())
            .ok_or_else(|| error("unsupported NRLMSISE UTC calendar"))
    }
    fn using_fallback(&self) -> bool {
        self.stale.load(Ordering::Relaxed)
    }
    fn _with_tides(
        slf: PyRef<'_, Self>,
        codes: Vec<u8>,
        geometry: Py<PyAny>,
        fallback: Py<PyAny>,
        empty: [f64; STAGE_WIDTH],
        hide_bodies: bool,
    ) -> Option<TideStages> {
        let solid = codes.contains(&SOLID);
        if !codes.iter().all(|&c| matches!(c, SCHWARZSCHILD | OCEAN | SOLID))
            || (solid && (slf.body_mode != 1
                || !(slf.precision_body_inputs || slf.codes.iter().any(|x| matches!(x, 3..=5)))))
        {
            return None;
        }
        Some(TideStages {
            base: Some(slf.into()),
            geometry: Some(geometry),
            fallback: Some(fallback),
            codes, empty, solid, hide_bodies,
            batch: None,
            previous: Some(Mutex::new(None)),
        })
    }

    #[getter]
    fn native_preparation(&self) -> bool {
        true
    }
    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        // Retain the reference adapter's private density-only compatibility
        // seam for older callers; new histories use this full native context.
        Ok(self
            .fallback
            .as_ref()
            .ok_or_else(|| error("cleared stage context"))?
            .bind(py)
            .getattr(name)?
            .unbind())
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.native)?;
        visit.call(&self.fallback)?;
        visit.call(&self.density_callback)?;
        if let Some((_, _, solar)) = &self.nrlmsise00_inputs {
            visit.call(solar)?;
        }
        visit.call(&self.de440_clock)?;
        visit.call(&self.body_callback)
    }
    fn __clear__(&mut self) {
        self.native = None;
        self.fallback = None;
        self.density_callback = None;
        self.nrlmsise00_inputs = None;
        self.de440_clock = None;
        self.body_callback = None;
        self.stale.store(true, Ordering::Relaxed);
    }
}
impl NativeStageContext {
    fn solar_time(
        &self,
        py: Python<'_>,
        callback: &Py<PyAny>,
        fixed: Option<f64>,
        t: f64,
        longitude: f64,
        sun: [f64; 3],
        rot: [f64; 9],
        scheduled: Option<f64>,
    ) -> PyResult<Option<f64>> {
        if self.solar_projection.is_none() {
            return callback.call1(py, (t, longitude, sun, rot))?.extract(py);
        };
        // The zero-argument guard still observes live owner and weather
        // changes on every stage, including fixed LST and cache hits.
        if let Some(lst) = fixed {
            return Ok(callback.call0(py)?.extract::<bool>(py)?.then_some(lst));
        }
        let projected = if let Some(value) = scheduled {
            if !callback.call0(py)?.extract::<bool>(py)? {
                return Ok(None);
            }
            value
        } else if let Some(value) = self.project(py, callback, t, sun, rot)? {
            value
        } else {
            return Ok(None);
        };
        Ok(Some(crate::nrlmsise00_stage::local_solar_time(
            longitude, projected,
        )))
    }

    fn project(
        &self,
        py: Python<'_>,
        callback: &Py<PyAny>,
        t: f64,
        sun: [f64; 3],
        rot: [f64; 9],
    ) -> PyResult<Option<f64>> {
        let cache = self.solar_projection.as_ref().unwrap();
        let epoch = t.to_bits();
        let geometry = std::array::from_fn(|i| {
            if i < 9 {
                rot[i].to_bits()
            } else {
                sun[i - 9].to_bits()
            }
        });
        let cached = cache
            .lock()
            .unwrap()
            .as_ref()
            .filter(|item| item.epoch == epoch && item.geometry == geometry)
            .map(|item| item.longitude);
        // Never hold a lock across a Python call. Keep the original NumPy
        // matmul, including its platform-specific rounding, on each miss.
        let projected = if let Some(value) = cached {
            if !callback.call0(py)?.extract::<bool>(py)? {
                return Ok(None);
            }
            value
        } else {
            let mut raw = [0_u8; 96];
            for (slot, bits) in raw.chunks_exact_mut(8).zip(geometry) {
                slot.copy_from_slice(&bits.to_ne_bytes());
            }
            let packed = pyo3::types::PyBytes::new(py, &raw);
            let Some(value) = callback.call1(py, (packed,))?.extract::<Option<f64>>(py)? else {
                return Ok(None);
            };
            *cache.lock().unwrap() = Some(SolarProjection {
                epoch,
                geometry,
                longitude: value,
            });
            value
        };
        Ok(Some(projected))
    }

    fn de440_bodies(&self, py: Python<'_>, t: f64) -> PyResult<([f64; 3], [f64; 3])> {
        if self.fixed_jd.is_none() {
            let interpolate = self.dat.is_none() && !self.frames[3].eop.is_empty();
            self.frames[4].elapsed_guard(t, interpolate)?;
        }
        let jd = self
            .fixed_jd
            .unwrap_or_else(|| self.jd.unwrap() + t / 86400.);
        let dat = match (self.dat, &self.de440_clock) {
            (Some(value), _) => value,
            (None, Some(clock)) => clock.call1(py, (jd, py.None(), py.None()))?.extract::<f64>(py)?,
            (None, None) => self.frames[3].interp(jd)?[3],
        };
        if !dat.is_finite() {
            return Err(error("DE440 TAI-UTC offset must be finite"));
        }
        let mjd = jd - 2400000.5 + (32.184 + dat) / 86400.;
        let tt = (mjd - 51544.5) / 36525.;
        let correction = crate::earth_planets::tdb_correction(tt);
        let tdb = mjd + correction / 86400. + 2400000.5;
        self.native
            .as_ref()
            .ok_or_else(|| error("DE440 context required"))?
            .borrow(py)
            .de440_positions(tdb, 81.3005682214972154, self.precision_body_inputs)
    }

    fn time_row(&self, py: Python<'_>, t: f64) -> PyResult<[f64; 19]> {
        let mut row = [0.; 19];
        row[..9].copy_from_slice(&IDENTITY);
        let body_forces = self.codes.iter().any(|x| matches!(x, 3 | 4 | 5));
        if body_forces || self.precision_body_inputs || self.density_body_inputs {
            let cached = self.bodies.lock().unwrap().get(t);
            let bodies = if let Some(bodies) = cached {
                bodies
            } else {
                let bodies = if self.body_mode == 1 {
                    self.de440_bodies(py, t)?
                } else if self.body_mode == 2 || self.body_mode == 3 {
                    if self.fixed_jd.is_none() {
                        self.frames[4].elapsed_guard(t, false)?;
                    }
                    let jd = self
                        .fixed_jd
                        .unwrap_or_else(|| self.jd.unwrap() + t / 86400.);
                    self.native
                        .as_ref()
                        .ok_or_else(|| error("analytic environment context required"))?
                        .borrow(py)
                        .analytic_bodies(jd, self.body_mode == 3)?
                } else if self.body_mode == 4 {
                    ([149597870.7, 0., 0.], [384400., 0., 0.])
                } else {
                    self.body_callback
                        .as_ref()
                        .ok_or_else(|| error("body callback required"))?
                        .call1(py, (t,))?
                        .extract(py)?
                };
                self.bodies.lock().unwrap().put(t, bodies, 8);
                bodies
            };
            row[13..16].copy_from_slice(&bodies.0);
            row[16..19].copy_from_slice(&bodies.1);
        }
        if self.codes.contains(&1) || self.shadow_frame_inputs {
            row[..9].copy_from_slice(&self.frames[0].rotation(py, self.native.as_ref(), t)?);
        }
        Ok(row)
    }
    fn flat(&self, py: Python<'_>, t: f64, state: [f64; 6]) -> PyResult<[f64; 19]> {
        if self.stale.load(Ordering::Relaxed)
            || self
                .resources
                .iter()
                .any(|r| r.signature.is_none() || signature(&r.path) != r.signature)
        {
            self.stale.store(true, Ordering::Relaxed);
            let row = self
                .fallback
                .as_ref()
                .ok_or_else(|| error("cleared stage context"))?
                .call1(py, (t, state))?;
            return crate::force_context::fixed_from_py(row.bind(py), "stage inputs");
        }
        if !t.is_finite() || state.iter().any(|x| !x.is_finite()) {
            return Err(error("stage state and time must be finite"));
        }
        let geometry = self.geometry.as_ref().and_then(|g| g.at(py, t));
        let mut row = if let Some(item) = &geometry {
            let mut row = [0.; 19];
            row[..9].copy_from_slice(&item[1..10]);
            row[13..19].copy_from_slice(&item[10..16]);
            row
        } else {
            self.time_row(py, t)?
        };
        let position = [state[0], state[1], state[2]];
        if self.codes.contains(&2) {
            row[9] = match self.density_mode {
                0 => self.density_values[0],
                1 => environment::radial_exponential_density(
                    position,
                    6378.137,
                    self.density_values[1],
                    self.density_values[2],
                    self.density_values[3],
                    self.density_values[4],
                )
                .map_err(error)?,
                _ => {
                    let rot = if let Some(item) = &geometry {
                        item[16..25].try_into().unwrap()
                    } else {
                        self.frames[2].rotation(py, self.native.as_ref(), t)?
                    };
                    let fixed = mv(&rot, position);
                    let coords = if self.geodetic {
                        let [lat, lon, alt] =
                            environment::ecef_to_geodetic_deg_km(fixed).map_err(error)?;
                        [alt.max(0.), lat, lon]
                    } else {
                        let radius =
                            (fixed[0] * fixed[0] + fixed[1] * fixed[1] + fixed[2] * fixed[2])
                                .sqrt();
                        [
                            (radius - 6378.137).max(0.),
                            if radius > 0. {
                                (fixed[2] / radius).clamp(-1., 1.).asin().to_degrees()
                            } else {
                                0.
                            },
                            fixed[1].atan2(fixed[0]).to_degrees(),
                        ]
                    };
                    let callback = self
                        .density_callback
                        .as_ref()
                        .ok_or_else(|| error("density callback required"))?;
                    let prepared_density = if let Some((drivers, fixed_lst, solar)) =
                        &self.nrlmsise00_inputs
                    {
                        // The compatibility callback observes replaced owners and
                        // mutable Ap histories before any snapshot is consumed.
                        let lst = self.solar_time(
                            py,
                            solar.as_ref().unwrap(),
                            *fixed_lst,
                            t,
                            coords[2],
                            [row[13], row[14], row[15]],
                            rot,
                            geometry.as_ref().map(|item| item[43]),
                        )?;
                        match lst {
                            Some(lst) => {
                                let jd = self
                                    .fixed_jd
                                    .unwrap_or_else(|| self.jd.unwrap() + t / 86400.);
                                let drivers: &[f64; 10] = drivers.as_slice().try_into().unwrap();
                                let packet = if let Some(item) = &geometry {
                                    Some(crate::nrlmsise00_stage::from_calendar(
                                        [item[44], item[45]],
                                        coords,
                                        lst,
                                        drivers,
                                    ))
                                } else {
                                    crate::nrlmsise00_stage::packet(jd, coords, lst, drivers)
                                };
                                match packet {
                                    Some(values) => Some(
                                        crate::nrlmsise00_native::density(values).map_err(error)?,
                                    ),
                                    None => None,
                                }
                            }
                            None => None,
                        }
                    } else {
                        None
                    };
                    let density = if let Some(value) = prepared_density {
                        value
                    } else if self.density_body_inputs {
                        // Reuse this exact stage's resource-bound ephemerides.
                        // Density and state-derived coordinates are never cached.
                        let bodies = ([row[13], row[14], row[15]], [row[16], row[17], row[18]]);
                        if self.density_frame_inputs {
                            // Share the exact guarded density-frame matrix;
                            // retain the Python solar projection arithmetic.
                            callback
                                .call1(py, (t, state, coords, bodies, rot))?
                                .extract::<f64>(py)?
                        } else {
                            callback
                                .call1(py, (t, state, coords, bodies))?
                                .extract::<f64>(py)?
                        }
                    } else {
                        callback.call1(py, (t, state, coords))?.extract::<f64>(py)?
                    };
                    density
                }
            };
            let relative = if self.frames[1].mode == 0 {
                environment::simple_atmosphere_relative_velocity(
                    state,
                    t,
                    self.frames[1].jd,
                    self.density_values[5],
                )
                .map_err(error)?
            } else {
                let rot = if let Some(item) = &geometry {
                    item[25..34].try_into().unwrap()
                } else {
                    self.frames[1].rotation(py, self.native.as_ref(), t)?
                };
                let dr = if let Some(item) = &geometry {
                    item[34..43].try_into().unwrap()
                } else {
                    self.frames[1].derivative(py, self.native.as_ref(), t)?
                };
                let vel = mv(&rot, [state[3], state[4], state[5]]);
                let rate = mv(&dr, position);
                mtv(&rot, std::array::from_fn(|a| vel[a] + rate[a]))
            };
            row[10..13].copy_from_slice(&relative);
        }
        if self.density_body_inputs
            && !self.precision_body_inputs
            && !self.codes.iter().any(|x| matches!(x, 3 | 4 | 5))
        {
            // Preserve the public stage row for a drag-only plan.
            row[13..19].fill(0.);
        }
        Ok(row)
    }
    pub(crate) fn prepare(&self, py: Python<'_>, t: f64, state: [f64; 6]) -> PyResult<StageInputs> {
        StageInputs::from_flat(self.flat(py, t, state)?).map_err(error)
    }
}

/// Only the common tide row is time-only. The base stage (including density)
/// always runs, even at two consecutive RK stages with identical times.
#[pyclass]
struct TideStages {
    batch: Option<TideBatch>,
    base: Option<Py<NativeStageContext>>,
    geometry: Option<Py<PyAny>>,
    fallback: Option<Py<PyAny>>,
    codes: Vec<u8>,
    empty: [f64; STAGE_WIDTH],
    solid: bool,
    hide_bodies: bool,
    previous: Option<Mutex<Option<(u64, [f64; STAGE_WIDTH])>>>,
}

// One bounded block per history. Index arithmetic is only a hint; even
// a one-ulp difference in the actual integrator clock takes the scalar path.
struct TideBatch {
    start: f64,
    spacing: f64,
    count: usize,
    prepare: Py<PyAny>,
    block: Mutex<(usize, Vec<[f64; STAGE_WIDTH]>)>,
    disabled: AtomicBool,
}

impl TideBatch {
    fn at(
        &self,
        py: Python<'_>,
        base: &NativeStageContext,
        solid: bool,
        t: f64,
        current: &[f64],
    ) -> PyResult<Option<[f64; STAGE_WIDTH]>> {
        let i = ((t - self.start) / self.spacing).round() as usize;
        let epoch = |j: usize| self.start + j as f64 * self.spacing;
        if self.disabled.load(Ordering::Relaxed) || i >= self.count || epoch(i).to_bits() != t.to_bits() {
            return Ok(None);
        }
        {
            let (first, rows) = &*self.block.lock().unwrap();
            if let Some(row) = i.checked_sub(*first).and_then(|j| rows.get(j)) {
                return Ok(Some(*row));
            }
        }
        const BLOCK: usize = 1024;
        let end = self.count.min(i.saturating_add(BLOCK));
        let mut bytes = Vec::with_capacity((end - i) * 7 * 8);
        for j in i..end {
            let time = epoch(j);
            let (sun, moon) = if !solid {
                ([0.; 3], [0.; 3])
            } else if j == i {
                // The base stage already resolved the first epoch.
                (current[..3].try_into().unwrap(), current[3..].try_into().unwrap())
            } else if let Some(item) = base.geometry.as_ref().and_then(|g| g.at(py, time)) {
                (item[10..13].try_into().unwrap(), item[13..16].try_into().unwrap())
            } else {
                // Defer coverage errors until the integrator actually visits
                // the epoch, preserving the ordinary stage error order.
                let Ok(bodies) = base.de440_bodies(py, time) else {
                    break;
                };
                // Share these exact DE440 samples with later base stages.
                // The cache belongs to this pinned native context.
                base.bodies.lock().unwrap().put(time, bodies, BLOCK);
                bodies
            };
            for x in [time].into_iter().chain(sun).chain(moon) {
                bytes.extend_from_slice(&x.to_ne_bytes());
            }
        }
        if bytes.is_empty() {
            return Ok(None);
        }
        let result = self.prepare.call1(py, (PyBytes::new(py, &bytes),))?;
        if result.is_none(py) {
            self.disabled.store(true, Ordering::Relaxed);
            return Ok(None);
        }
        let raw = result.bind(py).cast::<PyBytes>()?.as_bytes();
        if raw.len() != bytes.len() / 7 * STAGE_WIDTH {
            return Err(error("invalid tide block dimensions"));
        }
        let rows: Vec<_> = raw
            .chunks_exact(STAGE_WIDTH * 8)
            .map(|chunk| {
                std::array::from_fn(|k| {
                    f64::from_ne_bytes(chunk[k * 8..k * 8 + 8].try_into().unwrap())
                })
            })
            .collect();
        let row = rows[0];
        *self.block.lock().unwrap() = (i, rows);
        Ok(Some(row))
    }
}

#[pymethods]
impl TideStages {
    /// Active steps have no immutable history snapshot. Query the live
    /// frame and radius even at matching K2/K3 times.
    fn _use_live_geometry(&mut self) {
        self.previous = None;
    }

    fn _set_tide_batch(
        &mut self,
        start: f64,
        spacing: f64,
        count: usize,
        prepare: Py<PyAny>,
    ) -> PyResult<()> {
        if !start.is_finite() || !spacing.is_finite() || spacing <= 0. || count == 0 {
            return Err(error("invalid tide epoch grid"));
        }
        self.batch = Some(TideBatch {
            start, spacing, count, prepare,
            block: Mutex::new((0, Vec::new())),
            disabled: AtomicBool::new(false),
        });
        Ok(())
    }

    fn __call__(&self, py: Python<'_>, t: f64, state: Vec<f64>) -> PyResult<Vec<f64>> {
        let state = state.try_into().map_err(|_| error("stage state must have six values"))?;
        self.values(py, t, state)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.base)?;
        if let Some(batch) = &self.batch {
            visit.call(&batch.prepare)?;
        }
        visit.call(&self.geometry)?;
        visit.call(&self.fallback)
    }

    fn __clear__(&mut self) {
        self.base = None;
        self.geometry = None;
        self.batch = None;
        self.fallback = None;
    }
}

// Keep the Python callback's flat layout and the native representation
// on the same resource, validation and stage evaluation path.
enum TideRows {
    Native([f64; 19], [f64; STAGE_WIDTH]),
    Fallback(Vec<f64>),
}

impl TideStages {
    fn rows(&self, py: Python<'_>, t: f64, state: [f64; 6]) -> PyResult<TideRows> {
        let (Some(base), Some(geometry), Some(fallback)) = (&self.base, &self.geometry, &self.fallback) else {
            return Err(error("cleared tide stage context"));
        };
        let base = base.borrow(py);
        let mut row = base.flat(py, t, state)?;
        if base.stale.load(Ordering::Relaxed) || (self.solid &&
            row[13..].chunks_exact(3).any(|v| v.iter().all(|&x| x == 0.0))) {
            return fallback.call1(py, (t, row.to_vec()))?.extract(py).map(TideRows::Fallback);
        }
        // Never hold a lock while entering Python.
        let previous = self.previous.as_ref().and_then(|cache| *cache.lock().unwrap());
        let tide = if let Some((_, tide)) = previous.filter(|(key, _)| t != 0. && *key == t.to_bits()) {
            tide
        } else {
            let prepared = match &self.batch {
                Some(batch) => batch.at(py, &base, self.solid, t, &row[13..])?,
                None => None,
            };
            let tide = if let Some(tide) = prepared {
                tide
            } else {
                let values = geometry.call1(py, (t, row[13..].to_vec()))?;
                crate::force_context::fixed_from_py(values.bind(py), "tide stage")?
            };
            if let Some(cache) = &self.previous {
                *cache.lock().unwrap() = Some((t.to_bits(), tide));
            }
            tide
        };
        if self.hide_bodies {
            row[13..].fill(0.);
        }
        Ok(TideRows::Native(row, tide))
    }

    fn precision_rows<'a>(&'a self, tide: &'a [f64; STAGE_WIDTH])
        -> impl Iterator<Item = [f64; STAGE_WIDTH]> + 'a
    {
        self.codes.iter().map(move |&code| match code {
            SCHWARZSCHILD => self.empty,
            SOLID => *tide,
            OCEAN => {
                let mut ocean = *tide;
                ocean[9..15].fill(0.);
                ocean
            }
            _ => unreachable!(),
        })
    }

    fn prepare(&self, py: Python<'_>, t: f64, state: [f64; 6]) -> PyResult<StageInputs> {
        match self.rows(py, t, state)? {
            TideRows::Fallback(values) => StageInputs::from_values(values).map_err(error),
            TideRows::Native(row, tide) => {
                let mut stage = StageInputs::from_flat(row).map_err(error)?;
                stage.precision.reserve(self.codes.len());
                for values in self.precision_rows(&tide) {
                    let force = crate::precision_plan::PrecisionStage::from_flat(&values);
                    stage.precision.push(force.map_err(error)?);
                }
                Ok(stage)
            }
        }
    }

    fn values(&self, py: Python<'_>, t: f64, state: [f64; 6]) -> PyResult<Vec<f64>> {
        match self.rows(py, t, state)? {
            TideRows::Fallback(values) => Ok(values),
            TideRows::Native(row, tide) => {
                let mut values = Vec::with_capacity(19 + STAGE_WIDTH * self.codes.len());
                values.extend(row);
                values.extend(self.precision_rows(&tide).flatten());
                Ok(values)
            }
        }
    }
}

/// Append the elapsed epoch to the existing precision layout only on opt-in
/// plans. The ordinary native stage still uses its original 19 columns.
#[pyclass(name = "ONPPlanetStages")]
struct PlanetStages {
    base: Option<Py<PyAny>>,
}

#[pymethods]
impl PlanetStages {
    #[new]
    fn new(base: Option<Py<PyAny>>) -> Self {
        Self { base }
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(base) = &self.base { visit.call(base)?; }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.base = None;
    }
}

fn append_planets(stage: &mut StageInputs, t: f64) -> PyResult<()> {
    let mut row = [0.; STAGE_WIDTH];
    row[19] = t;
    stage
        .precision
        .push(crate::precision_plan::PrecisionStage::from_flat(&row).map_err(error)?);
    Ok(())
}

// Resolve the built-in stage layout once for the entire fixed segment.
// Borrow only final native classes. Custom owners and immutable tables
// continue through the ordinary per-call validation and dispatch.
pub(crate) fn fixed_stages<'py>(
    py: Python<'py>,
    callback: &'py Py<PyAny>,
) -> impl Fn(f64, [f64; 6]) -> PyResult<StageInputs> + 'py {
    let planets = callback.bind(py).extract::<PyRef<'py, PlanetStages>>().ok();
    let base = planets
        .as_ref()
        .and_then(|p| p.base.as_ref())
        .unwrap_or(callback);
    let tides = base.bind(py).extract::<PyRef<'py, TideStages>>().ok();
    let native = base
        .bind(py)
        .extract::<PyRef<'py, NativeStageContext>>()
        .ok();
    move |t, state| {
        let mut stage = if let Some(owner) = &tides {
            owner.prepare(py, t, state)?
        } else if let Some(owner) = &native {
            owner.prepare(py, t, state)?
        } else {
            return prepare(py, callback, t, state);
        };
        if planets.is_some() {
            append_planets(&mut stage, t)?;
        }
        Ok(stage)
    }
}

pub(crate) fn prepare(
    py: Python<'_>,
    callback: &Py<PyAny>,
    t: f64,
    state: [f64; 6],
) -> PyResult<StageInputs> {
    if callback.bind(py).is_instance_of::<ImmutableStageTable>() {
        callback
            .bind(py)
            .extract::<PyRef<'_, ImmutableStageTable>>()?
            .prepare(py, t, state)
    } else if callback.bind(py).is_instance_of::<NativeStageContext>() {
        let native = callback
            .bind(py)
            .extract::<PyRef<'_, NativeStageContext>>()?;
        native.prepare(py, t, state)
    } else if callback.bind(py).is_instance_of::<TideStages>() {
        let tides = callback.bind(py).extract::<PyRef<'_, TideStages>>()?;
        tides.prepare(py, t, state)
    } else if callback.bind(py).is_instance_of::<PlanetStages>() {
        let owner = callback.bind(py).extract::<PyRef<'_, PlanetStages>>()?;
        let mut stage = match &owner.base {
            Some(base) => prepare(py, base, t, state)?,
            None => StageInputs::from_flat([0.; 19]).map_err(error)?,
        };
        append_planets(&mut stage, t)?;
        Ok(stage)
    } else {
        let values = callback.call1(py, (t, state))?;
        if values.bind(py).len()? == 19 {
            StageInputs::from_flat(crate::force_context::fixed_from_py(
                values.bind(py),
                "stage inputs",
            )?)
            .map_err(error)
        } else {
            StageInputs::from_values(values.extract::<Vec<f64>>(py)?).map_err(error)
        }
    }
}

/// Exact caller-prepared time-only stages; never cache state or acceleration.
/// Every resource is checked at every RK stage. A changed/deleted resource
/// permanently restores the authoritative callback for this table.
#[pyclass(name = "ONPImmutableStageTable", module = "oel_rust_orbit")]
struct ImmutableStageTable {
    rows: HashMap<u64, StageInputs>,
    resources: Vec<Resource>,
    fallback: Option<Py<PyAny>>,
    stale: AtomicBool,
}

#[pymethods]
impl ImmutableStageTable {
    #[new]
    fn new(
        times: Vec<f64>,
        rows: Vec<Vec<f64>>,
        resource_paths: Vec<String>,
        fallback: Py<PyAny>,
    ) -> PyResult<Self> {
        if times.is_empty()
            || times.len() > 262144
            || times.len() != rows.len()
            || times.iter().any(|t| !t.is_finite())
            || times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(error(
                "immutable stages require 1..262144 distinct increasing finite epochs",
            ));
        }
        let rows = times
            .into_iter()
            .zip(rows)
            .map(|(t, row)| {
                StageInputs::from_values(row)
                    .map(|value| (t.to_bits(), value))
                    .map_err(error)
            })
            .collect::<PyResult<HashMap<_, _>>>()?;
        Ok(Self {
            rows,
            resources: resource_paths
                .into_iter()
                .map(|path| Resource {
                    signature: signature(&path),
                    path,
                })
                .collect(),
            fallback: Some(fallback),
            stale: AtomicBool::new(false),
        })
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.fallback)
    }
    fn __clear__(&mut self) {
        self.rows.clear();
        self.fallback = None;
        self.stale.store(true, Ordering::Relaxed);
    }
    fn row_count(&self) -> usize {
        self.rows.len()
    }
}

impl ImmutableStageTable {
    fn prepare(&self, py: Python<'_>, t: f64, state: [f64; 6]) -> PyResult<StageInputs> {
        if !t.is_finite() || state.iter().any(|x| !x.is_finite()) {
            return Err(error("stage state and time must be finite"));
        }
        if self.stale.load(Ordering::Relaxed)
            || self
                .resources
                .iter()
                .any(|r| r.signature.is_none() || signature(&r.path) != r.signature)
        {
            self.stale.store(true, Ordering::Relaxed);
            let row = self
                .fallback
                .as_ref()
                .ok_or_else(|| error("cleared stage table"))?
                .call1(py, (t, state))?;
            return StageInputs::from_values(row.extract::<Vec<f64>>(py)?).map_err(error);
        }
        self.rows
            .get(&t.to_bits())
            .cloned()
            .ok_or_else(|| error("epoch outside exact immutable stage schedule"))
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeStageContext>()?;
    module.add_class::<PlanetStages>()?;
    module.add_class::<ImmutableStageTable>()
}
