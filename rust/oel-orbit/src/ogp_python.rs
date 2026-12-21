//! Shared public OGP bindings; private OD and campaign bindings live elsewhere.
use crate::numeric_bytes::{decode_f64_bytes, output_bytes};
use crate::ogp;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

fn fixed<const N: usize>(values: Vec<f64>, name: &str) -> PyResult<[f64; N]> {
    values
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must have {N} values")))
}

#[pyfunction]
fn ogp_propagate_batch_bytes(
    py: Python<'_>,
    element_bytes: &[u8],
    time_bytes: &[u8],
    samples_per_object: usize,
) -> PyResult<(Py<PyBytes>, Py<PyBytes>, Vec<(usize, String)>)> {
    let elements = decode_f64_bytes(element_bytes)?;
    let times = decode_f64_bytes(time_bytes)?;
    let result = py
        .detach(|| ogp::propagate_batch(&elements, &times, samples_per_object))
        .map_err(PyValueError::new_err)?;
    Ok((
        output_bytes(py, &result.positions)?,
        output_bytes(py, &result.velocities)?,
        result.errors,
    ))
}

#[pyfunction]
fn ogp_propagate_batch_parallel_bytes(
    py: Python<'_>,
    element_bytes: &[u8],
    time_bytes: &[u8],
    samples_per_object: usize,
    workers: usize,
) -> PyResult<(Py<PyBytes>, Py<PyBytes>, Vec<(usize, String)>, usize)> {
    let elements = decode_f64_bytes(element_bytes)?;
    let times = decode_f64_bytes(time_bytes)?;
    let result = py
        .detach(|| {
            ogp::propagate_batch_with_workers(&elements, &times, samples_per_object, workers)
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        output_bytes(py, &result.positions)?,
        output_bytes(py, &result.velocities)?,
        result.errors,
        result.workers_used,
    ))
}

#[pyclass(name = "OGPContext")]
struct OgpContext {
    propagator: ogp::Propagator,
}

#[pymethods]
impl OgpContext {
    #[new]
    fn new(values: Vec<f64>) -> PyResult<Self> {
        let elements = ogp::Elements::from_array(fixed(values, "OGP elements")?)
            .map_err(PyValueError::new_err)?;
        let propagator = ogp::Propagator::new(elements).map_err(PyValueError::new_err)?;
        Ok(Self { propagator })
    }

    fn propagate(&mut self, tsince_min: f64) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let (position, velocity) = self
            .propagator
            .propagate(tsince_min)
            .map_err(PyValueError::new_err)?;
        Ok((position.to_vec(), velocity.to_vec()))
    }

    fn propagate_bytes(&mut self, py: Python<'_>, tsince_min: f64) -> PyResult<Py<PyBytes>> {
        let (position, velocity) = self
            .propagator
            .propagate(tsince_min)
            .map_err(PyValueError::new_err)?;
        let values = [
            position[0],
            position[1],
            position[2],
            velocity[0],
            velocity[1],
            velocity[2],
        ];
        output_bytes(py, &values)
    }

    fn propagate_many_bytes(
        &mut self,
        py: Python<'_>,
        time_bytes: &[u8],
    ) -> PyResult<(Py<PyBytes>, Py<PyBytes>, Vec<(usize, String)>)> {
        let times = decode_f64_bytes(time_bytes)?;
        let (positions, velocities, errors) = py.detach(|| {
            let mut positions = Vec::with_capacity(times.len() * 3);
            let mut velocities = Vec::with_capacity(times.len() * 3);
            let mut errors = Vec::new();
            for (index, time) in times.iter().copied().enumerate() {
                match self.propagator.propagate(time) {
                    Ok((position, velocity)) => {
                        positions.extend_from_slice(&position);
                        velocities.extend_from_slice(&velocity);
                    }
                    Err(error) => {
                        positions.extend_from_slice(&[0.0; 3]);
                        velocities.extend_from_slice(&[0.0; 3]);
                        errors.push((index, error));
                    }
                }
            }
            (positions, velocities, errors)
        });
        Ok((
            output_bytes(py, &positions)?,
            output_bytes(py, &velocities)?,
            errors,
        ))
    }

    fn propagate_many(&mut self, times_min: Vec<f64>) -> (Vec<f64>, Vec<f64>, Vec<String>) {
        let mut positions = Vec::with_capacity(times_min.len() * 3);
        let mut velocities = Vec::with_capacity(times_min.len() * 3);
        let mut errors = Vec::with_capacity(times_min.len());
        for time in times_min {
            match self.propagator.propagate(time) {
                Ok((position, velocity)) => {
                    positions.extend_from_slice(&position);
                    velocities.extend_from_slice(&velocity);
                    errors.push(String::new());
                }
                Err(error) => {
                    positions.extend_from_slice(&[0.0; 3]);
                    velocities.extend_from_slice(&[0.0; 3]);
                    errors.push(error);
                }
            }
        }
        (positions, velocities, errors)
    }
}

#[pyclass(name = "OGPSensitivityContext", frozen)]
struct OgpSensitivityContext {
    propagator: ogp::sensitivity::DifferentialPropagator,
}

fn input_vector<const N: usize>(values: Vec<f64>, name: &str) -> PyResult<[f64; N]> {
    let v = fixed(values, name)?;
    if !v.iter().all(|x| x.is_finite()) {
        return Err(PyValueError::new_err(format!("{name} must be finite")));
    }
    Ok(v)
}

fn elements(values: Vec<f64>) -> PyResult<ogp::Elements> {
    ogp::Elements::from_array(fixed(values, "OGP elements")?).map_err(PyValueError::new_err)
}

#[pymethods]
impl OgpSensitivityContext {
    #[new]
    fn new(values: Vec<f64>) -> PyResult<Self> {
        let propagator = ogp::sensitivity::DifferentialPropagator::new(elements(values)?)
            .map_err(PyValueError::new_err)?;
        Ok(Self { propagator })
    }

    /// Columns select the reported matrix. Products use the full physical basis.
    #[pyo3(signature = (minutes, *, columns=None, direction=None, loss_gradient=None, probes=None))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        minutes: f64,
        columns: Option<Vec<usize>>,
        direction: Option<Vec<f64>>,
        loss_gradient: Option<Vec<f64>>,
        probes: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let columns = columns.unwrap_or_else(|| (0..7).collect());
        if columns.is_empty()
            || columns
                .iter()
                .enumerate()
                .any(|(i, k)| *k >= 7 || columns[..i].contains(k))
        {
            return Err(PyValueError::new_err(
                "Expected distinct element columns in 0..7",
            ));
        }
        let direction = direction
            .map(|v| input_vector::<7>(v, "OGP direction"))
            .transpose()?;
        let gradient = loss_gradient
            .map(|v| input_vector::<6>(v, "TEME loss gradient"))
            .transpose()?;
        let trials = probes
            .unwrap_or_default()
            .into_iter()
            .map(elements)
            .collect::<PyResult<Vec<_>>>()?;
        let s = py
            .detach(|| self.propagator.propagate_checked(minutes, &trials))
            .map_err(PyValueError::new_err)?;
        let out = PyDict::new(py);
        out.set_item("model_revision", "oel.ogp.wgs72.improved.v1")?;
        out.set_item("state", s.state)?;
        out.set_item("validity", format!("{:?}", s.validity))?;
        out.set_item("reason", s.reason.map(|r| format!("{r:?}")))?;
        out.set_item("period_min", s.period_min)?;
        out.set_item("rejected_probe", s.rejected_probe)?;
        out.set_item("time_partial_per_min", s.time_partial)?;
        let selected = s
            .jacobian
            .map(|j| j.map(|row| columns.iter().map(|&k| row[k]).collect::<Vec<_>>()));
        out.set_item("jacobian", selected)?;
        let forward = s
            .jacobian
            .zip(direction)
            .map(|(j, d)| j.map(|row| row.iter().zip(d).map(|(a, b)| a * b).sum::<f64>()));
        let backward = s.jacobian.zip(gradient).map(|(j, g)| {
            std::array::from_fn::<_, 7, _>(|k| {
                j.iter().zip(g).map(|(row, w)| row[k] * w).sum::<f64>()
            })
        });
        if forward
            .iter()
            .flatten()
            .chain(backward.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err("Non-finite OGP contraction"));
        }
        out.set_item("directional", forward)?;
        out.set_item("loss_partials", backward)?;
        if let Some(t) = s.trace {
            let trace = PyDict::new(py);
            trace.set_item("period_margin_min", t.period_margin_min)?;
            trace.set_item("perigee_margins_km", t.perigee_margins_km)?;
            trace.set_item("simplified", t.simplified)?;
            trace.set_item("elliptic", t.elliptic)?;
            trace.set_item("eccentricity_margin", t.eccentricity_margin)?;
            trace.set_item("floor_margin", t.floor_margin)?;
            trace.set_item("retrograde_margin", t.retrograde_margin)?;
            trace.set_item("longitude_rad", t.kepler.longitude_rad)?;
            trace.set_item("argument_rad", t.kepler.argument_rad)?;
            trace.set_item("iterations", t.kepler.iterations)?;
            trace.set_item("clipped", t.kepler.clipped)?;
            trace.set_item("converged", t.kepler.converged)?;
            trace.set_item("last_correction_rad", t.kepler.last_correction_rad)?;
            if let Some(deep) = t.kepler.deep {
                trace.set_item("kepler_root_slope", t.kepler.root_slope)?;
                trace.set_item("resonance", format!("{:?}", deep.resonance))?;
                trace.set_item("motion_margins_rad_min", deep.motion_margins)?;
                trace.set_item("resonance_eccentricity_margins", deep.eccentricity_margins)?;
                trace.set_item("secular_node_margins_rad", deep.secular_margins)?;
                trace.set_item("lyddane_margin_rad", deep.inclination_margin)?;
                trace.set_item("node_delta_rad", deep.node_delta)?;
                trace.set_item("resonance_step_boundary", deep.step_boundary)?;
            }
            out.set_item("trace", trace)?;
        } else {
            out.set_item("trace", py.None())?;
        }
        Ok(out)
    }
}

#[pyclass(name = "OGPSensitivityBatch", frozen)]
struct OgpSensitivityBatch {
    inner: ogp::sensitivity_batch::SensitivityBatch,
}

#[pymethods]
impl OgpSensitivityBatch {
    #[classattr]
    const OBJECT_BUDGET: usize = ogp::sensitivity_batch::OBJECT_BUDGET;
    #[classattr]
    const SAMPLE_BUDGET: usize = ogp::sensitivity_batch::SAMPLE_BUDGET;
    #[classattr]
    const ROW_BYTES: usize = ogp::sensitivity_batch::ROW_BYTES;

    #[new]
    fn new(py: Python<'_>, rows: Vec<Option<[f64; 8]>>, budget: usize) -> PyResult<Self> {
        let inner = py
            .detach(|| ogp::sensitivity_batch::SensitivityBatch::new(&rows, budget))
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn sample_bytes(
        &self,
        py: Python<'_>,
        time_bytes: &[u8],
        samples: usize,
        workers: usize,
    ) -> PyResult<(Py<PyBytes>, Vec<(usize, String)>, usize, f64)> {
        let len = self
            .inner
            .output_size(samples, time_bytes.len() / 8, workers)
            .map_err(PyValueError::new_err)?;
        let times = decode_f64_bytes(time_bytes)?;
        let mut result = None;
        // The output has no Python readers until initialization succeeds.
        // Write it once, without a second tensor at the binding boundary.
        let data = PyBytes::new_with(py, len, |output| {
            result = Some(
                py.detach(|| {
                    let start = std::time::Instant::now();
                    let (errors, used) = self.inner.evaluate(&times, samples, workers, output)?;
                    Ok::<_, String>((errors, used, start.elapsed().as_secs_f64()))
                })
                .map_err(PyValueError::new_err)?,
            );
            Ok(())
        })?;
        let (errors, used, seconds) = result.unwrap();
        Ok((data.unbind(), errors, used, seconds))
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("OGP_DEEP_SPACE_DERIVATIVES", true)?;
    module.add_class::<OgpContext>()?;
    module.add_class::<OgpSensitivityContext>()?;
    module.add_class::<OgpSensitivityBatch>()?;
    module.add_function(wrap_pyfunction!(ogp_propagate_batch_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(
        ogp_propagate_batch_parallel_bytes,
        module
    )?)?;
    Ok(())
}
