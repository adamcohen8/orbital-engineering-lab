//! OEL input contract for the vendored NRLMSISE-00 numerical core.

use crate::nrlmsise00_model::{gtd7d_selected, NrlmsiseFlags, NrlmsiseInput, NrlmsiseOutput};

// The native stage contract always enables the complete NRLMSISE model,
// requests density in g/cm^3 internally, and supplies the historical Ap
// array.  Keep the selected floating-point switches as a process constant so
// each density call does not rebuild and reselect the same 24 flags.
const fn native_flags() -> NrlmsiseFlags {
    let mut switches = [1; 24];
    switches[0] = 0;
    switches[9] = -1;
    let mut sw = [1.0; 24];
    sw[0] = 0.0;
    sw[9] = -1.0;
    NrlmsiseFlags {
        switches,
        sw,
        swc: sw,
    }
}

const NATIVE_FLAGS: NrlmsiseFlags = native_flags();

/// Packed order: day, second, altitude, latitude, longitude, local solar time,
/// F10.7A, F10.7, daily Ap, then the seven historical Ap entries.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) fn density(values: [f64; 16]) -> Result<f64, String> {
    if values.iter().any(|value| !value.is_finite())
        || values[0].fract() != 0.0
        || !(1.0..=366.0).contains(&values[0])
        || !(0.0..=86400.0).contains(&values[1])
        || values[2] < 0.0
        || !(-90.0..=90.0).contains(&values[3])
    {
        return Err("native NRLMSISE-00 requires finite nonnegative-altitude inputs".into());
    }
    if values[6] <= 0.0 || values[7] <= 0.0 || values[8..].iter().any(|value| *value < 0.0) {
        return Err("native NRLMSISE-00 requires positive solar flux and nonnegative Ap".into());
    }
    let input = &mut NrlmsiseInput {
        year: 2000,
        doy: values[0] as i32,
        sec: values[1],
        alt: values[2],
        g_lat: values[3],
        g_lon: values[4],
        lst: values[5],
        f107a: values[6],
        f107: values[7],
        ap: values[8],
        ap_array: values[9..16].try_into().unwrap(),
    };
    let mut output = NrlmsiseOutput::default();
    gtd7d_selected(input, &NATIVE_FLAGS, &mut output);
    let result = output.d[5] * 1000.0;
    if !result.is_finite() {
        return Err("native NRLMSISE-00 returned non-finite density".into());
    }
    Ok(result.max(0.0))
}

#[cfg(feature = "python")]
mod python {
    use super::*;
    use pyo3::{exceptions::PyValueError, prelude::*};

    #[pyfunction]
    fn environment_nrlmsise00_density(values: Vec<f64>) -> PyResult<f64> {
        let input: [f64; 16] = values
            .try_into()
            .map_err(|_| PyValueError::new_err("NRLMSISE-00 requires 16 prepared values"))?;
        density(input).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn environment_nrlmsise00_low_altitude_density(values: Vec<f64>) -> PyResult<f64> {
        environment_nrlmsise00_density(values)
    }

    pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_function(wrap_pyfunction!(environment_nrlmsise00_density, module)?)?;
        module.add_function(wrap_pyfunction!(environment_nrlmsise00_low_altitude_density, module)?)
    }
}

#[cfg(feature = "python")]
pub(crate) use python::register;

#[cfg(test)]
mod tests {
    use super::density;
    use super::NATIVE_FLAGS;
    use crate::nrlmsise00_model::{
        gtd7d, gtd7d_selected, NrlmsiseFlags, NrlmsiseInput, NrlmsiseOutput,
    };

    #[test]
    fn daily_drivers_follow_date_and_magnetic_history_without_reusing_density() {
        let original = [
            91., 43200., 400., 20., 30., 14., 150., 150., 4., 4., 4., 4., 4., 4., 4., 4.,
        ];
        let first = density(original).unwrap().to_bits();
        for (column, value) in [
            (0, 92.),
            (2, 401.),
            (3, 19.),
            (5, 15.),
            (10, 31.),
            (15, 55.),
        ] {
            let mut changed = original;
            changed[column] = value;
            assert_ne!(density(changed).unwrap().to_bits(), first, "input {column}");
            assert_eq!(density(original).unwrap().to_bits(), first);
        }
    }

    #[test]
    fn selected_native_flags_preserve_model_bits() {
        for values in [
            [
                91.0, 43200.0, 400.0, 20.0, 30.0, 14.0, 150.0, 150.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0,
                4.0, 4.0,
            ],
            [
                264.0, 11700.0, 95.0, 20.0, 30.0, 14.0, 150.0, 150.0, 40.0, 40.0, 40.0, 40.0, 40.0,
                40.0, 40.0, 40.0,
            ],
            [
                1.0, 0.0, 0.0, -89.9, 179.9, 0.1, 85.0, 90.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0,
            ],
        ] {
            let mut regular = NrlmsiseInput {
                year: 2000,
                doy: values[0] as i32,
                sec: values[1],
                alt: values[2],
                g_lat: values[3],
                g_lon: values[4],
                lst: values[5],
                f107a: values[6],
                f107: values[7],
                ap: values[8],
                ap_array: values[9..].try_into().unwrap(),
            };
            let mut selected = regular.clone();
            let mut flags = NrlmsiseFlags::default();
            flags.switches = [1; 24];
            flags.switches[0] = 0;
            flags.switches[9] = -1;
            let mut old = NrlmsiseOutput::default();
            let mut fast = NrlmsiseOutput::default();
            gtd7d(&mut regular, &mut flags, &mut old);
            gtd7d_selected(&mut selected, &NATIVE_FLAGS, &mut fast);
            assert_eq!(old.d.map(f64::to_bits), fast.d.map(f64::to_bits));
            assert_eq!(old.t.map(f64::to_bits), fast.t.map(f64::to_bits));
        }
    }

    #[test]
    fn high_altitude_quiet_and_disturbed_match_reference_values() {
        let mut input = [
            91.0, 43200.0, 400.0, 20.0, 30.0, 14.0, 150.0, 150.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0,
            4.0, 4.0,
        ];
        let quiet = density(input).unwrap();
        assert!((quiet / 7.068356430115259e-12 - 1.0).abs() < 5.0e-14);
        input[8..].fill(40.0);
        let disturbed = density(input).unwrap();
        assert!((disturbed / 8.902212997965044e-12 - 1.0).abs() < 5.0e-14);
        input[2] = -1.0;
        assert!(density(input).is_err());
    }

    #[test]
    fn low_altitude_disturbed_matches_reference_value() {
        let mut input = [
            264.0, 11700.0, 95.0, 20.0, 30.0, 14.0, 150.0, 150.0,
            40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0,
        ];
        let disturbed = density(input).unwrap();
        assert!((disturbed / 1.2695327861286798e-6 - 1.0).abs() < 5.0e-14);
        input[2] = 0.0;
        assert!(density(input).unwrap().is_finite());
    }

    fn canonical_species(
        alt: f64,
        fluxa: f64,
        flux: f64,
        ap: f64,
        mixing: i32,
        species: usize,
    ) -> f64 {
        use crate::nrlmsise00_model::{gtd7d, NrlmsiseFlags, NrlmsiseInput, NrlmsiseOutput};
        let mut input = NrlmsiseInput::default();
        input.doy = 90;
        input.sec = 0.0;
        input.alt = alt;
        input.g_lat = 0.12311480767211523;
        input.g_lon = 171.9327590811191;
        input.lst = 11.39003115622072;
        input.f107a = fluxa;
        input.f107 = flux;
        input.ap = ap;
        input.ap_array.fill(ap);
        let mut flags = NrlmsiseFlags::default();
        flags.switches = [1; 24];
        flags.switches[0] = 0;
        flags.switches[9] = -1;
        flags.switches[15] = mixing;
        let mut output = NrlmsiseOutput::default();
        gtd7d(&mut input, &mut flags, &mut output);
        output.d[species]
    }
    #[test]
    fn canonical_species_cutoffs_include_equality() {
        for (fluxa, flux, ap) in [(85.0, 90.0, 4.0), (150.0, 175.0, 40.0)] {
            for (species, cutoff) in [(0, 200.0), (1, 300.0)] {
                for alt in [cutoff - 0.000001, cutoff] {
                    assert_ne!(
                        canonical_species(alt, fluxa, flux, ap, 1, species),
                        canonical_species(alt, fluxa, flux, ap, 0, species)
                    );
                }
                assert_eq!(
                    canonical_species(cutoff + 0.000001, fluxa, flux, ap, 1, species),
                    canonical_species(cutoff + 0.000001, fluxa, flux, ap, 0, species)
                );
            }
        }
    }
}
