use crate::model;
use crate::third_body;

/// Predicted satellite position and velocity after SGP4 propagation
///
/// The position and velocity are given in the True Equator, Mean Equinox (TEME) of epoch reference frame.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Prediction<S = f64> {
    /// The three position components (x, y, z) in km
    pub position: [S; 3],

    /// The three velocity components (x, y, z) in km.s⁻¹
    pub velocity: [S; 3],
}

/// The Brouwer orbital elements
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Orbit<S = f64> {
    /// Angle between the equator and the orbit plane in rad
    pub inclination: S,

    /// Angle between vernal equinox and the point where the orbit crosses the equatorial plane in rad
    pub right_ascension: S,

    /// Shape of the orbit
    pub eccentricity: S,

    /// Angle between the ascending node and the orbit's point of closest approach to the earth in rad
    pub argument_of_perigee: S,

    /// Angle of the satellite location measured from perigee in rad
    pub mean_anomaly: S,

    /// Mean number of orbits per day in rad.min⁻¹
    pub mean_motion: S,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum Elliptic<S = f64> {
    No {},
    Yes { k11: S, k12: S, k13: S },
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum HighAltitude<S = f64> {
    No {},
    Yes {
        c5: S,
        d2: S,
        d3: S,
        d4: S,
        eta: S,
        k7: S,
        k8: S,
        k9: S,
        k10: S,
        elliptic: Elliptic<S>,
    },
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum Resonance<S = f64> {
    OneDay {
        dr1: S,
        dr2: S,
        dr3: S,
    },
    HalfDay {
        d2201: S,
        d2211: S,
        d3210: S,
        d3222: S,
        d4410: S,
        d4422: S,
        d5220: S,
        d5232: S,
        d5421: S,
        d5433: S,
        k14: S,
    },
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum Resonant<S = f64> {
    No {
        a0: S,
    },
    Yes {
        lambda_0: S,
        lambda_dot_0: S,
        sidereal_time_0: f64,
        resonance: Resonance<S>,
    },
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum Method<S = f64> {
    NearEarth {
        a0: S,
        k2: S,
        k3: S,
        k4: S,
        k5: S,
        k6: S,
        high_altitude: HighAltitude<S>,
    },
    DeepSpace {
        eccentricity_dot: S,
        inclination_dot: S,
        solar_perturbations: third_body::Perturbations<S>,
        lunar_perturbations: third_body::Perturbations<S>,
        resonant: Resonant<S>,
    },
}

/// Propagator variables calculated from epoch quantities and used during propagation
///
/// Constants can be initialized from general perturbation elements.
/// They are not mutated during propagation, which means they can
/// be used by different threads in parallel
/// (for example to generate predictions at different times).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Constants<S = f64> {
    pub(crate) geopotential: model::Geopotential,
    pub(crate) right_ascension_dot: S,
    pub(crate) argument_of_perigee_dot: S,
    pub(crate) mean_anomaly_dot: S,
    pub(crate) c1: S,
    pub(crate) c4: S,
    pub(crate) k0: S,
    pub(crate) k1: S,
    pub(crate) method: Method<S>,
    pub(crate) orbit_0: Orbit<S>,
}
