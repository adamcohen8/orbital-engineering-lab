//! Near-Earth and deep-space partials in the numeric OGP contract. No TLE rounding or
//! epoch differentiation. A derivative is available only for a smooth row.
use super::{Elements, XPDOTP};
use sgp4::{
    differential::{DeepSpace, Dual, NearEarth},
    Orbit, WGS72,
};
use std::f64::consts::{PI, TAU};
use std::sync::Mutex;

// Seven physical element columns and an independent elapsed-minute lane.
type Seed = Dual<8>;

pub(super) fn seeded(p: Elements) -> Result<(Orbit<Seed>, Seed), String> {
    let values = [
        p.mean_motion_rev_day,
        p.eccentricity,
        p.inclination_deg,
        p.raan_deg,
        p.argp_deg,
        p.mean_anomaly_deg,
        p.bstar,
    ];
    Elements::from_array([
        p.epoch_jd_utc,
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
    ])?;
    let [n, e, i, node, perigee, phase, drag] =
        std::array::from_fn(|k| Seed::basis(values[k], k).unwrap());
    let radians = 1.0_f64.to_radians();
    let inclination = i * radians;
    let mean_motion = sgp4::differential::recovered_motion(&WGS72, inclination, e, n / XPDOTP)
        .ok_or("Invalid OGP mean-motion derivative")?;
    Ok((
        Orbit {
            inclination,
            right_ascension: node * radians,
            eccentricity: e,
            argument_of_perigee: perigee * radians,
            mean_anomaly: phase * radians,
            mean_motion,
        },
        drag,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Validity {
    Smooth,
    BranchLocal,
    Undefined,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// Retained for callers matching samples from near-Earth-only builds.
    DeepSpace,
    SingularElements,
    Switch,
    EccentricityFloor,
    RetrogradeGuard,
    AngleCut,
    IterationLimit,
    ClippedIteration,
    NonFiniteDerivative,
    ProbeChangedBranch,
    ProbeFailed,
}

/// A signed margin is the nominal quantity minus its threshold.
/// The perigee thresholds are ordered 98, 156 and 220 km.
#[derive(Debug, Clone, Copy)]
pub struct BranchTrace {
    pub period_margin_min: f64,
    pub perigee_margins_km: [f64; 3],
    pub simplified: bool,
    pub elliptic: bool,
    pub epoch_eccentricity: f64,
    pub eccentricity_margin: f64,
    pub floor_margin: f64,
    pub inclination_deg: f64,
    pub retrograde_margin: f64,
    pub kepler: sgp4::StepTrace,
}

impl BranchTrace {
    fn classify(&self, values: &[Seed; 6]) -> (Validity, Option<Reason>) {
        use Reason::*;
        use Validity::*;
        let k = self.kepler;
        if !k.converged {
            return (Undefined, Some(IterationLimit));
        }
        if self.epoch_eccentricity == 0.
            || self.inclination_deg == 0.
            || self.inclination_deg == 180.
        {
            return (Undefined, Some(SingularElements));
        }
        // Equality includes round-off in recovered periods and heights.
        if self.period_margin_min.abs() <= 1e-11
            || k.deep.is_some_and(|trace| trace.at_switch())
            || self.perigee_margins_km[..if k.deep.is_some() { 2 } else { 3 }]
                .iter()
                .any(|x| x.abs() <= 1e-9)
            || (!self.simplified && self.eccentricity_margin.abs() <= 1e-15)
            || self.floor_margin.abs() <= 1e-15
            || self.retrograde_margin.abs() <= f64::EPSILON
        {
            return (Undefined, Some(Switch));
        }
        let longitude = k.longitude_rad.rem_euclid(TAU);
        if longitude.min(TAU - longitude) <= 1e-12 || PI - k.argument_rad.abs() <= 1e-12 {
            return (Undefined, Some(AngleCut));
        }
        if !values.iter().all(|x| x.is_finite()) {
            return (Undefined, Some(NonFiniteDerivative));
        }
        if self.floor_margin < 0. {
            return (BranchLocal, Some(EccentricityFloor));
        }
        if self.retrograde_margin < 0. {
            return (BranchLocal, Some(RetrogradeGuard));
        }
        // A clipped trial is common on eccentric half-day orbits. For deep
        // space we differentiate only the final converged simple root. Keep
        // the conservative near-Earth policy for its existing contract.
        if k.clipped && (k.deep.is_none() || k.root_slope <= f64::EPSILON.sqrt()) {
            return (BranchLocal, Some(ClippedIteration));
        }
        (Smooth, None)
    }

    fn same_branch(&self, other: &Self) -> bool {
        let perigee_limits = match (self.kepler.deep, other.kepler.deep) {
            (None, None) => 3,
            (Some(a), Some(b)) if a.same_branch(&b) => 2,
            _ => return false,
        };
        self.simplified == other.simplified
            && self.elliptic == other.elliptic
            && self.perigee_margins_km.map(f64::is_sign_negative)[..perigee_limits]
                == other.perigee_margins_km.map(f64::is_sign_negative)[..perigee_limits]
            && (self.kepler.longitude_rad / TAU).floor()
                == (other.kepler.longitude_rad / TAU).floor()
            && (self.kepler.argument_rad - other.kepler.argument_rad).abs() < PI
    }
}

#[derive(Debug, Clone)]
pub struct Sample {
    /// TEME km followed by km/s.
    pub state: [f64; 6],
    /// Rows follow state, columns follow Elements after the fixed epoch.
    pub jacobian: Option<[[f64; 7]; 6]>,
    /// TEME partials per elapsed minute. Absent at nonzero resonance grid knots.
    pub time_partial: Option<[f64; 6]>,
    pub validity: Validity,
    pub reason: Option<Reason>,
    pub trace: Option<BranchTrace>,
    pub period_min: f64,
    pub rejected_probe: Option<usize>,
}

enum Model {
    Near(NearEarth<8>),
    Deep(Mutex<DeepSpace<8>>),
}

/// A context has one immutable seed basis. Deep-space queries synchronize
/// access to their own transactional resonance cursor, never across objects.
pub struct DifferentialPropagator {
    elements: Elements,
    period_min: f64,
    model: Model,
}

impl DifferentialPropagator {
    pub fn new(elements: Elements) -> Result<Self, String> {
        let (orbit, drag) = seeded(elements)?;
        let period_min = TAU / orbit.mean_motion.value;
        let model = if let Some(near) = NearEarth::new(WGS72, drag, orbit.clone()) {
            Model::Near(near)
        } else {
            let epoch = (elements.epoch_jd_utc - 2_451_545.) / 365.25;
            let deep = DeepSpace::new(WGS72, epoch, drag, orbit)
                .ok_or("Invalid deep-space epoch or mean motion")?;
            Model::Deep(Mutex::new(deep))
        };
        Ok(Self {
            elements,
            period_min,
            model,
        })
    }

    pub fn propagate(&self, minutes: f64) -> Result<Sample, String> {
        if !minutes.is_finite() {
            return Err("OGP time offset must be finite".into());
        }
        let time = Seed::basis(minutes, 7).unwrap();
        let (result, perigee, simplified, elliptic) = match &self.model {
            Model::Near(ctx) => (
                ctx.propagate_seeded(time),
                ctx.perigee_km,
                ctx.simplified,
                ctx.elliptic,
            ),
            Model::Deep(ctx) => {
                let mut cursor = ctx.lock().map_err(|_| "Invalid OGP resonance cache")?;
                (
                    cursor.propagate_seeded(time),
                    cursor.perigee_km,
                    true,
                    false,
                )
            }
        };
        let (prediction, kepler) = result.map_err(|e| e.to_string())?;
        let inclination = if kepler.deep.is_some() {
            kepler.perturbed_inclination
        } else {
            self.elements.inclination_deg.to_radians()
        };
        let [x, y, z] = prediction.position;
        let [vx, vy, vz] = prediction.velocity;
        let values = [x, y, z, vx, vy, vz];
        let state = values.map(|x| x.value);
        if !state.iter().all(|x| x.is_finite()) {
            return Err("Non-finite OGP state".into());
        }
        let trace = BranchTrace {
            period_margin_min: self.period_min - 225.,
            perigee_margins_km: [98., 156., 220.].map(|km| perigee - km),
            simplified,
            elliptic,
            epoch_eccentricity: self.elements.eccentricity,
            eccentricity_margin: self.elements.eccentricity - 1e-4,
            floor_margin: kepler.unfloored_eccentricity - 1e-6,
            inclination_deg: self.elements.inclination_deg,
            retrograde_margin: (1. + inclination.cos()).abs() - 1.5e-12,
            kepler,
        };
        let (validity, reason) = trace.classify(&values);
        Ok(Sample {
            state,
            jacobian: (validity == Validity::Smooth)
                .then(|| values.map(|x| std::array::from_fn(|k| x.tangent[k]))),
            time_partial: (validity == Validity::Smooth
                && !kepler.deep.is_some_and(|deep| deep.step_boundary))
            .then(|| values.map(|x| x.tangent[7])),
            trace: Some(trace),
            validity,
            reason,
            period_min: self.period_min,
            rejected_probe: None,
        })
    }

    /// Reinitialize at caller-supplied trial points (e.g. a fit step or
    /// sigma points). This checks the sampled points, not the whole region.
    pub fn propagate_checked(&self, minutes: f64, probes: &[Elements]) -> Result<Sample, String> {
        let mut sample = self.propagate(minutes)?;
        if sample.validity == Validity::Smooth {
            for (index, &point) in probes.iter().enumerate() {
                let probe = Self::new(point).and_then(|p| p.propagate(minutes));
                let reason = match probe {
                    Ok(other)
                        if point.epoch_jd_utc == self.elements.epoch_jd_utc
                            && other.validity == Validity::Smooth
                            && sample
                                .trace
                                .zip(other.trace)
                                .is_some_and(|(a, b)| a.same_branch(&b)) =>
                    {
                        continue
                    }
                    Ok(_) if point.epoch_jd_utc == self.elements.epoch_jd_utc => {
                        Reason::ProbeChangedBranch
                    }
                    _ => Reason::ProbeFailed,
                };
                sample.validity = Validity::BranchLocal;
                sample.reason = Some(reason);
                sample.jacobian = None;
                sample.time_partial = None;
                sample.rejected_probe = Some(index);
                break;
            }
        }
        Ok(sample)
    }
}
