//! Fixed-width forward derivatives for the general perturbations kernel.
use super::Geopotential;
use core::ops::{Add, Div, Mul, Neg, Sub};
#[cfg(not(feature = "std"))]
use num_traits::{Euclid, Float};

/// A value and N independent directional derivatives. Invalid domains
/// propagate non-finite lanes. Check is_finite before using a derivative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dual<const N: usize> {
    pub value: f64,
    pub tangent: [f64; N],
}

impl<const N: usize> From<f64> for Dual<N> {
    fn from(value: f64) -> Self {
        Self {
            value,
            tangent: [0.0; N],
        }
    }
}

impl<const N: usize> Dual<N> {
    pub fn basis(value: f64, axis: usize) -> Option<Self> {
        let mut seed = Self::from(value);
        *seed.tangent.get_mut(axis)? = 1.0;
        Some(seed)
    }

    pub fn is_finite(self) -> bool {
        self.value.is_finite() && self.tangent.iter().all(|x| x.is_finite())
    }

    fn chain(self, value: f64, slope: f64) -> Self {
        Self {
            value,
            tangent: self.tangent.map(|x| slope * x),
        }
    }

    pub fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.value.sin_cos();
        (self.chain(s, c), self.chain(c, -s))
    }

    pub fn sqrt(self) -> Self {
        let root = self.value.sqrt();
        self.chain(root, 0.5 / root)
    }

    pub fn powf(self, power: f64) -> Self {
        if power == 0.0 && self.is_finite() {
            return Self::from(1.0);
        }
        self.chain(self.value.powf(power), power * self.value.powf(power - 1.0))
    }

    /// Principal angle in [0, 2π). Its scalar coordinate jumps at the cut.
    pub fn wrapped(self) -> Self {
        let period = core::f64::consts::TAU;
        #[cfg(feature = "std")]
        let angle = self.value.rem_euclid(period);
        #[cfg(not(feature = "std"))]
        let angle = Euclid::rem_euclid(&self.value, &period);
        if angle == 0.0 || angle == period {
            self.chain(0.0, f64::NAN)
        } else {
            self.chain(angle, 1.0)
        }
    }

    pub fn atan2(self, x: Self) -> Self {
        let y = self;
        let r = x.value.hypot(y.value);
        let tangent =
            if !x.is_finite() || !y.is_finite() || r == 0.0 || (x.value < 0.0 && y.value == 0.0) {
                [f64::NAN; N]
            } else {
                core::array::from_fn(|k| {
                    ((x.value / r) * y.tangent[k] - (y.value / r) * x.tangent[k]) / r
                })
            };
        Self {
            value: y.value.atan2(x.value),
            tangent,
        }
    }
}

impl<const N: usize> Neg for Dual<N> {
    type Output = Self;
    fn neg(self) -> Self {
        self.chain(-self.value, -1.0)
    }
}

impl<const N: usize> Add for Dual<N> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            value: self.value + rhs.value,
            tangent: core::array::from_fn(|i| self.tangent[i] + rhs.tangent[i]),
        }
    }
}

impl<const N: usize> Sub for Dual<N> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            value: self.value - rhs.value,
            tangent: core::array::from_fn(|i| self.tangent[i] - rhs.tangent[i]),
        }
    }
}

impl<const N: usize> Mul for Dual<N> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            value: self.value * rhs.value,
            tangent: core::array::from_fn(|i| {
                self.value * rhs.tangent[i] + self.tangent[i] * rhs.value
            }),
        }
    }
}

impl<const N: usize> Div for Dual<N> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let value = self.value / rhs.value;
        if !rhs.value.is_finite() {
            return Self {
                value,
                tangent: [f64::NAN; N],
            };
        }
        Self {
            value,
            tangent: core::array::from_fn(|i| {
                (self.tangent[i] - value * rhs.tangent[i]) / rhs.value
            }),
        }
    }
}

macro_rules! mixed {
    ($trait:ident, $method:ident) => {
        impl<const N: usize> $trait<f64> for Dual<N> {
            type Output = Self;
            fn $method(self, rhs: f64) -> Self {
                self.$method(Self::from(rhs))
            }
        }
        impl<const N: usize> $trait<Dual<N>> for f64 {
            type Output = Dual<N>;
            fn $method(self, rhs: Dual<N>) -> Dual<N> {
                Dual::from(self).$method(rhs)
            }
        }
    };
}
mixed!(Add, add);
mixed!(Sub, sub);
mixed!(Mul, mul);
mixed!(Div, div);

pub(crate) use scalar::Left;

// Keep these method names out of scope for f64 in libm builds.
pub(crate) mod scalar {
    use core::ops::{Add, Div, Mul, Neg, Sub};
    // The scalar path and the fixed-width path instantiate the same equations.
    // Constants on the left of an expression stay f64 to preserve grouping.
    pub trait Left<S>:
        Add<S, Output = S> + Sub<S, Output = S> + Mul<S, Output = S> + Div<S, Output = S>
    {
    }
    impl<S> Left<S> for f64 where
        f64: Add<S, Output = S> + Sub<S, Output = S> + Mul<S, Output = S> + Div<S, Output = S>
    {
    }

    pub trait Scalar:
        Copy
        + From<f64>
        + Add<Output = Self>
        + Sub<Output = Self>
        + Mul<Output = Self>
        + Div<Output = Self>
        + Add<f64, Output = Self>
        + Sub<f64, Output = Self>
        + Mul<f64, Output = Self>
        + Div<f64, Output = Self>
        + Neg<Output = Self>
    {
        fn primal(self) -> f64;
        // A periodic coordinate has unit slope away from its branch cut.
        fn with_primal(self, value: f64) -> Self;
        fn powi(self, k: i32) -> Self;
        fn cos(self) -> Self;
        fn sin(self) -> Self;
        fn sin_cos(self) -> (Self, Self);
        fn atan2(self, x: Self) -> Self;
        fn abs(self) -> Self;
        fn sqrt(self) -> Self;
        fn powf(self, exponent: f64) -> Self;
        // Differentiate the implicit root even if the initial guess converged.
        fn kepler_trig(self, ax: Self, ay: Self, s: f64, c: f64) -> (Self, Self);
    }
}

#[cfg(feature = "std")]
use core::primitive::f64 as Math;
#[cfg(not(feature = "std"))]
use num_traits::Float as Math;

impl scalar::Scalar for f64 {
    fn with_primal(self, value: f64) -> Self {
        value
    }
    fn primal(self) -> f64 {
        self
    }
    fn powi(self, k: i32) -> Self {
        Math::powi(self, k)
    }
    fn cos(self) -> Self {
        Math::cos(self)
    }
    fn sin(self) -> Self {
        Math::sin(self)
    }
    fn sin_cos(self) -> (Self, Self) {
        Math::sin_cos(self)
    }
    fn atan2(self, x: Self) -> Self {
        Math::atan2(self, x)
    }
    fn abs(self) -> Self {
        Math::abs(self)
    }
    fn sqrt(self) -> Self {
        Math::sqrt(self)
    }
    fn powf(self, k: f64) -> Self {
        Math::powf(self, k)
    }
    fn kepler_trig(self, _ax: Self, _ay: Self, s: f64, c: f64) -> (Self, Self) {
        (s, c)
    }
}

impl<const N: usize> scalar::Scalar for Dual<N> {
    fn with_primal(self, value: f64) -> Self {
        Self { value, ..self }
    }
    fn primal(self) -> f64 {
        self.value
    }
    // The kernel uses positive integer powers only.
    fn powi(self, k: i32) -> Self {
        self.chain(
            Math::powi(self.value, k),
            f64::from(k) * Math::powi(self.value, k - 1),
        )
    }
    fn cos(self) -> Self {
        self.chain(Math::cos(self.value), -Math::sin(self.value))
    }
    fn sin(self) -> Self {
        self.chain(Math::sin(self.value), Math::cos(self.value))
    }
    fn sin_cos(self) -> (Self, Self) {
        self.sin_cos()
    }
    fn atan2(self, x: Self) -> Self {
        self.atan2(x)
    }
    fn abs(self) -> Self {
        self.chain(
            Math::abs(self.value),
            if self.value == 0.0 {
                f64::NAN
            } else {
                self.value.signum()
            },
        )
    }
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    fn powf(self, k: f64) -> Self {
        self.powf(k)
    }
    fn kepler_trig(self, ax: Self, ay: Self, s: f64, c: f64) -> (Self, Self) {
        // E = longitude - ay cos E + ax sin E. Only the derivative is
        // implicit. Reuse the scalar solver's final sine and cosine bits.
        let slope = 1.0 - c * ax.value - s * ay.value;
        let root = Self {
            value: self.value,
            tangent: core::array::from_fn(|k| {
                (self.tangent[k] - c * ay.tangent[k] + s * ax.tangent[k]) / slope
            }),
        };
        (root.chain(s, c), root.chain(c, -s))
    }
}

// The same expression and evaluation order as the upstream f64 conversion.
pub(crate) fn recover<S: scalar::Scalar>(g: &Geopotential, i: S, e: S, n: S) -> S {
    let c = S::from;
    let a1 = (c(g.ke) / n).powf(2.0 / 3.0);
    let p0 =
        c(0.75 * g.j2) * (c(3.0) * i.cos().powi(2) - c(1.0)) / (c(1.0) - e.powi(2)).powf(3.0 / 2.0);
    let d1 = p0 / a1.powi(2);
    let d0 = p0
        / (a1 * (c(1.0) - d1.powi(2) - d1 * (c(1.0 / 3.0) + c(134.0) * d1.powi(2) / c(81.0))))
            .powi(2);
    n / (c(1.0) + d0)
}

/// Recovered mean motion in rad/min, for a valid elliptic input in
/// rad/min, dimensionless eccentricity and radians. Reject invalid seeds.
pub fn recovered_motion<const N: usize>(
    g: &Geopotential,
    i: Dual<N>,
    e: Dual<N>,
    n: Dual<N>,
) -> Option<Dual<N>> {
    if !i.is_finite()
        || !e.is_finite()
        || !n.is_finite()
        || n.value <= 0.0
        || !(0.0..1.0).contains(&e.value)
        || !(0.0..=core::f64::consts::PI).contains(&i.value)
    {
        return None;
    }
    let result = recover(g, i, e, n);
    (result.is_finite() && result.value > 0.0).then_some(result)
}

/// Immutable near-Earth coefficients for a fixed set of input seeds.
/// Construction returns None for the deep-space branch.
pub struct NearEarth<const N: usize> {
    constants: crate::Constants<Dual<N>>,
    inclination: (Dual<N>, Dual<N>),
    pub perigee_km: f64,
    pub simplified: bool,
    pub elliptic: bool,
}

impl<const N: usize> NearEarth<N> {
    /// The input orbit must already use recovered Brouwer mean motion.
    pub fn new(g: Geopotential, drag: Dual<N>, orbit: crate::Orbit<Dual<N>>) -> Option<Self> {
        if orbit.mean_motion.value <= crate::NEAR_LIMIT {
            return None;
        }
        let inclination = orbit.inclination.sin_cos();
        let common = crate::Common::new(g, drag, &orbit);
        let perigee_km = common.perigee_km;
        let constants = crate::near_earth::constants(g, drag, orbit, common);
        use crate::propagator::{Elliptic, HighAltitude, Method};
        let (simplified, elliptic) = match &constants.method {
            Method::NearEarth {
                high_altitude: HighAltitude::No {},
                ..
            } => (true, false),
            Method::NearEarth {
                high_altitude: HighAltitude::Yes { elliptic, .. },
                ..
            } => (false, matches!(elliptic, Elliptic::Yes { .. })),
            _ => unreachable!(),
        };
        Some(Self {
            constants,
            inclination,
            perigee_km,
            simplified,
            elliptic,
        })
    }

    pub fn propagate(
        &self,
        t: crate::MinutesSinceEpoch,
    ) -> Result<(crate::Prediction<Dual<N>>, crate::StepTrace), crate::Error> {
        self.propagate_seeded(Dual::from(t.0))
    }

    /// Elapsed minutes with independent tangents at the fixed element epoch.
    pub fn propagate_seeded(
        &self,
        t: Dual<N>,
    ) -> Result<(crate::Prediction<Dual<N>>, crate::StepTrace), crate::Error> {
        let mut trace = crate::StepTrace::default();
        let (p22, p23) = self.constants.secular_angles(t);
        let elements = self.constants.near_elements(t, p22, p23, &mut trace)?;
        let result = self.constants.finish(
            crate::MinutesSinceEpoch(t.value),
            elements,
            Some(self.inclination),
            &mut trace,
        )?;
        Ok((result, trace))
    }
}

/// Resonance family of the recovered mean orbit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResonanceKind {
    NonResonant,
    Synchronous,
    HalfDay,
}

/// Signed margins are in rad/min, radians, or dimensionless eccentricity.
/// Only active thresholds participate in the branch comparison.
#[derive(Debug, Clone, Copy)]
pub struct DeepSpaceTrace {
    pub resonance: ResonanceKind,
    pub motion_margins: [f64; 4],
    pub eccentricity_margins: [f64; 4],
    pub secular_margins: [f64; 2],
    pub inclination_margin: f64,
    pub node: f64,
    pub node_delta: Option<f64>,
    pub step_boundary: bool,
}

impl DeepSpaceTrace {
    pub fn at_switch(&self) -> bool {
        let [lo, hi, a, b] = self.motion_margins;
        let [e, e65, e70, e715] = self.eccentricity_margins;
        let close = |x: f64| x.abs() <= 1e-15;
        close(lo)
            || close(hi)
            || (e >= -1e-15 && (close(a) || close(b)))
            || (a >= -1e-15 && b <= 1e-15 && close(e))
            || (self.resonance == ResonanceKind::HalfDay && [e65, e70, e715].into_iter().any(close))
            || self.secular_margins.into_iter().any(close)
            || self.inclination_margin.abs() <= 1e-13
            || self.node_delta.is_some_and(|d| {
                let rem = self.node % core::f64::consts::TAU;
                rem.abs() <= 1e-12
                    || core::f64::consts::TAU - rem.abs() <= 1e-12
                    || (d.abs() - core::f64::consts::PI).abs() <= 1e-12
            })
    }

    pub fn same_branch(&self, other: &Self) -> bool {
        self.resonance == other.resonance
            && (self.resonance != ResonanceKind::HalfDay
                || self.eccentricity_margins.map(f64::is_sign_negative)
                    == other.eccentricity_margins.map(f64::is_sign_negative))
            && self.secular_margins.map(f64::is_sign_negative)
                == other.secular_margins.map(f64::is_sign_negative)
            && match (self.node_delta, other.node_delta) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    Math::trunc(self.node / core::f64::consts::TAU)
                        == Math::trunc(other.node / core::f64::consts::TAU)
                        && (a - b).abs() < core::f64::consts::PI
                        && (a.abs() > core::f64::consts::PI) == (b.abs() > core::f64::consts::PI)
                }
                _ => false,
            }
    }
}

/// A seed basis owns both the initialized constants and the integration cursor.
/// Only completed 720-minute increments persist. The elapsed-time seed acts
/// on the final interpolation and periodic terms, never on a cached step.
pub struct DeepSpace<const N: usize> {
    constants: crate::Constants<Dual<N>>,
    state: Option<crate::ResonanceState<Dual<N>>>,
    last: Option<f64>,
    pub perigee_km: f64,
}

impl<const N: usize> DeepSpace<N> {
    /// Epoch is fixed in Julian years since J2000. Orbit uses recovered motion.
    pub fn new(
        g: Geopotential,
        epoch: f64,
        drag: Dual<N>,
        orbit: crate::Orbit<Dual<N>>,
    ) -> Option<Self> {
        if orbit.mean_motion.value > crate::NEAR_LIMIT || !epoch.is_finite() {
            return None;
        }
        let common = crate::Common::new(g, drag, &orbit);
        let perigee_km = common.perigee_km;
        let constants = crate::deep_space::constants(
            g,
            crate::iau_epoch_to_sidereal_time,
            epoch,
            orbit,
            common,
        );
        Some(Self {
            state: constants.initial_state(),
            constants,
            last: None,
            perigee_km,
        })
    }

    pub fn propagate_seeded(
        &mut self,
        t: Dual<N>,
    ) -> Result<(crate::Prediction<Dual<N>>, crate::StepTrace), crate::Error> {
        let mut state = if self
            .last
            .is_some_and(|prev| prev.signum() != t.value.signum() || t.value.abs() < prev.abs())
        {
            self.constants.initial_state()
        } else {
            self.state
        };
        let mut trace = crate::StepTrace::default();
        let (p22, p23) = self.constants.secular_angles(t);
        let elements = self.constants.deep_space_orbital_elements(
            state.as_mut(),
            t,
            p22,
            p23,
            false,
            &mut trace,
        )?;
        let result = self.constants.finish(
            crate::MinutesSinceEpoch(t.value),
            elements,
            None,
            &mut trace,
        )?;
        if trace.converged
            && result
                .position
                .iter()
                .chain(&result.velocity)
                .all(|x| x.is_finite())
        {
            self.last = Some(t.value);
            self.state = state;
        }
        Ok((result, trace))
    }
}
