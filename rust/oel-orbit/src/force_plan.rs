//! Ordered built-in ONP forces. Time-dependent environment values are supplied by Python.

use crate::{
    harmonics::HarmonicTerms,
    precision_plan::{PrecisionForce, PrecisionStage, OCEAN, SOLID, STAGE_WIDTH},
    zonal,
};

pub const HARMONICS: u8 = 1;
pub const DRAG: u8 = 2;
pub const SRP: u8 = 3;
pub const SUN: u8 = 4;
pub const MOON: u8 = 5;
pub const J2: u8 = 6;
pub const J3: u8 = 7;
pub const J4: u8 = 8;

pub struct ForcePlan {
    pub codes: Vec<u8>,
    pub scalars: [f64; 15],
    pub shadow_model: u8,
    pub harmonics: Option<HarmonicTerms>,
    pub precision: Vec<PrecisionForce>,
}

#[derive(Clone)]
pub struct StageInputs {
    pub precision: Vec<PrecisionStage>,
    pub rotation: [f64; 9],
    pub density_kg_m3: f64,
    pub relative_velocity_eci_km_s: [f64; 3],
    pub sun_eci_km: [f64; 3],
    pub moon_eci_km: [f64; 3],
}

impl StageInputs {
    pub fn from_values(values: Vec<f64>) -> Result<Self, &'static str> {
        if values.len() < 19 || (values.len() - 19) % STAGE_WIDTH != 0 {
            return Err("stage inputs require 19 values plus 21 per precision force");
        }
        let mut stage = Self::from_flat(values[..19].try_into().unwrap())?;
        stage.precision = values[19..]
            .chunks_exact(STAGE_WIDTH)
            .map(PrecisionStage::from_flat)
            .collect::<Result<_, _>>()?;
        Ok(stage)
    }
    pub fn from_flat(values: [f64; 19]) -> Result<Self, &'static str> {
        if !values.iter().all(|value| value.is_finite()) {
            return Err("stage inputs must contain only finite values");
        }
        Ok(Self {
            precision: Vec::new(),
            rotation: values[0..9].try_into().unwrap(),
            density_kg_m3: values[9],
            relative_velocity_eci_km_s: values[10..13].try_into().unwrap(),
            sun_eci_km: values[13..16].try_into().unwrap(),
            moon_eci_km: values[16..19].try_into().unwrap(),
        })
    }
}

impl ForcePlan {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.scalars.iter().all(|value| value.is_finite()) || self.scalars[0] <= 0.0 {
            return Err("force-plan scalars must be finite and central mu positive");
        }
        if self.shadow_model > 3 {
            return Err("shadow model must be 0, 1, 2, or 3");
        }
        for &code in &self.codes {
            if !(HARMONICS..=crate::precision_plan::PLANETS).contains(&code) {
                return Err("unsupported Rust force code");
            }
            if code == HARMONICS && self.harmonics.is_none() {
                return Err("harmonic force requires normalized harmonic terms");
            }
        }
        if self
            .codes
            .iter()
            .copied()
            .filter(|code| *code > J4)
            .ne(self.precision.iter().map(PrecisionForce::code))
        {
            return Err("precision specifications must match ordered force codes");
        }
        if let Some(terms) = &self.harmonics {
            terms.validate()?;
        }
        Ok(())
    }

    pub fn acceleration(
        &self,
        state: [f64; 6],
        stage: &StageInputs,
        command: [f64; 3],
    ) -> Result<[f64; 3], String> {
        self.acceleration_with_mass(state, stage, command, self.scalars[2])
    }

    pub fn acceleration_with_mass(
        &self,
        state: [f64; 6],
        stage: &StageInputs,
        command: [f64; 3],
        mass_kg: f64,
    ) -> Result<[f64; 3], String> {
        self.acceleration_prepared(state, stage, command, mass_kg, false)
    }

    fn acceleration_prepared(
        &self,
        state: [f64; 6],
        stage: &StageInputs,
        command: [f64; 3],
        mass_kg: f64,
        uniform_b: bool,
    ) -> Result<[f64; 3], String> {
        if stage.precision.len() != self.precision.len() {
            return Err("precision stage count does not match force plan".into());
        }
        let mut precision_index = 0;
        let r = [state[0], state[1], state[2]];
        let norm2 = dot(r, r);
        if norm2 == 0.0 {
            return Err("two-body gravity is undefined at zero radius".into());
        }
        let scale = -self.scalars[0] / (norm2.sqrt() * norm2);
        let mut total = [
            scale * r[0] + command[0],
            scale * r[1] + command[1],
            scale * r[2] + command[2],
        ];
        let mut codes = self.codes.iter();
        while let Some(&code) = codes.next() {
            let part = match code {
                HARMONICS if uniform_b => self.harmonics.as_ref().unwrap().evaluate::<true>(
                    r,
                    stage.rotation,
                    self.scalars[14],
                    self.scalars[1],
                ),
                HARMONICS => self.harmonics.as_ref().unwrap().acceleration_eci(
                    r,
                    stage.rotation,
                    self.scalars[14],
                    self.scalars[1],
                ),
                DRAG => drag(stage, mass_kg, self.scalars[3], self.scalars[4]),
                SRP => srp(
                    r,
                    stage.sun_eci_km,
                    &self.scalars,
                    self.shadow_model,
                    mass_kg,
                    stage.rotation,
                ),
                SUN => third_body(r, stage.sun_eci_km, self.scalars[12])?,
                MOON => third_body(r, stage.moon_eci_km, self.scalars[13])?,
                // Zonal terms belong to the central-body field.  Slot 14 is
                // reserved for a harmonic model's coefficient-set mu and
                // may intentionally differ from the central mu in slot 0.
                J2..=J4 => zonal::component(code - 4, r, self.scalars[0]),
                crate::precision_plan::RADIATION..=crate::precision_plan::PLANETS => {
                    let index = precision_index;
                    // Only fuse adjacent tides. If either input is invalid, let
                    // the individual kernels report errors in original order.
                    if matches!(code, OCEAN | SOLID)
                        && matches!(codes.as_slice().first().copied(), Some(OCEAN | SOLID))
                    {
                        if let Ok(Some(parts)) = PrecisionForce::tide_pair(
                            &self.precision[index..],
                            &stage.precision[index..],
                            r,
                            self.scalars[0],
                        ) {
                            for part in parts {
                                for axis in 0..3 {
                                    total[axis] += part[axis];
                                }
                            }
                            precision_index += 2;
                            codes.next();
                            continue;
                        }
                    }
                    precision_index += 1;
                    self.precision[index].acceleration(
                        state,
                        &stage.precision[index],
                        self.scalars[0],
                        mass_kg,
                        self.scalars[7],
                    )?
                }
                _ => unreachable!(),
            };
            for axis in 0..3 {
                total[axis] += part[axis];
            }
        }
        Ok(total)
    }

    pub fn derivative(
        &self,
        state: [f64; 6],
        stage: &StageInputs,
        command: [f64; 3],
    ) -> Result<[f64; 6], String> {
        self.derivative_prepared(state, stage, command, false)
    }

    pub(crate) fn derivative_prepared(
        &self,
        state: [f64; 6],
        stage: &StageInputs,
        command: [f64; 3],
        uniform_b: bool,
    ) -> Result<[f64; 6], String> {
        let a = self.acceleration_prepared(state, stage, command, self.scalars[2], uniform_b)?;
        Ok([state[3], state[4], state[5], a[0], a[1], a[2]])
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn third_body(r: [f64; 3], body: [f64; 3], mu: f64) -> Result<[f64; 3], String> {
    let delta = [body[0] - r[0], body[1] - r[1], body[2] - r[2]];
    let d2 = dot(delta, delta);
    let b2 = dot(body, body);
    if d2 == 0.0 || b2 == 0.0 {
        if mu > 0.0 && (body == r || body == [0.0; 3]) {
            return Err("singular third-body gravity geometry".into());
        }
        return Ok([0.0; 3]);
    }
    let d3 = d2.sqrt().powi(3);
    let b3 = b2.sqrt().powi(3);
    Ok(std::array::from_fn(|i| mu * (delta[i] / d3 - body[i] / b3)))
}

fn drag(stage: &StageInputs, mass: f64, cd: f64, area: f64) -> [f64; 3] {
    if stage.density_kg_m3 <= 0.0 || mass <= 0.0 || area <= 0.0 {
        return [0.0; 3];
    }
    let v = stage.relative_velocity_eci_km_s;
    let speed = dot(v, v).sqrt() * 1.0e3;
    let scale = -0.5 * stage.density_kg_m3 * cd * area / mass * speed;
    std::array::from_fn(|i| scale * v[i])
}

fn illumination(alpha: f64, beta: f64, gamma: f64) -> f64 {
    if beta <= 0.0 || gamma >= alpha + beta {
        return 1.0;
    }
    if alpha > beta && gamma <= alpha - beta {
        return 0.0;
    }
    if beta > alpha && gamma <= beta - alpha {
        return (1.0 - alpha * alpha / (beta * beta)).max(0.0);
    }
    if gamma <= 0.0 {
        return if alpha >= beta {
            0.0
        } else {
            (1.0 - alpha * alpha / (beta * beta)).max(0.0)
        };
    }
    // Four times the area of the triangle of centers and a limb intersection.
    // atan2 retains the small angles lost by acos near either contact. The
    // visible crescent is the solar segment minus the terrestrial segment.
    let sum = alpha + beta;
    let diff = alpha - beta;
    let area4 = ((sum - gamma) * (sum + gamma) * (gamma - diff) * (gamma + diff)).sqrt();
    let solar = area4.atan2(diff * sum - gamma * gamma);
    let earth = area4.atan2(diff * sum + gamma * gamma);
    let segment = |angle: f64| angle - 0.5 * (2.0 * angle).sin();
    ((segment(solar) - (alpha / beta).powi(2) * segment(earth)) / std::f64::consts::PI)
        .clamp(0.0, 1.0)
}

fn cross_norm_squared(r: [f64; 3], rho: [f64; 3]) -> f64 {
    let cross = [
        r[1] * rho[2] - r[2] * rho[1],
        r[2] * rho[0] - r[0] * rho[2],
        r[0] * rho[1] - r[1] * rho[0],
    ];
    dot(cross, cross)
}

fn disc_separation(r: [f64; 3], rho: [f64; 3]) -> f64 {
    // At the umbra apex the normalized dot can round to one for distinct rays.
    cross_norm_squared(r, rho).sqrt().atan2(-dot(r, rho))
}

pub(crate) fn cylindrical_shadow(
    r: [f64; 3],
    sun: [f64; 3],
    r_norm: f64,
    sun_norm: f64,
    radius: f64,
) -> f64 {
    if r_norm <= radius {
        return 0.0;
    }
    if sun_norm <= 0.0 || dot(r, sun) >= 0.0 {
        return 1.0;
    }
    // The difference of squared ranges loses the limb offset far down the cylinder.
    let axis = sun.map(|x| x / sun_norm);
    if cross_norm_squared(r, axis) < radius * radius {
        0.0
    } else {
        1.0
    }
}

const WGS84_FLATTENING: f64 = 1.0 / 298.257223563;

fn ellipsoid_limb_angle(r: [f64; 3], sun: [f64; 3], radius: f64) -> f64 {
    let distance = dot(r, r).sqrt();
    let u = r.map(|x| x / distance);
    let mut v = std::array::from_fn(|i| sun[i] - dot(sun, u) * u[i]);
    if dot(v, v).sqrt() <= 1e-12 * dot(sun, sun).sqrt().max(1.) {
        let axis = (0..3).min_by(|&a, &b| u[a].abs().total_cmp(&u[b].abs())).unwrap();
        v = std::array::from_fn(|i| if i == axis { 1. - u[axis] * u[i] } else { -u[axis] * u[i] });
    }
    let norm = dot(v, v).sqrt();
    v = v.map(|x| x / norm);
    let q = [1., 1., (1.0 - WGS84_FLATTENING).powi(-2)].map(|x| x / radius.powi(2));
    let a: f64 = (0..3).map(|i| u[i] * q[i] * u[i]).sum();
    let b: f64 = (0..3).map(|i| u[i] * q[i] * v[i]).sum();
    let c: f64 = (0..3).map(|i| v[i] * q[i] * v[i]).sum();
    if a * distance.powi(2) <= 1. { return std::f64::consts::FRAC_PI_2; }
    let y = ((1. - 1. / (a * distance.powi(2))) / (c - b * b / a)).sqrt();
    let x = (1. / distance - b * y) / a;
    y.atan2(distance - x)
}

#[cfg(test)]
mod tests {
    use super::{ForcePlan, J2};
    use crate::force_plan::StageInputs;
    use crate::zonal;

    #[test]
    fn zonal_uses_central_mu_not_harmonic_mu_slot() {
        let central_mu = 398_600.4415;
        let harmonic_mu = 123_456.789;
        let plan = ForcePlan {
            codes: vec![J2],
            scalars: [
                central_mu,
                6_378.137,
                300.0,
                2.2,
                1.0,
                7.292_115_146_706_98e-5,
                1.0,
                1.2,
                4.56e-6,
                149_597_870.7,
                6_378.137,
                695_700.0,
                1.327_124_400_18e11,
                4_902.800066,
                harmonic_mu,
            ],
            shadow_model: 0,
            harmonics: None,
            precision: Vec::new(),
        };
        let stage = StageInputs::from_flat([
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ])
        .expect("identity stage inputs are valid");
        let state = [7_000.0, 200.0, 300.0, 0.0, 7.5, 1.0];
        let actual = plan
            .acceleration(state, &stage, [0.0; 3])
            .expect("valid force plan evaluates");
        let position = [state[0], state[1], state[2]];
        let radius_squared = position.iter().copied().map(|value| value * value).sum::<f64>();
        let radius = radius_squared.sqrt();
        let central: [f64; 3] = position
            .map(|value| -central_mu * value / (radius * radius_squared));
        let j2 = zonal::component(J2 - 4, position, central_mu);
        let expected: [f64; 3] = std::array::from_fn(|axis| central[axis] + j2[axis]);
        assert!(
            actual
                .iter()
                .zip(expected.iter())
                .all(|(got, want)| (*got - *want).abs() < 1.0e-18),
            "actual={actual:?}, expected={expected:?}"
        );
    }
}

fn srp(r: [f64; 3], sun: [f64; 3], s: &[f64; 15], shadow_model: u8, mass_kg: f64, rotation: [f64; 9]) -> [f64; 3] {
    let r_norm = dot(r, r).sqrt();
    let sun_norm = dot(sun, sun).sqrt();
    let rho = [sun[0] - r[0], sun[1] - r[1], sun[2] - r[2]];
    let rho_norm = dot(rho, rho).sqrt();
    if rho_norm == 0.0 || mass_kg <= 0.0 || s[6] <= 0.0 {
        return [0.0; 3];
    }
    let shadow = match shadow_model {
        0 => 1.0,
        1 => cylindrical_shadow(r, sun, r_norm, sun_norm, s[10]),
        3 => oblate_shadow(r, sun, rho, r_norm, sun_norm, rho_norm, s, rotation),
        _ => spherical_conical_shadow(r, rho, r_norm, rho_norm, s[10], s[11]),
    };
    let scale = -s[8] * (s[9] / rho_norm).powi(2) * s[7] * s[6] / mass_kg / 1.0e3 * shadow;
    std::array::from_fn(|i| scale * rho[i] / rho_norm)
}


pub(crate) fn spherical_conical_shadow(
    r: [f64; 3],
    rho: [f64; 3],
    r_norm: f64,
    rho_norm: f64,
    radius: f64,
    sun_radius: f64,
) -> f64 {
    if r_norm <= radius {
        return 0.0;
    }
    if rho_norm < r_norm {
        return 1.0;
    }
    let earth_ratio = radius / r_norm;
    let sun_ratio = sun_radius / rho_norm;
    let cos_gamma = -dot(r, rho) / (r_norm * rho_norm);
    if cos_gamma <= 0.0 && earth_ratio * earth_ratio + sun_ratio * sun_ratio <= 1.0 {
        return 1.0;
    }
    let alpha = earth_ratio.clamp(-1.0, 1.0).asin();
    let beta = sun_ratio.clamp(-1.0, 1.0).asin();
    illumination(alpha, beta, disc_separation(r, rho))
}

fn oblate_shadow(
    r: [f64; 3],
    sun: [f64; 3],
    rho: [f64; 3],
    r_norm: f64,
    sun_norm: f64,
    rho_norm: f64,
    s: &[f64; 15],
    rotation: [f64; 9],
) -> f64 {
    let radius = s[10];
    let rotate = |v: [f64; 3]| {
        std::array::from_fn(|i| {
            rotation[i * 3] * v[0] + rotation[i * 3 + 1] * v[1] + rotation[i * 3 + 2] * v[2]
        })
    };
    let mut fixed = None;
    if r_norm <= radius {
        let r_fixed = rotate(r);
        let polar_radius = radius * (1.0 - WGS84_FLATTENING);
        let scaled = [r_fixed[0] / radius, r_fixed[1] / radius, r_fixed[2] / polar_radius];
        if dot(scaled, scaled) <= 1.0 {
            return 0.0;
        }
        fixed = Some(r_fixed);
    }
    if rho_norm < r_norm || sun_norm == 0.0 {
        return 1.0;
    }

    // The enclosing sphere bounds the oblate disc for the no-overlap shortcut.
    let earth_ratio = radius / r_norm;
    let sun_ratio = s[11] / rho_norm;
    let cos_gamma = -dot(r, rho) / (r_norm * rho_norm);
    if cos_gamma <= 0.0 && earth_ratio * earth_ratio + sun_ratio * sun_ratio <= 1.0 {
        return 1.0;
    }
    let alpha = ellipsoid_limb_angle(fixed.unwrap_or_else(|| rotate(r)), rotate(sun), radius);
    let beta = sun_ratio.clamp(-1.0, 1.0).asin();
    illumination(alpha, beta, disc_separation(r, rho))
}
