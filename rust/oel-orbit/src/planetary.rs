//! Prepared body-centered ONP. No Earth force ABI or Python stage callbacks.
use crate::adaptive::{self, StepInfo};

pub type RotationInput = (Vec<u8>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>, bool);
pub type AtmosphereInput = (u8, u8, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, bool);
pub type EphemerisInput = (Vec<f64>, Vec<i64>, Vec<Vec<f64>>);
type Matrix = [f64; 9];
pub(crate) const GRAVITY_DOMAIN_ERROR: &str =
    "planetary harmonics require an exterior position above the gravity reference sphere";

fn norm(v: [f64; 3]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}
fn mv(m: Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| m[3 * i + j] * v[j]).sum())
}
fn mtv(m: Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| m[3 * j + i] * v[j]).sum())
}
fn mm(a: Matrix, b: Matrix) -> Matrix {
    std::array::from_fn(|i| (0..3).map(|j| a[(i / 3) * 3 + j] * b[j * 3 + i % 3]).sum())
}
fn finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}
pub fn tdb(tt: f64) -> (f64, f64) {
    let g = (357.53 + 0.9856003 * tt / 86400.).to_radians();
    let rate = 0.9856003_f64.to_radians() / 86400.;
    (
        tt + 0.001657 * g.sin() + 0.000022 * (2. * g).sin(),
        1. + rate * (0.001657 * g.cos() + 0.000044 * (2. * g).cos()),
    )
}

#[derive(Clone)]
pub struct Rotation {
    axes: Vec<u8>,
    polynomials: Vec<f64>,
    terms: Vec<Vec<f64>>,
    bounds: [f64; 2],
    pole: bool,
}
impl Rotation {
    pub fn new(x: RotationInput) -> Result<Self, String> {
        let (axes, polynomials, terms, bounds, pole) = x;
        if axes.is_empty()
            || axes.len() > 8
            || axes.iter().any(|v| *v != 0 && *v != 2)
            || polynomials.len() != 3 * axes.len()
            || !finite(&polynomials)
            || bounds.len() != 2
            || !finite(&bounds)
            || bounds[0] >= bounds[1]
            || (pole && axes.len() != 3)
        {
            return Err("invalid planetary rotation dimensions/coverage".into());
        }
        for term in &terms {
            if term.len() != 5
                || !finite(term)
                || term[0] < 0.
                || term[0].fract() != 0.
                || term[0] >= axes.len() as f64
                || (term[4] != 0. && term[4] != 1.)
            {
                return Err("invalid planetary periodic rotation term".into());
            }
        }
        Ok(Self {
            axes,
            polynomials,
            terms,
            bounds: [bounds[0], bounds[1]],
            pole,
        })
    }
    pub fn evaluate(&self, tt: f64) -> Result<(Matrix, Matrix), String> {
        let (time, time_rate) = tdb(tt);
        if !time.is_finite() || time < self.bounds[0] || time > self.bounds[1] {
            return Err("planetary rotation epoch outside coverage".into());
        }
        let days = time / 86400.;
        let mut angles = Vec::new();
        let mut rates = Vec::new();
        for p in self.polynomials.chunks_exact(3) {
            angles.push(p[0] + p[1] * days + p[2] * days * days);
            rates.push((p[1] + 2. * p[2] * days) / 86400. * time_rate);
        }
        for term in &self.terms {
            let phase = (term[2] + term[3] * days).to_radians();
            let i = term[0] as usize;
            let (trig, derivative) = if term[4] == 0. {
                (phase.sin(), phase.cos())
            } else {
                (phase.cos(), -phase.sin())
            };
            angles[i] += term[1] * trig;
            rates[i] += term[1] * derivative * term[3].to_radians() / 86400. * time_rate;
        }
        if self.pole {
            angles = vec![angles[2], 90. - angles[1], 90. + angles[0]];
            rates = vec![rates[2], -rates[1], rates[0]];
        }
        let mut r = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        let mut d = [0.; 9];
        for ((axis, angle), rate) in self.axes.iter().zip(angles).zip(rates) {
            let (s, c) = angle.rem_euclid(360.).to_radians().sin_cos();
            let (a, ap) = if *axis == 0 {
                (
                    [1., 0., 0., 0., c, s, 0., -s, c],
                    [0., 0., 0., 0., -s, c, 0., -c, -s],
                )
            } else {
                (
                    [c, s, 0., -s, c, 0., 0., 0., 1.],
                    [-s, c, 0., -c, -s, 0., 0., 0., 0.],
                )
            };
            let da = mm(d, a);
            let ra = mm(r, ap);
            d = std::array::from_fn(|i| da[i] + ra[i] * rate.to_radians());
            r = mm(r, a);
        }
        Ok((r, d))
    }
}

#[derive(Clone)]
pub struct Atmosphere {
    kind: u8,
    datum: u8,
    p: Vec<f64>,
    heights: Vec<f64>,
    logrho: Vec<f64>,
    wind: Vec<f64>,
    vacuum: bool,
}
impl Atmosphere {
    pub fn new(x: AtmosphereInput) -> Result<Self, String> {
        let (kind, datum, p, heights, logrho, wind, vacuum) = x;
        if kind > 2
            || datum > 2
            || p.len() != 10
            || !finite(&p)
            || p[0] <= 0.
            || p[1] <= 0.
            || p[2] >= p[3]
            || (datum == 2 && p[1] > p[0])
        {
            return Err("invalid planetary atmosphere parameters/datum".into());
        }
        if kind == 1 && (p[4] <= 0. || p[6] <= 0.) {
            return Err("exponential density/scale height must be positive".into());
        }
        if kind == 2
            && (heights.len() < 2
                || logrho.len() != heights.len()
                || wind.len() != 3 * heights.len()
                || !finite(&heights)
                || !finite(&logrho)
                || !finite(&wind)
                || heights.windows(2).any(|v| v[0] >= v[1])
                || heights[0] != p[2]
                || heights[heights.len() - 1] != p[3])
        {
            return Err("invalid planetary atmosphere table".into());
        }
        Ok(Self {
            kind,
            datum,
            p,
            heights,
            logrho,
            wind,
            vacuum,
        })
    }
    pub fn sample(&self, r: [f64; 3]) -> Result<(f64, f64, [f64; 3], bool), String> {
        let a = self.p[0];
        let b = self.p[1];
        let distance = norm(r);
        if distance <= 0. || !distance.is_finite() {
            return Err("singular atmosphere position".into());
        }
        let h = match self.datum {
            0 => distance - a,
            1 => {
                distance
                    - 1. / ((r[0] * r[0] + r[1] * r[1]) / distance.powi(2) / a.powi(2)
                        + r[2].powi(2) / distance.powi(2) / b.powi(2))
                    .sqrt()
            }
            _ => {
                let xy = r[0].hypot(r[1]);
                let e2 = 1. - (b / a).powi(2);
                if xy < 1e-12 {
                    r[2].abs() - b
                } else {
                    let mut phi = r[2].atan2(xy * (1. - e2));
                    for _ in 0..12 {
                        let n = a / (1. - e2 * phi.sin().powi(2)).sqrt();
                        phi = (r[2] + e2 * n * phi.sin()).atan2(xy);
                    }
                    let n = a / (1. - e2 * phi.sin().powi(2)).sqrt();
                    xy * phi.cos() + r[2] * phi.sin() - n * (1. - e2 * phi.sin().powi(2))
                }
            }
        };
        let inside = h >= self.p[2] - 1e-9 && h <= self.p[3] + 1e-9;
        if !inside {
            if self.vacuum && h > self.p[3] {
                return Ok((h, 0., [0.; 3], false));
            }
            return Err(format!(
                "planetary atmosphere altitude {h} outside [{}, {}]",
                self.p[2], self.p[3]
            ));
        }
        let interpolation_h = h.clamp(self.p[2], self.p[3]);
        let (density, wind) = match self.kind {
            0 => (0., [0.; 3]),
            1 => (
                self.p[4] * (-(h - self.p[5]) / self.p[6]).exp(),
                [self.p[7], self.p[8], self.p[9]],
            ),
            _ => {
                let upper = self
                    .heights
                    .partition_point(|v| *v <= interpolation_h)
                    .clamp(1, self.heights.len() - 1);
                let lower = upper - 1;
                let u = (interpolation_h - self.heights[lower])
                    / (self.heights[upper] - self.heights[lower]);
                (
                    (self.logrho[lower] + u * (self.logrho[upper] - self.logrho[lower])).exp(),
                    std::array::from_fn(|i| {
                        self.wind[3 * lower + i]
                            + u * (self.wind[3 * upper + i] - self.wind[3 * lower + i])
                    }),
                )
            }
        };
        if !density.is_finite() || density < 0. {
            return Err("nonfinite planetary atmosphere density".into());
        }
        Ok((h, density, wind, inside))
    }
}

pub(crate) struct Ephemeris {
    times: Vec<f64>,
    targets: Vec<i64>,
    states: Vec<Vec<f64>>,
}
impl Ephemeris {
    pub(crate) fn new(x: EphemerisInput) -> Result<Self, String> {
        let (times, targets, states) = x;
        if targets.is_empty() && times.is_empty() && states.is_empty() {
            return Ok(Self {
                times,
                targets,
                states,
            });
        }
        if times.len() < 2
            || !finite(&times)
            || times.windows(2).any(|v| v[0] >= v[1])
            || states.len() != targets.len()
            || states
                .iter()
                .any(|v| v.len() != 6 * times.len() || !finite(v))
            || targets
                .iter()
                .enumerate()
                .any(|(i, v)| targets[..i].contains(v))
        {
            return Err("invalid planetary ephemeris table".into());
        }
        Ok(Self {
            times,
            targets,
            states,
        })
    }
    pub(crate) fn position(&self, target: i64, time: f64) -> Result<[f64; 3], String> {
        let state = self.state(target, time)?;
        Ok([state[0], state[1], state[2]])
    }
    pub(crate) fn state(&self, target: i64, time: f64) -> Result<[f64; 6], String> {
        if !time.is_finite() { return Err("invalid ephemeris time".into()); }
        let index = self
            .targets
            .iter()
            .position(|v| *v == target)
            .ok_or("planetary ephemeris missing target")?;
        if time < self.times[0] || time > self.times[self.times.len() - 1] {
            return Err("planetary ephemeris epoch outside coverage".into());
        }
        let upper = self
            .times
            .partition_point(|v| *v <= time)
            .clamp(1, self.times.len() - 1);
        let lower = upper - 1;
        let dt = self.times[upper] - self.times[lower];
        let u = (time - self.times[lower]) / dt;
        let values = &self.states[index];
        let left = values[6 * lower..6 * lower + 6].try_into().unwrap();
        let right = values[6 * upper..6 * upper + 6].try_into().unwrap();
        Ok(crate::conjunction::hermite(left, right, dt, u))
    }
}

// Value plus Cartesian derivatives, with separate cosine/sine channels.
type Solid = [[f64; 2]; 4];
fn multiply_xy(h: Solid, q: [f64; 3], scale: f64) -> Solid {
    let mut out = [[0.; 2]; 4];
    for i in 0..4 {
        out[i] = [
            scale * (q[0] * h[i][0] - q[1] * h[i][1]),
            scale * (q[0] * h[i][1] + q[1] * h[i][0]),
        ];
    }
    out[1][0] += scale * h[0][0];
    out[1][1] += scale * h[0][1];
    out[2][0] -= scale * h[0][1];
    out[2][1] += scale * h[0][0];
    out
}
pub(crate) struct Harmonics {
    n: usize,
    m: usize,
    c: Vec<f64>,
    s: Vec<f64>,
    // Fully normalized coefficients are retained for the high-degree Moon
    // path.  Converting C/S to the historical unnormalized solid-harmonic
    // basis loses the high-order terms to factorial underflow at high degree.
    normalized: bool,
}
impl Harmonics {
    pub(crate) fn new(n: usize, m: usize, c: Vec<f64>, s: Vec<f64>) -> Result<Self, String> {
        // Additional planetary fields retain their established 20x20
        // contract. The body-centered Mars path opts into the larger table
        // through `new_for_center` below.
        Self::new_with_limit(n, m, c, s, 20, false)
    }

    pub(crate) fn new_for_center(
        center: i64,
        n: usize,
        m: usize,
        c: Vec<f64>,
        s: Vec<f64>,
    ) -> Result<Self, String> {
        // Mars's MRO120D solution retains the historical unnormalized
        // degree-120 path.  A custom Moon PDS SHA field may use the bounded
        // degree-1200 path; above degree 120 it is evaluated directly in the
        // fully normalized basis for numerical stability.
        // Other primary bodies retain the 20x20 native envelope.
        let limit = if center == 499 { 120 } else if center == 301 { 1200 } else { 20 };
        let normalized = center == 301 && n > 120;
        Self::new_with_limit(n, m, c, s, limit, normalized)
    }

    fn new_with_limit(
        n: usize,
        m: usize,
        mut c: Vec<f64>,
        mut s: Vec<f64>,
        max_degree: usize,
        normalized: bool,
    ) -> Result<Self, String> {
        if n > max_degree
            || m > n
            || c.len() != (n + 1) * (m + 1)
            || s.len() != c.len()
            || !finite(&c)
            || !finite(&s)
        {
            return Err(format!(
                "planetary harmonics require finite normalized degree/order 0..{max_degree} arrays"
            ));
        }
        if !normalized {
            for degree in 0..=n {
                for order in 0..=degree.min(m) {
                    // The squared normalization can underflow before its
                    // square root is taken for high orders. Preserve the
                    // original operation order through degree 80, then form
                    // the root directly.
                    let multiplier = if order == 0 { 1. } else { 2. };
                    let factor = multiplier * (2 * degree + 1) as f64;
                    let factors = (degree - order + 1)..=(degree + order);
                    let normalization = if degree <= 80 {
                        let mut ratio = 1.;
                        for k in factors {
                            ratio /= k as f64;
                        }
                        (factor * ratio).sqrt()
                    } else {
                        factors.fold(factor.sqrt(), |acc, k| acc / (k as f64).sqrt())
                    };
                    let i = degree * (m + 1) + order;
                    c[i] *= normalization;
                    s[i] *= normalization;
                }
            }
        }
        Ok(Self { n, m, c, s, normalized })
    }
    pub(crate) fn acceleration(&self, r: [f64; 3], rotation: Matrix, mu: f64, radius: f64) -> [f64; 3] {
        if self.n < 2 {
            return [0.; 3];
        }
        if self.normalized {
            return self.acceleration_normalized(r, rotation, mu, radius);
        }
        let q = mv(rotation, r).map(|v| v / radius);
        let q2 = q.iter().map(|v| v * v).sum::<f64>();
        let qnorm = q2.sqrt();
        // The recurrence stores homogeneous solid harmonics.  At large
        // radii, q^n can overflow before the final q^(-n-2) factor restores
        // the small far-field contribution.  Evaluate in the unit direction
        // for that regime, preserving the same derivative identity while
        // keeping all intermediate values bounded.
        // The degree-120 recurrence can overflow from its polynomial factors
        // even at modest exterior radii. Unit-direction scaling preserves the
        // analytic derivative identity and keeps the MRO120D path finite.
        let scaled = self.n > 80 || qnorm > 100.0;
        let recurrence_q = if scaled { q.map(|v| v / qnorm) } else { q };
        let recurrence_q2 = if scaled { 1.0 } else { q2 };
        let mut h = vec![[[0.; 2]; 4]; (self.n + 1) * (self.m + 1)];
        let stride = self.m + 1;
        h[0][0][0] = 1.;
        for n in 1..=self.n {
            if n <= self.m {
                h[n * stride + n] = multiply_xy(
                    h[(n - 1) * stride + n - 1],
                    recurrence_q,
                    (2 * n - 1) as f64,
                );
            }
            let m = n - 1;
            if m <= self.m {
                let prior = h[(n - 1) * stride + m];
                let scale = (2 * m + 1) as f64;
                let mut out = prior;
                for i in 0..4 {
                    for j in 0..2 {
                        out[i][j] *= scale * recurrence_q[2];
                    }
                }
                for j in 0..2 {
                    out[3][j] += scale * prior[0][j];
                }
                h[n * stride + m] = out;
            }
            if n >= 2 {
                for m in 0..=self.m.min(n - 2) {
                    let prev = h[(n - 1) * stride + m];
                    let older = h[(n - 2) * stride + m];
                    let mut out = [[0.; 2]; 4];
                    let b = (2 * n - 1) as f64;
                    let c = (n + m - 1) as f64;
                    let denominator = (n - m) as f64;
                    for i in 0..4 {
                        for j in 0..2 {
                            out[i][j] =
                                (b * recurrence_q[2] * prev[i][j]
                                    - c * recurrence_q2 * older[i][j])
                                    / denominator;
                        }
                    }
                    for axis in 0..3 {
                        for j in 0..2 {
                            out[axis + 1][j] += ((if axis == 2 {
                                b * prev[0][j]
                            } else {
                                0.
                            })
                                - c * 2. * recurrence_q[axis] * older[0][j])
                                / denominator;
                        }
                    }
                    h[n * stride + m] = out;
                }
            }
        }
        let mut gradient = [0.; 3];
        for n in 2..=self.n {
            let radial = if scaled {
                qnorm.powf(-(n as f64 + 2.0))
            } else {
                q2.powf(-(n as f64 + 0.5))
            };
            for m in 0..=self.m.min(n) {
                let i = n * stride + m;
                let value = self.c[i] * h[i][0][0] + self.s[i] * h[i][0][1];
                for axis in 0..3 {
                    let derivative = self.c[i] * h[i][axis + 1][0] + self.s[i] * h[i][axis + 1][1];
                    let radial_derivative = if scaled {
                        derivative - (2 * n + 1) as f64 * recurrence_q[axis] * value
                    } else {
                        derivative - (2 * n + 1) as f64 / q2 * q[axis] * value
                    };
                    gradient[axis] += radial * radial_derivative;
                }
            }
        }
        mtv(rotation, gradient).map(|v| v * mu / radius.powi(2))
    }

    // Evaluate fully normalized coefficients directly.  The legacy body
    // path above uses homogeneous solid harmonics and an explicit
    // normalization conversion; that conversion is well-conditioned through
    // degree 120 but underflows at the high orders present in GRGM900C and
    // GRGM1200A.  This recurrence mirrors the Python normalized HPOP kernel,
    // keeping the Legendre values bounded and avoiding factorial products.
    fn acceleration_normalized(
        &self,
        r_eci: [f64; 3],
        rotation: Matrix,
        mu: f64,
        radius: f64,
    ) -> [f64; 3] {
        let r = mv(rotation, r_eci);
        let [x, y, z] = r;
        let distance_squared = x * x + y * y + z * z;
        if distance_squared <= 0.0 {
            return [0.; 3];
        }
        let distance = distance_squared.sqrt();
        let xy_squared = x * x + y * y;
        let xy = xy_squared.sqrt();
        let (sin_lat, cos_lat) = if xy_squared < 1.0e-8 * distance_squared {
            (z / distance, xy / distance)
        } else {
            let latitude = (z / distance).asin();
            (latitude.sin(), latitude.cos())
        };
        let longitude = if xy == 0.0 { 0.0 } else { y.atan2(x) };
        let mut cos_m = vec![0.0; self.m + 1];
        let mut sin_m = vec![0.0; self.m + 1];
        for order in 0..=self.m {
            cos_m[order] = (order as f64 * longitude).cos();
            sin_m[order] = (order as f64 * longitude).sin();
        }

        // Only the preceding two degree rows are needed.  This keeps each
        // force evaluation at O(n*m) work with O(m) scratch storage.
        let mut p = vec![vec![0.0; self.m + 1]; 3];
        let mut dp = vec![vec![0.0; self.m + 1]; 3];
        p[0][0] = 1.0;
        let mut radial_derivative = 0.0;
        let mut latitude_derivative = 0.0;
        let mut longitude_derivative = 0.0;
        let mut polar_y_derivative = 0.0;
        let stride = self.m + 1;
        for degree in 0..=self.n {
            let row = degree % 3;
            p[row].fill(0.0);
            dp[row].fill(0.0);
            if degree == 0 {
                p[row][0] = 1.0;
            }
            if degree == 1 && self.m >= 1 {
                let sqrt_three = 3.0_f64.sqrt();
                p[row][1] = sqrt_three * cos_lat;
                dp[row][1] = -sqrt_three * sin_lat;
            } else if degree >= 2 && degree <= self.m {
                let scale = ((2 * degree + 1) as f64 / (2 * degree) as f64).sqrt();
                let previous = p[(degree + 2) % 3][degree - 1];
                let previous_derivative = dp[(degree + 2) % 3][degree - 1];
                p[row][degree] = scale * cos_lat * previous;
                dp[row][degree] = scale
                    * (cos_lat * previous_derivative - sin_lat * previous);
            }
            if degree >= 1 && degree - 1 <= self.m {
                let order = degree - 1;
                let scale = (2 * degree + 1) as f64;
                let previous = p[(degree + 2) % 3][order];
                let previous_derivative = dp[(degree + 2) % 3][order];
                p[row][order] = scale.sqrt() * sin_lat * previous;
                dp[row][order] = scale.sqrt()
                    * (cos_lat * previous + sin_lat * previous_derivative);
            }
            if degree >= 2 {
                let prior = (degree + 2) % 3;
                let prior_two = (degree + 1) % 3;
                for order in 0..=self.m.min(degree - 2) {
                    let a = ((2 * degree + 1) as f64
                        / ((degree - order) * (degree + order)) as f64)
                        .sqrt();
                    let b = (2 * degree - 1) as f64;
                    let c = (((degree + order - 1) * (degree - order - 1)) as f64
                        / (2 * degree - 3) as f64)
                        .sqrt();
                    let previous = p[prior][order];
                    let previous_derivative = dp[prior][order];
                    let older_derivative = dp[prior_two][order];
                    p[row][order] = a * (b.sqrt() * sin_lat * previous - c * p[prior_two][order]);
                    dp[row][order] = a
                        * (b.sqrt() * sin_lat * previous_derivative
                            + b.sqrt() * cos_lat * previous
                            - c * older_derivative);
                }
            }
            if degree < 2 {
                continue;
            }
            let radius_power = (radius / distance).powi(degree as i32);
            let radial_scale = (-mu / distance_squared) * radius_power * (degree as f64 + 1.0);
            let angular_scale = (mu / distance) * radius_power;
            let mut radial_sum = 0.0;
            let mut latitude_sum = 0.0;
            let mut longitude_sum = 0.0;
            for order in 0..=self.m.min(degree) {
                let i = degree * stride + order;
                let amplitude = self.c[i] * cos_m[order] + self.s[i] * sin_m[order];
                radial_sum += p[row][order] * amplitude;
                latitude_sum += dp[row][order] * amplitude;
                longitude_sum += order as f64
                    * p[row][order]
                    * (self.s[i] * cos_m[order] - self.c[i] * sin_m[order]);
            }
            radial_derivative += radial_sum * radial_scale;
            latitude_derivative += latitude_sum * angular_scale;
            longitude_derivative += longitude_sum * angular_scale;
            if xy == 0.0 && self.m >= 1 {
                let i = degree * stride + 1;
                polar_y_derivative += dp[row][1] * self.s[i] * angular_scale;
            }
        }
        let a_body = if xy == 0.0 {
            [
                -sin_lat * latitude_derivative / distance,
                -sin_lat * polar_y_derivative / distance,
                sin_lat * radial_derivative,
            ]
        } else {
            let common = radial_derivative / distance
                - z * latitude_derivative / (distance_squared * xy);
            [
                common * x - longitude_derivative * y / xy_squared,
                common * y + longitude_derivative * x / xy_squared,
                radial_derivative * z / distance + xy * latitude_derivative / distance_squared,
            ]
        };
        mtv(rotation, a_body)
    }
}

// SI conductances are prepared once. The radiative boundary coefficient
// changes with local heliocentric flux at every integrator stage.
pub(crate) type ThermalInput = ([f64; 3], f64, f64, f64, f64, f64, f64);
pub(crate) struct ThermalRecoil {
    pole: [f64; 3],
    static_conductance: f64,
    admittance_re: f64,
    admittance_im: f64,
    absorbed_flux_au: f64,
    emissivity: f64,
    area_per_mass: f64,
}
impl ThermalRecoil {
    pub(crate) fn new(input: ThermalInput) -> Result<Self, String> {
        let (pole, static_conductance, admittance_re, admittance_im, absorbed_flux_au, emissivity, area_per_mass) = input;
        if !finite(&pole) || (norm(pole) - 1.).abs() > 1e-10
            || !finite(&[static_conductance, admittance_re, admittance_im, absorbed_flux_au, emissivity, area_per_mass])
            || static_conductance <= 0. || admittance_re <= 0. || admittance_im < 0.
            || absorbed_flux_au < 0. || emissivity <= 0. || emissivity > 1. || area_per_mass <= 0. {
            return Err("invalid spherical Yarkovsky thermal inputs".into());
        }
        Ok(Self { pole, static_conductance, admittance_re, admittance_im, absorbed_flux_au,
                  emissivity, area_per_mass })
    }

    fn acceleration(&self, r: [f64; 3], distance: f64, static_axial: bool) -> [f64; 3] {
        if self.absorbed_flux_au == 0. { return [0.; 3]; }
        let outward = r.map(|v| v / distance);
        let flux = self.absorbed_flux_au * (crate::precision_forces::AU_KM / distance).powi(2);
        let radiation = 4. * (self.emissivity * 5.670374419e-8).powf(0.25) * (flux / 4.).powf(0.75);
        let real = radiation + self.admittance_re;
        let den = real.hypot(self.admittance_im);
        let in_phase = (radiation / den) * (real / den);
        let lag = (radiation / den) * (self.admittance_im / den);
        let axial = if static_axial { radiation / (radiation + self.static_conductance) } else { 0. };
        let s = self.pole;
        let projection: f64 = s.iter().zip(outward).map(|(a,b)| a*b).sum();
        let scale = (4./9.) * flux * self.area_per_mass / 299792458. / 1000.;
        std::array::from_fn(|i| {
            let (j,k) = ((i+1)%3,(i+2)%3);
            scale * (in_phase*outward[i] + (axial-in_phase)*projection*s[i]
                     + lag*(s[j]*outward[k]-s[k]*outward[j]))
        })
    }
}

pub(crate) type SeasonalInput = ([f64; 3], f64, f64, f64, f64, f64);

pub(crate) struct SeasonalRecoil {
    pole: [f64; 3],
    static_conductance: f64,
    diffusion_s: f64,
    absorbed_flux_au: f64,
    emissivity: f64,
    area_per_mass: f64,
}

// Complex logarithmic derivative q i1'(q)/i1(q) for q=(1+i)x.
// Use q²/(q coth(q)-1)-2 and a power series at small x.
fn seasonal_dipole(x: f64) -> (f64, f64) {
    let y = 2. * x * x;
    if x < 0.05 {
        return (1. + y*y/175., y/5. - 2.*y*y*y/7875.);
    }
    let (a, b) = if x > 30. {
        (x - 1., x)
    } else {
        let u = 2. * x;
        let denominator = u.cosh() - u.cos();
        (x * (u.sinh() + u.sin()) / denominator - 1.,
         x * (u.sinh() - u.sin()) / denominator)
    };
    let mag = a.hypot(b);
    ((y/mag)*(b/mag) - 2., (y/mag)*(a/mag))
}

impl SeasonalRecoil {
    pub(crate) fn new(input: SeasonalInput) -> Result<Self, String> {
        let (pole, static_conductance, diffusion_s, absorbed_flux_au, emissivity, area_per_mass) = input;
        if !finite(&pole) || (norm(pole)-1.).abs() > 1e-10
            || !finite(&[static_conductance, diffusion_s, absorbed_flux_au, emissivity, area_per_mass])
            || static_conductance <= 0. || diffusion_s <= 0. || absorbed_flux_au < 0.
            || emissivity <= 0. || emissivity > 1. || area_per_mass <= 0. {
            return Err("invalid seasonal Yarkovsky thermal inputs".into());
        }
        Ok(Self { pole, static_conductance, diffusion_s, absorbed_flux_au, emissivity, area_per_mass })
    }

    fn acceleration(&self, r: [f64; 3], v: [f64; 3], distance: f64, mu: f64) -> Result<[f64; 3], String> {
        let outward = r.map(|ri| ri / distance);
        let radial_speed: f64 = outward.iter().zip(v).map(|(ri,vi)| ri*vi).sum();
        let transverse = std::array::from_fn(|i| v[i] - radial_speed*outward[i]);
        let speed = norm(transverse);
        if speed <= f64::EPSILON * norm(v) || norm(v).powi(2) >= 2.*mu/distance {
            return Err("seasonal Yarkovsky requires a bound orbit with a transverse direction".into());
        }
        if self.absorbed_flux_au == 0. { return Ok([0.; 3]); }
        let n = (mu/distance).sqrt() / distance;
        let (real, imag) = seasonal_dipole((0.5*self.diffusion_s*n).sqrt());
        let flux = self.absorbed_flux_au * (crate::precision_forces::AU_KM / distance).powi(2);
        let boundary = 4. * (self.emissivity * 5.670374419e-8).powf(0.25) * (flux / 4.).powf(0.75);
        let real = boundary + self.static_conductance*real;
        let imag = self.static_conductance*imag;
        let magnitude = real.hypot(imag);
        let sun_projection: f64 = self.pole.iter().zip(outward).map(|(s,r)| s*r).sum();
        let quadrature: f64 = self.pole.iter().zip(transverse).map(|(s,t)| s*(t/speed)).sum();
        // The delayed axial harmonic is H_re f + H_im f'/n, with H_im negative.
        let response = (boundary/magnitude) * ((real/magnitude)*sun_projection - (imag/magnitude)*quadrature);
        let scale = (4./9.) * flux * self.area_per_mass / 299792458. / 1000.;
        Ok(self.pole.map(|s| scale*response*s))
    }
}

pub struct Stage {
    pub acceleration: [f64; 3],
    pub diagnostics: [f64; 4],
    pub components: Vec<[f64; 3]>,
}
// Half-open J2000 burn interval, vector in newtons or m/s², Isp zero for
// prescribed acceleration. Mass has an exact solution on each constant-thrust arc.
pub(crate) type Burn = (f64, f64, [f64; 3], f64);
// Combine adjacent arcs of the same mass flow for accounting only. Keep
// individual force directions and half-open integration boundaries intact.
fn propellant_used(burns: &[Burn], t: f64) -> f64 {
    let mut used = 0.0;
    let mut correction = 0.0;
    let mut index = 0;
    while index < burns.len() && burns[index].0 < t {
        let (start, mut stop, vector, isp) = burns[index];
        index += 1;
        if isp == 0.0 {
            continue;
        }
        let rate = norm(vector) / (9.80665 * isp);
        while index < burns.len() && stop < t {
            let (next, end, force, impulse) = burns[index];
            if next != stop || impulse == 0.0 || norm(force) / (9.80665 * impulse) != rate {
                break;
            }
            stop = end;
            index += 1;
        }
        // Sum propellant, not repeated deductions from the much larger
        // wet mass. Compensate rounding for schedules with unequal flows.
        let amount = (stop.min(t) - start) * rate;
        let sum = used + amount;
        correction += if used >= amount { (used - sum) + amount } else { (amount - sum) + used };
        used = sum;
    }
    used + correction
}

pub struct Plan {
    burns: Vec<Burn>,
    s: [f64; 12],
    pub(crate) schwarzschild: bool,
    pub(crate) thermal: Option<ThermalRecoil>,
    pub(crate) seasonal: Option<SeasonalRecoil>,
    gravity: Rotation,
    air: Rotation,
    atmosphere: Atmosphere,
    harmonics: Harmonics,
    ephemeris: Ephemeris,
    targets: Vec<i64>,
    gms: Vec<f64>,
    center: i64,
}
impl Plan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        center: i64,
        scalars: Vec<f64>,
        dims: (usize, usize),
        coefficients: (Vec<f64>, Vec<f64>),
        gravity: RotationInput,
        air: RotationInput,
        atmosphere: AtmosphereInput,
        ephemeris: EphemerisInput,
        bodies: (Vec<i64>, Vec<f64>),
    ) -> Result<Self, String> {
        if scalars.len() != 12 || !finite(&scalars) {
            return Err("planetary plan requires 12 finite scalars".into());
        }
        let s: [f64; 12] = scalars.try_into().unwrap();
        // mu, harmonic radius, mass, CdA, CrA, shadow radius, initial TT seconds,
        // duration, is_sun, drag_enabled, srp_enabled, cylindrical_shadow.
        if s[0] <= 0.
            || s[1] <= 0.
            || s[2] <= 0.
            || s[3] < 0.
            || s[4] < 0.
            || s[5] <= 0.
            || s[7] < 0.
            || s[8..].iter().any(|v| *v != 0. && *v != 1.)
            || (center == 10) != (s[8] == 1.)
            || (s[8] == 1. && (s[9] == 1. || s[11] == 1. || dims.0 != 0))
        {
            return Err("invalid planetary force-plan scalars".into());
        }
        let (targets, gms) = bodies;
        if targets.len() != gms.len()
            || !finite(&gms)
            || gms.iter().any(|v| *v <= 0.)
            || targets
                .iter()
                .enumerate()
                .any(|(i, v)| *v == center || targets[..i].contains(v))
        {
            return Err("invalid external planetary perturbers".into());
        }
        let result = Self {
            s,
            burns: Vec::new(),
            schwarzschild: false,
            thermal: None,
            seasonal: None,
            center,
            targets,
            gms,
            gravity: Rotation::new(gravity)?,
            air: Rotation::new(air)?,
            atmosphere: Atmosphere::new(atmosphere)?,
            harmonics: Harmonics::new_for_center(
                center,
                dims.0,
                dims.1,
                coefficients.0,
                coefficients.1,
            )?,
            ephemeris: Ephemeris::new(ephemeris)?,
        };
        if result.s[9] == 1. && result.atmosphere.kind == 0 {
            return Err("planetary drag requires atmosphere".into());
        }
        for elapsed in [0., s[7]] {
            result.gravity.evaluate(s[6] + elapsed)?;
            result.air.evaluate(s[6] + elapsed)?;
            let time = tdb(s[6] + elapsed).0;
            for target in &result.targets {
                result.ephemeris.position(*target, time)?;
            }
            if s[10] == 1. && center != 10 {
                result.ephemeris.position(10, time)?;
            }
        }
        Ok(result)
    }
    pub(crate) fn configure_burns(&mut self, burns: Vec<Burn>, dry_mass: f64) -> Result<(), String> {
        if !dry_mass.is_finite() || dry_mass <= 0. || dry_mass > self.s[2] {
            return Err("invalid planetary dry mass".into());
        }
        let mut end = 0.;
        for &(start, stop, vector, isp) in &burns {
            if !finite(&[start, stop, isp]) || !finite(&vector) || start < end || stop <= start
                || stop > self.s[7] || isp < 0. || !norm(vector).is_finite() {
                return Err("invalid planetary burn interval or magnitude".into());
            }
            end = stop;
        }
        let used = propellant_used(&burns, end);
        // Compare the rounded f64 mass returned by mass_at, with no added
        // tolerance. Reconstructing an available mass by subtraction can
        // reject exact final-mass equality (e.g. 100.0 - 0.1 == 99.9).
        // A zero propellant budget never permits a positive consumption.
        if !used.is_finite() || self.s[2] - used < dry_mass || (dry_mass == self.s[2] && used > 0.0) {
            return Err("planetary burns exceed available propellant".into());
        }
        self.burns = burns;
        Ok(())
    }
    pub(crate) fn mass_at(&self, t: f64) -> f64 {
        self.s[2] - propellant_used(&self.burns, t)
    }
    pub(crate) fn center_state(&self, target: i64, t: f64) -> Result<[f64; 6], String> {
        if !t.is_finite() || t < 0. || t > self.s[7] { return Err("epoch outside plan".into()); }
        if target == self.center { return Ok([0.; 6]); }
        self.ephemeris.state(target, tdb(self.s[6] + t).0)
    }
    pub fn stage(&self, t: f64, x: [f64; 6]) -> Result<Stage, String> {
        self.stage_on_arc(t, x, self.burns.iter().find(|b| b.0 <= t && t < b.1))
    }
    fn stage_on_arc(&self, t: f64, x: [f64; 6], burn: Option<&Burn>) -> Result<Stage, String> {
        if !t.is_finite() || t < 0. || t > self.s[7] + 1e-8 || !finite(&x) {
            return Err("planetary stage outside prepared time/state domain".into());
        }
        let r = [x[0], x[1], x[2]];
        let v = [x[3], x[4], x[5]];
        let distance = norm(r);
        if distance <= 0. {
            return Err("singular planetary radius".into());
        }
        if !distance.is_finite() {
            return Err("nonfinite planetary radius".into());
        }
        if self.harmonics.n > 0 && distance <= self.s[1] {
            return Err(GRAVITY_DOMAIN_ERROR.into());
        }
        let (g, _) = self.gravity.evaluate(self.s[6] + t)?;
        let (a, ad) = self.air.evaluate(self.s[6] + t)?;
        let (height, rho, wind, inside) = self.atmosphere.sample(mv(a, r))?;
        let av = mv(a, v);
        let adr = mv(ad, r);
        let relative = mtv(a, std::array::from_fn(|i| av[i] + adr[i] - wind[i] / 1000.));
        let speed = norm(relative) * 1000.;
        let mut components = vec![
            r.map(|v| -self.s[0] * v / distance.powi(3)),
            self.harmonics.acceleration(r, g, self.s[0], self.s[1]),
            [0.; 3],
            [0.; 3],
        ];
        let mass = self.mass_at(t);
        if self.s[9] == 1. {
            components[2] = relative.map(|v| -0.5 * rho * self.s[3] / mass * speed * v);
        }
        let time = tdb(self.s[6] + t).0;
        if self.s[10] == 1. {
            let sun = if self.center == 10 {
                [0.; 3]
            } else {
                self.ephemeris.position(10, time)?
            };
            let delta = std::array::from_fn(|i| r[i] - sun[i]);
            let d = norm(delta);
            if d <= 0. {
                return Err("singular spacecraft-Sun distance".into());
            }
            let mut shadow = 1.;
            if self.s[11] == 1. {
                let sun_distance = norm(sun);
                if sun_distance <= 0. {
                    return Err("singular shadow geometry".into());
                }
                let u = sun.map(|v| v / sun_distance);
                let projection = (0..3).map(|i| r[i] * u[i]).sum::<f64>();
                let transverse = std::array::from_fn(|i| r[i] - projection * u[i]);
                if projection < 0. && norm(transverse) < self.s[5] {
                    shadow = 0.;
                }
            }
            components[3] = delta.map(|v| {
                shadow * (1361. / 299792458.) * (149597870.7 / d).powi(2) * self.s[4] / mass
                    * v
                    / d
                    / 1000.
            });
        }
        for (target, mu) in self.targets.iter().zip(&self.gms) {
            let pos = self.ephemeris.position(*target, time)?;
            let delta = std::array::from_fn(|i| pos[i] - r[i]);
            let d = norm(delta);
            let origin = norm(pos);
            if d <= 0. || origin <= 0. {
                return Err("singular planetary third-body geometry".into());
            }
            components.push(std::array::from_fn(|i| {
                mu * (delta[i] / d.powi(3) - pos[i] / origin.powi(3))
            }));
        }
        if self.schwarzschild {
            components.push(crate::precision_forces::schwarzschild_acceleration(x, self.s[0])?);
        }
        if let Some(thermal) = &self.thermal {
            components.push(thermal.acceleration(r, distance, self.seasonal.is_none()));
        }
        if let Some(seasonal) = &self.seasonal {
            components.push(seasonal.acceleration(r, v, distance, self.s[0])?);
        }
        if !self.burns.is_empty() {
            components.push(burn.map_or([0.;3], |b| {
                let scale = if b.3 > 0. { 0.001 / mass } else { 0.001 };
                b.2.map(|a| a * scale)
            }));
        }
        let acceleration = std::array::from_fn(|i| components.iter().map(|v| v[i]).sum());
        if !finite(&acceleration) {
            return Err("nonfinite planetary acceleration".into());
        }
        Ok(Stage {
            acceleration,
            diagnostics: [height, rho, speed, if inside { 1. } else { 0. }],
            components,
        })
    }
    pub fn propagate(
        &self,
        x: [f64; 6],
        t: f64,
        dt: f64,
        method: &str,
        atol: f64,
        rtol: f64,
    ) -> Result<([f64; 6], StepInfo), String> {
        if !t.is_finite()
            || !dt.is_finite()
            || dt < 0.
            || t < 0.
            || t + dt > self.s[7] + 1e-8
            || !finite(&x)
            || !atol.is_finite()
            || !rtol.is_finite()
            || atol < 0.
            || rtol < 0.
        {
            return Err("invalid planetary integration inputs".into());
        }
        if self.burns.iter().any(|b| [b.0,b.1].iter().any(|v| *v > t && *v < t + dt - 8.*f64::EPSILON*(t+dt).abs())) {
            return Err("planetary propagation interval crosses a burn boundary".into());
        }
        let middle = t + dt/2.;
        let burn = self.burns.iter().find(|b| b.0 <= middle && middle < b.1);
        let derivative = |time: f64, state: [f64; 6]| -> Result<[f64; 6], String> {
            let a = self.stage_on_arc(time, state, burn)?.acceleration;
            Ok([state[3], state[4], state[5], a[0], a[1], a[2]])
        };
        match method {
            "rkf78" => adaptive::integrate_rkf78(x, t, dt, atol, rtol, None, derivative),
            "dopri5" | "adaptive" => {
                adaptive::integrate_dopri5(x, t, dt, atol, rtol, None, derivative)
            }
            "rk4" => {
                let k1 = derivative(t, x)?;
                let k2 = derivative(t + dt / 2., crate::stage(x, k1, dt / 2.))?;
                let k3 = derivative(t + dt / 2., crate::stage(x, k2, dt / 2.))?;
                let k4 = derivative(t + dt, crate::stage(x, k3, dt))?;
                let next = std::array::from_fn(|i| {
                    x[i] + dt / 6. * (k1[i] + 2. * k2[i] + 2. * k3[i] + k4[i])
                });
                if !finite(&next) {
                    return Err("nonfinite planetary integrated state".into());
                }
                Ok((next, StepInfo::default()))
            }
            _ => Err("unsupported planetary integrator".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn identity() -> RotationInput {
        (vec![2], vec![0., 0., 0.], vec![], vec![-1e12, 1e12], false)
    }
    fn atmosphere(kind: u8) -> AtmosphereInput {
        (
            kind,
            0,
            vec![3396., 3396., 0., 2000., 1e-8, 600., 20., 0., 0., 0.],
            vec![],
            vec![],
            vec![],
            false,
        )
    }
    fn plan(drag: bool) -> Plan {
        Plan::new(
            499,
            vec![
                42828.,
                3396.,
                100.,
                2.2,
                0.,
                3396.,
                0.,
                600.,
                0.,
                f64::from(drag),
                0.,
                0.,
            ],
            (0, 0),
            (vec![1.], vec![0.]),
            identity(),
            identity(),
            atmosphere(if drag { 1 } else { 0 }),
            (vec![], vec![], vec![]),
            (vec![], vec![]),
        )
        .unwrap()
    }
    #[test]
    fn drag_has_kilometre_units_and_opposes_flow() {
        let stage = plan(true).stage(0., [3996., 0., 0., 0., 3., 0.]).unwrap();
        assert!((stage.components[2][1] + 0.5 * 1e-8 * 2.2 / 100. * 3000. * 3.).abs() < 1e-20);
        assert_eq!(stage.diagnostics[2], 3000.);
    }
    #[test]
    fn partitioning_a_burn_preserves_dry_mass_and_direction_changes() {
        let mut p = plan(false);
        let mut burns: Vec<Burn> = (0..5).map(|i| {
            let t = 2.0 * f64::from(i);
            (t, t + 2.0, [196.133, 0.0, 0.0], 200.0)
        }).collect();
        burns[1].2 = [0.0, 196.133, 0.0];
        p.configure_burns(burns.clone(), 99.0).unwrap();
        assert_eq!(p.mass_at(5.0), 99.5);
        assert_eq!(p.mass_at(10.0), 99.0);
        let state = [3996., 0., 0., 0., 3., 0.];
        assert!(p.stage(2.0, state).unwrap().components.last().unwrap()[1] > 0.0);
        burns[4].1 += 1e-8;
        assert!(p.configure_burns(burns, 99.0).is_err());
    }

    #[test]
    fn rounded_dry_mass_equality_cannot_authorize_a_burn_without_fuel() {
        let mut p = plan(false);
        let burns = vec![(0.0, 1.0, [196.133, 0.0, 0.0], 200.0)];
        let dry = 99.9_f64;
        p.configure_burns(burns.clone(), dry).unwrap();
        assert_eq!(p.mass_at(1.0), dry);
        for ulps in [1, 2] {
            let above = f64::from_bits(dry.to_bits() + ulps);
            assert!(p.configure_burns(burns.clone(), above).is_err());
        }
        // The mass change is too small to affect the rounded wet mass.
        let tiny = vec![(0.0, 1.0, [1e-12, 0.0, 0.0], 200.0)];
        assert!(p.configure_burns(tiny, 100.0).is_err());
    }

    #[test]
    fn burn_boundary_uses_the_command_from_inside_each_interval() {
        let mut p = plan(false);
        let initial = [3996., 0., 0., 0., 3., 0.];
        let off = p.propagate(initial, 0., 1., "rk4", 1e-12, 1e-12).unwrap().0;
        p.configure_burns(vec![(1., 2., [2., 0., 0.], 100.)], 95.).unwrap();
        assert_eq!(off, p.propagate(initial, 0., 1., "rk4", 1e-12, 1e-12).unwrap().0);
        assert!(p.propagate(initial, 0., 3., "rk4", 1e-12, 1e-12).is_err());
        assert_eq!(p.mass_at(0.), 100.);
        assert_eq!(p.mass_at(1.5), 100. - 1. / 980.665);
        assert_eq!(*p.stage(2., off).unwrap().components.last().unwrap(), [0.; 3]);
    }

    #[test]
    fn table_bounds_and_log_interpolation() {
        let air = Atmosphere::new((
            2,
            0,
            vec![3396., 3396., 100., 200., 0., 0., 1., 0., 0., 0.],
            vec![100., 200.],
            vec![1e-8_f64.ln(), 1e-10_f64.ln()],
            vec![0.; 6],
            false,
        ))
        .unwrap();
        assert!((air.sample([3546., 0., 0.]).unwrap().1 - 1e-9).abs() < 1e-23);
        assert!(air.sample([3600., 0., 0.]).is_err());
    }
    #[test]
    fn polar_tesseral_gradient_is_finite_and_nonzero() {
        let mut c = vec![0.; 9];
        let mut s = vec![0.; 9];
        c[7] = 1e-5;
        s[7] = -2e-5;
        let h = Harmonics::new(2, 2, c, s).unwrap();
        let a = h.acceleration(
            [0., 0., 4000.],
            [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            42828.,
            3397.,
        );
        assert!(finite(&a));
        assert!(a[0].abs() > 1e-8);
        assert!(a[1].abs() > 1e-8);
    }

    #[test]
    fn degree_eighty_harmonic_gradient_is_finite() {
        let n = 80;
        let stride = n + 1;
        let mut c = vec![0.; stride * stride];
        let mut s = vec![0.; stride * stride];
        c[n * stride + n] = 2.5e-8;
        s[n * stride + n] = -1.7e-8;
        let h = Harmonics::new_for_center(499, n, n, c, s).unwrap();
        for r in [
            [4000., 100., 200.],
            [0., 0., 4000.],
            [-4000., 1., 500.],
            [1.0e8, 1.0e4, 2.0e4],
        ] {
            let a = h.acceleration(
                r,
                [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                42828.,
                3397.,
            );
            assert!(finite(&a));
        }
        let too_large = vec![0.; 122 * 122];
        assert!(Harmonics::new_for_center(499, 121, 121, too_large.clone(), too_large).is_err());
        let degree_eighty = vec![0.; stride * stride];
        assert!(Harmonics::new(n, n, degree_eighty.clone(), degree_eighty.clone()).is_err());
        assert!(Harmonics::new_for_center(301, n, n, degree_eighty.clone(), degree_eighty).is_ok());
        let too_large_moon = vec![0.; 1202 * 1202];
        assert!(Harmonics::new_for_center(301, 1201, 1201, too_large_moon.clone(), too_large_moon).is_err());
    }

    #[test]
    fn degree_120_sectorial_term_matches_equatorial_radial_derivative() {
        let n = 120;
        let size = (n + 1) * (n + 1);
        let mut c = vec![0.; size];
        c[size - 1] = 1e-8;
        let h = Harmonics::new_for_center(499, n, n, c, vec![0.; size]).unwrap();
        let identity = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        // At longitude and latitude zero P_nn^2 is twice (2n+1)
        // times the product of odd/even integers through 2n.
        let p2 = (1..=n).fold(2. * (2 * n + 1) as f64, |v, i| {
            v * (2 * i - 1) as f64 / (2 * i) as f64
        });
        let expected = -(n as f64 + 1.) * p2.sqrt() * 1e-8;
        let a = h.acceleration([1., 0., 0.], identity, 1., 1.);
        assert!((a[0] / expected - 1.).abs() < 2e-13);
        assert_eq!([a[1], a[2]], [0., 0.]);
        for r in [5., 50., 100., 1e8] {
            assert!(finite(&h.acceleration([r, 0., 0.], identity, 1., 1.)));
        }
    }

    #[test]
    fn moon_degree_120_420_and_1200_sectorial_terms_are_finite() {
        let identity = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        for n in [120, 420, 1200] {
            let size = (n + 1) * (n + 1);
            let mut c = vec![0.; size];
            c[size - 1] = 1e-8;
            let h = Harmonics::new_for_center(301, n, n, c, vec![0.; size]).unwrap();
            for r in [[1., 0., 0.], [5., 0., 0.], [50., 0., 0.], [1e8, 0., 0.]] {
                assert!(finite(&h.acceleration(r, identity, 1., 1.)));
            }
        }
    }

    #[test]
    fn moon_degree_1200_sectorial_term_is_stable_and_matches_radial_derivative() {
        let n = 1200;
        let size = (n + 1) * (n + 1);
        let mut c = vec![0.; size];
        c[size - 1] = 1e-8;
        let h = Harmonics::new_for_center(301, n, n, c, vec![0.; size]).unwrap();
        let identity = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        // Fully normalized P_nn at the equator.  Keeping this expression in
        // the test makes the high-degree result independent of the legacy
        // unnormalized solid-harmonic conversion.
        let pnn = (2. * (2 * n + 1) as f64 * (1..=n).fold(1.0, |v, i| {
            v * (2 * i - 1) as f64 / (2 * i) as f64
        }))
        .sqrt();
        let expected = -(n as f64 + 1.) * pnn * 1e-8;
        let a = h.acceleration([1., 0., 0.], identity, 1., 1.);
        assert!((a[0] / expected - 1.).abs() < 2e-12);
        assert_eq!([a[1], a[2]], [0., 0.]);
        for r in [
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 0., 1.],
            [5., 0., 0.],
            [50., 0., 0.],
            [1e8, 1e4, 2e4],
        ] {
            let a = h.acceleration(r, identity, 1., 1.);
            assert!(finite(&a));
        }
    }

    #[test]
    fn moon_normalized_degree_121_zero_padding_is_continuous_at_120() {
        // The legacy degree-120 evaluator converts normalized coefficients to
        // its solid-harmonic basis.  The degree-121 Moon evaluator retains
        // those same normalized coefficients and uses the stable recurrence.
        // With an explicitly zero degree-121 row, both paths must agree,
        // including the m=1 transverse gradient at exact poles.
        let n120 = 120;
        let n121 = 121;
        let stride120 = n120 + 1;
        let stride121 = n121 + 1;
        let mut c120 = vec![0.; stride120 * stride120];
        let mut s120 = vec![0.; stride120 * stride120];
        for degree in 2..=n120 {
            c120[degree * stride120] = 2.0e-9 / (degree as f64 + 1.0);
            c120[degree * stride120 + 1] = -3.0e-9 / (degree as f64 + 2.0);
            s120[degree * stride120 + 1] = 4.0e-9 / (degree as f64 + 3.0);
            c120[degree * stride120 + degree] = 1.0e-10 / (degree as f64 + 1.0);
        }
        let mut c121 = vec![0.; stride121 * stride121];
        let mut s121 = vec![0.; stride121 * stride121];
        for degree in 0..=n120 {
            for order in 0..=degree {
                c121[degree * stride121 + order] = c120[degree * stride120 + order];
                s121[degree * stride121 + order] = s120[degree * stride120 + order];
            }
        }
        let old = Harmonics::new_for_center(301, n120, n120, c120, s120).unwrap();
        let stable = Harmonics::new_for_center(301, n121, n121, c121, s121).unwrap();
        let identity = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        for r in [
            [1800., 100., 50.],
            [0., 0., 1800.],
            [0., 0., -1800.],
        ] {
            let a_old = old.acceleration(r, identity, 4902.8, 1738.);
            let a_stable = stable.acceleration(r, identity, 4902.8, 1738.);
            for axis in 0..3 {
                let scale = a_old[axis].abs().max(a_stable[axis].abs()).max(1e-30);
                assert!((a_old[axis] - a_stable[axis]).abs() / scale < 2e-10);
            }
        }
    }

    #[test]
    fn no_forces_are_silently_dropped() {
        assert!(plan(false)
            .propagate([4000., 0., 0., 0., 3., 0.], 0., 601., "rk4", 1e-10, 1e-10)
            .is_err());
        assert!(plan(false)
            .propagate([4000., 0., 0., 0., 3., 0.], 0., 10., "bogus", 1e-10, 1e-10)
            .is_err());
    }

    #[test]
    fn stage_rejects_overflowed_cartesian_radius_before_force_evaluation() {
        let error = match plan(false).stage(0., [f64::MAX, 0., 0., 0., 3., 0.]) {
            Ok(_) => panic!("overflowed radius was accepted"),
            Err(error) => error,
        };
        assert_eq!(error, "nonfinite planetary radius");
    }
    #[test]
    fn hermite_reproduces_cubic_position_and_velocity() {
        let e = Ephemeris::new((
            vec![0., 2.],
            vec![10],
            vec![vec![0., 0., 0., 0., 0., 0., 8., 0., 0., 12., 0., 0.]],
        ))
        .unwrap();
        assert_eq!(e.position(10, 1.).unwrap(), [1., 0., 0.]);
        assert_eq!(e.state(10, 1.).unwrap(), [1., 0., 0., 3., 0., 0.]);
        assert!(e.position(10, 3.).is_err());
    }
}
