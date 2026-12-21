//! Normalized spherical-harmonic perturbation kernel, matching OEL's degree-major recurrence.

pub const MAX_DEGREE: usize = 70;

#[derive(Clone, Debug)]
pub struct HarmonicTerms {
    pub n_max: usize,
    pub m_max: usize,
    pub c_nm: Vec<f64>,
    pub s_nm: Vec<f64>,
    pub diag: Vec<f64>,
    pub subdiag: Vec<f64>,
    pub recur_a: Vec<f64>,
    pub recur_b: Vec<f64>,
    pub recur_c: Vec<f64>,
}

impl HarmonicTerms {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.n_max > MAX_DEGREE || self.m_max > self.n_max {
            return Err("harmonic degree/order outside the supported 0..70 range");
        }
        let matrix_len = (self.n_max + 1) * (self.m_max + 1);
        if self.c_nm.len() != matrix_len
            || self.s_nm.len() != matrix_len
            || self.recur_a.len() != matrix_len
            || self.recur_b.len() != matrix_len
            || self.recur_c.len() != matrix_len
            || self.diag.len() != self.n_max + 1
            || self.subdiag.len() != self.n_max + 1
        {
            return Err("harmonic coefficient/recurrent table shape mismatch");
        }
        if ![
            &self.c_nm,
            &self.s_nm,
            &self.diag,
            &self.subdiag,
            &self.recur_a,
            &self.recur_b,
            &self.recur_c,
        ]
        .iter()
        .all(|values| values.iter().all(|value| value.is_finite()))
        {
            return Err("harmonic tables must contain only finite values");
        }
        Ok(())
    }

    /// Normalized fields typically repeat one B factor for all recurring
    /// orders of a degree. Check the active triangle once, after validation.
    pub(crate) fn uniform_b(&self) -> bool {
        let width = self.m_max + 1;
        (2..=self.n_max).all(|n| {
            let start = n * width;
            self.recur_b[start..start + (n - 1).min(width)]
                .iter()
                .all(|b| b.to_bits() == self.recur_b[start].to_bits())
        })
    }

    pub fn acceleration_eci(
        &self,
        position_eci_km: [f64; 3],
        rotation: [f64; 9],
        mu_km3_s2: f64,
        reference_radius_km: f64,
    ) -> [f64; 3] {
        self.evaluate::<false>(position_eci_km, rotation, mu_km3_s2, reference_radius_km)
    }

    pub(crate) fn evaluate<const UNIFORM_B: bool>(
        &self,
        position_eci_km: [f64; 3],
        rotation: [f64; 9],
        mu_km3_s2: f64,
        reference_radius_km: f64,
    ) -> [f64; 3] {
        let r = mat_vec(rotation, position_eci_km);
        let [x, y, z] = r;
        let distance_squared = x * x + y * y + z * z;
        if distance_squared <= 0.0 {
            return [0.0; 3];
        }
        let distance = distance_squared.sqrt();
        let xy_squared = x * x + y * y;
        let xy = xy_squared.sqrt();
        // Near the poles asin loses the transverse component, even
        // though the angular derivative is divided by it below.
        let (sin_lat, cos_lat) = if xy_squared < 1.0e-8 * distance_squared {
            (z / distance, xy / distance)
        } else {
            let latitude_gc = (z / distance).asin();
            (latitude_gc.sin(), latitude_gc.cos())
        };
        // The degree-major recurrence needs only the preceding two rows. The
        // row for degree n-2 is overwritten in increasing order as each value
        // is consumed, so a third row is unnecessary. Arithmetic and
        // degree/order accumulation remain identical to the three-row path.
        let mut p = [[0.0; MAX_DEGREE + 1]; 2];
        let mut dp = [[0.0; MAX_DEGREE + 1]; 2];
        p[0][0] = 1.0;
        let longitude = if xy == 0.0 { 0.0 } else { y.atan2(x) };
        let mut cos_ml = [0.0; MAX_DEGREE + 1];
        let mut sin_ml = [0.0; MAX_DEGREE + 1];
        for order in 0..=self.m_max {
            cos_ml[order] = ((order as f64) * longitude).cos();
            sin_ml[order] = ((order as f64) * longitude).sin();
        }
        let mut radial_derivative = 0.0;
        let mut latitude_derivative = 0.0;
        let mut longitude_derivative = 0.0;
        let mut polar_y_derivative = 0.0;
        for degree in 0..=self.n_max {
            let row = degree % 2;
            let prior = (degree + 1) % 2;
            let prior_two = row;
            let row_start = degree * (self.m_max + 1);
            if degree == 1 && self.m_max >= 1 {
                let sqrt_three = 3.0_f64.sqrt();
                p[row][1] = sqrt_three * cos_lat;
                dp[row][1] = -sqrt_three * sin_lat;
            } else if degree >= 2 && degree <= self.m_max {
                let scale = self.diag[degree];
                let previous = p[prior][degree - 1];
                p[row][degree] = scale * cos_lat * previous;
                dp[row][degree] = scale * (cos_lat * dp[prior][degree - 1] - sin_lat * previous);
            }
            if degree >= 1 && degree - 1 <= self.m_max {
                let order = degree - 1;
                let scale = self.subdiag[degree];
                p[row][order] = scale * sin_lat * p[prior][order];
                dp[row][order] = scale * (cos_lat * p[prior][order] + sin_lat * dp[prior][order]);
            }
            if degree >= 2 {
                let recurrence_limit = self.m_max.min(degree - 2);
                let recurrence_end = row_start + recurrence_limit + 1;
                let a_row = &self.recur_a[row_start..recurrence_end];
                let b_row = &self.recur_b[row_start..recurrence_end];
                let c_row = &self.recur_c[row_start..recurrence_end];
                for order in 0..a_row.len() {
                    let a = a_row[order];
                    let b = if UNIFORM_B { b_row[0] } else { b_row[order] };
                    let c = c_row[order];
                    let b_value = b * sin_lat * p[prior][order];
                    let c_value = c * p[prior_two][order];
                    p[row][order] = a * (b_value - c_value);
                    let db_value = b * sin_lat * dp[prior][order];
                    let dc_value = b * cos_lat * p[prior][order];
                    let dd_value = c * dp[prior_two][order];
                    dp[row][order] = a * (db_value + dc_value - dd_value);
                }
            }
            let radius_power = (reference_radius_km / distance).powi(degree as i32);
            let radial_scale =
                (-mu_km3_s2 / distance_squared) * radius_power * (degree as f64 + 1.0);
            let angular_scale = (mu_km3_s2 / distance) * radius_power;
            let mut radial_sum = 0.0;
            let mut latitude_sum = 0.0;
            let mut longitude_sum = 0.0;
            let harmonic_limit = self.m_max.min(degree);
            let harmonic_end = row_start + harmonic_limit + 1;
            let c_row = &self.c_nm[row_start..harmonic_end];
            let s_row = &self.s_nm[row_start..harmonic_end];
            for order in 0..=harmonic_limit {
                let c_nm = c_row[order];
                let s_nm = s_row[order];
                let p_value = p[row][order];
                let dp_value = dp[row][order];
                let amplitude = c_nm * cos_ml[order] + s_nm * sin_ml[order];
                radial_sum += p_value * amplitude;
                latitude_sum += dp_value * amplitude;
                longitude_sum +=
                    (order as f64) * p_value * (s_nm * cos_ml[order] - c_nm * sin_ml[order]);
            }
            radial_derivative += radial_sum * radial_scale;
            latitude_derivative += latitude_sum * angular_scale;
            longitude_derivative += longitude_sum * angular_scale;
            if xy == 0.0 && degree >= 1 && self.m_max >= 1 {
                polar_y_derivative += dp[row][1] * self.s_nm[row_start + 1] * angular_scale;
            }
        }
        let a_body = if xy == 0.0 {
            // Only m=1 contributes to the transverse gradient at a pole.
            // Evaluate the latitude derivative at meridians 0 and pi/2.
            [
                -sin_lat * latitude_derivative / distance,
                -sin_lat * polar_y_derivative / distance,
                sin_lat * radial_derivative,
            ]
        } else {
            let common =
                radial_derivative / distance - z * latitude_derivative / (distance_squared * xy);
            [
                common * x - longitude_derivative * y / xy_squared,
                common * y + longitude_derivative * x / xy_squared,
                radial_derivative * z / distance + xy * latitude_derivative / distance_squared,
            ]
        };
        let mut a = mat_t_vec(rotation, a_body);
        let r2_eci = position_eci_km[0] * position_eci_km[0]
            + position_eci_km[1] * position_eci_km[1]
            + position_eci_km[2] * position_eci_km[2];
        if r2_eci <= 0.0 {
            return [0.0; 3];
        }
        let two_body_scale = -mu_km3_s2 / (r2_eci.sqrt() * r2_eci);
        for axis in 0..3 {
            a[axis] -= two_body_scale * position_eci_km[axis];
        }
        a
    }
}

fn mat_vec(m: [f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn mat_t_vec(m: [f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

#[cfg(test)]
mod tests {
    use super::HarmonicTerms;

    #[test]
    fn row_specialization_only_accepts_bitwise_uniform_active_orders() {
        let rotation = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        for (n, m) in [(2, 0), (7, 3), (8, 8), (70, 70)] {
            let width = m + 1;
            let size = (n + 1) * width;
            let mut terms = HarmonicTerms {
                n_max: n,
                m_max: m,
                c_nm: vec![0.0001; size],
                s_nm: vec![-0.0002; size],
                diag: vec![1.1; n + 1],
                subdiag: vec![1.3; n + 1],
                recur_a: vec![0.9; size],
                recur_b: vec![1.1; size],
                recur_c: vec![0.6; size],
            };
            terms.validate().unwrap();
            assert!(terms.uniform_b());
            for r in [[1.0, -1.2, 0.5], [0., 0., -2.], [1.0e-12, 0., 2.]] {
                let ordinary = terms.acceleration_eci(r, rotation, 1., 1.);
                let specialized = terms.evaluate::<true>(r, rotation, 1., 1.);
                assert_eq!(ordinary.map(f64::to_bits), specialized.map(f64::to_bits));
            }
            if m > 0 {
                terms.recur_b[n * width..].fill(0.);
                terms.recur_b[n * width + 1] = -0.;
                assert!(!terms.uniform_b());
            }
        }
    }

    #[test]
    fn order_one_retains_both_horizontal_components_at_the_poles() {
        let terms = HarmonicTerms {
            n_max: 2,
            m_max: 1,
            c_nm: vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0e-6],
            s_nm: vec![0.0, 0.0, 0.0, 0.0, 0.0, -2.0e-6],
            diag: vec![0.0; 3],
            subdiag: vec![0.0, 3.0_f64.sqrt(), 5.0_f64.sqrt()],
            recur_a: vec![0.0; 6],
            recur_b: vec![0.0; 6],
            recur_c: vec![0.0; 6],
        };
        let rotation = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for z in [-2.0, 2.0] {
            for x in [0.0, 1.0e-10] {
                let a = terms.acceleration_eci([x, 0.0, z], rotation, 1.0, 1.0);
                let expected = z * 15.0_f64.sqrt() * 1.0e-6 / 32.0;
                assert!((a[0] - expected).abs() < 1.0e-18);
                assert!((a[1] + 2.0 * expected).abs() < 1.0e-18);
            }
        }
    }
}
