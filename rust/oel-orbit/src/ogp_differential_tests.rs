use super::{mean_motion_partials, Elements};
use sgp4::{differential::Dual, Orbit, WGS72};
use std::f64::consts::{PI, TAU};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-14 * (1.0 + expected.abs()),
        "{actual} vs {expected}"
    );
}

#[test]
fn constants_basis_and_mixed_directions() {
    type D = Dual<3>;
    let x = D {
        value: 1.5,
        tangent: [1., 0., -2.],
    };
    let y = D {
        value: 2.,
        tangent: [0., 1., 3.],
    };
    assert_eq!(D::from(3.).tangent, [0.; 3]);
    assert!(D::basis(1., 3).is_none());
    let f = -(x * y) + x / y - y;
    close(f.value, -4.25);
    for (got, expected) in f.tangent.into_iter().zip([-1.5, -2.875, -5.625]) {
        close(got, expected);
    }
    assert_eq!((x - x).tangent, [0.; 3]);
    assert_eq!((D::from(2.) * D::from(3.)).tangent, [0.; 3]);
}

#[test]
fn paired_trig_powers_and_angles() {
    let x = Dual::<1>::basis(0.7, 0).unwrap();
    let (s, c) = x.sin_cos();
    close(s.value, 0.7_f64.sin());
    close(c.value, 0.7_f64.cos());
    close(s.tangent[0], c.value);
    close(c.tangent[0], -s.value);
    close(x.sqrt().tangent[0], 0.5 / 0.7_f64.sqrt());
    close(x.powf(1.5).tangent[0], 1.5 * 0.7_f64.sqrt());
    close((-x).powf(3.).tangent[0], -3. * 0.7 * 0.7);
    close(x.powf(0.).tangent[0], 0.);
    close((-x).wrapped().value, TAU - 0.7);
    close((-x).wrapped().tangent[0], -1.);
    close(s.atan2(c).value, 0.7);
    close(s.atan2(c).tangent[0], 1.);
    let a = Dual::<2>::basis(3., 0)
        .unwrap()
        .atan2(Dual::basis(-4., 1).unwrap());
    close(a.tangent[0], -4. / 25.);
    close(a.tangent[1], -3. / 25.);
}

#[test]
fn invalid_and_nondifferentiable_inputs_are_visible() {
    let z = Dual::<1>::basis(0., 0).unwrap();
    let one = Dual::from(1.);
    for result in [
        (one / z),
        (-one).sqrt(),
        z.sqrt(),
        (-one).powf(0.5),
        z.atan2(z),
        z.atan2(-one),
        z.wrapped(),
        Dual::from(TAU).wrapped(),
        one / Dual::from(f64::INFINITY),
        Dual::from(f64::NAN),
    ] {
        assert!(!result.is_finite(), "{result:?}");
    }
    let mut bad = elements(15., 0.2, 30.);
    for e in [-0.1, 1., f64::NAN] {
        bad.eccentricity = e;
        assert!(mean_motion_partials(bad).is_err());
    }
    assert!(mean_motion_partials(elements(0., 0.2, 0.)).is_err());
}

fn elements(n: f64, e: f64, i: f64) -> Elements {
    Elements {
        epoch_jd_utc: 2460310.5,
        mean_motion_rev_day: n,
        eccentricity: e,
        inclination_deg: i,
        raan_deg: 0.,
        argp_deg: 0.,
        mean_anomaly_deg: 0.,
        bstar: 0.,
    }
}

// Independent float64 WGS-72 initialization, dSGP4 1.5.1 and torch 2.8.0.
// See ogp_differential_v1.json for input cases, axes and unit conversion.
#[test]
fn recovered_motion_matches_reference_in_native_units() {
    let cases = [
        (
            elements(15.5, 0.0005423, 51.6416),
            0.06762399201776872,
            [
                0.0043621916382299165,
                -1.2228140130703538e-8,
                2.4654712094289383e-6,
            ],
        ),
        (
            elements(10.82419157, 0.1859667, 34.2682),
            0.04720630155917529,
            [
                0.004358334547000599,
                -1.337234035022257e-5,
                1.0750560916174175e-6,
            ],
        ),
        (
            elements(1.0027, 0.0001, 0.05),
            0.004374941537686072,
            [
                0.004362944836310566,
                -4.876882191801808e-11,
                7.42792098897815e-12,
            ],
        ),
        (
            elements(2.006, 0.74, 63.4),
            0.008753363107659675,
            [
                0.00436394765745345,
                2.6347527952826512e-6,
                5.648434022852343e-8,
            ],
        ),
    ];
    for (p, reference, partials) in cases {
        let (n, j) = mean_motion_partials(p).unwrap();
        let orbit = Orbit::from_kozai_elements(
            &WGS72,
            p.inclination_deg.to_radians(),
            0.,
            p.eccentricity,
            0.,
            0.,
            p.mean_motion_rev_day / (1440. / TAU),
        )
        .unwrap();
        assert_eq!(n.to_bits(), orbit.mean_motion.to_bits());
        assert!((n - reference).abs() <= 2e-15);
        for k in 0..3 {
            assert!((j[k] - partials[k]).abs() <= 2e-15, "column {k}: {j:?}");
        }
        assert_eq!(&j[3..], &[0.; 4]);
    }
}

use super::{
    sensitivity::{DifferentialPropagator, Reason, Sample, Validity},
    Propagator,
};

fn leo() -> Elements {
    Elements {
        raan_deg: 43.6012,
        argp_deg: 52.3066,
        mean_anomaly_deg: 50.1234,
        bstar: 0.0001027,
        ..elements(15.5, 0.0005423, 51.6416)
    }
}

fn scalar(p: Elements, t: f64) -> [f64; 6] {
    let (r, v) = Propagator::new(p).unwrap().propagate(t).unwrap();
    [r[0], r[1], r[2], v[0], v[1], v[2]]
}

fn epoch(p: Elements) -> Sample {
    let s = DifferentialPropagator::new(p)
        .unwrap()
        .propagate(0.)
        .unwrap();
    assert_eq!(s.state.map(f64::to_bits), scalar(p, 0.).map(f64::to_bits));
    assert_eq!(s.jacobian.is_some(), s.validity == Validity::Smooth);
    s
}

#[test]
fn state_partials_match_reinitialized_scalar_probes() {
    let vanguard = Elements {
        raan_deg: 348.7242,
        argp_deg: 331.7664,
        mean_anomaly_deg: 19.3264,
        bstar: 2.8098e-5,
        ..elements(10.82419157, 0.1859667, 34.2682)
    };
    let polar = Elements {
        raan_deg: 247.6961,
        argp_deg: 88.1964,
        mean_anomaly_deg: 271.9322,
        bstar: 3.594e-5,
        ..elements(14.3547808, 0.0000884, 98.4283)
    };
    let low = Elements {
        mean_motion_rev_day: 16.37,
        ..leo()
    };
    let scales = [1., 0.01, 1., 1., 1., 1., 0.0001];
    let mut directions = [[0.; 7]; 9];
    for k in 0..7 {
        directions[k][k] = 1.;
    }
    directions[7] = [0.5, -0.1, 0.4, -0.7, 0.8, 0.6, -0.1];
    directions[8] = [-0.25, 0.5, -0.3, 0.7, -0.5, -0.55, 0.9];
    for p in [leo(), vanguard, polar, low] {
        let context = DifferentialPropagator::new(p).unwrap();
        let times: &[f64] = if p.mean_motion_rev_day == low.mean_motion_rev_day {
            &[60., 0., -60., 120.]
        } else {
            &[1440., -720., 0., 60., 720., -1440., 2880.]
        };
        for &t in times {
            let sample = context.propagate(t).unwrap();
            assert_eq!(
                sample.state.map(f64::to_bits),
                scalar(p, t).map(f64::to_bits)
            );
            let j = sample.jacobian.unwrap();
            if t == 0. {
                assert!(j.iter().all(|row| row[6] == 0.));
            }
            for direction in directions {
                let offset = |h: f64| {
                    let mut q = p;
                    let axes = [
                        &mut q.mean_motion_rev_day,
                        &mut q.eccentricity,
                        &mut q.inclination_deg,
                        &mut q.raan_deg,
                        &mut q.argp_deg,
                        &mut q.mean_anomaly_deg,
                        &mut q.bstar,
                    ];
                    for (k, x) in axes.into_iter().enumerate() {
                        *x += direction[k] * scales[k] * h;
                    }
                    q
                };
                let mut previous = false;
                let mut adjacent = false;
                for h in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7] {
                    let pair = [offset(-h), offset(h)];
                    let smooth = context
                        .propagate_checked(t, &pair)
                        .unwrap()
                        .jacobian
                        .is_some();
                    let passes = smooth && {
                        let [lo, hi] = pair.map(|q| scalar(q, t));
                        (0..6).all(|r| {
                            let scale = if r < 3 { 1. } else { 0.001 };
                            let fd = (hi[r] - lo[r]) / (2. * h * scale);
                            let exact = (0..7)
                                .map(|k| j[r][k] * direction[k] * scales[k])
                                .sum::<f64>()
                                / scale;
                            (fd - exact).abs() <= 1e-8 + 1e-5 * exact.abs()
                        })
                    };
                    adjacent |= previous && passes;
                    previous = passes;
                }
                assert!(adjacent, "{p:?} at {t} min, direction {direction:?}");
            }
        }
    }
}

fn check_crossing(p: Elements, q: Elements) {
    let ctx = DifferentialPropagator::new(p).unwrap();
    let result = ctx.propagate_checked(0., &[p, q]).unwrap();
    assert_eq!(result.state, scalar(p, 0.));
    assert_eq!(result.rejected_probe, Some(1));
    assert_eq!(result.validity, Validity::BranchLocal);
    assert_eq!(result.reason, Some(Reason::ProbeChangedBranch));
    assert!(result.jacobian.is_none());
}

#[test]
fn recovered_period_and_perigee_switches() {
    // Solve for the input mean motion that produces the recovered boundary.
    for index in 0..4 {
        let point = |n| Elements {
            mean_motion_rev_day: n,
            ..leo()
        };
        let margin = |s: &Sample| {
            if index == 3 {
                s.period_min - 225.
            } else {
                s.trace.unwrap().perigee_margins_km[index]
            }
        };
        let (mut lo, mut hi) = if index == 3 { (6., 7.) } else { (15., 16.95) };
        for _ in 0..55 {
            let mid = (lo + hi) / 2.;
            if margin(&epoch(point(mid))) > 0. {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let boundary = epoch(point(hi));
        assert!(margin(&boundary).abs() < 1e-9);
        assert_eq!(boundary.validity, Validity::Undefined);
        let left = point(hi - 1e-6);
        let right = point(hi + 1e-6);
        assert!(margin(&epoch(left)) > 0. && margin(&epoch(right)) < 0.);
        assert_eq!(epoch(right).validity, Validity::Smooth);
        if index == 3 {
            assert!(epoch(left).trace.unwrap().kepler.deep.is_some());
            assert_eq!(epoch(left).validity, Validity::Smooth);
        } else {
            assert_eq!(epoch(left).validity, Validity::Smooth);
            assert_eq!(boundary.reason, Some(Reason::Switch));
            if index == 2 {
                assert!(!epoch(left).trace.unwrap().simplified);
                assert!(epoch(right).trace.unwrap().simplified);
            }
        }
        check_crossing(right, left);
    }
}

#[test]
fn element_guards_and_angle_cuts_keep_the_state() {
    let ecc = |e| Elements {
        eccentricity: e,
        ..leo()
    };
    for e in [1e-4, 1e-6] {
        assert_eq!(epoch(ecc(e)).reason, Some(Reason::Switch));
        check_crossing(ecc(e + 1e-8), ecc(e - 1e-8));
    }
    assert_eq!(epoch(ecc(0.)).reason, Some(Reason::SingularElements));
    assert_eq!(epoch(ecc(5e-7)).reason, Some(Reason::EccentricityFloor));
    let inc = |i| Elements {
        inclination_deg: i,
        ..leo()
    };
    for i in [0., 180.] {
        assert_eq!(epoch(inc(i)).reason, Some(Reason::SingularElements));
    }
    assert_eq!(epoch(inc(179.99999)).reason, Some(Reason::RetrogradeGuard));
    for i in [0.001, 90., 179.999] {
        assert_eq!(epoch(inc(i)).validity, Validity::Smooth);
    }
    let cut = |m| Elements {
        argp_deg: 90.,
        mean_anomaly_deg: m,
        ..leo()
    };
    assert_eq!(epoch(cut(270.)).reason, Some(Reason::AngleCut));
    check_crossing(cut(269.999), cut(270.001));
    // Locate the principal atan2 cut of the argument of latitude.
    let phase = |m| Elements {
        mean_anomaly_deg: m,
        ..leo()
    };
    let (mut lo, mut hi) = (120., 140.);
    for _ in 0..55 {
        let mid = (lo + hi) / 2.;
        if epoch(phase(mid)).trace.unwrap().kepler.argument_rad > 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    assert_eq!(epoch(phase(lo)).reason, Some(Reason::AngleCut));
    check_crossing(phase(lo - 1e-5), phase(hi + 1e-5));
    let clipped = epoch(Elements {
        mean_anomaly_deg: 30.,
        ..elements(7., 0.75, 54.)
    });
    assert_eq!(clipped.reason, Some(Reason::ClippedIteration));
    let k = clipped.trace.unwrap().kepler;
    assert!(k.converged && k.clipped && k.last_correction_rad.abs() < 1e-12);
}

#[test]
fn bad_trial_or_sample_does_not_poison_prepared_state() {
    let invalid = Elements {
        eccentricity: -1.,
        ..leo()
    };
    assert!(DifferentialPropagator::new(invalid).is_err());
    let ctx = DifferentialPropagator::new(leo()).unwrap();
    let before = ctx.propagate(120.).unwrap();
    let trial = ctx.propagate_checked(120., &[invalid]).unwrap();
    assert_eq!(trial.reason, Some(Reason::ProbeFailed));
    assert_eq!(trial.state, before.state);
    assert!(trial.jacobian.is_none());
    assert!(ctx.propagate(f64::NAN).is_err());
    ctx.propagate(-120.).unwrap();
    assert_eq!(ctx.propagate(120.).unwrap().jacobian, before.jacobian);
    let decayed = Elements {
        mean_motion_rev_day: 17.5,
        ..leo()
    };
    let ordinary = Propagator::new(decayed).unwrap().propagate(0.).unwrap_err();
    assert_eq!(
        DifferentialPropagator::new(decayed)
            .unwrap()
            .propagate(0.)
            .unwrap_err(),
        ordinary
    );
}

#[test]
fn kepler_initial_root_and_iteration_limit() {
    // The initial guess solves the equation, but its derivative alone
    // would omit the dependence of the root on the eccentricity vector.
    let p = Elements {
        argp_deg: 90.,
        mean_anomaly_deg: 0.,
        ..leo()
    };
    let first = epoch(p);
    assert_eq!(first.trace.unwrap().kepler.iterations, 1);
    let phase = |d| {
        scalar(
            Elements {
                mean_anomaly_deg: d,
                ..p
            },
            0.,
        )
    };
    let (lo, hi) = (phase(-1e-4), phase(1e-4));
    for (r, row) in first.jacobian.unwrap().iter().enumerate() {
        let fd = (hi[r] - lo[r]) / 2e-4;
        assert!((row[5] - fd).abs() <= 1e-8 + 1e-5 * fd.abs());
    }
    // Synthetic solver stress only. This sub-surface perigee and nearly
    // zero semi-latus rectum have no physical prediction interpretation.
    let stalled = epoch(Elements {
        raan_deg: 43.,
        argp_deg: 12.665894996492261,
        mean_anomaly_deg: -1.133906303629393,
        ..elements(9., 0.99, 90.)
    });
    let trace = stalled.trace.unwrap().kepler;
    assert_eq!(trace.iterations, 10);
    assert!(!trace.converged && trace.last_correction_rad.abs() >= 1e-12);
    assert_eq!(stalled.validity, Validity::Undefined);
    assert_eq!(stalled.reason, Some(Reason::IterationLimit));
}

#[test]
fn elapsed_minute_lane_matches_scalar_differences() {
    for p in [
        leo(),
        Elements {
            mean_motion_rev_day: 16.37,
            ..leo()
        },
    ] {
        let ctx = DifferentialPropagator::new(p).unwrap();
        for t in [-60., 0., 120.] {
            let sample = ctx.propagate(t).unwrap();
            let derivative = sample.time_partial.unwrap();
            let mut prior = false;
            let mut stable = false;
            for h in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7] {
                let (a, b) = (scalar(p, t - h), scalar(p, t + h));
                let passed = (0..6).all(|r| {
                    let scale = if r < 3 { 1. } else { 1e-3 };
                    let fd = (b[r] - a[r]) / (2. * h);
                    (derivative[r] - fd).abs() <= 1e-8 * scale + 1e-5 * fd.abs()
                });
                stable |= passed && prior;
                prior = passed;
            }
            assert!(stable, "{p:?} at {t}");
        }
        let rejected = ctx
            .propagate_checked(0., &[elements(1., 0.01, 20.)])
            .unwrap();
        assert!(rejected.time_partial.is_none() && rejected.jacobian.is_none());
    }
    assert!(epoch(elements(1., 0.01, 20.)).time_partial.is_some());
}

#[test]
fn fused_residual_and_whitening_share_the_scalar_path() {
    let p = leo();
    let times = vec![p.epoch_jd_utc - 0.125, p.epoch_jd_utc, p.epoch_jd_utc + 1.];
    let mut factors = vec![0.; 108];
    for block in factors.chunks_mut(36) {
        for i in 0..6 {
            block[i * 6 + i] = 0.5 + i as f64;
            if i > 0 {
                block[i * 6 + i - 1] = 0.1;
            }
        }
    }
    let batch = super::ObservationBatch::new(times, vec![1.; 18], factors).unwrap();
    let (r, j) = batch.residuals_and_jacobian(p).unwrap();
    assert_eq!(r, batch.residuals(p).unwrap());
    let delta = |h| {
        batch
            .residuals(Elements {
                mean_anomaly_deg: p.mean_anomaly_deg + h,
                ..p
            })
            .unwrap()
    };
    let (lo, hi) = (delta(-1e-4), delta(1e-4));
    for i in 0..18 {
        let fd = (hi[i] - lo[i]) / 2e-4;
        assert!((fd - j[i * 7 + 5]).abs() < 1e-7 + 1e-5 * fd.abs());
    }
    let cut = Elements {
        eccentricity: 1e-4,
        ..p
    };
    assert!(batch.residuals(cut).is_ok());
    assert!(batch
        .residuals_and_jacobian(cut)
        .unwrap_err()
        .contains("Switch"));
}

// Exercise the actual branch tests in recovered (not input) coordinates.
#[test]
fn deep_space_switches_and_checked_trials() {
    let half = Elements {
        raan_deg: 120.,
        argp_deg: 270.,
        mean_anomaly_deg: 10.,
        ..elements(2.006, 0.74, 63.4)
    };
    let sync = Elements {
        raan_deg: 80.,
        argp_deg: 10.,
        mean_anomaly_deg: 20.,
        ..elements(1.0027, 0.0001, 0.05)
    };
    let bracket = |make: &dyn Fn(f64) -> Elements,
                   margin: &dyn Fn(Elements) -> f64,
                   mut lo: f64,
                   mut hi: f64| {
        for _ in 0..55 {
            let mid = (lo + hi) / 2.;
            if margin(make(mid)) < 0. {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let boundary = epoch(make(hi));
        assert_eq!(boundary.reason, Some(Reason::Switch), "{boundary:?}");
        let (a, b) = (make(hi - 1e-6), make(hi + 1e-6));
        assert_eq!(epoch(a).validity, Validity::Smooth);
        assert_eq!(epoch(b).validity, Validity::Smooth);
        check_crossing(a, b);
        check_crossing(b, a);
    };
    for (i, n) in [0.0034906585, 0.0052359877, 0.00826, 0.00924]
        .into_iter()
        .enumerate()
    {
        let p = if i < 2 { sync } else { half };
        bracket(
            &|motion| Elements {
                mean_motion_rev_day: motion,
                ..p
            },
            &|q| mean_motion_partials(q).unwrap().0 - n,
            0.7,
            2.2,
        );
    }
    for limit in [0.5, 0.65, 0.7, 0.715] {
        let point = |e| Elements {
            eccentricity: e,
            ..half
        };
        assert_eq!(epoch(point(limit)).reason, Some(Reason::Switch));
        check_crossing(point(limit - 1e-6), point(limit + 1e-6));
    }
    let incline = |i| Elements {
        inclination_deg: i,
        ..sync
    };
    for cutoff in [5.2359877e-2, PI - 5.2359877e-2] {
        let center = cutoff.to_degrees();
        assert_eq!(epoch(incline(center)).reason, Some(Reason::Switch));
        check_crossing(incline(center - 1e-6), incline(center + 1e-6));
    }
    bracket(
        &incline,
        &|q| epoch(q).trace.unwrap().kepler.perturbed_inclination - 0.2,
        10.,
        13.,
    );
}

#[test]
fn resonance_reuse_keeps_element_lanes_and_resets_elapsed_time() {
    use sgp4::differential::ResonanceKind::*;
    for (p, kind) in [
        (
            Elements {
                raan_deg: 80.,
                argp_deg: 10.,
                mean_anomaly_deg: 20.,
                ..elements(1.0027, 0.0001, 0.05)
            },
            Synchronous,
        ),
        (
            Elements {
                raan_deg: 210.,
                argp_deg: 120.,
                mean_anomaly_deg: 250.,
                ..elements(1.0029, 0.002, 15.)
            },
            Synchronous,
        ),
        (
            Elements {
                raan_deg: 120.,
                argp_deg: 270.,
                mean_anomaly_deg: 10.,
                ..elements(2.006, 0.74, 63.4)
            },
            HalfDay,
        ),
        (
            Elements {
                raan_deg: 300.,
                argp_deg: 45.,
                mean_anomaly_deg: 80.,
                ..elements(3.2, 0.55, 35.)
            },
            NonResonant,
        ),
    ] {
        let context = DifferentialPropagator::new(p).unwrap();
        for t in [
            0., 60., 719.999, 720., 720.001, 1440., 10081., 10081., 2881., -719.999, -720.,
            -720.001, -4000., -721., 60.,
        ] {
            let actual = context.propagate(t).unwrap();
            let fresh = DifferentialPropagator::new(p)
                .unwrap()
                .propagate(t)
                .unwrap();
            assert_eq!(
                actual.state.map(f64::to_bits),
                scalar(p, t).map(f64::to_bits)
            );
            assert_eq!(actual.jacobian, fresh.jacobian);
            assert_eq!(actual.time_partial, fresh.time_partial);
            assert!(actual.jacobian.is_some(), "{p:?} at {t}: {actual:?}");
            let trace = actual.trace.unwrap().kepler;
            assert_eq!(trace.deep.unwrap().resonance, kind);
            assert_eq!(
                actual.time_partial.is_none(),
                kind != NonResonant && t != 0. && t % 720. == 0.
            );
            if t == 60. && kind == HalfDay {
                assert!(trace.clipped && trace.converged && trace.root_slope > 0.);
            }
        }
    }
}

#[test]
fn failed_resonant_derivative_does_not_commit_advanced_state() {
    let p = Elements::from_array([
        2453911.83215444,
        2.00491383,
        0.99,
        90.,
        279.0717,
        0.,
        0.,
        0.00011873,
    ])
    .unwrap();
    let ctx = DifferentialPropagator::new(p).unwrap();
    ctx.propagate(60.).unwrap();
    assert!(ctx
        .propagate(600000.)
        .unwrap_err()
        .contains("semi-latus rectum is negative"));
    // The stress orbit alternates successful and physically invalid states.
    for t in [500000., 10081., -721., 60., 500000.] {
        let expected = match DifferentialPropagator::new(p).unwrap().propagate(t) {
            Err(err) => {
                assert_ne!(t, 500000.);
                assert_eq!(ctx.propagate(t).unwrap_err(), err);
                continue;
            }
            Ok(sample) => sample,
        };
        let actual = ctx.propagate(t).unwrap();
        assert_eq!(actual.state, expected.state);
        assert_eq!(actual.jacobian, expected.jacobian);
        assert_eq!(actual.time_partial, expected.time_partial);
    }
}
