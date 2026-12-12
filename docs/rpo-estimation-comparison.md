# RPO Estimation Comparison

This comparison uses the same eccentric-chief RPO truth arc, sensor noise and
measurement cadence for four estimators. Each receives azimuth, elevation,
range and range rate.

- HCW relative EKF
- TH-integrated relative EKF using numerically integrated Tschauner-Hempel dynamics
- Closed-form YA STM relative EKF for the same eccentric-chief dynamics
- Absolute ECI orbit EKF baseline

The comparison assumes **passive free drift**. Both spacecraft use
`fsw.passive` and `hardware.passive.v1` under two-body gravity. The relative
filters predict the deputy's motion without a thrust input. During an active
RIC hold, the chaser's acceleration changes its relative velocity between
measurements. The filters would then have to correct for that unmodeled
acceleration as well as sensor noise and differences in the orbital models.
The accuracy limits here apply only to the free-drift comparison.

The full `rpo_estimation_comparison` harness and its retained evidence are
private. Run these tests in a public checkout to exercise the relative estimators.

```bash
python -m pytest sim/tests/test_relative_hcw_ekf.py sim/tests/test_relative_th_ekf.py
```

The private suite writes the following reports.

- `outputs/validation_harness_rpo_estimation_comparison/validation_harness_report.json`
- `outputs/validation_harness_rpo_estimation_comparison/validation_harness_report.md`
- `outputs/validation_harness_rpo_estimation_comparison/validation_estimation_knowledge_summary.md`

## Current free-drift benchmark

| Estimator row | Chief orbit | Duration | Measurement cadence | Measurement model |
| --- | --- | ---: | ---: | --- |
| `rpo_estimation_compare_hcw` | `a=9000 km`, `e=0.25` | 1800 s | 10 s | `relative_angles_range_rate` |
| `rpo_estimation_compare_th` | `a=9000 km`, `e=0.25` | 1800 s | 10 s | `relative_angles_range_rate` |
| `rpo_estimation_compare_ya_stm` | `a=9000 km`, `e=0.25` | 1800 s | 10 s | `relative_angles_range_rate` |
| `rpo_estimation_compare_eci_ekf` | `a=9000 km`, `e=0.25` | 1800 s | 10 s | `relative_angles_range_rate` |

## Historical results from July 2026

These values come from the private report generated `2026-07-12T18:46:54.648996+00:00` at
`outputs/validation_harness_rpo_estimation_comparison/validation_harness_report.json`
(SHA-256 `e875644448efec038a15b25f4ef9879d4fc79ac2201debf0497866331c5bbf9a`).
They describe that historical run only.

| Estimator row | Position RMS km | Velocity RMS km/s | NIS mean | Detection rate |
| --- | ---: | ---: | ---: | ---: |
| HCW relative EKF | 0.0021646203459034868 | 3.0027548762415126e-05 | 16.75997527837018 | 0.2008879023307436 |
| TH-integrated relative EKF | 0.0012271799192070834 | 4.566930367777853e-06 | 4.263492496267751 | 0.2008879023307436 |
| Closed-form YA STM relative EKF | 0.0012271799191286368 | 4.566930366590123e-06 | 4.26349249572062 | 0.2008879023307436 |
| ECI orbit EKF baseline | 0.0011464816975175606 | 5.6432627571356135e-06 | 3.579648059084772 | 0.2008879023307436 |

In this historical run, HCW had larger errors between sparse updates. The
TH-integrated path came close to the ECI orbit EKF baseline. The YA row used
the closed-form Yamanaka-Ankersen anomaly-domain STM mapped into the same
rectangular RIC state as TH. Its position and velocity errors closely matched
those of the integrated model.

This comparison uses internal simulator truth. External tracking-data
calibration and flight qualification are outside its scope.
