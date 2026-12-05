# OGP backend reference accuracy

Use this comparison when selecting the Python or Rust backend for native TEME propagation. OEL computes each backend’s position and velocity differences against the same published verification rows. The command reports the default backend from the active dispatcher. Run it in the environment that will execute the study.

```sh
python -m sim.dynamics.orbit.reference_accuracy --output-dir outputs/ogp-accuracy
```

The included near-Earth cases come from Vallado, Crawford, Hujsak and Kelso’s SGP4 verification suite. Vanguard 1 spans 72 hours at six-hour intervals. CBERS‑2 spans 48 hours at two-hour intervals. Each fixture records its exact TLE, the commit-pinned source URLs and the SHA-256 of the authors’ original ephemeris. The reference uses TEME kilometers and kilometers per second. [Paper and verification materials](https://celestrak.org/publications/AIAA/2006-6753/)

| Case | Epochs | Backend | Maximum position difference (m) | Maximum velocity difference (mm/s) |
| --- | ---: | --- | ---: | ---: |
| Vanguard 1 | 13 | Python | 0.000006819 | 0.00077066 |
| Vanguard 1 | 13 | Rust | 0.000006820 | 0.00077049 |
| CBERS‑2 | 25 | Python | 0.000006783 | 0.00068941 |
| CBERS‑2 | 25 | Rust | 0.000006783 | 0.00068941 |

The 2026-11-28 comparison used v1.2.0 preview source, CPython 3.11.18,
and the installed 0.18.4 native orbit wheel on Apple Silicon.
The Python row measures the scalar dispatcher. Before the near-Earth Python
SGP4 path was aligned with the WGS-72 reference constants and recovered mean
motion, the archived Python maxima were 0.25487 m and 0.16375 mm/s for
Vanguard 1, and 0.14723 m and 0.14908 mm/s for CBERS‑2.

The limits default to 1 m and 1 mm/s. Both included cases passed on both
backends. Each backend must return a state at every requested epoch and satisfy
both limits. The command exits 1 if any backend misses a limit or fails to return
a state. The figures measure agreement with published numerical vectors.
Measuring orbit prediction accuracy requires a separate comparison with
tracking observations.

Each case writes `backend_accuracy.json` and separate Python and Rust CSV and JSON reports with epoch-level differences and propagation errors. In the detailed report, `matched_sample_count` counts epochs with comparable states. Use the summary’s `passed` field for the tolerance verdict. To supply a different reference, use the following command with a positive or zero limit in each unit:

```sh
python -m sim.dynamics.orbit.reference_accuracy --reference my_case.json \
  --position-limit-m 1 --velocity-limit-mm-s 1 --output-dir outputs/my-case
```

Use the structure of either bundled fixture under `sim/dynamics/orbit/data/`. The required fields are `reference_frame` (`teme`), `tle.line1`, `tle.line2`, and a nonempty `samples` array. Each sample supplies elapsed minutes in `tsince_min` and three-component arrays in `position_teme_km` and `velocity_teme_km_s`.
