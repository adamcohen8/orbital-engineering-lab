"""Compare complete OGP fits on the same frozen synthetic TEME history."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim.dynamics.orbit.ogp import ogp_propagate_teme_batch_accelerated
from sim.dynamics.orbit.tle import parse_tle_lines
from sim.estimation import ogp_od
from sim.rust_ogp_backend import RustOGPObservationBatch

CONTRACT = Path(__file__).with_name("ogp_differential_v1.json")
BACKENDS = ("python", "rust_python_whitening", "rust_fused")


def observations(protocol):
    spec = protocol["fit"]
    truth = parse_tle_lines(*protocol["controls"][spec["case"]])
    count = spec["fit_samples"] + spec["holdout_samples"]
    times = truth.epoch_jd_utc + np.arange(count) * spec["spacing_min"] / 1440.0
    # Reconstruct offsets from the actual JD doubles consumed by the estimator.
    batch = ogp_propagate_teme_batch_accelerated([truth], (times - truth.epoch_jd_utc) * 1440.0, backend="rust")
    if not np.all(batch.success):
        raise RuntimeError("Invalid OGP benchmark truth")
    return dict(
        times_jd_utc=times,
        positions_teme_km=batch.position_teme_km[0],
        velocities_teme_km_s=batch.velocity_teme_km_s[0],
        template_elements=replace(truth, mean_anomaly_deg=truth.mean_anomaly_deg + spec["phase_error_deg"]),
        fit_until_jd_utc=float(times[spec["fit_samples"] - 1]),
        max_nfev=spec["max_nfev"],
    )


def run_fit(backend, inputs):
    if backend == "rust_python_whitening":
        # Emulate a pre-fusion wheel without changing the propagation context.
        import oel_rust_orbit as native

        class LegacyWheel:
            def __getattr__(self, name):
                if name == "OGPObservationBatch":
                    raise AttributeError(name)
                return getattr(native, name)

        from sim.rust_orbit_backend import native_extension_path

        binary = native_extension_path()
        with patch("sim.rust_orbit_backend.native_extension_path", lambda: binary), \
             patch("sim.rust_orbit_backend._extension", lambda: LegacyWheel()):
            return ogp_od.fit_ogp_mean_elements_to_observations(**inputs, propagation_backend="rust")
    return ogp_od.fit_ogp_mean_elements_to_observations(
        **inputs, propagation_backend="scalar_reference" if backend == "python" else "rust"
    )


def audit_work(backend, inputs):
    """Count an untimed replay. Solver nfev omits finite-difference calls."""
    counts = dict(residual_calls=0, fused_calls=0, batch_calls=0, propagated_states=0)
    solve = ogp_od.solve_batch_least_squares
    fused = RustOGPObservationBatch.residual

    def counted_solve(parameters, residual, **kwargs):
        def counted(vector):
            counts["residual_calls"] += 1
            return residual(vector)

        return solve(parameters, counted, **kwargs)

    def counted_fused(self, elements):
        block = fused(self, elements)
        counts["fused_calls"] += 1
        counts["propagated_states"] += block.size // 6
        return block

    def trace_batch(fn):
        def counted(*args, **kwargs):
            batch = fn(*args, **kwargs)
            counts["batch_calls"] += 1
            counts["propagated_states"] += batch.success.size
            return batch

        return counted

    with ExitStack() as stack:
        stack.enter_context(patch.object(ogp_od, "solve_batch_least_squares", counted_solve))
        stack.enter_context(patch.object(RustOGPObservationBatch, "residual", counted_fused))
        for name in ("ogp_propagate_teme_batch_accelerated", "ogp_propagate_teme_batch_reference"):
            stack.enter_context(patch.object(ogp_od, name, trace_batch(getattr(ogp_od, name))))
        report = run_fit(backend, inputs)
    counts["propagation_calls"] = counts["fused_calls"] + counts["batch_calls"]
    if not counts["residual_calls"] or not counts["propagated_states"]:
        raise RuntimeError("Missing work counters")
    if bool(counts["fused_calls"]) != (backend == "rust_fused"):
        raise RuntimeError(f"Unexpected residual implementation for {backend}")
    return report, counts


def verify(report, spec, backend):
    if not report["solver"]["success"] or report.get("propagation_backend", {}).get("fallback_used"):
        raise RuntimeError(f"{backend} failed or fell back")
    for key, samples in (("final_fit", "fit_samples"), ("final_holdout", "holdout_samples")):
        metrics = report["state_space_metrics"][key]
        if metrics["sample_count"] != spec[samples] or not all(
            np.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))
        ):
            raise RuntimeError(f"Invalid {key} metrics for {backend}")


def main() -> None:
    import oel_rust_orbit as native
    import scipy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    raw = CONTRACT.read_bytes()
    protocol = json.loads(raw)
    spec = protocol["fit"]
    inputs = observations(protocol)
    digest = hashlib.sha256(raw)
    for value in inputs.values():
        if isinstance(value, np.ndarray):
            digest.update(value.astype("<f8", copy=False).tobytes())

    elapsed = {backend: [] for backend in BACKENDS}
    results, work = {}, {}
    for backend in BACKENDS:
        results[backend], work[backend] = audit_work(backend, inputs)
        verify(results[backend], spec, backend)
    for i in range(spec["repeats"]):
        for backend in BACKENDS if i % 2 == 0 else reversed(BACKENDS):
            start = time.perf_counter()
            result = run_fit(backend, inputs)
            elapsed[backend].append(time.perf_counter() - start)
            verify(result, spec, backend)
            for key in ("state_space_metrics", "estimated_elements", "propagation_backend", "solver"):
                if result.get(key) != results[backend].get(key):
                    raise RuntimeError(f"{backend} changed {key} during timed replay")

    medians = {backend: statistics.median(values) for backend, values in elapsed.items()}
    tolerances = protocol["budgets"]["metric_absolute"]
    for backend, tolerance in tolerances.items():
        for part in ("final_fit", "final_holdout"):
            reference = results["rust_fused"]["state_space_metrics"][part]
            for key, value in results[backend]["state_space_metrics"][part].items():
                if isinstance(value, float) and abs(value - reference[key]) > tolerance:
                    raise RuntimeError(f"Fit metric parity failed for {backend}: {part}.{key}")
    binary = Path(native.oel_rust_orbit.__file__)
    report = {
        "contract_sha256": hashlib.sha256(raw).hexdigest(),
        "input_sha256": digest.hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "estimator_sha256": hashlib.sha256(Path(ogp_od.__file__).read_bytes()).hexdigest(),
        "native_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "host": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "rust_wheel_version": native.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "envelope": spec,
        "work": work,
        "elapsed_s": elapsed,
        "median_s": medians,
        "p95_s": {k: float(np.percentile(v, 95)) for k, v in elapsed.items()},
        "speedup_python_over_fused_rust": medians["python"] / medians["rust_fused"],
        "speedup_legacy_rust_over_fused_rust": medians["rust_python_whitening"] / medians["rust_fused"],
        "fit_metric_absolute_tolerances": tolerances,
        "reports": results,
    }
    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
