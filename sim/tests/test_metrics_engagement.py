from __future__ import annotations

import unittest

import numpy as np

from sim.core.models import SimLog
from sim.metrics.engagement import compute_engagement_metrics
from sim.metrics.scoring import compute_scores


class TestEngagementMetrics(unittest.TestCase):
    def test_many_aligned_objects_match_ordered_pair_reductions(self):
        rng = np.random.default_rng(423)
        n = 83
        truth = {str(i): rng.normal(size=(n, 14)) for i in reversed(range(20))}
        times = np.cumsum(rng.uniform(0.01, 3.0, n))
        radius = float(np.linalg.norm(truth["0"][:1, :3] - truth["1"][:1, :3], axis=1)[0])
        log = SimLog(
            t_s=times, truth_by_object=truth, belief_by_object={},
            applied_thrust_by_object={}, applied_torque_by_object={},
            controller_runtime_ms_by_object={k: np.zeros(n) for k in truth},
            controller_skipped_by_object={k: np.zeros(n, dtype=bool) for k in truth},
        )
        ids = sorted(truth)
        # Check both regular and shortened, non-monotone clocks. Preserve
        # row order, strict radius comparisons and bitwise dwell reductions.
        shortened = times[:65].copy()
        shortened[8] = shortened[7]
        shortened[14] = shortened[10]
        missing = times.copy()
        missing[12] = np.nan
        for clock in (times, times[::-1], shortened, times[:0], missing):
            log.t_s = clock
            dt = np.diff(clock)
            valid = np.isfinite(dt) & (dt > 0)
            closest = np.inf
            dwell = 0.0
            for i, left in enumerate(ids):
                for right in ids[i + 1 :]:
                    d = np.linalg.norm(truth[left][:, :3] - truth[right][:, :3], axis=1)
                    closest = min(closest, float(np.min(d)))
                    dwell += float(np.sum(dt[valid] * (d[: dt.size] < radius)[valid]))
            actual = compute_engagement_metrics(log, radius)
            self.assertEqual(actual.min_separation_km.hex(), closest.hex())
            self.assertEqual(actual.time_inside_keepout_s.hex(), dwell.hex())
        self.assertEqual(compute_scores(log).min_separation_km.hex(), closest.hex())

    def test_min_separation_ignores_invalid_samples_but_keeps_finite_tail(self):
        t_s = np.array([0.0, 1.0, 2.0], dtype=float)
        target_truth = np.zeros((3, 14), dtype=float)
        target_truth[:, 13] = 100.0
        chaser_truth = target_truth.copy()
        chaser_truth[:, 0] = [np.nan, 2.0, 8.0]
        zeros = np.zeros((3, 3), dtype=float)
        runtime = np.zeros(3, dtype=float)
        skipped = np.zeros(3, dtype=bool)
        log = SimLog(
            t_s=t_s,
            truth_by_object={"target": target_truth, "chaser": chaser_truth},
            belief_by_object={"target": target_truth[:, :6], "chaser": chaser_truth[:, :6]},
            applied_thrust_by_object={"target": zeros, "chaser": zeros},
            applied_torque_by_object={"target": zeros, "chaser": zeros},
            controller_runtime_ms_by_object={"target": runtime, "chaser": runtime},
            controller_skipped_by_object={"target": skipped, "chaser": skipped},
        )

        metrics = compute_engagement_metrics(log)

        self.assertAlmostEqual(metrics.min_separation_km, 2.0, places=9)

    def test_keepout_time_uses_pairwise_separation(self):
        t_s = np.array([0.0, 1.0, 2.0], dtype=float)
        target_truth = np.array(
            [
                [7000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0],
                [7000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0],
                [7000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0],
            ],
            dtype=float,
        )
        chaser_truth = np.array(
            [
                [7005.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 90.0],
                [7002.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 89.0],
                [7008.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 88.0],
            ],
            dtype=float,
        )
        zeros = np.zeros((3, 3), dtype=float)
        runtime = np.zeros(3, dtype=float)
        skipped = np.zeros(3, dtype=bool)
        log = SimLog(
            t_s=t_s,
            truth_by_object={"target": target_truth, "chaser": chaser_truth},
            belief_by_object={"target": target_truth[:, :6], "chaser": chaser_truth[:, :6]},
            applied_thrust_by_object={"target": zeros, "chaser": zeros},
            applied_torque_by_object={"target": zeros, "chaser": zeros},
            controller_runtime_ms_by_object={"target": runtime, "chaser": runtime},
            controller_skipped_by_object={"target": skipped, "chaser": skipped},
        )

        metrics = compute_engagement_metrics(log, keepout_radius_km=3.0)

        self.assertAlmostEqual(metrics.min_separation_km, 2.0, places=9)
        self.assertAlmostEqual(metrics.time_inside_keepout_s, 1.0, places=9)
        self.assertAlmostEqual(metrics.fuel_used_kg_by_object["chaser"], 2.0, places=9)

    def test_keepout_time_counts_intervals_not_samples(self):
        t_s = np.array([0.0, 1.0, 2.0], dtype=float)
        target_truth = np.array(
            [
                [7000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0],
                [7000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0],
                [7000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0],
            ],
            dtype=float,
        )
        chaser_truth = target_truth.copy()
        chaser_truth[:, 0] += 1.0
        zeros = np.zeros((3, 3), dtype=float)
        runtime = np.zeros(3, dtype=float)
        skipped = np.zeros(3, dtype=bool)
        log = SimLog(
            t_s=t_s,
            truth_by_object={"target": target_truth, "chaser": chaser_truth},
            belief_by_object={"target": target_truth[:, :6], "chaser": chaser_truth[:, :6]},
            applied_thrust_by_object={"target": zeros, "chaser": zeros},
            applied_torque_by_object={"target": zeros, "chaser": zeros},
            controller_runtime_ms_by_object={"target": runtime, "chaser": runtime},
            controller_skipped_by_object={"target": skipped, "chaser": skipped},
        )

        metrics = compute_engagement_metrics(log, keepout_radius_km=3.0)

        self.assertAlmostEqual(metrics.time_inside_keepout_s, 2.0, places=9)


if __name__ == "__main__":
    unittest.main()
