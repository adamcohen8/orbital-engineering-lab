import unittest

import numpy as np

from sim.core.models import StateBelief, StateTruth
from sim.mission.modules import MissionExecutiveStrategy, PursuitMissionStrategy


def _truth(position_eci_km: list[float], mass_kg: float = 120.0, t_s: float = 0.0) -> StateTruth:
    return StateTruth(
        position_eci_km=np.array(position_eci_km, dtype=float),
        velocity_eci_km_s=np.array([0.0, 7.5, 0.0], dtype=float),
        attitude_quat_bn=np.array([1.0, 0.0, 0.0, 0.0], dtype=float),
        angular_rate_body_rad_s=np.zeros(3, dtype=float),
        mass_kg=float(mass_kg),
        t_s=float(t_s),
    )


def _mode(name: str) -> dict:
    return {
        "name": name,
        "mission_strategy": {
            "module": "sim.mission.modules",
            "class_name": "SafeHoldMissionStrategy",
            "params": {"attitude_mode": "hold_current"},
        },
        "mission_execution": {
            "module": "sim.mission.modules",
            "class_name": "SafeHoldExecution",
            "params": {},
        },
    }


def _belief(position_eci_km: list[float]) -> StateBelief:
    truth = _truth(position_eci_km)
    return StateBelief(
        state=np.hstack((truth.position_eci_km, truth.velocity_eci_km_s)),
        covariance=np.eye(6),
        last_update_t_s=truth.t_s,
    )


class MissionExecutiveTests(unittest.TestCase):
    def test_relative_fallback_respects_zero_and_positive_acceleration_limits(self) -> None:
        from sim.mission.modules import InspectMissionStrategy, StationKeepMissionStrategy

        for strategy in (StationKeepMissionStrategy, InspectMissionStrategy):
            for limit in (0.0, 1e-7):
                with self.subTest(strategy=strategy.__name__, limit=limit):
                    intent = strategy(target_id="target", max_accel_km_s2=limit).update(
                        truth=_truth([7001.0, 0.0, 0.0]),
                        own_knowledge={"target": _belief([7000.0, 0.0, 0.0])},
                    )
                    self.assertAlmostEqual(np.linalg.norm(intent["fallback_thrust_eci_km_s2"]), limit, places=15)

    def test_invalid_mode_and_transition_references_fail_at_construction(self) -> None:
        with self.assertRaisesRegex(ValueError, "initial_mode"):
            MissionExecutiveStrategy(initial_mode="missing", modes=[_mode("hold")])
        with self.assertRaisesRegex(ValueError, "to_mode"):
            MissionExecutiveStrategy(
                initial_mode="hold",
                modes=[_mode("hold")],
                transitions=[{"from_mode": "hold", "to_mode": "missing", "trigger": "time_gte", "threshold_s": 1}],
            )

    def test_time_trigger_and_priority_are_deterministic(self) -> None:
        executive = MissionExecutiveStrategy(
            initial_mode="hold",
            modes=[_mode("hold"), _mode("low"), _mode("high")],
            transitions=[
                {"from_mode": "hold", "to_mode": "low", "trigger": "time_gte", "threshold_s": 5, "priority": 1},
                {"from_mode": "hold", "to_mode": "high", "trigger": "time_gte", "threshold_s": 5, "priority": 10},
            ],
        )
        before = executive.update(truth=_truth([7000, 0, 0], t_s=4), own_knowledge={}, t_s=4)
        after = executive.update(truth=_truth([7000, 0, 0], t_s=5), own_knowledge={}, t_s=5)
        self.assertEqual(before["mission_mode"]["executive_mode"], "hold")
        self.assertEqual(after["mission_mode"]["executive_mode"], "high")
        self.assertEqual(after["mission_mode"]["executive_transition"]["priority"], 10)

    def test_live_sources_and_wildcards_interleave_with_mode_priority(self) -> None:
        sources = ["other"]
        executive = MissionExecutiveStrategy(
            initial_mode="hold",
            modes=[_mode(name) for name in ("hold", "other", "safe", "next")],
            transitions=[
                dict(from_mode="other", to_mode="hold", trigger="time_gte", threshold_s=0, priority=9),
                dict(from_mode=sources, to_mode="safe", trigger="time_gte", threshold_s=0, priority=5),
                dict(from_mode="  hold  ", to_mode="next", trigger="time_gte", threshold_s=1, priority=5),
                dict(from_mode="*", to_mode="other", trigger="time_gte", threshold_s=1, priority=4),
            ],
        )
        self.assertEqual(list(executive._transition_indices("hold")), [1, 2, 3])
        args = dict(truth=_truth([7000, 0, 0]), own_knowledge={})
        self.assertEqual(executive.update(**args, t_s=0)["mission_mode"]["executive_mode"], "hold")
        sources.append("hold")
        self.assertEqual(executive.update(**args, t_s=1)["mission_mode"]["executive_mode"], "safe")
        self.assertEqual(executive.update(**args, t_s=2)["mission_mode"]["executive_mode"], "other")
        self.assertEqual(executive.update(**args, t_s=3)["mission_mode"]["executive_mode"], "hold")
        sources.clear()
        self.assertEqual(executive.update(**args, t_s=4)["mission_mode"]["executive_mode"], "next")

    def test_mode_filter_override_can_select_another_source(self) -> None:
        executive = MissionExecutiveStrategy(
            initial_mode="hold",
            modes=[_mode("hold"), _mode("other")],
            transitions=[dict(from_mode="other", to_mode="other", trigger="time_gte", threshold_s=0)],
        )
        executive._transition_applies_to_mode = lambda transition, mode: True
        result = executive.update(truth=_truth([7000, 0, 0]), own_knowledge={}, t_s=0)
        self.assertEqual(result["mission_mode"]["executive_mode"], "other")

    def test_targeting_does_not_fallback_without_knowledge(self) -> None:
        strategy = PursuitMissionStrategy(target_id="target", use_knowledge_for_targeting=False, max_accel_km_s2=1e-6)

        out = strategy.update(
            truth=_truth([7000.0, 0.0, 0.0]),
            own_knowledge={},
        )

        self.assertTrue(
            np.allclose(np.array(out["fallback_thrust_eci_km_s2"], dtype=float), np.array([1e-6, 0.0, 0.0]))
        )

    def test_range_transition_obeys_min_mode_duration(self) -> None:
        executive = MissionExecutiveStrategy(
            initial_mode="hold",
            modes=[_mode("hold"), _mode("defend")],
            transitions=[
                {
                    "from_mode": "hold",
                    "to_mode": "defend",
                    "trigger": "range_lt",
                    "target_id": "target",
                    "use_knowledge_for_targeting": True,
                    "threshold_km": 10.0,
                    "min_mode_duration_s": 5.0,
                }
            ],
        )
        own_knowledge = {"target": _belief([7008.0, 0.0, 0.0])}

        out0 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], t_s=0.0), own_knowledge=own_knowledge, t_s=0.0
        )
        self.assertEqual(out0["mission_mode"]["executive_mode"], "hold")

        out1 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], t_s=3.0), own_knowledge=own_knowledge, t_s=3.0
        )
        self.assertEqual(out1["mission_mode"]["executive_mode"], "hold")

        out2 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], t_s=5.0), own_knowledge=own_knowledge, t_s=5.0
        )
        self.assertEqual(out2["mission_mode"]["executive_mode"], "defend")

    def test_range_hysteresis_rearms_on_the_sample_that_switches_back(self) -> None:
        for priority in (1, -1):
            executive = MissionExecutiveStrategy(
                initial_mode="hold",
                modes=[_mode("hold"), _mode("defend")],
                transitions=[
                    dict(from_mode="hold", to_mode="defend", trigger="range_lt", target_id="target",
                         threshold_km=10.0, reset_threshold_km=15.0, priority=priority),
                    dict(from_mode="defend", to_mode="hold", trigger="range_gt", target_id="target",
                         threshold_km=15.0, reset_threshold_km=10.0),
                ],
            )
            modes = []
            for t_s, distance in enumerate((8.0, 16.0, 8.0, 16.0)):
                output = executive.update(
                    truth=_truth([7000.0, 0.0, 0.0], t_s=t_s),
                    own_knowledge={"target": _belief([7000.0 + distance, 0.0, 0.0])},
                    t_s=t_s,
                )
                modes.append(output["mission_mode"]["executive_mode"])
            self.assertEqual(modes, ["defend", "hold", "defend", "hold"])

    def test_range_hysteresis_requires_reset_threshold_to_rearm(self) -> None:
        executive = MissionExecutiveStrategy(
            initial_mode="hold",
            modes=[_mode("hold"), _mode("defend")],
            transitions=[
                {
                    "from_mode": "hold",
                    "to_mode": "defend",
                    "trigger": "range_lt",
                    "target_id": "target",
                    "use_knowledge_for_targeting": True,
                    "threshold_km": 10.0,
                    "reset_threshold_km": 15.0,
                },
                {
                    "from_mode": "defend",
                    "to_mode": "hold",
                    "trigger": "range_gt",
                    "target_id": "target",
                    "use_knowledge_for_targeting": True,
                    "threshold_km": 15.0,
                    "reset_threshold_km": 10.0,
                },
            ],
        )

        close_knowledge = {"target": _belief([7008.0, 0.0, 0.0])}
        mid_knowledge = {"target": _belief([7012.0, 0.0, 0.0])}
        far_knowledge = {"target": _belief([7016.0, 0.0, 0.0])}

        out0 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], t_s=0.0), own_knowledge=close_knowledge, t_s=0.0
        )
        self.assertEqual(out0["mission_mode"]["executive_mode"], "defend")

        out1 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], t_s=1.0), own_knowledge=mid_knowledge, t_s=1.0
        )
        self.assertEqual(out1["mission_mode"]["executive_mode"], "defend")

        out2 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], t_s=2.0), own_knowledge=far_knowledge, t_s=2.0
        )
        self.assertEqual(out2["mission_mode"]["executive_mode"], "hold")

        out3 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], t_s=3.0), own_knowledge=mid_knowledge, t_s=3.0
        )
        self.assertEqual(out3["mission_mode"]["executive_mode"], "hold")

        out4 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], t_s=4.0), own_knowledge=far_knowledge, t_s=4.0
        )
        self.assertEqual(out4["mission_mode"]["executive_mode"], "hold")

        out5 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], t_s=5.0), own_knowledge=close_knowledge, t_s=5.0
        )
        self.assertEqual(out5["mission_mode"]["executive_mode"], "defend")

    def test_fuel_hysteresis_uses_reset_threshold_fraction(self) -> None:
        executive = MissionExecutiveStrategy(
            initial_mode="nominal",
            modes=[_mode("nominal"), _mode("safe_hold")],
            transitions=[
                {
                    "from_mode": "nominal",
                    "to_mode": "safe_hold",
                    "trigger": "fuel_below_fraction",
                    "threshold": 0.2,
                    "reset_threshold_fraction": 0.4,
                },
                {
                    "from_mode": "safe_hold",
                    "to_mode": "nominal",
                    "trigger": "fuel_below_fraction",
                    "threshold": -1.0,
                    "reset_threshold_fraction": 0.2,
                },
            ],
        )

        out0 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], mass_kg=103.0, t_s=0.0),
            own_knowledge={},
            dry_mass_kg=100.0,
            fuel_capacity_kg=20.0,
            t_s=0.0,
        )
        self.assertEqual(out0["mission_mode"]["executive_mode"], "safe_hold")

        out1 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], mass_kg=126.0, t_s=1.0),
            own_knowledge={},
            dry_mass_kg=100.0,
            fuel_capacity_kg=20.0,
            t_s=1.0,
        )
        self.assertEqual(out1["mission_mode"]["executive_mode"], "safe_hold")

        out2 = executive.update(
            truth=_truth([7000.0, 0.0, 0.0], mass_kg=130.0, t_s=2.0),
            own_knowledge={},
            dry_mass_kg=100.0,
            fuel_capacity_kg=20.0,
            t_s=2.0,
        )
        self.assertEqual(out2["mission_mode"]["executive_mode"], "safe_hold")


if __name__ == "__main__":
    unittest.main()
