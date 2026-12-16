"""Chronology, restart and joint information checks for pass-to-pass OD."""

import json
from dataclasses import replace

import numpy as np
import pytest

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.estimation.arc_calibration import calibrate_arc
from sim.estimation.arc_process_noise import orbit_arc_prior
from sim.estimation.arc_sequence import ArcPosterior
from sim.estimation.od_dynamics import PlanetaryONP
from sim.estimation.planetary_arc import propagate_arc
from sim.tests.test_planetary_arc import make_layout
from sim.tests.test_planetary_onp import scenario


def _start():
    layout = make_layout()
    names = layout.names + ("station_1", "execution_x")
    mean = np.r_[layout.initial([4000, 0, 0, 0, 3, 0]), 0.0, 0.0]
    prior = np.diag([0.1] * 3 + [1e-6] * 3 + [0.2, 0, 0, 1e-6, 1e-12])
    prior[:-2, :-2] = orbit_arc_prior(layout, prior[:7, :7], np.tile(np.eye(3) * 1e-12, (3, 1, 1)), 120.0)
    return ArcPosterior("probe/Mars/J2000/v1", 100.0, names, mean, prior)


def _pass(start, key, h, offset, *, t=101.0, **extra):
    return dict(
        pass_id=key,
        sample_ids=[f"{key}/{i}" for i in range(len(h))],
        starts_s=[t - 1] * len(h),
        stops_s=[t] * len(h),
        cutoff_s=t,
        names=start.names,
        observed=offset,
        computed=np.zeros(len(h)),
        design=h,
        linearization=start.values,
        sigma=0.003,
        **extra,
    )


def test_sequential_joint_passes_equal_one_fit_with_future_force_and_station_correlation():
    initial = _start()
    rng = np.random.default_rng(174)
    design = rng.normal(size=(30, len(initial.names))) * 0.003 / np.sqrt(initial.covariance.diagonal())
    design[:15, 8] = 0  # Future acceleration only observed through prior correlation
    data = rng.normal(0, 0.003, 30)
    first = initial.condition_pass(**_pass(initial, "A", design[:15], data[:15]))
    assert first.values[8] != 0
    assert first.covariance[6, -2] != 0
    snapshot, digest = first.checkpoint()
    prior = ArcPosterior.restore(
        json.loads(json.dumps(snapshot)), context_id=initial.context_id, expected_digest=digest
    )
    second = prior.condition_pass(**_pass(initial, "B", design[15:], data[15:], t=102.0))
    joint = calibrate_arc(
        initial.names, initial.values, initial.values, initial.covariance, data, np.zeros(30), design, sigma=0.003
    )
    np.testing.assert_allclose(second.values, joint.values, atol=1e-13, rtol=1e-9)
    np.testing.assert_allclose(second.covariance, joint.covariance, atol=1e-25, rtol=2e-8)
    assert second.pass_ids == ("A", "B") and not second.values.flags.writeable
    assert initial.sample_ids == () and first.checkpoint()[1] == digest


def test_onp_advance_carries_station_and_execution_cross_terms_and_retires_interval():
    layout = make_layout()
    initial = _start()
    cfg = scenario_config_from_dict(scenario(duration=240.0))
    model = PlanetaryONP(cfg, "probe", detailed_forces=layout.forces)
    h = propagate_arc(model, layout, initial.values[:-2], np.arange(0.0, 241.0, 20.0))
    design = np.ones((1, len(initial.names)))
    post = initial.condition_pass(**_pass(initial, "A", design, [0.003]))
    keep = [i for i in range(len(initial.names)) if i != 7]
    full = np.eye(len(initial.names))[keep]
    full[:6, :-2] = h.partials_at(90.0)
    nominal = initial.values[keep].copy()
    nominal[:6] = h.state_at(90.0)
    q = np.zeros((len(keep),) * 2)
    q[-2, -2] = 2e-8
    propagated = post.advance_history(
        h, 90.0, linearization=initial.values, retire=[initial.names[7]], process_covariance=q
    )
    np.testing.assert_allclose(propagated.values, nominal + full @ (post.values - initial.values))
    np.testing.assert_allclose(propagated.covariance, full @ post.covariance @ full.T + q, rtol=1e-7, atol=1e-22)
    assert propagated.epoch_s == 190.0 and propagated.names[-2:] == initial.names[-2:]
    assert propagated.covariance[0, -1] != 0
    after = propagated.condition_pass(**_pass(propagated, "B", np.ones((1, len(keep))), [0.001], t=191.0))
    assert after.pass_ids == ("A", "B")
    with pytest.raises(ValueError, match="starting state"):
        post.advance_history(h, 90.0)
    with pytest.raises(ValueError, match="retired"):
        post.advance_history(h, 90.0, retire=["vx"])


def test_restart_and_pass_integrity():
    x = _start()
    with pytest.raises(ValueError):
        replace(x, names=x.names[::-1])
    h = np.ones((1, len(x.names)))
    y = x.condition_pass(**_pass(x, "first", h, [0.001]))
    obj, d = y.checkpoint()
    with pytest.raises(ValueError, match="context"):
        ArcPosterior.restore(obj, context_id="wrong", expected_digest=d)
    obj["values"][0] += 1
    with pytest.raises(ValueError, match="digest"):
        ArcPosterior.restore(obj, context_id=x.context_id, expected_digest=d)
    for changes in [
        dict(pass_id="first"),
        dict(sample_ids=["first/0"]),
        dict(names=x.names[::-1]),
        dict(starts_s=[100.0]),
        dict(stops_s=[103.0]),
        dict(cutoff_s=np.nan),
        dict(starts_s=[102.5]),
    ]:
        with pytest.raises(ValueError):
            y.condition_pass(**(_pass(y, "later", h, [0.01], t=102.0) | changes))
    with pytest.raises(ValueError, match="overlapping"):
        y.advance(
            epoch_s=100.5,
            input_names=y.names,
            output_names=y.names,
            predicted=y.values,
            transition=np.eye(len(y.names)),
        )


def test_correlated_noise_and_robust_weight_failure_leave_source_untouched():
    x = _start()
    h = np.ones((3, len(x.names)))
    kwargs = _pass(x, "A", h, [0, 0, 2.0])
    result = x.condition_pass(**(kwargs | dict(sigma=None, noise_covariance=np.eye(3) * 9e-6 + 1e-6)))
    robust = x.condition_pass(**kwargs, huber_scale=2.5, max_reweights=60)
    assert abs(robust.values[6] - 1) < abs(result.values[6] - 1)
    with pytest.raises(ValueError, match="converge"):
        x.condition_pass(**kwargs, huber_scale=2.5, max_reweights=1)
    assert x.sample_ids == ()


def test_fixed_parameters_stay_deterministic_across_repeated_passes():
    rng = np.random.default_rng(160)
    fixed = [3, 7, 8]
    original = _start()
    root = rng.normal(size=(len(original.names), 9))
    root[fixed] = 0
    prior = replace(original, covariance=root @ root.T)
    for i in range(4):
        design = rng.normal(size=(7, len(prior.names)))
        prior = prior.condition_pass(**_pass(prior, str(i), design, rng.normal(size=7), t=101.0 + i))
        np.testing.assert_array_equal(prior.values[fixed], original.values[fixed])
        np.testing.assert_array_equal(prior.covariance[fixed], 0)
