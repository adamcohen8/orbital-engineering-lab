"""Fixed-epoch derivative, local transport and replay controls for both Rust wheels."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sim import rust_ogp_backend
from sim.data_io.catalog import encode_catalog, parse_catalog
from sim.dynamics.orbit import OGPSensitivities, ogp_sensitivity_teme
from sim.dynamics.orbit.ogp_sensitivity import FIELDS
from sim.dynamics.orbit.ogp_sensitivity_cli import evaluate, main
from sim.dynamics.orbit.tle import parse_tle_lines

SPEC = json.loads(
    (Path(__file__).resolve().parents[2] / "rust/oel-orbit/benchmarks/ogp_differential_v1.json").read_text()
)
P = parse_tle_lines(*SPEC["controls"]["leo"])
S = np.array(SPEC["input_scales"])
Y = np.array(SPEC["output_scales"])
SIGMA = np.array([1e-6, 1e-7, 1e-5, 1e-5, 1e-5, 1e-5, 1e-6])
COV = np.outer(SIGMA, SIGMA) * 0.4 ** np.abs(np.subtract.outer(np.arange(7), np.arange(7)))


@pytest.fixture
def context():
    try:
        return OGPSensitivities(P)
    except RuntimeError as exc:
        if "unavailable" in str(exc) or "requires the optional" in str(exc) or "require a current" in str(exc):
            pytest.skip(str(exc))
        raise


def scalar(p, t):
    r, v = rust_ogp_backend.RustOGPContext(p).propagate(t)
    return np.concatenate((r, v))


def shift(p, d):
    return replace(p, **{k: getattr(p, k) + x for k, x in zip(FIELDS, d)})


def check_steps(ref, fn):
    previous = False
    for h in SPEC["budgets"]["central_steps"]:
        # Centered five-point stencil resolves small accelerations where
        # ordinary two-point truncation and subtraction noise overlap.
        diff = (8 * (fn(h) - fn(-h)) - (fn(2 * h) - fn(-2 * h))) / (12 * h)
        ok = np.all(np.abs(ref - diff) <= 1e-8 + 1e-5 * np.abs(ref))
        if ok and previous:
            return
        previous = ok
    pytest.fail(f"No stable central differences for {ref}")


@pytest.mark.parametrize("name", ["leo", "vanguard"])
@pytest.mark.parametrize("t", [-720.0, 0.0, 60.0, 1440.0])
def test_time_and_loss_products(context, name, t):
    p = parse_tle_lines(*SPEC["controls"][name])
    x = OGPSensitivities(p)
    row = ogp_sensitivity_teme(p, t)
    assert row["input_axes"] == SPEC["input_axes"] and row["output_axes"] == SPEC["output_axes"]
    assert row["time_coordinate"] == SPEC["time_coordinate"] and row["frame"] == "TEME"
    assert row["input_scales"] == SPEC["input_scales"] and row["output_scales"] == SPEC["output_scales"]
    assert row["epoch_jd_utc"] == p.epoch_jd_utc and row["validity"] == "Smooth"
    assert row["trace"]["converged"] and row["state"] == scalar(p, t).tolist()
    J = np.array(row["jacobian"])
    assert J.shape == (6, 7)
    check_steps(np.array(row["time_partial_per_min"]) / Y, lambda h: scalar(p, t + h) / Y)
    d = S * np.array([0.5, -0.1, 0.4, -0.7, 0.8, 0.6, -0.1])
    # Nonlinear loss with a fixed target, in scaled TEME coordinates.
    target = scalar(p, t) / Y - np.array([1.0, -2.0, 0.7, -0.1, 0.4, 0.9])
    gradient = (scalar(p, t) / Y - target) / Y
    chosen = [6, 1, 3]
    product = x.sample(t, columns=[row["input_axes"][k] for k in chosen], direction=d, loss_gradient=gradient)
    np.testing.assert_array_equal(product["jacobian"], J[:, chosen])
    np.testing.assert_allclose(product["directional"], J @ d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(product["loss_partials"], gradient @ J, rtol=1e-12, atol=1e-12)
    check_steps(np.array(product["directional"]) / Y, lambda h: scalar(shift(p, h * d), t) / Y)

    def loss(h):
        error = scalar(shift(p, h * d), t) / Y - target
        return 0.5 * (error @ error)

    check_steps(np.dot(product["loss_partials"], d), loss)


def test_unavailable_and_invalid_inputs(context):
    deep = parse_tle_lines(*SPEC["controls"]["geo"])
    for p, probes, reason in [(deep, [P], "ProbeChangedBranch"), (P, [deep], "ProbeChangedBranch")]:
        s = ogp_sensitivity_teme(p, 60, probes=probes, direction=S, loss_gradient=Y)
        if p == deep and s["reason"] == "DeepSpace":  # Legacy wheel
            assert s["jacobian"] is None
            continue
        assert s["reason"] == reason and s["state"] == scalar(p, 60).tolist()
        assert all(s[k] is None for k in ("jacobian", "time_partial_per_min", "directional", "loss_partials"))
    for kwargs in (
        dict(direction=[1] * 6),
        dict(loss_gradient=[np.nan] * 6),
        dict(columns=[]),
        dict(columns=["epoch"]),
        dict(columns=["raan_deg"] * 2),
    ):
        with pytest.raises(ValueError):
            context.sample(0, **kwargs)
    with pytest.raises(ValueError):
        context.sample(np.inf)
    with pytest.raises(ValueError):
        context.sample(0, loss_gradient=[1e308] * 6)


def test_transport_preserves_joint_information(context):
    c = context.covariance_input(COV, source_id="correlated-control")
    joint = context.transport(c, 0, 60)
    j0, j1 = [np.array(context.sample(t)["jacobian"]) for t in [0, 60]]
    expected = np.vstack((j0, j1)) @ COV @ np.vstack((j0, j1)).T
    assert joint["input_rank"] == 7 and joint["rank"] <= 7 and not joint["calibrated"]
    assert joint["source_id"] == c["source_id"]
    np.testing.assert_allclose(joint["joint"], expected, rtol=1e-10, atol=1e-22)
    np.testing.assert_allclose(joint["cross"], j0 @ COV @ j1.T, rtol=1e-10, atol=1e-22)
    np.testing.assert_allclose(context.transport(c, 60)["joint"], expected[6:, 6:], rtol=1e-10, atol=1e-22)
    assert np.linalg.eigvalsh(joint["joint"]).min() > -1e-18
    rank_one = context.covariance_input(np.outer(SIGMA, SIGMA), source_id="shared")
    assert context.transport(rank_one, 0, 60)["rank"] == 1
    zero = context.covariance_input(np.zeros((7, 7)), source_id="zero")
    assert context.transport(zero, 0)["rank"] == 0


def test_transport_keeps_fixed_axes_deterministic(context):
    jac = np.vstack([context.sample(t)["jacobian"] for t in (0, 60)])
    for fixed in range(7):
        cov = COV * 2.0**-24
        cov[fixed, :] = cov[:, fixed] = 0.0
        packet = context.covariance_input(cov, source_id="fixed-axis")
        joint = context.transport(packet, 0, 60)
        assert joint["rank"] <= joint["input_rank"] == 6
        np.testing.assert_allclose(joint["joint"], jac @ cov @ jac.T, rtol=1e-10, atol=1e-30)


def test_refuse_covariance_and_basis_mismatches(context):
    packet = context.covariance_input(COV, source_id="fixture")
    for k, bad in [
        ("basis", "equinoctial"),
        ("input_units", ["rad"] * 7),
        ("input_axes", list(reversed(packet["input_axes"]))),
        ("epoch_jd_utc", 1.0),
        ("center", [0] * 7),
        ("frame", "GCRF"),
        ("schema", "v2"),
    ]:
        with pytest.raises(ValueError, match="Incompatible"):
            context.transport(dict(packet, **{k: bad}), 0)
    for bad in (np.eye(6), np.triu(COV), -COV, COV - np.diag(COV.diagonal()), COV * np.nan):
        with pytest.raises(ValueError):
            context.transport(dict(packet, matrix=bad), 0)
    with pytest.raises(ValueError):
        context.transport(None, 0)
    with pytest.raises(ValueError, match="Nonlinear"):
        context.transport(dict(packet, matrix=COV * 1e6), 10080)
    edge = OGPSensitivities(replace(P, eccentricity=0.00010001))
    with pytest.raises(ValueError, match="ProbeChangedBranch"):
        edge.transport(edge.covariance_input(COV, source_id="edge"), 0)


def test_fixed_drag_transition_and_refusal(context):
    np.testing.assert_allclose(context.state_transition(0, 0)["matrix"], np.eye(6), atol=1e-9, rtol=0)
    phi = np.array(context.state_transition(0, 60)["matrix"])
    for d in np.diag(S)[:6]:

        def delta(t, h, d=d):
            return scalar(shift(P, h * d), t) - scalar(shift(P, -h * d), t)

        # Independent Cartesian perturbations produced by ordinary propagation.
        h = 1e-4
        actual = delta(60, h)
        assert np.linalg.norm((phi @ delta(0, h) - actual) / Y) <= 1e-5 * np.linalg.norm(actual / Y)
    for i in (0.0, 1e-9):
        with pytest.raises(ValueError, match="Singular"):
            OGPSensitivities(replace(P, inclination_deg=i)).state_transition(0, 60)


@pytest.mark.parametrize("fmt", ["tle", "omm-kvn", "omm-xml", "gp-json"])
def test_local_replay(context, tmp_path, fmt):
    src = tmp_path / "record"
    text = "\n".join(SPEC["controls"]["leo"])
    src.write_bytes(text.encode() if fmt == "tle" else encode_catalog(parse_catalog(text, format="tle"), format=fmt))
    output = tmp_path / "first.json"
    repeat = tmp_path / "repeat.json"
    cov = tmp_path / "cov.json"
    cov.write_text(json.dumps(context.covariance_input(COV, source_id="test")))
    main(
        [
            "--format",
            fmt,
            "--input",
            str(src),
            "--minutes",
            "60",
            "--columns",
            "raan_deg",
            "--reference-min",
            "0",
            "--covariance",
            str(cov),
            "--output",
            str(output),
        ]
    )
    packet = json.loads(output.read_text())
    assert packet["sample"] == context.sample(60, columns=["raan_deg"])
    assert packet["covariance"]["source_id"] == "test"
    assert packet["transition"]["fixed_bstar"] == P.bstar
    src.unlink()
    cov.unlink()
    main(["--replay", str(output), "--output", str(repeat)])
    assert repeat.read_bytes() == output.read_bytes()
    with pytest.raises(SystemExit):
        main(["--replay", str(output), "--output", str(repeat)])
    with pytest.raises(ValueError):
        evaluate(dict(packet["request"], schema="unknown"))


@pytest.mark.parametrize("case", ["geo", "molniya"])
def test_deep_space_products_and_step_edges(context, case):
    p = parse_tle_lines(*SPEC["controls"][case])
    deep = OGPSensitivities(p)
    if deep.sample(0)["reason"] == "DeepSpace":
        pytest.skip("Legacy sensitivity wheel")
    direction = S * np.array([0.3, -0.2, 0.8, -0.7, 0.6, -0.9, 0.9])
    gradient = np.array([0.15, 0.2, -0.4, 0.8, -0.3, 0.7]) / Y
    for t in (-720.0, 720.0, 60.0, 1440.0, -60.0):
        row = deep.sample(t, direction=direction, loss_gradient=gradient)
        assert row["trace"]["resonance"] == ("Synchronous" if case == "geo" else "HalfDay")
        assert row["trace"]["resonance_step_boundary"] == (t % 720 == 0)
        assert (row["time_partial_per_min"] is None) == (t % 720 == 0)
        if t % 720:
            check_steps(np.array(row["time_partial_per_min"]) / Y, lambda h, t=t: scalar(p, t + h) / Y)
        check_steps(np.array(row["directional"]) / Y, lambda h, t=t: scalar(shift(p, h * direction), t) / Y)
        j = np.array(row["jacobian"])
        np.testing.assert_allclose(row["loss_partials"], gradient @ j, rtol=1.0e-11, atol=1.0e-10)
    packet = deep.covariance_input(COV, source_id="test")
    result = deep.transport(packet, 0.0, 1440.0)
    initial = np.array(deep.sample(0.0)["jacobian"])
    end = np.array(deep.sample(1440.0)["jacobian"])
    np.testing.assert_allclose(result["cross"], initial @ COV @ end.T, rtol=1.0e-9, atol=1.0e-18)
    phi = np.array(deep.state_transition(0.0, 1440.0)["matrix"])
    np.testing.assert_allclose(phi @ initial[:, :6], end[:, :6], rtol=1.0e-8, atol=1.0e-8)
    if case == "molniya":
        with pytest.raises(ValueError, match="Nonlinear"):
            deep.transport(deep.covariance_input(COV * 1.0e6, source_id="stress"), 0.0, 1440.0)
