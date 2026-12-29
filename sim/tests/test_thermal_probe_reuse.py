"""Native thermal probes may only reuse exact inputs within the same timestep."""

import numpy as np
import pytest
from scipy import optimize

from sim import rust_spacecraft_backend
from sim.spacecraft_resources import SpacecraftResources
from sim.spacecraft_resources.entry import demo_specs


def test_material_probe_reuses_exact_temperature_only_within_one_solve(monkeypatch):
    network = SpacecraftResources.from_specs(
        {
            "numeric_backend": "rust",
            "aero": {"drag_area_m2": 2.0, "cd": 0.9, "cl": 1.0, "nose_radius_m": 0.5},
            "thermal": demo_specs(),
        },
        dynamics={"aerodynamic_heating": {"enabled": True}, "orbit": {"drag": True}},
    ).network
    native = rust_spacecraft_backend.thermal_material_balance
    root = optimize.root
    probes = []

    def counted(previous, temperature, *args):
        probes.append(temperature.copy())
        return native(previous, temperature, *args)

    def inspect(residual, initial, **kwargs):
        assert len(probes) == 1  # Initial slope is already available.
        trial = initial.copy()
        original = residual(trial)
        np.testing.assert_array_equal(residual(trial.copy()), original)
        assert len(probes) == 1
        trial[0] = np.nextafter(trial[0], np.inf)
        residual(trial)
        assert len(probes) == 2
        np.testing.assert_array_equal(probes[-1], trial)
        return root(residual, initial, **kwargs)

    monkeypatch.setattr(rust_spacecraft_backend, "thermal_material_balance", counted)
    monkeypatch.setattr(optimize, "root", inspect)
    initial = network.initial.copy()
    for watts in (75.0, 90.0):
        probes.clear()
        temperature, capacity, laplacian = network._advance_temperatures(
            initial, np.full_like(initial, watts), 0.5, 0.5
        )
        # Re-evaluate the accepted probe from scratch for all evidence fields.
        terms = native(
            initial,
            temperature,
            np.full_like(initial, watts),
            capacity,
            laplacian,
            network.emission,
            network.materials.capacity(network.capacity, initial, initial),
            network.materials.laplacian(network.laplacian, initial),
            0.5,
        )
        for observed, expected in zip(network._last_native_terms, (*terms[1:4], terms[5]), strict=True):
            np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("temperature", [300.0, np.inf], "inputs must be finite"),
        ("initial_laplacian", [[0.0, 0.0], [0.0, np.nan]], "inputs must be finite"),
        ("capacity", [1.0, -0.0], "capacities must be positive"),
        ("initial_capacity", [-1.0, 1.0], "capacities must be positive"),
        ("emission", [0.0, -1e-16], "emission nonnegative"),
        ("incoming", [], "one value per node"),
    ],
)
def test_material_balance_checks_all_probe_inputs(monkeypatch, field, value, message):
    def unexpected_extension():
        pytest.fail("Invalid material inputs reached the native interface")

    monkeypatch.setattr(rust_spacecraft_backend, "_extension", unexpected_extension)
    args = dict(
        previous=[300.0, 300.0],
        temperature=[300.0, 300.0],
        incoming=[0.0, 0.0],
        capacity=[1.0, 1.0],
        laplacian=np.zeros((2, 2)),
        emission=[0.0, 0.0],
        initial_capacity=[1.0, 1.0],
        initial_laplacian=np.zeros((2, 2)),
        dt_s=1.0,
    )
    args[field] = value
    with pytest.raises(ValueError, match=message):
        rust_spacecraft_backend.thermal_material_balance(**args)


def _joint_network(backend="rust", *, varying_cp=False):
    table = [{"temperature_k": t, "value": v} for t, v in ((200, 0.9), (300, 8.4), (400, 13.2))]
    # Mixed constant and tabulated conductivities, plus an explicit link in
    # the base matrix. Deliberately interleave neighbors of the same node.
    spec = {
        "materials": {
            "plate": {"specific_heat_j_kg_k": 230, "conductivity_w_m_k": table},
            "core": {"specific_heat_j_kg_k": 370, "conductivity_w_m_k": 5.2},
        },
        "nodes": [
            {"id": name, "material": "core" if i == 3 else "plate", "mass_kg": 1, "initial_temperature_k": 298 + i}
            for i, name in enumerate("abcdef")
        ],
        "links": [
            {"from": a, "to": b, "area_m2": 0.11, "from_distance_m": 0.13, "to_distance_m": 0.15}
            for a, b in ("bc", "da", "ab", "cf", "ea", "ac", "df", "eb")
        ] + [{"from": "a", "to": "f", "conductance_w_k": 0.7}],
    }
    if varying_cp:
        spec["materials"]["core"]["specific_heat_j_kg_k"] = [
            {"temperature_k": t, "value": cp} for t, cp in ((200, 240), (300, 370), (400, 440))
        ]
    return SpacecraftResources.from_specs(
        {"numeric_backend": backend, "thermal": {"enabled": True, "network": spec}}
    ).network


def test_material_probe_replays_all_incident_rows_bitwise():
    from sim.spacecraft_resources import materials

    network = _joint_network()
    response, base = network.materials, network.laplacian
    evaluate = materials._laplacian_probes(response, base)
    trial = network.initial.copy()
    # Reuse and mutate both the solver buffer and each returned matrix.
    for indices in ([], [2], [0], [1, 2, 3], [5], [4, 5], [0, 1, 2, 3, 4, 5]):
        trial[indices] += 1.375
        observed = evaluate(trial)
        assert observed.tobytes() == response.laplacian(base, trial).tobytes()
        observed.fill(np.nan)
        trial[0] = np.nextafter(trial[0], np.inf)
        assert evaluate(trial).tobytes() == response.laplacian(base, trial).tobytes()


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("varying_cp", [True, False])
def test_material_probe_matches_full_assembly_across_solves(monkeypatch, backend, varying_cp):
    network = _joint_network(backend, varying_cp=varying_cp)
    control = _joint_network(backend, varying_cp=varying_cp)
    original = control.materials.laplacian
    calls = []

    def reference(base, temperature):
        calls.append(temperature.copy())
        return original(base, temperature)

    monkeypatch.setattr(control.materials, "laplacian", reference)
    monkeypatch.setattr(control.materials, "capacity", control.materials.capacity)
    for resistance in (0.02, 0.5):
        calls.clear()
        for owner in (network, control):
            owner.materials.interfaces[1][-1]["contact_resistance_k_w"] = resistance
            owner.materials.components[0][4].constant += 1.5
        args = (network.initial.copy(), np.arange(6, dtype=float), 0.25, 0.25)
        observed = network._advance_temperatures(*args) + (network._last_native_terms or ())
        expected = control._advance_temperatures(*args) + (control._last_native_terms or ())
        assert len(calls) > 2
        for actual, wanted in zip(observed, expected, strict=True):
            assert np.asarray(actual).tobytes() == np.asarray(wanted).tobytes()


def test_material_probe_evaluates_only_changed_interfaces(monkeypatch):
    from sim.spacecraft_resources import materials

    network = _joint_network()
    evaluate = materials._laplacian_probes(network.materials, network.laplacian)
    trial = network.initial.copy()
    evaluate(trial)
    original = materials._conductance
    calls = []

    def counted(interface, temperature, cache):
        calls.append(interface[:2])
        return original(interface, temperature, cache)

    monkeypatch.setattr(materials, "_conductance", counted)
    trial[3] += 0.7  # This material has constant conductivity.
    evaluate(trial)
    assert not calls
    trial[0] = np.nextafter(trial[0], np.inf)
    evaluate(trial)
    assert calls == [(3, 0), (0, 1), (4, 0), (0, 2)]


@pytest.mark.parametrize("hook", ["capacity", "mean", "at", "subclass"])
def test_material_probe_honors_custom_capacity_errors(monkeypatch, hook):
    from sim.spacecraft_resources.materials import Property

    network = _joint_network("python")
    response = network.materials
    cp = response.components[0][4]
    active = False

    def checked(*args, **kwargs):
        if active:
            raise ValueError("custom capacity domain")
        return original(*args, **kwargs)

    if hook == "subclass":
        class CustomHeat(Property):
            def mean(self, start, end):
                if active:
                    raise ValueError("custom capacity domain")
                return super().mean(start, end)

        index, name, material, mass, _, k = response.components[0]
        response.components[0] = index, name, material, mass, CustomHeat(cp.constant), k
    else:
        owner = response if hook == "capacity" else cp
        original = getattr(owner, hook)
        monkeypatch.setattr(owner, hook, checked)

    def probe(residual, initial, **kwargs):
        nonlocal active
        active = True
        residual(initial + 1)
        pytest.fail("A custom heat capacity was skipped")

    monkeypatch.setattr(optimize, "root", probe)
    with pytest.raises(ValueError, match="custom capacity domain"):
        network._advance_temperatures(network.initial.copy(), np.ones(6), 0.25, 0.25)


@pytest.mark.parametrize("hook", ["instance", "class", "interface"])
def test_material_probe_honors_conductivity_overrides(monkeypatch, hook):
    from sim.spacecraft_resources import materials

    network = _joint_network()
    response = network.materials
    if hook == "interface":
        # One interface has a different property for the same node.
        a, b, ka, _, link = response.interfaces[1]
        response.interfaces[1] = a, b, ka, materials.Property(18.5), link
        evaluate = materials._laplacian_probes(response, network.laplacian)
        assert evaluate(network.initial).tobytes() == response.laplacian(network.laplacian, network.initial).tobytes()
        return

    owner = response.components[0][-1] if hook == "instance" else materials.Property
    original = owner.at
    active = False

    def checked(*args):
        if active:
            raise ValueError("custom conductivity domain")
        return original(*args)

    monkeypatch.setattr(owner, "at", checked)
    evaluate = materials._laplacian_probes(response, network.laplacian)
    evaluate(network.initial)
    active = True
    with pytest.raises(ValueError, match="custom conductivity domain"):
        evaluate(network.initial.copy())


def test_material_probe_preserves_overflow_behavior():
    from sim.spacecraft_resources import materials

    network = _joint_network()
    response = network.materials
    for a, b, _, _, link in response.interfaces:
        if 0 in (a, b):
            link.update(from_distance_m=1e-307, to_distance_m=1e-307, area_m2=2.5 if 3 in (a, b) else 7.0)
    evaluate = materials._laplacian_probes(response, network.laplacian)
    trial = np.full(6, 200.0)
    assert np.isfinite(evaluate(trial)).all()
    trial[0] = 400.0
    with np.errstate(over="raise"):
        with pytest.raises(FloatingPointError) as direct:
            response.laplacian(network.laplacian, trial)
        with pytest.raises(FloatingPointError) as sparse:
            evaluate(trial)
    assert str(sparse.value) == str(direct.value)
    with np.errstate(over="warn"), pytest.warns(RuntimeWarning, match="overflow") as warnings:
        assert np.isinf(evaluate(trial)[0, 0])
    assert len(warnings) == 1
    dense = materials._laplacian_probes(response, network.laplacian)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError) as assembled:
        dense(trial)
    assert str(assembled.value) == str(direct.value)


def test_material_prepared_balance_mutations_and_wire_order(monkeypatch):
    backend = rust_spacecraft_backend
    previous = np.array([[300.0, 0.0], [291.0, 0.0]])[:, 0]
    trial = np.array([[292.0, 302.0]])[:, ::-1]
    incoming = np.array([7.0, -0.0])
    emission = np.array([0.0, 1e-9])
    initial_capacity = np.array([100.0, 150.0])
    capacity = initial_capacity.copy()
    initial = np.arange(8.0).reshape(2, 4)[:, ::2]
    matrix = np.asfortranarray([[1.0, -1.0], [-3.0, 3.0]])
    _, evaluate = backend._thermal_material_probes(
        previous, incoming, emission, initial_capacity, initial, 0.25, private_matrix=True
    )

    def compare():
        observed = evaluate(trial, capacity, matrix, emission)
        expected = backend.thermal_material_balance(
            previous, trial, incoming, capacity, matrix, emission, initial_capacity, initial, 0.25
        )
        for actual, wanted in zip(observed, expected, strict=True):
            assert np.asarray(actual).tobytes() == np.asarray(wanted).tobytes()
        assert all(row.flags.owndata and row.flags.writeable for row in observed[:-1])
        observed[0].fill(np.nan)

    compare()
    for vector in (previous, incoming, emission, initial_capacity, capacity, trial, matrix):
        saved = vector.flat[0]
        vector.flat[0] += 1.25
        compare()
        vector.flat[0] = saved
    trial = trial.astype(">f8")
    compare()

    def unexpected_extension():
        pytest.fail("Invalid probe reached the extension")

    monkeypatch.setattr(backend, "_extension", unexpected_extension)
    trial = trial.astype(float)
    for vector in (previous, incoming, emission, initial_capacity, capacity, trial, matrix):
        saved = vector.flat[0]
        vector.flat[0] = np.nan
        with pytest.raises(ValueError, match="inputs must be finite"):
            evaluate(trial, capacity, matrix, emission)
        vector.flat[0] = saved
    with pytest.raises(ValueError, match="Laplacians must have shape"):
        evaluate(trial, capacity, matrix.ravel(), emission)


@pytest.mark.parametrize("invalid", [-0.0, -1.0, np.inf, np.nan])
def test_variable_capacity_rejected_before_native_call(monkeypatch, invalid):
    backend = rust_spacecraft_backend
    initial = np.array([300.0, 290.0])
    capacity = np.array([10.0, 20.0])
    emission = np.zeros(2)
    _, evaluate = backend._thermal_material_probes(
        initial, np.ones(2), emission, capacity, np.eye(2), 1.0, private_matrix=True
    )

    def unexpected_extension():
        pytest.fail("Invalid temperature-dependent capacity reached the native interface")

    monkeypatch.setattr(backend, "_extension", unexpected_extension)
    error = "capacities must be positive" if np.isfinite(invalid) else "inputs must be finite"
    with pytest.raises(ValueError, match=error):
        evaluate(initial, np.array([invalid, 20.0]), np.eye(2), emission)


def test_variable_capacity_keeps_public_balance_hook(monkeypatch):
    backend = rust_spacecraft_backend
    network = _joint_network(varying_cp=True)
    original = backend.thermal_material_balance
    calls = []

    def record(previous, temperature, incoming, capacity, *args):
        calls.append(capacity.copy())
        return original(previous, temperature, incoming, capacity, *args)

    monkeypatch.setattr(backend, "thermal_material_balance", record)
    network._advance_temperatures(network.initial.copy(), np.full(6, 10.0), 0.25, 0.25)
    assert any(not np.array_equal(row, calls[0]) for row in calls[1:])


def test_material_prepared_balance_checks_each_native_result(monkeypatch):
    from types import SimpleNamespace

    backend = rust_spacecraft_backend
    initial = np.array([300.0, 290.0])
    capacity = np.array([10.0, 20.0])
    emission = np.zeros(2)
    matrix = np.eye(2)
    _, evaluate = backend._thermal_material_probes(
        initial, np.ones(2), emission, capacity, matrix.copy(), 1.0, private_matrix=True
    )
    extension = SimpleNamespace()
    monkeypatch.setattr(backend, "_extension", lambda: extension)
    with pytest.raises(RuntimeError, match="does not provide variable thermal balance"):
        evaluate(initial, capacity, matrix, emission)
    extension.resource_thermal_balance_bytes = lambda *args: np.full(11, np.nan, dtype="<f8").tobytes()
    with pytest.raises(RuntimeError, match="returned an invalid result"):
        evaluate(initial, capacity, matrix, emission)


@pytest.mark.parametrize("varying_cp", [False, True])
def test_material_preparation_bypasses_borrowed_matrices(monkeypatch, varying_cp):
    network = _joint_network(varying_cp=varying_cp)
    response = network.materials
    original = response.laplacian
    shared = original(network.laplacian, network.initial)
    modified = False

    def borrowed(base, temperature):
        return original(base, temperature) if modified else shared

    def probe(residual, initial, **kwargs):
        nonlocal modified
        shared[0, 0] = np.nan
        modified = True
        residual(initial + 1)
        pytest.fail("A borrowed initial Laplacian was treated as private")

    monkeypatch.setattr(response, "laplacian", borrowed)
    monkeypatch.setattr(optimize, "root", probe)
    with pytest.raises(ValueError, match="inputs must be finite"):
        network._advance_temperatures(network.initial.copy(), np.ones(6), 0.25, 0.25)


@pytest.mark.skipif(not np.little_endian, reason="Big-endian hosts use the ordinary packing path")
@pytest.mark.parametrize("varying_cp", [False, True])
def test_material_reuses_private_matrix_bytes_only_within_a_solve(monkeypatch, varying_cp):
    from types import SimpleNamespace

    backend = rust_spacecraft_backend
    kernel = backend._extension().resource_thermal_balance_bytes
    packets = []

    def record(*args):
        packets.append(args[7])
        return kernel(*args)

    extension = SimpleNamespace(resource_thermal_balance_bytes=record)
    monkeypatch.setattr(backend, "_extension", lambda: extension)
    network = _joint_network(varying_cp=varying_cp)
    previous_packet = None
    for watts in (1.0, 2.0):
        packets.clear()
        network._advance_temperatures(network.initial.copy(), np.full(6, watts), 0.25, 0.25)
        assert len(packets) > 2
        assert all(packet is packets[1] for packet in packets[2:])
        assert packets[1] is not previous_packet
        previous_packet = packets[1]


@pytest.mark.parametrize("override", ["capacity", "laplacian"])
def test_material_callbacks_can_change_each_others_inputs(monkeypatch, override):
    network = _joint_network()
    response = network.materials
    capacity, laplacian = response.capacity, response.laplacian
    previous = network.initial.copy()
    incoming = np.ones_like(previous)
    initial_capacity = capacity(network.capacity, previous, previous)
    initial_matrix = laplacian(network.laplacian, previous)
    native = rust_spacecraft_backend.thermal_material_balance

    def change_heat(base, temperature):
        response.components[0][4].constant = 375.0
        return laplacian(base, temperature)

    def change_link(base, start, end, *, cache=None):
        if end[0] != start[0]:
            # Node a is perturbed, but the modified link joins b and c.
            response.interfaces[0][-1]["contact_resistance_k_w"] = 0.5
        return capacity(base, start, end, cache=cache)

    root = optimize.root

    def inspect(residual, initial, **kwargs):
        trial = initial.copy()
        trial[0] += 0.5
        observed = residual(trial)
        expected = native(
            previous, trial, incoming, capacity(network.capacity, previous, trial),
            laplacian(network.laplacian, trial), network.emission,
            initial_capacity, initial_matrix, 0.25,
        )
        np.testing.assert_array_equal(observed, expected[0] / expected[4])
        return root(residual, initial, **kwargs)

    monkeypatch.setattr(response, override, change_heat if override == "laplacian" else change_link)
    monkeypatch.setattr(optimize, "root", inspect)
    network._advance_temperatures(previous, incoming, 0.25, 0.25)


def _capacity_network(backend="rust"):
    table = [{"temperature_k": t, "value": cp} for t, cp in ((250, 700), (295, 770), (305, 730), (350, 850))]
    spec = {
        "materials": {
            "plate": {"specific_heat_j_kg_k": table, "conductivity_w_m_k": 2},
            "bond": {"specific_heat_j_kg_k": 510, "conductivity_w_m_k": 1},
        },
        "nodes": [
            {
                "id": f"n{i}", "material": "plate" if i % 3 else "bond",
                "mass_kg": 0.25, "initial_temperature_k": 294.9 + (i % 4) * 0.1,
            }
            for i in range(40)
        ],
    }
    return SpacecraftResources.from_specs(
        {"numeric_backend": backend, "thermal": {"enabled": True, "network": spec}}
    ).network


def test_sparse_capacity_matches_pair_cache_with_reused_buffers(monkeypatch):
    from sim.spacecraft_resources.materials import _capacity_probes

    network = _capacity_network()
    response, base = network.materials, network.capacity
    start = network.initial.copy()
    end = np.repeat(start, 2)[::2]
    cache, reference = {}, {}
    initial = response.capacity(base, start, start, cache=cache)
    evaluate = _capacity_probes(response, start, initial, cache)
    initial.fill(np.nan)

    def check():
        observed = evaluate(response, base, start, end)
        expected = response.capacity(base, start, end, cache=reference)
        assert observed.tobytes() == expected.tobytes()
        assert cache == reference
        observed.fill(np.nan)

    check()
    end[1] = np.nextafter(end[1], np.inf)
    check()
    start[2], end[2] = 335.0, 265.0
    check()
    end[:] += 15.0
    check()
    # Install a late owner hook after successful sparse probes.
    original = response.capacity
    calls = []

    def traced(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(response, "capacity", traced)
    evaluate(response, base, start, end)
    assert calls


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_tabulated_capacity_solves_match_full_loop(monkeypatch, backend):
    network = _capacity_network(backend)
    control = _capacity_network(backend)
    monkeypatch.setattr(control.materials, "capacity", control.materials.capacity)
    for watts in (50.0, -25.0):
        args = network.initial.copy(), np.full(40, watts), 1.0, 1.0
        actual = network._advance_temperatures(*args) + (network._last_native_terms or ())
        expected = control._advance_temperatures(*args) + (control._last_native_terms or ())
        for observed, reference in zip(actual, expected, strict=True):
            assert np.asarray(observed).tobytes() == np.asarray(reference).tobytes()


def test_capacity_probe_notices_reordered_components(monkeypatch):
    network = _capacity_network()
    response = network.materials
    native = rust_spacecraft_backend.thermal_material_balance
    calls = []

    def reorder(previous, temperature, incoming, capacity, *args):
        calls.append(capacity.copy())
        if len(calls) == 1:
            response.components.reverse()
        else:
            expected = response.capacity(network.capacity, previous, temperature)
            np.testing.assert_array_equal(capacity, expected)
        return native(previous, temperature, incoming, capacity, *args)

    monkeypatch.setattr(rust_spacecraft_backend, "thermal_material_balance", reorder)
    network._advance_temperatures(network.initial.copy(), np.ones(40), 0.25, 0.25)
    assert any(row[1] != calls[0][1] for row in calls[1:])
