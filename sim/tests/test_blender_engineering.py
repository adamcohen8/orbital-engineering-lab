"""Engineering timelines, native geometry and the standalone reader."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sim.rendering.blender import build_library, nozzle
from sim.review import scene
from sim.review.scene import timeline
from sim.review.scene.analysis_replay import _axes
from sim.review.scene.engineering import _Writer
from sim.tests.test_review_scene import edit
from sim.tests.test_review_scene import run as run

ROOT = Path(__file__).resolve().parents[2]


def test_packet_delivery_and_dropouts(run, tmp_path):
    edit(
        run,
        """INSERT INTO fsw_input_events
      (object_id,packet_source_id,packet_boot_id,packet_sequence,invocation_id,kind,source_time_ns,delivery_time_ns,schema,detail_json)
      VALUES ('a','gnss','boot',0,1,'measurement',0,1500000000,'fixture','{"range_m":12}'),
             ('a','gnss','boot',2,3,'measurement',2000000000,6500000000,'fixture','{"range_m":18}')""",
    )
    s = scene.open_run(run).select(objects=("a", "b"))
    path = tmp_path / "flight.json"
    pin = scene.export_replay(run, path, groups=["flight"], selection=s, required=["fsw_input_events"])
    r = scene.load_replay(path, pin, selection=s)
    name = "fsw_input_events"
    assert not r.history(name, 1.49)
    assert r.at(name, 1.5)[0].age_s(1.5) == 1.5
    assert json.loads(r.at(name, 1.5)[0].data["detail_json"])["range_m"] == 12
    assert not r.at(name, 2.0) and not r.as_of(2.0, max_age_s=1.0)
    clock = timeline.schedule(s, holds={1: 2}, cuts=(2,), max_gap_s=5.0)
    frames = list(r.frames(clock))
    assert [v.data["packet_sequence"] for _, d in frames for v in d[name]] == [0, 2]
    assert all(not d[name] for f, d in frames if f.hold)
    with pytest.raises(ValueError, match="selection"):
        scene.load_replay(path, pin, selection=scene.open_run(run).select(objects=("a",)))
    with pytest.raises(ValueError, match="unavailable"):
        scene.export_replay(run, tmp_path / "bad", groups=["flight"], required=["navigation"])
    assert not (tmp_path / "bad").exists()
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA"):
        scene.load_replay(path, pin, selection=s)


def test_selected_devices_retain_fields_for_overlapping_realizations(run, tmp_path):
    edit(
        run,
        """INSERT INTO actuator_realization (object_id, actuator_id, interval_start_ns, interval_end_ns)
           VALUES ('a','wheel',1000000000,3000000000),
                  ('a','jet',1000000000,2000000000),
                  ('b','wheel',1000000000,2000000000),
                  ('a','wheel',7000000000,8000000000)""",
    )
    edit(
        run,
        """INSERT INTO actuator_device_state (object_id, actuator_id, interval_start_ns, field_name, value_real)
           SELECT object_id, actuator_id, interval_start_ns, 'reading', 42. FROM actuator_realization""",
    )
    selection = scene.open_run(run).select(objects=("a", "b"), window_s=(2.0, 7.0))
    path = tmp_path / "devices.json"
    pin = scene.export_replay(run, path, groups=["devices"], selection=selection)
    replay = scene.load_replay(path, pin, selection=selection)
    (field,) = replay.require("actuator_device_state")
    assert field.data["interval_start_ns"] == 1_000_000_000
    assert replay.devices(2.0, "a")["wheel"]["device"]["reading"]["value"] == 42.
    assert not replay.devices(3.0, "a")


def test_replay_reads_schema_once_and_checks_later_table_units(run, tmp_path, monkeypatch):
    from sim.review import ReviewWorkspace

    calls = 0
    schema = ReviewWorkspace.schema

    def counted(workspace):
        nonlocal calls
        calls += 1
        return schema(workspace)

    monkeypatch.setattr(ReviewWorkspace, "schema", counted)
    groups = ("flight", "devices", "resources")
    first = tmp_path / "first.json"
    pin = scene.export_replay(run, first, groups=groups)
    replay = scene.load_replay(first, pin)
    assert calls == 1
    assert len(replay.require("object_state")) == 6
    assert replay.context["units"]["object_state"]["time_s"] == "s"
    assert replay.missing["spacecraft_resources"] == "Table unavailable in this review"

    sidecar = run / "review" / "schema.json"
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    columns = data["tables"]["actuator_device_state"]["columns"]
    next(c for c in columns if c["name"] == "interval_start_ns")["unit"] = "s"
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    second = tmp_path / "second.json"
    with pytest.raises(ValueError, match=r"actuator_device_state\.interval_start_ns, expected ns"):
        scene.export_replay(run, second, groups=groups)
    assert calls == 2
    assert not second.exists()


def test_clock_boundaries(tmp_path):
    target = tmp_path / "side"
    w = _Writer("a" * 64, (0, 10), dict(clock="UTC elapsed", initial_jd_utc=2451545.0))
    w.add("navigation", 4.0, dict(object_id="A"), epoch=1.0)
    w.add("contact", 5.0, dict(event="touch"))
    w.add("window", 3.0, dict(margin_db=-3.0), end=7.0)
    r = scene.load_replay(target, w.save(target))
    assert r.at("window", 3.0) and not r.at("window", 7.0)
    assert r.as_of(5.0, max_age_s=4.0)["A"][1] == 4.0
    assert not r.as_of(5.01, max_age_s=4.0)
    r.require("window")[0].data.update(margin_db=99.0)
    assert r.at("window", 3.0)[0].data["margin_db"] == -3.0
    assert r.aligned(r) == (0.0, 0.0)
    assert r.aligned(r, event=("contact", "event", "touch")) == (5.0, 5.0)
    with pytest.raises(ValueError):
        r.between("contact", 6, 5)
    w.add("packet", 3, {}, epoch=5)
    with pytest.raises(ValueError, match="clock"):
        w.save(tmp_path / "future")


def test_command_chain_visibility_and_identity(tmp_path):
    w = _Writer("a" * 64, (0, 5), {})
    key = dict(object_id="A", command_source_id="flight", command_boot_id="boot", command_sequence=7)
    for field, value in zip(key, ("B", "backup", "reboot", 8)):
        w.add("actuator_commands", 0, dict(key, **{field: value}))
    w.add("actuator_commands", 1, key)
    w.add("actuator_command_receipts", 4, dict(key, disposition="duplicate"))
    w.add("actuator_command_receipts", 3, dict(key, disposition="accepted"))
    for t in (0, 1, 3, 4):
        w.add("actuator_realization", t, key, end=t + 1)
    w.add("actuator_realization", 4, dict(key, command_sequence=None), end=5)
    path = tmp_path / "commands"
    replay = scene.load_replay(path, w.save(path))
    before, issued, received, duplicate, missing = replay.require("actuator_realization")
    with pytest.raises(ValueError, match="Ambiguous command chain"):
        replay.command_chain(duplicate)
    command, receipt = replay.command_chain(received)
    assert command is replay.require("actuator_commands")[-1]
    assert receipt is replay.require("actuator_command_receipts")[0]
    command.data["command_sequence"] = 8
    assert replay.command_chain(issued) == (command, None)
    assert replay.command_chain(before) == replay.command_chain(missing) == (None, None)


def test_command_chain_respects_history_and_layer_replacement(tmp_path):
    w = _Writer("a" * 64, (0, 3), {})
    key = dict(object_id="A", command_source_id="flight", command_boot_id="boot", command_sequence=7)
    w.add("actuator_commands", 0, key)
    w.add("actuator_realization", 1, key, end=2)
    path = tmp_path / "commands"
    pin = w.save(path)
    replay = scene.load_replay(path, pin)
    interval = replay.require("actuator_realization")[0]
    command = replay.require("actuator_commands")[0]
    assert replay.command_chain(interval)[0] is command
    replay.layers = {k: v for k, v in replay.layers.items() if k != "actuator_commands"}
    assert replay.command_chain(interval) == (None, None)

    replay.__init__(path.read_bytes(), pin, None)
    replacement = replay.require("actuator_commands")[0]
    assert replacement is not command
    assert replay.command_chain(interval)[0] is replacement
    replay.history = lambda name, t: ()
    assert replay.command_chain(interval) == (None, None)

    class FilteredReplay(type(replay)):
        def history(self, name, t):
            return ()

    filtered = FilteredReplay(path.read_bytes(), pin, None)
    assert filtered.command_chain(interval) == (None, None)


@pytest.mark.parametrize("boot", ["boot", ["boot"]])
def test_command_chain_partial_and_structured_payloads(tmp_path, boot):
    w = _Writer("a" * 64, (0, 4), {})
    key = dict(object_id="A", command_source_id="flight", command_boot_id=boot, command_sequence=7)
    w.add("actuator_commands", 0, key)
    w.add("actuator_command_receipts", 0, dict(object_id="B"))
    w.add("actuator_command_receipts", 2, dict(object_id="A"))
    w.add("actuator_realization", 1, key, end=2)
    w.add("actuator_realization", 2, key, end=3)
    path = tmp_path / "partial"
    replay = scene.load_replay(path, w.save(path))
    one, two = replay.require("actuator_realization")
    assert replay.command_chain(one) == (replay.require("actuator_commands")[0], None)
    with pytest.raises(KeyError, match="command_source_id"):
        replay.command_chain(two)


def test_nozzle_and_rejected_pulse(tmp_path):
    mounts = {"ship": {"jet": dict(position_body_m=[0, 0.2, 0])}}
    w = _Writer("b" * 64, (0, 2), dict(mounts=mounts))
    row = dict(
        object_id="ship",
        actuator_id="jet",
        force_frame="body",
        realized_norm_n=0.5,
        realized_force_x_n=0.5,
        realized_force_y_n=0.0,
        realized_force_z_n=0.0,
        device={},
        saturated=True,
    )
    w.add("actuator_realization", 0.0, row, end=1.0)
    w.add("actuator_realization", 1.0, dict(row, realized_norm_n=0.0, realized_force_x_n=0.0), end=2.0)
    w.add("actuator_command_receipts", 1.0, dict(disposition="rejected"))
    p = tmp_path / "nozzle"
    r = scene.load_replay(p, w.save(p))
    jet = nozzle(r, 0, "ship", "jet")
    assert jet["plume"] == (-1.0, 0.0, 0.0) and jet["saturated"]
    np.testing.assert_allclose(np.cross(jet["mount_m"], jet["force_n"]), [0, 0, -0.1])
    assert nozzle(r, 1, "ship", "jet") is None
    assert nozzle(r, 0.1, "ship", "unregistered") is None


def test_crossing_and_isolated_reader(tmp_path):
    problem = json.loads((ROOT / "examples/conjunction/synthetic_crossing.json").read_text())
    path = tmp_path / "crossing"
    pin = scene.export_conjunction(problem, path)
    r = scene.load_replay(path, pin)
    first, second = sorted(r.require("encounter_plane"), key=lambda record: record.key != "baseline")
    assert first.data["miss_distance_km"] < second.data["miss_distance_km"]
    assert first.available_s != first.data["nearest_sample_s"]
    assert np.linalg.norm(first.data["ellipse"][0]) == pytest.approx(0.01414213562373)
    assert len(first.data["ellipsoid_eci"]) == 3
    assert _axes(None, 3) is None
    with pytest.raises(ValueError):
        _axes([[0.0, 2.0], [2.0, 0.0]], 2)
    z = build_library(tmp_path / "blender.zip")
    subprocess.run(
        [
            sys.executable,
            "-IS",
            "-c",
            "import sys;sys.path.insert(0,sys.argv[1]);import oel_blender as b;assert len(b.load_replay(*sys.argv[2:]).require('encounter_plane'))==2",
            str(z),
            str(path),
            pin,
        ],
        check=True,
    )


def test_three_body_slice(tmp_path):
    from sim.dynamics.orbit.cr3bp_research import cr3bp_zero_velocity_grid

    p = tmp_path / "halo"
    pin = scene.export_three_body(
        p,
        system="earth_moon",
        object_id="A",
        times_s=[0.0, 100.0],
        states_rotating_km_s=[[317421.0, 0, 30752.0, 0.0, 0.19845, 0.0], [317421.0, 19.0, 30752.0, 0.0, 0.222, 0.0]],
        reference_time_s=24.0,
        reference_angle_rad=0.4,
        resolution=20,
    )
    r = scene.load_replay(p, pin)
    initial = r.coast_slice(100.0, fixed=True)
    changed = r.coast_slice(100.0)
    assert initial["jacobi"] != changed["jacobi"]
    np.testing.assert_allclose(changed["signed"], cr3bp_zero_velocity_grid(changed["jacobi"], resolution=20)[2])
    with pytest.raises(ValueError):
        r.coast_slice(99.0)


def test_native_engineering(tmp_path):
    executable = os.environ.get("OEL_TEST_BLENDER")
    if not executable:
        pytest.skip("Use an explicitly trusted Blender executable")
    path = tmp_path / "product"
    pin = scene.export_conjunction(
        json.loads((ROOT / "examples/conjunction/synthetic_crossing.json").read_text()), path
    )
    z = build_library(tmp_path / "library.zip")
    script = tmp_path / "native.py"
    script.write_text("""import sys
sys.path.insert(0,sys.argv[-3])
import oel_blender as b
rig=b.EngineeringRig(b.load_replay(*sys.argv[-2:]))
objects=rig.encounter('baseline',sigma=2)
assert len(objects)==3 and objects['uncertainty']['sigma']==2.
assert abs(objects['miss'].data.splines[0].points[1].co.x-19.9211)<.001
assert rig.ellipsoid('baseline')['sigma']==1.
""")
    subprocess.run(
        [
            executable,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
            "--",
            str(z),
            str(path),
            pin,
        ],
        check=True,
        timeout=120,
    )


def test_wheel_bench(tmp_path):
    from sim.actuators.command_bus import ActuatorDemand, DemandMode
    from sim.actuators.physical import ReactionWheelHardware, ReactionWheelTorqueCommand

    wheel = ReactionWheelHardware(
        "wheel",
        axes_body=((1.0, 0.0, 0.0),),
        max_torque_n_m=(0.1,),
        max_momentum_n_m_s=(0.05,),
        inertia_kg_m2=(0.01,),
        max_speed_rad_s=(10.0,),
    )
    pulse = wheel.advance(
        ActuatorDemand("wheel", DemandMode.COMMANDED, None, ReactionWheelTorqueCommand((0.2,))),
        start_time_ns=0,
        end_time_ns=1000000000,
    )
    path = tmp_path / "bench"
    pin = scene.export_actuator_bench([pulse], path, object_id="sat")
    r = scene.load_replay(path, pin)
    assert not r.devices(1.0, "sat")
    row = r.devices(0.0, "sat")["wheel"]
    assert row["saturated"] and row["realized_torque_x_n_m"] == pytest.approx(-0.05)
    assert row["device"]["wheel_0_speed_rad_s"]["value"] == pytest.approx(5.0)
    assert row["device"]["wheel_0_momentum_n_m_s"]["value"] == pytest.approx(0.05)


def test_order_and_omissions(tmp_path):
    p = tmp_path / "replay"
    w = _Writer("a" * 64, (0, 9), dict(clock="simulation seconds"))
    for i in (1.0, 5.0):
        w.add(
            "prediction",
            i,
            dict(
                epoch_s=8.0,
                component="range",
                frame="EME2000",
                units="km",
                time_system="UTC",
                source_id="site",
                model="passive",
                issue_sha256=str(i),
            ),
        )
    w.add("observation", 6.0, dict(withheld=True, value=None), epoch=4.0)
    r = scene.load_replay(p, w.save(p))
    assert not r.forecast_comparison(4.99) and len(r.forecast_comparison(5.0)) == 1
    assert not r.history("observation", 5.0) and r.at("observation", 6.0)[0].data["withheld"]
    with pytest.raises(ValueError):
        r.aligned(r)


@pytest.mark.parametrize("case", ["capture", "mate", "rebound"])
def test_registered_contact_substeps(tmp_path, case):
    from sim.tests.test_docking import _run, _scenario

    root = tmp_path / case
    _, report = _run(_scenario(case, root))
    path = tmp_path / "contact"
    replay = scene.load_replay(path, scene.export_replay(root, path, groups=["docking"]))
    assert replay.anchor("contact", "event", "first_contact") == report["events"][0]["time_s"]
    assert len(replay.require("docking_samples")) > len(replay.require("object_state")) // 2
    assert (
        max(v.data["interface_force_n"] or 0 for v in replay.require("docking_samples"))
        == report["summary"]["peak_sampled_force_n"]
    )
    if case == "mate":
        assert replay.require("docking_samples")[-1].data["normal_load_n"] is None
        assert replay.require("contact")[-1].data["interface_force_n"] is None
    report["samples"][0]["gap_m"] += 0.01
    (root / "docking.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Stale"):
        scene.export_replay(root, tmp_path / "stale", groups=["docking"])


def test_docking_replay_matches_exact_kind_and_time_without_consuming_rows(tmp_path):
    from sim.review.scene.engineering import _docking

    cfg = {"simulator": {"docking": {
        "probe": dict(object_id="A", radius_m=0.2),
        "receiver": dict(object_id="B", radius_m=0.25),
    }}}
    sample = dict(time_s=1., phase="contact", gap_m=0., angle_rad=0., lateral_m=0.,
                  interface_force_n=1., normal_load_n=1.)
    event = dict(sample, event="first_contact")
    report = dict(
        schema_version=1, samples=[sample],
        summary=dict(probe_id="A", receiver_id="B", peak_sampled_force_n=1., model="rigid_ring_and_face.v1"),
        events=[dict(event, time_s=0.), event, event, dict(event, phase="mated", event="hard_mate")],
    )
    (tmp_path / "docking.json").write_text(json.dumps(report))

    def export(first_time, first_kind, *, malformed=False):
        writer = _Writer("a" * 64, (1., 2.), {})
        writer.add("docking_samples", 1., sample.copy())
        writer.add("events", 1., dict(event_type="docking_hard_mate", time_s=1.))
        writer.add("events", first_time, dict(event_type=first_kind, time_s=first_time))
        if malformed:
            # A later malformed row was never inspected after a valid match.
            writer.add("events", 2., {})
        _docking(tmp_path, writer, cfg, ("A", "B"))
        return [r for r in writer.records if r[0] == "contact"]

    rows = export(1., "docking_first_contact")
    assert rows == export(1., "docking_first_contact", malformed=True)
    assert [r[1] for r in rows] == ["1", "2", "3"]
    assert [r[-1]["normal_load_n"] for r in rows] == [1., 1., None]
    with pytest.raises(ValueError, match="Unmatched docking event"):
        export(float(np.nextafter(1., 2.)), "docking_first_contact")
    with pytest.raises(ValueError, match="Unmatched docking event"):
        export(1., "docking_recontact")


def test_resources_ground_and_missing_reception(tmp_path):
    import yaml

    from sim.api import SimulationConfig, SimulationSession

    def case(name, group):
        raw = yaml.safe_load((ROOT / name).read_text())
        raw["outputs"]["output_dir"] = str(tmp_path / group)
        SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
        path = tmp_path / (group + ".json")
        return scene.load_replay(path, scene.export_replay(tmp_path / group, path, groups=[group]))

    heat = case("examples/configs/public_rocket_coupled_resources.yaml", "resources")
    assert any(r.data["status"] == "suspend" and r.data["value"] == 302 for r in heat.at("resource_events", 2))
    load = heat.at("resource_loads", 4)[0].data
    assert load["served_energy_j"] == load["withheld_energy_j"] == 20
    ground = case("configs/ground_segment_demo.yaml", "communications")
    assert not ground.history("ground_segment_packets", 1.99)
    assert ground.at("ground_segment_packets", 2)[0].epoch_s == 0
    assert ground.at("ground_access", 20)[0].data["access"]
    assert not ground.at("ground_segment_contacts", 20)[0].data["tracking"]
    assert not ground.at("link_samples", 20)


def test_forecast_deadlines_and_pins(tmp_path, monkeypatch):
    import runpy

    monkeypatch.chdir(tmp_path)
    f = runpy.run_path(str(ROOT / "examples/tracking_od/forecast_revision.py"))["generate"]()
    revisions = [
        (f[i], f[a], f[i]["sha256"], f[a]["sha256"]) for i, a in [("issued", "assessment"), ("child", "fresh")]
    ]
    p = tmp_path / "forecast"
    r = scene.load_replay(p, scene.export_forecasts(revisions, p))
    assert not r.history("observation", 28859.0) and r.at("observation", 28860.0)
    assert all(x.data["component"] == "range_km" for x in r.require("observation"))
    assert not r.forecast_comparison(r.stop_s)
    original = tmp_path / "original"
    first = scene.load_replay(original, scene.export_forecasts(revisions[:1], original))
    for layer in first.layers:
        assert r.history(layer, 28859.0) == first.history(layer, 28859.0)
    with pytest.raises(ValueError, match="lineage"):
        scene.export_forecasts(revisions[1:], tmp_path / "orphan")


def test_planetary_centers_and_late_release(tmp_path):
    from sim.dynamics.planetary.resources import semantic_digest
    from sim.pro_trajectory_optimization.planetary import load_problem

    problem = load_problem(ROOT / "examples/workflows/planetary_encounters/independent_handoffs.json")
    product = problem.evaluate(problem.initial)
    p = tmp_path / "mission"
    participants = {e["name"]: tuple(e["handoffs"]) for e in product["encounters"]}

    def export(path):
        return scene.export_encounters(
            product, path, expected_sha256=semantic_digest(product), participants=participants
        )

    r = scene.load_replay(p, export(p))
    assert len(r.history("release", 149.0)) == 2 and len(r.history("release", 150.0)) == 4
    assert r.require("encounter")[0].data["center_id"] == 399
    assert r.require("encounter")[-1].data["center_id"] == 499
    packet = product["encounters"][0]["handoffs"]["earth_probe"]
    packet["ephemeris_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="Mixed ephemerides"):
        export(tmp_path / "bad")


@pytest.mark.parametrize("mode", ["framing", "pushbroom", "stripmap", "spotlight"])
def test_independent_targets_are_never_achieved(tmp_path, mode):
    from sim.tests.test_imaging_generalized_coverage import _common, _derive, _history, _source

    request = _common(mode)
    request["points"] = [dict(latitude_deg=3.0, longitude_deg=0.0, point_id="target")]
    result = _derive(_source(_history()), ".", request, tmp_path / "product")
    p = tmp_path / "image"
    r = scene.load_replay(p, scene.export_imaging(result["product_dir"], p))
    assert all(not x.data["achieved"] for x in r.require("footprint"))
