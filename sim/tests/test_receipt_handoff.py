"""Executable receipt tests using a producer and an empty consumer workspace."""

from __future__ import annotations

import copy
import json
import shutil
import sqlite3
from pathlib import Path

import pytest
import yaml

from sim.receipts import api, core

ROOT = Path(__file__).resolve().parents[2]


def coast(tmp_path):
    study = api.load(ROOT / "configs/acceptance_relative_coast.yaml")
    study["simulator"]["duration_s"] = 30
    study["outputs"]["output_dir"] = str(tmp_path / "producer")
    return study


def test_record_integrity_and_nonrecursive_ancestry():
    from sim.receipts import environment

    env = environment.capture()
    manifest = {"measurements": {"sha256": "0" * 64}}
    data = {"outputs": {"output_dir": "a"}, "simulator": {"duration_s": 1.0}}
    record = core.issue(data, manifest=manifest, reference={}, environment=env)
    record["outputs"]["output_dir"] = "b"
    assert core.check(record, manifest, env)["status"] == "replay"
    record["simulator"]["duration_s"] = 2.0
    assert core.check(record, manifest, env)["status"] == "derived"
    with pytest.raises(ValueError, match="input content"):
        core.check(record, {}, env)
    record["receipt"]["reference"]["correct"] = True
    with pytest.raises(ValueError, match="integrity"):
        core.check(record, manifest, env)
    with pytest.raises(ValueError, match="schema"):
        core.inspect({"receipt": None})
    with pytest.raises(ValueError, match="nonfinite"):
        core.digest({"time": float("nan")})


def test_plain_canonicalizes_finite_float_keys_without_allowing_ambiguity():
    value = {1.0: {10.0: "fractional-key"}}
    assert core.plain(value) == {"1.0": {"10.0": "fractional-key"}}
    with pytest.raises(ValueError, match="ambiguous receipt key"):
        core.plain({1: "integer", "1": "string"})
    with pytest.raises(ValueError, match="nonfinite receipt key"):
        core.plain({float("nan"): "bad"})


def test_plain_serializes_clock_scale_to_yaml_scalar():
    from enum import Enum

    class ClockScale(str, Enum):
        ONBOARD = "onboard"

    normalized = core.plain({"scale": ClockScale.ONBOARD})
    assert yaml.safe_load(yaml.safe_dump(normalized)) == {"scale": "onboard"}


def test_receipt_serialization_preserves_safe_dump_bytes_and_types():
    from sim.receipts.runtime import serialized

    values = [
        None, "null", True, "true", False, "false", 1, "1", 1.0, "1.0", -0.0, 1e20,
        "", " ", "on", "2026-10-17", "=value", "<<", "---", "...", "x: y", "x # y",
        "single'quote", 'double"quote', "line\n next", "wrapped " * 30, "😀é", "\x00\t\r",
    ]
    rows = [{"label": str(value), "value": value, "repeat": value} for value in values]
    for document in [*values, {"rows": rows * 2, "repeated": values + values}]:
        expected = yaml.safe_dump(core.plain(document), sort_keys=False, allow_unicode=True)
        assert serialized(document) == expected.encode()
    with pytest.raises(ValueError, match="ambiguous receipt key"):
        serialized({1: "integer", "1": "string"})


def test_receipt_dumper_matches_yaml_for_special_keys_and_cache_limits():
    from sim.receipts.runtime import _ReceiptDumper

    texts = [
        "a\x85b", "a\u2028b", "a\u2029b", "a\n b", "a \nb", "\ufeff", "\ud800",
        "#", "?", ":", "=", "!!str", "--", "word:word", "é" * 300, "a " * 140,
        *("x" * n for n in (79, 80, 81, 121, 122, 123, 124, 255, 256, 257)),
        *(f"sensor_{i}" for i in range(1030)),
    ]
    document = [{text: [text, text], "nested": {text: "another " * 12}} for text in texts]
    expected = yaml.safe_dump(document, sort_keys=False, allow_unicode=True)
    assert yaml.dump(document, Dumper=_ReceiptDumper, sort_keys=False, allow_unicode=True) == expected


def _states(root):
    with sqlite3.connect((root / "review/run.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        return db.execute("select * from relative_state order by time_s").fetchall()


def test_coast_no_outputs_transferred_and_third_run(tmp_path):
    study = coast(tmp_path)
    path = api.save(study, tmp_path / "author.yaml")
    validated = api.validate(path)
    assert not (tmp_path / "producer").exists()
    first = api.run(path)
    assert first["receipt_verification"]["status"] == "new"
    assert validated["study_sha256"] == first["resolved_study"]["receipt"]["study_sha256"]
    expected = _states(tmp_path / "producer")
    assert expected
    consumer = tmp_path / "other"
    consumer.mkdir()
    receipt = consumer / "study.yaml"
    shutil.copyfile(tmp_path / "producer/resolved_study.yaml", receipt)
    assert str(tmp_path) not in receipt.read_text()
    (tmp_path / "producer").rename(tmp_path / "hidden")
    again = api.run(receipt, output_dir=consumer / "results")
    assert again["receipt_verification"]["status"] == "exact", again["receipt_verification"]
    assert _states(consumer / "results") == expected
    third = api.run(consumer / "results/resolved_study.yaml", output_dir=consumer / "results/third")
    assert third["receipt_verification"]["status"] == "exact"
    assert third["resolved_study"]["receipt"]["reference"] == first["resolved_study"]["receipt"]["reference"]
    assert (consumer / "results/receipt_verification.json").is_file()
    changed = api.load(receipt)
    changed["simulator"]["duration_s"] = 45
    derived = api.run(changed, source_path=receipt, output_dir=consumer / "different")
    assert derived["receipt_verification"]["status"] == "derived"
    assert derived["resolved_study"]["receipt"]["parent"] == changed["receipt"]["sha256"]


def test_preparation_no_store_and_python_session(tmp_path):
    from sim.api import SimulationSession

    study = coast(tmp_path)
    study["outputs"]["review"]["enabled"] = False
    prepared = api.prepare(study, source_path=tmp_path / "source.yaml")
    assert prepared["receipt"]["status"] == "prepared"
    assert not (tmp_path / "producer").exists()
    path = api.save(prepared, tmp_path / "prepared.yaml")
    with pytest.raises(FileExistsError):
        api.save(prepared, path)
    result = SimulationSession.from_yaml(path).run()
    assert result.payload["resolved_study"]["receipt"]["reference"]["review_sha256"] is None
    assert result.payload["receipt_verification"]["status"] == "prepared"
    assert not (tmp_path / "producer/review/run.sqlite").exists()


def test_export_rejects_symlinked_destination_before_resolution(tmp_path):
    study = coast(tmp_path)
    prepared = api.prepare(study, source_path=tmp_path / "source.yaml")
    source = api.save(prepared, tmp_path / "prepared.yaml")
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are unavailable")

    with pytest.raises(ValueError, match="symbolic link"):
        api.export(source, alias)
    with pytest.raises(ValueError, match="symbolic link"):
        api.save(prepared, alias / "saved.yaml")
    assert not list(real.iterdir())


def test_tamper_before_output_and_failed_reference(tmp_path):
    study = coast(tmp_path)
    prepared = api.prepare(study, source_path=tmp_path / "source.yaml")
    bad = copy.deepcopy(prepared)
    bad["receipt"]["status"] = "completed"
    with pytest.raises(ValueError, match="integrity"):
        api.run(bad, source_path=tmp_path / "source.yaml")
    assert not (tmp_path / "producer").exists()
    invalid = tmp_path / "bad.yaml"
    invalid.write_text("scenario_name: test\nreceipt: {}\nreceipt: {}\n")
    with pytest.raises(ValueError, match="Duplicate YAML"):
        api.load(invalid)
    broken = core.issue(study, manifest={}, environment={}, reference={}, status="failed")
    with pytest.raises(ValueError, match="incomplete"):
        core.check(broken, {}, {})


@pytest.mark.parametrize(
    "option",
    ["--save-study", "--export-study", "--study-output", "--study-input-root", "--new-od", "--data-source", "--study-set"],
)
@pytest.mark.parametrize("value", ["", "  "])
def test_cli_rejects_empty_study_arguments_before_dispatch(option, value):
    import argparse

    from sim.receipts import cli

    parser = argparse.ArgumentParser()
    cli.add_arguments(parser)
    with pytest.raises(SystemExit) as stopped:
        parser.parse_args([option, value])
    assert stopped.value.code == 2


def test_cli_normal_command_and_authoring(tmp_path, monkeypatch, capsys):
    import run_simulation as runner

    study = coast(tmp_path)
    path = api.save(study, tmp_path / "coast.yaml")

    def cli(source, *options):
        monkeypatch.setattr("sys.argv", ["run_simulation.py", "--config", str(source), *options])
        runner.main()

    cli(path, "--save-study", str(tmp_path / "saved.yaml"))
    assert not (tmp_path / "producer").exists()
    cli(tmp_path / "saved.yaml", "--safe-validate")
    cli(tmp_path / "saved.yaml", "--validate-only")
    cli(tmp_path / "saved.yaml")
    receipt = tmp_path / "producer/resolved_study.yaml"
    with pytest.raises(SystemExit, match="active study"):
        cli(receipt, "--study-output", str(receipt.parent), "--overwrite-output")
    monkeypatch.chdir(tmp_path)
    cli(receipt, "--study-output", "producer/consumer")
    assert json.loads((tmp_path / "producer/consumer/receipt_verification.json").read_text())["status"] == "exact"
    assert "Study receipt" in capsys.readouterr().out
    assert yaml.safe_load(receipt.read_text())["receipt"]["status"] == "completed"


@pytest.mark.parametrize("kind", ["monte_carlo", "sensitivity"])
def test_campaign_scientific_replay(tmp_path, kind):
    study = coast(tmp_path)
    study["analysis"] = {
        "enabled": True,
        "study_type": kind,
        kind: (
            {
                "iterations": 3,
                "base_seed": 41,
                "variations": [{"parameter_path": "simulator.duration_s", "mode": "choice", "options": [10, 20]}],
            }
            if kind == "monte_carlo"
            else {
                "method": "one_at_a_time",
                "parameters": [{"parameter_path": "simulator.duration_s", "values": [10.0, 20.0]}],
            }
        ),
    }
    a = api.run(study, source_path=tmp_path / "author.yaml")
    path = api.export(tmp_path / "producer/resolved_study.yaml", tmp_path / "bundle")
    assert list(path.parent.iterdir()) == [path]
    consumer = api.load(path)
    consumer["analysis"]["execution"].update(parallel_enabled=True, parallel_workers=2, parallel_backend="thread_pool")
    b = api.run(consumer, source_path=path, output_dir=path.parent / "B")
    assert len(list((path.parent / "B/receipts/cases").glob("*.json"))) == (3 if kind == "monte_carlo" else 2)
    assert a["resolved_study"]["receipt"]["reference"]["campaign"]["case_ids"]["count"] == (
        3 if kind == "monte_carlo" else 2
    )
    assert b["receipt_verification"]["status"] == "exact", b["receipt_verification"]


@pytest.mark.parametrize(
    "kind", ["tdm_batch", "diagnostics", "optical_batch", "od_comparison", "od_sensitivity", "od_monte_carlo"]
)
def test_od_moved_input_only_bundle(tmp_path, kind):
    origin = tmp_path / "source"
    origin.mkdir()
    examples = ROOT / "examples/tracking_od"
    settings = {}
    if kind == "tdm_batch":
        files = {"tdm": "public_reduced_geometric_azel_range.tdm", "problem": "public_tdm_fit_holdout_problem.json"}
        settings = {"tdm": "tdm", "problem": "problem"}
    elif kind == "diagnostics":
        from sim.tests.test_receipt_od_covariance import _diagnostic_packet

        (origin / "observations.json").write_text(json.dumps(_diagnostic_packet()))
        files = {"packet": "observations.json"}
    else:
        files = {"optical": "synthetic_optical_holdout.json"}
        base = {
            "observations": "optical",
            "fit_observation_count": 4,
            "solver": {"max_hypotheses_to_refine": 2, "max_refinement_nfev": 8},
        }
        settings = {"base_method": "optical_batch", "master_seed": 17, "base": base}
        path = "solver.max_refinement_nfev"
        if kind == "optical_batch":
            settings = base
        elif kind == "od_comparison":
            settings.update(
                cases=2,
                comparison={
                    "paired": True,
                    "estimators": [
                        {"name": "first", "method": "optical_batch", "settings": {}},
                        {
                            "name": "second",
                            "method": "optical_batch",
                            "settings": {"solver": {"max_hypotheses_to_refine": 3, "max_refinement_nfev": 8}},
                        },
                    ],
                },
            )
        elif kind == "od_sensitivity":
            settings.update(parameters=[{"parameter_path": path, "values": [7, 8]}])
        else:
            settings.update(iterations=2, variations=[{"parameter_path": path, "mode": "choice", "options": [7, 8]}])
    for name in files.values():
        if not (origin / name).exists():
            shutil.copyfile(examples / name, origin / name)
    study = api.create(
        "handoff",
        method=kind,
        settings=settings,
        data_sources={k: {"path": v} for k, v in files.items()},
        outputs={"output_dir": str(origin / "A")},
    )
    source = api.save(study, origin / "study.yaml")
    assert api.validate(source, safe=True)["valid"]
    validated = api.validate(source)
    a = api.run(source)
    assert validated["study_sha256"] == a["resolved_study"]["receipt"]["study_sha256"]
    if kind.startswith("od_"):
        assert all(c["disposition"] == "completed" for c in a["result"]["cases"]), a["result"]["cases"][0]
    elif kind == "tdm_batch":
        assert len(a["result"]["observations"]) == 13
        assert a["result"]["holdout"]["status"] == "evaluated"
    path = api.export(origin / "A/resolved_study.yaml", tmp_path / "bundle", input_root=origin)
    assert not list(path.parent.rglob("*.sqlite"))
    assert str(origin) not in path.read_text()
    origin.rename(tmp_path / "offline")
    consumer = api.load(path)
    if kind.startswith("od_"):
        consumer["analysis"]["orbit_determination"]["workers"] = 2
    b = api.run(consumer, source_path=path, output_dir=path.parent / "B")
    assert b["receipt_verification"]["status"] == "exact", b["receipt_verification"]
    data = api.load(path)
    f = path.parent / next(iter(data["data_sources"].values()))["path"]
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(ValueError, match="input content"):
        api.run(path, output_dir=path.parent / "C")
    assert not (path.parent / "C").exists()


@pytest.mark.parametrize(
    "method",
    [
        "sequential_ekf",
        "sequential_ukf",
        "sequential_smoother",
        "onp_batch",
        "mars_batch",
        "mars_sequential",
        "heliocentric_batch",
        "cislunar_joint",
        "cislunar_sequential",
    ],
)
def test_od_solver_handoff(tmp_path, method):
    from sim.tests.test_receipt_od_extended import _cislunar_fixture, _heliocentric_fixture, _mars_fixture
    from sim.tests.test_receipt_od_sequential import _absolute_packet, _sequential_settings

    fixture = {"mars": _mars_fixture, "heliocentric": _heliocentric_fixture, "cislunar": _cislunar_fixture}.get(
        method.split("_")[0]
    )
    if fixture:
        source, settings = fixture(tmp_path)
    else:
        source = _absolute_packet(tmp_path / "obs.json")
        settings = (
            _sequential_settings()
            if method.startswith("sequential")
            else {
                "numeric_backend": "python",
                "max_nfev": 4,
                "fit_duration_s": 30.0,
                "holdout_duration_s": 20.0,
                "dt_s": 10.0,
            }
        )
    study = api.create("solve", method=method, settings=settings, data_sources={"observations": {"path": source.name}})
    file = api.save(study, tmp_path / "author.yaml")
    assert api.validate(file)["valid"]
    a = api.run(file, output_dir=tmp_path / "A")
    path = api.export(tmp_path / "A/resolved_study.yaml", tmp_path / "moved", input_root=tmp_path)
    source.rename(tmp_path / "unavailable")
    b = api.run(path, output_dir=path.parent / "B")
    assert a["result"]["covariance"] is not None
    assert b["receipt_verification"]["status"] == "exact", b["receipt_verification"]


def test_covariance_tables_after_nominal_run(tmp_path):
    from sim.tests.test_covariance_analysis import _covariance_config

    data = _covariance_config(tmp_path / "producer")
    source = api.save(data, tmp_path / "study.yaml")
    validated = api.validate(source)
    a = api.run(source)
    assert validated["study_sha256"] == a["resolved_study"]["receipt"]["study_sha256"]
    b = api.run(tmp_path / "producer/resolved_study.yaml", output_dir=tmp_path / "producer/replay")
    assert any("covariance" in x["table"] for x in a["resolved_study"]["receipt"]["reference"]["checkpoints"])
    assert b["receipt_verification"]["status"] == "exact"


def test_redacted_metadata_and_authoring_api(tmp_path):
    from sim.api import ScenarioArtifact, studies

    study = coast(tmp_path)
    study["metadata"] = {"api_key": "never-record-this"}
    safe = studies.prepare(study, source_path=tmp_path / "source.yaml")
    assert "never-record-this" not in str(safe)
    assert safe["receipt"]["limitations"]
    with pytest.raises(ValueError, match="nonportable"):
        studies.export(safe, tmp_path / "handoff", source_path=tmp_path / "source.yaml")
    study.pop("metadata")
    source = api.save(study, tmp_path / "study.yaml")
    prepared = ScenarioArtifact.from_yaml(source).resolved_study()
    assert prepared["receipt"]["study_sha256"] == studies.prepare(source)["receipt"]["study_sha256"]


def test_interrupted_publication_has_no_completed_receipt(tmp_path, monkeypatch):
    from sim.receipts import runtime

    publish = runtime._publish

    def stop(path, data):
        if path.name == runtime.FILENAME:
            raise KeyboardInterrupt
        publish(path, data)

    monkeypatch.setattr(runtime, "_publish", stop)
    with pytest.raises(KeyboardInterrupt):
        api.run(coast(tmp_path), source_path=tmp_path / "source.yaml")
    assert not (tmp_path / "producer/resolved_study.yaml").exists()
    assert json.loads((tmp_path / "producer/receipt_verification.json").read_text())["status"] == "partial"


def test_bound_resource_relocation_and_missing_file(tmp_path):
    study = coast(tmp_path)
    study["simulator"]["frames"] = {"eop_path": "earth_orientation.txt"}
    source = tmp_path / "earth_orientation.txt"
    source.write_text("bound input")
    prepared = api.prepare(study, source_path=tmp_path / "scenario.yaml")
    file = api.save(prepared, tmp_path / "prepared.yaml")
    target = api.export(file, tmp_path / "bundle")
    assert api.validate(target, safe=True)["valid"]
    copied = target.parent / api.load(target)["simulator"]["frames"]["eop_path"]
    assert copied.read_bytes() == source.read_bytes()
    copied.rename(copied.with_suffix(".old"))
    with pytest.raises((ValueError, FileNotFoundError), match="missing|exist|found"):
        api.validate(target, safe=True)


def test_legacy_and_versioned_config_parity(tmp_path):
    from sim.schema_versions import SCENARIO_SCHEMA_VERSION

    study = coast(tmp_path)
    study.pop("schema_version", None)
    a = api.prepare(study, source_path=tmp_path / "source.yaml")
    study["schema_version"] = SCENARIO_SCHEMA_VERSION
    b = api.prepare(study, source_path=tmp_path / "source.yaml")
    assert a["receipt"]["effective"]["normalized_sha256"] == b["receipt"]["effective"]["normalized_sha256"]


def test_calibration_use_only_frozen_input(tmp_path):
    from sim.tests.test_receipt_od_covariance import _sequential_development

    source = tmp_path / "training.json"
    source.write_text(json.dumps(_sequential_development()))
    envelope = {"regime": "synthetic", "cadence_s": 60}
    study = api.create(
        "train",
        method="process_noise_learn",
        settings={"envelope": envelope},
        data_sources={"development": {"path": source.name}},
    )
    training = api.save(study, tmp_path / "training.yaml")
    api.validate(training)
    model = api.run(training, output_dir=tmp_path / "train")["result"]
    package = api.export(tmp_path / "train/resolved_study.yaml", tmp_path / "learn-again", input_root=tmp_path)
    assert api.run(package, output_dir=package.parent / "B")["receipt_verification"]["status"] == "exact"
    source.rename(tmp_path / "hidden")
    settings = {"trial_ids": ["holdout"], "envelope": envelope, "profile_sha256": model["profile_sha256"]}
    frozen = api.create(
        "apply",
        method="process_noise_apply",
        settings=settings,
        data_sources={"profile": {"path": "train/solution/frozen_profile.json"}},
    )
    path = api.save(frozen, tmp_path / "application.yaml")
    api.validate(path)
    a = api.run(path, output_dir=tmp_path / "apply")
    assert a["result"]["application_status"] == "applied_to_disjoint_trials"
    package = api.export(tmp_path / "apply/resolved_study.yaml", tmp_path / "use-again", input_root=tmp_path)
    assert [x.name for x in package.parent.rglob("*.json")] == ["frozen_profile.json"]
    assert api.run(package, output_dir=package.parent / "B")["receipt_verification"]["status"] == "exact"


def test_od_inventory_is_closed_and_safe(tmp_path, monkeypatch):
    from importlib import import_module

    from sim.receipts import od

    owners = {name: import_module("sim.receipts." + name).METHODS for name in od._METHODS}
    assert od._METHODS == owners
    assert len(od.methods()) == sum(map(len, owners.values()))
    monkeypatch.setattr(od, "import_module", lambda *a: pytest.fail("inspection imported a solver"))
    study = api.create("test", method="user_extension")
    with pytest.raises(ValueError, match="unsupported"):
        api.validate(study, safe=True, source_path=tmp_path / "inspect.yaml")


def test_plain_cli_mismatch_retains_both_identities(tmp_path, monkeypatch):
    import run_simulation
    from sim.receipts import evidence

    data = coast(tmp_path)
    file = api.save(data, tmp_path / "input.yaml")
    api.validate(file)
    a = api.run(file)
    original = evidence.reference

    def changed(path):
        result = original(path)
        result["semantic_sha256"] = "9" * 64
        result["checkpoints"][0]["value"] = "inconsistent"
        return result

    monkeypatch.setattr(evidence, "reference", changed)
    moved = tmp_path / "producer/resolved_study.yaml"
    target = moved.parent / "consumer"
    monkeypatch.setattr("sys.argv", ["run_simulation.py", "--config", str(moved), "--study-output", str(target)])
    with pytest.raises(SystemExit) as result:
        run_simulation.main()
    assert result.value.code == 2
    assert (target / "review/run.sqlite").is_file()
    assert (
        api.load(target / "resolved_study.yaml")["receipt"]["reference"] == a["resolved_study"]["receipt"]["reference"]
    )
    report = json.loads((target / "receipt_verification.json").read_text())
    assert report["status"] == "mismatch"
    assert report["observed_semantic_sha256"] == "9" * 64


def check_od_transfer(tmp_path, method, settings, sources):
    """Check an adapter fixture through the ordinary study service in a new directory."""
    root = tmp_path / f"transfer_{method}"
    root.mkdir()
    for path in sources.values():
        shutil.copyfile(path, root / path.name)
    study = api.create(
        "portable",
        method=method,
        settings=settings,
        data_sources={key: {"path": path.name} for key, path in sources.items()},
    )
    path = api.save(study, root / "study.yaml")
    api.validate(path, safe=True)
    identity = api.validate(path)["study_sha256"]
    first = api.run(path, output_dir=root / "run")
    assert first["resolved_study"]["receipt"]["study_sha256"] == identity
    moved = api.export(root / "run/resolved_study.yaml", tmp_path / f"bundle_{method}", input_root=root)
    root.rename(tmp_path / f"offline_{method}")
    replay = api.run(moved, output_dir=moved.parent / "new")
    assert replay["receipt_verification"]["status"] == "exact", replay["receipt_verification"]


def test_radio_and_specialized_transfers(tmp_path):
    import runpy

    example = runpy.run_path(str(ROOT / "examples/tracking_od/radio_pass.py"))
    source = tmp_path / "radio.json"
    source.write_text(json.dumps(example["radio_problem"](True)))
    for method in ("radiometric", "specialized_tracking"):
        check_od_transfer(tmp_path, method, {}, {"problem": source})
