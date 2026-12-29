from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from sim.receipts.inputs import InputCaptureError, capture, export_inputs, relocate
from sim.security import ConfigPathPolicy


def test_capture_binds_od_data_source_and_ignores_producer_paths(tmp_path: Path) -> None:
    observations = tmp_path / "observations.json"
    observations.write_text('{"rows": [1, 2]}', encoding="utf-8")
    study = {
        "scenario_name": "od_case",
        "data_sources": {"observations": {"format": "json", "path": "observations.json"}},
        "analysis": {
            "study_type": "orbit_determination",
            "orbit_determination": {
                "observations": "observations",
                "settings": {"observations": "observations", "parameter_path": "range"},
            },
        },
        "metadata": {"source_config_path": "producer.yaml"},
        "outputs": {"output_dir": "not-an-input"},
    }

    portable, manifest, reasons = capture(study, tmp_path)

    assert portable["data_sources"]["observations"]["path"] == "inputs/observations.json"
    assert portable["analysis"]["orbit_determination"]["observations"] == "observations"
    assert "source_config_path" not in portable["metadata"]
    assert reasons == []
    record = manifest["entries"]["observations"]
    assert record["role"] == "study.data_sources.observations.path"
    assert record["bytes"] == observations.stat().st_size
    assert record["sha256"] == hashlib.sha256(observations.read_bytes()).hexdigest()


def test_capture_hashes_transitive_and_directory_inputs(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.yaml"
    nested = tmp_path / "station.tbl"
    nested.write_text("station-a\n", encoding="utf-8")
    catalog.write_text("resources:\n  - station.tbl\n", encoding="utf-8")
    resource_dir = tmp_path / "tables"
    (resource_dir / "nested").mkdir(parents=True)
    (resource_dir / "a.txt").write_text("a", encoding="utf-8")
    (resource_dir / "nested" / "b.txt").write_text("b", encoding="utf-8")
    study = {
        "data_sources": {
            "catalog": {"path": "catalog.yaml"},
            "tables": {"path": "tables"},
        }
    }

    portable, manifest, _ = capture(study, tmp_path)

    assert portable["data_sources"]["catalog"]["path"] == "inputs/catalog.yaml"
    assert portable["data_sources"]["tables"]["path"] == "inputs/tables"
    assert len(manifest["entries"]["tables"]["files"]) == 2
    assert any(item["sha256"] == hashlib.sha256(nested.read_bytes()).hexdigest() for item in manifest["inputs"])
    assert any(item["logical_path"] == "inputs/station.tbl" for item in manifest["entries"].values())


def test_export_preserves_existing_results_and_replays_without_double_inputs(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "obs.dat").write_bytes(b"measurement bytes")
    study = {"data_sources": {"observations": {"path": "obs.dat"}}}
    output = tmp_path / "run"
    output.mkdir()
    (output / "review.sqlite").write_bytes(b"existing result")

    portable, manifest, _ = capture(study, source)
    exported = export_inputs(study, source, output)
    replayed, replay_manifest, _ = capture(exported, output)

    assert exported == portable
    assert (output / "inputs" / "obs.dat").read_bytes() == b"measurement bytes"
    assert (output / "review.sqlite").read_bytes() == b"existing result"
    assert replayed == portable
    assert replay_manifest["study_sha256"] == manifest["study_sha256"]
    assert relocate(portable, source, output)["data_sources"]["observations"]["path"] == "../source/obs.dat"
    assert relocate(exported, output, output)["data_sources"]["observations"]["path"] == "inputs/obs.dat"


def test_inline_and_external_resources_are_explicitly_reported(tmp_path: Path) -> None:
    study = {
        "data_sources": {
            "typed": {"format": "records", "inline": {"unit": "m", "values": [1, 2]}},
            "remote": {"path": "https://example.invalid/observations.json"},
        }
    }

    portable, manifest, reasons = capture(study, tmp_path)

    assert portable == study
    assert any(item["kind"] == "inline" and item["id"] == "typed-inline" for item in manifest["inputs"])
    assert any("external locator" in reason for reason in reasons)


def test_missing_and_unapproved_traversal_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing"):
        capture({"data_sources": {"obs": {"path": "missing.json"}}}, tmp_path)
    outside = tmp_path.parent / "outside-input.txt"
    outside.write_text("outside", encoding="utf-8")
    with pytest.raises(InputCaptureError, match="traversal"):
        capture({"data_sources": {"obs": {"path": "../outside-input.txt"}}}, tmp_path)


def test_policy_authorizes_relative_external_input_and_spice_kernels_are_captured(tmp_path: Path) -> None:
    source = tmp_path / "inputs"
    source.mkdir()
    (source / "obs.dat").write_text("obs", encoding="utf-8")
    output = tmp_path / "run"
    output.mkdir()
    kernel = tmp_path / "kernel.bsp"
    kernel.write_text("kernel", encoding="utf-8")
    policy = ConfigPathPolicy.trusted(
        config_path=output / "study.yaml",
        workspace_root=tmp_path,
        read_roots=(tmp_path,),
    )
    study = {
        "data_sources": {"obs": {"path": "../inputs/obs.dat"}},
        "simulator": {"environment": {"spice_kernels": ["kernel.bsp"]}},
    }

    portable, manifest, reasons = capture(study, output, policy=policy)

    assert portable["data_sources"]["obs"]["path"].startswith("inputs/external/")
    assert portable["simulator"]["environment"]["spice_kernels"][0].startswith("inputs/external/")
    assert len(manifest["entries"]) == 2
    assert reasons == []


def test_policy_does_not_skip_directory_inputs(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.dat").write_text("secret", encoding="utf-8")
    policy = ConfigPathPolicy.default(
        config_path=source / "study.yaml",
        workspace_root=source,
        read_roots=(source,),
    )

    with pytest.raises(InputCaptureError, match="path policy rejected"):
        capture({"data_sources": {"tables": {"path": "../outside"}}}, source, policy=policy)


def test_explicit_absolute_resource_remains_portable_and_respects_supplied_policy(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    outside = tmp_path / "outside.dat"
    outside.write_text("outside", encoding="utf-8")

    study = {"data_sources": {"obs": {"path": str(outside)}}}
    portable, _, _ = capture(study, source)
    assert portable["data_sources"]["obs"]["path"].startswith("inputs/external/")
    policy = ConfigPathPolicy.default(config_path=source / "study.yaml", workspace_root=source, read_roots=(source,))
    with pytest.raises(InputCaptureError, match="path policy rejected"):
        capture(study, source, policy=policy)


def test_export_materializes_empty_directory_inputs(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    empty = source / "empty"
    empty.mkdir()
    destination = tmp_path / "bundle"

    portable = export_inputs({"data_sources": {"tables": {"path": "empty"}}}, source, destination)

    assert portable["data_sources"]["tables"]["path"] == "inputs/empty"
    assert (destination / "inputs" / "empty").is_dir()


def test_symlink_input_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "target.dat"
    target.write_text("target", encoding="utf-8")
    link = tmp_path / "link.dat"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are unavailable")
    with pytest.raises(InputCaptureError, match="symbolic"):
        capture({"data_sources": {"obs": {"path": "link.dat"}}}, tmp_path)


def test_symlink_parent_input_is_rejected(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (real / "obs.dat").write_text("target", encoding="utf-8")
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are unavailable")
    with pytest.raises(InputCaptureError, match="symbolic"):
        capture({"data_sources": {"obs": {"path": "link/obs.dat"}}}, tmp_path)


def test_capture_inline_ids_skip_reserved_suffixes_and_reset_across_reads(tmp_path: Path) -> None:
    archive = tmp_path / "batch.json"
    reserved = tmp_path / "reserved.txt"
    reserved.write_bytes(b"reserved")
    study = {
        "data_sources": {
            "batch-inline-3": {"path": reserved.name},
            "batch": {"path": archive.name},
        }
    }
    for count in (11, 4):
        groups = [{"records": [i, -0.0]} for i in range(count)]
        archive.write_text(json.dumps({"groups": groups}), encoding="utf-8")
        _, manifest, reasons = capture(study, tmp_path)
        ids = ["batch-inline", "batch-inline-2", *(f"batch-inline-{i}" for i in range(4, count + 2))]
        entries = manifest["entries"]
        assert reasons == []
        assert list(entries) == sorted(["batch", "batch-inline-3", *ids])
        assert manifest["inputs"] == list(entries.values())
        assert entries["batch"]["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
        assert entries["batch-inline-3"]["logical_path"] == "inputs/reserved.txt"
        for i, name in enumerate(ids):
            entry = entries[name]
            assert entry["role"] == f"study.data_sources.batch.path::resource.groups[{i}].records"
            assert entry["sha256"] == hashlib.sha256(f"[{i},-0.0]".encode()).hexdigest()
            assert entry["value"] == groups[i]["records"]

    reserved.unlink()
    with pytest.raises(FileNotFoundError, match="reserved.txt"):
        capture(study, tmp_path)
