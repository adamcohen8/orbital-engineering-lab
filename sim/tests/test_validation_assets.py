from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from sim.validation_assets import AssetStore, sha256_file


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_import_is_content_addressed_and_immutable(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"stable reference bytes")
    store = AssetStore(tmp_path / "store").initialize()
    record = store.import_file(
        source,
        asset_id="reference-v1",
        source_url="https://example.invalid/reference.bin",
        provider="fixture",
        version="1",
        retrieved_utc="2026-12-12T00:00:00+00:00",
        consumers=["test-reference"],
    )
    assert record["sha256"] == sha256_file(source)
    assert store.resolve("reference-v1").read_bytes() == source.read_bytes()
    assert (
        store.import_file(
            source,
            asset_id="reference-v1",
            source_url="https://example.invalid/reference.bin",
            provider="fixture",
            version="1",
            retrieved_utc="2026-12-12T00:00:00+00:00",
            consumers=["test-reference"],
        )
        == record
    )
    changed = tmp_path / "changed.bin"
    changed.write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="Immutable asset record"):
        store.import_file(
            changed,
            asset_id="reference-v1",
            source_url="https://example.invalid/reference.bin",
            provider="fixture",
            version="1",
            retrieved_utc="2026-12-12T00:00:00+00:00",
            consumers=["test-reference"],
        )
    assert store.verify("reference-v1")["checksum_ok"]


def test_checksum_mismatch_is_not_retained(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"one")
    store = AssetStore(tmp_path / "store").initialize()
    with pytest.raises(ValueError, match="Asset digest mismatch"):
        store.import_file(source, asset_id="bad", expected_sha256="0" * 64)
    assert store.inventory() == []
    assert not list((tmp_path / "store" / "objects").rglob("*.partial"))


def test_fetch_rejects_changed_source_without_installing(tmp_path):
    payload = b"source version one"
    current = {"value": payload}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, _size):
            body, current["value"] = current["value"], b""
            return body

    def open_source(_url, timeout):
        del timeout
        return Response()

    url = "https://example.invalid/asset"
    store = AssetStore(tmp_path / "store").initialize()
    expected = _digest(payload)
    with patch("urllib.request.urlopen", open_source):
        assert store.fetch(url, expected_sha256=expected, asset_id="remote-v1")["sha256"] == expected
        current["value"] = b"source version two"
        with pytest.raises(ValueError, match="Asset digest mismatch"):
            store.fetch(url, expected_sha256=expected, asset_id="remote-v2")
    assert store.verify("remote-v1")["checksum_ok"]
    with pytest.raises(FileNotFoundError):
        store.resolve("remote-v2")


def test_concurrent_identical_imports_and_duplicate_objects(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"concurrent bytes")
    store = AssetStore(tmp_path / "store").initialize()

    def import_one():
        return store.import_file(
            source,
            asset_id="shared",
            provider="fixture",
            version="1",
            retrieved_utc="2026-12-12T00:00:00+00:00",
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(lambda _index: import_one(), range(6)))
    assert {record["sha256"] for record in records} == {sha256_file(source)}
    assert len(store.inventory()) == 1
    assert store.estimate_space() == {"assets": 1, "unique_objects": 1, "bytes": len(source.read_bytes())}


def test_corrupt_and_missing_objects_are_reported(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"repairable")
    store = AssetStore(tmp_path / "store").initialize()
    record = store.import_file(source, asset_id="repairable")
    object_path = store.object_path(record["sha256"])
    object_path.write_bytes(b"corrupt")
    result = store.verify("repairable")
    assert result == {
        "asset_id": "repairable",
        "expected_sha256": record["sha256"],
        "actual_sha256": _digest(b"corrupt"),
        "exists": True,
        "size_ok": False,
        "checksum_ok": False,
        "redistribution": "allowed",
    }
    with pytest.raises(ValueError, match="unavailable or corrupt"):
        store.resolve("repairable")
    object_path.unlink()
    assert store.verify("repairable")["exists"] is False


def test_parent_links_and_bundle_selection_are_fail_closed(tmp_path):
    parent = tmp_path / "parent"
    parent.write_bytes(b"parent")
    child = tmp_path / "child"
    child.write_bytes(b"child")
    store = AssetStore(tmp_path / "store").initialize()
    parent_record = store.import_file(parent, asset_id="parent", consumers=["reference-a"])
    child_record = store.import_file(child, asset_id="child", parent_sha256=[parent_record["sha256"]])
    assert child_record["parent_sha256"] == [parent_record["sha256"]]
    with pytest.raises(ValueError, match="missing parent"):
        store.export_bundle(tmp_path / "child-only", asset_ids=["child"])
    bundle = store.export_bundle(tmp_path / "complete", asset_ids=["parent", "child"])
    assert AssetStore.restore_bundle(bundle, tmp_path / "restored").resolve("child").read_bytes() == b"child"
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["assets"][1]["parent_sha256"] = ["2" * 64]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="missing parent"):
        AssetStore.restore_bundle(bundle, tmp_path / "missing-parent")
    orphan = tmp_path / "orphan"
    orphan.write_bytes(b"orphan")
    with pytest.raises(ValueError, match="Parent validation asset"):
        store.import_file(orphan, asset_id="orphan", parent_sha256=["1" * 64])


def test_untrusted_metadata_and_restricted_export_fail_closed(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"metadata")
    store = AssetStore(tmp_path / "store").initialize()
    store.import_file(source, asset_id="metadata", redistribution="prohibited")
    record_path = store.record_path("metadata")
    record = json.loads(record_path.read_text())
    record["unexpected"] = "tampered"
    record_path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="fields are not trusted"):
        store.inventory()
    record.pop("unexpected")
    record["redistribution"] = "prohibited"
    record_path.write_text(json.dumps(record))
    with pytest.raises(PermissionError, match="not redistributable"):
        store.export_bundle(tmp_path / "prohibited", include_restricted=True)


def test_symlinked_store_paths_and_bundle_objects_are_rejected(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"symlink")
    store = AssetStore(tmp_path / "store").initialize()
    record = store.import_file(source, asset_id="symlink")
    object_path = store.object_path(record["sha256"])
    object_path.unlink()
    target = tmp_path / "target"
    target.write_bytes(b"symlink")
    object_path.symlink_to(target)
    with pytest.raises(ValueError, match="must not be a symlink"):
        store.verify("symlink")
    object_path.unlink()
    restored_source = AssetStore(tmp_path / "restore-source").initialize()
    restored_source.import_file(source, asset_id="bundle-symlink")
    bundle = restored_source.export_bundle(tmp_path / "bundle")
    manifest = json.loads((bundle / "manifest.json").read_text())
    bundled_object = (
        bundle / "objects" / "sha256" / manifest["assets"][0]["sha256"][:2] / manifest["assets"][0]["sha256"][2:]
    )
    bundled_object.unlink()
    bundled_object.symlink_to(target)
    with pytest.raises(ValueError, match="missing or corrupt|symlink"):
        AssetStore.restore_bundle(bundle, tmp_path / "bad-restore")
    bundle_objects = bundle / "objects"
    real_objects = tmp_path / "real-objects"
    real_objects.mkdir()
    bundle_objects.rename(tmp_path / "objects-real")
    bundle_objects.symlink_to(real_objects, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        AssetStore.restore_bundle(bundle, tmp_path / "bad-directory-restore")
    store_root = tmp_path / "store-root"
    store_root.mkdir()
    store_alias = tmp_path / "store-alias"
    store_alias.symlink_to(store_root, target_is_directory=True)
    with pytest.raises(ValueError, match="root must not be a symlink"):
        AssetStore(store_alias)


def test_replacement_report_preserves_identity_and_names_consumers(tmp_path):
    original = tmp_path / "original"
    original.write_bytes(b"original")
    candidate = tmp_path / "candidate"
    candidate.write_bytes(b"replacement")
    store = AssetStore(tmp_path / "store").initialize()
    record = store.import_file(original, asset_id="reference", consumers=["phase4", "orekit-check"])
    report = store.propose_replacement(
        "reference", candidate, source_url="https://example.invalid/new", version="2", provider="fixture"
    )
    assert report["action"] == "import_new_identity_and_requalify"
    assert report["original"]["sha256"] == record["sha256"]
    assert report["affected_consumers"] == ["orekit-check", "phase4"]
    assert report["candidate"]["parent_sha256"] == [record["sha256"]]
    assert store.verify("reference")["checksum_ok"]
    imported = store.import_file(
        candidate,
        asset_id=report["candidate"]["asset_id"],
        parent_sha256=report["candidate"]["parent_sha256"],
        consumers=record["consumers"],
    )
    assert imported["sha256"] == report["candidate"]["sha256"]


def test_bundle_restore_and_redistribution_policy(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"portable")
    restricted = tmp_path / "restricted.bin"
    restricted.write_bytes(b"restricted")
    store = AssetStore(tmp_path / "store").initialize()
    store.import_file(source, asset_id="portable", redistribution="allowed")
    store.import_file(restricted, asset_id="restricted", redistribution="prohibited")
    with pytest.raises(PermissionError, match="restricted"):
        store.export_bundle(tmp_path / "denied")
    bundle = store.export_bundle(tmp_path / "bundle", asset_ids=["portable"])
    restored = AssetStore.restore_bundle(bundle, tmp_path / "restored")
    assert restored.verify("portable")["checksum_ok"]
    assert restored.resolve("portable").read_bytes() == b"portable"
    manifest = json.loads((bundle / "manifest.json").read_text())
    object_path = (
        bundle / "objects" / "sha256" / manifest["assets"][0]["sha256"][:2] / manifest["assets"][0]["sha256"][2:]
    )
    object_path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="missing or corrupt"):
        AssetStore.restore_bundle(bundle, tmp_path / "broken")
