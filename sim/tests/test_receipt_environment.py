from __future__ import annotations

import json
from typing import Any

from sim.receipts import environment


def _walk_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [item for key, child in value.items() for item in _walk_strings(key)] + [
            item for child in value.values() for item in _walk_strings(child)
        ]
    if isinstance(value, (list, tuple)):
        return [item for child in value for item in _walk_strings(child)]
    return []


def test_capture_is_json_safe_and_path_free() -> None:
    receipt = environment.capture()

    assert receipt["schema"] == environment.SCHEMA
    assert receipt["schema_version"] == environment.SCHEMA_VERSION
    assert len(receipt["build_fingerprint"]) == 64
    assert receipt["build"]["fingerprint"] == receipt["build_fingerprint"]
    json.dumps(receipt, sort_keys=True)
    strings = _walk_strings(receipt)
    assert all("/Users/" not in item and "/private/" not in item for item in strings)
    assert all("\\" not in item for item in strings)


def test_capture_contains_source_and_installed_version_without_workspace_path() -> None:
    receipt = environment.capture()

    oel = receipt["oel"]
    assert oel["distribution"] == "orbital-engineering-lab"
    assert oel["source_version"] or oel["installed_version"]
    assert len(oel["source_identity"]) == 64
    assert receipt["source_identity"]["file_count"] > 0
    assert receipt["numeric"]["dependencies"]["numpy"]
    assert receipt["backend"]["numeric"] in {"python", "rust"}
    assert receipt["backend"]["acceleration"] in {"python", "numba"}
    assert isinstance(receipt["threads"]["configured"], dict)


def test_compatibility_is_exact_for_the_same_capture() -> None:
    receipt = environment.capture()

    assert environment.compatibility(receipt, receipt) == "exact"


def test_compatibility_fails_closed_on_stable_build_fingerprint_drift() -> None:
    receipt = environment.capture()
    changed = {**receipt, "build_fingerprint": "0" * 64}

    assert environment.compatibility(receipt, changed) == "unsupported"


def test_compatibility_rejects_missing_or_inconsistent_stable_fingerprint() -> None:
    receipt = environment.capture()
    missing = {key: value for key, value in receipt.items() if key not in {"build", "build_fingerprint"}}
    inconsistent = {
        **receipt,
        "build_fingerprint": "0" * 64,
    }

    assert environment.compatibility(receipt, missing) == "unsupported"
    assert environment.compatibility(receipt, inconsistent) == "unsupported"


def test_compatibility_allows_patch_and_thread_differences() -> None:
    expected = {
        "schema": environment.SCHEMA,
        "schema_version": environment.SCHEMA_VERSION,
        "oel": {"version": "1.6.0"},
        "python": {"major": 3, "minor": 11, "implementation": "CPython", "abi": "cp311"},
        "numeric": {"dependencies": {"numpy": "2.4.1"}},
        "backend": {"numeric": "python", "acceleration": "python"},
        "threads": {"configured": {"OPENBLAS_NUM_THREADS": 1}},
    }
    actual = {
        **expected,
        "oel": {"version": "1.6.0.1"},
        "numeric": {"dependencies": {"numpy": "2.4.6"}},
        "threads": {"configured": {"OPENBLAS_NUM_THREADS": 2}},
    }

    assert environment.compatibility(expected, actual) == "compatible"


def test_compatibility_rejects_backend_abi_and_major_version_mismatches() -> None:
    base = {
        "schema": environment.SCHEMA,
        "schema_version": environment.SCHEMA_VERSION,
        "oel": {"version": "1.6.0"},
        "python": {"major": 3, "minor": 11, "implementation": "CPython", "abi": "cp311"},
        "backend": {"numeric": "rust"},
    }

    backend = {**base, "backend": {"numeric": "python"}}
    assert environment.compatibility(base, backend) == "unsupported"

    abi = {**base, "python": {**base["python"], "abi": "cp312"}}
    assert environment.compatibility(base, abi) == "unsupported"

    major = {**base, "oel": {"version": "2.0.0"}}
    assert environment.compatibility(base, major) == "unsupported"

    changed_source = {**base, "oel": {"version": "1.6.0", "source_identity": "f" * 64}}
    with_source = {**base, "oel": {"version": "1.6.0", "source_identity": "e" * 64}}
    assert environment.compatibility(changed_source, with_source) == "unsupported"


def test_compatibility_rejects_unknown_or_malformed_records() -> None:
    assert environment.compatibility({}, {}) == "unsupported"
    assert environment.compatibility({"schema": "other"}, {"schema": environment.SCHEMA}) == "unsupported"
    assert environment.compatibility({"schema": environment.SCHEMA}, {}) == "unsupported"


def test_compatibility_rejects_source_installed_version_mismatch() -> None:
    expected = {
        "schema": environment.SCHEMA,
        "schema_version": environment.SCHEMA_VERSION,
        "oel": {"version": "1.6.0", "version_alignment": "mismatch"},
    }

    assert environment.compatibility(expected, expected) == "unsupported"


def test_receipt_versions_rediscover_packages_and_reread_identically_sized_metadata(tmp_path, monkeypatch):
    import os
    from importlib import metadata

    paths = [tmp_path / s / "demo-1.dist-info" for s in ("first", "second")]
    for version, path in zip(("1.0", "2.0"), paths, strict=True):
        path.mkdir(parents=True)
        (path / "METADATA").write_text(f"Metadata-Version: 2.1\nName: demo\nVersion: {version}\n", encoding="utf-8")
    selected = paths[0]
    monkeypatch.setattr(metadata, "distribution", lambda name: metadata.PathDistribution(selected))
    reads = []
    read_text = metadata.PathDistribution.read_text

    def counted(dist, filename):
        reads.append(filename)
        return read_text(dist, filename)

    monkeypatch.setattr(metadata.PathDistribution, "read_text", counted)
    cache = environment._parsed_metadata
    cache.cache_clear()
    try:
        assert environment._distribution_version("demo") == "1.0"
        assert environment._distribution_version("demo") == "1.0"
        assert cache.cache_info().hits == 1
        file = selected / "METADATA"
        previous = file.stat()
        file.write_text("Metadata-Version: 2.1\nName: demo\nVersion: 3.0\n", encoding="utf-8")
        os.utime(file, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        assert environment._distribution_version("demo") == "3.0"
        selected = paths[1]
        assert environment._distribution_version("demo") == "2.0"
        (selected / "METADATA").unlink()
        (selected / "PKG-INFO").write_text("Name: demo\nVersion: 4.0\n", encoding="utf-8")
        reads.clear()
        assert environment._distribution_version("demo") == "4.0"
        assert reads == ["METADATA", "PKG-INFO"]
    finally:
        cache.cache_clear()


def test_receipt_versions_respect_custom_metadata_providers(monkeypatch):
    from importlib import metadata

    class Custom(metadata.PathDistribution):
        @property
        def version(self):
            return "  5.0  "

    monkeypatch.setattr(metadata, "distribution", lambda name: Custom(None))
    assert environment._distribution_version("example") == "5.0"
    monkeypatch.setattr(metadata, "version", lambda name: "6.0")
    assert environment._distribution_version("example") == "6.0"


def test_receipt_versions_support_zip_distributions_without_a_filename(monkeypatch):
    import io
    import zipfile
    from importlib import metadata

    with zipfile.ZipFile(io.BytesIO(), "w") as archive:
        archive.writestr("demo-1.dist-info/METADATA", "Name: demo\nVersion: 1.0\n")
        selected = metadata.PathDistribution(zipfile.Path(archive, "demo-1.dist-info/"))
        monkeypatch.setattr(metadata, "distribution", lambda name: selected)
        assert environment._distribution_version("demo") == "1.0"


def test_receipt_versions_replay_missing_version_warnings(tmp_path, monkeypatch):
    import warnings
    from importlib import metadata

    path = tmp_path / "demo-1.dist-info"
    path.mkdir()
    (path / "METADATA").write_text("Name: demo\n", encoding="utf-8")
    monkeypatch.setattr(metadata, "distribution", lambda name: metadata.PathDistribution(path))

    def probe(read):
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            values = []
            for _ in range(2):
                try:
                    values.append(read("demo"))
                except KeyError:
                    values.append(None)
            return values, [(w.category, str(w.message), w.filename, w.lineno) for w in observed]

    assert probe(lambda name: str(metadata.version(name)).strip() or None) == probe(environment._distribution_version)
