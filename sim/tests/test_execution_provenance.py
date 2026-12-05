from __future__ import annotations

import hashlib

from sim.execution import provenance


def test_external_physics_input_digests_hashes_reused_file_once(tmp_path, monkeypatch):
    source = tmp_path / "shared-coefficients.dat"
    source.write_bytes(b"OEL coefficient data\n" * 1024)
    alias = tmp_path / "shared-coefficients-alias.dat"
    try:
        alias.symlink_to(source)
    except OSError:
        alias = source
    config = {
        "simulator": {
            "environment": {
                "de440_coeff_path": str(source),
                "drag_eop_path": str(alias),
            },
            "dynamics": {
                "orbit": {
                    "de440_coeff_path": str(source),
                    "drag_eop_path": str(source),
                }
            },
        }
    }
    original = provenance._file_sha256
    calls = []

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(provenance, "_file_sha256", counted)

    digests = provenance.external_physics_input_digests(config)

    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    assert len(calls) == 1
    assert len(digests) == 4
    assert set(digests.values()) == {expected}


def test_external_physics_input_digest_is_refreshed_after_replacement(tmp_path):
    source = tmp_path / "coefficients.dat"
    source.write_bytes(b"before\n")
    config = {"simulator": {"environment": {"de440_coeff_path": str(source)}}}

    first = provenance.external_physics_input_digests(config)
    replacement = tmp_path / "replacement.dat"
    replacement.write_bytes(b"after!\n")
    replacement.replace(source)
    second = provenance.external_physics_input_digests(config)

    assert first["simulator.environment.de440_coeff_path"] != second["simulator.environment.de440_coeff_path"]


def test_external_physics_input_cache_does_not_cross_replacement(tmp_path, monkeypatch):
    source = tmp_path / "coefficients.dat"
    source.write_bytes(b"before\n")
    config = {
        "simulator": {
            "environment": {
                "de440_coeff_path": str(source),
                "drag_eop_path": str(source),
            }
        }
    }
    original = provenance._file_sha256
    calls = []

    def replacing(path, *args):
        calls.append(path)
        digest = original(path, *args)
        if len(calls) == 1:
            source.write_bytes(b"after replacement\n")
        return digest

    monkeypatch.setattr(provenance, "_file_sha256", replacing)

    digests = provenance.external_physics_input_digests(config)

    assert len(calls) == 2
    assert digests["simulator.environment.de440_coeff_path"] != digests["simulator.environment.drag_eop_path"]
