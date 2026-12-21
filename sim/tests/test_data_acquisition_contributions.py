"""Synthetic, relocatable station receipts. Deliberately no flight station locations."""

import json
import shutil
import socket

import pytest

from sim.data_acquisition.cli import main
from sim.data_acquisition.contracts import canonical, digest
from sim.data_acquisition.contributions import SCHEMA, inspect_contributions, load_contribution

START = "2025-01-01T00:00:00Z"
END = "2025-01-01T01:00:00Z"


def bundle(root, station="one", sensor="optical", change=None, row_update=None, raw=None):
    root.mkdir()
    site = dict(station_id=station, lat_deg=1.23456789, lon_deg=2.0, height_m=0.0, moved=False, sigma_m=2.0)
    row = dict(
        station_id=station,
        id="frame",
        utc=START,
        ra_deg=0.0,
        dec_deg=2.0,
        frame="ICRS",
        configuration="v1",
        identity_version=1,
        kind="frequency",
        hz=1234.0,
    )
    inputs = dict(
        site=site,
        clock=dict(locked=True, source="test", sigma_ms=1.0, first=START, last=END),
        calibration=dict(
            plate_verified=True,
            rms_arcsec=2.0,
            max_rms_arcsec=5.0,
            valid_from=START,
            valid_to=END,
            configuration="v1",
            site_sha256=digest(canonical(site)),
            oscillator="pinned",
            carrier_hz=1234.0,
        ),
        instrument=dict(configuration="v1", fov_deg=40.0, antenna="test"),
        observations=[dict(row, **(row_update or {}))],
        raw=raw or station.encode(),
    )
    for k, v in (change or {}).items():
        inputs[k].update(v)
    files = {}
    for key, data in inputs.items():
        body = data if isinstance(data, bytes) else canonical(data)
        (root / key).write_bytes(body)
        files[key] = dict(name=key, sha256=digest(body))
    chain = canonical(dict(inputs={k: v["sha256"] for k, v in files.items()}, version="1"))
    (root / "chain").write_bytes(chain)
    files["reduction"] = dict(name="chain", sha256=digest(chain))
    manifest = dict(
        schema=SCHEMA,
        station_id=station,
        start=START,
        stop=END,
        configuration="v1",
        identity_version=1,
        files=files,
        rights="test",
        credit="not public",
        disclosure="local_only",
        sensor=sensor,
    )
    (root / "manifest.json").write_bytes(canonical(manifest))
    return root


def test_linkage_redaction_transport_and_replay(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(socket.socket, "connect", lambda *args: pytest.fail("network"))
    a = bundle(tmp_path / "a")
    b = bundle(tmp_path / "b", "two", "radio")
    r = inspect_contributions([a, b, a])
    assert r["count"] == 2 and r["decisions"][2]["reason"] == "DUPLICATE_OR_REVISION"
    pin = r["decisions"][0]["manifest_sha256"]
    moved = tmp_path / "moved"
    shutil.move(a, moved)
    assert load_contribution(moved, expected_sha256=pin)["rows"][0]["utc"] == START
    assert main(["--offline", "contributions", str(moved), str(b), str(moved)]) == 0
    out = capsys.readouterr().out
    assert "1.23456789" not in out and "not public" not in out
    assert json.loads(out)["result"] == r
    (moved / "raw").write_bytes(b"tampered")
    assert inspect_contributions([moved])["decisions"][0]["reason"] == "HASH_MISMATCH"


@pytest.mark.parametrize(
    "change,row",
    [
        ({"clock": {"locked": False}}, {}),
        ({"site": {"moved": True}}, {}),
        ({"calibration": {"valid_to": START}}, {}),
        ({"calibration": {"plate_verified": False}}, {}),
        ({}, {"identity_version": 2}),
        ({}, {"utc": None}),
        ({"instrument": {"configuration": "moved"}}, {}),
    ],
)
def test_quarantine(tmp_path, change, row):
    root = bundle(tmp_path / "bundle", change=change, row_update=row)
    result = inspect_contributions([root])
    assert result["count"] == 0 and result["decisions"][0]["status"] == "quarantined"
    assert "1.23456789" not in json.dumps(result)
