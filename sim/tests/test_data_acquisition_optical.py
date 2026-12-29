"""Synthetic station night. No accounts, downloaded products or outbound requests."""
import builtins
import shutil
import socket
from datetime import datetime, timezone

import pytest

from sim.data_acquisition.cli import dispatch, parser
from sim.data_acquisition.contracts import AcquisitionError, canonical, digest, strict_json
from sim.data_acquisition.optical_rows import POINT, TRACK, _reconcile, _table
from sim.data_acquisition.satnogs import BASE
from sim.data_acquisition.transport import Response
from sim.tests.data_acquisition_helpers import FakeNetwork, service

DAY = "2025-01-01"
GEN = "b" * 64
TIME = "2025-01-02T00:00:00.123999"
LICENCE = dict(spdx="CC-BY-SA-4.0", credit="Synthetic test")
COMMON = dict(station_id=1, track_id=10, session=DAY, track_client_uuid="t", correlation_run_id=2,
              correlation_version=1, advisory_norad_id=45678)
TR = dict(COMMON, object_norad_id=12345, stellar=False, measurements=1, iod_number=None,
          tdm_observations=1, correlation_elset_id="later")
PT = dict(COMMON, measurement_client_uuid="m", t_utc=datetime.fromisoformat(TIME).replace(tzinfo=timezone.utc),
          ra_deg=15., dec_deg=-10., frame="ICRS", sigma_ra_arcsec=1., sigma_dec_arcsec=2.,
          timing_sigma_ms=3., config_version=3, quarantined=False, correlation_object_norad_id=12345)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args):
        pytest.fail("Unexpected network access")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


def parquet(row, columns, version=1):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    types = {"timestamp[us, tz=UTC]": pa.timestamp("us", tz="UTC")}
    meta = canonical(dict(session=DAY, schema_version=version, correlation_run_id=3, licence=LICENCE["spdx"]))
    schema = pa.schema([(key, types.get(kind, kind)) for key, kind in columns.items()],
                       metadata={b"satnogs_optical": meta})
    stream = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist([row], schema=schema), stream)
    return stream.getvalue().to_pybytes()


def fixture(*, real_format=False):
    base = f"session_date={DAY}/generations/{GEN}/"
    published = "2025-01-12T00:00:00Z"
    station = dict(format=dict(version=1), as_of_correlation_run_id=3, licence=LICENCE,
                   station=dict(id=1, name="conflicting", config_versions=[3]))
    products = [
        ("characterisation-station", "stations/station-1.json", canonical(station)),
        ("parquet-session", "measurements.parquet", parquet(PT, POINT) if real_format else b"points"),
        ("parquet-tracks", "tracks.parquet", parquet(TR, TRACK) if real_format else b"tracks"),
        ("iod-station-night", f"iod/station-1-{DAY}.iod",
         b"12345 25 001A      1 G 20250102000000123 16 25 0100000-100000 65 S\n"),
        ("tdm-station-night", f"tdm/station-1-{DAY}.tdm", f"""CCSDS_TDM_VERS = 2.0
META_START
COMMENT = track 10
PARTICIPANT_1 = SATNOGS-OPTICAL-0001
PARTICIPANT_2 = 12345
TIME_SYSTEM = UTC
MODE = SEQUENTIAL
PATH = 2,1
REFERENCE_FRAME = EME2000
ANGLE_TYPE = RADEC
META_STOP
DATA_START
ANGLE_1 = {TIME} 15.000000
ANGLE_2 = {TIME} -10.000000
DATA_STOP
""".encode())]
    entries = [dict(kind=k, path=base + p, sha256=digest(raw), bytes=len(raw)) for k, p, raw in products]
    manifest = canonical(dict(date=DAY, stations=[1], generation_id=GEN, generated_at=published,
                              correlation_run_id=3, correlation_version=2, products=entries,
                              metrics=dict(measurements=1, tracks=1),
                              per_station=[dict(station_id=1, name="synthetic", iod_station_code="1")]))
    session = dict(session=DAY, manifest="products/" + base + "manifest.json",
                   url=BASE + base + "manifest.json", manifest_sha256=digest(manifest),
                   published_at=published, correlation_run_id=3,
                   bytes=len(manifest) + sum(e["bytes"] for e in entries))
    index = dict(sessions=[session], count=1, generated_at=published, licence=LICENCE)
    return [index, manifest, *(raw for _, _, raw in products)]


def test_fetch_resume_cache_relocation_and_tamper(tmp_path):
    inputs = fixture()
    network = FakeNetwork(inputs[:3] + [AcquisitionError("NETWORK_ERROR", "interrupted")] + inputs[3:])
    svc = service(tmp_path, network)
    root = tmp_path / "one"
    a = svc.optical(root, offline=False)
    a.inventory(fetch=True)
    pin = a.plan(DAY)["manifest_sha256"]
    assert len(network.calls) == 1
    with pytest.raises(AcquisitionError, match="interrupted"):
        a.acquire(DAY, pin)
    assert not (root / "measurements.parquet").exists()
    result = a.acquire(DAY, pin)
    assert len(network.calls) == 8 and not result["as_issued_eligible"]
    assert all(s["received_at"] for s in result["sources"].values())
    other = tmp_path / "two"
    shutil.move(root, other)
    assert svc.optical(other).load(DAY, pin)[0] == result
    (other / "tracks.parquet").write_bytes(b"broken")
    with pytest.raises(AcquisitionError, match="SHA-256"):
        svc.optical(other).load(DAY, pin)


def test_offline_sealed_redirect_limits_and_pin(tmp_path, monkeypatch):
    data = fixture()
    network = FakeNetwork([Response(b"x", BASE + "other", "text/plain"), data[0]])
    svc = service(tmp_path, network)
    a = svc.optical(tmp_path / "one", offline=False)
    monkeypatch.setattr("sim.data_acquisition.satnogs.sealed_mode_enabled", lambda: True)
    with pytest.raises(AcquisitionError, match="Missing"):
        a.inventory(fetch=True)
    monkeypatch.setattr("sim.data_acquisition.satnogs.sealed_mode_enabled", lambda: False)
    with pytest.raises(AcquisitionError, match="redirect"):
        a.inventory(fetch=True)
    a.inventory(fetch=True)
    with pytest.raises(AcquisitionError, match="size"):
        a.plan(DAY, max_bytes=1)
    with pytest.raises(AcquisitionError, match="generation"):
        a.acquire(DAY, "a" * 64)
    with pytest.raises(AcquisitionError, match="Missing"):
        svc.optical(a.root).acquire(DAY, digest(data[1]))
    assert len(network.calls) == 2


def test_inventory_empty_and_pages(tmp_path):
    index = fixture()[0]
    root = tmp_path / "one"
    a = service(tmp_path, FakeNetwork([dict(index, sessions=[], count=0)])).optical(root, offline=False)
    assert a.inventory(fetch=True)["sessions"] == []
    with pytest.raises(AcquisitionError):
        a.plan(DAY)
    item = index["sessions"][0]
    index.update(count=2, sessions=[item, dict(item, manifest_sha256="a" * 64)])
    (root / "index.json.receipt.json").unlink()
    (root / "index.json").write_bytes(canonical(index))
    assert a.inventory(limit=1)["next_offset"] == 1
    assert a.inventory(offset=1)["next_offset"] is None
    with pytest.raises(AcquisitionError):
        a.plan(DAY)
    assert a.plan(DAY, "a" * 64)["generation"] == GEN


@pytest.mark.parametrize("before, after", [
    (DAY, "2025-01-02"),
    (GEN, "B" * 64),
    (GEN, GEN[:-1]),
    ("manifest.json", "manifestXjson"),
    ("manifest.json", "manifest.json/extra"),
])
def test_inventory_validates_path_even_when_url_agrees(tmp_path, before, after):
    index = fixture()[0]
    item = index["sessions"][0]
    for field in ("manifest", "url"):
        item[field] = item[field].replace(before, after)
    (tmp_path / "index.json").write_bytes(canonical(index))
    with pytest.raises(AcquisitionError, match="Unexpected generation URL"):
        service(tmp_path).optical(tmp_path).inventory()


def test_inventory_validates_manifest_pin(tmp_path):
    index = fixture()[0]
    index["sessions"][0]["manifest_sha256"] = "A" * 64
    (tmp_path / "index.json").write_bytes(canonical(index))
    with pytest.raises(AcquisitionError, match="Expected a SHA-256 pin"):
        service(tmp_path).optical(tmp_path).inventory()


def test_real_parquet_and_three_encodings_count_once(tmp_path):
    data = fixture(real_format=True)
    svc = service(tmp_path, FakeNetwork(data))
    root = tmp_path / "night"
    a = svc.optical(root, offline=False)
    a.inventory(fetch=True)
    pin = digest(data[1])
    a.acquire(DAY, pin)
    ledger = tmp_path / "rows.jsonl"
    args = parser().parse_args(["--offline", "optical", "inspect", str(root), "--session", DAY,
                               "--manifest-sha256", pin, "--objects", "12345", "--station", "1",
                               "--track", "10", "--ledger", str(ledger), "--cross-check"])
    result = dispatch(args, svc)
    assert result["selected"] == {"accepted": 1}
    row = strict_json(ledger.read_bytes())
    assert row["t_utc"] == TIME + "Z" and row["advisory_norad_id"] == 45678
    assert row["correlation_version"] == 1 and result["receipt"]["correlation_version"] == 2
    assert result["stations"][1]["name_conflict"] and not result["od_eligible"]
    assert result["encodings"]["added_observations"] == 0
    assert all(result["encodings"][kind]["matched"] for kind in ("iod", "tdm"))
    assert a.inspect(DAY, pin, objects=[45678])["selected"] == {}
    with pytest.raises(AcquisitionError, match="metadata"):
        _table(parquet(TR, TRACK, version=2), TRACK, strict_json(data[1]), "tracks")


@pytest.mark.parametrize("change, expected", [
    (dict(), ["accepted", "duplicate"]),
    (dict(measurement_client_uuid="n", ra_deg=16.), ["conflicted", "conflicted"]),
    (dict(measurement_client_uuid="n", quarantined=True), ["accepted", "excluded"]),
])
def test_collisions_before_selection(change, expected):
    rows = [PT.copy(), dict(PT, **change)]
    _reconcile(dict(date=DAY), {1: {"config_versions": [3]}}, {10: dict(TR, measurements=2)}, rows)
    assert [r["status"] for r in rows] == expected


def test_unresolved_and_mismatched_track():
    rows = [dict(PT, correlation_object_norad_id=None)]
    _reconcile(dict(date=DAY), {1: {"config_versions": [3]}}, {10: dict(TR, object_norad_id=None)}, rows)
    assert rows[0]["status"] == "unresolved"
    with pytest.raises(AcquisitionError, match="mismatch"):
        _reconcile(dict(date=DAY), {1: {"config_versions": [3]}}, {10: TR}, rows)


def test_optional_reader_unavailable(monkeypatch):
    original = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == "pyarrow":
            raise ImportError
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(AcquisitionError, match="io extra"):
        _table(b"", POINT, {}, "measurements")



def test_station_product_path_cannot_escape(tmp_path):
    index, raw, *_ = fixture()
    manifest = strict_json(raw)
    manifest["products"][0]["path"] = "../station-1.json"
    pin = digest(canonical(manifest))
    index["sessions"][0]["manifest_sha256"] = pin
    network = FakeNetwork([index, manifest])
    a = service(tmp_path, network).optical(tmp_path / "bundle", offline=False)
    a.inventory(fetch=True)
    with pytest.raises(AcquisitionError, match="station product"):
        a.acquire(DAY, pin)
    assert len(network.calls) == 2


def test_alternate_edition_reports_precision_mismatch_without_adding_weight(tmp_path):
    index, raw, *files = fixture(real_format=True)
    manifest = strict_json(raw)
    files[-1] = files[-1].replace(b"15.000000", b"15.000001")
    manifest["products"][-1]["sha256"] = digest(files[-1])
    pin = digest(canonical(manifest))
    index["sessions"][0]["manifest_sha256"] = pin
    a = service(tmp_path, FakeNetwork([index, manifest, *files])).optical(tmp_path / "bundle", offline=False)
    a.inventory(fetch=True)
    a.acquire(DAY, pin)
    r = a.inspect(DAY, pin, cross_check=True)
    assert r["encodings"]["tdm"] == dict(matched=False, missing=1, unexpected=1, rows=1)
    assert r["encodings"]["iod_expected_by_status"] == {"accepted": 1}
    assert r["encodings"]["added_observations"] == 0
