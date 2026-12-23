"""Non-Earth model tracks cannot be mistaken for review samples."""

import hashlib
import json
from io import BytesIO
from zipfile import ZipFile

import pytest

from sim.rendering import blender
from sim.rendering.blender.package import library_bytes


def case():
    return dict(
        model="Two-body geometry fixture",
        source_sha256="a" * 64,
        primaries=("first", "second"),
        times_s=[0.0, 2.0, 9.0],
        tracks={
            k: dict(
                positions_km=[[j, t * 0.001, 0] for t in (0, 2, 9)],
                dimensions_m=[4, 2, 1],
                q_bn=None if j == 2 else [[1, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]],
            )
            for j, k in enumerate(("first", "second", "particle"))
        },
    )


def test_local_binary(tmp_path):
    path = tmp_path / "binary.json"
    pin = blender.export_binary(path, **case())
    data = blender.load_binary(path, expected_sha256=pin)
    assert data.primaries == ("first", "second")
    assert data.times_s == (0, 2, 9)
    assert data.tracks["second"].dimensions_m == (4, 2, 1)
    assert data.pose("first", 1, origin_km=(0, 0, 0)) == ((0, 2, 0), (0, 0, 0, 1))
    for origin in ((0, 0, 0), (100000.0, 12.0, -9.0)):
        p, q = data.pose("particle", 2, origin_km=origin)
        a, _ = data.pose("second", 2, origin_km=origin)
        assert q is None and p[0] - a[0] == pytest.approx(1000)
    with pytest.raises(IndexError):
        data.pose("particle", -1, origin_km=origin)
    with pytest.raises(FileExistsError):
        blender.export_binary(path, **case())
    with pytest.raises(ValueError, match="digest"):
        blender.load_binary(path, expected_sha256="0" * 64)
    with ZipFile(BytesIO(library_bytes())) as z:
        assert "oel_blender/binary.py" in z.namelist()


@pytest.mark.parametrize(
    "field,value",
    [
        ("time", "JD"),
        ("frame", "ECI"),
        ("position", "m"),
        ("kind", "measurement"),
        ("times_s", [0, 1, 1]),
        ("primaries", ["first", "first"]),
        ("source_sha256", ""),
        ("script", "x.py"),
    ],
)
def test_binary_refuses_incompatible_declarations(tmp_path, field, value):
    path = tmp_path / "binary.json"
    blender.export_binary(path, **case())
    d = json.loads(path.read_bytes())
    d[field] = value
    raw = json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        blender.load_binary(path, expected_sha256=hashlib.sha256(raw).hexdigest())


@pytest.mark.parametrize(
    "field,value",
    [
        ("q_bn", [[0] * 4] * 3),
        ("dimensions_m", [1, 0, 1]),
        ("q_bn", [[1, 0, 0, 0]]),
        ("positions_km", [[1, 2, 3]]),
        ("positions_km", [[float("nan"), 0, 0]] * 3),
    ],
)
def test_binary_requires_consistent_geometry(tmp_path, field, value):
    path = tmp_path / "bad"
    d = case()
    d["tracks"]["second"][field] = value
    with pytest.raises(ValueError):
        blender.export_binary(path, **d)
    assert not path.exists()
