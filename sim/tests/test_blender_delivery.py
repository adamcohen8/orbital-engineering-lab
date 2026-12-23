"""Review limits, interrupted encoding, immutable checkpoints and full decode."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from sim.rendering import blender
from sim.rendering.blender import encoding, overlay
from sim.review.scene import timeline
from sim.tests.test_blender_overlays import fixture
from sim.tests.test_blender_playback import pair as pair
from sim.tests.test_review_scene import run as run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")))
    return digest(path)


def test_cost():
    p = blender.movie_plan(600, 30, geometry_bytes=10, texture_bytes=15, startup_s=7, frame_times_s=[1, 2, 3])
    assert p["duration_s"] == 20 and p["estimated_render_s"] == 1207 and p["size"] == [1920, 1080]
    assert p["estimated_bytes"] == sum(p["breakdown_bytes"].values())
    big = blender.movie_plan(30, 1, profile="4K", passes=("depth", "id"))
    assert big["breakdown_bytes"]["multilayer"] == 30 * 3840 * 2160 * 24
    for n, f in ((601, 60), (301, 10), (1, 0), (True, 2), (1, 61)):
        with pytest.raises(ValueError):
            blender.movie_plan(n, f)
    with pytest.raises(ValueError):
        blender.movie_plan(10, 10, frame_times_s=[0, 1])


def test_ticks():
    rows = [dict(pts=[i, 3], fps=3) for i in range(3)]

    def check(last):
        return encoding.check_ticks(f"config in time_base: 1/1000\nn: 0 pts: 0\nn: 1 pts: 333\nn: 2 pts: {last}", rows)

    assert check(667)["max_error_ticks"] < 1
    for bad in (669, 333, 100):
        with pytest.raises(ValueError):
            check(bad)


def synthetic(root, pair):
    # Thirteen ticks span two independently decodable chunks at a nondecimal rate.
    data = pair
    clock = timeline.schedule(data, fps=7, holds={1: 10})
    _, report = fixture(pair)
    report["manifest_sha256"] = clock.digest
    points = report["frames"][0]["points"]
    report["frames"] = [
        dict(
            report["frames"][0],
            frame=f.number,
            time_s=f.time_s,
            sample_index=f.sample_index,
            optics=dict(report["frames"][0]["optics"], width=1280, height=720),
            points=points,
        )
        for f in clock.frames
    ]
    root.mkdir()
    pin = data.export(root / "scene")
    (root / "frames.json").write_text(clock.to_json())
    plates = []
    for i in range(13):
        folder = root / f"{i:04}"
        folder.mkdir()
        image = folder / "color.png"
        Image.new("RGB", (1280, 720), (10 + i * 6, 32, 52)).save(image)
        meta = overlay.frame_data(clock, report, i)
        key = write(
            folder / "plate.json",
            dict(
                schema="oel.scene.plate.v1",
                passes=[],
                transparent=False,
                overlay=meta,
                sha256={"color.png": digest(image)},
            ),
        )
        plates.append(dict(index=i, sha256=key, seconds=0.0))
    resource = dict(name="synthetic", bytes=0, sha256="0" * 64)
    return write(
        root / "capture.json",
        dict(
            schema="oel.scene.capture.v1",
            manifest_sha256=pin,
            engine="CYCLES",
            passes=[],
            frames_sha256=digest(root / "frames.json"),
            plan=blender.movie_plan(13, 7, profile="720p"),
            plates=plates,
            samples=1,
            seed=0,
            device="CPU",
            blender="synthetic",
            build="test",
            resources=dict(script=resource, library=resource, external=[]),
            segments=[dict(camera="test", start=0, stop=13, projection_sha256="0" * 64)],
        ),
    )


def test_recovery(pair, tmp_path):
    source = tmp_path / "source"
    pin = synthetic(source, pair)
    cache = tmp_path / "cache"
    dest = tmp_path / "result"

    def finish(out=dest, *, budget=1 << 30, **options):
        return blender.deliver_movie(
            source,
            out,
            expected_sha256=pin,
            work_dir=cache,
            budget_bytes=budget,
            default=dict(preset="clean"),
            **options,
        )

    with pytest.raises(ValueError, match="budget"):
        finish(budget=1)
    with pytest.raises(ValueError, match="separate"):
        finish(source / "movie")

    def interrupt(n, total):
        assert (n, total) == (12, 13)
        raise InterruptedError()

    with pytest.raises(InterruptedError):
        finish(progress=interrupt)
    assert not dest.exists() and len(list(cache.glob("*/chunk.h264"))) == 1
    chunk = next(cache.glob("*/chunk.h264"))
    raw = chunk.read_bytes()
    chunk.write_bytes(b"broken")
    with pytest.raises(ValueError, match="digest"):
        finish()
    assert not dest.exists()
    chunk.write_bytes(raw)
    hashes = finish()
    assert all(digest(dest / name) == key for name, key in hashes.items())
    assert blender.verify_delivery(dest, expected_sha256=digest(dest / "hashes.json"))["frames"] == 13
    with pytest.raises(FileExistsError):
        finish()
    quality = json.loads((dest / "quality.json").read_text())
    assert quality["visual_qa_status"] == "pending_agent_review" and len(quality["decoded"]) == 13
    assert quality["timing"]["max_error_ticks"] <= 1

    def rows(out):
        return json.loads((out / "frames.json").read_text())["frames"]

    frames = rows(dest)
    assert [r["encoding"] for r in frames] == ["reused"] * 12 + ["encoded"]
    assert sum(r["hold"] for r in frames) == 10
    new = tmp_path / "edited"
    finish(new, styles={12: dict(preset="captioned", caption="One edit")})
    assert [r["disposition"] for r in rows(new)] == ["reused"] * 12 + ["composed"]
    assert rows(new)[-1]["plate_sha256"] == frames[-1]["plate_sha256"]
    assert rows(new)[-1]["still_sha256"] != frames[-1]["still_sha256"]
    # Even an updated inventory cannot make an inconsistent camera cut valid.
    mapping = json.loads((new / "frames.json").read_bytes())
    mapping["frames"][1]["camera_cut"] = True
    members = json.loads((new / "hashes.json").read_bytes())
    members["frames.json"] = write(new / "frames.json", mapping)
    inventory = write(new / "hashes.json", members)
    with pytest.raises(ValueError, match="camera cut"):
        blender.verify_delivery(new, expected_sha256=inventory)
    (source / "0000/color.png").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest"):
        finish(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_native_delivery(pair, tmp_path):
    exe = os.environ.get("OEL_TEST_BLENDER")
    if not exe:
        pytest.skip("Set OEL_TEST_BLENDER to a trusted Blender executable")
    from sim.rendering.blender.process import _environment

    pin = pair.export(tmp_path / "scene")
    blender.build_library(tmp_path / "oel_blender.zip")
    script = Path(__file__).with_name("blender_delivery_case.py").resolve()
    subprocess.run(
        [
            exe,
            "-b",
            "-t",
            "2",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
            "--",
            str(tmp_path),
            pin,
        ],
        cwd=tmp_path,
        env=_environment(tmp_path),
        timeout=120,
        check=True,
    )
    records = []
    for case, key in zip(("capture", "changed"), (tmp_path / "pins").read_text().split(), strict=True):
        dest = tmp_path / (case + "-movie")
        blender.deliver_movie(
            tmp_path / case, dest, expected_sha256=key, work_dir=tmp_path / "work", budget_bytes=1 << 30
        )
        assert (dest / "camera-0000.blend").exists() == (case == "capture")
        inventory = digest(dest / "hashes.json")
        verified = blender.verify_delivery(dest, expected_sha256=inventory)
        assert verified["manifest_sha256"] == pin and verified["frames"] == 4
        with pytest.raises(ValueError, match="digest"):
            blender.verify_delivery(dest, expected_sha256="0" * 64)
        (dest / "stills/0000.png").write_bytes(b"other")
        with pytest.raises(ValueError, match="Changed delivery"):
            blender.verify_delivery(dest, expected_sha256=inventory)
        records.append(json.loads((dest / "shot.json").read_text()))
        assert all(f["disposition"] == "composed" for f in json.loads((dest / "frames.json").read_text())["frames"])
    first, second = records
    assert first["capture"]["manifest_sha256"] == second["capture"]["manifest_sha256"] == pin
    assert first["capture"]["segments"][0]["projection_sha256"] != second["capture"]["segments"][0]["projection_sha256"]
    assert first["scene_sha256"] != second["scene_sha256"] and first["plates_sha256"] != second["plates_sha256"]
