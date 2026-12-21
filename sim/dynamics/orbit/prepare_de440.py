"""Prepare versioned Earth ONP resources from a user-supplied DE440s BSP."""

from __future__ import annotations

import argparse
import hashlib
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .de440_hpop import jd_utc_to_jd_tdb
from .earth_planets import SOURCE_SHA256, SYSTEMS, EarthPlanets
from .epoch import datetime_to_julian_date

_SPK_TARGET_BY_BODY = {
    "earthmoon": 3,
    "moon": 301,
    "sun": 10,
    "mercury": 1,
    "venus": 2,
    "mars": 4,
    "jupiter": 5,
    "saturn": 6,
    "uranus": 7,
    "neptune": 8,
    "pluto": 9,
}


def _read_spk_segments(path: Path) -> list[dict[str, Any]]:
    raw = path.read_bytes()
    if raw[:7] != b"DAF/SPK":
        raise ValueError(f"Not a binary SPK DAF file: {path}")
    endian_text = raw[88:96].decode("ascii", errors="ignore")
    if endian_text == "LTL-IEEE":
        endian = "<"
    elif endian_text == "BIG-IEEE":
        endian = ">"
    else:
        raise ValueError(f"Unsupported SPK endian marker '{endian_text}' in {path}")
    nd, ni = struct.unpack(endian + "ii", raw[8:16])
    if (nd, ni) != (2, 6):
        raise ValueError(f"Expected SPK summaries with ND=2, NI=6; got ND={nd}, NI={ni}")
    initial_summary_record, _final_summary_record, _free_addr = struct.unpack(endian + "iii", raw[76:88])
    summary_words = int(nd + (ni + 1) // 2)
    out: list[dict[str, Any]] = []
    record = int(initial_summary_record)
    visited = set()
    while record:
        if record in visited or record < 1 or 1024 * record > len(raw):
            raise ValueError("Invalid SPK summary record chain")
        visited.add(record)
        offset = (record - 1) * 1024
        next_record, _prev_record, summary_count = struct.unpack(endian + "ddd", raw[offset : offset + 24])
        summary_offset = offset + 24
        for i in range(int(summary_count)):
            chunk = raw[summary_offset + i * summary_words * 8 : summary_offset + (i + 1) * summary_words * 8]
            start_et, end_et = struct.unpack(endian + "dd", chunk[:16])
            target, center, frame, data_type, start_addr, end_addr = struct.unpack(endian + "iiiiii", chunk[16:40])
            out.append(
                {
                    "start_et_s": float(start_et),
                    "end_et_s": float(end_et),
                    "target": int(target),
                    "center": int(center),
                    "frame": int(frame),
                    "data_type": int(data_type),
                    "start_addr": int(start_addr),
                    "end_addr": int(end_addr),
                    "endian": endian,
                    "raw": raw,
                }
            )
        record = int(next_record)
    return out


def _segment_words(segment: dict[str, Any]) -> np.ndarray:
    raw = segment["raw"]
    endian = segment["endian"]
    start_addr = int(segment["start_addr"])
    end_addr = int(segment["end_addr"])
    count = end_addr - start_addr + 1
    start_byte = (start_addr - 1) * 8
    return np.array(struct.unpack(endian + ("d" * count), raw[start_byte : start_byte + count * 8]), dtype=float)


def _extract_type2_records(segment: dict[str, Any], *, start_tdb: float, end_tdb: float) -> dict[str, np.ndarray]:
    if int(segment["data_type"]) != 2:
        raise ValueError(f"Only SPK Type 2 Chebyshev position segments are supported; got type {segment['data_type']}.")
    words = _segment_words(segment)
    init_et_s, intlen_s, rsize_raw, n_records_raw = words[-4:]
    record_size = int(round(float(rsize_raw)))
    n_records = int(round(float(n_records_raw)))
    coeff_count = int((record_size - 2) // 3)
    if record_size != 2 + 3 * coeff_count:
        raise ValueError(f"Unexpected SPK Type 2 record size {record_size}.")
    records = words[: record_size * n_records].reshape((n_records, record_size))
    record_start_jd = 2451545.0 + (float(init_et_s) + np.arange(n_records, dtype=float) * float(intlen_s)) / 86400.0
    record_end_jd = record_start_jd + float(intlen_s) / 86400.0
    keep = (record_end_jd >= float(start_tdb)) & (record_start_jd <= float(end_tdb))
    if not np.any(keep):
        raise ValueError("No SPK records overlap the requested time span.")
    selected = records[keep, :]
    return {
        "start_jd_tdb": record_start_jd[keep],
        "end_jd_tdb": record_end_jd[keep],
        "coeffs": np.array(coeff_count, dtype=np.int64),
        "segments": np.array(1, dtype=np.int64),
        "span_days": np.array(float(intlen_s) / 86400.0, dtype=float),
        "x": selected[:, 2 : 2 + coeff_count],
        "y": selected[:, 2 + coeff_count : 2 + 2 * coeff_count],
        "z": selected[:, 2 + 2 * coeff_count : 2 + 3 * coeff_count],
    }


def _build_payload_from_spk(
    *,
    source_path: Path,
    start_utc: datetime,
    end_utc: datetime,
    bodies: tuple[str, ...],
) -> tuple[dict[str, Any], int]:
    start_tdb = jd_utc_to_jd_tdb(datetime_to_julian_date(start_utc))
    end_tdb = jd_utc_to_jd_tdb(datetime_to_julian_date(end_utc))
    segments = _read_spk_segments(source_path)
    by_target = {int(seg["target"]): seg for seg in segments}
    payload: dict[str, Any] = {
        "format_version": np.array("oel_de440_light_v1"),
        "coordinate_contract": np.array("oel.de440.geocentric_moon.v1"),
        "source": np.array(str(source_path)),
        "start_utc": np.array(start_utc.isoformat()),
        "end_utc": np.array(end_utc.isoformat()),
        "row_start_jd_tdb": np.array([start_tdb], dtype=float),
        "row_end_jd_tdb": np.array([end_tdb], dtype=float),
        "bodies": np.array(bodies),
    }
    row_count = 0
    for body in bodies:
        target = _SPK_TARGET_BY_BODY.get(body)
        if target is None or target not in by_target:
            raise ValueError(f"SPK source does not contain a segment for body '{body}'.")
        segment = by_target[target]
        if int(segment["frame"]) != 1:
            raise ValueError("DE440 light export requires J2000 SPK segments.")
        records = _extract_type2_records(segment, start_tdb=start_tdb, end_tdb=end_tdb)
        if body == "moon" and int(segment["center"]) == 3:
            # JPL planetary SPKs store both Moon (301) and Earth (399)
            # relative to the Earth-Moon barycenter (3). OEL's light format
            # requires Moon relative to Earth, not relative to the barycenter.
            earth = by_target.get(399)
            if earth is None or int(earth["center"]) != 3 or int(earth["frame"]) != 1:
                raise ValueError("Barycentric Moon export requires a matching Earth-relative-to-EMB segment.")
            earth_records = _extract_type2_records(earth, start_tdb=start_tdb, end_tdb=end_tdb)
            if any(
                not np.array_equal(records[key], earth_records[key])
                for key in ("start_jd_tdb", "end_jd_tdb", "coeffs", "segments", "span_days")
            ):
                raise ValueError("Moon/Earth SPK coefficient grids differ; cannot silently change reference center.")
            for axis in ("x", "y", "z"):
                records[axis] = records[axis] - earth_records[axis]
        elif int(segment["center"]) != (399 if body == "moon" else 0):
            raise ValueError(f"Unsupported SPK reference center for {body}.")
        row_count = max(row_count, int(np.asarray(records["x"]).shape[0]))
        payload[f"{body}_coeffs"] = records["coeffs"]
        payload[f"{body}_reference_center_id"] = np.array(399 if body == "moon" else 0, dtype=np.int64)
        payload[f"{body}_segments"] = records["segments"]
        payload[f"{body}_span_days"] = records["span_days"]
        payload[f"{body}_start_jd_tdb"] = records["start_jd_tdb"]
        payload[f"{body}_end_jd_tdb"] = records["end_jd_tdb"]
        payload[f"{body}_x"] = records["x"]
        payload[f"{body}_y"] = records["y"]
        payload[f"{body}_z"] = records["z"]
    return payload, row_count


def prepare(source: Path, destination: Path):
    if source.stat().st_size != 32726016 or hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the supported JPL de440s.bsp, check the published SHA-256")
    destination.mkdir(parents=True, exist_ok=False)
    env = {"ephemeris_mode": "de440"}
    start = datetime(2000, 1, 1, tzinfo=timezone.utc)
    end = datetime(2050, 1, 1, tzinfo=timezone.utc)
    for key, name, bodies in (
        ("de440_coeff_path", "de440_sun_moon.npz", ("earthmoon", "moon", "sun")),
        ("de440_planets_path", "de440_planets.npz", tuple(SYSTEMS)),
    ):
        payload, _ = _build_payload_from_spk(source_path=source, start_utc=start, end_utc=end, bodies=bodies)
        payload.update(source=np.array("de440s.bsp"), source_sha256=np.array(SOURCE_SHA256))
        dest = destination / name
        with dest.open("xb") as out:
            np.savez_compressed(out, **payload)
        env[key] = str(dest)
    EarthPlanets.prepare("all", 2451544.5, 1.0, env)
    return env


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path, help="New directory for the two compact coefficient files")
    args = cli.parse_args()
    for key, value in prepare(args.source, args.destination).items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
