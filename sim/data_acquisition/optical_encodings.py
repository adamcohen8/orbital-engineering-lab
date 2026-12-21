"""Compare SatNOGS station-night exports to Parquet. Never add observations."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from math import isfinite

from .satnogs import require


def _iod(raw, station_code):
    """Format 2, epoch 5. Coordinates in 0.001 time minutes and 0.01 arcminutes."""
    for line in raw.decode("ascii").splitlines():
        require(len(line) == 66 and line[44:46] == "25" and line[54] in "+-"
                and line[16:20].strip() == station_code and line[23:40].isdigit(),
                "Unsupported SatNOGS IOD profile.")
        number = line[:5]
        if not number.isdigit():
            number = str(10 + "ABCDEFGHJKLMNPQRSTUVWXYZ".index(number[0])) + number[1:]
        h, m = int(line[47:49]), int(line[49:54])
        d, arcmin = int(line[55:57]), int(line[57:61])
        require(0 <= h < 24 and 0 <= m < 60000 and 0 <= arcmin < 6000
                and 0 <= d * 6000 + arcmin <= 540000, "Invalid IOD angle.")
        yield int(number), line[23:40], h * 60000 + m, int(line[54] + "1") * (d * 6000 + arcmin)


def _tdm(raw, station):
    """SatNOGS KVN 2.0 only. Preserve the stated EME2000 label."""
    state, pending, track = "header", None, None
    header = {}
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line == "META_START":
            require(state in ("header", "end") and header.get("CCSDS_TDM_VERS") == "2.0",
                    "Expected optical KVN TDM 2.0.")
            state, meta, track = "metadata", {}, None
        elif line == "META_STOP":
            required = dict(TIME_SYSTEM="UTC", REFERENCE_FRAME="EME2000", ANGLE_TYPE="RADEC",
                            PARTICIPANT_1=f"SATNOGS-OPTICAL-{station:04d}", MODE="SEQUENTIAL", PATH="2,1")
            require(state == "metadata" and track and required.items() <= meta.items()
                    and meta.get("PARTICIPANT_2", "").isdigit(), "Unsupported TDM metadata.")
            state = "ready"
        elif line == "DATA_START":
            require(state == "ready", "Unexpected TDM data.")
            state = "data"
        elif line == "DATA_STOP":
            require(state == "data" and pending is None, "Unpaired TDM angles.")
            state = "end"
        else:
            key, sep, value = (p.strip() for p in line.partition("="))
            require(sep, "Expected TDM KVN.")
            if key == "COMMENT":
                if state == "metadata" and value.startswith("track "):
                    require(track is None, "Duplicate TDM track ID.")
                    track = int(value[6:])
                continue
            if state in ("header", "metadata"):
                fields = header if state == "header" else meta
                require(key not in fields, "Duplicate TDM field.")
                fields[key] = value
                continue
            require(state == "data" and key == ("ANGLE_1" if pending is None else "ANGLE_2"),
                    "Unsupported TDM observable.")
            time, angle = value.split()
            dt = datetime.fromisoformat(time)
            require(dt.tzinfo is None and isfinite(float(angle)), "Invalid TDM time or angle.")
            if pending is None:
                pending = (dt, float(angle))
            else:
                require(dt == pending[0], "TDM angle epochs differ.")
                yield track, int(meta["PARTICIPANT_2"]), dt, pending[1], float(angle)
                pending = None
    require(state == "end", "Incomplete station-night TDM.")


def compare_encodings(manifest, files, tracks, rows):
    observed_iod, observed_tdm = Counter(), Counter()
    for info in manifest["per_station"]:
        n = info["station_id"]
        key = f"station-{n}-{manifest['date']}"
        observed_iod.update((n, *item) for item in _iod(files[key + ".iod"], info["iod_station_code"]))
        observed_tdm.update((n, *item) for item in _tdm(files[key + ".tdm"], n))
    iod_count, tdm_count = sum(observed_iod.values()), sum(observed_tdm.values())
    iod_statuses = Counter()
    for row in rows:
        n, track_id = row["station_id"], row["track_id"]
        track = tracks[track_id]
        obj = track["object_norad_id"]
        dt = row["t_utc"]
        ra, dec = row["ra_deg"], row["dec_deg"]
        if not track["stellar"] and not row["quarantined"]:
            iod_statuses[row["status"]] += 1
            # SatNOGS truncates microseconds, including immediately before midnight.
            time = dt.isoformat(timespec="milliseconds")[:23].translate(_STRIP)
            observed_iod[n, obj or track["iod_number"], time, round(ra * 4000) % 1440000, round(dec * 6000)] -= 1
        if obj and row["status"] == "accepted":
            observed_tdm[n, track_id, obj, dt.replace(tzinfo=None), round(ra, 6), round(dec, 6)] -= 1

    def result(counter, count):
        return dict(rows=count, missing=sum((-counter).values()), unexpected=sum((+counter).values()),
                    matched=not any(counter.values()))

    return dict(iod=result(observed_iod, iod_count), tdm=result(observed_tdm, tdm_count),
                iod_expected_by_status=dict(iod_statuses),
                tdm_expected_population="accepted only",
                iod_precision="UTC truncated to ms, RA 0.001 min, Dec 0.01 arcmin, no track UUID",
                tdm_precision="UTC us, RA/Dec 1e-6 deg, no per-row sigma",
                frame_check="Numeric comparison only. TDM states EME2000, Parquet states ICRS.",
                added_observations=0)


_STRIP = str.maketrans("", "", "-T:.")
