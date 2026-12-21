"""Reconcile the paired, versioned SatNOGS tables before selecting any rows."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path

from .contracts import AcquisitionError, canonical, digest, stamp, strict_json
from .files import publish
from .optical_encodings import compare_encodings
from .satnogs import require

COMMON = dict(session="string", station_id="int32", track_id="int64", track_client_uuid="string",
              correlation_run_id="int64", correlation_version="int32", advisory_norad_id="int32")
TRACK = dict(**COMMON, object_norad_id="int32", stellar="bool", measurements="int32", iod_number="int32",
             tdm_observations="int32", correlation_elset_id="string")
POINT = dict(**COMMON, measurement_client_uuid="string", t_utc="timestamp[us, tz=UTC]",
             ra_deg="double", dec_deg="double", sigma_ra_arcsec="double", sigma_dec_arcsec="double",
             timing_sigma_ms="double", frame="string", config_version="int32", quarantined="bool",
             correlation_object_norad_id="int32")


def _table(raw, columns, manifest, label, *, extended=False):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise AcquisitionError("MISSING_DEPENDENCY", "Install the io extra for optical inspection.") from exc
    require(21 <= int(pa.__version__.split(".")[0]) < 27, "Use the supported io extra.", "MISSING_DEPENDENCY")
    table = pq.ParquetFile(pa.BufferReader(raw), arrow_extensions_enabled=False,
                           thrift_string_size_limit=2**20, thrift_container_size_limit=100000)
    md = table.metadata
    require(md.num_rows == manifest["metrics"][label] and 0 <= md.num_rows <= 500000
            and md.num_columns <= 80 and md.num_row_groups <= 1024
            and sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups)) <= 256 * 1024**2,
            "Parquet size or row count outside profile.")
    schema = table.schema_arrow
    require(len(set(schema.names)) == len(schema) and
            all(k in schema.names and str(schema.field(k).type) == v for k, v in columns.items()),
            "Unsupported optical column type or missing column.")
    meta = strict_json((schema.metadata or {}).get(b"satnogs_optical", b"{}"))
    require(meta.get("schema_version") == 1 and meta.get("session") == manifest["date"]
            and meta.get("correlation_run_id") == manifest["correlation_run_id"]
            and meta.get("licence") == "CC-BY-SA-4.0", "Unsupported or mismatched Parquet metadata.")
    optional = {"timing_source", "timing_sync_state", "epoch_refers_to", "bias_applied_ms",
                "mag", "sigma_mag", "snr", "cal_wcs_rms_arcsec", "cal_solver", "cal_distortion",
                "provenance", "advisory_elset_id"}
    extra = sorted(optional.intersection(schema.names)) if extended and label == "measurements" else []
    return table.read(columns=list(columns) + extra, use_threads=False).to_pylist()


def _stations(manifest, files):
    result = {}
    for info in manifest["per_station"]:
        n = info["station_id"]
        require(n in manifest["stations"] and n not in result, "Unexpected station.")
        doc = strict_json(files[f"station-{n}.json"])
        station = doc["station"]
        require(doc["format"]["version"] == 1 and station["id"] == n
                and doc["as_of_correlation_run_id"] == manifest["correlation_run_id"]
                and doc["licence"]["spdx"] == "CC-BY-SA-4.0", "Station provenance mismatch.")
        result[n] = dict(manifest_name=info["name"], characterisation_name=station["name"],
                         name_conflict=info["name"] != station["name"], site_verified=False,
                         config_versions=station["config_versions"], credit=doc["licence"]["credit"])
    require(set(result) == set(manifest["stations"]), "Missing station record.")
    return result


def _reconcile(manifest, stations, tracks, rows):
    groups = defaultdict(list)
    identities = defaultdict(list)
    counts = Counter()
    for row in rows:
        track = tracks.get(row["track_id"])
        require(track and row["session"] == manifest["date"] and row["station_id"] in stations
                and row["measurement_client_uuid"] and row["track_client_uuid"] and row["t_utc"]
                and row["config_version"] in stations[row["station_id"]]["config_versions"]
                and row["frame"] == "ICRS" and type(row["quarantined"]) is bool
                and all(track[k] == row[k] for k in ("station_id", "track_client_uuid", "correlation_run_id",
                                                     "correlation_version"))
                and row["correlation_object_norad_id"] == track["object_norad_id"],
                "Measurement, track or generation mismatch.")
        counts[row["track_id"]] += 1
        obj = track["object_norad_id"]
        ra, dec = row["ra_deg"], row["dec_deg"]
        require(all(v is not None and isfinite(v) for v in (ra, dec))
                and 0 <= ra < 360 and -90 <= dec <= 90, "Invalid optical direction.")
        row["status"] = ("excluded" if track["stellar"] or row["quarantined"] else
                         "unresolved" if obj is None else "accepted")
        identities[row["measurement_client_uuid"]].append(row)
        if row["status"] == "accepted":
            groups[row["station_id"], obj, row["t_utc"]].append(row)
    require(all(counts[k] == t["measurements"] for k, t in tracks.items()), "Track counts disagree.")
    for group in identities.values():
        if len(group) > 1:
            # One source identity cannot silently acquire a different track or epoch.
            if any(row != group[0] for row in group[1:]):
                for row in group:
                    row["status"] = "conflicted"
            else:
                for row in group[1:]:
                    row["status"] = "duplicate"
    for group in groups.values():
        if len(group) > 1:
            if len({(r["ra_deg"], r["dec_deg"]) for r in group}) > 1:
                for row in group:
                    row["status"] = "conflicted"
            else:
                unique = [r for r in group if r["status"] == "accepted"]
                for row in unique[1:]:
                    row["status"] = "duplicate"


def inspect_session(receipt, manifest, files, *, station=None, track=None, objects=(), ledger=None,
                    cross_check=False, extended=False):
    """Retain rejected rows and provenance. Selection never masks a collision."""
    stations = _stations(manifest, files)
    source = _table(files["tracks.parquet"], TRACK, manifest, "tracks")
    tracks = {t["track_id"]: t for t in source}
    require(len(tracks) == len(source) and all(t["session"] == manifest["date"] and t["station_id"] in stations
            and (t["object_norad_id"] is None or t["object_norad_id"] > 0)
            and t["track_id"] and t["track_client_uuid"] and type(t["stellar"]) is bool for t in source),
            "Duplicate or invalid track identity.")
    rows = _table(files["measurements.parquet"], POINT, manifest, "measurements", extended=extended)
    _reconcile(manifest, stations, tracks, rows)
    comparison = compare_encodings(manifest, files, tracks, rows) if cross_check else None
    counts = Counter(r["status"] for r in rows)
    selected = Counter()
    summary = {}
    lines = bytearray()
    for row in rows:
        key = row["track_id"]
        info = tracks[key]
        obj = info["object_norad_id"]
        if ((station is not None and row["station_id"] != station) or (track is not None and key != track)
                or (objects and obj not in objects)):
            continue
        selected[row["status"]] += 1
        time = stamp(row["t_utc"])
        group = summary.setdefault(key, dict(station_id=row["station_id"], object_id=obj, rows=0,
                                             first=row["t_utc"], last=row["t_utc"], accepted=0))
        group["rows"] += 1
        group["accepted"] += row["status"] == "accepted"
        group["first"] = min(group["first"], row["t_utc"])
        group["last"] = max(group["last"], row["t_utc"])
        lines.extend(canonical(dict(row, t_utc=time, generation=receipt["generation"],
                                    binding_sha256=receipt["binding_sha256"],
                                    correlation_elset_id=info["correlation_elset_id"])))
    for group in summary.values():
        for field in ("first", "last"):
            group[field] = stamp(group[field])
    if ledger is not None:
        publish(Path(ledger).absolute(), lines)
    return dict(receipt=receipt, stations=stations, schema_version=1, tracks=len(tracks),
                source_rows=len(rows), statuses=dict(counts), selected=dict(selected),
                selected_tracks=summary, ledger_sha256=digest(lines), encodings=comparison,
                od_eligible=False, use="Retrospective intake only. Site, timing and identities unverified.")
