"""Optional, product-specific replays. Physical calculations stay in their OEL owners."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .codec import _bytes, _digest
from .engineering import _Writer


def export_imaging(product, destination, *, selection=None):
    """Export the sampled footprint, retaining unsuccessful evaluations and support gaps."""
    from sim.dynamics.orbit.frames import eci_to_ecef_rotation
    from sim.imaging.geometry import EarthPoint
    from sim.imaging.store import ImagingReviewStore

    if Path(destination).resolve().is_relative_to(Path(product).resolve()):
        raise ValueError("Save replay outside the source product")
    with ImagingReviewStore(product) as store:
        m = store.manifest
        request = json.loads(store.query("SELECT request_json FROM imaging_analyses")[0]["request_json"])
        oid = request["object_id"]
        if selection is not None:
            if oid not in selection.objects or selection.source.database_sha256 != m["source_database_sha256"]:
                raise ValueError("Imaging source or object mismatch")
            interval = selection.interval_s
        else:
            bounds = store.query("SELECT min(start_s) AS a,max(end_s) AS b FROM imaging_collections")[0]
            interval = (bounds["a"], bounds["b"])
        context = dict(
            role="sampled imaging footprint",
            calibration="simulated",
            clock="simulation seconds",
            initial_jd_utc=m["metadata"].get("initial_jd_utc"),
            product_sha256=m["product_content_sha256"],
            request_sha256=m["request_sha256"],
            pointing=request.get("pointing"),
            payload=request.get("payload"),
            axes="ECEF",
            origin="Earth",
            units={"target_ecef_km": "km", "coarser_axis_m": "m"},
        )
        out = _Writer(m["source_database_sha256"], interval, context, selection)
        windows = {}
        for r in store.query("SELECT * FROM imaging_collections ORDER BY start_s"):
            if r["spacecraft_id"] != oid or r["payload_id"] != request["payload_id"]:
                raise ValueError("Imaging payload mismatch")
            windows[r["collection_id"]] = r
            if r["start_s"] <= interval[1] and r["end_s"] > interval[0]:
                out.add(
                    "collections",
                    max(interval[0], r["start_s"]),
                    r,
                    key=r["collection_id"],
                    epoch=r["start_s"],
                    end=r["end_s"],
                )
        if (
            selection is not None
            and selection.source.frame_model == "simple_gmst"
            and selection.source.time_scale_model == "utc_only"
            and context["initial_jd_utc"] is not None
        ):
            for sample in selection.samples:
                p = sample.states[selection.objects.index(oid)].position_km
                rot = eci_to_ecef_rotation(sample.time_s, context["initial_jd_utc"])
                out.add("sensor", sample.time_s, dict(object_id=oid, position_ecef_km=(rot @ p).tolist()))
        count = 0
        for row in store.query("SELECT * FROM imaging_point_observations ORDER BY start_s,observation_id"):
            count += 1
            window = windows[row["acquisition_id"]]
            if any(row[k] != window[k] for k in ("analysis_id", "mode", "payload_id", "spacecraft_id", "view_kind")):
                raise ValueError("Observation and acquisition mismatch")
            a, b = row["start_s"], row["end_s"]
            if a is None or b is None:
                out.missing[row["observation_id"]] = row["reason_code"]
                continue
            if a > interval[1] or b <= interval[0]:
                continue
            extra = json.loads(row.pop("extra_json"))
            meta = extra.get("metadata", {})
            row.update(
                geometry_pass=extra.get("geometry_pass"),
                pointing_source=meta.get("pointing_source_kind"),
                support_s=[extra.get("support_start_s"), extra.get("support_end_s")],
            )
            row["qualified"] = row["disposition"] == "qualifying"
            row["achieved"] = bool(
                row["view_kind"] == "simulated_acquisitions"
                and row["qualified"]
                and row["geometry_pass"]
                and row["pointing_source"] == "achieved"
                and extra.get("aperture_pass")
                and extra.get("beam_pass")
                and window["start_s"] <= a < b <= window["end_s"]
            )
            row["target_ecef_km"] = EarthPoint(
                row["point_lat_deg"], row["point_lon_deg"], row["point_height_km"]
            ).ecef_km.tolist()
            out.add("footprint", max(a, interval[0]), row, key=row["observation_id"], epoch=a, end=b if b > a else None)
        if count != m["counts"]["point_observations"]:
            raise ValueError("Truncated imaging query")
        return out.save(destination, ["collections"])


def _axes(matrix, size):
    if matrix is None:
        return None
    a = np.array(matrix, dtype=float)
    if a.shape != (size, size) or not np.isfinite(a).all() or not np.allclose(a.T, a, rtol=0, atol=1e-14):
        raise ValueError("Invalid covariance")
    vals, vectors = np.linalg.eigh(a)
    if np.min(vals) <= 0:
        raise ValueError("Unresolved covariance axes")
    return (vectors * np.sqrt(vals)).T[::-1].tolist()


def export_conjunction(problem, destination):
    """Reassess and repropagate, checking both states at the refined TCA."""
    from sim.conjunction import ConjunctionAssessmentProblem, assess_conjunction, interpolate_history, propagate_history

    p = ConjunctionAssessmentProblem.from_mapping(problem)
    product = assess_conjunction(p)
    out = _Writer(
        _digest(_bytes(product)),
        (0.0, p.duration_s),
        dict(
            role="synthetic assessment",
            clock="simulation seconds",
            problem_sha256=product["problem_sha256"],
            origin="Earth",
            axes="ECI",
            calibration="declared covariance",
            radii_m=[p.primary.hard_body_radius_m, p.secondary.hard_body_radius_m],
        ),
    )
    secondary = propagate_history(p.secondary.initial_state_eci_km_km_s, p.duration_s, p.propagation)
    cases = [("baseline", product["baseline"], {})]
    for item in product["avoidance_candidates"]:
        if not item.get("assessment_completed") or item.get("disposition") == "authoritative_history_mismatch":
            out.missing[item["name"]] = item["disposition"]
            continue
        spec = next(c for c in p.avoidance_candidates if c.name == item["name"])
        axis = {"x": 0, "y": 1, "z": 2, "r": 0, "i": 1, "c": 2}[spec.burn_component]
        cases.append(
            (
                spec.name,
                item["assessment"],
                dict(
                    burn_time_s=spec.burn_time_s,
                    burn_frame=spec.frame,
                    delta_v_m_s=np.eye(3)[axis] * item["delta_v_m_s"],
                ),
            )
        )
    for name, case, burn in cases:
        primary = propagate_history(p.primary.initial_state_eci_km_km_s, p.duration_s, p.propagation, **burn)
        tca = case["closest_approach"]
        t = tca["time_s"]
        for role, history in [("primary", primary), ("secondary", secondary)]:
            if not np.allclose(interpolate_history(history, t), tca[role + "_state_eci_km_km_s"], atol=1e-8, rtol=0):
                raise ValueError("TCA history disagreement")
            for epoch, state in zip(*history.arrays()):
                out.add("approach", float(epoch), dict(name=name, role=role, state_eci_km_km_s=state.tolist()))
        frame = case.get("encounter_frame")
        if not frame:
            out.missing[name] = "No encounter plane"
            continue
        if not np.allclose(
            np.asarray(frame["basis_rows_eci"])[:2] @ tca["relative_position_eci_km"],
            frame["plane_miss_km"],
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("Miss vector projection mismatch")
        cov = case.get("covariance_projection") or {}
        prob = case.get("probability") or {}
        out.add(
            "encounter_plane",
            t,
            dict(
                name=name,
                **frame,
                **tca,
                calibration="declared, uncalibrated",
                nearest_sample_s=float(min(primary.times_s, key=lambda x: abs(t - x))),
                radius_km=prob.get("hard_body_radius_km"),
                probability=prob,
                ellipse=_axes(cov.get("encounter_plane_covariance_km2"), 2),
                ellipsoid_eci=_axes(cov.get("combined_position_covariance_eci_km2"), 3),
            ),
            key=name,
        )
    return out.save(destination, ["encounter_plane"])


def export_forecasts(revisions, destination):
    """Sequence of (issued, assessment, trusted issue digest, trusted assessment digest)."""
    from sim.orbint.forecast import verify_forecast

    revisions = tuple(revisions)
    if not revisions:
        raise ValueError("Empty revision history")
    pins = [(pin, check) for _, _, pin, check in revisions]
    out = _Writer(
        _digest(_bytes(pins)),
        (0.0, revisions[-1][1]["data"]["delivery"]["data"]["delivered_s"]),
        dict(role="issued forecasts", clock="UTC elapsed", calibration="uncalibrated"),
    )
    prior = None
    last = 0.0
    for issued, assessment, pin, check in revisions:
        verify_forecast(issued, assessment, expected_sha256=pin, assessment_sha256=check)
        issue = issued["data"]
        vintage = issue["vintage"]["data"]
        epoch = vintage["epoch_jd_utc"]
        if epoch != out.context.setdefault("initial_jd_utc", epoch):
            raise ValueError("Different forecast clocks")
        t = issue["plan"]["issued_s"]
        delivery = assessment["data"]["delivery"]["data"]
        received = delivery["delivered_s"]
        parent = issue["parent"]
        if (
            (parent and (parent["issued_sha256"], parent["assessment_sha256"]) != prior)
            or (prior and not parent)
            or not last <= t <= received
        ):
            raise ValueError("Broken forecast lineage")
        out.add(
            "forecast",
            t,
            dict(issue_sha256=pin, parent=parent, claim=issue["claim"], revision=issue["revision"]),
            key=pin,
        )
        out.add(
            "estimate",
            t,
            {
                k: vintage[k]
                for k in ("object_id", "state", "frame", "solution", "covariance", "source_ids", "state_epoch_s")
            },
            epoch=vintage["state_epoch_s"],
        )
        comparison = issue["comparison"]["data"]
        rows = comparison["plan"]["rows"]
        for c in comparison["candidates"]:
            for attempt in c["attempts"]:
                if "prediction" in attempt:
                    for row, value in zip((r for r in rows if r["mask"]), attempt["prediction"], strict=True):
                        out.add(
                            "prediction",
                            t,
                            dict(**row, issue_sha256=pin, model=c["id"], draw=attempt["id"], prediction=value),
                        )
        obs = delivery["observations"]["data"]["values"]
        result = assessment["data"]["result"]["data"]
        for row in rows:
            key = row["row_id"]
            out.add(
                "observation",
                received,
                dict(**row, issue_sha256=pin, value=obs.get(key), withheld=key not in obs),
                epoch=row["epoch_s"],
            )
        for score in result["scores"]:
            for draw in score["score"]["draws"]:
                for key, residual in zip(score["score"]["sample_ids"], draw["residuals"], strict=True):
                    out.add(
                        "residual",
                        received,
                        dict(issue_sha256=pin, row_id=key, model=score["id"], draw=draw["index"], residual=residual),
                    )
        out.add(
            "assessment",
            received,
            dict(assessment_sha256=check, issue_sha256=pin, status=result["status"], missing=result["missing"]),
        )
        prior = (pin, check)
        last = received
    return out.save(destination)
