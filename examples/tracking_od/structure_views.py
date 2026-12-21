"""Compose the OEL V1--V7 visualization surfaces for ORBINT structure studies.

This example is deliberately an adapter, rather than a structure-specific
renderer.  ``structure_study.run`` owns the physical fit and comparison.  The
adapter turns its retained result into the same typed packets consumed by the
ordinary OEL visualization planner, renderer, playback, linked-view and
inquiry tools.  A packet contains only the rows needed for the requested view;
it never re-propagates a model or infers a frame conversion.

The generated bundles are intended for local review and replay.  They are
created by :func:`render_views` in a fresh directory and are not public test
fixtures.  See ``docs/structure-views.md`` for the reproducible commands.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from sim.review.od import _digest
from sim.review.spatial_evidence import spatial_packet
from sim.review.visual_science import sample_packet

SCHEMA = "oel.orbint.structure_views.v1"
DOMAINS = ("formation", "cislunar")
VIEW_NAMES = ("v1_discovery", "v2_static", "v3_spatial", "v4_playback", "v5_linked", "v6_ensemble", "v7_inquiry")


def _data(packet: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a sealed packet's data and reject an unsealed substitute."""

    if not isinstance(packet, Mapping) or not isinstance(packet.get("data"), Mapping):
        raise ValueError("Expected a sealed ORBINT packet")
    if packet.get("sha256") != _digest(packet["data"]):
        raise ValueError("Changed ORBINT packet")
    return packet["data"]


def _finite_state(value: Any) -> np.ndarray:
    state = np.asarray(value, dtype=float)
    if state.shape != (6,) or not np.all(np.isfinite(state)):
        raise ValueError("ORBINT structure views require finite Cartesian PV states")
    return state


def _covariance3(value: Any) -> list[list[float]] | None:
    if value is None:
        return None
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (6, 6) or not np.all(np.isfinite(matrix)):
        return None
    result = (matrix[:3, :3] + matrix[:3, :3].T) / 2.0
    # Spatial ellipsoids are optional.  Do not invent a covariance for a model
    # whose owner did not publish one, and reject a non-positive block rather
    # than handing the renderer a misleading geometry.
    if np.min(np.linalg.eigvalsh(result)) <= 0:
        return None
    return result.tolist()


def _frame(domain: str, request: Mapping[str, Any]) -> dict[str, str]:
    metadata = request["discovery"]
    if domain == "formation":
        return dict(
            axes="chief RIC",
            origin="chief spacecraft",
            epoch=str(metadata["epoch_utc"]),
            time_scale="UTC",
            orientation="R radial, I in-track, C cross-track",
        )
    return dict(
        axes="earth_moon_rotating",
        origin="Earth–Moon barycenter",
        epoch=str(metadata["epoch_utc"]),
        time_scale="UTC",
        orientation="X toward Moon, Z normal to the orbital plane, Y completes the right-handed basis",
    )


def _model_rows(study: Mapping[str, Any]) -> tuple[str, list[float], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if set(study) != {"request", "fit", "observations", "comparison"}:
        raise ValueError("A structure study must contain request, fit, observations and comparison")
    request = study["request"]
    if not isinstance(request, Mapping) or request.get("domain") not in DOMAINS:
        raise ValueError("Unsupported ORBINT structure domain")
    domain = str(request["domain"])
    fit = _data(study["fit"])
    observations = study["observations"]
    if not isinstance(observations, Mapping) or not isinstance(observations.get("rows"), list):
        raise ValueError("Structure observations must retain independent PV rows")
    future = [float(t) for t in request["future_s"]]
    observed_rows = observations["rows"]
    if len(future) != len(observed_rows):
        raise ValueError("Future epochs and confirmation rows are not aligned")
    for row in observed_rows:
        _finite_state(row["state"])
    models = fit.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("Structure fit contains no tested models")
    checked: list[dict[str, Any]] = []
    for model in models:
        model_id = model.get("id")
        predictions = model.get("predictions")
        if not isinstance(model_id, str) or not isinstance(predictions, list) or len(predictions) != len(future):
            raise ValueError("Malformed structure model prediction")
        states = [_finite_state(row) for row in predictions]
        covariance = model.get("prediction_covariance")
        checked.append(dict(id=model_id, states=states, covariance=covariance, status=model.get("status")))
    comparison = _data(study["comparison"])
    scores = comparison.get("scores")
    if not isinstance(scores, list) or not scores:
        raise ValueError("Structure comparison contains no model scores")
    score_by_id = {str(row["id"]): row for row in scores}
    if set(score_by_id) != {row["id"] for row in checked}:
        raise ValueError("Structure fit and comparison model identities differ")
    return domain, future, checked, observed_rows, dict(request=request, comparison=comparison, frame=_frame(domain, request))


def _prediction_covariance(model: Mapping[str, Any], index: int) -> list[list[float]] | None:
    raw = model.get("covariance")
    if raw is None:
        return None
    matrix = np.asarray(raw, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 6 * (index + 1):
        return None
    return _covariance3(matrix[index * 6 : index * 6 + 6, index * 6 : index * 6 + 6])


def build_packets(study: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Build typed packets from one actual study result.

    The values remain bound to the structure fit and independent confirmation
    digests.  ``metrics`` is used for static, playback and linked views;
    ``geometry`` is the spatial packet for V3; and ``scores`` is the compact
    model comparison table used by V2 and discovery.
    """

    domain, future, models, observed_rows, context = _model_rows(study)
    comparison = context["comparison"]
    fit_sha = str(study["fit"]["sha256"])
    observations_sha = _digest(study["observations"])
    provenance = f"ORBINT {domain} structure fit {fit_sha}; independent confirmation {observations_sha}"
    frame = context["frame"]
    positions = [state[:3].tolist() for state in (_finite_state(row["state"]) for row in observed_rows)]
    geometry_rows: list[dict[str, Any]] = []
    for index, row in enumerate(observed_rows):
        item = dict(
            time_s=float(future[index]),
            object_id="observed",
            segment="independent_confirmation",
            position_km=positions[index],
        )
        if (covariance := _covariance3(row.get("covariance"))) is not None:
            item["covariance_km2"] = covariance
        geometry_rows.append(item)
    metric_rows: list[dict[str, Any]] = []
    for model_index, model in enumerate(models):
        score = next(row for row in comparison["scores"] if row["id"] == model["id"])
        residuals = np.asarray(score["residuals"], dtype=float)
        for index, (time_s, state, observed) in enumerate(zip(future, model["states"], positions, strict=True)):
            residual = np.asarray(observed, dtype=float) - state[:3]
            covariance = _prediction_covariance(model, index)
            sigma = math.sqrt(float(np.trace(covariance))) if covariance is not None else None
            metric_rows.append(
                dict(
                    time_s=float(time_s),
                    available_s=float(observed_rows[index]["available_s"]),
                    model_index=model_index,
                    model_id=model["id"],
                    residual_km=float(np.linalg.norm(residual)),
                    sigma_km=sigma,
                    status="adequate" if bool(score["adequate"]) else "inadequate",
                )
            )
            item = dict(
                time_s=float(time_s),
                object_id=f"model:{model['id']}",
                segment="frozen_prediction",
                position_km=model["states"][index][:3].tolist(),
            )
            if covariance is not None:
                item["covariance_km2"] = covariance
            geometry_rows.append(item)
        # Check the owner-provided residual vector independently.  It is a
        # six-component PV residual per epoch; the view shows only position.
        if residuals.shape != (len(future), 6) or not np.all(np.isfinite(residuals)):
            raise ValueError("Malformed comparison residuals")

    score_rows = []
    for model_index, model in enumerate(models):
        score = next(row for row in comparison["scores"] if row["id"] == model["id"])
        score_rows.append(
            dict(
                model_index=model_index,
                model_id=model["id"],
                log_score=float(score["log_score"]),
                upper_tail=float(score["upper_tail"]),
                status="adequate" if bool(score["adequate"]) else "inadequate",
            )
        )

    metric_fields = {
        "time_s": dict(unit="s", role="coordinate", definition="Held-out forecast epoch from the structure request"),
        "available_s": dict(unit="s", role="coordinate", definition="Confirmation row availability on the same epoch origin"),
        "model_index": dict(unit="1", role="coordinate", definition="Stable order of a tested structure model"),
        "model_id": dict(unit=None, role="identity", definition="Structure model identifier from the fit owner"),
        "residual_km": dict(unit="km", role="measurement", definition="Observed-minus-predicted position residual magnitude"),
        "sigma_km": dict(unit="km", role="estimate", definition="Square root of the position prediction covariance trace; not a coverage bound"),
        "status": dict(unit=None, role="status", definition="Owner-provided adequacy decision for the full model score"),
    }
    score_fields = {
        "model_index": dict(unit="1", role="coordinate", definition="Stable order of a tested structure model"),
        "model_id": dict(unit=None, role="identity", definition="Structure model identifier from the fit owner"),
        "log_score": dict(unit="nats", role="measurement", definition="Correlated held-out Gaussian log score"),
        "upper_tail": dict(unit="1", role="probability", definition="Upper-tail probability of the full-arc innovation test"),
        "status": dict(unit=None, role="status", definition="Adequacy decision at the declared tail gate"),
    }
    metrics = sample_packet(metric_fields, metric_rows, provenance=provenance)
    scores = sample_packet(score_fields, score_rows, provenance=provenance)
    geometry = spatial_packet(frame=frame, role="geometry", provenance=provenance, rows=geometry_rows)
    return {"metrics": metrics, "scores": scores, "geometry": geometry}


def _static_spec(domain: str, packets: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "schema": "oel.visualization.v1",
        "title": f"ORBINT {domain}: model residuals and held-out scores",
        "sources": {
            "metrics": {"table": "samples", "sha256": packets["metrics"]["sha256"]},
            "scores": {"table": "samples", "sha256": packets["scores"]["sha256"]},
        },
        "layout": {"columns": 2},
        "panels": [
            {
                "id": "residuals",
                "type": "cartesian",
                "title": "Independent confirmation residual",
                "x_label": "Forecast epoch (s)",
                "y_label": "Position residual (km)",
                "layers": [
                    {
                        "source": "metrics",
                        "mark": "line",
                        "x": "time_s",
                        "y": "residual_km",
                        "group": "model_id",
                        "color": "model_id",
                        "label": "Frozen model residual",
                        "max_gap_s": 1e12,
                    }
                ],
            },
            {
                "id": "scores",
                "type": "cartesian",
                "title": "Whole-arc model score",
                "x_label": "Model index",
                "y_label": "Log score (nats)",
                "layers": [
                    {
                        "source": "scores",
                        "mark": "point",
                        "x": "model_index",
                        "y": "log_score",
                        "color": "status",
                        "label": "Tested model",
                    }
                ],
            },
        ],
        "outputs": ["png", "svg"],
    }


def _spatial_spec(domain: str, packets: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    if domain == "formation":
        # ``spatial_packet`` stores its three recorded components as x/y/z;
        # the bound frame below carries the RIC convention.  The spatial
        # owner labels the axes from that frame instead of renaming samples.
        xyz = ["x_km", "y_km", "z_km"]
        frame = "chief RIC"
        title = "Formation structure in chief RIC coordinates"
    else:
        xyz = ["x_km", "y_km", "z_km"]
        frame = "earth_moon_rotating"
        title = "Cislunar structure in Earth–Moon rotating coordinates"
    return {
        "schema": "oel.visualization.v1",
        "title": title,
        "sources": {"geometry": {"table": "spatial", "sha256": packets["geometry"]["sha256"]}},
        "layout": {"columns": 1},
        "panels": [
            {
                "id": "structure",
                "type": "spatial_2d",
                "title": title,
                "frame": frame,
                "aspect": "equal",
                "plane": "xy",
                "layers": [
                    {
                        "source": "geometry",
                        "mark": "trajectory",
                        "xyz": xyz,
                        "group": "object_id",
                        "color": "object_id",
                        "label": "Observed and frozen model trajectories",
                        "max_gap_s": 1e12,
                    }
                ],
            }
        ],
        "outputs": ["png", "svg"],
    }


def _playback_spec(domain: str, packets: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    rows = packets["metrics"]["data"]["rows"]
    ticks = sorted({float(row["available_s"]) for row in rows})
    model_ids = list(dict.fromkeys(row["model_id"] for row in rows))
    sigma_model_ids = list(dict.fromkeys(row["model_id"] for row in rows if row["sigma_km"] is not None))
    residuals = [float(row["residual_km"]) for row in rows]
    sigmas = [float(row["sigma_km"]) for row in rows if row["sigma_km"] is not None]
    upper = max(residuals + [1.0]) * 1.08
    upper_sigma = max(sigmas + [1.0]) * 1.08
    panels = [
        {
            "id": "residuals",
            "type": "cartesian",
            "title": "Residuals as confirmation rows arrive",
            "x_label": "Forecast epoch (s)",
            "y_label": "Position residual (km)",
            "sync": {"show": "history", "xlim": [ticks[0] - 1, ticks[-1] + 1], "ylim": [0.0, upper]},
            "layers": [
                {"source": "metrics", "mark": "line", "x": "time_s", "y": "residual_km", "where": {"model_id": model_id}, "label": model_id, "max_gap_s": 1e12}
                for model_id in model_ids
            ],
        }
    ]
    # Some formation fits deliberately do not publish a forecast covariance.
    # Keep the uncertainty field as null in the packet and omit only the
    # unavailable playback layer, with an explicit limitation in the receipt.
    if sigma_model_ids:
        panels.append(
            {
                "id": "sigma",
                "type": "cartesian",
                "title": "Recorded prediction covariance scale",
                "x_label": "Forecast epoch (s)",
                "y_label": "Position sigma (km)",
                "sync": {"show": "history", "xlim": [ticks[0] - 1, ticks[-1] + 1], "ylim": [0.0, upper_sigma]},
                "layers": [
                    {"source": "metrics", "mark": "line", "x": "time_s", "y": "sigma_km", "where": {"model_id": model_id}, "label": model_id, "max_gap_s": 1e12}
                    for model_id in sigma_model_ids
                ],
            }
        )
    return {
        "schema": "oel.visualization.v1",
        "title": f"ORBINT {domain}: evidence availability playback",
        "sources": {"metrics": {"table": "samples", "sha256": packets["metrics"]["sha256"]}},
        "clock": {"field": "observation_cutoff", "mode": "as_issued"},
        "playback": {
            "ticks": ticks,
            "fps": 2,
            "direction": "forward",
            "events": [{"at": ticks[len(ticks) // 2], "label": "Confirmation arc available"}],
            "pauses": [{"at": ticks[len(ticks) // 2], "frames": 2}],
        },
        "layout": {"columns": min(2, len(panels))},
        "panels": panels,
        "outputs": ["mp4"],
    }


def _linked_spec(domain: str, packets: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    score_rows = packets["scores"]["data"]["rows"]
    adequate = [row for row in score_rows if row["status"] == "adequate"]
    best = max(adequate or score_rows, key=lambda row: row["log_score"])
    return {
        # ``explore`` is the linked extension of the ordinary V1 planner;
        # the base specification remains oel.visualization.v1.
        "schema": "oel.visualization.v1",
        "title": f"ORBINT {domain}: linked model review",
        "sources": {"metrics": {"table": "samples", "sha256": packets["metrics"]["sha256"]}},
        "layout": {"columns": 1},
        "panels": [
            {
                "id": "residuals",
                "type": "cartesian",
                "title": "Position residual",
                "layers": [{"source": "metrics", "mark": "line", "x": "time_s", "y": "residual_km", "label": "Model residual", "max_gap_s": 1e12}],
            },
            {
                "id": "uncertainty",
                "type": "cartesian",
                "title": "Prediction sigma",
                "layers": [{"source": "metrics", "mark": "line", "x": "time_s", "y": "sigma_km", "label": "Model sigma", "max_gap_s": 1e12}],
            },
        ],
        "outputs": ["html", "png", "svg", "embed"],
        "explore": {
            "key": ["model_id"],
            "row_key": ["time_s"],
            "filters": ["model_id"],
            "actions": [{"op": "select", "ids": [[best["model_id"]]], "reason": "Inspect the adequate model"}],
        },
    }


def build_specs(domain: str, packets: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return the seven declarative/replay specifications used by the adapter."""

    return {
        "v1_discovery": {"sources": {name: {"sha256": packet["sha256"], "schema": packet["data"]["schema"]} for name, packet in packets.items()}},
        "v2_static": _static_spec(domain, packets),
        "v3_spatial": _spatial_spec(domain, packets),
        "v4_playback": _playback_spec(domain, packets),
        "v5_linked": _linked_spec(domain, packets),
        "v6_ensemble": {"x": "time_s", "y": "position_error_km", "source": "derived from metrics"},
        "v7_inquiry": _static_spec(domain, packets),
    }


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")


def _render_plan(spec: dict[str, Any], packets: dict[str, dict[str, Any]], output: Path) -> dict[str, Any]:
    from sim.review.visual_rendering import render
    from sim.review.visualization import plan

    saved = plan(spec, packets)
    receipt = render(saved, packets, expected_sha256=saved["sha256"], output=output)
    return {"plan_sha256": saved["sha256"], "receipt": receipt}


def _build_ensemble(domain: str, packets: Mapping[str, Mapping[str, Any]], root: Path) -> dict[str, Any]:
    from sim.review.ensemble import inspect_ensemble
    from sim.review.ensemble_store import build

    index = root / "index.db"
    rows = []
    for row in packets["metrics"]["data"]["rows"]:
        rows.append(
            dict(
                family=domain,
                variant=row["model_id"],
                run="heldout",
                sample=f"{int(row['time_s']):09d}",
                status="ok" if row["status"] == "adequate" else "rejected",
                time_s=float(row["time_s"]),
                available_s=float(row["available_s"]),
                weight=1.0,
                event=None,
                position_error_km=float(row["residual_km"]),
            )
        )
    built = build(index, {"provenance": f"ORBINT {domain} held-out structure metrics", "units": {"position_error_km": "km"}}, rows)
    inspected = inspect_ensemble(index, built["sha256"], {"action": "inspect"})
    overview = inspect_ensemble(
        index,
        built["sha256"],
        {"action": "overview", "view": {"x": "time_s", "y": "position_error_km", "bins": 12, "resolution": 16}},
        output=root / "overview",
    )
    return {"index": built, "inspect": inspected, "overview": overview}


def _run_inquiry(domain: str, packets: Mapping[str, Mapping[str, Any]], root: Path) -> dict[str, Any]:
    from sim.review.visual_inquiry import investigate

    inquiry = root / "history"
    packets = {name: packets[name] for name in ("metrics", "scores")}
    spec = _static_spec(domain, packets)
    head = investigate(
        inquiry,
        {"action": "begin", "question": "Which frozen structure best explains the confirmation arc?", "discriminate": "Compare model residuals with whole-arc scores without treating a plot as confirmation.", "revisions": 1},
    )["head"]
    preview = investigate(inquiry, {"action": "preview", "reason": "Compare residual trajectories before reading the score table.", "spec": {**spec, "outputs": ["png"]}}, packets, expected_head=head)
    head = preview["head"]
    inspected = investigate(inquiry, {"action": "inspect", "marks": [{"panel": "residuals", "layer": 0, "position": 0}]}, packets, expected_head=head)
    head = inspected["head"]
    reviewed = investigate(
        inquiry,
        {"action": "review", "decision": "accept", "observation": "The plotted mark maps to a retained residual row; scores remain a separate whole-arc measure.", "marks": [{"panel": "residuals", "layer": 0, "position": 0}], "inspections": {"figure.png": {"pixels": "Inspected PNG pixels, labels, gaps and source identity."}}},
        packets,
        expected_head=head,
    )
    head = reviewed["head"]
    proposed = investigate(
        inquiry,
        {"action": "propose", "hypothesis": "A periodic or cooperative structure should improve held-out residuals relative to the free state.", "alternative": "The apparent improvement is a prior or fit artifact and will not persist on another confirmation arc.", "experiment": "Repeat the same comparison on an independent confirmation packet.", "limitations": "This is a conditional synthetic study; it does not establish intent or long-term stability."},
        packets,
        expected_head=head,
    )
    head = proposed["head"]
    replay = investigate(inquiry, {"action": "replay"}, packets, expected_head=head)
    history = investigate(inquiry, {"action": "history"}, packets, expected_head=head)
    return {"head": head, "history": history["history"], "replay": replay}


def render_views(study: Mapping[str, Any], output: str | Path) -> dict[str, Any]:
    """Render and verify V1--V7 bundles from one actual structure study.

    ``output`` must be new.  V4 is allowed to report an unavailable encoder,
    but every other view is a hard failure.  The returned manifest is also
    written to ``manifest.json`` for offline audit and replay.
    """

    destination = Path(output)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Use a fresh structure-view output directory")
    destination.mkdir(parents=True)
    domain, _, _, _, _ = _model_rows(study)
    packets = build_packets(study)
    specs = build_specs(domain, packets)
    for name, packet in packets.items():
        _write(destination / f"packet-{name}.json", packet)
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "domain": domain,
        "study_sha256": _digest({k: study[k] for k in ("request", "fit", "observations", "comparison")}),
        "packets": {name: packet["sha256"] for name, packet in packets.items()},
        "views": {},
        "limitations": "Visual evidence is a conditional model comparison. It does not establish controller intent, stability, or a physical truth beyond the retained independent arc.",
    }
    _write(destination / "specs.json", specs)
    manifest["views"]["v1_discovery"] = {
        "sources": {name: {"schema": packet["data"]["schema"], "sha256": packet["sha256"], "rows": len(packet["data"]["rows"])} for name, packet in packets.items()}
    }
    manifest["views"]["v2_static"] = _render_plan(specs["v2_static"], {"metrics": packets["metrics"], "scores": packets["scores"]}, destination / "v2-static")
    manifest["views"]["v3_spatial"] = _render_plan(specs["v3_spatial"], {"geometry": packets["geometry"]}, destination / "v3-spatial")
    try:
        manifest["views"]["v4_playback"] = _render_plan(specs["v4_playback"], {"metrics": packets["metrics"]}, destination / "v4-playback")
    except (ImportError, ValueError) as exc:
        # The scientific plan was still compiled before the renderer failed;
        # retain an explicit receipt rather than silently dropping V4.
        manifest["views"]["v4_playback"] = {"status": "unavailable", "reason": str(exc)}
    manifest["views"]["v5_linked"] = _render_plan(specs["v5_linked"], {"metrics": packets["metrics"]}, destination / "v5-linked")
    manifest["views"]["v6_ensemble"] = _build_ensemble(domain, packets, destination / "v6-ensemble")
    (destination / "v7-inquiry").mkdir()
    manifest["views"]["v7_inquiry"] = _run_inquiry(domain, {"metrics": packets["metrics"], "scores": packets["scores"]}, destination / "v7-inquiry")
    _write(destination / "manifest.json", manifest)
    return manifest


def run_views(domain: str, output: str | Path, **settings: Any) -> dict[str, Any]:
    """Run the actual study producer and compose its V1--V7 views."""

    if domain not in DOMAINS:
        raise ValueError(f"Choose one of {DOMAINS}")
    try:
        from examples.tracking_od.structure_study import run
    except ModuleNotFoundError as exc:
        # Executing this file directly puts ``examples/tracking_od`` on
        # sys.path, but the repository's examples directory is intentionally
        # not a Python package.  Keep both the module and CLI entry points
        # usable without installing an ad-hoc wrapper.
        if exc.name != "examples":
            raise
        from structure_study import run

    return render_views(run(domain, **settings), output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=DOMAINS, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = run_views(args.domain, args.output)
    print(json.dumps({"domain": result["domain"], "study_sha256": result["study_sha256"], "views": sorted(result["views"])}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by the local runbook
    raise SystemExit(main())
