"""Save or replay a local, single-record OGP sensitivity request."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.data_io.catalog import parse_catalog
from sim.data_io.common import decode_text, digest, json_bytes, publish, read_bytes, read_text, strict_json
from sim.dynamics.orbit.ogp import OGPSensitivities
from sim.dynamics.orbit.ogp_sensitivity import AXES
from sim.dynamics.orbit.tle import ogp_mean_elements_from_mapping, ogp_mean_elements_to_mapping

VERSION = "oel.ogp.sensitivity_request.v1"


def evaluate(request: dict) -> dict:
    """Evaluate a v1 numeric request without reading paths or trusting saved results."""
    if not isinstance(request, dict) or request.get("schema") != VERSION:
        raise ValueError("Unsupported OGP sensitivity request version")
    elements = ogp_mean_elements_from_mapping(request["elements"])
    context = OGPSensitivities(elements)
    t = request["minutes"]
    sample = context.sample(
        t,
        columns=request.get("columns"),
        direction=request.get("direction"),
        loss_gradient=request.get("loss_gradient"),
    )
    result = dict(request=request, sample=sample)
    ref = request.get("reference_min")
    if ref is not None:
        result["transition"] = context.state_transition(ref, t)
    if request.get("covariance") is not None:
        result["covariance"] = (
            context.transport(request["covariance"], t)
            if ref is None
            else context.transport(request["covariance"], ref, t)
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=VERSION)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--replay", type=Path)
    parser.add_argument("--format", choices=("tle", "omm-kvn", "omm-xml", "gp-json"))
    parser.add_argument("--minutes", type=float)
    parser.add_argument("--columns", nargs="+", choices=AXES)
    parser.add_argument("--direction", nargs=7, type=float)
    parser.add_argument("--loss-gradient", nargs=6, type=float)
    parser.add_argument("--reference-min", type=float, help="Include a fixed-B* TEME transition from this time")
    parser.add_argument("--covariance", type=Path, help="Explicit mean covariance v1 JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.replay:
            if any(v is not None for k, v in vars(args).items() if k not in ("output", "replay")):
                parser.error("Replay uses the saved request without overrides")
            request = strict_json(read_text(args.replay))["request"]
        else:
            if args.minutes is None or args.format is None:
                parser.error("--input requires --format and --minutes")
            raw = read_bytes(args.input)
            records = parse_catalog(decode_text(raw), format=args.format, provider_profile=None)
            if len(records) != 1:
                raise ValueError("Expected one catalog record")
            request = dict(
                schema=VERSION,
                format=args.format,
                source_sha256=digest(raw),
                elements=ogp_mean_elements_to_mapping(records[0].elements),
                minutes=args.minutes,
                columns=args.columns,
                direction=args.direction,
                loss_gradient=args.loss_gradient,
                reference_min=args.reference_min,
                covariance=strict_json(read_text(args.covariance)) if args.covariance else None,
            )
        result = evaluate(request)
        publish(
            args.output,
            json_bytes(result),
            receipt=dict(operation=VERSION, model_revision=result["sample"]["model_revision"]),
            sources=tuple(x for x in (args.input, args.replay, args.covariance) if x is not None),
        )
        sample = result["sample"]
        print(
            json.dumps(
                dict(
                    output=str(args.output),
                    validity=sample["validity"],
                    reason=sample["reason"],
                    columns=sample["columns"] if sample["jacobian"] is not None else [],
                )
            )
        )
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
