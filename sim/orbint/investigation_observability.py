"""Read-only observability receipts for pinned, visible forecast schedules."""

from __future__ import annotations

from copy import deepcopy

from sim.estimation.physical_observability import analyze_physical_observability

from .delivery import _open, _seal
from .investigation import read_product, replay_investigation

SCHEMA = "oel.orbint.forecast_observability.v1"


def forecast_observability(root, pin, design):
    """Bind an explicit sensitivity design to a verified forecast without changing it."""
    if not isinstance(design, dict) or not isinstance(design.get("model"), dict) or not design["model"]:
        raise ValueError("Identify the model that supplied the sensitivities")
    if set(design) & {"source_digest", "u2_packet", "u2_order", "measurement_covariance"}:
        raise ValueError("The investigation owns the forecast and covariance")
    replay_investigation(root, pin)
    prediction = read_product(root, pin, "models")["result"]
    uncertainty = read_product(root, pin, "uncertainty")["result"]
    order = []
    units = []
    for row in prediction["rows"]:
        if row["status"] != "predicted" or row["above_geometric_horizon"] is not True:
            raise ValueError("Require a completely visible forecast with explicit elevation")
        order.extend([[row["measurement_id"], component] for component in row["components"]])
        units.extend(row["units"])
    meta = uncertainty["metadata"]
    if (
        not order
        or meta["order"] != order
        or meta["units"] != units
        or meta["prediction_sha256"] != prediction["sha256"]
        or design.get("row_ids") != order
        or design.get("row_units") != units
    ):
        raise ValueError("Design must match the exact forecast rows, units and covariance order")
    request = deepcopy(design)
    request.pop("row_units")
    result = analyze_physical_observability(dict(request, u2_packet=uncertainty, source_digest=pin["sha256"]))
    return _seal(
        deepcopy(
            dict(
                schema=SCHEMA,
                pin=pin,
                design=design,
                prediction_sha256=prediction["sha256"],
                uncertainty_digest=uncertainty["digest"],
                scope="Forecast planning only. Sensitivities supplied by caller.",
                measured_properties_established=False,
                result=result,
            )
        )
    )


def verify_forecast_observability(root, pin, receipt, *, expected_sha256):
    """Recompute the full receipt against an independently retained pin."""
    if not expected_sha256:
        raise ValueError("Require the original observability digest")
    data = _open(receipt, SCHEMA, expected_sha256)
    if data["pin"] != pin or forecast_observability(root, pin, data["design"])["sha256"] != expected_sha256:
        raise ValueError("Forecast observability replay mismatch")
    return True
