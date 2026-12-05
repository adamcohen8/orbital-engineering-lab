"""Optional decimal-place truncation of completed SQL result rows."""

from __future__ import annotations

import argparse
import math
from decimal import ROUND_DOWN, Context, Decimal

from sim.review.workspace import ReviewQueryError, ReviewQueryResult

# The smallest positive binary64 value renders as 5e-324.
MAX_DECIMAL_PLACES = 324


def add_precision_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--decimal-places",
        type=int,
        metavar="N",
        help="Truncate floating-point query output toward zero at N decimal places.",
    )
    parser.add_argument(
        "--column-decimal-places",
        action="append",
        metavar="COLUMN=N",
        default=[],
        help="Override precision for an exact result column or alias. Repeat for more columns.",
    )


def parse_column_places(entries: list[str]) -> dict[str, int]:
    overrides = {}
    for entry in entries:
        column, sep, count = entry.rpartition("=")
        if not sep or not column or not count.isascii() or not count.isdecimal():
            raise ReviewQueryError("--column-decimal-places expects COLUMN=N with a nonnegative integer.")
        if column in overrides:
            raise ReviewQueryError(f"Duplicate precision override for {column!r}.")
        try:
            overrides[column] = int(count)
        except ValueError as exc:
            raise ReviewQueryError("Invalid decimal-place count.") from exc
    return overrides


def _decimal_unit(places: int) -> Decimal:
    if type(places) is not int or not 0 <= places <= MAX_DECIMAL_PLACES:
        raise ReviewQueryError(f"Decimal places must be an integer from 0 to {MAX_DECIMAL_PLACES}.")
    return Decimal(f"1e-{places}")


def format_query_rows(
    result: ReviewQueryResult, *, decimal_places: int | None = None, column_decimal_places: dict[str, int] | None = None
) -> tuple[list[dict], dict]:
    """Return output rows and optional precision metadata after SQL evaluation."""
    if column_decimal_places is not None and not isinstance(column_decimal_places, dict):
        raise ReviewQueryError("Column decimal places must map result column names to integer counts.")
    overrides = column_decimal_places or {}
    if decimal_places is None and not overrides:
        return result.rows, {}

    default_unit = None if decimal_places is None else _decimal_unit(decimal_places)
    units = dict.fromkeys(result.columns, default_unit) if default_unit is not None else {}
    for column, places in overrides.items():
        if column not in result.columns:
            raise ReviewQueryError(f"Unknown precision override column {column!r}. Use the exact SQL result alias.")
        units[column] = _decimal_unit(places)

    # Operate on the shortest round-trip decimal, so e.g. 1.15 stays 1.15.
    # Quantizing only when digits are removed bounds the coefficient to 17 digits.
    context = Context(prec=17, rounding=ROUND_DOWN)
    rows = []
    for source in result.rows:
        row = source.copy()
        for column, unit in units.items():
            value = row[column]
            if isinstance(value, float) and math.isfinite(value):
                decimal = Decimal(str(value))
                if decimal.as_tuple().exponent < unit.as_tuple().exponent:
                    truncated = decimal.quantize(unit, context=context)
                    row[column] = float(truncated) if truncated else 0.0
        rows.append(row)
    metadata = {"mode": "truncate_toward_zero", "column_decimal_places": dict(overrides)}
    if decimal_places is not None:
        metadata["decimal_places"] = decimal_places
    return rows, {"precision": metadata}
