"""Operational orbit-determination ledger and product issuance.

The :mod:`sim.pro_tracking_od.continuous` module owns the numerical estimator
and revision mathematics.  This package owns the operational boundary around
that estimator.  It retains every attempted vintage, issues an orbit product
only after a quality disposition, and makes restart, late-data and integrity
checks explicit.
"""

from .core import (
    OPERATION_SCHEMA,
    OperationError,
    OperationLedger,
    canonical_digest,
    inspect_operation,
    verify_operation_ledger,
)

__all__ = [
    "OPERATION_SCHEMA",
    "OperationError",
    "OperationLedger",
    "canonical_digest",
    "inspect_operation",
    "verify_operation_ledger",
]
