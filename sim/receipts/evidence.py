"""Portable scientific evidence references for completed OEL review stores.

``reference`` is intentionally useful after an ordinary run: it discovers a
local review store and derives its identities without requiring a prior receipt
or a special execution mode.  ``compare`` keeps raw byte identity, semantic
identity, compact checkpoints, and full local-row verification separate so a
small handoff cannot accidentally claim more than it proves.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Mapping

from sim.review.workspace import ReviewStoreNotFoundError

from .evidence_compare import compare as _compare
from .evidence_review import open_and_fingerprint

RECEIPT_SCHEMA = "oel.receipt.evidence.v1"
RECEIPT_VERSION = 1


def _unverified(output_dir: Path, *, reason: str, error: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "version": RECEIPT_VERSION,
        "status": "unverified",
        "output_dir": str(output_dir.expanduser().resolve()),
        "review_sha256": None,
        "review_size_bytes": None,
        "review_relative_path": None,
        "review_path": None,
        "semantic_sha256": None,
        "semantic_hash": None,
        "semantic": None,
        "checkpoints": [],
        "numerical_checkpoints": [],
        "checkpoint_policy": None,
        "reason": reason,
    }
    if error:
        payload["error"] = error
    return payload


def reference(output_dir: Path) -> dict[str, Any]:
    """Return a JSON-ready evidence reference for ``output_dir``.

    A disabled, incomplete, corrupt, or unsupported review store is reported as
    ``status='unverified'`` with ``review_sha256=None``.  The function never
    invents a digest from a directory listing or from a partial store.
    """

    root = Path(output_dir).expanduser().resolve()
    try:
        fingerprint = open_and_fingerprint(root)
    except (FileNotFoundError, NotADirectoryError, PermissionError, ReviewStoreNotFoundError) as exc:
        return _unverified(root, reason="review_store_missing", error=str(exc))
    except (OSError, ValueError, TypeError, UnicodeError, sqlite3.DatabaseError) as exc:
        return _unverified(root, reason="review_store_unavailable", error=str(exc))
    return {
        "schema": RECEIPT_SCHEMA,
        "version": RECEIPT_VERSION,
        "status": "available",
        "output_dir": str(root),
        **fingerprint,
    }


def compare(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, Any]:
    """Compare evidence references; see :mod:`sim.receipts.evidence_compare`."""

    return _compare(expected, actual)


__all__ = ["compare", "reference", "RECEIPT_SCHEMA", "RECEIPT_VERSION"]
