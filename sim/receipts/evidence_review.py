"""Review-store discovery and frozen snapshot helpers for evidence receipts."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from sim.review.workspace import ReviewStoreNotFoundError, ReviewWorkspace

from .evidence_hash import semantic_snapshot


def _candidate_path(output_dir: Path) -> Path | None:
    """Find a review database without treating an absent store as an error."""

    root = Path(output_dir)
    if root.is_file() and root.suffix in {".sqlite", ".gz"}:
        return root
    candidates = (
        root / "review" / "run.sqlite",
        root / "review" / "run.sqlite.gz",
        root / "run.sqlite",
        root / "run.sqlite.gz",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def logical_review_path(output_dir: str | Path) -> Path | None:
    """Return the local review-store path, or ``None`` when disabled."""

    return _candidate_path(Path(output_dir))


@contextmanager
def open_review_snapshot(output_dir: str | Path) -> Iterator[dict[str, Any]]:
    """Yield a frozen, read-only review connection and its workspace.

    The context deliberately uses the trusted local route.  The receipt API
    is a local validation helper and still freezes the source before opening a
    query connection, so a concurrently replaced database cannot be silently
    mixed into the semantic hash.
    """

    root = Path(output_dir).expanduser().resolve()
    candidate = _candidate_path(root)
    if candidate is None:
        raise ReviewStoreNotFoundError(f"no review store under {root}")
    workspace = ReviewWorkspace.open(candidate, protected=False)
    connection: sqlite3.Connection | None = None
    try:
        workspace.freeze_source()
        identity = workspace.evidence_identity()
        # The semantic inventory needs SQLite's schema introspection PRAGMAs
        # (notably ``table_info``).  ReviewWorkspace's public read authorizer
        # intentionally rejects PRAGMA statements used by arbitrary queries;
        # this connection is still query-only and is bound to the frozen
        # snapshot, so use its internal non-authorized route here.
        connection = workspace._connect(authorize=False)
        yield {
            "output_dir": root,
            "logical_path": candidate.resolve(),
            "workspace": workspace,
            "connection": connection,
            "identity": identity,
        }
    finally:
        if connection is not None:
            connection.close()
        workspace.close()


def _schema_payload(binding: Mapping[str, Any]) -> dict[str, Any]:
    workspace = binding["workspace"]
    raw = workspace.source_schema_bytes()
    if raw:
        try:
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, Mapping):
                payload = dict(parsed)
            else:
                payload = {"source_schema": parsed}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            # A present but malformed sidecar is not equivalent to a store
            # with no sidecar.  Withhold a scientific identity rather than
            # silently hashing an unknown schema contract.
            raise ValueError("review schema sidecar is not valid JSON") from exc
    else:
        payload = {}
    # Saved views are part of the query contract even when no sidecar exists.
    views = workspace.saved_views()
    if views:
        payload["saved_views"] = views
    return payload


def build_store_fingerprint(binding: Mapping[str, Any]) -> dict[str, Any]:
    """Build the complete review identity from one frozen binding."""

    connection = binding["connection"]
    semantic = semantic_snapshot(
        connection,
        output_dir=Path(binding["output_dir"]),
        schema_payload=_schema_payload(binding),
    )
    identity = dict(binding["identity"])
    logical_path = Path(binding["logical_path"])
    root = Path(binding["output_dir"])
    try:
        relative_path = str(logical_path.relative_to(root))
    except ValueError:
        relative_path = logical_path.name
    return {
        "review_sha256": str(identity["sha256"]),
        "review_size_bytes": int(identity["size_bytes"]),
        "review_relative_path": relative_path.replace("\\", "/"),
        "review_path": str(logical_path),
        "semantic_sha256": semantic["semantic_sha256"],
        "semantic_hash": semantic["semantic_hash"],
        "semantic": semantic,
        "checkpoints": list(semantic["checkpoints"]),
        "numerical_checkpoints": list(semantic["numerical_checkpoints"]),
        "checkpoint_policy": dict(semantic["checkpoint_policy"]),
    }


def open_and_fingerprint(output_dir: str | Path) -> dict[str, Any]:
    with open_review_snapshot(output_dir) as binding:
        return build_store_fingerprint(binding)


def review_available(output_dir: str | Path) -> bool:
    return _candidate_path(Path(output_dir)) is not None
