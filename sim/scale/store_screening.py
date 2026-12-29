from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from sim.scale.store_connection import (
    _id_bindings,
    _json,
    _loads,
    _utc_stamp,
)
from sim.scale.store_models import (
    ConjunctionCandidateRecord,
    ScreeningWindowRecord,
)
from sim.scale.store_propagation import _superseded_propagation_product_ids
from sim.scale.store_schema import (
    initialize_store,
)


def write_screening_results(
    path: str | Path,
    *,
    windows: list[ScreeningWindowRecord],
    candidates: list[ConjunctionCandidateRecord],
    supersede_prior_candidates: bool = False,
    current_product_ids: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    initialize_store(path, description="OEL Scale operational catalog store")
    db_path = Path(path).expanduser().resolve()
    now = _utc_stamp()
    windows_inserted = 0
    candidates_inserted = 0
    candidates_superseded = 0
    # An idempotent direct write of historical data is not a rescreen.
    # Only the screen owners supply the freshly selected product IDs.
    current_windows = {
        w.screening_window_id for w in windows
        if w.status == "promoted_for_hpop" and len(w.source_product_ids) == 2
        and current_product_ids.issuperset(w.source_product_ids)
    }
    hpop_packets_marked_stale = 0
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        links = _CandidateLinks()
        for window in windows:
            if _insert_screening_window(conn, window=window, now=now):
                windows_inserted += 1
                # A rescreened window can fall outside the threshold or lose
                # its promotion slot. Its prior candidate is still obsolete.
                if supersede_prior_candidates and window.status == "screened":
                    prior = _current_candidate_for_pair_window(conn, candidate=window, links=links)
                    if prior:
                        candidates_superseded += _mark_candidate_superseded(conn, candidate_id=prior)
                        hpop_packets_marked_stale += _mark_hpop_packets_stale_for_candidate(
                            conn, candidate_id=prior,
                        )
        for candidate in candidates:
            superseded_candidate_id = (
                _current_candidate_for_pair_window(conn, candidate=candidate, links=links)
                if supersede_prior_candidates else None
            )
            if _insert_conjunction_candidate(
                conn,
                candidate=candidate,
                now=now,
                supersedes_candidate_id=superseded_candidate_id,
            ):
                candidates_inserted += 1
                if links.indexed and superseded_candidate_id is not None:
                    conn.execute(
                        "INSERT INTO temp.screening_links VALUES (?, ?)",
                        (superseded_candidate_id, candidate.candidate_id),
                    )
            elif candidate.screening_window_id in current_windows and _restore_screened_candidate(conn, candidate):
                # A previously superseded immutable screen was selected again.
                # Keep the original lineage and invalidate the displaced branch.
                superseded_candidate_id = _current_candidate_for_pair_window(
                    conn, candidate=candidate, allow_rollback=True, links=links,
                )
            else:
                continue
            if superseded_candidate_id:
                candidates_superseded += _mark_candidate_superseded(conn, candidate_id=superseded_candidate_id)
                hpop_packets_marked_stale += _mark_hpop_packets_stale_for_candidate(
                    conn, candidate_id=superseded_candidate_id,
                )
        conn.commit()
    return {
        "store_path": str(db_path),
        "windows_seen": len(windows),
        "windows_inserted": windows_inserted,
        "candidates_seen": len(candidates),
        "candidates_inserted": candidates_inserted,
        "candidates_superseded": candidates_superseded,
        "hpop_packets_marked_stale": hpop_packets_marked_stale,
    }


# Materialize the set of displaced IDs once per read. The store has no
# index on supersedes_candidate_id. Ignore NULL links, and retain NULL
# primary keys (allowed by SQLite) just as an equality-based NOT EXISTS does.
_NO_ACTIVE_SUCCESSOR_SQL = """
    (cc.candidate_id IS NULL OR cc.candidate_id NOT IN (
        SELECT newer.supersedes_candidate_id
        FROM conjunction_candidates newer
        WHERE newer.supersedes_candidate_id IS NOT NULL
          AND newer.promotion_status != 'superseded'
    ))
"""


# A full refresh may prune a pair entirely, leaving no successor row.
# Filter known OD mismatches only. Legacy windows can lack source IDs,
# and a different native implementation may legitimately reuse the same OD.
_NO_OBSOLETE_SOURCES_SQL = """
    NOT EXISTS (
        SELECT 1
        FROM json_each(CASE WHEN json_valid({sources}) THEN {sources} END) source
        JOIN propagation_products pp ON pp.propagation_product_id = source.value
        JOIN current_object_state current_state ON current_state.object_id = pp.object_id
        WHERE pp.source_od_solution_id != current_state.od_solution_id
    )
"""
_CURRENT_SCREEN_SQL = _NO_OBSOLETE_SOURCES_SQL.format(sources="sw.source_product_ids_json")


def count_current_conjunction_candidates(path: str | Path, *, object_ids: tuple[str, ...] = ()) -> int:
    db_path = Path(path).expanduser().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"OEL Scale store does not exist: {db_path}")
    params: list[Any] = []
    where = f"""
        WHERE cc.promotion_status != 'superseded'
          AND {_NO_ACTIVE_SUCCESSOR_SQL}
          AND {_CURRENT_SCREEN_SQL}
    """
    if object_ids:
        placeholders, bindings = _id_bindings(object_ids)
        where += f" AND (cc.deputy_id IN ({placeholders}) OR cc.chief_id IN ({placeholders}))"
        params.extend(bindings)
        params.extend(bindings)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            f"""
            SELECT COUNT(*) FROM conjunction_candidates cc
            LEFT JOIN screening_windows sw ON sw.screening_window_id = cc.screening_window_id
            {where}
            """,
            params,
        ).fetchone()
    return int(row[0] if row else 0)


def count_stale_hpop_handoff_packets(path: str | Path, *, object_ids: tuple[str, ...] = ()) -> int:
    db_path = Path(path).expanduser().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"OEL Scale store does not exist: {db_path}")
    params: list[Any] = []
    where = "WHERE status = 'stale'"
    if object_ids:
        placeholders, bindings = _id_bindings(object_ids)
        where += f" AND (deputy_id IN ({placeholders}) OR chief_id IN ({placeholders}))"
        params.extend(bindings)
        params.extend(bindings)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(f"SELECT COUNT(*) FROM hpop_handoff_packets {where}", params).fetchone()
    return int(row[0] if row else 0)
def _insert_screening_window(
    conn: sqlite3.Connection,
    *,
    window: ScreeningWindowRecord,
    now: str,
) -> bool:
    try:
        conn.execute(
            """
            INSERT INTO screening_windows (
                screening_window_id, screening_run_id, deputy_id, chief_id,
                window_start_jd_utc, window_end_jd_utc, method,
                source_product_ids_json, input_digest, min_sample_distance_km,
                min_sample_time_jd_utc, relative_speed_km_s, pruning_reason,
                status, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                window.screening_window_id,
                window.screening_run_id,
                window.deputy_id,
                window.chief_id,
                window.window_start_jd_utc,
                window.window_end_jd_utc,
                window.method,
                _json(list(window.source_product_ids)),
                window.input_digest,
                window.min_sample_distance_km,
                window.min_sample_time_jd_utc,
                window.relative_speed_km_s,
                window.pruning_reason,
                window.status,
                now,
            ),
        )
        return True
    except sqlite3.IntegrityError:
        return False


def _insert_conjunction_candidate(
    conn: sqlite3.Connection,
    *,
    candidate: ConjunctionCandidateRecord,
    now: str,
    supersedes_candidate_id: str | None = None,
) -> bool:
    try:
        conn.execute(
            """
            INSERT INTO conjunction_candidates (
                candidate_id, screening_run_id, screening_window_id, deputy_id,
                chief_id, tca_jd_utc, miss_distance_km, relative_speed_km_s,
                ranking_score, ranking_features_json, promotion_status,
                warnings_json, created_utc, supersedes_candidate_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                candidate.candidate_id,
                candidate.screening_run_id,
                candidate.screening_window_id,
                candidate.deputy_id,
                candidate.chief_id,
                candidate.tca_jd_utc,
                candidate.miss_distance_km,
                candidate.relative_speed_km_s,
                candidate.ranking_score,
                _json(candidate.ranking_features),
                candidate.promotion_status,
                _json(list(candidate.warnings)),
                now,
                supersedes_candidate_id,
            ),
        )
        return True
    except sqlite3.IntegrityError:
        return False


def _restore_screened_candidate(conn: sqlite3.Connection, candidate: ConjunctionCandidateRecord) -> bool:
    # A completed refinement already owns this candidate's stored metrics.
    # Restore only its disposition, never overwrite those metrics or its links.
    return conn.execute(
        """
        UPDATE conjunction_candidates
        SET promotion_status = CASE WHEN EXISTS (
            SELECT 1 FROM candidate_refinements cr
            WHERE cr.candidate_id = conjunction_candidates.candidate_id AND cr.status = 'completed'
        ) THEN 'refined_for_hpop' ELSE 'candidate_for_hpop' END
        WHERE candidate_id = ? AND screening_window_id = ? AND promotion_status = 'superseded'
        """,
        (candidate.candidate_id, candidate.screening_window_id),
    ).rowcount == 1


class _CandidateLinks:
    """Index immutable predecessor links only for repeated rescreen lookups."""

    def __init__(self) -> None:
        self.lookups = 0
        self.indexed = False

    def prepare(self, conn: sqlite3.Connection) -> None:
        self.lookups += 1
        # Wait for a second eligible lookup and the writer's transaction.
        # Custom triggers could change links behind this writer's back.
        if self.lookups != 2 or not conn.in_transaction or conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'trigger' LIMIT 1"
        ).fetchone():
            return
        conn.execute(
            """
            CREATE TEMP TABLE screening_links AS
            SELECT supersedes_candidate_id, candidate_id
            FROM conjunction_candidates WHERE supersedes_candidate_id IS NOT NULL
            """
        )
        conn.execute("CREATE INDEX temp.by_predecessor ON screening_links(supersedes_candidate_id)")
        self.indexed = True


def _current_candidate_for_pair_window(
    conn: sqlite3.Connection,
    *,
    candidate: ConjunctionCandidateRecord | ScreeningWindowRecord,
    allow_rollback: bool = False,
    links: _CandidateLinks | None = None,
) -> str | None:
    window = conn.execute(
        """
        SELECT window_start_jd_utc, window_end_jd_utc, source_product_ids_json
        FROM screening_windows WHERE screening_window_id = ?
        """,
        (candidate.screening_window_id,),
    ).fetchone()
    if window is None:
        return None
    product_ids = _loads(window[2], default=[])
    if len(product_ids) != 2:
        return None
    # Different grids and frames can share the exact same time interval.
    replaced = _superseded_propagation_product_ids(conn, product_ids=tuple(product_ids))
    if not replaced and not allow_rollback:
        return None
    # Status can change several times during a batch, especially on
    # rollback. Always check it on the live candidate, never on the index.
    if links is not None:
        links.prepare(conn)
    if links is not None and links.indexed:
        successors = """
              FROM temp.screening_links links
              JOIN conjunction_candidates newer ON newer.candidate_id = links.candidate_id
              WHERE links.supersedes_candidate_id = cc.candidate_id
        """
    else:
        successors = """
              FROM conjunction_candidates newer
              WHERE newer.supersedes_candidate_id = cc.candidate_id
        """
    rows = conn.execute(
        f"""
        SELECT cc.candidate_id, sw.source_product_ids_json
        FROM conjunction_candidates cc
        JOIN screening_windows sw ON sw.screening_window_id = cc.screening_window_id
        WHERE cc.deputy_id = ? AND cc.chief_id = ?
          AND sw.window_start_jd_utc = ? AND sw.window_end_jd_utc = ?
          AND cc.promotion_status != 'superseded'
          AND NOT EXISTS (
              SELECT 1 {successors}
                AND newer.promotion_status != 'superseded'
                AND newer.candidate_id != ?
          )
        ORDER BY cc.created_utc DESC, cc.candidate_id DESC
        """,
        (candidate.deputy_id, candidate.chief_id, window[0], window[1], getattr(candidate, "candidate_id", "")),
    )
    for candidate_id, sources in rows:
        prior_ids = set(_loads(sources, default=[]))
        if prior_ids & replaced and prior_ids <= replaced.union(product_ids):
            return str(candidate_id)
        if allow_rollback and prior_ids != set(product_ids):
            ancestors = _superseded_propagation_product_ids(conn, product_ids=tuple(prior_ids))
            if set(product_ids) <= ancestors.union(prior_ids):
                return str(candidate_id)
    return None


def _mark_candidate_superseded(conn: sqlite3.Connection, *, candidate_id: str) -> int:
    cursor = conn.execute(
        """
        UPDATE conjunction_candidates
        SET promotion_status = 'superseded'
        WHERE candidate_id = ?
          AND promotion_status != 'superseded'
        """,
        (candidate_id,),
    )
    return int(cursor.rowcount if cursor.rowcount is not None else 0)


def _mark_hpop_packets_stale_for_candidate(conn: sqlite3.Connection, *, candidate_id: str) -> int:
    cursor = conn.execute(
        """
        UPDATE hpop_handoff_packets
        SET status = 'stale'
        WHERE candidate_id = ?
          AND status IN ('planned', 'claimed', 'completed')
        """,
        (candidate_id,),
    )
    conn.execute(
        """
        UPDATE onp_refinement_cases
        SET status = 'stale', updated_utc = ?
        WHERE candidate_id = ?
          AND status IN ('materialized', 'validated', 'validation_failed')
        """,
        (_utc_stamp(), candidate_id),
    )
    return int(cursor.rowcount if cursor.rowcount is not None else 0)
