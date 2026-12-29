from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from sim.scale.store_connection import (
    _float_or_none,
    _id_bindings,
    _json,
    _loads,
    _utc_stamp,
)
from sim.scale.store_models import (
    PropagationProductRecord,
    PropagationProductSummary,
    PropagationSampleRecord,
)
from sim.scale.store_schema import (
    initialize_store,
)
from sim.scale.windows import PropagationWindow

_Window = tuple[float, float, float] | PropagationWindow


def _window_key(window: _Window) -> tuple[float, float, float]:
    if isinstance(window, PropagationWindow):
        return window.start_jd_utc, window.end_jd_utc, window.step_s
    return tuple(map(float, window))


def write_propagation_products(
    path: str | Path,
    *,
    products: list[PropagationProductRecord],
    complete_invalidations: bool = True,
) -> dict[str, Any]:
    initialize_store(path, description="OEL Scale operational catalog store")
    db_path = Path(path).expanduser().resolve()
    now = _utc_stamp()
    products_inserted = 0
    samples_inserted = 0
    objects_completed: set[str] = set()
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        for product in products:
            inserted = _insert_propagation_product(conn, product=product, now=now)
            if not inserted:
                continue
            products_inserted += 1
            samples_inserted += _insert_propagation_samples(conn, product=product)
            if product.status == "completed":
                objects_completed.add(product.object_id)
        # A single completed chunk cannot clear a failed sibling window.
        objects_completed.difference_update(product.object_id for product in products if product.status != "completed")
        invalidations_completed = (
            _complete_propagation_invalidations(conn, object_ids=objects_completed, now=now)
            if complete_invalidations
            else 0
        )
        conn.commit()
    return {
        "store_path": str(db_path),
        "products_seen": len(products),
        "products_inserted": products_inserted,
        "samples_inserted": samples_inserted,
        "objects_completed": len(objects_completed),
        "invalidations_completed": invalidations_completed,
    }


def complete_propagation_invalidations(path: str | Path, *, object_ids: tuple[str, ...]) -> int:
    initialize_store(path, description="OEL Scale operational catalog store")
    db_path = Path(path).expanduser().resolve()
    now = _utc_stamp()
    with sqlite3.connect(db_path) as conn:
        completed = _complete_propagation_invalidations(conn, object_ids=set(object_ids), now=now)
        conn.commit()
    return completed


def load_completed_propagation_products(
    path: str | Path,
    *,
    object_ids: tuple[str, ...] = (),
) -> list[PropagationProductSummary]:
    db_path = Path(path).expanduser().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"OEL Scale store does not exist: {db_path}")
    params: list[Any] = []
    where = "WHERE status = 'completed'"
    if object_ids:
        placeholders, bindings = _id_bindings(object_ids)
        where += f" AND object_id IN ({placeholders})"
        params.extend(bindings)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT
                propagation_product_id, object_id, model, backend, output_frame,
                start_jd_utc, end_jd_utc, step_s, sample_count, input_digest,
                ogp_regime, runtime_backend, metadata_json
            FROM propagation_products
            {where}
            ORDER BY start_jd_utc, end_jd_utc, object_id, propagation_product_id
            """,
            params,
        ).fetchall()
    return [
        PropagationProductSummary(
            propagation_product_id=str(row[0]),
            object_id=str(row[1]),
            model=str(row[2] or ""),
            backend=str(row[3] or ""),
            output_frame=str(row[4] or ""),
            start_jd_utc=float(row[5]),
            end_jd_utc=float(row[6]),
            step_s=float(row[7]),
            sample_count=int(row[8] or 0),
            input_digest=str(row[9] or ""),
            ogp_regime=str(row[10] or ""),
            runtime_backend=str(row[11] or ""),
            metadata=dict(_loads(row[12], default={})),
        )
        for row in rows
    ]


def load_product_samples(path: str | Path, *, propagation_product_id: str) -> list[PropagationSampleRecord]:
    db_path = Path(path).expanduser().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"OEL Scale store does not exist: {db_path}")
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                sample_index, jd_utc, t_s, pos_x_km, pos_y_km, pos_z_km,
                vel_x_km_s, vel_y_km_s, vel_z_km_s, error
            FROM propagation_samples
            WHERE propagation_product_id = ?
            ORDER BY sample_index
            """,
            (propagation_product_id,),
        ).fetchall()
    return [_propagation_sample_from_row(row) for row in rows]


def load_product_samples_by_id(
    path: str | Path,
    *,
    propagation_product_ids: tuple[str, ...],
) -> dict[str, list[PropagationSampleRecord]]:
    """Load a product set in one connection using ordered bind-safe chunks."""

    product_ids = tuple(dict.fromkeys(str(value) for value in propagation_product_ids))
    if not product_ids:
        return {}
    db_path = Path(path).expanduser().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"OEL Scale store does not exist: {db_path}")
    with sqlite3.connect(db_path) as conn:
        bind_limit = (
            int(conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER))
            if hasattr(conn, "getlimit")
            else 999
        )
        chunk_size = max(1, min(bind_limit, 900))
        rows: list[tuple[Any, ...]] = []
        for start in range(0, len(product_ids), chunk_size):
            chunk = product_ids[start : start + chunk_size]
            placeholders = ", ".join("?" for _ in chunk)
            rows.extend(
                conn.execute(
                    f"""
                    SELECT
                        propagation_product_id,
                        sample_index, jd_utc, t_s, pos_x_km, pos_y_km, pos_z_km,
                        vel_x_km_s, vel_y_km_s, vel_z_km_s, error
                    FROM propagation_samples
                    WHERE propagation_product_id IN ({placeholders})
                    ORDER BY propagation_product_id, sample_index
                    """,
                    chunk,
                ).fetchall()
            )
    result = {product_id: [] for product_id in product_ids}
    for row in rows:
        result[str(row[0])].append(_propagation_sample_from_row(row[1:]))
    return result


def _propagation_sample_from_row(row: tuple[Any, ...]) -> PropagationSampleRecord:
    return PropagationSampleRecord(
        sample_index=int(row[0]),
        jd_utc=float(row[1]),
        t_s=float(row[2]),
        pos_x_km=_float_or_none(row[3]),
        pos_y_km=_float_or_none(row[4]),
        pos_z_km=_float_or_none(row[5]),
        vel_x_km_s=_float_or_none(row[6]),
        vel_y_km_s=_float_or_none(row[7]),
        vel_z_km_s=_float_or_none(row[8]),
        error=str(row[9] or ""),
    )


def estimate_pair_window_count(path: str | Path, *, object_ids: tuple[str, ...] = ()) -> int:
    products = load_completed_propagation_products(path, object_ids=object_ids)
    by_window: dict[tuple[float, float, float], set[str]] = {}
    for product in products:
        key = (product.start_jd_utc, product.end_jd_utc, product.step_s)
        by_window.setdefault(key, set()).add(product.object_id)
    return sum((len(objects) * (len(objects) - 1)) // 2 for objects in by_window.values())


def load_matching_current_propagation_products(
    path: str | Path,
    *,
    object_ids: tuple[str, ...] = (),
    windows: tuple[_Window, ...] = (),
    model: str = "ogp",
    backend: str = "rust",
    output_frame: str = "teme",
) -> list[PropagationProductSummary]:
    db_path = Path(path).expanduser().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"OEL Scale store does not exist: {db_path}")
    # The same rounded Julian endpoints can encode distinct elapsed grids.
    # Preserve each grid through ranking, including when switching back to an
    # earlier plan. Legacy callers with just JD triples still get the latest.
    # A caller can supply windows directly without the planner's collision
    # check. One query cannot disambiguate two grids for the same JD key.
    expected: dict[tuple[float, float, float], _Window] = {}
    for window in windows:
        key = _window_key(window)
        previous = expected.setdefault(key, window)
        if isinstance(window, PropagationWindow):
            if isinstance(previous, PropagationWindow) and (
                previous.start_offset_s != window.start_offset_s or previous.sample_count != window.sample_count
                or previous.last_sample_s != window.last_sample_s
            ):
                raise ValueError("Distinct propagation windows share rounded Julian dates. Increase chunk_duration_s.")
            expected[key] = window
    typed_keys = {key for key, window in expected.items() if isinstance(window, PropagationWindow)}
    mixed = 0 < len(typed_keys) < len(expected)
    grid_partition = ""
    if typed_keys:
        # Legacy keys select one most recent product, even alongside a
        # typed request for a different window. Keep homogeneous queries
        # entirely in SQL for this partition.
        typed = "typed_grid(pp.start_jd_utc, pp.end_jd_utc, pp.step_s)" if mixed else "1"
        grid_partition = (
            f", CASE WHEN {typed} THEN pp.sample_count END"
            f", CASE WHEN {typed} AND json_valid(pp.metadata_json)"
            " THEN json_extract(pp.metadata_json, '$.start_offset_s') END"
            f", CASE WHEN {typed} AND json_valid(pp.metadata_json)"
            " THEN json_extract(pp.metadata_json, '$.last_sample_s') END"
        )
    params: list[Any] = [model, backend, output_frame]
    where = """
        WHERE pp.status = 'completed'
          AND pp.model = ?
          AND pp.backend = ?
          AND pp.output_frame = ?
          AND pp.source_od_solution_id = cos.od_solution_id
    """
    if model == "ogp" and backend == "scalar":
        from sim.scale.propagation import _ogp_implementation_digest

        # Restrict versions before ranking. Reverting an implementation can
        # reuse its original immutable product without inserting another row.
        where += """
          AND CASE WHEN json_valid(pp.metadata_json)
                   THEN json_extract(pp.metadata_json, '$.implementation_digest') END = ?
        """
        params.append(_ogp_implementation_digest(backend))
    if object_ids:
        placeholders, bindings = _id_bindings(object_ids)
        where += f" AND pp.object_id IN ({placeholders})"
        params.extend(bindings)
    source = "FROM propagation_products pp JOIN current_object_state cos ON cos.object_id = pp.object_id"
    with sqlite3.connect(db_path) as conn:
        if mixed:
            conn.create_function("typed_grid", 3, lambda a, b, step: (a, b, step) in typed_keys)
        if model == "ogp" and backend == "rust":
            from sim.numeric_backend import orbit_binary_identity
            from sim.scale.propagation import _ogp_implementation_digest

            # Keep native discovery lazy for empty stores and excluded objects.
            where += " AND pp.runtime_backend = 'rust'"
            if conn.execute(f"SELECT 1 {source} {where} LIMIT 1", params).fetchone() is None:
                return []
            current = _ogp_implementation_digest(backend)
            binary = orbit_binary_identity()

            def current_stage(raw: str) -> bool:
                metadata = _loads(raw, default={})
                if not isinstance(metadata, dict) or metadata.get("implementation_digest") != current:
                    return False
                stage = metadata.get("numeric_stage")
                return (
                    isinstance(stage, dict)
                    and stage.get("schema") == "oel.numeric_stage.v1"
                    and stage.get("stage") == "ogp.batch"
                    and stage.get("normalized") == stage.get("kind") == "rust"
                    and stage.get("observed") == ["ogp_rust"]
                    and stage.get("binary") == binary
                )

            conn.create_function("current_ogp_stage", 1, current_stage)
            where += " AND current_ogp_stage(pp.metadata_json)"
        rows = conn.execute(
            f"""
            WITH ranked AS (
                SELECT pp.*, ROW_NUMBER() OVER (
                    PARTITION BY pp.object_id, pp.start_jd_utc, pp.end_jd_utc, pp.step_s{grid_partition}
                    ORDER BY pp.created_utc DESC, pp.rowid DESC
                ) AS recency
                {source}
                {where}
            )
            SELECT propagation_product_id, object_id, model, backend, output_frame,
                   start_jd_utc, end_jd_utc, step_s, sample_count, input_digest,
                   ogp_regime, runtime_backend, metadata_json
            FROM ranked
            WHERE recency = 1
            ORDER BY start_jd_utc, end_jd_utc, object_id, propagation_product_id
            """,
            params,
        ).fetchall()
    product_rows = [
        PropagationProductSummary(
            propagation_product_id=str(row[0]),
            object_id=str(row[1]),
            model=str(row[2] or ""),
            backend=str(row[3] or ""),
            output_frame=str(row[4] or ""),
            start_jd_utc=float(row[5]),
            end_jd_utc=float(row[6]),
            step_s=float(row[7]),
            sample_count=int(row[8] or 0),
            input_digest=str(row[9] or ""),
            ogp_regime=str(row[10] or ""),
            runtime_backend=str(row[11] or ""),
            metadata=dict(_loads(row[12], default={})),
        )
        for row in rows
    ]
    if not windows:
        return product_rows
    matched = []
    for product in product_rows:
        plan = expected.get((product.start_jd_utc, product.end_jd_utc, product.step_s))
        if plan is None:
            continue
        if isinstance(plan, PropagationWindow) and (
            product.sample_count != plan.sample_count or product.metadata.get("start_offset_s") != plan.start_offset_s
            or product.metadata.get("last_sample_s") != plan.last_sample_s
        ):
            continue
        matched.append(product)
    return matched


def count_matching_current_propagation_products(
    path: str | Path,
    *,
    object_ids: tuple[str, ...] = (),
    windows: tuple[_Window, ...] = (),
    model: str = "ogp",
    backend: str = "rust",
    output_frame: str = "teme",
) -> int:
    products = load_matching_current_propagation_products(
        path,
        object_ids=object_ids,
        windows=windows,
        model=model,
        backend=backend,
        output_frame=output_frame,
    )
    return len({(product.object_id, product.start_jd_utc, product.end_jd_utc, product.step_s) for product in products})


def estimate_matching_pair_window_count(
    path: str | Path,
    *,
    object_ids: tuple[str, ...] = (),
    windows: tuple[_Window, ...] = (),
    model: str = "ogp",
    backend: str = "rust",
    output_frame: str = "teme",
) -> int:
    products = load_matching_current_propagation_products(
        path,
        object_ids=object_ids,
        windows=windows,
        model=model,
        backend=backend,
        output_frame=output_frame,
    )
    by_window: dict[tuple[float, float, float], set[str]] = {}
    for product in products:
        key = (product.start_jd_utc, product.end_jd_utc, product.step_s)
        by_window.setdefault(key, set()).add(product.object_id)
    return sum((len(objects) * (len(objects) - 1)) // 2 for objects in by_window.values())


def count_screening_windows_for_current_products(
    path: str | Path,
    *,
    object_ids: tuple[str, ...] = (),
    windows: tuple[_Window, ...] = (),
    model: str = "ogp",
    backend: str = "rust",
    output_frame: str = "teme",
) -> int:
    matching_products = load_matching_current_propagation_products(
        path,
        object_ids=object_ids,
        windows=windows,
        model=model,
        backend=backend,
        output_frame=output_frame,
    )
    matching_product_ids = {product.propagation_product_id for product in matching_products}
    expected_windows = {_window_key(window)[:2] for window in windows}
    if not matching_product_ids:
        return 0
    db_path = Path(path).expanduser().resolve()
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT screening_window_id, window_start_jd_utc, window_end_jd_utc, source_product_ids_json
            FROM screening_windows
            WHERE screening_window_id NOT IN (
                SELECT screening_window_id FROM conjunction_candidates
                WHERE promotion_status = 'superseded' AND screening_window_id IS NOT NULL
            )
            """
        ).fetchall()
    matching_window_ids: set[str] = set()
    for row in rows:
        if expected_windows and (float(row[1]), float(row[2])) not in expected_windows:
            continue
        source_product_ids = {str(item) for item in _loads(row[3], default=[])}
        if source_product_ids and source_product_ids.issubset(matching_product_ids):
            matching_window_ids.add(str(row[0]))
    return len(matching_window_ids)
def _insert_propagation_product(
    conn: sqlite3.Connection,
    *,
    product: PropagationProductRecord,
    now: str,
) -> bool:
    existing = conn.execute(
        "SELECT 1 FROM propagation_products WHERE propagation_product_id = ? OR input_digest = ? LIMIT 1",
        (product.propagation_product_id, product.input_digest),
    ).fetchone()
    if existing is not None:
        return False
    conn.execute(
        """
            INSERT INTO propagation_products (
                propagation_product_id, object_id, source_od_solution_id,
                model, backend, ogp_regime, runtime_backend, precision, native_frame, output_frame,
                frame_transform, start_jd_utc, end_jd_utc, step_s,
                sample_count, input_digest, storage_kind, storage_uri,
                storage_digest, shape_json, metadata_json, status, error, created_utc,
                supersedes_product_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
        (
            product.propagation_product_id,
            product.object_id,
            product.source_od_solution_id,
            product.model,
            product.backend,
            product.ogp_regime,
            product.runtime_backend,
            product.precision,
            product.native_frame,
            product.output_frame,
            product.frame_transform,
            product.start_jd_utc,
            product.end_jd_utc,
            product.step_s,
            product.sample_count,
            product.input_digest,
            "sqlite",
            "",
            "",
            _json({"rows": product.sample_count, "columns": 8}),
            _json(product.metadata),
            product.status,
            product.error,
            now,
            _latest_propagation_product_for_object(
                conn, product.object_id, product.start_jd_utc, product.end_jd_utc, matching=product,
            ),
        ),
    )
    return True


def _insert_propagation_samples(conn: sqlite3.Connection, *, product: PropagationProductRecord) -> int:
    rows = [
        (
            product.propagation_product_id,
            int(sample["sample_index"]),
            float(sample["jd_utc"]),
            float(sample["t_s"]),
            _float_or_none(sample.get("pos_x_km")),
            _float_or_none(sample.get("pos_y_km")),
            _float_or_none(sample.get("pos_z_km")),
            _float_or_none(sample.get("vel_x_km_s")),
            _float_or_none(sample.get("vel_y_km_s")),
            _float_or_none(sample.get("vel_z_km_s")),
            str(sample.get("error", "") or ""),
        )
        for sample in product.samples
    ]
    conn.executemany(
        """
        INSERT INTO propagation_samples (
            propagation_product_id, sample_index, jd_utc, t_s,
            pos_x_km, pos_y_km, pos_z_km,
            vel_x_km_s, vel_y_km_s, vel_z_km_s, error
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    return len(rows)


def _complete_propagation_invalidations(conn: sqlite3.Connection, *, object_ids: set[str], now: str) -> int:
    if not object_ids:
        return 0
    placeholders, bindings = _id_bindings(tuple(sorted(object_ids)))
    cursor = conn.execute(
        f"""
        UPDATE invalidation_queue
        SET status = 'completed', completed_utc = ?
        WHERE status IN ('open', 'planned', 'claimed')
          AND reason IN ('new_tle', 'od_solution_changed', 'maneuver_detected')
          AND object_id IN ({placeholders})
        """,
        [now, *bindings],
    )
    return int(cursor.rowcount if cursor.rowcount is not None else 0)


def _latest_propagation_product_for_object(
    conn: sqlite3.Connection,
    object_id: str,
    start_jd_utc: float,
    end_jd_utc: float,
    *,
    matching: PropagationProductRecord | None = None,
) -> str | None:
    params: list[Any] = [object_id, float(start_jd_utc), float(end_jd_utc)]
    contract = ""
    if matching is not None:
        # Indexed first and final samples identify the elapsed grid even
        # for legacy products whose Julian bounds lost fractional seconds.
        start_offset = next((float(s["t_s"]) for s in matching.samples if int(s["sample_index"]) == 0), None)
        last_offset = next((
            float(s["t_s"]) for s in reversed(matching.samples) if int(s["sample_index"]) == matching.sample_count - 1
        ), None)
        if start_offset is None or last_offset is None:
            return None
        contract = """
          AND model = ? AND backend = ? AND output_frame = ? AND step_s = ? AND status = 'completed'
          AND sample_count = ?
          AND EXISTS (
              SELECT 1 FROM propagation_samples s
              WHERE s.propagation_product_id = propagation_products.propagation_product_id
                AND s.sample_index = 0 AND s.t_s = ?
          )
          AND EXISTS (
              SELECT 1 FROM propagation_samples s
              WHERE s.propagation_product_id = propagation_products.propagation_product_id
                AND s.sample_index = propagation_products.sample_count - 1 AND s.t_s = ?
          )
        """
        params.extend((
            matching.model, matching.backend, matching.output_frame, matching.step_s,
            matching.sample_count, start_offset, last_offset,
        ))
    row = conn.execute(
        f"""
        SELECT propagation_product_id
        FROM propagation_products
        WHERE object_id = ?
          AND start_jd_utc = ?
          AND end_jd_utc = ?
          {contract}
        ORDER BY created_utc DESC, rowid DESC
        LIMIT 1
        """,
        params,
    ).fetchone()
    return str(row[0]) if row and row[0] else None


def _superseded_propagation_product_ids(
    conn: sqlite3.Connection, *, product_ids: tuple[str, ...],
) -> set[str]:
    """Trace matching history, including intermediate products never screened."""
    if not product_ids:
        return set()
    # UNION also terminates on a malformed cycle. Older databases could link
    # unlike frames or grids, so verify the contract on each edge.
    placeholders, bindings = _id_bindings(product_ids)
    rows = conn.execute(
        f"""
        WITH RECURSIVE history(id, grid_count, grid_start, grid_last) AS (
            SELECT root.propagation_product_id, root.sample_count, first.t_s, final.t_s
            FROM propagation_products root
            JOIN propagation_samples first ON first.propagation_product_id = root.propagation_product_id
              AND first.sample_index = 0
            JOIN propagation_samples final ON final.propagation_product_id = root.propagation_product_id
              AND final.sample_index = root.sample_count - 1
            WHERE root.propagation_product_id IN ({placeholders})
            UNION
            SELECT prior.propagation_product_id, h.grid_count, h.grid_start, h.grid_last
            FROM history h
            JOIN propagation_products current ON current.propagation_product_id = h.id
            JOIN propagation_products prior ON prior.propagation_product_id = current.supersedes_product_id
            WHERE prior.object_id = current.object_id AND prior.status = 'completed'
              AND prior.model = current.model AND prior.backend = current.backend
              AND prior.output_frame = current.output_frame AND prior.step_s = current.step_s
              AND prior.start_jd_utc = current.start_jd_utc AND prior.end_jd_utc = current.end_jd_utc
        )
        -- A legacy chain can alternate elapsed grids with identical JD bounds.
        -- Walk through those links, but only supersede the root's own grid.
        SELECT h.id FROM history h
        JOIN propagation_products p ON p.propagation_product_id = h.id AND p.sample_count = h.grid_count
        JOIN propagation_samples s ON s.propagation_product_id = h.id AND s.sample_index = 0 AND s.t_s = h.grid_start
        JOIN propagation_samples f ON f.propagation_product_id = h.id
          AND f.sample_index = h.grid_count - 1 AND f.t_s = h.grid_last
        """,
        bindings,
    )
    return {str(row[0]) for row in rows}.difference(product_ids)
