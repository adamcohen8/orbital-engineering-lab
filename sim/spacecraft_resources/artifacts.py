"""Resource truth evidence writers; no sensor or estimator semantics implied."""

from __future__ import annotations

import csv
import json
from bisect import bisect_left
from operator import itemgetter
from pathlib import Path

from sim.spacecraft_resources.model import ENERGY_RATES
from sim.spacecraft_resources.network import NODE_FIELDS, NODE_PREFIX

COLUMNS = (
    "time_s",
    "interval_start_s",
    "sunlit_fraction",
    "solar_irradiance_w_m2",
    "temperature_k",
    "solar_heat_w",
    "albedo_heat_w",
    "earth_ir_heat_w",
    "internal_heat_w",
    "radiated_heat_w",
    "stored_heat_w",
    "thermal_balance_residual_w",
    "solar_generation_w",
    "load_demand_w",
    "load_served_w",
    "unmet_load_w",
    "curtailed_power_w",
    "battery_charge_w",
    "battery_discharge_w",
    "battery_energy_wh",
    "battery_soc",
    "battery_loss_w",
    "conversion_loss_w",
    "electrical_heat_w",
    "power_balance_residual_w",
) + tuple(key + "_energy_j" for key in ENERGY_RATES)
_SAMPLE_TIME = itemgetter("time_s")


def _columns(histories):
    if any(rows and "housekeeping_served_energy_j" in rows[0] for rows in histories.values()):
        return (*COLUMNS, "housekeeping_served_w", "housekeeping_served_energy_j")
    return COLUMNS


def _node_ids(rows):
    # Node identities are fixed at initialization. Rates first appear after a step.
    if not rows:
        return ()
    return tuple(key.split(".")[1] for key in rows[0] if key.startswith(NODE_PREFIX)
                 and key.endswith(".temperature_k"))


def write_resource_artifacts(outdir, histories):
    root = Path(outdir)
    json_path = root / "spacecraft_resources.json"
    json_path.write_text(
        json.dumps(
            {"schema_version": 1, "semantics": "simulation_truth", "objects": histories}, indent=2, allow_nan=False
        )
        + "\n"
    )
    csv_path = root / "spacecraft_resources.csv"
    with csv_path.open("w", newline="") as stream:
        node_ids = sorted({node for rows in histories.values() for node in _node_ids(rows)})
        node_columns = [f"{NODE_PREFIX}{node}.{field}" for node in node_ids for field in NODE_FIELDS]
        writer = csv.DictWriter(stream, fieldnames=("object_id", *_columns(histories), *node_columns))
        writer.writeheader()
        for oid, rows in histories.items():
            writer.writerows({"object_id": oid, **row} for row in rows)
    return {"spacecraft_resources_json": str(json_path), "spacecraft_resources_csv": str(csv_path)}


def insert_resource_review(conn, histories):
    if not histories:
        return
    columns = _columns(histories)
    conn.execute(
        "CREATE TABLE spacecraft_resources (object_id TEXT NOT NULL, "
        + ", ".join(f'"{key}" REAL' for key in columns)
        + ", PRIMARY KEY(object_id, time_s))"
    )
    conn.executemany(
        "INSERT INTO spacecraft_resources VALUES (" + ",".join("?" for _ in range(len(columns) + 1)) + ")",
        ((oid, *map(row.get, columns)) for oid, rows in histories.items() for row in rows),
    )

    nodes = {oid: _node_ids(rows) for oid, rows in histories.items()}
    if any(nodes.values()):
        conn.execute(
            "CREATE TABLE spacecraft_thermal_nodes (object_id TEXT NOT NULL, time_s REAL NOT NULL, "
            "node_id TEXT NOT NULL, " + ", ".join(f"{field} REAL" for field in NODE_FIELDS)
            + ", PRIMARY KEY(object_id, time_s, node_id))"
        )
        conn.executemany(
            "INSERT INTO spacecraft_thermal_nodes VALUES (" + ",".join("?" for _ in range(3 + len(NODE_FIELDS))) + ")",
            ((oid, row["time_s"], node, *(row.get(f"{NODE_PREFIX}{node}.{field}") for field in NODE_FIELDS))
             for oid, rows in histories.items() for row in rows for node in nodes[oid]),
        )


def resource_snapshot(histories, time_s):
    result = {}
    for oid, rows in histories.items():
        index = bisect_left(rows, time_s, key=_SAMPLE_TIME)
        if index == len(rows) or (
            index > 0 and time_s - _SAMPLE_TIME(rows[index - 1]) <= _SAMPLE_TIME(rows[index]) - time_s
        ):
            index -= 1
        if index >= 0 and abs(_SAMPLE_TIME(rows[index]) - time_s) < 1e-9:
            result[oid] = dict(rows[index])
    return result
