"""Bind normalized GNSS receive epochs to the joint Earth tracking solution."""

from __future__ import annotations

import numpy as np

from sim.data_io.contracts import Trajectory
from sim.data_io.time import parse_time
from sim.dynamics.orbit.frames import eci_to_ecef_rotation_context
from sim.estimation.gnss_measurements import acquire, code_block
from sim.estimation.gnss_products import Precise, gps_seconds
from sim.frame_time import epoch_julian_date


def precise_input(product: Precise):
    """Freeze the actual interpolation support, including event flags, for replay."""
    return dict(
        receipt=product.receipt,
        realization=product.realization,
        relativity_in_clock=product.included,
        orbit_step_s=product.step,
        clock_step_s=product.clock_step,
        records={
            sv: dict(
                times=t.tolist(),
                positions_km=(p / 1000).tolist(),
                clocks=np.column_stack((ct, cv)).tolist(),
                flags=flags,
            )
            for sv, (t, p, ct, cv, flags) in product.records.items()
        },
    )


def _product(spec):
    tracks = []
    clocks = {}
    origin = parse_time("1980-01-06T00:00:00", "GPS")
    for sv, record in spec["records"].items():
        x = np.asarray(record["positions_km"], float)
        tracks.append(
            Trajectory(
                sv,
                "EARTH",
                "ITRF",
                origin,
                np.array(record["times"]),
                np.hstack((x, np.zeros_like(x))),
                metadata=dict(
                    sp3_time_system="GPS", sp3_header=" " * 46 + spec["realization"], sp3_flags=record["flags"]
                ),
            )
        )
        clocks[sv] = record["clocks"]
    return Precise(tracks, clocks=clocks, **{k: v for k, v in spec.items() if k != "records"})


def bind_gnss(rows, problem, measurement):
    """Use exactly one representation per receiver tag. Never trust a supplied solution."""
    from sim.estimation.augmented_dynamics import canonical_digest
    from sim.estimation.gnss_measurements import SignalPair, ionosphere_free

    gnss = [r for r in rows if r["kind"] == "gnss"]
    if not gnss:
        return
    if "gnss_product" not in problem:
        raise ValueError("Missing precise GNSS support")
    if any(r["kind"] == "pv" and r.get("independent_of_gnss") is not True for r in rows):
        raise ValueError("PV mixed with GNSS requires an independent source declaration")
    measurement.product = _product(problem["gnss_product"])
    epochs = set()
    sources = set()
    for row in gnss:
        if set(row) & {"vector", "covariance", "solution", "record_sha256"}:
            raise ValueError("Supply normalized GNSS epochs only, without derived fields")
        e = row["receiver_epoch"]
        receiver = row["station_id"]
        tag = gps_seconds(e["epoch"])
        jd = epoch_julian_date(parse_time(e["epoch"], "GPS"), "UTC")
        if (
            not receiver
            or not e["source"]
            or e["receiver_clock_applied"] is not True
            or e["tag"] != tag
            or abs((jd - problem["epoch_jd_utc"]) * 86400 - row["time_s"]) > 5e-5
        ):
            raise ValueError("Expected clock-corrected GNSS epoch consistent with UTC")
        source = (canonical_digest(e["source"]), e["index"])
        if (receiver, tag) in epochs or source in sources:
            raise ValueError("Cannot reuse GNSS code and receiver solution at one epoch")
        epochs.add((receiver, tag))
        sources.add(source)
        signals = e["signals"]
        names = [m["sv"] for m in signals]
        systems = {sv[0] for sv in names}
        if not systems or systems - {"G", "E"} or len(set(names)) != len(signals):
            raise ValueError("Expected unique GPS/Galileo satellites")
        for m in signals:
            native = np.array([m["native"][k]["value"] for k in m["code_ids"]])
            pair = SignalPair(m["code_ids"], m["phase_ids"], 1.0, 1.0, m["code_bias_m"], m["phase_bias_m"])
            f, w = pair.weights(m["sv"][0])
            if not np.array_equal(f, m["frequencies_hz"]) or not np.array_equal(w, m["weights"]) or np.min(native) <= 0:
                raise ValueError("Inconsistent GNSS frequency combination")
            check, _ = ionosphere_free(native - m["code_bias_m"], np.eye(2), w)
            if check != m["code_m"] or not np.isfinite(m["code_var"]) or m["code_var"] <= 0:
                raise ValueError("Invalid GNSS combination or variance")
        if row["mode"] == "position":
            solution = acquire(e, measurement.product, systems=tuple(k for k in "GE" if k in systems))
            row.update(
                solution=solution,
                vector=solution["position_m"],
                covariance=np.array(solution["covariance"])[:3, :3].tolist(),
            )
        elif row["mode"] == "code":
            kinds = {p.kind for p in measurement.dynamics.parameters if p.station_id == receiver and p.applies(row)}
            if "gnss_clock" not in kinds or (len(systems) > 1 and "inter_system_bias" not in kinds):
                raise ValueError("GNSS code requires receiver clock and mixed-system offset where applicable")
            row.update(
                vector=[m["code_m"] for m in signals], covariance=np.diag([m["code_var"] for m in signals]).tolist()
            )
        else:
            raise ValueError("Expected code or position GNSS mode")


def gnss_vectors(model, row, state):
    position = eci_to_ecef_rotation_context(row["time_s"], model.frame_context) @ state[:3] * 1000
    e = row["receiver_epoch"]
    audit = dict(
        dependencies=[],
        ledger=[],
        events=dict(
            gps_s=e["tag"],
            source=e["source"],
            index=e["index"],
            product=model.product.receipt,
            frame=model.product.realization,
        ),
    )
    if row["mode"] == "position":
        audit["events"]["solution"] = row["solution"]
        predicted = position
    else:
        slots = {}
        for i, p in enumerate(model.dynamics.parameters, 6):
            if p.station_id == row["station_id"] and p.applies(row) and p.kind in {"gnss_clock", "inter_system_bias"}:
                slots[p.kind] = state[i]
                audit["dependencies"].append(p.name)
        block, _ = code_block(e, model.product, position, slots["gnss_clock"], isb=slots.get("inter_system_bias", 0.0))
        audit["events"]["paths"] = {m["sv"]: ledger for m, _, _, ledger in block}
        predicted = np.array([value for _, value, *_ in block])
    return np.array(row["vector"]), predicted, np.asarray(row["covariance"]), set(), audit
