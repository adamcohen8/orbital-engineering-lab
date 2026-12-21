"""Earth-centered planetary source identity and exact sample re-evaluation."""

from __future__ import annotations

import json


def attach(payload, engine):
    from sim.dynamics.orbit.earth_planets import EarthPlanets

    models = {}
    requested = engine.cfg.simulator.dynamics["orbit"]["third_body_planets"]
    for oid, agent in engine.agents.items():
        prop = agent.dynamics.orbit_propagator
        forces = [p for p in prop.plugins if isinstance(p, EarthPlanets)]
        if len(forces) != 1 or list(forces[0].names) != requested:
            raise ValueError(f"Planetary force selection mismatch on {oid}")
        force = forces[0]
        force.resources()
        models[oid] = dict(
            force.metadata(),
            requested=requested,
            numeric_backend=prop.numeric_backend,
            duration_s=engine.cfg.simulator.duration_s,
            dt_s=engine.cfg.simulator.dt_s,
            orbit_substep_s=engine.cfg.simulator.dynamics["orbit"].get("orbit_substep_s"),
            fallback_reason=None,
            last_numeric_path=prop.last_numeric_path,
            integrator=prop.integrator,
            adaptive_atol=prop.adaptive_atol,
            adaptive_rtol=prop.adaptive_rtol,
        )
    payload["earth_planets"] = payload["summary"]["earth_planets"] = models


def insert_review(conn, cfg, payload, times, truth, include_samples):
    from sim.dynamics.orbit.earth_planets import EarthPlanets

    conn.executescript("""
        CREATE TABLE earth_planet_environment (
          object_id TEXT PRIMARY KEY REFERENCES objects(object_id), provenance_json TEXT NOT NULL);
        CREATE TABLE earth_planet_acceleration (
          object_id TEXT NOT NULL REFERENCES objects(object_id), sample_index INTEGER NOT NULL,
          time_s REAL NOT NULL, body TEXT NOT NULL,
          ax_km_s2 REAL NOT NULL, ay_km_s2 REAL NOT NULL, az_km_s2 REAL NOT NULL,
          PRIMARY KEY(object_id,sample_index,body));
    """)
    s = cfg.simulator
    model = EarthPlanets.prepare(
        s.dynamics["orbit"]["third_body_planets"], s.initial_jd_utc, s.duration_s, s.environment
    )
    for oid, metadata in payload["earth_planets"].items():
        if any(metadata.get(k) != v for k, v in model.metadata().items()):
            raise ValueError("Planetary evidence identity changed before review")
        conn.execute("INSERT INTO earth_planet_environment VALUES (?,?)", (oid, json.dumps(metadata, allow_nan=False)))
        if include_samples:
            conn.executemany(
                "INSERT INTO earth_planet_acceleration VALUES (?,?,?,?,?,?,?)",
                _rows(oid, times, truth[oid], model, metadata["numeric_backend"]),
            )


def _rows(oid, times, states, model, backend):
    import numpy as np

    probe = model.native_probe() if backend == "rust" else None
    for i, (t, state) in enumerate(zip(times, states, strict=True)):
        parts = (
            [a for _, a in probe.sample(t, state[:3].tolist())]
            if probe is not None
            else list(model.components(t, state).values())
        )
        for body, part in zip(model.names, parts, strict=True):
            yield oid, i, float(t), body, *map(float, part)
        yield oid, i, float(t), "total", *map(float, sum(parts, np.zeros(3)))
