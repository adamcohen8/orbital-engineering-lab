"""Bind formation geometries to a fixed inventory of alternative ONP force configurations."""

from __future__ import annotations

import re

from sim.estimation.augmented_dynamics import canonical_digest


def force_inventory(models):
    if not isinstance(models, dict) or not 2 <= len(models) <= 16:
        raise ValueError("Supply 2 to 16 named force models")
    pins = set()
    for name, value in models.items():
        if not isinstance(name, str) or not re.fullmatch("[A-Za-z0-9_-]{1,48}", name):
            raise ValueError("Invalid force model identifier")
        if value in ("two_body", "j2"):
            value = {"orbit": {"j2": True} if value == "j2" else {}}
        if not isinstance(value, dict) or not isinstance(value.get("orbit"), dict):
            raise ValueError("Expected ONP force model or shorthand")
        pin = canonical_digest(value)
        if pin in pins:
            raise ValueError("Duplicate force model")
        pins.add(pin)
    return sorted(models)


def expand_forces(candidates, models):
    """Require a control for each force hypothesis and charge each variant to the budget."""
    if not any(row["family"] == "free" and row["control"] for row in candidates):
        raise ValueError("Force comparisons require an explicit free control")
    if any(row["family"] == "feedback" or row["policy"] is not None for row in candidates):
        raise ValueError("ONP force comparisons cannot use HCW feedback")
    expanded = []
    for name in force_inventory(models):
        force_pin = canonical_digest(models[name])
        for row in candidates:
            expanded.append(
                dict(
                    row,
                    id=f"{name}/{row['id']}",
                    owner_id=f"{name}/{row['owner_id']}",
                    force_id=name,
                    aliases=[f"{name}/{a}" for a in row["aliases"]],
                    variant_id=canonical_digest([row["variant_id"], force_pin]),
                )
            )
    return expanded


def fit_forces(settings, times, states, noise, future, arc, catalog):
    from sim.estimation.formation_onp import CONFIGURED_LIMITATIONS, LIMITATIONS, fit_onp_formation

    from .competition import _fields

    _fields(settings, "mean_motion_rad_s policy onp")
    onp = settings["onp"]
    multi = isinstance(onp, dict) and "force_models" in onp
    field = "force_models" if multi else "force_model"
    restricted = isinstance(onp, dict) and "families" in onp
    _fields(onp, f"chief_initial_state_eci_km_s {field} integration_substep_s" + (" families" if restricted else ""))
    if restricted and not isinstance(onp["families"], list):
        raise ValueError("Expected a list of ONP families")
    if settings["policy"] is not None:
        raise ValueError("ONP formation fits require passive geometry candidates and a null feedback policy")
    models = onp[field] if multi else {None: onp[field]}
    results = []
    for name in force_inventory(models) if multi else [None]:
        rows = fit_onp_formation(
            times,
            states,
            noise,
            future,
            settings["mean_motion_rad_s"],
            chief_initial_state_eci_km_s=onp["chief_initial_state_eci_km_s"],
            integration_substep_s=onp["integration_substep_s"],
            force_model=models[name],
            epoch_utc=arc["epoch_utc"],
            objects=arc["objects"],
            families=onp.get("families"),
        )
        if multi:
            for row in rows:
                row.update(geometry=row["id"], force_id=name, id=f"{name}/{row['id']}")
        results.extend(rows)
    limits = LIMITATIONS
    if multi or isinstance(onp[field], dict):
        limits = CONFIGURED_LIMITATIONS
        catalog["force_sha256"] = canonical_digest(onp[field])
    catalog.update(
        propagation="ONP",
        integrator="rk4",
        numeric_backend="rust",
        limitations=limits,
        forecast_limit_s=20000 * onp["integration_substep_s"],
        parameters=["free initial RIC PV or equal-energy epoch geometry coefficients"],
    )
    if restricted:
        catalog["families"] = onp["families"]
    catalog[field] = onp[field]
    return results
