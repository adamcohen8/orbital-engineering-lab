"""Open synthetic mapping study with independent stationkeeping observations."""

import json
import runpy
from pathlib import Path

from sim.orbint.delivery import select_snapshot
from sim.orbint.policy_contract import SCHEMA

HERE = Path(__file__).parent


def policy(kind, label=None, *, navigation=None, vehicle=None, **parameters):
    return dict(
        id=label or kind,
        mechanism=kind,
        navigation=navigation,
        vehicle=vehicle,
        study_weight=1.0,
        parameters=parameters,
    )


def declaration(case="altitude", *, expanded=False):
    plan = json.loads((HERE / "behavior.json").read_text())
    if case == "equivalent":
        plan["behavior"].update(altitude="mean", altitude_gain_m_s_per_km=0.922)
    nav = dict(
        source="simulated_gnss",
        estimator="sample_hold",
        cadence_s=600,
        latency_s=0,
        max_age_s=900,
        drop_s=[],
        bias_km_km_s=[0.0] * 6,
        internal_density_factor=1.0,
        reference="survey-v1",
    )
    vehicle = dict(
        mass_kg=300.0,
        propellant_kg=5.0,
        isp_s=240.0,
        available_w=100.0,
        pulse_w=20.0,
        temperature_k=280.0,
        heating_k_per_pulse=0.1,
        limit_k=310.0,
        serviceable=True,
        max_pulses=60,
    )
    models = [policy("passive_drift"), policy("unknown")]
    if case != "quiet":
        models.extend(
            [
                policy("fixed_schedule"),
                *(policy(k, navigation="nominal") for k in ("altitude", "period", "ground_track")),
            ]
        )
    if expanded or case == "quiet":
        offset = [0.01, 0.0, 0.0, 0.0, 0.0, 0.0]
        models.extend(
            [
                policy("measurement_bias", offset_km_km_s=offset),
                policy("catalog_discontinuity", offset_km_km_s=offset),
                policy("density_change", factor=1.5),
            ]
        )
    if expanded and case != "quiet":
        models.extend(
            [
                policy("single_correction"),
                policy("local_solar_time", navigation="nominal", target_h=10.0, gain_m_s_per_h=0.01),
                policy(
                    "science_sequence",
                    "mapping",
                    navigation="nominal",
                    phases=[
                        dict(mode="commissioning", opportunities=1),
                        dict(mode="observation", latitude_deg=[-15.0, 15.0], opportunities=1),
                    ],
                ),
                policy("minimum_propellant", navigation="nominal", vehicle="survey", budget=61, tolerance_km=1.0),
                policy(
                    "weighted_maintenance",
                    navigation="nominal",
                    vehicle="survey",
                    budget=61,
                    tolerance_km=0.01,
                    fuel_weight=0.5,
                ),
            ]
        )
    return dict(schema=SCHEMA, plan=plan, models=models, navigation=dict(nominal=nav), vehicles=dict(survey=vehicle))


def generate(case="altitude", *, expanded=False, seed=170):
    generator = runpy.run_path(str(HERE / "stationkeeping.py"))["generate"]
    archive, _ = generator(case, seed=seed)
    snapshots = [select_snapshot(archive, cutoff_s=t) for t in (19200, 26400, 32400)]
    return declaration(case, expanded=expanded), *snapshots


def resource_study():
    """Hold navigation fixed while varying vehicle capacity, tolerance and fuel cost."""
    q = declaration()
    q["models"] = [policy("passive_drift"), policy("unknown")]
    q["vehicles"]["limited"] = dict(q["vehicles"]["survey"], max_pulses=12)
    for vehicle in q["vehicles"]:
        for label, weight, tolerance in [("maintain", 0.1, 0.0), ("balanced", 0.8, 0.01), ("conserve", 0.95, 0.0)]:
            q["models"].append(
                policy(
                    "weighted_maintenance",
                    vehicle + "_" + label,
                    navigation="nominal",
                    vehicle=vehicle,
                    budget=61,
                    fuel_weight=weight,
                    tolerance_km=tolerance,
                )
            )
    return q


def navigation_study():
    q = declaration()
    q["navigation"]["delayed"] = dict(q["navigation"]["nominal"], latency_s=60, estimator="onp_prediction")
    q["navigation"]["biased"] = dict(q["navigation"]["nominal"], bias_km_km_s=[0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    q["navigation"]["outage"] = dict(q["navigation"]["nominal"], drop_s=[30000])
    for key in ("delayed", "biased", "outage"):
        q["models"].append(policy("altitude", "altitude_" + key, navigation=key))
    return q
