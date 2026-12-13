"""Matched atmospheric flight cases from the coupled engineering example."""

import json

from examples.coupled_engineering.atmospheric_flight import _case_config, _recovery_evidence
from sim.analysis.aero_mission import run_case, validate_case
from sim.analysis.confidence_audit import audit_policy, run_audit, verify_audit
from sim.analysis.confidence_evidence import nominal_candidates
from sim.execution.confidence_refinement import build_solver_audit

from .transfer_contracts import ceiling, declaration, evidence, history, required


def design():
    return {
        f"{group}-{mode}-{level}": validate_case(_case_config(mode, level, initial_speed_error_m_s=delta))
        for group, delta, modes, levels in (
            ("nominal", 0.0, ("direct", "hybrid", "aero"), ("screen", "full")),
            ("holdout", 0.05, ("direct", "hybrid"), ("full",)),
        )
        for level in levels
        for mode in modes
    }


def execute(config):
    return run_case(config)


def requirements():
    return [
        ceiling("plane_error_deg", "deg", 0.01),
        required("exit_satisfied"),
        required("recovery"),
        required("mission_feasible"),
        ceiling("peak_temp_k", "K", 2000.0),
        ceiling("fuel_kg", "kg", 30.0),
    ]


def models(digest, c):
    def model(metrics, variables, **kw):
        return declaration(
            digest,
            "sim.analysis.aero_mission.run_case",
            "vehicle",
            c["fidelity"],
            metrics,
            variables,
            "Illustrative vehicle. Bounds describe the study envelope.",
            **kw,
        )

    return {
        "design": model(
            ["plane_error_deg", "exit_satisfied", "mission_feasible", "fuel_kg"],
            {"mass_kg": ("input", "kg", "scalar", [188, 600]), "target_deg": ("input", "deg", "ECI", [0, 20])},
            end=0,
            gap=1,
            initial={k: c[k] for k in ("mass_kg", "target_deg")},
        ),
        "orbit": model(["recovery"], {"altitude": ("output", "km", "geocentric", [0, 1000])}, end=None, gap=2),
        "thermal": model(["peak_temp_k"], {"hottest": ("output", "K", "thermal nodes", [200, 5000])}, end=None, gap=2),
    }


def extract(c, raw, models):
    s = raw["summary"]
    samples = raw["samples"]
    full = c["fidelity"] == "full"
    histories = {"design": history(models["design"], [dict(time_s=0, **models["design"]["initial"])])}
    if full:
        histories["orbit"] = history(
            models["orbit"],
            [dict(time_s=row["time_s"], altitude=row["altitude_km"]) for row in samples],
            s["duration_s"],
        )
        # Resource substeps can retain a higher peak between trajectory samples.
        temps = {row["time_s"]: max(row["node_temperatures_k"].values(), default=None) for row in samples}
        if temps and all(v is not None for v in temps.values()):
            if max(temps.values()) > s["peak_temp_k"] + 1e-9:
                raise ValueError("Recorded thermal peak below realized history")
            temps[s["peak_temp_time_s"]] = s["peak_temp_k"]
            histories["thermal"] = history(
                models["thermal"],
                [dict(time_s=t, hottest=value) for t, value in sorted(temps.items())],
                s["duration_s"],
            )
    recovery = _recovery_evidence(s, c["fidelity"])
    values = dict(
        plane_error_deg=s["plane_error_deg"],
        exit_satisfied=int(c["mode"] == "direct" or s["pass_count"] >= c["passes"]),
        recovery=int(recovery["status"] == "verified") if full else None,
        mission_feasible=int(s["feasible"] and recovery["status"] == "verified") if full else None,
        peak_temp_k=s["peak_temp_k"] if full else None,
        fuel_kg=s["fuel_kg"],
    )
    return evidence(requirements(), values, histories) | dict(
        exit_required=c["mode"] != "direct",
        recovery_evidence=recovery,
        violations=s["violations"],
        fidelity=c["fidelity"],
    )


def audit_design():
    return audit_policy(
        refinement=dict(
            study_id="nominal-flight",
            resource_budget=dict(
                # The finest full case can reserve 200,000 samples. Levels run serially.
                max_storage_bytes=2**31,
                max_memory_bytes=2**31,
                max_level_storage_bytes=2**30,
            ),
            parameter="step_scale",
            direction="decreasing",
            levels=[dict(label=k, value=h) for k, h in (("base", 1.0), ("half", 0.5), ("quarter", 0.25))],
            metrics=[
                dict(name="fuel_kg", units="kg", absolute_tolerance=0.05),
                dict(name="plane_error_deg", units="deg", absolute_tolerance=0.005),
            ],
            decision_fields=["status", "feasible", "violations", "mission_feasible"],
        ),
        near={},
        seed=140,
        random_cases=0,
        event_tolerance_s=5,
        # Reserve both eligible nominal designs across the entire allowed fuel range.
        max_cases=2,
        max_calls=6,
        ranking=dict(requirement="fuel_kg", sense="minimize", gap=30.0),
    )


def audit(root, packet, run):
    """Only full nominal cases participate in the fuel ranking."""
    source = packet["plan"]["source"]
    candidates, indices = nominal_candidates(packet)
    plan = candidates["plan"]

    def build(refinement, case):
        key = source["labels"][indices[case["iteration"]]]

        def project(request, row):
            row["decision"]["mission_feasible"] = "passed" if row["decision"]["feasible"] else "violated"

        return build_solver_audit(refinement, case, source["configs"][key], project=project)

    path = root / "audit.json"
    if run:
        result = run_audit(candidates, build, expected_plan_sha256=plan["plan_sha256"])
        path.write_text(json.dumps(result, allow_nan=False))
    return verify_audit(candidates, json.loads(path.read_text()), expected_plan_sha256=plan["plan_sha256"])
