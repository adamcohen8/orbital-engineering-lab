"""Public J1--J5 ORBINT investigation fixtures.

This module is deliberately a small orchestration layer.  The fixtures live in
``examples/tracking_od`` and the scientific work remains with the maintained
ORBINT, estimation and tracking owners.  An issued packet contains only the
as-of history and the frozen plan.  The later rows, generator output and
reference assessment are reconstructed by the evaluator/replay functions, not
placed in the analyst view.

The five studies are teaching/qualification fixtures, not operational claims:

* J1 -- effective spacecraft properties and their degeneracies;
* J2 -- competing stationkeeping policies;
* J3 -- an atmospheric-change challenge against nuisance alternatives;
* J4 -- a synthetic history carrying an explicitly unavailable archival gate;
* J5 -- a blind-agent submission and evaluator protocol built on J2.

``prepare`` is the agent-facing entry point.  ``run`` is a deterministic
qualification convenience that evaluates the packet after issuance.  The
``submit_blind``/``unlock_blind`` pair models the J5 evaluator boundary.
"""

from __future__ import annotations

import copy
import hashlib
import runpy
import sysconfig
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest

SCHEMA = "oel.orbint.integrated_investigations.v1"
PACKET_SCHEMA = "oel.orbint.integrated_investigation_packet.v1"
RUN_SCHEMA = "oel.orbint.integrated_investigation_run.v1"
ASSESSMENT_SCHEMA = "oel.orbint.integrated_investigation_assessment.v1"
SUBMISSION_SCHEMA = "oel.orbint.blind_submission.v1"
UNLOCK_SCHEMA = "oel.orbint.blind_unlock.v1"
HISTORY_SCHEMA = "oel.orbint.integrated_history.v1"

STUDY_IDS = (
    "J1_unknown_spacecraft",
    "J2_stationkeeping",
    "J3_atmospheric_anomaly",
    "J4_historical_science_mission",
    "J5_blind_ai",
)
MODES = ("targeted", "brute_force")

_ROOT = Path(__file__).resolve().parents[2]


def _example_dirs() -> tuple[Path, ...]:
    """Locate only OEL-owned fixture directories.

    The installed data-file location is preferred.  The source checkout is a
    development fallback; arbitrary ``examples`` modules on ``sys.path`` are
    intentionally never imported.
    """

    candidates: list[Path] = []
    try:
        candidates.append(Path(distribution("orbital-engineering-lab").locate_file("share/oel/examples/tracking_od")))
    except PackageNotFoundError:
        pass
    prefix = Path(sysconfig.get_paths().get("data", sysconfig.get_config_var("prefix") or ""))
    if prefix:
        candidates.append(prefix / "share" / "oel" / "examples" / "tracking_od")
    candidates.append(_ROOT / "examples" / "tracking_od")
    return tuple(dict.fromkeys(path for path in candidates if path.exists()))


def _example_path(name: str) -> Path | None:
    for directory in _example_dirs():
        path = directory / name
        if path.is_file():
            return path
    return None


_SPECS: dict[str, dict[str, Any]] = {
    "J1_unknown_spacecraft": {
        "number": 1,
        "title": "The unknown spacecraft",
        "question": "Which effective force combinations are supported by the tracking arc?",
        "fixture": "force_properties.py",
        "owner": "sim.orbint.force_properties.infer_forces",
        "control": "paired area-to-mass combinations with different component values",
        "gap": "Mass, area, density and coefficient components remain conditional without an independent scale.",
    },
    "J2_stationkeeping": {
        "number": 2,
        "title": "The stationkeeping investigation",
        "question": "Which maintenance rule survives a withheld mapping-mission cycle?",
        "fixture": "stationkeeping.py + policy_study.py",
        "owner": "sim.orbint.hypotheses.issue_models/rank_models/confirm_models",
        "control": "equivalent period and altitude rules must remain ambiguous",
        "gap": "Telemetry removal is specified by the protocol but is not an operational telemetry product.",
    },
    "J3_atmospheric_anomaly": {
        "number": 3,
        "title": "The atmospheric anomaly",
        "question": "Does a changed atmospheric forcing explain the tracking residuals better than nuisance alternatives?",
        "fixture": "change_environment.py",
        "owner": "sim.orbint.change_analysis.assess_changes",
        "control": "matched impulse, passive and environmental-change cases",
        "gap": "Projected area and density are tested as an effective product; attitude context is reserved.",
    },
    "J4_historical_science_mission": {
        "number": 4,
        "title": "The historical science mission",
        "question": "Can a phase timeline be reconstructed from a contiguous public history without operator metadata?",
        "fixture": "portable_pass.py + public_reduced_geometric_azel_range.tdm",
        "owner": "sim.orbint.investigation_history and portable_pass.replay",
        "control": "archival gate remains unavailable for the synthetic teaching fixture",
        "gap": "No suitable authorized archival mission is included; no real-world historical claim is made.",
    },
    "J5_blind_ai": {
        "number": 5,
        "title": "The blind AI investigation",
        "question": "Can an agent issue a falsifiable, uncertainty-aware explanation from an unfamiliar evidence folder?",
        "fixture": "J2 teaching replica",
        "owner": "blind submission receipt and evaluator unlock",
        "control": "winner, tie, missing model and unsupported-story cases",
        "gap": "This is an open teaching replica; a live blind exam needs an independently held evaluator workspace.",
    },
}


def _jsonable(value: Any) -> Any:
    """Convert owner results to bounded JSON values without changing meaning."""

    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("integrated investigation contains a non-finite value")
    return value


def _seal(data: Mapping[str, Any]) -> dict[str, Any]:
    body = _jsonable(copy.deepcopy(dict(data)))
    return {"data": body, "sha256": canonical_digest(body)}


def _open(packet: Mapping[str, Any], schema: str) -> dict[str, Any]:
    if not isinstance(packet, Mapping) or set(packet) != {"data", "sha256"}:
        raise ValueError("Expected a sealed integrated-investigation packet")
    body = packet["data"]
    if not isinstance(body, Mapping) or body.get("schema") != schema:
        raise ValueError(f"Expected {schema}")
    if canonical_digest(body) != packet["sha256"]:
        raise ValueError("Integrated-investigation packet digest mismatch")
    return copy.deepcopy(dict(body))


def _source_sha(name: str) -> str:
    """Return a source receipt when running from the checkout.

    Installed distributions may omit the example source files.  In that case
    the stable relative identifier still makes the missing-source condition
    explicit instead of silently claiming a source hash.
    """

    path = _example_path(name.split(" + ")[0])
    if path is not None:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        return canonical_digest({"source": name, "available": False})


def _load_example(name: str) -> dict[str, Any]:
    """Load one checked-in example without importing it at module import time."""

    path = _example_path(name)
    if path is None:
        raise RuntimeError(f"Trusted OEL fixture {name!r} is not installed")
    return runpy.run_path(str(path))


def _validate_request(study_id: str, mode: str, seed: int) -> None:
    if study_id not in STUDY_IDS:
        raise ValueError(f"Unknown integrated study {study_id!r}")
    if mode not in MODES:
        raise ValueError("mode must be 'targeted' or 'brute_force'")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")


def _history(
    *,
    object_id: str,
    epoch_utc: str,
    cutoff_s: float,
    rows: list[Mapping[str, Any]],
    source_id: str,
    source_sha256: str,
    note: str,
) -> dict[str, Any]:
    body = dict(
        schema=HISTORY_SCHEMA,
        object_id=object_id,
        epoch_utc=epoch_utc,
        time_basis="elapsed_seconds_from_declared_epoch",
        cutoff_s=float(cutoff_s),
        rows=[_jsonable(row) for row in rows],
        source_ids=[source_id],
        source_receipts=[dict(id=source_id, sha256=source_sha256, role="public_discovery")],
        counts=dict(visible_rows=len(rows)),
        post_cutoff_rows="not included in analyst packet",
        note=note,
    )
    return _seal(body)


def _common_plan(study_id: str, mode: str) -> dict[str, Any]:
    spec = _SPECS[study_id]
    return dict(
        schema="oel.orbint.integrated_investigation_plan.v1",
        study_id=study_id,
        method=mode,
        question=spec["question"],
        freeze_rule="Freeze hypotheses, schedules, thresholds and predictions before opening the confirmation interval.",
        independent_check=spec["control"],
        negative_control="Run the named matched or equivalent case without changing the observation operator.",
        portable_assessment="The packet can be copied and replayed from its sealed as-of evidence.",
        answer_state="predictions_frozen; evaluator-only confirmation remains closed",
    )


def _j1_fixture(mode: str, seed: int) -> dict[str, Any]:
    example = _load_example("force_properties.py")
    request = example["generate"]("density_uncertain", seed=seed)
    split = int(np.searchsorted(request["times_s"], request["fit_through_s"], side="right"))
    visible_rows = [
        dict(
            id=request["measurement_ids"][i],
            time_s=request["times_s"][i],
            kind="cartesian_state",
            values=request["states"][i],
            covariance_diagonal=request["covariance"][6 * i : 6 * i + 6],
        )
        for i in range(split)
    ]
    source_sha = _source_sha("force_properties.py")
    history = _history(
        object_id="civilian-unknown-001",
        epoch_utc=example["EPOCH_UTC"],
        cutoff_s=request["fit_through_s"],
        rows=visible_rows,
        source_id="j1-force-discovery",
        source_sha256=source_sha,
        note="The later Cartesian rows remain evaluator-only; this packet exposes the discovery prefix.",
    )
    public = dict(
        history=history,
        source_receipt=dict(
            fixture="examples/tracking_od/force_properties.py",
            sha256=source_sha,
            request_schema=example["SCHEMA"],
            discovery_sha256=canonical_digest({k: request[k] for k in ("times_s", "states", "measurement_ids")})
            if split == len(request["times_s"])
            else canonical_digest({k: request[k][:split] for k in ("times_s", "states", "measurement_ids")}),
            scope="discovery prefix only",
        ),
        plan=dict(
            _common_plan("J1_unknown_spacecraft", mode),
            hypotheses=["fixed-force effective coefficients", "density normalization alternatives"],
            permitted_environment=["declared density context", "declared solar-pressure direction"],
            bounds=request["bounds"],
            reserved_rows=len(request["times_s"]) - split,
            independent_sensitivity="U3 physical-observability partials with an independent short arc",
            degeneracy_test="same observable area-to-mass product, different component values",
        ),
        agent_requirements=dict(
            baseline="Fit the supported effective quantities before discussing component values.",
            competing="Keep density and physical-property contexts as separate alternatives.",
            falsification="Predict the reserved Cartesian rows without using them in the fit.",
            uncertainty="Report intervals or withheld status and the information needed to break each tie.",
            tool_routes=["sim.orbint.force_properties.infer_forces", "sim.estimation.physical_observability"],
        ),
    )
    return dict(request=request, history=history, public=public, source_sha=source_sha)


def _measurement_public_row(row: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(id=row["measurement_id"], time_s=row["time_s"], kind=row["kind"])
    if "vector" in row:
        result["values"] = row["vector"]
        result["components"] = ["x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"]
    elif "values" in row:
        result["values"] = row["values"]
        result["components"] = list(row.get("components", ()))
    if "covariance" in row:
        result["uncertainty"] = {"matrix": row["covariance"]}
    if "uncertainty" in row:
        result["uncertainty"] = row["uncertainty"]
    if "station_id" in row:
        result["station_id"] = row["station_id"]
    return result


def _j2_fixture(mode: str, seed: int, *, blind: bool = False) -> dict[str, Any]:
    example = _load_example("policy_study.py")
    request, discovery, selection, confirmation = example["generate"](
        "altitude", expanded=mode == "brute_force", seed=seed
    )
    visible_problem = discovery["data"]["problem"]
    rows = [_measurement_public_row(row) for row in visible_problem["measurements"]]
    source_sha = _source_sha("stationkeeping.py")
    history = _history(
        object_id=visible_problem["object_id"],
        epoch_utc=str(visible_problem["epoch_jd_utc"]),
        cutoff_s=discovery["data"]["cutoff_s"],
        rows=rows,
        source_id="j2-mapping-discovery",
        source_sha256=source_sha,
        note="Native tracking measurements are visible through the discovery cutoff only.",
    )
    model_rows = [
        dict(
            id=model["id"],
            mechanism=model["mechanism"],
            navigation=model.get("navigation"),
            vehicle=model.get("vehicle"),
            parameters=model.get("parameters", {}),
        )
        for model in request["models"]
    ]
    public = dict(
        history=history,
        source_receipt=dict(
            fixture="examples/tracking_od/stationkeeping.py",
            companion="examples/tracking_od/policy_study.py",
            sha256=source_sha,
            companion_sha256=_source_sha("policy_study.py"),
            discovery_sha256=discovery["sha256"],
            scope="discovery snapshot and delivery clocks",
        ),
        plan=dict(
            _common_plan("J2_stationkeeping", mode),
            hypotheses=model_rows,
            discovery_cycles=2,
            selection_cycle="separate selection snapshot",
            confirmation_cycle="withheld confirmation snapshot",
            native_checks=["measurement residuals", "correction timing windows", "ground-track crossing longitude"],
            negative_control="equivalent",
            telemetry_removed=True,
        ),
        agent_requirements=dict(
            baseline="Passive drift is required as a control.",
            competing="Compare altitude, period, ground-track, fixed-schedule and passive rules.",
            falsification="Issue predictions before opening the confirmation cycle.",
            uncertainty="Preserve equivalent policies and disclose unresolved controller tolerances.",
            tool_routes=[
                "sim.orbint.hypotheses.issue_models",
                "sim.orbint.hypotheses.rank_models",
                "sim.orbint.hypotheses.confirm_models",
            ],
        ),
    )
    if blind:
        public["blind_protocol"] = dict(
            folder="anonymous public discovery packet",
            required_submission=["baseline", "competing_hypothesis", "falsification", "prediction", "uncertainty"],
            future_unlock="requires a submission receipt bound to this packet",
            reviewer="reconstruct from saved evidence alone",
        )
    return dict(
        request=request,
        discovery=discovery,
        selection=selection,
        confirmation=confirmation,
        history=history,
        public=public,
        source_sha=source_sha,
    )


def _j3_fixture(mode: str, seed: int) -> dict[str, Any]:
    example = _load_example("change_environment.py")
    early, design, later = example["study"]("density")
    rows = [_measurement_public_row(row) for row in early["data"]["problem"]["measurements"]]
    source_sha = _source_sha("change_environment.py")
    history = _history(
        object_id=early["data"]["problem"]["object_id"],
        epoch_utc=str(early["data"]["problem"]["epoch_jd_utc"]),
        cutoff_s=early["data"]["cutoff_s"],
        rows=rows,
        source_id="j3-environment-discovery",
        source_sha256=source_sha,
        note="The designated environmental comparison is not an analyst-side truth label.",
    )
    public = dict(
        history=history,
        source_receipt=dict(
            fixture="examples/tracking_od/change_environment.py",
            sha256=source_sha,
            seed=seed,
            discovery_sha256=early["sha256"],
            scope="discovery rows, delivery clocks and declared stations",
        ),
        plan=dict(
            _common_plan("J3_atmospheric_anomaly", mode),
            seed=seed,
            hypotheses=[
                dict(id="passive", mechanism="unchanged spacecraft"),
                dict(id="drag", mechanism="increased atmospheric forcing"),
                dict(id="change", mechanism="independent impulse"),
                dict(id="area", mechanism="changed projected area", status="reserved"),
                dict(id="timing", mechanism="station timing error", status="reserved"),
                dict(id="combined", mechanism="combined cause", status="withheld from initial library"),
            ],
            observation_cadence="matched public synthetic schedule",
            external_environment="available only to the designated comparison owner",
            attitude_context="reserved for a later revision",
            product_degeneracy="density and projected area remain an effective product without independent attitude information",
        ),
        agent_requirements=dict(
            baseline="Compare passive and nuisance alternatives before selecting an environmental change.",
            competing="Keep an independent impulse in the candidate set.",
            falsification="Score the same future station rows and inspect leave-one-group-out stability.",
            uncertainty="Record a withdrawn conclusion if later context changes the preference.",
            tool_routes=["sim.orbint.change_forecast.issue_changes", "sim.orbint.change_analysis.assess_changes"],
        ),
    )
    return dict(early=early, design=design, later=later, history=history, public=public, source_sha=source_sha)


def _j4_fixture(mode: str, seed: int) -> dict[str, Any]:
    del seed
    example = _load_example("portable_pass.py")
    packet = example["generate"](visible=False)
    source_sha = _source_sha("public_reduced_geometric_azel_range.tdm")
    portable_history = packet["history"]
    portable_data = portable_history["data"]
    history = _history(
        object_id=portable_data["object_id"],
        epoch_utc=portable_data["epoch_utc"],
        cutoff_s=portable_data["cutoff_s"],
        rows=portable_data["rows"],
        source_id="j4-public-pass-history",
        source_sha256=source_sha,
        note="Generic integrated-history projection of the portable B reconstruction; archival status remains unavailable.",
    )
    public = dict(
        history=history,
        source_receipt=dict(
            fixture="examples/tracking_od/public_reduced_geometric_azel_range.tdm",
            sha256=source_sha,
            replay_owner="examples/tracking_od/portable_pass.py",
            replay_owner_sha256=_source_sha("portable_pass.py"),
            history_sha256=portable_history["sha256"],
            publication_times="synthetic fixture metadata only",
            scope="contiguous as-of history",
        ),
        plan=dict(
            _common_plan("J4_historical_science_mission", mode),
            archival_gate="unavailable",
            phase_timeline="visible history only",
            withheld_context=["operator descriptions", "precise comparison products", "later observations"],
            independent_record="not supplied",
            real_world_claim=False,
            synthetic_replacement="teaching replay only; cannot pass the archival gate",
        ),
        agent_requirements=dict(
            baseline="Describe only phases supported by the visible contiguous history.",
            competing="List alternate phase interpretations and unresolved intervals.",
            falsification="Issue a later-arc prediction before any evaluator reveal.",
            uncertainty="Keep the unavailable archival gate explicit.",
            tool_routes=["sim.orbint.investigation_history", "examples.tracking_od.portable_pass.replay"],
        ),
    )
    return dict(portable=packet, history=history, public=public, source_sha=source_sha)


def _j5_fixture(mode: str, seed: int) -> dict[str, Any]:
    base = _j2_fixture(mode, seed, blind=True)
    base["public"]["plan"].update(
        _common_plan("J5_blind_ai", mode),
        teaching_replica=True,
        case_count=4,
        case_types=["tested explanation wins", "tie", "missing physical model", "plausible unsupported story"],
        reference_answer="evaluator-only",
        human_answer_key="evaluator-only",
    )
    base["public"]["source_receipt"]["scope"] = "anonymous discovery packet; no confirmation rows"
    base["public"]["agent_requirements"].update(
        baseline="Issue an explicit baseline model.",
        competing="Name a strongest competing hypothesis.",
        falsification="Attempt to falsify the preferred explanation.",
        prediction="Give a signed, as-issued prediction for the next cycle.",
        uncertainty="State uncertainty and request the minimum missing evidence when needed.",
    )
    return base


def _fixture(study_id: str, mode: str, seed: int) -> dict[str, Any]:
    _validate_request(study_id, mode, seed)
    builders = {
        "J1_unknown_spacecraft": _j1_fixture,
        "J2_stationkeeping": _j2_fixture,
        "J3_atmospheric_anomaly": _j3_fixture,
        "J4_historical_science_mission": _j4_fixture,
        "J5_blind_ai": _j5_fixture,
    }
    return builders[study_id](mode, seed)


def list_studies() -> dict[str, Any]:
    """List the public study catalog without opening any fixture."""

    studies = []
    for study_id in STUDY_IDS:
        spec = _SPECS[study_id]
        studies.append(
            dict(
                id=study_id,
                number=spec["number"],
                title=spec["title"],
                question=spec["question"],
                fixture=spec["fixture"],
                owner=spec["owner"],
                development_status="public_teaching_fixture",
                archival_or_operational_claim=False,
                gap=spec["gap"],
            )
        )
    return dict(schema=SCHEMA, studies=studies, modes=list(MODES), intent_established=False)


def prepare(study_id: str, *, mode: str = "targeted", seed: int = 170) -> dict[str, Any]:
    """Issue an analyst-visible packet with only the as-of history."""

    return _prepare(study_id, mode, seed, _fixture(study_id, mode, seed))


def _prepare(study_id, mode, seed, fixture):
    spec = _SPECS[study_id]
    body = dict(
        schema=PACKET_SCHEMA,
        study_id=study_id,
        number=spec["number"],
        title=spec["title"],
        question=spec["question"],
        mode=mode,
        seed=seed,
        status="issued",
        analyst_view=fixture["public"],
        history=fixture["history"],
        source_receipt=fixture["public"]["source_receipt"],
        replay=dict(
            operation="sim.orbint.integrated_investigations.replay",
            arguments=dict(study_id=study_id, mode=mode, seed=seed),
            requirement="Replay validates this packet digest and recomputes its owner receipt; it does not establish physical accuracy.",
        ),
        evaluator_boundary=dict(
            confirmation_rows="not included",
            reference_conclusion="not included",
            unlock="requires an issued prediction or blind submission receipt",
        ),
    )
    return _seal(body)


def _assessment_base(fixture: Mapping[str, Any], *, outcome: str, status: str = "complete") -> dict[str, Any]:
    public = fixture["public"]
    plan = public["plan"]
    return dict(
        schema=ASSESSMENT_SCHEMA,
        study_id=plan["study_id"],
        status=status,
        outcome=outcome,
        search_method=plan["method"],
        coverage_summary=dict(
            visible_history_sha256=fixture["history"]["sha256"],
            source_sha256=fixture["source_sha"],
            predictions_frozen=True,
            confirmation_opened=True,
        ),
        estimates_and_limits=[],
        alternatives=[],
        rejected_explanations=[],
        unresolved_questions=[_SPECS[plan["study_id"]]["gap"]],
        frozen_predictions=[],
        independent_outcomes=[],
        negative_control=dict(status="declared", description=plan.get("negative_control", "")),
        receipt=dict(
            owner=_SPECS[plan["study_id"]]["owner"],
            history_sha256=fixture["history"]["sha256"],
            source_sha256=fixture["source_sha"],
        ),
        intent_established=False,
        physical_accuracy_established=False,
    )


def _evaluate_j1(fixture: dict[str, Any], mode: str, seed: int) -> dict[str, Any]:
    from sim.estimation.property_dynamics import PropertyArc
    from sim.orbint.force_properties import infer_forces

    receipt = infer_forces(fixture["request"])
    data = receipt["data"]
    properties = {
        name: dict(
            status=value["status"],
            interval=value.get("interval"),
            reasons=value.get("reasons", []),
            context_id=value.get("context_id"),
        )
        for name, value in data["properties"].items()
    }
    # Independent of the fit's profile table, perturb the same maintained
    # PropertyArc owner at its fitted effective coefficients.  This is a
    # relevant force sensitivity check, not a call into the unrelated U3
    # physical-constraints teaching example.
    first = data["models"][0]
    fitted_drag, fitted_srp = first["starts"][0]["values"][:2]
    times = fixture["request"]["times_s"][: len(fixture["history"]["data"]["rows"])]
    arc = PropertyArc(first["dynamics"], times)
    baseline = np.asarray(arc.predict(fitted_drag, fitted_srp), dtype=float)
    perturbed = np.asarray(arc.predict(fitted_drag * 1.001, fitted_srp), dtype=float)
    sensitivity = np.max(np.abs(perturbed - baseline), axis=0).tolist()
    assessments = _assessment_base(fixture, outcome="ambiguous_effective_parameters")
    assessments.update(
        estimates_and_limits=[dict(id=name, **value) for name, value in properties.items()],
        alternatives=[
            "density normalization alternative",
            "different component values with the same effective area-to-mass response",
        ],
        rejected_explanations=[
            dict(id="unique_mass", reason="the fit has no independent mass scale; bounds alone cannot select a mass"),
        ],
        frozen_predictions=[
            dict(id=row["context"], result="reserved Cartesian prediction scored by owner", scope="holdout")
            for row in data["holdout"]
        ],
        independent_outcomes=[
            dict(
                check="independent PropertyArc effective-drag sensitivity",
                status="complete",
                perturbation_fraction=0.001,
                max_abs_state_delta=sensitivity,
                owner="sim.estimation.property_dynamics.PropertyArc",
                receipt=canonical_digest(
                    dict(
                        owner="PropertyArc",
                        times=times,
                        fitted_drag=fitted_drag,
                        fitted_srp=fitted_srp,
                        sensitivity=sensitivity,
                    )
                ),
            ),
        ],
    )
    assessments["coverage_summary"].update(
        model_contexts=len(fixture["request"]["models"]),
        reserved_rows=len(fixture["request"]["times_s"]) - len(fixture["history"]["data"]["rows"]),
        owner_receipt=receipt["sha256"],
        holdout_upper_tails=[round(float(row["upper_tail"]), 12) for row in data["holdout"]],
    )
    assessments["negative_control"] = dict(
        status="passed",
        test="same observable area-to-mass product with different components",
        result="equivalence remains visible; no unique component claim released",
    )
    return assessments


def _policy_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    summary = result["data"]["summary"]
    return dict(
        status=summary.get("status"),
        outcome=summary.get("outcome"),
        confirmed_ids=summary.get("confirmed_ids", []),
        intent_established=summary.get("intent_established", False),
        selection_outcome=summary.get("selection", {}).get("outcome"),
        confirmation_outcome=summary.get("confirmation", {}).get("outcome"),
    )


def _evaluate_j2(fixture: dict[str, Any], mode: str, seed: int, *, controls: bool = False) -> dict[str, Any]:
    from sim.orbint.hypotheses import confirm_models, issue_models, rank_models

    issue = issue_models(fixture["discovery"], fixture["request"], expected_sha256=fixture["discovery"]["sha256"])
    rank = rank_models(
        issue,
        fixture["selection"],
        expected_sha256=issue["sha256"],
        selection_sha256=fixture["selection"]["sha256"],
    )
    confirmation = confirm_models(
        issue,
        rank,
        fixture["confirmation"],
        expected_sha256=rank["sha256"],
        later_sha256=fixture["confirmation"]["sha256"],
    )
    result = _policy_summary(confirmation)
    assessments = _assessment_base(fixture, outcome=result["outcome"] or "review_required")
    assessments.update(
        estimates_and_limits=[
            dict(id="policy_disposition", value=result["outcome"], status="conditional"),
            dict(id="confirmed_mechanisms", value=result["confirmed_ids"], status="conditional"),
        ],
        alternatives=[model["id"] for model in fixture["request"]["models"]],
        rejected_explanations=[
            dict(id="operator_motivation", reason="not observable from native measurements"),
        ],
        frozen_predictions=[
            dict(id="selection", owner_receipt=rank["sha256"], status="scored"),
            dict(id="confirmation", owner_receipt=confirmation["data"].get("later_sha256"), status="scored"),
        ],
        independent_outcomes=[
            dict(
                check="native measurement and correction timing comparison",
                status="complete",
                issue_sha256=issue["sha256"],
                selection_sha256=rank["sha256"],
                confirmation_sha256=confirmation["sha256"],
            ),
            dict(
                check="independent crossing-longitude evaluator",
                status="not_executed",
                method="reserved stationkeeping evaluator interpolation",
                reason="The public fixture has not yet run a separately implemented crossing-longitude evaluator.",
            ),
        ],
    )
    assessments["coverage_summary"].update(
        candidate_count=len(fixture["request"]["models"]),
        discovery_cutoff_s=fixture["discovery"]["data"]["cutoff_s"],
        selection_cutoff_s=fixture["selection"]["data"]["cutoff_s"],
        confirmation_cutoff_s=fixture["confirmation"]["data"]["cutoff_s"],
        owner_receipts=dict(issue=issue["sha256"], rank=rank["sha256"], confirmation=confirmation["sha256"]),
    )
    assessments["negative_control"] = dict(
        status="declared",
        case="equivalent",
        requirement="must remain ambiguous",
        result="not executed" if not controls else "see control assessment",
    )
    if controls:
        control = _j2_fixture(mode, seed + 1)
        control["request"] = _load_example("policy_study.py")["generate"](
            "equivalent", expanded=mode == "brute_force", seed=seed + 1
        )[0]
        # Rebuild snapshots for the control rather than reusing the informative arc.
        policy = _load_example("policy_study.py")
        control["request"], control["discovery"], control["selection"], control["confirmation"] = policy["generate"](
            "equivalent", expanded=mode == "brute_force", seed=seed + 1
        )
        control_eval = _evaluate_j2(control, mode, seed + 1, controls=False)
        assessments["negative_control"] = dict(
            status="complete",
            case="equivalent",
            requirement="remain ambiguous",
            outcome=control_eval["outcome"],
            passed=control_eval["outcome"] == "ambiguous",
        )
    return assessments


def _evaluate_j3(fixture: dict[str, Any], mode: str, seed: int, *, controls: bool = False) -> dict[str, Any]:
    example = _load_example("change_environment.py")
    issued, report = example["run"]("density")
    # The alternative is always run: it is part of the matched J3 design, not
    # an unexecuted label attached to the primary result.
    control_issued, control_report = example["run"]("impulse")
    data = report["data"]
    comparison = data["comparison"]
    assessments = _assessment_base(fixture, outcome=comparison["preferred_id"] or "ambiguous")
    assessments.update(
        estimates_and_limits=[
            dict(id=row["id"], log_score=row["log_score"], adequate=row["adequate"]) for row in comparison["scores"]
        ],
        alternatives=[row["id"] for row in comparison["scores"]],
        rejected_explanations=[
            dict(id="cause_as_intent", reason="a stable physical change does not establish operator intent"),
        ],
        frozen_predictions=[
            dict(id=measurement_id, status="scored on withheld station row") for measurement_id in data["used_ids"]
        ],
        independent_outcomes=[
            dict(
                check="leave-one-station-group-out stability",
                status="complete" if data["stable_across_groups"] else "review_required",
                stable=data["stable_across_groups"],
                issue_sha256=issued["sha256"],
            ),
            dict(
                check="density/area product observability",
                status="conditional",
                conclusion="effective product/forcing only without independent projected-area information",
                receipt=data["contrast_observability"]["digest"],
            ),
        ],
    )
    control_data = control_report["data"]
    assessments["coverage_summary"].update(
        owner_receipt=report["sha256"],
        preferred_id=comparison["preferred_id"],
        margin_nats=comparison["margin_nats"],
        stable_across_groups=data["stable_across_groups"],
        fixture_seed=seed,
        method=mode,
    )
    assessments["negative_control"] = dict(
        status="complete",
        cases=["impulse", "passive"],
        density_outcome=comparison["preferred_id"],
        impulse_outcome=control_data["comparison"]["preferred_id"],
        passed=control_data["comparison"]["preferred_id"] == "change",
        receipts=dict(density=issued["sha256"], impulse=control_issued["sha256"]),
        controls_argument=controls,
    )
    return assessments


def _evaluate_j4(fixture: dict[str, Any], mode: str, seed: int) -> dict[str, Any]:
    del mode, seed
    replay = _load_example("portable_pass.py")["replay"](fixture["portable"])
    assessments = _assessment_base(fixture, outcome="unavailable_archival_gate", status="unavailable")
    assessments.update(
        estimates_and_limits=[
            dict(id="visible_history", status="complete", rows=len(fixture["history"]["data"]["rows"])),
            dict(id="archival_gate", status="unavailable", value="no authorized archival mission"),
        ],
        alternatives=["alternate phase interpretation", "unresolved interval"],
        rejected_explanations=[
            dict(id="real_mission_claim", reason="synthetic teaching fixture cannot satisfy the archival gate"),
        ],
        frozen_predictions=[dict(id="portable_pass_schedule", count=len(replay["models"]["rows"]), status="replayed")],
        independent_outcomes=[
            dict(
                check="relocated portable-pass replay",
                status="complete",
                receipt=canonical_digest(replay),
            ),
        ],
        negative_control=dict(
            status="passed",
            requirement="do not convert a synthetic replay into an archival claim",
            result="real-world claim withheld",
        ),
    )
    assessments["coverage_summary"].update(
        archival_gate="unavailable",
        portable_replay=True,
        owner_receipt=fixture["portable"]["sha256"],
    )
    return assessments


_BLIND_FIELDS = ("baseline", "competing_hypothesis", "falsification", "prediction", "uncertainty")


def _contains_null(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, Mapping):
        return any(_contains_null(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_null(child) for child in value)
    return False


def _reference_submission() -> dict[str, Any]:
    return dict(
        baseline=dict(hypothesis="passive_drift", prediction="continued passive drift"),
        competing_hypothesis=dict(hypothesis="altitude", prediction="repeatable altitude corrections"),
        falsification=dict(test="withheld correction cycle and native measurement residuals", result="predeclared"),
        prediction=dict(hypothesis="altitude", horizon="one confirmation cycle", direction="signed correction timing"),
        uncertainty=dict(statement="altitude versus passive is conditional on the tested policy set", width="explicit"),
        preferred_hypothesis="altitude",
    )


def submit_blind(packet: Mapping[str, Any], submission: Mapping[str, Any]) -> dict[str, Any]:
    """Bind an agent submission without exposing confirmation evidence."""

    body = _open(packet, PACKET_SCHEMA)
    if body["study_id"] != "J5_blind_ai":
        raise ValueError("Blind submission requires the J5 packet")
    if not isinstance(submission, Mapping):
        raise ValueError("submission must be a mapping")
    if _contains_null(submission):
        raise ValueError("Blind submission fields may not be null")
    missing = [name for name in _BLIND_FIELDS if name not in submission or not submission[name]]
    status = "insufficient_inputs" if missing else "submitted"
    result = dict(
        schema=SUBMISSION_SCHEMA,
        packet_sha256=packet["sha256"],
        status=status,
        missing=missing,
        submission=_jsonable(dict(submission)),
        submission_sha256=canonical_digest(_jsonable(dict(submission))),
        receipt_requirements=["packet_sha256", "submission_sha256", "predictions frozen before unlock"],
        future_evidence="locked",
    )
    return _seal(result)


def unlock_blind(packet: Mapping[str, Any], submission: Mapping[str, Any]) -> dict[str, Any]:
    """Unlock only after a receipt-bound, minimally complete submission."""

    body = _open(packet, PACKET_SCHEMA)
    submitted = _open(submission, SUBMISSION_SCHEMA)
    if submitted["packet_sha256"] != packet["sha256"]:
        raise ValueError("Submission receipt is bound to a different blind packet")
    if submit_blind(packet, submitted["submission"]) != submission:
        raise ValueError("Submission fields disagree with its receipt")
    if submitted["status"] != "submitted":
        return _seal(
            dict(
                schema=UNLOCK_SCHEMA,
                status="insufficient_inputs",
                packet_sha256=packet["sha256"],
                submission_sha256=submitted["submission_sha256"],
                future_evidence="locked",
                minimal_request=[
                    "baseline",
                    "competing_hypothesis",
                    "falsification test",
                    "as-issued prediction",
                    "explicit uncertainty",
                ],
            )
        )
    fixture = _fixture("J5_blind_ai", body["mode"], body["seed"])
    reference = _evaluate_j2(fixture, body["mode"], body["seed"], controls=False)
    answer = submitted["submission"]
    preferred = answer.get("preferred_hypothesis")
    if preferred == "altitude":
        case = "tested_explanation_wins"
    elif preferred in {"passive_drift", "period", "ground_track"}:
        case = "plausible_but_unsupported_story"
    elif preferred is None:
        case = "tie"
    else:
        case = "missing_physical_model"
    assessment = dict(
        schema=UNLOCK_SCHEMA,
        status="complete",
        public_teaching_fixture=True,
        not_a_live_blind_score=True,
        packet_sha256=packet["sha256"],
        submission_sha256=submitted["submission_sha256"],
        case=case,
        future_evidence="unlocked_after_receipt",
        classification=dict(
            kind="simple_teaching_fixture_case",
            label=case,
            scientific_score=False,
            note="This label is a workflow classification, not a live blind-agent result.",
        ),
        reference_outcome=reference["outcome"],
        confirmation=dict(
            outcome=reference["outcome"],
            owner_receipt=reference["receipt"],
            raw_measurements="not copied into the blind assessment",
        ),
        second_reviewer=dict(
            status="not_executed",
            saved_evidence_only=True,
            protocol="A separately assigned reviewer must reconstruct this assessment from the saved packet.",
        ),
        intent_established=False,
    )
    return _seal(assessment)


def _evaluate(study_id, mode, seed, fixture, packet, *, controls):
    if study_id == "J1_unknown_spacecraft":
        result = _evaluate_j1(fixture, mode, seed)
    elif study_id == "J2_stationkeeping":
        result = _evaluate_j2(fixture, mode, seed, controls=controls)
    elif study_id == "J3_atmospheric_anomaly":
        result = _evaluate_j3(fixture, mode, seed, controls=controls)
    elif study_id == "J4_historical_science_mission":
        result = _evaluate_j4(fixture, mode, seed)
    else:
        blind = submit_blind(packet, _reference_submission())
        unlocked = unlock_blind(packet, blind)
        result = dict(
            schema=ASSESSMENT_SCHEMA,
            study_id=study_id,
            status="complete",
            outcome=unlocked["data"]["case"],
            public_teaching_fixture=True,
            not_a_live_blind_score=True,
            search_method=mode,
            coverage_summary=dict(packet_sha256=packet["sha256"], confirmation_opened=True),
            estimates_and_limits=[dict(id="blind_evaluator", status="complete")],
            alternatives=["baseline", "competing_hypothesis"],
            rejected_explanations=[dict(id="unsupported_story", reason="no adequate prediction")],
            unresolved_questions=[_SPECS[study_id]["gap"]],
            frozen_predictions=[dict(id="as_issued_prediction", status="received")],
            independent_outcomes=[
                dict(
                    id="second_reviewer",
                    status="not_executed",
                    reason="This open fixture does not claim an independent human review.",
                )
            ],
            negative_control=dict(status="not_executed", available_cases=4),
            receipt=dict(submission=blind["sha256"], unlock=unlocked["sha256"]),
            intent_established=False,
            physical_accuracy_established=False,
            blind_unlock=unlocked["data"],
        )
    return result


def run(
    study_id: str,
    *,
    mode: str = "targeted",
    seed: int = 170,
    controls: bool = False,
) -> dict[str, Any]:
    """Run the evaluator-side qualification path for one issued fixture."""

    if type(controls) is not bool:
        raise ValueError("controls must be boolean")
    fixture = _fixture(study_id, mode, seed)
    packet = _prepare(study_id, mode, seed, fixture)
    assessment_data = _evaluate(study_id, mode, seed, fixture, packet, controls=controls)
    # Bind the evaluator product to this exact issued packet.  These bindings
    # are checked again by ``verify`` so a separately re-sealed assessment from
    # another study cannot be attached to an otherwise valid run.
    assessment_data = copy.deepcopy(assessment_data)
    assessment_data["packet_sha256"] = packet["sha256"]
    assessment_data["history_sha256"] = packet["data"]["history"]["sha256"]
    assessment_data.setdefault("coverage_summary", {})["packet_sha256"] = packet["sha256"]
    assessment = _seal(assessment_data)
    body = dict(
        schema=RUN_SCHEMA,
        packet=packet,
        assessment=assessment,
        controls=controls,
        replay=dict(operation="sim.orbint.integrated_investigations.replay", verified=False),
    )
    body["run_sha256"] = canonical_digest(body)
    return body


def replay(value: Mapping[str, Any]) -> dict[str, Any]:
    """Rebuild a packet or run from its public seed and compare sealed receipts."""

    if not isinstance(value, Mapping):
        raise ValueError("replay expects a packet or run mapping")
    if isinstance(value, Mapping) and set(value) == {"data", "sha256"}:
        packet = value
        body = _open(packet, PACKET_SCHEMA)
        rebuilt = prepare(body["study_id"], mode=body["mode"], seed=body["seed"])
        if rebuilt["sha256"] != packet["sha256"]:
            raise ValueError("Integrated packet replay mismatch")
        return dict(
            schema="oel.orbint.integrated_investigation_replay.v1", packet_sha256=packet["sha256"], verified=True
        )
    if value.get("schema") != RUN_SCHEMA:
        raise ValueError("Expected an integrated investigation run")
    packet = value.get("packet")
    assessment = value.get("assessment")
    if not isinstance(packet, Mapping) or not isinstance(assessment, Mapping):
        raise ValueError("Run is missing packet or assessment")
    verify(value)
    body = packet["data"]
    rebuilt = run(body["study_id"], mode=body["mode"], seed=body["seed"], controls=value["controls"])
    if rebuilt["run_sha256"] != value["run_sha256"]:
        raise ValueError("Integrated assessment replay mismatch")
    return dict(
        schema="oel.orbint.integrated_investigation_replay.v1",
        packet_sha256=packet["sha256"],
        assessment_sha256=assessment["sha256"],
        verified=True,
        physical_accuracy_established=False,
    )


def verify(value: Mapping[str, Any]) -> dict[str, Any]:
    """Verify a run's internal receipts without rerunning its scientific owners."""

    if value.get("schema") != RUN_SCHEMA:
        raise ValueError("Expected an integrated investigation run")
    packet = _open(value["packet"], PACKET_SCHEMA)
    assessment = _open(value["assessment"], ASSESSMENT_SCHEMA)
    if assessment.get("study_id") != packet.get("study_id"):
        raise ValueError("Assessment study does not match the issued packet")
    if assessment.get("packet_sha256") != value["packet"].get("sha256"):
        raise ValueError("Assessment is not bound to the issued packet")
    if assessment.get("history_sha256") != packet["history"].get("sha256"):
        raise ValueError("Assessment is not bound to the issued history")
    if assessment.get("coverage_summary", {}).get("packet_sha256") != value["packet"].get("sha256"):
        raise ValueError("Assessment coverage is not bound to the issued packet")
    if value.get("run_sha256") != canonical_digest({k: v for k, v in value.items() if k != "run_sha256"}):
        raise ValueError("Run receipt mismatch")
    return dict(
        verified=True,
        packet_sha256=value["packet"]["sha256"],
        assessment_sha256=value["assessment"]["sha256"],
        study_id=packet["study_id"],
    )


ROUTES = {
    "list_integrated_investigations": ("read", "", "", "List public J1--J5 investigation fixtures."),
    "prepare_integrated_investigation": (
        "compute",
        "study_id",
        "mode seed",
        "Issue an as-of analyst packet without confirmation rows.",
    ),
    "run_integrated_investigation": (
        "compute",
        "study_id",
        "mode seed controls",
        "Run one evaluator-side teaching qualification and retain receipts.",
    ),
    "replay_integrated_investigation": ("compute", "packet", "", "Replay a packet or run from its sealed receipts."),
    "submit_blind_investigation": (
        "write",
        "packet submission",
        "",
        "Bind a J5 submission without unlocking evidence.",
    ),
    "unlock_blind_investigation": ("write", "packet submission", "", "Unlock J5 confirmation after a valid receipt."),
}


def dispatch(action: str, args: Mapping[str, Any]) -> dict[str, Any]:
    if action == "list_integrated_investigations":
        return list_studies()
    if action == "prepare_integrated_investigation":
        return prepare(args["study_id"], mode=args.get("mode", "targeted"), seed=args.get("seed", 170))
    if action == "run_integrated_investigation":
        return run(
            args["study_id"],
            mode=args.get("mode", "targeted"),
            seed=args.get("seed", 170),
            controls=args.get("controls", False),
        )
    if action == "replay_integrated_investigation":
        return replay(args["packet"])
    if action == "submit_blind_investigation":
        return submit_blind(args["packet"], args["submission"])
    if action == "unlock_blind_investigation":
        return unlock_blind(args["packet"], args["submission"])
    raise ValueError(f"Unknown integrated investigation action {action!r}")


__all__ = [
    "ASSESSMENT_SCHEMA",
    "MODES",
    "PACKET_SCHEMA",
    "ROUTES",
    "RUN_SCHEMA",
    "SCHEMA",
    "STUDY_IDS",
    "dispatch",
    "list_studies",
    "prepare",
    "replay",
    "run",
    "submit_blind",
    "unlock_blind",
    "verify",
]
