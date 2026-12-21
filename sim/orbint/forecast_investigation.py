"""Link checked forecast evidence into an existing portable investigation."""

from copy import deepcopy

from sim.analysis.study_lifecycle import _identifier
from sim.data_io.time import parse_time
from sim.frame_time import epoch_julian_date

from . import investigation, investigation_store
from .forecast import verify_forecast


def forecast_annotations(
    issued, assessment, *, expected_sha256, assessment_sha256, existing_claims=(), existing_experiments=()
):
    """Cite the actual forecast records. Retain the full sealed documents alongside the study."""
    verify_forecast(issued, assessment, expected_sha256=expected_sha256, assessment_sha256=assessment_sha256)
    record = issued["data"]
    result = assessment["data"]
    claim = record["claim"]
    name = _identifier(claim["id"], "claim", step=True)
    parent = record["parent"]
    claims = list(deepcopy(existing_claims))
    experiments = list(deepcopy(existing_experiments))
    supersedes = []
    if parent:
        prior = parent["claim_id"]
        if not any(
            r["id"] == prior
            and parent["assessment_sha256"] in r["statement"]
            and parent["issued_sha256"] in r["statement"]
            for r in claims
        ):
            raise ValueError("The investigation lacks the pinned parent forecast")
        supersedes = [prior]
        claims = [r for r in claims if r["id"] != prior]
    if any(r["id"] == name for r in claims):
        raise ValueError("Forecast claim already exists")
    proposal = record["proposal"]
    seed = proposal["data"]["request"]["seed"] if proposal else 0
    rival = result["contrary"]
    contrary = (
        f"Strongest rival {rival['model']}, claim minus rival {rival['claim_minus_rival_nats']:.6g} nats."
        if rival
        else "No complete score comparison."
    )
    rule = claim["falsifier"]
    status = result["status"]
    start = len(experiments)
    for kind, reason in (
        ("issue", f"Forecast {expected_sha256} for {record['plan']['history_id']}."),
        ("assessment", f"Assessment {assessment_sha256} returned {status}. {contrary}"),
    ):
        experiments.append(
            dict(
                id=f"forecast-{kind}-{expected_sha256[:16]}",
                state="complete",
                seed=seed,
                cost="One archived comparison",
                reason=reason,
            )
        )
    claims.append(
        dict(
            id=name,
            level="forecast",
            statement=f"{claim['model']} forecast {expected_sha256} received {status} in assessment {assessment_sha256}.",
            disposition=status.replace("_", " "),
            supersedes=supersedes,
            limitations=(
                f"{claim['scope']} A resolved rival or normalized NIS above {rule['max_nis_per_component']:.6g} contradicts the claim. "
                f"{contrary} Missing information includes {claim['missing_information']}"
            ),
            evidence=[dict(product="experiments", pointer=f"/{i}/reason") for i in (start, start + 1)],
            counterevidence=[dict(product="experiments", pointer=f"/{start + 1}/reason")] if rival else [],
        )
    )
    return dict(claims=claims, experiments=experiments)


def save_forecast_revision(root, brief, issued, assessment, *, expected_sha256, assessment_sha256, parent, branch=None):
    """Publish one revision only after checking history identity and replaying the assessment."""
    products = investigation_store.load(root, parent)["products"]
    annotations = forecast_annotations(
        issued,
        assessment,
        expected_sha256=expected_sha256,
        assessment_sha256=assessment_sha256,
        existing_claims=products.get("claims", []),
        existing_experiments=products.get("experiments", []),
    )
    history = products["history"]
    view = issued["data"]["vintage"]["data"]
    if (
        history["object_id"] != view["object_id"]
        or epoch_julian_date(parse_time(history["epoch_utc"]), "UTC") != view["epoch_jd_utc"]
    ):
        raise ValueError("Investigation and forecast must use the same object and clock")
    return investigation.save_investigation(root, brief, parent=parent, branch=branch, annotations=annotations)
