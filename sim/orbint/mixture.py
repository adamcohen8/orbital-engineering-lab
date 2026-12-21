"""Score frozen controller paths as a mixture, retaining their within-arc correlations."""

import numpy as np
from scipy.linalg import block_diag
from scipy.special import logsumexp

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.forecast_verification import score_correlated_innovations
from sim.estimation.measurement_evidence import PV

from .prediction import gaussian_log_score


def evaluate_mixture(model, rows, floor, minimum):
    obs = np.ravel([r["vector"] for r in rows])
    ids = [f"{r['measurement_id']}/{field}" for r in rows for field in PV]
    noise = block_diag(*(r["covariance"] for r in rows))
    scores = []
    identities = []
    for c in model["components"]:
        root = np.asarray(c["state_root"])
        cov = noise + root @ root.T
        residual = obs - np.ravel(c["predictions"])
        diagnostics = score_correlated_innovations(residual, cov, sample_ids=ids, arc_id="holdout")
        value = gaussian_log_score(diagnostics["joint_nis"], cov)
        tail = diagnostics["upper_tail_probability"]
        scores.append(
            dict(
                pulses=c["pulses"],
                weight=c["weight"],
                log_score=value,
                joint_nis=diagnostics["joint_nis"],
                upper_tail=tail,
                adequate=tail >= floor,
            )
        )
        identities.append((canonical_digest([c["predictions"], cov.tolist()]), c["weight"]))
    adequate_weight = sum((s["weight"] for s in scores if s["adequate"]), 0.0)
    return dict(
        ids=model["ids"],
        variant=model["variant"],
        fit_log_score=model["fit_log_score"],
        forecast_sha256=canonical_digest(sorted(identities)),
        adequate_weight=adequate_weight,
        adequate=adequate_weight >= minimum,
        log_score=float(logsumexp([np.log(s["weight"]) + s["log_score"] for s in scores])),
        component_scores=scores,
    )


def check_paths(first, second, joint):
    """Require adequate mass on the same paths in both arcs and their joint check."""
    if joint["status"] != "complete":
        return
    minimum = first["behavior"]["settings"]["uncertainty"]["min_adequate_weight"]
    for candidate in joint["evidence"]:
        shared = []
        for window in (first, second):
            evidence = next(e for e in window["evidence"] if e["ids"] == candidate["ids"])
            shared.append({tuple(c["pulses"]) for c in evidence["component_scores"] if c["adequate"]})
        mass = 0.0
        for path in candidate["component_scores"]:
            path["passes_all"] = path["adequate"] and all(tuple(path["pulses"]) in keys for keys in shared)
            if path["passes_all"]:
                mass += path["weight"]
        candidate["common_adequate_weight"] = mass
    if not any(e["common_adequate_weight"] >= minimum for e in joint["evidence"]):
        joint.update(outcome="no_supported_hypothesis", preferred_ids=[])
    elif any(e["ids"] == joint["preferred_ids"] and e["common_adequate_weight"] < minimum for e in joint["evidence"]):
        joint.update(outcome="ambiguous", preferred_ids=[])
