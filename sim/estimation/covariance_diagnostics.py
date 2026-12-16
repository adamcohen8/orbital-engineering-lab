"""Read-only uncertainty diagnostics for issued OD data and joint predictions."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date

import numpy as np
from scipy.stats import binomtest, chi2

from .batch_least_squares import _svd_diagnostics
from .forecast_verification import _rtn_matrix
from .od_dynamics import CartesianEstimate, ODFrame
from .predictive_distribution import StudentTPrediction, score_prediction

SCHEMA = "oel.od_covariance.v1"
REPORT = "oel.od_covariance_report.v1"


def _fields(row, required, optional=""):
    if not isinstance(row, dict) or not set(required.split()) <= set(row) <= set((required + " " + optional).split()):
        raise ValueError(f"expected {required} with optional fields {optional or 'none'}")


def _text(value):
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError("expected a nonempty printable identifier")
    return value


def _array(value, ndim):
    array = np.asarray(value)
    if array.ndim != ndim or not array.size or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError("expected a nonempty finite numeric array")
    return array.astype(float)


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _growth(samples, origin, warnings):
    if not isinstance(samples, list) or not samples:
        raise ValueError("forecast needs one or more Cartesian estimates")
    if origin is not None and (type(origin) not in (float, int) or not math.isfinite(origin)):
        raise ValueError("expected finite forecast_origin_s")
    if origin is None:
        warnings.append("Forecast origin unavailable. Growth is relative to the first supplied sample.")
    rows = []
    previous = -math.inf
    for sample in samples:
        _fields(sample, "schema frame state covariance components units conditioning normalization")
        _fields(sample["frame"], "origin axes epoch elapsed_s time_scale provenance")
        frame = ODFrame(**sample["frame"])
        estimate = CartesianEstimate(frame, _array(sample["state"], 1), _array(sample["covariance"], 2))
        contract = estimate.to_dict()
        if any(sample[k] != contract[k] for k in ("schema", "components", "units", "normalization")):
            raise ValueError("expected dimensional Cartesian estimates in km and km/s")
        labels = {k: _text(v) for k, v in sample["frame"].items() if k != "elapsed_s"}
        labels["conditioning"] = _text(sample["conditioning"])
        if not rows:
            expected = labels
        if labels != expected or frame.elapsed_s <= previous:
            raise ValueError("expected a single frame and strictly increasing sample epochs")
        if origin is not None and frame.elapsed_s < origin:
            raise ValueError("forecast precedes origin")
        previous = frame.elapsed_s
        if frame.axes not in ("EME2000", "J2000") or frame.origin != "NAIF:399":
            raise ValueError("expected an Earth-centered EME2000 or J2000 state")
        c = estimate.covariance * 1e6
        basis = _rtn_matrix(estimate.state)
        sigmas = []
        for part in (c[:3, :3], c[3:, 3:]):
            sigmas.append(np.sqrt(np.maximum(0, np.diag(basis @ part @ basis.T))).tolist())
        pos = float(np.sqrt(np.trace(c[:3, :3])))
        vel = float(np.sqrt(np.trace(c[3:, 3:])))
        if not rows:
            initial = pos
        if np.linalg.matrix_rank(c, hermitian=True) < 6:
            warnings.append(
                f"At {previous:g} s the supplied state covariance is numerically rank deficient in Cartesian units."
            )
        rows.append(
            dict(
                elapsed_s=previous,
                horizon_s=None if origin is None else previous - origin,
                position_rss_m=pos,
                velocity_rss_m_s=vel,
                position_rtn_sigma_m=sigmas[0],
                velocity_rtn_sigma_m_s=sigmas[1],
                position_ratio_to_first=pos / initial if initial else None,
            )
        )
    return rows


def _geometry(design, warnings):
    if design is None:
        warnings.append("Observability unavailable. Supply the whitened measurement design without prior rows.")
        return None
    a = _array(design, 2)
    lengths = np.linalg.norm(a, axis=0)
    if not np.isfinite(lengths).all():
        raise ValueError("design column norms overflow")
    scaled = a / np.where(lengths == 0, 1.0, lengths)
    rank, values, condition = _svd_diagnostics(scaled)
    if rank < a.shape[1]:
        warnings.append("Observations alone do not resolve all fitted parameters. Check geometry and prior dependence.")
    elif condition > 1 / np.sqrt(np.finfo(float).eps):
        warnings.append("Ill-conditioned measurement geometry after normalizing parameter columns.")
    return dict(
        rows=len(a),
        parameters=a.shape[1],
        rank=rank,
        unobservable_dimensions=a.shape[1] - rank,
        column_norms=lengths.tolist(),
        normalized_singular_values=values,
        normalized_condition=condition,
    )


def _blocks(packet, warnings):
    blocks = packet.get("innovations", [])
    receiver = None
    if "receiver" in packet:
        from .receiver_quality import GNSSSignalQualityModel

        spec = packet["receiver"]
        _fields(spec, "training_end parameters")
        receiver = GNSSSignalQualityModel.from_mapping(spec["parameters"])
        if receiver.quality_field != "S2W" or receiver.minimum_quality_dbhz is not None:
            raise ValueError(
                "review requires the all-signal S2W model. Apply documented sample selection before review"
            )
        receiver_cutoff = date.fromisoformat(spec["training_end"])
        if not blocks:
            raise ValueError("receiver model requires measurement blocks")
    if not isinstance(blocks, list) or ("innovations" in packet and not blocks):
        raise ValueError("expected a non-empty list of correlated innovation blocks")
    model = None
    if "model" in packet:
        spec = packet["model"]
        _fields(spec, "nu shape_multiplier training_end")
        if not blocks:
            raise ValueError("a measurement model requires innovation blocks")
        model = StudentTPrediction(spec["nu"], spec["shape_multiplier"])
        cutoff = date.fromisoformat(spec["training_end"])
    arcs = set()
    results = []
    for block in blocks:
        _fields(block, "arc_id sample_ids innovations joint_covariance", "day horizon_s s2w_dbhz")
        arc = _text(block["arc_id"])
        if arc in arcs:
            raise ValueError("duplicate innovation arc")
        arcs.add(arc)
        if not isinstance(block["sample_ids"], list):
            raise ValueError("sample_ids must be a list")
        ids = [_text(x) for x in block["sample_ids"]]
        if "day" in block:
            day = date.fromisoformat(block["day"])
        if model and ("day" not in block or day <= cutoff):
            raise ValueError("all prediction dates must follow the frozen model training period")
        c = _array(block["joint_covariance"], 2)
        if receiver is not None:
            if "day" not in block or day <= receiver_cutoff:
                raise ValueError("receiver prediction must follow training")
            values = block.get("s2w_dbhz")
            if not isinstance(values, dict) or set(values) != set(ids):
                raise ValueError("S2W must match every signal identity")
            signals = [{"S2W": values[i]} for i in ids]
            c = receiver.forecast_covariance(signals, c)
        elif "s2w_dbhz" in block:
            raise ValueError("S2W supplied without a receiver policy")
        score = score_prediction(
            innovations=_array(block["innovations"], 1), joint_covariance=c, sample_ids=ids, arc_id=arc, model=model
        )
        score["gaussian_equivalent"] = (
            model.gaussian_equivalent(score["base_quadratic_form"], score["dof"]) if model else score["joint_nis"]
        )
        if "day" in block:
            score["day"] = block["day"]
        if "horizon_s" in block:
            horizon = block["horizon_s"]
            if type(horizon) not in (int, float) or not math.isfinite(horizon) or horizon <= 0:
                raise ValueError("expected a positive holdout horizon")
            score["horizon_s"] = horizon
        if score["two_sided_p"] < 0.01 / len(blocks):
            direction = "large" if score["upper_tail_probability"] < 0.5 else "small"
            warnings.append(
                f"{arc} has an unusually {direction} joint error. Inspect measurement bias, correlations and calibration."
            )
        results.append(score)
    return results


def _summary(rows, warnings):
    if not rows:
        warnings.append("No withheld measurements supplied. Marginal uncertainty alone cannot establish calibration.")
        return None
    n = len(rows)
    dof = sum(x["dof"] for x in rows)
    coverage = []
    for i, item in enumerate(rows[0]["containment"]):
        level = item["probability"]
        hits = sum(x["containment"][i]["inside"] for x in rows)
        p = float(binomtest(hits, n, level).pvalue)
        coverage.append(dict(probability=level, inside=hits, fraction=hits / n, conditional_p=p))
        if p < 0.01 / 3:
            warnings.append(
                f"Containment at {level:.2%} is inconsistent with the specified law if blocks are independent."
            )
    warnings.append(
        "Independence and withholding are not verified. Innovation coverage does not qualify the state covariance."
    )
    total = sum(x["joint_nis"] for x in rows)
    radial = sum(x["gaussian_equivalent"] for x in rows)
    p = float(2 * min(chi2.cdf(radial, dof), chi2.sf(radial, dof)))
    if p < 0.01:
        warnings.append(
            "Aggregate radial dispersion is inconsistent with the stated prediction law under independent blocks."
        )
    if len({row.get("horizon_s") for row in rows}) > 1:
        warnings.append(
            "Mixed prediction leads. Inspect each horizon separately before interpreting aggregate results."
        )
    return dict(
        blocks=n,
        dof=dof,
        joint_nis=total,
        nis_per_dof=total / dof,
        coverage=coverage,
        gaussian_equivalent_per_dof=radial / dof,
        conditional_dispersion_p=p,
    )


def _compare_reference(packet):
    from .state_reference import reconstruct_state_reference, validate_state_reference_record

    reference = packet["reference"]
    if not packet.get("forecast"):
        return reconstruct_state_reference(reference)
    _fields(reference, "contract record")
    if packet.get("forecast_origin_s") is None:
        raise ValueError("supply forecast_origin_s for a paired state comparison")
    record = reference["record"]
    if not isinstance(record, dict):
        raise ValueError("expected a single reference record")
    try:
        reference_epoch = float(record.get("epoch_s"))
    except (TypeError, ValueError) as exc:
        raise ValueError("reference record epoch_s must be finite numeric data") from exc
    if not math.isfinite(reference_epoch):
        raise ValueError("reference record epoch_s must be finite numeric data")
    matches = [
        s
        for s in packet["forecast"]
        if np.isclose(float(s["frame"]["elapsed_s"]), reference_epoch, rtol=0.0, atol=1.0e-9)
    ]
    if len(matches) != 1:
        raise ValueError("reference epoch must identify exactly one forecast sample")
    sample = matches[0]
    frame = sample["frame"]
    expected = dict(
        frame=frame["axes"],
        origin=frame["origin"],
        epoch_scale=frame["time_scale"],
        epoch_anchor=frame["epoch"],
        epoch_s=frame["elapsed_s"],
        horizon_s=frame["elapsed_s"] - packet["forecast_origin_s"],
        state=sample["state"],
        covariance=sample["covariance"],
    )
    return validate_state_reference_record(record, reference["contract"], forecast_row=expected)


def diagnose(packet):
    """Analyze data only. No scenario, plugin, file or remote resource is evaluated."""
    _fields(
        packet, "schema object_id", "innovations model receiver forecast forecast_origin_s whitened_design reference"
    )
    if packet["schema"] != SCHEMA:
        raise ValueError("unknown covariance input schema")
    obj = _text(packet["object_id"])
    digest = _digest(packet)
    warnings = []
    growth = []
    if "forecast" in packet:
        growth = _growth(packet["forecast"], packet.get("forecast_origin_s"), warnings)
    elif "forecast_origin_s" in packet:
        raise ValueError("forecast_origin_s requires forecast samples")
    design = _geometry(packet.get("whitened_design"), warnings)
    results = _blocks(packet, warnings)
    summary = _summary(results, warnings)
    if not growth:
        warnings.append("No Cartesian forecast supplied. State uncertainty growth is unavailable.")
    reference = None
    if "reference" in packet:
        reference = _compare_reference(packet)
        if reference["status"].startswith("unavailable"):
            warnings.append(
                "State-reference assessment unavailable. Check the evidence contract and independent sample count."
            )
        elif reference["status"] == "inconsistent":
            warnings.append(
                "Six-state comparison failed a consistency check. Inspect the assessment before using the estimate."
            )
        elif reference["status"] == "validated_record":
            warnings.append("One paired reference check cannot establish population coverage.")
    else:
        warnings.append("No independent state reference comparison supplied.")
    if not (growth or results or design or reference):
        raise ValueError("supply forecast samples, observations, a reference or a whitened design")
    report = dict(
        schema=REPORT,
        object_id=obj,
        packet_sha256=digest,
        warnings=warnings,
        innovations=results,
        growth=growth,
        observability=design,
        summary=summary,
        reference=reference,
        model=packet.get("model"),
        receiver=packet.get("receiver"),
        state_qualified=False,
    )
    json.dumps(report, allow_nan=False)
    return report
