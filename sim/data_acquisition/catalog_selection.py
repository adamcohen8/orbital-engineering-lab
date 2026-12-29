"""Choose retained GP records at a fixed study epoch, keeping age distinct from eligibility."""

from __future__ import annotations

from sim.data_acquisition.contracts import AcquisitionError, canonical, epoch, stamp, strict_json
from sim.data_acquisition.inspection import inspect_bytes, provider_epoch, require_compatible

ADVISORY_AGE_S = 86400


class SelectionError(AcquisitionError):
    """Safe selection diagnostics, with no source rows, connection details or paths."""

    def __init__(self, message, **details):
        super().__init__("SELECTION_MISSING", message)
        self.details = details

    def result(self):
        return {**super().result(), "details": self.details}


def study_ages(selection, duration_s):
    """Old receipts without per-object ages remain usable."""
    return [dict(record, end_age_s=record["age_s"] + duration_s) for record in selection.get("freshness", [])]


def select_catalog(store, artifacts, *, object_ids, at, policy="latest-before", max_age_s=None, published_before=None):
    if not isinstance(artifacts, (list, tuple)) or not 1 <= len(artifacts) <= 64:
        raise AcquisitionError("INVALID_SELECTION", "Select 1..64 retained source artifact IDs.")
    if policy not in {"latest-before", "exact"}:
        raise AcquisitionError("INVALID_SELECTION", "Select exact or latest-before.")
    if max_age_s is not None and (type(max_age_s) not in (int, float) or not 0 <= max_age_s <= 180 * 86400):
        raise AcquisitionError("INVALID_SELECTION", "max_age_s must be a finite number from 0 to 15552000.")
    if (
        not isinstance(object_ids, (list, tuple))
        or not object_ids
        or any(type(i) is not int or not 1 <= i <= 999_999_999 for i in object_ids)
        or len(set(object_ids)) != len(object_ids)
    ):
        raise AcquisitionError("INVALID_SELECTION", "Select distinct positive integer catalog IDs.")
    when = epoch(at)
    cutoff = epoch(published_before) if published_before is not None else None
    # Retain only the latest eligible epoch per object. Do not accumulate an
    # unbounded list of older records when no explicit age limit was requested.
    best = {}
    conflicts = set()
    requested = set(object_ids)
    parents = []
    scope = None
    for artifact in artifacts:
        value, raw = store.get(artifact)
        if value["kind"] != "catalog" or value["format"] != "gp-json":
            raise AcquisitionError("INVALID_SELECTION", "Record selection requires GP JSON sources.")
        inspection = inspect_bytes(raw, kind=value["kind"], format=value["format"], provider=value["provider"])
        # A complete empty history fragment still documents a searched interval.
        # Keep it in the lineage, but let other fragments supply the elements.
        empty_history = (value.get("product") == "gp_history" and value.get("complete_response")
                         and inspection["parsed"] and inspection.get("record_count") == 0)
        if not empty_history:
            require_compatible(inspection)
        if scope is not None and value["scope"] != scope:
            raise AcquisitionError("INVALID_SELECTION", "Selection cannot combine different connection scopes.")
        scope = value["scope"]
        parents.append({"artifact_id": artifact, "sha256": value["sha256"]})
        for row in strict_json(raw):
            oid = int(row["NORAD_CAT_ID"])
            if oid not in requested:
                continue
            date = provider_epoch(row["EPOCH"])
            if date > when or (policy == "exact" and date != when):
                continue
            if cutoff and (not row.get("CREATION_DATE") or provider_epoch(row["CREATION_DATE"]) >= cutoff):
                continue
            if oid not in best or date > best[oid][0]:
                best[oid] = date, row
                conflicts.discard(oid)
            elif date == best[oid][0] and row != best[oid][1]:
                conflicts.add(oid)

    selected, freshness = [], []
    for oid in object_ids:
        if oid not in best:
            relation = "exactly at" if policy == "exact" else "at or before"
            bound = f" published before {stamp(cutoff)}" if cutoff else ""
            raise SelectionError(
                f"No eligible GP record for NORAD {oid} {relation} {stamp(when)}{bound}. "
                "Inspect the IDs and coverage or supply another source for the requested time.",
                reason="no_match",
                object_id=oid,
                at=stamp(when),
                policy=policy,
                published_before=published_before,
            )
        date, row = best[oid]
        age = (when - date).total_seconds()
        if max_age_s is not None and age > max_age_s:
            raise SelectionError(
                f"NORAD {oid} at {stamp(when)} has a newest eligible epoch of {stamp(date)} "
                f"(age {age} s), exceeding the explicit limit of {max_age_s} s.",
                reason="age_limit",
                object_id=oid,
                at=stamp(when),
                epoch=stamp(date),
                age_s=age,
                max_age_s=max_age_s,
            )
        if oid in conflicts:
            raise AcquisitionError(
                "AMBIGUOUS_SELECTION", "Multiple records share the selected epoch. Narrow the sources."
            )
        record = dict(object_id=oid, epoch=stamp(date), age_s=age)
        if age > ADVISORY_AGE_S:
            record["advisory"] = (
                f"Elements are {age / 3600:.2f} h old at the requested start, over 24 h. "
                "Prediction accuracy may be reduced."
            )
        freshness.append(record)
        selected.append(
            {"CENTER_NAME": "EARTH", "REF_FRAME": "TEME", "TIME_SYSTEM": "UTC", "MEAN_ELEMENT_THEORY": "SGP4", **row}
        )

    selection = dict(
        policy=policy,
        at=stamp(when),
        max_age_s=max_age_s,
        published_before=published_before,
        advisory_age_s=ADVISORY_AGE_S,
        freshness=freshness,
    )
    raw = canonical(selected)
    source_terms, source_receipts = [], {}
    for parent in parents:
        source = store.get(parent["artifact_id"])[0]
        source_terms.append(source.get("terms", {}))
        source_receipts.update(source.get("source_receipts", {}))
        source_receipts[parent["artifact_id"]] = {k: v for k, v in source.items() if k != "source_receipts"}
    result = store.put(
        raw,
        {
            "provider": "local",
            "kind": "catalog",
            "format": "gp-json",
            "parents": parents,
            "source_receipts": source_receipts,
            "selection": selection,
            "inspection": inspect_bytes(raw, kind="catalog", format="gp-json"),
            "terms": {"redistribution": "inherits-all-source-restrictions", "sources": source_terms},
        },
        scope=scope or "local",
    )
    for parent in parents:
        store.pin(parent["artifact_id"], result["artifact_id"])
    return result
