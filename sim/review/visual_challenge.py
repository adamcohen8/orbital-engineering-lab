"""A local falsification check over two precomputed arms. No experiment execution or confidence claim."""

from __future__ import annotations

from sim.review.od import _digest, _label, _number
from sim.review.visual_science import samples
from sim.review.visual_transforms import shape


def _groups(packet, test):
    _, tables = samples(packet)
    table = tables["samples"]
    for k, roles in (("pair", ("identity",)), ("arm", ("category", "identity"))):
        if table.fields.get(test[k], {}).get("role") not in roles:
            raise ValueError(f"Use a declared {k} field with role in {roles}")
    field = table.fields.get(test["outcome"], {})
    if field.get("type") != "number" or field["unit"] != test["unit"]:
        raise ValueError("Outcome and units must match both packets")
    groups = {}
    for i, row in enumerate(table.rows):
        pair = row[test["pair"]]
        arm = row[test["arm"]]
        if pair is None or arm not in (test["control"], test["treatment"]):
            raise ValueError("Supply explicit matched identities and exactly the declared arms")
        group = groups.setdefault(pair, {})
        if arm in group:
            raise ValueError("Duplicate arm within pair. Include the independent replicate in the pair ID")
        value = row[test["outcome"]] if row.get("status", "ok") == "ok" else None
        group[arm] = (value, i)
    return groups


def _contrasts(groups, test):
    deltas = []
    missing = []
    for key, group in sorted(groups.items()):
        control, ci = group.get(test["control"], (None, None))
        treatment, ti = group.get(test["treatment"], (None, None))
        if control is None or treatment is None:
            missing.append(key)
            continue
        delta = treatment - control
        _number(delta)
        deltas.append(dict(pair=key, control_row=ci, treatment_row=ti, delta=delta))
    sign = 1 if test["direction"] == "higher" else -1
    hits = sum(d["delta"] * sign > test["margin"] for d in deltas)
    status = (
        "inconclusive" if missing or len(deltas) < test["min_pairs"] else ("met" if hits == len(deltas) else "not_met")
    )
    return dict(
        result=status,
        complete=len(deltas),
        hits=hits,
        total=len(groups),
        missing=len(missing),
        missing_examples=missing[:8],
        pairs=deltas[:32],
        all_pairs_sha256=_digest([deltas, missing]),
        rule="Treatment minus control must exceed the directional margin in every complete pair. Missing or insufficient pairs are inconclusive.",
    )


def propose(test, packets, marks):
    shape(test, "source pair arm control treatment outcome unit direction margin min_pairs")
    for k in ("source", "pair", "arm", "control", "treatment", "outcome", "unit", "direction"):
        _label(test[k])
    _number(test["margin"])
    if (
        test["direction"] not in ("higher", "lower")
        or test["margin"] < 0
        or type(test["min_pairs"]) is not int
        or not 2 <= test["min_pairs"] <= 5000
        or test["control"] == test["treatment"]
        or test["pair"] == test["arm"]
    ):
        raise ValueError("Use distinct arms and keys, higher or lower, nonnegative margin and at least two pairs")
    name = test["source"]
    if name not in packets or not any(
        m["source"] == name and test["outcome"] in (m["fields"].get("x"), m["fields"].get("y")) for m in marks
    ):
        raise ValueError("Link the proposed outcome to a reviewed mark from the discovery source")
    if not isinstance(packets[name], dict):
        raise ValueError("Matched checks require paired sample packets")
    groups = _groups(packets[name], test)
    return dict(
        discovery=_contrasts(groups, test),
        pair_hashes=sorted(_digest(k) for k in groups),
        fields_sha256=_digest(packets[name]["data"]["fields"]),
    )


def challenge(proposal, packets, pin):
    if set(packets) != {"check"} or not isinstance(packets["check"], dict) or packets["check"].get("sha256") != pin:
        raise ValueError("Supply only the separate check packet pinned at the start")
    packet = packets["check"]
    test = proposal["request"]["test"]
    groups = _groups(packet, test)
    if _digest(packet["data"]["fields"]) != proposal["result"]["fields_sha256"]:
        raise ValueError("Check field definitions changed")
    if set(proposal["result"]["pair_hashes"]).intersection(_digest(k) for k in groups):
        raise ValueError("Discovery pair reused. Supply independent matched pairs")
    return dict(
        check=_contrasts(groups, test),
        sha256=pin,
        disposition="exploratory",
        scope="Fixed sample comparison only. Disjoint identifiers cannot establish independent ancestry or causality.",
    )
