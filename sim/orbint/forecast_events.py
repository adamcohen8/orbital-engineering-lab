"""Sampled engineering consequences of frozen native forecasts."""

from math import fsum

from .comparison_contract import schedule


def range_events(issue, horizons, passive, *, values=None):
    """Report sampled closest range and differences from passive motion.

    Take the minimum of the predictive means, with ties going to the first
    epoch. Neither the continuous closest approach nor its uncertainty is
    inferred. Missing even one scheduled range can move the observed minimum.
    """
    plan = issue["plan"]
    rows = schedule(plan["rows"])
    means = {
        c["id"]: {
            r["row_id"]: fsum(
                d["weight"] * a["prediction"][i] for d, a in zip(plan["draws"], c["attempts"], strict=True)
            )
            for i, r in enumerate(rows)
            if r["component"] == "range_km" and r["units"] == "km"
        }
        for c in issue["candidates"]
    }
    result = []
    for horizon in horizons:
        ids = set(horizon["row_ids"])
        epochs = {r["row_id"]: r["epoch_s"] for r in rows if r["row_id"] in ids and r["row_id"] in means[passive]}
        if not epochs:
            result.append(dict(id=horizon["id"], status="no_range_coverage"))
            continue

        def minimum(series, epochs=epochs):
            key = min(epochs, key=lambda k: (series[k], epochs[k], k))
            return dict(row_id=key, epoch_s=epochs[key], range_km=series[key])

        actual = minimum(values) if values is not None and epochs.keys() <= values.keys() else None
        reference = minimum(means[passive])
        entries = []
        for name, series in means.items():
            point = minimum(series)
            entries.append(
                dict(
                    id=name,
                    predicted=point,
                    change_from_passive_km=point["range_km"] - reference["range_km"],
                    observed_minus_predicted_km=actual["range_km"] - point["range_km"] if actual else None,
                    event_time_error_s=actual["epoch_s"] - point["epoch_s"]
                    if actual and len(set(epochs.values())) > 1
                    else None,
                )
            )
        result.append(
            dict(
                id=horizon["id"],
                event="minimum_sampled_range",
                status="issued" if values is None else ("observed" if actual else "incomplete"),
                distinct_epochs=len(set(epochs.values())),
                observed=actual,
                candidates=entries,
            )
        )
    return result
