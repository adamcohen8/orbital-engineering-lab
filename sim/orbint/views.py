"""Project a single comparable observable to the scientific view planner."""

from sim.review.visual_science import sample_packet

from .history import history


def residual_samples(source, *, component, **query):
    h = history(source, detail=True, **query)
    rows = []
    contexts = set()
    for obs in h["measurements"]:
        a = obs["audit"]
        if "residual" not in a:
            continue
        for c, u, r, z in zip(a["components"], a["units"], a["residual"], a["normalized"], strict=True):
            if component == c:
                contexts.add((u, a["normalization"]))
                rows.append(
                    dict(
                        time_s=a["time_s"],
                        station=a["station_id"] or "unstated",
                        measurement_id=a["measurement_id"],
                        decision=a["decision"],
                        residual=r,
                        normalized=z,
                    )
                )
    if len(contexts) != 1:
        raise ValueError("Select a populated component with one unit and normalization")
    unit, normalization = contexts.pop()
    fields = dict(
        time_s=dict(unit="s", role="coordinate", definition="Observation time from the source epoch"),
        station=dict(unit=None, role="category", definition="Reporting station"),
        measurement_id=dict(unit=None, role="identity", definition="Observation identifier in source"),
        decision=dict(unit=None, role="category", definition="Original OD decision"),
        residual=dict(unit=unit, role="measurement", definition=component),
        normalized=dict(unit="1", role="measurement", definition=normalization),
    )
    provenance = f"Retrospective {h['object_id']} {h['solution']} observation diagnostics from {h['source_sha256']}"
    if "delivery" in h:
        arrivals = {obs["audit"]["measurement_id"]: obs["available_s"] for obs in h["measurements"]}
        fields["available_s"] = dict(unit="s", role="coordinate", definition="Declared observation delivery time")
        for row in rows:
            row["available_s"] = arrivals[row["measurement_id"]]
        provenance += f" delivery snapshot {h['delivery']['snapshot_sha256']}"
    return sample_packet(
        fields,
        rows,
        provenance=provenance,
    )
