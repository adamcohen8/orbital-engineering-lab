"""Issue a bounded forecast from portable, as-of analyst inputs."""

from sim.estimation.forecast_tools import predict, propagate

from .investigation_contract import _exact, _validate


def issue(history, analysis):
    _exact(analysis, "models uncertainty forecast")
    model, noise, forecast = (analysis[k] for k in ("models", "uncertainty", "forecast"))
    _validate("forecast", forecast, {})
    cutoff = history["cutoff_s"]
    if (
        model["epoch_utc"] != history["epoch_utc"]
        or model["trajectory"]["object_id"] != history["object_id"]
        or model["issue_cutoff_s"] != cutoff
        or forecast["cutoff_s"] != cutoff
    ):
        raise ValueError("Forecast must match the object, epoch and cutoff of the as-of history")
    limit = cutoff + forecast["horizon_s"]
    if any(not cutoff < t <= limit for t in model["trajectory"]["times_s"]):
        raise ValueError("Retain only trajectory samples inside the forecast horizon")
    stations = {}
    for row in model["requests"]:
        if not cutoff < row["time_s"] <= limit or row["available_s"] > cutoff or row.get("partition") == "fit":
            raise ValueError("Require a forecast schedule known at issue within the declared horizon")
        if stations.setdefault(row["station_id"], row["station"]) != row["station"]:
            raise ValueError("Inconsistent station geometry")
    prediction = predict(model)
    uncertainty = propagate(prediction, noise)
    return dict(
        models=dict(request=model, result=prediction),
        uncertainty=dict(request=noise, result=uncertainty),
        forecast=forecast,
    )
