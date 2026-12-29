"""End-to-end trend and reference controls using the catalog fixture generator."""

import pytest

from sim.orbint.catalog_forecasts import calibrate_freshness, catalog_forecasts, forecast_series
from sim.orbint.catalog_history import catalog_history
from sim.orbint.catalog_trends import catalog_selection, score_catalog_phases
from sim.tests.test_catalog_history import DAY, STEP, delivery, gp, manifest, pin, trends

LEVELS = [0] * 8 + [10] * 5 + [4] * 6 + [6] * 6


def profile(root, levels=LEVELS, *, obj="fixture", cutoff=None, switch=None, times=None, lag=60):
    rows = []
    for i, level in enumerate(levels):
        t = i if times is None else times[i]
        record = gp(t, MEAN_MOTION=15.25 + 0.001 * level)
        rows.append(
            delivery(
                root, str(i), record, t * STEP + lag, group=obj, instrument="a" if switch is None or i < switch else "b"
            )
        )
    return catalog_history([manifest(root, *rows, obj=obj)], cutoff_s=cutoff if cutoff is not None else 20 * DAY)


def test_ch10_ranks_and_scales(tmp_path):
    h = profile(tmp_path)
    t = trends(h)
    data = t["data"]
    assert len(data["rows"]) == len(LEVELS) - 1
    assert [r["end_s"] / STEP for r in sorted(data["rows"], key=lambda r: r["global_rank"])[:3]] == [8, 13, 19]
    assert data["rows"][7]["change_m"] < 0 and len(data["rows"][7]["baselines"]) == 2
    assert data["counts"]["supported"] == 3
    assert data["rows"][0]["local_score"] is None
    assert catalog_selection(t, limit=1, order="local", **pin(t))["data"]["counts"]["omitted"] == 23


def test_ch11_budget_order_and_gap(tmp_path):
    h = profile(tmp_path, times=[*range(12), *range(15, 28)])
    tables = [trends(h, gap_s=n * 3600) for n in (12, 24, 36)]
    assert [v["data"]["counts"]["eligible"] for v in tables] == [23, 24, 24]
    t = tables[1]
    for order in ("global", "chronological", "local"):
        for mode in ("targeted", "brute_force"):
            view = catalog_selection(t, order=order, limit=3, mode=mode, **pin(t))["data"]
            assert view["counts"] == dict(total=24, displayed=3, omitted=21)
            assert all(r in t["data"]["rows"] for r in view["rows"])
    day = catalog_selection(t, start_s=8 * STEP, end_s=8 * STEP, **pin(t))["data"]
    assert len(day["rows"]) == 1


@pytest.mark.parametrize("order", ["global", "local", "chronological"])
@pytest.mark.parametrize("width", [0.0, float(STEP), STEP + 0.5, 3 * STEP])
def test_catalog_cluster_matches_ranked_scan(tmp_path, order, width):
    t = trends(profile(tmp_path), cluster_s=width)
    pool = [r for r in t["data"]["rows"] if order != "local" or r["local_score"] is not None]
    if order != "chronological":
        pool.sort(key=lambda r: r[order + "_rank"])
    shown = []
    omitted = []
    for row in pool:
        if len(shown) >= 13:
            omitted.append(dict(id=row["id"], reason="limit"))
        elif order != "chronological" and any(abs(r["end_s"] - row["end_s"]) < width for r in shown):
            omitted.append(dict(id=row["id"], reason="cluster"))
        else:
            shown.append(row)
    view = catalog_selection(t, order=order, limit=13, **pin(t))["data"]
    assert view["rows"] == shown
    assert [r for r in view["omitted"] if r["reason"] != "insufficient_baseline"] == omitted


def test_ch12_sparse_and_isolated(tmp_path):
    h = profile(tmp_path, [0] * 8 + [15] + [0] * 6)
    t = trends(h, context=[dict(id=h["data"]["epochs"][8]["id"], label="storm", available_s=10 * STEP)])
    assert not t["data"]["events"]
    peak = t["data"]["rows"][7]
    assert peak["phase"] == "transient" and peak["contrary_ids"] and peak["context"]["label"] == "storm"
    assert not trends(h, floor_m=0)["data"]["counts"]["local"]
    assert score_catalog_phases(t, [], **pin(t))["data"]["phases"]["metrics"]["false_positives"] == 0


def test_ch13_one_to_one(tmp_path):
    t = trends(profile(tmp_path))
    windows = [dict(start_s=(i - 0.5) * STEP, end_s=(i - 0.1) * STEP) for i in (8, 13, 19)]
    result = score_catalog_phases(t, windows, **pin(t))["data"]
    assert [e["phase"] for e in t["data"]["events"]] == ["onset", "partial_recovery", "renewed_change"]
    assert result["phases"]["metrics"]["true_positives"] == 3
    assert result["phases"]["metrics"]["first_alert_error_s"] == [2.5 * STEP + 60] * 3
    assert result["reviews"]["global"]["score"]["metrics"]["true_positives"] == 3
    assert result["reviews"]["chronological"]["score"]["metrics"]["observable_misses"] == 3


def test_ch14_open_until_followup(tmp_path):
    first = trends(profile(tmp_path, cutoff=20 * STEP + 60), followup_s=3 * STEP)
    assert first["data"]["rows"][18]["phase"] == "open"
    second = trends(profile(tmp_path), followup_s=3 * STEP)
    assert second["data"]["rows"][18]["phase"] == "renewed_change"
    assert first == trends(profile(tmp_path, cutoff=20 * STEP + 60), followup_s=3 * STEP)


def test_ch15_drift_outage_switch(tmp_path):
    h = profile(tmp_path, list(range(20)), switch=8, times=[*range(13), *range(20, 27)])
    t = trends(h)
    assert not t["data"]["events"]
    assert [r["exclusion"] for r in t["data"]["rows"] if r["exclusion"]] == ["source_switch", "gap"]
    assert t["data"]["unknown_s"] == 9 * STEP
    w = [dict(start_s=15 * STEP, end_s=16 * STEP)]
    assert score_catalog_phases(t, w, **pin(t))["data"]["phases"]["metrics"]["unobservable_truth"] == 1


def trial(root, name, **options):
    lag = options.pop("lag", 60)
    h = profile(root, [0] * 16, obj=name, lag=lag)
    refs = [
        dict(
            id=str(t),
            time_s=t * STEP,
            available_s=t * STEP + 20,
            group="external-" + name,
            position_teme_km=[7000.0, 100.0 + t, 0.0],
        )
        for t in range(5, 14)
    ]
    forecast = catalog_forecasts(
        h, **pin(h), references=options.pop("references", refs), independent=options.pop("independent", True), **options
    )
    return dict(
        history_id=name,
        forecasts=forecast,
        **pin(forecast),
        pair_id=forecast["data"]["pairs"][0]["id"],
        quiet=True,
        activity="low",
        quality="A",
        regime="LEO",
        cadence_s=STEP,
    )


def test_ch16_paired_clock_and_loss(tmp_path):
    sample = trial(tmp_path, "first")
    f = sample["forecasts"]
    pair = f["data"]["pairs"][0]
    assert pair["strict"]["n"] == 9 and pair["lag_s"] == [60, 60]
    assert all(r["older_age_s"] - r["newer_age_s"] == STEP for r in pair["losses"])
    assert forecast_series(f, **pin(f))["data"]["rows"][0]["value"] == pair["strict"]["newer_km"]
    from sim.orbint.catalog_forecasts import _loss

    assert _loss([dict(older_km=x, newer_km=x) for x in (1, 2, 3)], 3)["gain_km"] == 0
    swapped = [dict(older_km=r["newer_km"], newer_km=r["older_km"]) for r in pair["losses"]]
    assert _loss(swapped, 3)["gain_km"] == -pair["strict"]["gain_km"]


def test_ch17_background_and_transfer(tmp_path):
    case = trial(tmp_path, "case")
    controls = [trial(tmp_path, k, lag=70) for k in ("a", "b", "c")]
    data = calibrate_freshness(case, controls, tolerance_s=12)["data"]
    assert data["status"] == "descriptive" and data["primary"]["excess_km"] == 0
    assert data["tighter"]["excess_km"] is None and data["primary"]["matched"] == 3
    controls[0]["quality"] = "C"
    assert calibrate_freshness(case, controls, tolerance_s=12)["data"]["status"] == "withheld"


def test_ch18_related_and_late(tmp_path):
    case = trial(tmp_path, "case")
    controls = [trial(tmp_path, k) for k in ("a", "b", "c")]
    for bad in [
        controls[0],
        trial(tmp_path, "related", references=None, independent=False),
        trial(tmp_path, "late", lag=12 * STEP),
        trial(tmp_path, "empty", references=[]),
        dict(case, cadence_s=10),
        dict(case, regime="GEO"),
    ]:
        r = calibrate_freshness(bad, controls, tolerance_s=1)["data"]
        assert r["status"] == "withheld" and r["primary"]["excess_km"] is None
    late = trial(tmp_path, "late", lag=12 * STEP)["forecasts"]["data"]["pairs"][0]
    assert late["strict"]["n"] == 0 and late["retrospective"]["n"] == 9
    with pytest.raises(ValueError):
        trial(tmp_path, "related", references=None, independent=True)
