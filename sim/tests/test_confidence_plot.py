from __future__ import annotations

import hashlib
import json

import pytest

from examples.engineering_confidence.figures import (
    _semantic_sha,
    render_investigation_outputs,
    render_mission_audit_outputs,
)
from sim.plotting.confidence import PLOT_KINDS, render_confidence_plot


def _data(kind):
    if kind == "feasibility_map":
        return {
            "source_sha256": "source",
            "rows": [{"x": 1, "y": 2, "status": "passed"}, {"x": 2, "y": 1, "status": "failed"}],
        }
    if kind == "requirement_margins":
        return {
            "rows": [
                {"case": "a", "requirement": "charge", "margin": 2, "units": "%"},
                {"case": "b", "requirement": "charge", "margin": -1, "units": "%"},
            ]
        }
    if kind == "failure_overlap":
        return {"rows": [{"failures": ["charge"]}, {"failures": ["charge", "thermal"]}, {"failures": []}]}
    if kind == "reliability_bound":
        return {"source_sha256": "source", "successes": 237, "trials": 299, "lower_bound": 0.75, "target": 0.99}
    if kind == "numerical_convergence":
        return {"rows": [{"label": "base", "step": 1, "value": 2.5}, {"label": "half", "step": 0.5, "value": 2.4}]}
    if kind == "pareto_frontier":
        return {
            "rows": [
                {"x": 1, "y": 3, "feasible": True},
                {"x": 2, "y": 2, "feasible": True},
                {"x": 3, "y": 1, "feasible": False},
            ]
        }
    return {
        "rows": [
            {"phase": "launch", "start_s": 0, "end_s": 10, "status": "completed"},
            {"phase": "recovery", "start_s": 10, "end_s": 20, "status": "failed"},
        ]
    }


@pytest.mark.parametrize("kind", PLOT_KINDS)
def test_confidence_plot_recipes_are_deterministic_and_bound_source(kind, tmp_path):
    first = render_confidence_plot(kind, _data(kind), tmp_path / f"{kind}.png", requirement="charge")
    second = render_confidence_plot(kind, _data(kind), tmp_path / f"{kind}-again.png", requirement="charge")
    assert first["schema_version"] == "oel.confidence.plot.v1"
    assert first["quality"]["automated_status"] == "passed"
    assert first["data_sha256"] == second["data_sha256"]
    assert (tmp_path / f"{kind}.png").stat().st_size > 1000
    sidecar = json.loads((tmp_path / f"{kind}.png.json").read_text())
    assert sidecar["data_sha256"] == first["data_sha256"]


def test_margin_plot_rejects_missing_requirement(tmp_path):
    with pytest.raises(ValueError, match="No rows match"):
        render_confidence_plot(
            "requirement_margins", _data("requirement_margins"), tmp_path / "out.png", requirement="thermal"
        )


def test_plot_rejects_nonfinite_data(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        render_confidence_plot(
            "feasibility_map", {"rows": [{"x": float("nan"), "y": 1, "status": "passed"}]}, tmp_path / "out.png"
        )


def test_plot_rejects_unknown_kind(tmp_path):
    with pytest.raises(ValueError, match="Unknown confidence plot"):
        render_confidence_plot("unknown", {"rows": []}, tmp_path / "out.png")


def test_failure_overlap_counts_every_planned_assessment_finding(tmp_path, monkeypatch):
    import sim.plotting.confidence as plots
    from sim.analysis.confidence import assess, make_plan, record_case

    plan = make_plan(
        question="Is mass below the limit?", source={"study": "mass"},
        requirements=[dict(id="mass", metric="mass_kg", operator="less_than", units="kg", limit=250)],
        trials=[dict(iteration=i, config_hash=f"{i:064x}", seed=None, sampled_parameters={}) for i in range(4)],
    )
    packet = assess(plan, [
        record_case(plan, 0, config_hash=f"{0:064x}", evidence={"mass_kg": 240}),
        record_case(plan, 1, config_hash=f"{1:064x}", evidence={"mass_kg": 250}),
        record_case(plan, 2, config_hash=f"{2:064x}", error="no result"),
    ])
    bars = {}

    def capture(fig, *args, **kwargs):
        ax = fig.axes[0]
        bars.update((tick.get_text(), bar.get_height()) for tick, bar in zip(ax.get_xticklabels(), ax.patches))

    monkeypatch.setattr(plots, "save_oel_figure", capture)
    result = render_confidence_plot("failure_overlap", packet, tmp_path / "overlap.png")
    assert bars == {"pass": 1, "mass": 1, "unresolved": 2}
    assert result["rows"] == 4
    assert result["recorded_data"] == packet["findings"]
    assert result["source_assessment_sha256"] == packet["assessment_sha256"]


def test_confidence_plot_sidecars_bind_the_plotted_evidence(tmp_path, monkeypatch):
    import sim.plotting.confidence as plots

    labels = []

    def capture(fig, *args, **kwargs):
        labels.extend(tick.get_text() for tick in fig.axes[0].get_xticklabels())

    monkeypatch.setattr(plots, "save_oel_figure", capture)
    data = {
        "cases": [{"iteration": 0}, {"iteration": 1}],
        "counts": {"planned": 3, "completed": 2, "eligible": 2, "passed": 1},
        "observed_fraction": None,
        "plan": {"target": 0.99},
        "numerics": {"cases": [{"levels": [{"label": "base", "value": 2.5}]}]},
    }
    result = render_confidence_plot("reliability_bound", data, tmp_path / "bound.png")
    assert labels == ["Confirmed passes / planned", "Target"]
    assert result["recorded_data"]["counts"] == data["counts"]
    convergence = render_confidence_plot("numerical_convergence", data, tmp_path / "levels.png")
    assert convergence["recorded_data"] == data["numerics"]["cases"]
    assert convergence["rows"] == 1


def test_retained_report_digest_is_checked_before_render(tmp_path):
    report = {
        "report_sha256": "",
        "cases": [{"label": "case-a", "results": [{"requirement_id": "battery", "status": "failed"}]}],
    }
    payload = dict(report)
    payload.pop("report_sha256")
    report["report_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    manifest = render_confidence_plot("failure_overlap", report, tmp_path / "report.png")
    assert manifest["source_sha256"] == ""
    report["cases"][0]["label"] = "changed"
    with pytest.raises(ValueError, match="digest"):
        render_confidence_plot("failure_overlap", report, tmp_path / "tampered.png")


def test_investigation_outputs_bind_cross_file_identities(tmp_path):
    root = tmp_path / "investigation"
    root.mkdir()
    discovery = {
        "screen_sha256": "screen",
        "population": [
            {
                "id": "battery-12000",
                "status": "failed",
                "evidence": {"capacity_wh": 12000, "battery": {"minimum_soc": 0.18}},
                "results": [
                    {"requirement_id": "battery", "margin": -0.02, "margin_units": "fraction", "status": "violated"}
                ],
            },
            {
                "id": "battery-13000",
                "status": "passed",
                "evidence": {"capacity_wh": 13000, "battery": {"minimum_soc": 0.22}},
                "results": [
                    {"requirement_id": "battery", "margin": 0.02, "margin_units": "fraction", "status": "passed"}
                ],
            },
        ],
    }
    discovery["screen_sha256"] = _semantic_sha(
        {key: value for key, value in discovery.items() if key != "screen_sha256"}
    )
    selection = {"screen_sha256": discovery["screen_sha256"]}
    selection["selection_sha256"] = _semantic_sha(selection)
    audit = {"results": {}}
    audit["audit_sha256"] = _semantic_sha(audit)
    result = {"selection": "selection", "thermal_audit": "audit"}
    result["selection"] = selection["selection_sha256"]
    result["thermal_audit"] = audit["audit_sha256"]
    records = {
        name: value
        for name, value in (
            ("discovery.json", discovery),
            ("selection.json", selection),
            ("audit.json", audit),
            ("result.json", result),
        )
    }
    for name, value in records.items():
        (root / name).write_text(json.dumps(value))
    manifests = render_investigation_outputs(root, tmp_path / "figures")
    assert {item["kind"] for item in manifests} == {
        "feasibility_map",
        "requirement_margins",
        "failure_overlap",
        "pareto_frontier",
    }
    for filename, match in (
        ("discovery.json", "discovery digest"),
        ("selection.json", "selection digest"),
        ("audit.json", "audit digest"),
    ):
        tampered_root = tmp_path / f"tampered-{filename[:-5]}"
        tampered_root.mkdir()
        for name, value in records.items():
            payload = json.loads(json.dumps(value))
            if filename == "discovery.json" and name == filename:
                payload["population"][0]["evidence"]["battery"]["minimum_soc"] = 0.25
            elif filename == "selection.json" and name == filename:
                payload["screen_sha256"] = "tampered"
            elif filename == "audit.json" and name == filename:
                payload["results"]["tampered"] = {}
            (tampered_root / name).write_text(json.dumps(payload))
        with pytest.raises(ValueError, match=match):
            render_investigation_outputs(tampered_root, tmp_path / f"{filename[:-5]}-figures")


def test_mission_audit_outputs_require_plan_identity(tmp_path, monkeypatch):
    import hashlib

    root = tmp_path / "mission"
    root.mkdir()
    plan = {"question": "boundary", "steps": [[2.0, 5.0]], "witnesses": [1.0]}
    plan_hash = hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    rows = []
    for index in range(8):
        rows.append(
            {
                "scale": 1.0 if index < 4 else 1.1,
                "launch_step_s": 2.0,
                "recovery_step_s": 5.0,
                "status": "passed" if index < 4 else "failed",
                "separation_s": 470.0 + index,
                "margins": {
                    "results": [{"requirement_id": "range_km", "margin": 1.0, "margin_units": "km", "status": "passed"}]
                },
            }
        )
    (root / "plan.json").write_text(json.dumps(plan))
    resolution = {"plan_sha256": plan_hash, "rows": rows, "status": "reopened"}
    resolution["resolution_sha256"] = _semantic_sha(resolution)
    (root / "resolution.json").write_text(json.dumps(resolution))
    from examples.engineering_confidence import figures

    render = figures.render_confidence_plot
    axes = []

    def capture(kind, records, *args, **kwargs):
        if kind == "numerical_convergence":
            axes.append(records["rows"][0]["axis_label"])
        return render(kind, records, *args, **kwargs)

    monkeypatch.setattr(figures, "render_confidence_plot", capture)
    manifests = render_mission_audit_outputs(root, tmp_path / "figures")
    assert len(axes) == 1 and "recovery substep limit (s)" in axes[0]
    assert len(manifests) == 5
    resolution["rows"][0]["separation_s"] = 999.0
    (root / "resolution.json").write_text(json.dumps(resolution))
    with pytest.raises(ValueError, match="mission resolution digest"):
        render_mission_audit_outputs(root, tmp_path / "tampered-figures")


def test_margin_rows_cannot_mix_units(tmp_path):
    rows = _data("requirement_margins")
    rows["rows"][1]["units"] = "K"
    with pytest.raises(ValueError, match="single unit"):
        render_confidence_plot("requirement_margins", rows, tmp_path / "mixed.png")


def test_close_reliability_bound_has_printed_values_and_separate_categories(tmp_path, monkeypatch):
    import sim.plotting.confidence as plots

    def capture(fig, *args, **kwargs):
        ax = fig.axes[0]
        assert [tick.get_text() for tick in ax.get_xticklabels()] == ["Observed", "One-sided lower bound", "Target"]
        assert [t.get_text() for t in ax.texts] == ["100.0000%", "99.0031%", "99.0000%"]

    monkeypatch.setattr(plots, "save_oel_figure", capture)
    data = dict(trials=299, successes=299, lower_bound=0.05 ** (1 / 299), target=0.99)
    render_confidence_plot("reliability_bound", data, tmp_path / "near.png")
