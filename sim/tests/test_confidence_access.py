"""No-execution contracts for local planning, assessment and portable replay."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sim.analysis import confidence_access as api
from sim.analysis.confidence import assess, make_plan
from sim.analysis.confidence_boundary import explore
from sim.analysis.confidence_markdown import render
from sim.study import main
from sim.tests.test_confidence import observation, plan_for
from sim.tests.test_confidence_boundary import _axis, _plan, _sample
from sim.utils.io import SafeReadError


def _write(path, value):
    path.write_text(json.dumps(value))


def _source(tmp_path, *, n=4, missing=False, iid=True, with_review=False):
    root = tmp_path / "source"
    root.mkdir()
    plan = plan_for(n, iid=iid)
    _write(root / "plan.json", plan)
    artifacts = {}
    if with_review:
        db = root / "review/run.sqlite"
        db.parent.mkdir()
        db.write_bytes(b"retained store")
        artifacts["review/run.sqlite"] = hashlib.sha256(db.read_bytes()).hexdigest()
    cases = [
        observation(plan, i, peak_temp_k=331 + i, mass_kg=205, artifact_sha256=artifacts)
        for i in range(n - int(missing))
    ]
    _write(root / "assessment.json", assess(plan, cases))
    return root


def _cli(capsys, *args):
    assert main(list(map(str, args))) == 0
    return json.loads(capsys.readouterr().out)


def test_planning_missing_inputs_and_attainability(capsys, tmp_path):
    draft = dict(schema_version=api.DRAFT, question="What remains?")
    p = tmp_path / "draft.json"
    _write(p, draft)
    result = api.preview(draft)
    assert result["status"] == "incomplete" and "requirements" in result["missing_choices"]
    assert _cli(capsys, "check-execution", "--confidence", p) == result
    plan = plan_for(4)
    for k in ("question", "requirements", "trials", "source", "sampling", "confidence", "target"):
        draft[k] = plan[k]
    _write(p, draft)
    result = _cli(capsys, "validate-plan", "--confidence", p)
    assert result == api.preview(plan)
    assert result["minimum_all_success_trials"] == 299 and result["run_count"] == 4
    assert result["solver_calls"] == 0 and not result["statistical_eligibility"]
    assert api.preview(plan_for(299))["statistical_eligibility"]
    assert "estimated_storage_bytes" in result["missing_choices"]


def test_python_cli_offline_parity(tmp_path, capsys, monkeypatch):
    import socket

    from sim import SimulationWorkspace

    def denied(*args, **kwargs):
        pytest.fail("unplanned execution or network access")

    for name in ("run", "run_payload"):
        monkeypatch.setattr(SimulationWorkspace, name, denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    root = _source(tmp_path, missing=True)
    bundle = tmp_path / "bundle"
    assert _cli(capsys, "validate-plan", "--confidence", root / "plan.json")["solver_calls"] == 0
    result = _cli(capsys, "assess", root, "--output-dir", bundle)
    assert result == api.inspect(bundle) == _cli(capsys, "inspect", "--confidence", bundle)
    assert _cli(capsys, "replay", "--confidence", bundle, "--expected-sha256", result["report_sha256"]) == result
    assert result["conclusion"] == "inconclusive" and result["joint"]["unresolved"] == 1
    assert result["statistics"]["lower_bound"] is None
    assert result["next_steps"][0]["gap"] == "unresolved_evidence"
    assert any(s["gap"] == "insufficient_budget" for s in result["next_steps"])
    assert _cli(capsys, "margins", "--confidence", bundle) == api.margins(result)
    assert main(["margins", "--confidence", str(bundle), "--format", "markdown"]) == 0
    assert capsys.readouterr().out == render(result)
    with pytest.raises(ValueError, match="identity"):
        api.inspect(bundle, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="new output"):
        api.build(root, bundle)


def test_relocation_unordered_rows_and_limiting_witness(tmp_path):
    root = _source(tmp_path, n=7, with_review=True)
    a = api.build(root, tmp_path / "first")
    packet = json.loads((root / "assessment.json").read_text())
    for k in ("cases", "findings"):
        packet[k].reverse()
    _write(root / "assessment.json", packet)
    b = api.build(root, tmp_path / "second")
    assert a == b
    relocated = tmp_path / "relocated"
    shutil.move(tmp_path / "second", relocated)
    shutil.rmtree(root)
    assert api.inspect(relocated) == a
    assert a["counterexample"]["label"] == "6"
    assert a["counterexample"]["units"] == "K" and a["counterexample"]["margin"] == -2
    assert a["requirements"][0]["distribution"] == dict(minimum=331, median=334, maximum=337)


@pytest.mark.parametrize("change", ["metric", "dropped", "identity", "file", "missing", "report", "summary", "symlink"])
def test_tamper_and_missing_evidence(tmp_path, change):
    root = _source(tmp_path, with_review=True)
    bundle = tmp_path / "bundle"
    api.build(root, bundle)
    db = bundle / "artifacts/review/run.sqlite"
    path = bundle / "ledger.json"
    packet = json.loads(path.read_text())
    if change == "metric":
        packet["cases"][0]["evidence"]["mass_kg"] = 1
    elif change == "dropped":
        packet["cases"].pop()
    elif change == "identity":
        packet["cases"][0]["iteration"] = 1
    elif change == "file":
        db.write_bytes(b"another store")
    elif change == "missing":
        db.unlink()
    elif change == "report":
        (bundle / "assessment.md").write_text("changed")
    elif change == "summary":
        _write(bundle / "assessment.json", dict(api.inspect(bundle), conclusion="demonstrated"))
    else:
        db.unlink()
        db.symlink_to(root / "review/run.sqlite")
    _write(path, packet)
    with pytest.raises((ValueError, SafeReadError, OSError)):
        api.inspect(bundle)


def test_rethreshold_is_exploratory_and_incompatible(tmp_path, capsys):
    source = _source(tmp_path, n=7)
    first, second = tmp_path / "first", tmp_path / "second"
    original = api.build(source, first)
    revised = api.build(source, second, limits={"heat": 340})
    assert revised["conclusion"] == "exploratory" and revised["joint"]["passed"] == 7
    assert revised["ledger_sha256"] == original["ledger_sha256"]
    assert revised["report_sha256"] != original["report_sha256"]
    assert "lower_bound" not in revised["statistics"]
    comparison = _cli(capsys, "compare", "--confidence", first, second)
    assert comparison == api.compare(first, second)
    assert not comparison["comparable"] and "different_requirements_or_units" in comparison["incompatibilities"]
    assert api.inspect(first) == original
    with pytest.raises(ValueError):
        api.build(source, tmp_path / "invalid", limits={"mass_kg": 150})


def test_boundary_budget_interactions_and_recommendations(tmp_path):
    plan = _plan(
        _axis("emissivity"),
        _axis("load"),
        source=dict(inputs=[dict(parameter_path="emissivity", source="illustrative")]),
        max_calls=4,
    )
    preview = api.preview(plan)
    assert preview["expected_storage_bytes"] == 4 * plan["case_bytes"] and preview["run_count_is_cap"]
    packet = explore(plan, lambda p: _sample(-1 + 3 * p["emissivity"] + 2 * p["emissivity"] * p["load"]))
    _write(tmp_path / "plan.json", plan)
    _write(tmp_path / "boundary.json", packet)
    report = api.build(tmp_path, tmp_path / "bundle")
    assert report["conclusion"] == "exploratory"
    assert report["sensitivity"]["interactions"][0]["difference_of_differences"] == 2
    assert "No causal" in report["sensitivity"]["interpretation"]
    assert {"input_support", "wide_bracket"} <= {x["gap"] for x in report["next_steps"]}
    assert api.inspect(tmp_path / "bundle") == report
    packet["cases"].reverse()
    _write(tmp_path / "boundary.json", packet)
    assert api.build(tmp_path, tmp_path / "other") == report


def test_positive_and_different_assumptions(tmp_path):
    root = _source(tmp_path, n=299)

    def write(plan):
        _write(root / "plan.json", plan)
        _write(
            root / "assessment.json",
            assess(plan, [observation(plan, i, peak_temp_k=300, mass_kg=221) for i in range(299)]),
        )

    p = plan_for(299)
    write(p)
    a = api.build(root, tmp_path / "a")
    assert a["conclusion"] == "demonstrated" and a["limitations"] and a["next_steps"]
    write(
        make_plan(
            **{k: v for k, v in p.items() if k not in ("source", "schema_version", "plan_sha256")},
            source={"study": "another model"},
        )
    )
    api.build(root, tmp_path / "b")
    assert "different_source_sha256" in api.compare(tmp_path / "a", tmp_path / "b")["incompatibilities"]


def test_local_assessment_without_activation(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OEL_OWNER_MODE", "0")
    monkeypatch.setenv("OEL_LICENSE_FILE", str(tmp_path / "missing"))
    assert api.preview(plan_for(1))["solver_calls"] == 0
    source = _source(tmp_path)
    report = api.build(source, tmp_path / "portable")
    assert api.inspect(tmp_path / "portable", expected_sha256=report["report_sha256"]) == report
    for command in ("assess", "inspect", "replay", "margins", "compare", "validate-plan", "check-execution"):
        args = (
            [command, "--confidence", "absent"]
            if command != "assess"
            else [command, "absent", "--output-dir", str(tmp_path / "out")]
        )
        if command == "compare":
            args.append("absent")
        assert main(args) == 2
        assert json.loads(capsys.readouterr().out)["status"] == "error"
    assert not (tmp_path / "out").exists()


def test_real_launcher_with_empty_local_state(tmp_path):
    root = _source(tmp_path)
    bundle = tmp_path / "bundle"
    expected = api.build(root, bundle)
    env = dict(
        os.environ,
        OEL_DATA_HOME=str(tmp_path / "data"),
        OEL_CONFIG_HOME=str(tmp_path / "config"),
        PYTHONPATH=str(Path.cwd()) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )
    result = subprocess.run(
        [sys.executable, "-m", "sim.installation.cli", "study", "inspect", "--confidence", str(bundle)],
        capture_output=True,
        env=env,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == expected


def test_linked_reference_bytes_and_nested_derived_assessment(tmp_path):
    from sim.analysis.confidence import record_case
    from sim.tests.test_confidence_applicability import CONFIG, REQS, TRIALS, _inputs

    spec, histories = _inputs()
    ref = tmp_path / "reference.json"
    ref.write_text('{"residual":1}')
    digest = hashlib.sha256(ref.read_bytes()).hexdigest()
    spec["references"]["bench"].update(source=ref.name, source_sha256=digest)
    plan = make_plan(
        question="Supported?", requirements=REQS, trials=TRIALS, source={"scope": "test"}, applicability=spec
    )
    evidence = dict(model_histories=histories, peak_temp_k=500, fuel_kg=4)
    cases = [record_case(plan, i, config_hash=CONFIG, evidence=evidence) for i in range(2)]
    _write(tmp_path / "plan.json", plan)
    _write(tmp_path / "assessment.json", assess(plan, cases))
    bundle = tmp_path / "bundle"
    api.build(tmp_path, bundle, reference_root=tmp_path)
    derived = api.build(bundle, tmp_path / "other", limits={"peak_temp_k": 490})
    assert derived["joint"]["failed"] == 2 and derived["conclusion"] == "exploratory"
    assert api.inspect(tmp_path / "other") == derived
    (bundle / "artifacts/references" / digest).write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        api.inspect(bundle)
    ref.write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        api.build(tmp_path, tmp_path / "failed", reference_root=tmp_path)
    assert not (tmp_path / "failed").exists()


def test_no_inference_from_unversioned_summary(tmp_path):
    with pytest.raises(ValueError, match="explicit draft"):
        api.preview({"iterations": 299, "seed": 123})
    source = _source(tmp_path, iid=False)
    result = api.build(source, tmp_path / "out")
    assert result["conclusion"] == "descriptive" and "lower_bound" not in result["statistics"]
    assert all(row["role"] == "retained" for row in result["cases"])


def test_violated_check_is_distinct_from_missing_pair(tmp_path):
    from sim.tests.test_confidence_requirements import PAIRS, _cases, _checked

    plan = _checked([PAIRS], paired=True, n=4)
    _write(tmp_path / "plan.json", plan)
    for count, expected in ((4, "checks_failed"), (3, "inconclusive")):
        _write(tmp_path / "assessment.json", assess(plan, _cases(plan)[:count]))
        report = api.build(tmp_path, tmp_path / expected)
        assert report["conclusion"] == expected
        assert ("missing_pair" in {x["gap"] for x in report["next_steps"]}) == (count == 3)
