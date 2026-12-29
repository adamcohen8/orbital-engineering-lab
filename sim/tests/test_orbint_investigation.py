"""Portable analyst record controls, including interruptions and malicious input."""

import json
import shutil

import pytest

from sim.orbint import investigation as c
from sim.orbint.__main__ import main
from sim.orbint.investigation_contract import SCHEMA
from sim.tests.test_investigation_history import packet


def brief():
    return dict(
        schema=SCHEMA,
        question="Did the station clock change?",
        decision="Unresolved",
        scope="One reduced geometric pass",
        author="Analyst",
        budget="One replay",
        open_questions=["Timing bias"],
        next_test="Compare an independent clock.",
    )


def annotations():
    return dict(
        design=dict(
            hypotheses=["drift", "clock"],
            assumptions=["reduced"],
            bounds="one pass",
            split="chronological",
            stopping="one trial",
            rejection="no clock",
        ),
        experiments=[dict(id="check", state="interrupted", seed=24, cost="0.2 s", reason="no new pass")],
        visualizations=[dict(id="range", selection=["/rows/2"], reason="Check first range")],
        claims=[
            dict(
                id="early",
                level="observation",
                statement="Range available but clock uncertain",
                evidence=[dict(product="history", pointer="/rows/2/value")],
                counterevidence=[dict(product="history", pointer="/rows/5/value")],
                limitations="Shared station clock",
                disposition="unresolved",
                supersedes=[],
            )
        ],
        search=dict(mode="targeted", registry="drift", budget="two cases", reserve="next pass"),
        concepts=[dict(id="clock", mechanism="clock step", disposition="abandoned", reason="no new clock")],
        trials=[dict(id="bound", concept="clock", state="failed", seed=32, cost="1 s", reason="out of bounds")],
    )


def initial(tmp_path):
    p = packet(tmp_path)
    return dict(brief=brief(), annotations=annotations(), reconstruction=p, expected_sha256=p["sha256"])


def test_portable_reviewer_and_branches(tmp_path, monkeypatch):
    root = tmp_path / "record"
    req = initial(tmp_path)
    pin = c.save_investigation(root, **req)
    baseline = c.inspect_investigation(root)
    assert baseline["pin"] == pin
    assert [r["id"] for r in baseline["unfinished"]] == ["check", "bound"]
    assert "history#/rows/5/value" in baseline["assessment"]
    assert c.read_product(root, pin, "trials", run="bound")["matching"] == 1
    first = c.read_product(root, pin, "history", signal="RANGE", source="pass", offset=1, limit=2)
    assert first["matching"] == 13 and first["total"] == 39 and len(first["rows"]) == 2
    new = dict(brief(), author="Review")
    fork = c.save_investigation(root, new, parent=pin, branch="challenge")
    revised = packet(tmp_path, cutoff=901)
    late = c.save_investigation(root, brief(), parent=pin, reconstruction=revised, expected_sha256=revised["sha256"])
    assert set(c.compare_investigations(root, pin, late)["changes"]) == {
        "history",
        "sources",
        "visualizations",
        "experiments",
        "trials",
        "claims",
    }
    assert c.inspect_investigation(root)["inventory"]["claims"]["status"] == "stale"
    assert c.inspect_investigation(root, revision=0) == baseline
    assert not c.compare_investigations(root, pin, fork)["changes"]
    assert not (root / "challenge/000000/history.json").exists()
    with pytest.raises(ValueError, match="Stale"):
        c.save_investigation(root, new, parent=pin)
    with pytest.raises(ValueError, match="Duplicate"):
        c.save_investigation(root, brief(), parent=late)
    with pytest.raises(ValueError, match="No current"):
        c.replay_investigation(root, late)
    export = tmp_path / "moved"
    c.export_investigation(root, export, fork)
    assert not (export / "main/000001").exists()
    shutil.move(root, tmp_path / "hidden")
    monkeypatch.setattr(c, "_analysis", lambda *_: pytest.fail("unexpected execution"))
    assert c.inspect_investigation(export, branch="challenge", expected_sha256=fork["sha256"])["brief"] == new
    assert c.read_product(export, pin, "history", signal="RANGE", source="pass", offset=1, limit=2) == first


def test_trial_links_use_current_concepts_and_check_every_trial(tmp_path):
    root = tmp_path / "record"
    request = initial(tmp_path)
    products = request["annotations"]
    products["concepts"].append(dict(products["concepts"][0], id="drift"))
    first = products["trials"][0]
    trials = [first, dict(first, id="again"), dict(first, id="later", concept="drift")]
    products["trials"] = trials
    pin = c.save_investigation(root, **request)
    assert c.read_product(root, pin, "trials")["rows"] == trials

    # A later revision may reuse a trial ID but cannot rely on a removed concept.
    renamed = [products["concepts"][0], dict(products["concepts"][1], id="offset")]
    with pytest.raises(ValueError, match="Unknown concept"):
        c.save_investigation(root, brief(), parent=pin, annotations=dict(concepts=renamed, trials=trials))
    revised = [*trials[:-1], dict(trials[-1], concept="offset")]
    child = c.save_investigation(root, brief(), parent=pin, annotations=dict(concepts=renamed, trials=revised))
    assert c.read_product(root, child, "trials", run="later")["rows"] == [revised[-1]]
    assert c.read_product(root, pin, "trials", run="later")["rows"] == [trials[-1]]


def test_cli_and_ancestor_tamper(tmp_path, capsys):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(initial(tmp_path)))
    root = str(tmp_path / "root")
    main(["investigation-save", root, str(request)])
    pin = json.loads(capsys.readouterr().out)
    main(["investigation-read", root, "history", "--sha256", pin["sha256"], "--limit", "2"])
    assert len(json.loads(capsys.readouterr().out)["rows"]) == 2
    child = c.save_investigation(root, dict(brief(), decision="Need clock data"), parent=pin)
    with pytest.raises(ValueError, match="digest"):
        c.inspect_investigation(root, expected_sha256=pin["sha256"])
    record = tmp_path / "root/main/000000/receipt.json"
    record.write_bytes(record.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        c.inspect_investigation(root, expected_sha256=child["sha256"])


@pytest.mark.parametrize(
    "name,field",
    [
        ("history", "time_s"),
        ("history", "value"),
        ("sources", "source_digest"),
        ("experiments", "seed"),
        ("claims", "counterevidence"),
        ("visualizations", "selection"),
        ("investigation", "next_test"),
    ],
)
def test_tamper(tmp_path, name, field):
    root = tmp_path / "record"
    pin = c.save_investigation(root, **initial(tmp_path))
    path = root / "main/000000" / (name + ".json")
    original = path.read_text()
    assert field in original
    path.write_text(original.replace(field, "changed", 1))
    with pytest.raises(ValueError, match="digest"):
        c.inspect_investigation(root, expected_sha256=pin["sha256"])


def test_interrupt_every_stage(tmp_path, monkeypatch):
    args = initial(tmp_path)
    writes = []
    real = c.store._write

    def check(path, data):
        writes.append(path.name)
        real(path, data)

    monkeypatch.setattr(c.store, "_write", check)
    expected = c.save_investigation(tmp_path / "base", **args)
    for i, stage in enumerate(writes):
        root = tmp_path / str(i)

        def interrupt(path, data, stage=stage):
            real(path, data)
            if path.name == stage:
                raise InterruptedError()

        monkeypatch.setattr(c.store, "_write", interrupt)
        with pytest.raises(InterruptedError):
            c.save_investigation(root, **args)
        with pytest.raises(ValueError, match="No published"):
            c.inspect_investigation(root)
        monkeypatch.setattr(c.store, "_write", real)
        assert c.save_investigation(root, **args) == expected


@pytest.mark.parametrize(
    "fault", ["unknown", "cycle", "missing", "duplicate", "digest", "parent", "symlink", "foreign"]
)
def test_reject(tmp_path, fault):
    root = tmp_path / "record"
    req = initial(tmp_path)
    if fault == "unknown":
        req["annotations"]["evaluator"] = dict(answer="unseen")
    elif fault in ("cycle", "missing"):
        req["annotations"]["claims"][0]["evidence"] = [
            dict(product="claims" if fault == "cycle" else "history", pointer="/rows/999")
        ]
    elif fault == "duplicate":
        req["annotations"]["experiments"] *= 2
    elif fault == "digest":
        req["expected_sha256"] = "0" * 64
    elif fault == "parent":
        req["parent"] = dict(branch="../escape", revision=0, sha256="a" * 64)
    elif fault == "symlink":
        root.symlink_to(tmp_path, target_is_directory=True)
    elif fault == "foreign":
        (tmp_path / "outside").mkdir()
        root.mkdir()
        (root / "main").symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(ValueError):
        c.save_investigation(root, **req)


def test_actual_correction_forks_selection_and_retains_original(tmp_path):
    from sim.orbint.reconstruction import reconstruct
    from sim.tests.test_orbint_reconstruction import TDM, source, write

    root = tmp_path / "record"
    pin = c.save_investigation(root, **initial(tmp_path))
    old = c.read_product(root, pin, "history")
    changed = TDM.replace("1251.430312759146", "1252.430312759146")
    assert TDM != changed
    data = reconstruct(write(tmp_path, source(tmp_path, "pass", changed, available_s=901)), cutoff_s=901)
    fork = c.save_investigation(
        root, brief(), branch="correction", parent=pin, reconstruction=data, expected_sha256=data["sha256"]
    )
    updated = c.read_product(root, fork, "history")
    assert updated["rows"][2]["value"] == pytest.approx(old["rows"][2]["value"] + 1)
    assert c.read_product(root, pin, "history") == old and c.inspect_investigation(root)["pin"] == pin
    with pytest.raises(ValueError, match="earlier cutoff"):
        args = initial(tmp_path)
        c.save_investigation(
            root, brief(), parent=fork, reconstruction=args["reconstruction"], expected_sha256=args["expected_sha256"]
        )


def test_reject_numeric_evidence_and_parent_mutation(tmp_path):
    root = tmp_path / "record"
    pin = c.save_investigation(root, **initial(tmp_path))
    child = c.save_investigation(root, dict(brief(), author="Other"), parent=pin)
    file = root / "main/000000/history.json"
    original = file.read_bytes()
    for key in ("value", "time_s"):
        obj = json.loads(original)
        obj["rows"][5][key] *= -1
        file.write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="digest"):
            c.inspect_investigation(root, expected_sha256=child["sha256"])
    file.write_bytes(original)
    receipt = root / "main/000001/receipt.json"
    obj = json.loads(receipt.read_bytes())
    obj["parent"]["sha256"] = "0" * 64
    receipt.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="parent digest"):
        c.inspect_investigation(root)
