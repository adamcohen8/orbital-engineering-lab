"""Open review exercises. Check source binding, review gates and falsification separately."""

import json

import pytest

from sim.review.visual_inquiry import investigate
from sim.review.visual_rendering import verify_bundle
from sim.review.visual_science import sample_packet
from sim.review.visualization import main


def samples(prefix="A", changes=(2, 3, 4), unit="K"):
    fields = {
        k: dict(role=role, unit=u, definition=k)
        for k, role, u in (
            ("pair", "identity", None),
            ("arm", "category", None),
            ("time_s", "coordinate", "s"),
            ("reading", "measurement", unit),
        )
    }
    rows = []
    for i, delta in enumerate(changes):
        for name, value in (("old", 280 + i), ("new", None if delta is None else 280 + i + delta)):
            rows.append(dict(pair=prefix + str(i), arm=name, time_s=i, reading=value))
    return sample_packet(fields, rows, provenance="Development measurements " + prefix)


def spec(packet):
    return dict(
        schema="oel.visualization.v1",
        outputs=["png"],
        layout=dict(columns=1),
        sources=dict(arc=dict(sha256=packet["sha256"], table="samples")),
        panels=[
            dict(
                id="fit",
                type="cartesian",
                layers=[dict(source="arc", mark="point", x="time_s", y="reading", group="arm")],
            )
        ],
    )


BEGIN = dict(action="begin", question="Is the new arm higher?", discriminate="Compare within pairs", revisions=2)
REF = dict(panel="fit", layer=0, position=1)
REVIEW = dict(
    action="review",
    decision="accept",
    marks=[REF],
    observation="Compare like pairs",
    inspections={"figure.png": {"pixels": "Two series visible"}},
)
PROPOSE = dict(
    action="propose",
    hypothesis="Higher on every pair",
    alternative="Sample mix",
    experiment="Fresh matched measurements",
    limitations="Small panel",
    test=dict(
        source="arc",
        pair="pair",
        arm="arm",
        control="old",
        treatment="new",
        outcome="reading",
        unit="K",
        direction="higher",
        margin=1,
        min_pairs=3,
    ),
)
CHALLENGE = dict(action="challenge", independence="Separately prepared new batch")


class Inquiry:
    def __init__(self, folder, source=None):
        self.path = folder
        self.src = dict(arc=samples() if source is None else source)
        self.head = None

    def run(self, req, packets=None, **kw):
        value = investigate(self.path, req, self.src if packets is None else packets, expected_head=self.head, **kw)
        self.head = value["head"]
        return value

    def show(self, s=None):
        return self.run(dict(action="preview", reason="Compare", spec=s or spec(self.src["arc"])))


@pytest.mark.parametrize(
    "changes,expected",
    [((4, 3, 2), "met"), ((4, 1, 2), "not_met"), ((None, 2, 4), "inconclusive"), ((2, 2), "inconclusive")],
)
def test_frozen_prediction_and_original_mark(tmp_path, changes, expected):
    check = samples("B", changes)
    q = Inquiry(tmp_path / "session")
    q.run(dict(BEGIN, check_sha256=check["sha256"]))
    draft = q.show()
    assert (q.path / draft["inspection_path"]).is_file()
    inspect = q.run(dict(action="inspect", marks=[REF]))
    assert inspect["marks"][0]["coordinates"] == [0, 282]
    assert inspect["marks"][0]["indices"] == [1]
    with pytest.raises(ValueError, match="Withhold"):
        q.run(dict(action="export"), output=tmp_path / "invalid")
    accepted = q.run(REVIEW)
    assert accepted["marks"] == inspect["marks"]
    proposal = q.run(PROPOSE)
    assert proposal["discovery"]["hits"] == 3
    assert proposal["marks"] == accepted["marks"]
    with pytest.raises(ValueError, match="pinned"):
        q.run(CHALLENGE, dict(check=q.src["arc"]))
    r = q.run(CHALLENGE, dict(check=check))
    assert r["check"]["result"] == expected
    assert r["disposition"] == "exploratory"
    replay = q.run(dict(action="replay"), dict(q.src, check=check))
    assert replay["marks"] == accepted["marks"] and replay["check"] == r["check"]
    with pytest.raises(ValueError, match="pinned"):
        q.run(dict(action="replay"))
    with pytest.raises(ValueError, match="closed"):
        q.run(PROPOSE)
    out = tmp_path / "out"
    receipt = q.run(dict(action="export"), output=out)
    verify_bundle(out, q.src, expected_receipt_sha256=receipt["receipt_sha256"])
    assert (out / "figure.png").read_bytes() == (q.path / "001/bundle/figure.png").read_bytes()
    with pytest.raises(ValueError, match="fresh"):
        q.run(dict(action="export"), output=out)


@pytest.mark.parametrize("check,error", [(samples("A", (2, 4, 6)), "reused"), (samples("B", unit="W"), "units")])
def test_reject_reused_pairs_or_units(tmp_path, check, error):
    q = Inquiry(tmp_path / "case")
    q.run(dict(BEGIN, check_sha256=check["sha256"]))
    q.show()
    q.run(REVIEW)
    with pytest.raises(ValueError, match="outcome"):
        q.run(dict(PROPOSE, test=dict(PROPOSE["test"], outcome="other")))
    q.run(PROPOSE)
    with pytest.raises(ValueError, match=error):
        q.run(CHALLENGE, dict(check=check))


def test_revision_gate_and_visibility(tmp_path):
    q = Inquiry(tmp_path / "case")
    q.run(BEGIN)
    view = spec(q.src["arc"])
    view["panels"][0]["layers"][0]["style"] = dict(color="#FFFFFF")
    draft = q.show(view)
    assert "contrast" in {i["code"] for i in draft["preview"]["issues"]}
    with pytest.raises(ValueError, match="Blocked"):
        q.run(REVIEW)
    q.run(dict(action="review", decision="revise", problem="display", observation="White on white"))
    q.show()
    with pytest.raises(ValueError, match="each required"):
        q.run(dict(REVIEW, inspections={}))
    with pytest.raises(ValueError, match="index"):
        q.run(dict(REVIEW, marks=[dict(REF, position=100)]))
    q.run(REVIEW)
    history = q.run(dict(action="history"))["history"]
    assert [r["state"] for r in history] == ["opened", "draft", "revision", "draft", "reviewed"]
    assert history[2]["note"] == "White on white"
    assert (q.path / "001/preview.png").read_bytes() != (q.path / "003/preview.png").read_bytes()
    (q.path / "001/bundle/figure.png").write_bytes(b"superseded")
    with pytest.raises(ValueError, match="Changed"):
        q.run(dict(action="replay"))


def test_invalid_plan_and_revision_budget(tmp_path):
    q = Inquiry(tmp_path / "case")
    q.run(dict(BEGIN, revisions=1))
    wrong = spec(q.src["arc"])
    wrong["sources"]["arc"]["sha256"] = "0" * 64
    fail = q.show(wrong)
    assert fail["diagnostic"]["stage"] == "plan"
    assert not (q.path / "001/bundle").exists()
    assert q.show(wrong)["state"] == "withheld"
    with pytest.raises(ValueError, match="closed"):
        q.show()


def test_science_fix_requires_new_binding(tmp_path):
    q = Inquiry(tmp_path / "case")
    q.run(BEGIN)
    q.show()
    q.run(dict(action="review", decision="revise", problem="science", observation="Wrong quantity"))
    assert q.show(dict(spec(q.src["arc"]), title="Renamed"))["state"] == "rejected"
    corrected = spec(q.src["arc"])
    corrected["panels"][0]["layers"][0]["where"] = dict(arm="old")
    assert q.show(corrected)["state"] == "draft"
    r = q.run(dict(action="review", decision="revise", problem="science", observation="Still incomplete"))
    assert r["state"] == "withheld"


@pytest.mark.parametrize("defect,code", [("unit", "unit"), ("overlap", "occlusion"), ("style", "legend")])
def test_visible_defects(tmp_path, defect, code):
    q = Inquiry(tmp_path / "case")
    q.run(BEGIN)
    view = spec(q.src["arc"])
    panel = view["panels"][0]
    if defect == "unit":
        panel["y_label"] = "Drift (km)"
    elif defect == "style":
        panel["layers"][0]["style"] = dict(color="#124678", symbol="o")
    else:
        panel["layers"].append(dict(panel["layers"][0], label="Duplicate"))
    result = q.show(view)
    assert code in {i["code"] for i in result["preview"]["issues"]}
    with pytest.raises(ValueError, match="Blocked"):
        q.run(REVIEW)


def test_linked_checks_and_keys(tmp_path):
    q = Inquiry(tmp_path / "case")
    q.run(BEGIN)
    view = spec(q.src["arc"])
    view["panels"][0]["layers"][0].pop("group")
    view.update(
        outputs=["html", "embed"], explore=dict(key=["pair", "arm"], actions=[dict(op="select", ids=[["A0", "new"]])])
    )
    d = q.show(view)
    assert d["required"]["viewer.html"] == ["wide", "narrow", "interaction", "restore"]
    r = q.run(dict(action="inspect", marks=[REF]))["marks"][0]
    assert r["selected"] and r["point"]["id"] == ["A0", "new"]
    with pytest.raises(ValueError):
        q.run(REVIEW)
    review = {k: dict.fromkeys(v, "Recorded fixture observation") for k, v in d["required"].items()}
    assert q.run(dict(REVIEW, inspections=review))["state"] == "reviewed"


def test_tamper_and_stale_head(tmp_path):
    q = Inquiry(tmp_path / "case")
    old = q.run(BEGIN)
    q.show()
    with pytest.raises(ValueError, match="Stale"):
        investigate(q.path, dict(action="history"), expected_head=old["head"])
    with pytest.raises(ValueError):
        q.run(REVIEW, dict(arc=samples("Q")))
    q.run(REVIEW)
    (q.path / "001/bundle/figure.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        q.run(dict(action="export"), output=tmp_path / "out")
    (q.path / "000/entry.json").write_text("{}")
    with pytest.raises(ValueError, match="history"):
        q.run(dict(action="history"))


def test_cli(tmp_path, capsys):
    root = tmp_path / "case"
    req = tmp_path / "req.json"
    req.write_text(json.dumps(BEGIN))
    main(["inquiry", str(root), str(req)])
    head = json.loads(capsys.readouterr().out)["head"]
    req.write_text(json.dumps(dict(action="review", decision="withhold", observation="No credible comparison")))
    main(["inquiry", str(root), str(req), "--head", head])
    assert json.loads(capsys.readouterr().out)["state"] == "withheld"


def test_subset_rejects_population_review(tmp_path):
    q = Inquiry(tmp_path / "case")
    q.run(BEGIN)
    view = spec(q.src["arc"])
    view["panels"][0]["layers"][0].pop("group")
    view.update(explore=dict(key=["pair", "arm"], include=[["A0", "new"]]))
    draft = q.show(view)
    assert draft["preview"]["issues"][0]["code"] == "subset"
    review = dict(REVIEW, marks=[dict(REF, position=0)])
    with pytest.raises(ValueError, match="subset"):
        q.run(review)
    assert q.run(dict(review, scope="subset"))["marks"][0]["omitted"] == 5


def test_movie_mark_and_frame_budget(tmp_path):
    import runpy
    from pathlib import Path

    pytest.importorskip("imageio_ffmpeg")
    fixture = runpy.run_path(str(Path(__file__).with_name("test_visualization_playback.py")))
    packet = fixture["samples"]()
    q = Inquiry(tmp_path / "case", packet)
    q.run(dict(BEGIN, max_frames=4))
    assert "budget" in q.show(fixture["view"](packet))["diagnostic"]["message"]
    draft = q.show(fixture["view"](packet, ticks=[0, 1, 2, 5]))
    assert draft["required"] == {"movie.mp4": ["decoded_motion"], "contact-sheet.png": ["pixels"]}
    assert draft["preview"]["origin"] == "contact-sheet.png"
    ref = dict(panel="history", layer=0, position=1, frame=2)
    m = q.run(dict(action="inspect", marks=[ref]))["marks"][0]
    assert m["tick"] == 2 and m["key"]["available_s"] == 1
    with pytest.raises(ValueError):
        q.run(dict(action="inspect", marks=[dict(ref, position=2)]))
    assert q.run(dict(action="inspect", marks=[dict(ref, frame=3, position=2)]))["marks"][0]["key"]["available_s"] == 5


def test_decline_without_visual(tmp_path):
    q = Inquiry(tmp_path / "case")
    q.run(BEGIN)
    with pytest.raises(ValueError, match="draft"):
        q.run(dict(action="inspect"))
    q.run(dict(action="review", decision="withhold", observation="No observations to compare"))
    with pytest.raises(ValueError, match="Withhold"):
        q.run(dict(action="export"), output=tmp_path / "out")


@pytest.mark.parametrize("linked", [False, True])
def test_repair_displayed_unit_without_replacing_correct_data(tmp_path, linked):
    q = Inquiry(tmp_path / "case")
    q.run(BEGIN)
    view = spec(q.src["arc"])
    if linked:
        view["panels"][0]["layers"][0].pop("group")
        view.update(explore=dict(key=["pair", "arm"]))
    view["panels"][0]["y_label"] = "Temperature (kPa)"
    assert "unit" in [i["code"] for i in q.show(view)["preview"]["issues"]]
    q.run(dict(action="review", decision="revise", problem="science", observation="Label contradicts kelvins"))
    view["panels"][0]["y_label"] = "Temperature (K)"
    assert not q.show(view)["preview"]["issues"]
    assert q.run(REVIEW)["state"] == "reviewed"


def test_movie_checks_inherited_measurement_units(tmp_path):
    import runpy
    from pathlib import Path

    pytest.importorskip("imageio_ffmpeg")
    fixture = runpy.run_path(str(Path(__file__).with_name("test_visualization_playback.py")))
    packet = fixture["samples"]()
    q = Inquiry(tmp_path / "case", packet)
    q.run(BEGIN)
    view = fixture["view"](packet, ticks=[0, 1, 2])
    view["panels"][0]["y_label"] = "Height (m)"
    assert "unit" in [i["code"] for i in q.show(view)["preview"]["issues"]]
    with pytest.raises(ValueError, match="Blocked"):
        q.run(REVIEW)


def test_mark_identity_matches_rendered_category_ticks(tmp_path):
    from sim.plotting.scientific_view import scientific_figure

    q = Inquiry(tmp_path / "case")
    q.run(BEGIN)
    view = spec(q.src["arc"])
    view["panels"][0]["layers"][0]["x"] = "pair"
    assert q.show(view)["state"] == "draft"
    saved = json.loads((q.path / "001/bundle/plan.json").read_text())
    with scientific_figure(saved) as (fig, _, _):
        ax = fig.axes[0]
        assert [label.get_text() for label in ax.get_xticklabels()] == ["A0", "A1", "A2"]
    assert q.run(dict(action="inspect", marks=[REF]))["marks"][0]["coordinates"][0] == "A0"
