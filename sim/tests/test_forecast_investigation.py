"""Project real H forecast revisions into immutable C investigations."""

from __future__ import annotations

import runpy
from pathlib import Path

from sim.orbint import investigation
from sim.orbint.forecast_investigation import forecast_annotations, save_forecast_revision
from sim.tests.test_orbint_investigation import brief, initial


def _study():
    return runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/forecast_revision.py"))[
        "generate"
    ]()


def test_real_h_projection_preserves_model_names_and_receipts():
    study = _study()
    annotations = forecast_annotations(
        study["issued"],
        study["assessment"],
        expected_sha256=study["issued"]["sha256"],
        assessment_sha256=study["assessment"]["sha256"],
    )
    claim = next(row for row in annotations["claims"] if row["id"] == "correction")
    assert "active" in claim["statement"]
    assert study["issued"]["sha256"] in claim["statement"]
    assert study["assessment"]["sha256"] in claim["statement"]
    assert claim["disposition"] == "contradicted"
    assert all(set(row) == {"id", "state", "seed", "cost", "reason"} for row in annotations["experiments"])


def test_real_child_withdrawal_is_a_new_c_revision(tmp_path):
    study = _study()
    root = tmp_path / "investigation"
    base = investigation.save_investigation(root, **initial(tmp_path))
    first = save_forecast_revision(
        root,
        brief(),
        study["issued"],
        study["assessment"],
        expected_sha256=study["issued"]["sha256"],
        assessment_sha256=study["assessment"]["sha256"],
        parent=base,
    )
    child = save_forecast_revision(
        root,
        dict(brief(), decision="Withdraw the contradicted active forecast"),
        study["child"],
        study["fresh"],
        expected_sha256=study["child"]["sha256"],
        assessment_sha256=study["fresh"]["sha256"],
        parent=first,
    )
    prior = investigation.read_product(root, first, "claims")["rows"]
    current = investigation.read_product(root, child, "claims")["rows"]
    assert any(row["id"] == "correction" for row in prior)
    replacement = next(row for row in current if row["id"] == "coast")
    assert replacement["supersedes"] == ["correction"]
    assert replacement["disposition"] == "confirmed within model set"
    assert all(row["id"] != "correction" for row in current)
    assert (
        investigation.inspect_investigation(root, revision=first["revision"], expected_sha256=first["sha256"])["pin"]
        == first
    )
    assert (
        investigation.inspect_investigation(root, revision=child["revision"], expected_sha256=child["sha256"])["pin"]
        == child
    )
