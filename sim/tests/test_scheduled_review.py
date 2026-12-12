import json

import pytest

from sim.analysis.scheduled_resources import assess_scheduled_resources, write_scheduled_resource_artifacts
from sim.review import ReviewWorkspace
from sim.review.scheduled_resources import materialize_resource_review
from sim.study import main
from sim.tests.test_scheduled_resources import _history, _schedule, _specs


def test_review_from_verified_assessment_is_separate_and_queryable(tmp_path, capsys):
    result = assess_scheduled_resources(
        _schedule(), _history(), _specs(), activity_power_w={"observation": 100.0, "downlink": 20.0}
    )
    source = write_scheduled_resource_artifacts(result, tmp_path / "source")
    output = tmp_path / "derived"
    assert main(["resource-review", str(source), "--output-dir", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["result_semantic_sha256"] == result.result_semantic_sha256
    with ReviewWorkspace.open(output) as review:
        assert review.query("SELECT COUNT(*) n FROM resource_activities").rows[0]["n"] == len(result.activities)
        assert review.query("SELECT SUM(delivered_bytes) b FROM resource_deliveries").rows[0]["b"] == 100
        assert review.query("SELECT result_semantic_sha256 FROM workflow_metadata").rows[0] == {
            "result_semantic_sha256": result.result_semantic_sha256
        }
    with pytest.raises(ValueError):
        materialize_resource_review(source, source / "review")
    with pytest.raises(ValueError):
        materialize_resource_review(source, output)
    (source / "scheduled_resources_history.json").write_text("[]")
    assert main(["resource-review", str(source), "--output-dir", str(tmp_path / "invalid")]) == 2
    assert not (tmp_path / "invalid").exists()


def test_compare_separate_verified_sources_and_reject_changed_identity(tmp_path):
    from sim.review.resource_comparison import materialize_resource_comparison

    sources = {}
    for label, initial_charge in (("Nominal", 0.75), ("Low reserve", 0.15)):
        assessment = assess_scheduled_resources(
            _schedule(),
            _history(),
            _specs(initial_soc=initial_charge),
            activity_power_w={"observation": 100.0, "downlink": 20.0},
        )
        source = write_scheduled_resource_artifacts(assessment, tmp_path / (label + "-evidence"))
        sources[label] = tmp_path / label
        materialize_resource_review(source, sources[label])
    output = tmp_path / "comparison"
    receipt = materialize_resource_comparison(sources, output)
    assert len(set(receipt["sources"].values())) == 2
    with ReviewWorkspace.open(output) as review:
        identity = review.query("SELECT label,source_sha256 FROM resource_sources")
        assert {r["label"]: r["source_sha256"] for r in identity.rows} == receipt["sources"]
    with pytest.raises(ValueError, match="changed"):
        materialize_resource_comparison(
            sources, tmp_path / "changed", expected_digests={key: "0" * 64 for key in sources}
        )
    with pytest.raises(ValueError, match="distinct"):
        materialize_resource_comparison({"A": sources["Nominal"], "a": sources["Low reserve"]}, tmp_path / "duplicate")
