"""C admission and analyst-visible B history projection controls."""

from __future__ import annotations

from copy import deepcopy

import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.investigation_history import history_products, validate_projection
from sim.orbint.reconstruction import reconstruct
from sim.tests.test_orbint_reconstruction import TDM, source, write


def packet(tmp_path, *, cutoff=900):
    spec = source(tmp_path, "pass", TDM, available_s=cutoff)
    sealed = reconstruct(write(tmp_path, spec), cutoff_s=cutoff)
    return sealed


def test_projects_as_of_rows_and_source_identity(tmp_path):
    sealed = packet(tmp_path)
    projected = history_products(sealed, expected_sha256=sealed["sha256"])
    sources = projected["sources"]
    history = projected["history"]
    assert set(projected) == {"sources", "history"}
    assert sources["schema"] == "oel.orbint.investigation_sources.v1"
    assert history["schema"] == "oel.orbint.investigation_history.v1"
    assert sources["cutoff_s"] == history["cutoff_s"] == 900.0
    assert sources["items"]["pass"]["source_digest"] == sealed["data"]["sources"]["pass"]["sha256"]
    assert len(history["rows"]) == 39
    assert history["rows"][0]["record_id"] == "pass:0"
    assert all(row["time_s"] <= 900 for row in history["rows"])
    assert "file" not in sources["items"]["pass"]
    assert "metadata" not in sources["items"]["pass"]
    assert history["receipt"]["input_reconstruction_sha256"] == sealed["sha256"]
    validate_projection(sources, history)
    body = {"sources": sources, "history": {key: value for key, value in history.items() if key != "receipt"}}
    assert history["receipt"]["projection_sha256"] == canonical_digest(body)


def test_projection_is_deterministic_and_does_not_mutate_packet(tmp_path):
    sealed = packet(tmp_path)
    before = deepcopy(sealed)
    first = history_products(sealed, expected_sha256=sealed["sha256"])
    second = history_products(sealed, expected_sha256=sealed["sha256"])
    assert first == second
    assert sealed == before


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda data: data.update(mode="retrospective"), "as-of delivery cutoff"),
        (lambda data: data.update(cutoff_s=None), "as-of delivery cutoff"),
        (lambda data: data["sources"]["pass"].update(kind="od"), "OD products"),
        (lambda data: data["sources"]["pass"].update(file="/private/evaluator/answer.json"), "evaluator-only"),
        (lambda data: data["rows"][0].update(time_s=901), "newer than"),
    ],
)
def test_rejects_unbounded_or_hidden_material(tmp_path, mutate, match):
    sealed = packet(tmp_path)
    data = deepcopy(sealed["data"])
    mutate(data)
    changed = {"data": data, "sha256": canonical_digest(data)}
    with pytest.raises(ValueError, match=match):
        history_products(changed, expected_sha256=changed["sha256"])


def test_rejects_bad_digest_and_unknown_rows(tmp_path):
    sealed = packet(tmp_path)
    with pytest.raises(ValueError, match="expected_sha256"):
        history_products(sealed, expected_sha256="0" * 64)
    data = deepcopy(sealed["data"])
    data["rows"][0]["answer_key"] = "hidden"
    changed = {"data": data, "sha256": canonical_digest(data)}
    with pytest.raises(ValueError, match="evaluator-only"):
        history_products(changed, expected_sha256=changed["sha256"])


def test_rejects_od_source_and_preserves_crosswalk_statuses(tmp_path):
    sealed = packet(tmp_path)
    data = deepcopy(sealed["data"])
    data["rows"][0]["status"] = "not_a_status"
    changed = {"data": data, "sha256": canonical_digest(data)}
    with pytest.raises(ValueError, match="invalid status"):
        history_products(changed, expected_sha256=changed["sha256"])


def test_rejects_dangling_nested_lineage_without_echoing_id(tmp_path):
    sealed = packet(tmp_path)
    data = deepcopy(sealed["data"])
    data["sources"]["pass"]["parents"] = ["untrusted-internal-id"]
    changed = {"data": data, "sha256": canonical_digest(data)}
    with pytest.raises(ValueError, match="unknown source reference") as error:
        history_products(changed, expected_sha256=changed["sha256"])
    assert "untrusted-internal-id" not in str(error.value)


def test_rejects_unknown_nested_coverage_field(tmp_path):
    sealed = packet(tmp_path)
    data = deepcopy(sealed["data"])
    data["sources"]["pass"]["coverage"]["private_row_id"] = 3
    changed = {"data": data, "sha256": canonical_digest(data)}
    with pytest.raises(ValueError, match="unsupported nested fields"):
        history_products(changed, expected_sha256=changed["sha256"])


def test_read_time_projection_validation_detects_identity_and_receipt_tamper(tmp_path):
    sealed = packet(tmp_path)
    projected = history_products(sealed, expected_sha256=sealed["sha256"])
    broken = deepcopy(projected)
    broken["history"]["source_ids"] = []
    with pytest.raises(ValueError, match="source IDs"):
        validate_projection(broken["sources"], broken["history"])

    broken = deepcopy(projected)
    broken["history"]["receipt"]["projection_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="receipt digest"):
        validate_projection(broken["sources"], broken["history"])
