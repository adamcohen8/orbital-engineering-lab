import json

import pytest

from examples.ril import starter, walkthrough


@pytest.mark.parametrize(("mode", "expected"), [("corrected", "mated"), ("armed", "separated")])
def test_first_project(tmp_path, monkeypatch, mode, expected):
    monkeypatch.chdir(tmp_path)
    project = tmp_path / "My project"
    path = walkthrough.create(project)
    with pytest.raises(FileExistsError):
        walkthrough.create(project)
    output = tmp_path / "outputs" / mode
    receipt = walkthrough.exercise(path, output, mode)
    assert receipt["rejection"] == "channel_denied"
    assert receipt["first_eci_km"]["vehicle"][0] == 7000.00003
    assert receipt["replay"]["phase"] == expected and receipt["replay"]["rows"] == 161
    assert receipt["replay"]["released"] == (108 if mode == "corrected" else 80)
    assert json.loads((output / "receipt.json").read_text()) == receipt
    with pytest.raises(FileExistsError):
        walkthrough.exercise(path, output, mode)


def test_source_inventory(tmp_path):
    catalog = starter.catalog()["instrument"]
    for name in catalog["source"]:
        kit = starter.create(name, tmp_path / name)
        assert len(list(kit.rglob("*Instrument.*"))) == 1
    assert "unreal" not in catalog["fixture"]
