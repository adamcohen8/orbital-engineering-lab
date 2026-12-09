"""Validate the full source checkout’s Trainer preview documentation."""

import json
import re
from pathlib import Path


def test_validation_doc_uses_current_challenge_identity() -> None:
    doc = Path(__file__).parents[2] / "web" / "rpo-trainer-preview" / "docs" / "competition-validation.md"
    packet = json.loads(re.search(r"```json\n(.*?)\n```", doc.read_text(encoding="utf-8"), re.S).group(1))
    fixture = json.loads(
        (
            Path(__file__).parents[2]
            / "web"
            / "rpo-trainer-preview"
            / "fixtures"
            / "default-challenge-record.json"
        ).read_text(encoding="utf-8")
    )
    assert packet["challenge_id"] == fixture["challenge_id"]
    assert packet["config_hash"] == fixture["config_hash"]
