"""Regression tests for proposal outcomes and the reviewed-patch boundary."""

import json

import pytest
from pydantic import ValidationError

from backend.agent.fix_models import FixProposal, ReviewedProposal, diff_fingerprint


BASE = dict(goal="fix add", explanation="Model assessment", model="fake", confidence=0.8)
PATCH = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-a\n+b"


@pytest.mark.parametrize(
    "valid,diff,expected",
    [
        (True, PATCH, "fix_proposed"),
        (True, "", "no_changes"),
        (False, "", "invalid_response"),
        (False, "malformed patch", "invalid_response"),
    ],
)
def test_status_and_serialization(valid, diff, expected):
    proposal = FixProposal(**BASE, diff=diff, is_valid=valid)
    assert proposal.status == expected
    payload = json.loads(proposal.model_dump_json())
    assert payload["status"] == expected
    assert payload["is_valid"] is valid
    assert payload["diff"] == diff
    assert payload["diff_sha256"] == diff_fingerprint(diff)


def test_empty_diff_has_no_changes_or_hunks():
    proposal = FixProposal(**BASE, diff="")
    assert proposal.files_changed == proposal.total_added == proposal.total_removed == 0
    assert proposal.validation_error == ""


def test_reviewed_proposal_still_rejects_empty_diff():
    with pytest.raises(ValidationError):
        ReviewedProposal(**BASE, diff="")


def test_missing_diff_is_not_equivalent_to_empty_diff():
    with pytest.raises(ValidationError):
        FixProposal(**BASE)


def test_status_is_exposed_in_response_schema():
    schema = FixProposal.model_json_schema(mode="serialization")
    assert set(schema["properties"]["status"]["enum"]) == {
        "fix_proposed", "no_changes", "invalid_response"
    }
