"""Loop 1: classify generation failures including bounded retries for eligible failures."""
import json
from unittest.mock import Mock

import pytest

from backend.agent.fix_generator import (
    FIX_RESPONSE_SCHEMA, FIX_SYSTEM_PROMPT, FixFailure, FixGenerator, classify_failure,
    INVALID_JSON, INVALID_FIELDS, PARSER_UNAVAILABLE,
)
from backend.agent.fix_models import FixProposal, ReviewedProposal
from backend.agent.fix_generator import proposal_from_reviewed

DIFF = '--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,2 @@\n-old\n+new\n+extra'


def proposal(error='', valid=False, diff=DIFF):
    return FixProposal(goal='goal', explanation='explanation', diff=diff,
                       model='offline', confidence=.8, is_valid=valid, validation_error=error)


@pytest.mark.parametrize('error,kind', [
    (INVALID_JSON, FixFailure.INVALID_JSON),
    (INVALID_FIELDS, FixFailure.INVALID_FIELDS),
    ('Failed to parse diff: UnidiffParseError: Hunk is longer than expected', FixFailure.HUNK_COUNT),
    ('Failed to parse diff: UnidiffParseError: Hunk is shorter than expected', FixFailure.HUNK_COUNT),
    ('Failed to parse diff: UnidiffParseError: Hunk diff line expected', FixFailure.DIFF_SYNTAX),
    (PARSER_UNAVAILABLE, FixFailure.PARSER_UNAVAILABLE),
    ('Diff exceeds the maximum supported size.', FixFailure.REJECTED),
    ('Diff contains no file changes.', FixFailure.REJECTED),
    ('Binary file changes are not supported.', FixFailure.REJECTED),
    ('File renames are not supported.', FixFailure.REJECTED),
    ('Diff has a missing or duplicate file path.', FixFailure.REJECTED),
    ('Diff contains a file without actual line changes.', FixFailure.REJECTED),
    ('File mode changes, copies and renames are not supported.', FixFailure.REJECTED),
    ('Submodule and symbolic link changes are not supported.', FixFailure.REJECTED),
    ('Unsafe repository path: ../bad.py', FixFailure.REJECTED),
    ('Failed to parse diff: RuntimeError: Hunk is longer than expected', FixFailure.REJECTED),
    ('Unknown validation error', FixFailure.REJECTED),
    ('', FixFailure.REJECTED),
])
def test_failure_classification(error, kind):
    assert classify_failure(proposal(error)) is kind


@pytest.mark.parametrize('diff', ['', DIFF])
def test_valid_outcomes_are_not_failures(diff):
    assert classify_failure(proposal(valid=True, diff=diff)) is None


def test_prompt_teaches_hunk_counts_and_preserves_source():
    for phrase in ('context and removed lines for old_count', 'context and added lines for new_count',
                   'actual source line positions', 'indentation preserved', 'blank context',
                   'empty diff', 'Do not guess missing original source'):
        assert phrase in FIX_SYSTEM_PROMPT


@pytest.mark.parametrize('structured', [True, False])
def test_generation_retries_and_classifies_parser_failure(monkeypatch, structured):
    error = 'Failed to parse diff: UnidiffParseError: Hunk is longer than expected'
    validate = Mock(return_value=((), False, error))
    monkeypatch.setattr(FixGenerator, '_validate_diff', staticmethod(validate))
    llm = Mock(spec=['model', 'complete', 'complete_json'] if structured else ['model', 'complete'])
    llm.model = 'offline'
    method = llm.complete_json if structured else llm.complete
    method.return_value = json.dumps(dict(explanation='fix', diff=DIFF, confidence=.8))
    result = FixGenerator(llm).propose('goal', 'context')
    assert classify_failure(result) is FixFailure.HUNK_COUNT
    assert result.status == 'invalid_response' and result.diff == DIFF
    assert method.call_count == 3
    assert method.call_args.args[0] == FIX_SYSTEM_PROMPT
    if structured:
        assert method.call_args.kwargs['schema'] == FIX_RESPONSE_SCHEMA
        llm.complete.assert_not_called()
    assert validate.call_count == 3
    assert all(call.args == (DIFF,) for call in validate.call_args_list)


@pytest.mark.parametrize('response,kind', [('bad JSON', FixFailure.INVALID_JSON), ('{}', FixFailure.INVALID_FIELDS)])
def test_actual_response_classification(response, kind):
    llm = Mock(spec=['model', 'complete'])
    llm.model = 'offline'
    llm.complete.return_value = response
    assert classify_failure(FixGenerator(llm).propose('goal', 'context')) is kind
    assert llm.complete.call_count == 3


def test_reviewed_diff_is_not_changed(monkeypatch):
    error = 'Failed to parse diff: UnidiffParseError: Hunk is longer than expected'
    validate = Mock(return_value=((), False, error))
    monkeypatch.setattr(FixGenerator, '_validate_diff', staticmethod(validate))
    reviewed = ReviewedProposal(goal='goal', explanation='fix', diff=DIFF)
    result = proposal_from_reviewed(reviewed)
    assert result.diff == DIFF and result.status == 'invalid_response'
    validate.assert_called_once_with(DIFF)
