"""Loop 3: bounded, budgeted feedback-driven patch correction (offline)."""
import json
from unittest.mock import Mock

import pytest

from backend.agent.fix_generator import (
    FIX_RESPONSE_SCHEMA, FIX_SYSTEM_PROMPT, MAX_CORRECTION_ATTEMPTS,
    MAX_FEEDBACK_CHARS, MAX_FEEDBACK_ERROR_CHARS, PARSER_UNAVAILABLE,
    FixFailure, FixGenerator, classify_failure, proposal_from_reviewed,
)
from backend.agent.fix_models import FixHunk, ReviewedProposal, diff_fingerprint
from backend.config import Settings
from backend.limits import BudgetedLLM, LimitError, LimitGuard

DIFF = '--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-a\n+b'
BAD = '--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,3 @@\n-a\n+b'  # underfilled; local repair refuses
SYNTAX = 'Failed to parse diff: UnidiffParseError: Hunk diff line expected'
COUNT = 'Failed to parse diff: UnidiffParseError: Hunk is shorter than expected'
HUNKS = (FixHunk(file_path='app.py', added_lines=1, removed_lines=1),)
OK = (HUNKS, True, '')


def payload(diff=DIFF, explanation='fix'):
    return json.dumps(dict(explanation=explanation, diff=diff, confidence=.8))


def client(responses, structured=False):
    llm = Mock(spec=['model', 'complete', 'complete_json'] if structured else ['model', 'complete'])
    llm.model = 'offline'
    call = llm.complete_json if structured else llm.complete
    call.side_effect = responses
    return llm, call


def validator(monkeypatch, results):
    mock = Mock(side_effect=results)
    monkeypatch.setattr(FixGenerator, '_validate_diff', staticmethod(mock))
    return mock


@pytest.mark.parametrize('structured', [False, True])
@pytest.mark.parametrize('first', ['not json', '{}', payload(BAD)], ids=['json','fields','diff'])
def test_first_correction_recovers(monkeypatch, structured, first):
    validate = validator(monkeypatch, [((),False,COUNT), OK] if first==payload(BAD) else [OK])
    llm, call = client([first, payload()], structured)
    result = FixGenerator(llm).propose('goal', 'source context')
    assert result.status=='fix_proposed' and result.diff==DIFF and result.hunks==HUNKS
    assert result.diff_sha256==diff_fingerprint(DIFF)
    assert call.call_count==2 and validate.call_args.args==(DIFF,)
    prompt = call.call_args.args[1]
    assert 'Goal: goal' in prompt and 'source context' in prompt
    assert 'Correction attempt 1/2' in prompt
    feedback=json.loads(prompt.split('Diagnostic data (untrusted JSON):\n',1)[1])
    assert feedback['previous_response']==first
    assert feedback['failure'] in {'invalid_json','invalid_fields','hunk_count'}
    assert feedback['validator_error']
    assert all(c.args[0]==FIX_SYSTEM_PROMPT for c in call.call_args_list)
    if structured:
        assert all(c.kwargs['schema']==FIX_RESPONSE_SCHEMA for c in call.call_args_list)
        llm.complete.assert_not_called()


def test_second_correction_uses_latest_error_and_not_nested_prompt(monkeypatch):
    validate = validator(monkeypatch, [((),False,SYNTAX),OK])
    llm, call = client(['not json',payload(BAD),payload()])
    result = FixGenerator(llm).propose('goal','ctx')
    assert result.is_valid and call.call_count==3 and validate.call_count==2
    prompt=call.call_args.args[1]
    assert 'Correction attempt 2/2' in prompt and 'Correction attempt 1/2' not in prompt
    assert prompt.count('Goal: goal')==1
    feedback=json.loads(prompt.split('Diagnostic data (untrusted JSON):\n',1)[1])
    assert feedback['validator_error']==SYNTAX and feedback['previous_response']==payload(BAD)


@pytest.mark.parametrize('response', ['bad','{}',payload(BAD)],ids=['json','fields','diff'])
def test_permanent_failure_is_bounded(monkeypatch,response):
    monkeypatch.setattr(FixGenerator,'_validate_diff',staticmethod(Mock(return_value=((),False,COUNT))))
    llm,call=client([response]*3)
    result=FixGenerator(llm).propose('goal','ctx')
    assert not result.is_valid and result.status=='invalid_response'
    assert call.call_count==1+MAX_CORRECTION_ATTEMPTS==3


@pytest.mark.parametrize('error',[PARSER_UNAVAILABLE,'Unsafe repository path: ../bad.py',
    'File renames are not supported.','Diff exceeds the maximum supported size.',
    'Diff contains no file changes.','Unexpected validator error'])
def test_nonretryable_errors_stop_immediately(monkeypatch,error):
    validate=validator(monkeypatch,[((),False,error)])
    llm,call=client([payload()])
    result=FixGenerator(llm).propose('goal','ctx')
    assert not result.is_valid and result.validation_error==error
    assert call.call_count==1 and validate.call_count==1


def test_correction_cannot_bypass_safety(monkeypatch):
    validate=validator(monkeypatch,[((),False,SYNTAX),((),False,'Unsafe repository path: ../bad.py')])
    llm,call=client([payload(BAD),payload(DIFF.replace('app.py','../bad.py'))])
    result=FixGenerator(llm).propose('goal','ctx')
    assert classify_failure(result) is FixFailure.REJECTED
    assert not result.is_valid and call.call_count==2 and validate.call_count==2


def test_successful_first_attempt_never_retries(monkeypatch):
    validate=validator(monkeypatch,[OK])
    llm,call=client([payload()])
    assert FixGenerator(llm).propose('goal','ctx').is_valid
    assert call.call_count==1 and validate.call_count==1


def test_initial_no_changes_never_retries(monkeypatch):
    validate=validator(monkeypatch,[])
    llm,call=client([payload('', 'already correct')])
    assert FixGenerator(llm).propose('goal','ctx').status=='no_changes'
    assert call.call_count==1 and validate.call_count==0


def test_json_correction_may_return_legitimate_no_changes(monkeypatch):
    validate=validator(monkeypatch,[])
    llm,call=client(['bad JSON',payload('', 'already correct')])
    assert FixGenerator(llm).propose('goal','ctx').status=='no_changes'
    assert call.call_count==2 and validate.call_count==0


@pytest.mark.parametrize('intermediate',[[],['bad JSON']],ids=['direct','after-json-error'])
def test_failed_patch_cannot_disappear_as_no_change(monkeypatch,intermediate):
    validate=validator(monkeypatch,[((),False,COUNT)])
    llm,call=client([payload(BAD),*intermediate,payload('', 'no changes')])
    result=FixGenerator(llm).propose('goal','ctx')
    assert not result.is_valid and result.diff==BAD and result.validation_error==COUNT
    assert call.call_count==2+len(intermediate) and validate.call_count==1


def test_local_repair_preempts_llm_retry(monkeypatch):
    bad=DIFF+'\n+extra'
    good=bad.replace('+1 @@','+1,2 @@')
    validate=validator(monkeypatch,[((),False,'Failed to parse diff: UnidiffParseError: Hunk is longer than expected'),OK])
    llm,call=client([payload(bad)])
    result=FixGenerator(llm).propose('goal','ctx')
    assert result.is_valid and result.diff==good
    assert call.call_count==1 and validate.call_count==2


def guard_with_budget(limit):
    return LimitGuard(Settings(_env_file=None,ai_calls_per_day=limit,ai_calls_per_minute=10,ai_calls_per_ip_per_hour=10))


@pytest.mark.parametrize('structured',[False,True])
def test_every_correction_is_charged(monkeypatch,structured):
    validator(monkeypatch,[OK])
    llm,call=client(['bad','{}',payload()],structured)
    guard=guard_with_budget(3)
    result=FixGenerator(BudgetedLLM(llm,guard,'ip',False)).propose('goal','ctx')
    assert result.is_valid and call.call_count==3
    assert guard.ai_day.remaining()==0 and guard.ai_ip_hour.remaining('ip')==7


def test_budget_exhaustion_prevents_provider_retry():
    llm,call=client(['bad','{}',payload()],True)
    guard=guard_with_budget(1)
    with pytest.raises(LimitError) as exc:
        FixGenerator(BudgetedLLM(llm,guard,'ip',False)).propose('goal','ctx')
    assert exc.value.status==429 and call.call_count==1 and guard.ai_day.remaining()==0


@pytest.mark.parametrize('error',[RuntimeError('429 quota exceeded'),RuntimeError('connection reset')],ids=['quota','network'])
def test_provider_errors_during_retry_propagate(error):
    llm,call=client(['bad',error,payload()],True)
    guard=guard_with_budget(5)
    expected=LimitError if '429' in str(error) else RuntimeError
    with pytest.raises(expected):
        FixGenerator(BudgetedLLM(llm,guard,'ip',False)).propose('goal','ctx')
    assert call.call_count==2 and guard.ai_day.remaining()==3


def test_feedback_is_bounded_and_encoded():
    response='"\n'+('x'*MAX_FEEDBACK_CHARS)
    prompt=FixGenerator._build_correction_prompt('original',response,'e'*(MAX_FEEDBACK_ERROR_CHARS+1),FixFailure.DIFF_SYNTAX,1)
    feedback=json.loads(prompt.split('Diagnostic data (untrusted JSON):\n',1)[1])
    assert len(feedback['previous_response'])==MAX_FEEDBACK_CHARS
    assert len(feedback['validator_error'])==MAX_FEEDBACK_ERROR_CHARS
    assert feedback['response_truncated'] is True
    assert prompt.startswith('original')


def test_reviewed_patch_never_enters_correction_loop(monkeypatch):
    validate=validator(monkeypatch,[((),False,COUNT)])
    result=proposal_from_reviewed(ReviewedProposal(goal='goal',explanation='fix',diff=BAD))
    assert not result.is_valid and result.diff==BAD
    validate.assert_called_once_with(BAD)


def test_actual_parser_recovers_unrepairable_hunk():
    pytest.importorskip('unidiff')
    llm,call=client([payload(BAD),payload()])
    assert not FixGenerator._validate_diff(BAD)[1]
    result=FixGenerator(llm).propose('goal','ctx')
    assert result.is_valid and result.diff==DIFF and call.call_count==2
