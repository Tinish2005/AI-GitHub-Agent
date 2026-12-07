"""Loop 2: offline structured generation, parser and quota regressions."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.agent.fix_generator import FIX_RESPONSE_SCHEMA, FixGenerator
from backend.limits import BudgetedLLM, LimitError
from backend.rag.gemini_llm import GeminiLLMClient


DIFF = '--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-a\n+b'


class TextLLM:
    model = 'test'

    def __init__(self, response):
        self.response = response
        self.complete = Mock(return_value=response)


class StructuredLLM(TextLLM):
    def __init__(self, response):
        super().__init__(response)
        self.complete_json = Mock(return_value=response)


def payload(**overrides):
    return json.dumps(dict(explanation='A fix', diff=DIFF, confidence=0.8) | overrides)


@pytest.fixture
def fake_validator(monkeypatch):
    """Isolate parsing; real unidiff integration is covered by existing tests."""
    validate = Mock(return_value=((), True, ''))
    monkeypatch.setattr(FixGenerator, '_validate_diff', staticmethod(validate))
    return validate


def test_gemini_json_mode_is_per_call():
    client = GeminiLLMClient(api_key='fake-key')
    sdk = Mock()
    sdk.generate_content.side_effect = [SimpleNamespace(text=' {"ok":true} '), SimpleNamespace(text=' normal answer ')]
    client._client = sdk
    assert client.complete_json('s', 'u', schema=FIX_RESPONSE_SCHEMA) == '{"ok":true}'
    config = sdk.generate_content.call_args.kwargs['generation_config']
    assert config == {'temperature': 0.2, 'response_mime_type': 'application/json', 'response_schema': FIX_RESPONSE_SCHEMA}
    assert sdk.generate_content.call_args.args == ('s\n\nu',)
    assert client.complete('s', 'u') == 'normal answer'
    assert sdk.generate_content.call_args.kwargs['generation_config'] == {'temperature': 0.2}


def test_generator_selects_structured_method(fake_validator):
    llm = StructuredLLM(payload())
    result = FixGenerator(llm).propose('goal', 'context')
    assert result.status == 'fix_proposed'
    llm.complete_json.assert_called_once()
    assert llm.complete_json.call_args.kwargs['schema'] == FIX_RESPONSE_SCHEMA
    llm.complete.assert_not_called()
    fake_validator.assert_called_once_with(DIFF)


def test_budgeted_gemini_forwards_json_and_charges_once(fake_validator):
    inner = GeminiLLMClient(api_key='fake-key')
    inner._client = Mock()
    inner._client.generate_content.return_value = SimpleNamespace(text=payload())
    guard = Mock()
    llm = BudgetedLLM(inner, guard, 'ip', False)
    assert FixGenerator(llm).propose('goal', 'context').status == 'fix_proposed'
    guard.charge_ai_call.assert_called_once_with('ip', is_admin=False)
    inner._client.generate_content.assert_called_once()
    assert inner._client.generate_content.call_args.kwargs['generation_config']['response_mime_type'] == 'application/json'


def test_budgeted_non_structured_client_falls_back_once(fake_validator):
    inner = TextLLM(payload())
    guard = Mock()
    llm = BudgetedLLM(inner, guard, 'ip', True)
    assert FixGenerator(llm).propose('goal', 'context').status == 'fix_proposed'
    guard.charge_ai_call.assert_called_once_with('ip', is_admin=True)
    inner.complete.assert_called_once()


def test_budget_refusal_stops_structured_provider():
    inner = StructuredLLM(payload())
    guard = Mock()
    guard.charge_ai_call.side_effect = LimitError('budget exhausted')
    with pytest.raises(LimitError, match='budget exhausted'):
        FixGenerator(BudgetedLLM(inner, guard, 'ip', False)).propose('goal', 'context')
    inner.complete_json.assert_not_called()
    inner.complete.assert_not_called()


def test_structured_quota_error_is_translated_without_retry():
    inner = StructuredLLM(payload())
    inner.complete_json.side_effect = RuntimeError('429 quota exceeded')
    guard = Mock()
    with pytest.raises(LimitError) as exc:
        FixGenerator(BudgetedLLM(inner, guard, 'ip', False)).propose('goal', 'context')
    assert exc.value.status == 429 and exc.value.retry_after == 60
    guard.charge_ai_call.assert_called_once()
    inner.complete_json.assert_called_once()
    inner.complete.assert_not_called()


def test_non_quota_provider_error_is_not_retried():
    inner = StructuredLLM(payload())
    inner.complete_json.side_effect = RuntimeError('connection reset')
    with pytest.raises(RuntimeError, match='connection reset'):
        FixGenerator(BudgetedLLM(inner, Mock(), 'ip', False)).propose('goal', 'context')
    inner.complete_json.assert_called_once()
    inner.complete.assert_not_called()


@pytest.mark.parametrize('wrap', [lambda s: s, lambda s: '```json\n'+s+'\n```', lambda s: 'Sure!\n'+s+'\nDone.'])
def test_json_and_wrapped_json_are_supported(wrap, fake_validator):
    llm = TextLLM(wrap(payload()))
    assert FixGenerator(llm).propose('goal', 'context').status == 'fix_proposed'
    fake_validator.assert_called_once_with(DIFF)
    llm.complete.assert_called_once()


@pytest.mark.parametrize('response', ['null', 'true', '42', '"text"', '[]', '[{}]', '[broken {}]', 'No bug found.', '{bad json', None])
def test_non_object_or_malformed_json_is_invalid(response, fake_validator):
    result = FixGenerator(TextLLM(response)).propose('goal', 'context')
    assert result.status == 'invalid_response'
    assert 'not valid JSON' in result.validation_error
    fake_validator.assert_not_called()


@pytest.mark.parametrize('response', [json.dumps({'explanation':'e'}), json.dumps({'diff':DIFF}), payload(explanation=None), payload(explanation=12), payload(explanation=[]), payload(explanation=' '), payload(diff=None), payload(diff=42), payload(diff={}), payload(diff=[])])
def test_missing_or_wrong_field_types_are_invalid(response, fake_validator):
    result = FixGenerator(TextLLM(response)).propose('goal', 'context')
    assert result.status == 'invalid_response'
    fake_validator.assert_not_called()


@pytest.mark.parametrize('confidence,expected', [(None,.5), (True,.5), ('bad',.5), ('NaN',.5), (float('inf'),.5), (-2,0), (3,1), ('0.8',.8), (0.2,.2), ({},.5), (10**400,.5)])
def test_confidence_is_safe(confidence, expected, fake_validator):
    result = FixGenerator(TextLLM(payload(confidence=confidence))).propose('goal', 'context')
    assert result.status == 'fix_proposed'
    assert result.confidence == expected


@pytest.mark.parametrize('diff', ['', '\n\r', '  '])
def test_empty_diff_is_a_valid_no_change_response(diff, fake_validator):
    result = FixGenerator(TextLLM(payload(diff=diff, explanation='No patch justified'))).propose('goal','context')
    assert result.status == 'no_changes'
    assert result.is_valid and result.diff == '' and result.validation_error == ''
    assert result.explanation == 'No patch justified'
    fake_validator.assert_not_called()
