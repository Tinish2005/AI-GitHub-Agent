"""Loop 3: distinguish a valid response from a patch safe to validate/publish."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend.agent.executor import (
    FIX_PROPOSAL_KEY, VALIDATION_RESULT_KEY, PATCH_MARKER,
    GenerateExecutor, ValidateExecutor, DraftPRExecutor, StepContext, StepSkipped,
)
from backend.agent.fix_generator import FixGenerator, proposal_from_reviewed
from backend.agent.fix_models import MAX_DIFF_CHARS, FixProposal, ReviewedProposal
from backend.agent.models import PlanStep, StepKind
from backend.agent.validation_checks import SyntaxCheck
from backend.agent.validation_pipeline import ValidationPipeline
from backend.config import Settings, get_settings
from backend.main import app, get_fix_generator, get_validation_pipeline, get_draft_pr_service
from backend.mcp.tools import make_propose_fix_tool, make_validate_fix_tool, make_draft_pr_tool


EXPLANATION = 'No patch is justified by the supplied context.'
VALID = '--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-a\n+b'


def generator(diff=''):
    llm = Mock(spec=['model', 'complete'])
    llm.model = 'offline'
    llm.complete.return_value = json.dumps({'explanation': EXPLANATION, 'diff': diff, 'confidence': .8})
    return FixGenerator(llm)


def proposal(diff='', valid=True):
    return FixProposal(goal='goal', explanation=EXPLANATION, diff=diff, model='offline',
                       confidence=.8, is_valid=valid, validation_error='' if valid else 'bad diff')


def ctx(kind, prior=None):
    return StepContext(goal='goal', step=PlanStep(id=1, kind=kind, description='test'),
                       prior_outputs=prior if prior is not None else {})


@pytest.mark.parametrize('diff', ['', '   ', '\n\r'])
def test_empty_diff_is_no_change_without_parsing(diff, monkeypatch):
    check = Mock(side_effect=AssertionError('must not parse empty diff'))
    monkeypatch.setattr(FixGenerator, '_validate_diff', check)
    p = generator(diff).propose('goal', 'context')
    assert p.status == 'no_changes' and p.is_valid
    assert p.diff == '' and p.hunks == () and p.validation_error == ''
    assert p.explanation == EXPLANATION
    check.assert_not_called()


@pytest.mark.parametrize('diff', ['', '   '])
def test_pipeline_no_patch_never_parses_or_creates_sandbox(diff, monkeypatch):
    pipe = ValidationPipeline(checks=(SyntaxCheck(),), snapshot_provider=Mock())
    parse, sandbox = Mock(), Mock()
    monkeypatch.setattr(pipe, '_parse_targets', parse)
    monkeypatch.setattr(pipe, '_make_sandbox', sandbox)
    result = pipe.validate(proposal(diff))
    assert not result.passed and result.score == 0 and result.checks == ()
    assert 'nothing to validate' in result.error
    parse.assert_not_called(); sandbox.assert_not_called(); pipe.snapshot_provider.fetch.assert_not_called()


def test_zero_parsed_targets_cannot_pass_validation(monkeypatch):
    pipe = ValidationPipeline(checks=(SyntaxCheck(),))
    monkeypatch.setattr(pipe, '_parse_targets', Mock(return_value=[]))
    sandbox = Mock()
    monkeypatch.setattr(pipe, '_make_sandbox', sandbox)
    result = pipe.validate(proposal('garbage'))
    assert not result.passed and result.score == 0 and 'no file changes' in result.error
    sandbox.assert_not_called()


def test_generate_executor_has_no_patch_section_and_clears_stale_validation():
    context = ctx(StepKind.GENERATE, {VALIDATION_RESULT_KEY: object()})
    out = GenerateExecutor(generator()).run(context)
    assert 'status=no_changes' in out and EXPLANATION in out and PATCH_MARKER not in out
    assert context.prior_outputs[FIX_PROPOSAL_KEY].status == 'no_changes'
    assert VALIDATION_RESULT_KEY not in context.prior_outputs


def test_invalid_executor_does_not_show_patch():
    gen = Mock(); gen.propose.return_value = proposal('garbage', False)
    out = GenerateExecutor(gen).run(ctx(StepKind.GENERATE))
    assert 'status=invalid_response' in out and 'Validation error' in out and PATCH_MARKER not in out


def test_validate_executor_skips_no_change_and_clears_stale_validation():
    pipe = Mock()
    context = ctx(StepKind.VALIDATE, {FIX_PROPOSAL_KEY: proposal(), VALIDATION_RESULT_KEY: object()})
    with pytest.raises(StepSkipped, match='nothing to validate'):
        ValidateExecutor(pipe).run(context)
    pipe.validate.assert_not_called()
    assert VALIDATION_RESULT_KEY not in context.prior_outputs


@pytest.mark.parametrize('p', [proposal(), proposal('garbage', False)])
def test_pr_executor_skips_without_valid_patch_even_with_stale_success(p):
    service = Mock()
    context = ctx(StepKind.DRAFT_PR, {FIX_PROPOSAL_KEY: p, VALIDATION_RESULT_KEY: SimpleNamespace(passed=True, score=1)})
    with pytest.raises(StepSkipped, match='No valid patch'):
        DraftPRExecutor(service, owner='o', repo='r').run(context)
    service.create.assert_not_called()


def test_mcp_propose_no_changes_is_not_a_valid_diff():
    out = make_propose_fix_tool(generator()).execute({'goal': 'goal'})
    assert 'Status: no_changes' in out and 'Valid diff: False' in out
    assert EXPLANATION in out and '\nDiff:\n' not in out


def test_mcp_validate_skips_no_changes():
    validator = Mock()
    out = make_validate_fix_tool(generator(), validator).execute({'goal': 'goal'})
    assert 'Validation skipped' in out and EXPLANATION in out
    validator.validate.assert_not_called()


@pytest.mark.parametrize('p', [proposal(), proposal('garbage', False)])
def test_mcp_pr_skips_no_change_and_invalid(p):
    gen, validator, service = Mock(), Mock(), Mock()
    gen.propose.return_value = p
    out = make_draft_pr_tool(gen, validator, service).execute({'goal':'goal','owner':'o','repo':'r'})
    assert 'created: False' in out
    validator.validate.assert_not_called(); service.create.assert_not_called()


@pytest.fixture
def api():
    validator, service = Mock(), Mock()
    old = dict(app.dependency_overrides)
    app.dependency_overrides.update({
        get_fix_generator: lambda: generator(),
        get_validation_pipeline: lambda: validator,
        get_draft_pr_service: lambda: service,
        get_settings: lambda: Settings(_env_file=None, allow_regenerated_pr=True),
    })
    try:
        yield TestClient(app), validator, service
    finally:
        app.dependency_overrides.clear(); app.dependency_overrides.update(old)


def test_propose_api_serializes_no_change(api):
    client, _, _ = api
    resp = client.post('/fix/propose', json={'goal':'goal','context':'code'})
    assert resp.status_code == 200
    assert resp.json()['status'] == 'no_changes' and resp.json()['diff'] == ''


def test_validate_api_skips_no_change(api):
    client, validator, _ = api
    resp = client.post('/fix/validate', json={'goal':'goal','context':'code'})
    assert resp.status_code == 200
    assert resp.json()['passed'] is False and 'nothing to validate' in resp.json()['error']
    assert resp.json()['diff_source'] == 'regenerated'
    validator.validate.assert_not_called()


@pytest.mark.parametrize('p', [proposal(), proposal('garbage', False)])
def test_pr_api_skips_without_patch(api, p):
    client, validator, service = api
    gen = Mock(); gen.propose.return_value = p
    app.dependency_overrides[get_fix_generator] = lambda: gen
    resp = client.post('/fix/pr', json={'goal':'goal','context':'code','owner':'o','repo':'r'})
    assert resp.status_code == 200
    body = resp.json()
    assert body['created'] is False and body['skipped_reason']
    assert body['diff_sha256'] == p.diff_sha256 and body['diff_source'] == 'regenerated'
    validator.validate.assert_not_called(); service.create.assert_not_called()


def test_oversize_diff_is_invalid_before_parsing():
    assert FixGenerator._validate_diff('x' * (MAX_DIFF_CHARS+1))[1] is False


class ParsedFile(list):
    """Test double for unidiff metadata; not a replacement for the real parser."""
    def __init__(self, source='a/app.py', target='b/app.py', added=1, removed=1, binary=False, info=(), hunks=True):
        super().__init__([object()] if hunks else [])
        self.source_file, self.target_file = source, target
        self.added, self.removed = added, removed
        self.is_binary_file, self.patch_info = binary, info
        self.is_added_file, self.is_removed_file = source == '/dev/null', target == '/dev/null'


@pytest.mark.parametrize('files,expected', [
    ([ParsedFile()], True),
    ([ParsedFile(source='/dev/null', added=1, removed=0)], True),
    ([ParsedFile(target='/dev/null', added=0, removed=1)], True),
    ([], False),
    ([ParsedFile(added=0, removed=0)], False),
    ([ParsedFile(hunks=False)], False),
    ([ParsedFile(binary=True)], False),
    ([ParsedFile(source='a/../escape.py',target='b/../escape.py')], False),
    ([ParsedFile(source='a/.git/config',target='b/.git/config')], False),
    ([ParsedFile(target='b/renamed.py')], False),
    ([ParsedFile(), ParsedFile()], False),
    ([ParsedFile(info=['new mode 100755\n'])], False),
    ([ParsedFile(info=['index 123..456 160000\n'])], False),
    ([ParsedFile(info=['new file mode 120000\n'])], False),
])
def test_diff_metadata_checks_with_parser_double(monkeypatch, files, expected):
    monkeypatch.setitem(sys.modules, 'unidiff', SimpleNamespace(PatchSet=lambda _: files))
    hunks, valid, error = FixGenerator._validate_diff(VALID)
    assert valid is expected
    assert bool(error) is not expected
    if expected:
        assert hunks[0].file_path == 'app.py'
    else:
        assert not hunks


@pytest.mark.parametrize('diff,expected', [
    (VALID, True),
    ('--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+x', True),
    ('--- a/app.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x', True),
    ('--- a/../bad.py\n+++ b/../bad.py\n@@ -1 +1 @@\n-x\n+y', False),
    ('--- a/app.py\n+++ b/other.py\n@@ -1 +1 @@\n-x\n+y', False),
    ('--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n same', False),
    ('--- a/app.py\n+++ b/app.py\n', False),
    ('not a patch', False),
])
def test_real_unidiff_validation_when_installed(diff, expected):
    pytest.importorskip('unidiff')
    assert FixGenerator._validate_diff(diff)[1] is expected
    reviewed = ReviewedProposal(goal='goal', explanation='e', diff=diff)
    assert proposal_from_reviewed(reviewed).is_valid is expected
