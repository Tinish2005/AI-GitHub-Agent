"""Loop 2: safe local hunk-count repair, with no extra LLM calls."""
import json
import shutil
import subprocess
from unittest.mock import Mock

import pytest

from backend.agent.diff_repair import repair_hunk_counts
from backend.agent.fix_generator import FixGenerator, FixFailure, classify_failure, proposal_from_reviewed
from backend.agent.fix_models import FixHunk, ReviewedProposal, diff_fingerprint, MAX_DIFF_CHARS

PREFIX = '--- a/app.py\n+++ b/app.py\n'
BAD = PREFIX + '@@ -1,2 +1,2 @@\n def f():\n+    # added\n     return 1'
GOOD = BAD.replace('+1,2 @@', '+1,3 @@')
ERROR = 'Failed to parse diff: UnidiffParseError: Hunk is longer than expected'


@pytest.mark.parametrize('bad,good', [
    (BAD, GOOD),
    (BAD+'\n', GOOD+'\n'),
    (BAD.replace('\n','\r\n'), GOOD.replace('\n','\r\n')),
    (BAD.replace('@@\n','@@ function f\n'), GOOD.replace('@@\n','@@ function f\n')),
    (PREFIX+'@@ -1 +1 @@\n-a\n-b\n+c', PREFIX+'@@ -1,2 +1 @@\n-a\n-b\n+c'),
    (PREFIX+'@@ -1,1 +1,1 @@\n a\n \n+b', PREFIX+'@@ -1,2 +1,3 @@\n a\n \n+b'),
    (BAD+'\n@@ -10 +11 @@\n-x\n+y\n+z', GOOD+'\n@@ -10 +11,2 @@\n-x\n+y\n+z'),
])
def test_repair_preserves_all_non_header_text(bad,good):
    assert repair_hunk_counts(bad) == good
    assert repair_hunk_counts(good) is None


@pytest.mark.parametrize('diff', [
    '', 'not a patch', GOOD, BAD.replace('+1,2', '+1,5'),
    BAD.replace('-1,2','-1,3'),  # potentially truncated
    BAD+'\n--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n-x\n+y',
    BAD+'\n--- header-like removal\n+++ header-like addition',
    BAD+'\n\\ No newline at end of file', BAD+'\nprose', BAD+'\n\n+x',
    BAD.replace('--- a/app.py','--- /dev/null'),
    BAD.replace('+++ b/app.py','+++ /dev/null'),
    BAD.replace('@@ -1,2','@@ -0,2'),
    BAD+'\n@@ -1 +1 @@\n-a\n+b',
    BAD.replace('@@ -1,2','@@ -not-a-number'),
    'diff --git a/app.py b/app.py\n'+BAD,
    PREFIX+'@@ -1 +1 @@\n a\n b',
    BAD+'\x00', pytest.param("x"*(MAX_DIFF_CHARS+1), id="oversized-diff"),
])
def test_ambiguous_unsupported_or_valid_diff_is_unchanged(diff):
    assert repair_hunk_counts(diff) is None


def llm_for(diff=BAD):
    llm=Mock(spec=['model','complete'])
    llm.model='offline'
    llm.complete.return_value=json.dumps({'explanation':'fix','diff':diff,'confidence':.8})
    return llm


def test_generator_repairs_and_revalidates_once(monkeypatch):
    hunks=(FixHunk(file_path='app.py', added_lines=1, removed_lines=0),)
    validate=Mock(side_effect=[((),False,ERROR),(hunks,True,'')])
    monkeypatch.setattr(FixGenerator,'_validate_diff',staticmethod(validate))
    llm=llm_for()
    result=FixGenerator(llm).propose('goal','context')
    assert result.status=='fix_proposed' and result.diff==GOOD and result.hunks==hunks
    assert result.diff_sha256==diff_fingerprint(GOOD) and result.validation_error==''
    assert [c.args for c in validate.call_args_list]==[(BAD,),(GOOD,)]
    llm.complete.assert_called_once()


@pytest.mark.parametrize('error', ['Unsafe repository path: ../bad.py','File renames are not supported.', 'Diff exceeds the maximum supported size.'])
def test_failed_safety_revalidation_does_not_accept_patch(monkeypatch,error):
    validate=Mock(side_effect=[((),False,ERROR),((),False,error)])
    monkeypatch.setattr(FixGenerator,'_validate_diff',staticmethod(validate))
    result=FixGenerator(llm_for()).propose('goal','context')
    assert not result.is_valid and result.diff==BAD and result.validation_error==error
    assert classify_failure(result) is FixFailure.REJECTED
    assert validate.call_count==2


def test_failed_syntax_revalidation_keeps_original_after_bounded_retries(monkeypatch):
    validate=Mock(return_value=((),False,ERROR))
    monkeypatch.setattr(FixGenerator,'_validate_diff',staticmethod(validate))
    result=FixGenerator(llm_for()).propose('goal','context')
    assert not result.is_valid and result.diff==BAD and result.validation_error==ERROR
    assert validate.call_count==6


def test_non_hunk_error_never_repaired(monkeypatch):
    validate=Mock(return_value=((),False,'File renames are not supported.'))
    monkeypatch.setattr(FixGenerator,'_validate_diff',staticmethod(validate))
    assert not FixGenerator(llm_for()).propose('goal','context').is_valid
    validate.assert_called_once_with(BAD)


def test_reviewed_patch_remains_exact(monkeypatch):
    validate=Mock(return_value=((),False,ERROR))
    monkeypatch.setattr(FixGenerator,'_validate_diff',staticmethod(validate))
    result=proposal_from_reviewed(ReviewedProposal(goal='goal',explanation='fix',diff=BAD))
    assert not result.is_valid and result.diff==BAD
    validate.assert_called_once_with(BAD)


@pytest.mark.skipif(shutil.which('git') is None,reason='git not installed')
def test_git_applies_only_repaired_patch(tmp_path):
    (tmp_path/'app.py').write_text('def f():\n    return 1\n',encoding='utf-8')
    def apply(diff, *flags):
        return subprocess.run(['git','apply',*flags,'-'],input=(diff+'\n').encode(),cwd=tmp_path,capture_output=True)
    assert apply(BAD,'--check').returncode != 0
    assert apply(GOOD,'--check').returncode == 0
    assert apply(repair_hunk_counts(BAD)).returncode == 0
    assert (tmp_path/'app.py').read_text()=='def f():\n    # added\n    return 1\n'


def test_actual_unidiff_generation_and_repair():
    pytest.importorskip('unidiff')
    assert not FixGenerator._validate_diff(BAD)[1]
    llm=llm_for()
    result=FixGenerator(llm).propose('goal','context')
    assert result.is_valid and result.diff==GOOD and result.total_added==1
    llm.complete.assert_called_once()


def test_actual_unidiff_rejects_unsafe_path_after_repair():
    pytest.importorskip('unidiff')
    bad=BAD.replace('a/app.py','a/../app.py').replace('b/app.py','b/../app.py')
    result=FixGenerator(llm_for(bad)).propose('goal','context')
    assert not result.is_valid and result.diff==bad
    assert classify_failure(result) is FixFailure.REJECTED
