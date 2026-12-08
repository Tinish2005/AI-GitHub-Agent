"""Tests for the Ruff adapter: mocked process contract and optional real CLI."""
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from backend.agent import ruff_check as mod
from backend.agent.ruff_check import RuffCheck
from backend.agent.validation_checks import default_checks
from backend.agent.validation_runner import run_checks, aggregate_checks


def _source(root, text="x = 1\n", name="app.py"):
    (root / name).write_bytes(text.encode("utf-8"))
    return name


def _report(code="F821", row=2, column=3):
    return {"code": code, "location": {"row": row, "column": column},
            "message": "untrusted diagnostic SECRET", "filename": "/private/path"}


def _mock(monkeypatch, output=(), rc=0):
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _: object())
    calls = []
    def fake(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, rc, json.dumps(list(output)).encode(), b"SECRET")
    monkeypatch.setattr(mod.subprocess, "run", fake)
    return calls


def _run(root, paths=("app.py",)):
    return run_checks((RuffCheck(),), root, paths)[0]


def test_default_suite_uses_ruff():
    assert isinstance(default_checks()[2], RuffCheck)


def test_clean_and_safe_invocation(tmp_path, monkeypatch):
    source = "raise RuntimeError('never execute')\n"
    _source(tmp_path, source)
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    monkeypatch.setenv("RUFF_OUTPUT_FORMAT", "text")
    calls = _mock(monkeypatch)
    assert _run(tmp_path).status == "passed"
    cmd, kw = calls[0]
    assert cmd[:4] == [mod.sys.executable, "-I", "-m", "ruff"]
    assert {"--isolated", "--no-cache", "--ignore-noqa", "--no-fix", "--output-format=json"} <= set(cmd)
    assert kw["input"] == source.encode() and kw["shell"] is False
    assert "GEMINI_API_KEY" not in kw["env"] and "RUFF_OUTPUT_FORMAT" not in kw["env"]
    assert kw["cwd"] != tmp_path and 0 < kw["timeout"] <= mod.TIMEOUT_SECONDS
    assert (tmp_path / "app.py").read_text() == source


@pytest.mark.parametrize("code", mod.RULES)
def test_findings_fail_with_safe_details(tmp_path, monkeypatch, code):
    _source(tmp_path)
    _mock(monkeypatch, [_report(code)], 1)
    result = _run(tmp_path)
    assert result.status == "failed" and code in result.message
    assert "app.py" in result.message and "2:3" in result.message
    assert "SECRET" not in result.message and "/private/path" not in result.message
    assert aggregate_checks((result,)) == (False, 0.0)


def test_only_changed_surviving_python_files(tmp_path, monkeypatch):
    _source(tmp_path)
    _source(tmp_path, name="other.py")
    _source(tmp_path, name="README.md")
    calls = _mock(monkeypatch)
    assert _run(tmp_path, ("app.py", "app.py", "deleted.py", "README.md")).passed
    assert len(calls) == 1
    assert "--stdin-filename=app.py" in calls[0][0]


def test_no_files_skips_before_tool_lookup(tmp_path, monkeypatch):
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _: pytest.fail("tool lookup"))
    assert _run(tmp_path, ("gone.py", "README.md")).status == "skipped"


def test_missing_tool_is_not_pass(tmp_path, monkeypatch):
    _source(tmp_path)
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _: None)
    assert _run(tmp_path).status == "unavailable"


@pytest.mark.parametrize("exc,status", [(subprocess.TimeoutExpired("ruff", 1), "timeout"),
                                        (FileNotFoundError(), "unavailable"),
                                        (OSError("secret"), "error")])
def test_tool_exceptions(tmp_path, monkeypatch, exc, status):
    _source(tmp_path)
    _mock(monkeypatch)
    def broken(*args, **kwargs):
        raise exc
    monkeypatch.setattr(mod.subprocess, "run", broken)
    result = _run(tmp_path)
    assert result.status == status and "secret" not in result.message


@pytest.mark.parametrize("rc,output", [(2, []), (1, []), (0, [_report()]),
                                       (1, [_report("BAD")]), (1, [_report(row=0)])])
def test_invalid_reports_fail_closed(tmp_path, monkeypatch, rc, output):
    _source(tmp_path)
    _mock(monkeypatch, output, rc)
    assert _run(tmp_path).status == "error"


def test_malformed_json(tmp_path, monkeypatch):
    _source(tmp_path)
    _mock(monkeypatch)
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, b"not-json", b""))
    assert _run(tmp_path).status == "error"


def test_file_size_limit(tmp_path, monkeypatch):
    _source(tmp_path, "x = 123\n")
    calls = _mock(monkeypatch)
    monkeypatch.setattr(mod, "MAX_FILE_BYTES", 4)
    assert _run(tmp_path).status == "error" and not calls


def test_file_count_limit(tmp_path, monkeypatch):
    _source(tmp_path)
    _source(tmp_path, name="other.py")
    calls = _mock(monkeypatch)
    monkeypatch.setattr(mod, "MAX_FILES", 1)
    assert _run(tmp_path, ("app.py", "other.py")).status == "error" and not calls


def test_unsafe_path_rejected(tmp_path, monkeypatch):
    calls = _mock(monkeypatch)
    assert _run(tmp_path, ("../outside.py",)).status == "error" and not calls


def test_deadline_exhausted(tmp_path, monkeypatch):
    _source(tmp_path)
    calls = _mock(monkeypatch)
    monkeypatch.setattr(mod, "TIMEOUT_SECONDS", 0)
    assert _run(tmp_path).status == "timeout" and not calls


def test_findings_are_bounded_in_message(tmp_path, monkeypatch):
    _source(tmp_path)
    _mock(monkeypatch, [_report(row=i) for i in range(1, 11)], 1)
    result = _run(tmp_path)
    assert "10 issue(s)" in result.message and result.message.count("F821") == 5


@pytest.mark.skipif(importlib.util.find_spec("ruff") is None, reason="Ruff not installed")
def test_real_ruff_cli(tmp_path):
    _source(tmp_path, "def f():\n    return missing_name\n")
    # An untrusted repository config cannot suppress our fixed rule policy.
    (tmp_path / "ruff.toml").write_text('[lint]\nignore = ["F821"]\n')
    assert _run(tmp_path).status == "failed"
    _source(tmp_path, "def f():\n    return 1\n")
    assert _run(tmp_path).status == "passed"


@pytest.mark.parametrize("has_findings", [False, True])
def test_default_pipeline_includes_lint_in_decision(tmp_path, monkeypatch, has_findings):
    from backend.agent.fix_models import FixProposal
    from backend.agent.validation_pipeline import ValidationPipeline

    _mock(monkeypatch, [_report()] if has_findings else [], int(has_findings))
    # Isolate the Ruff test from the newly integrated security analyzer.
    from backend.agent.bandit_check import BanditCheck
    monkeypatch.setattr(BanditCheck, "run", lambda self, root, paths: mod.CheckResult(name="security", status="passed", message="Mock security pass"))
    pipeline = ValidationPipeline(sandbox_parent=tmp_path)
    monkeypatch.setattr(pipeline, "_parse_targets", lambda diff: [object()])
    def apply(root: Path, targets, **kwargs):
        return (_source(root),)
    monkeypatch.setattr(pipeline, "_apply_patch", apply)
    result = pipeline.validate(FixProposal(goal="g", explanation="e", diff="placeholder diff",
                                           model="fake", confidence=0.9))
    assert result.passed is (not has_findings)
    assert result.coverage == 0.8
    assert result.score == (3 / 4 if has_findings else 1.0)
    assert result.checks[2].status == ("failed" if has_findings else "passed")
    assert not list(tmp_path.iterdir())
