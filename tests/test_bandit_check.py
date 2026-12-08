"""Security adapter contracts, credential redaction, and optional real CLI."""
import importlib.util
import json
import subprocess

import pytest

from backend.agent import bandit_check as mod
from backend.agent.bandit_check import BanditCheck, scan_secrets
from backend.agent.validation_checks import default_checks
from backend.agent.validation_runner import run_checks, aggregate_checks


def source(root, text="x = 1\n", name="app.py"):
    (root / name).write_bytes(text.encode("utf-8"))
    return name


def issue(code="B307", row=1, severity="MEDIUM", confidence="HIGH"):
    return dict(test_id=code, line_number=row, issue_severity=severity,
                issue_confidence=confidence, code="SECRET", issue_text="SECRET")


def report(items=(), errors=()):
    return {"results": list(items), "errors": list(errors), "metrics": {"_totals": {}, "<stdin>": {}}}


def mock_tool(monkeypatch, payload=None, rc=0):
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _: object())
    calls = []
    def fake(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, rc, json.dumps(report() if payload is None else payload).encode(), b"SECRET")
    monkeypatch.setattr(mod.subprocess, "run", fake)
    return calls


def run(root, paths=("app.py",)):
    return run_checks((BanditCheck(),), root, paths)[0]


def test_default_security_check():
    assert isinstance(default_checks()[4], BanditCheck)


def test_read_only_invocation(tmp_path, monkeypatch):
    text = "raise RuntimeError('never execute')\r\n"
    source(tmp_path, text)
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    calls = mock_tool(monkeypatch)
    assert run(tmp_path).passed
    command, kwargs = calls[0]
    assert command[:4] == [mod.sys.executable, "-I", "-m", "bandit"]
    assert command[-1] == "-" and "--ignore-nosec" in command and "-r" not in command
    assert kwargs["input"] == text.encode() and kwargs["shell"] is False
    assert "GEMINI_API_KEY" not in kwargs["env"] and "PYTHONPATH" not in kwargs["env"]
    assert kwargs["cwd"] != tmp_path and 0 < kwargs["timeout"] <= mod.TIMEOUT_SECONDS
    assert (tmp_path / "app.py").read_bytes() == text.encode()


@pytest.mark.parametrize("code", mod.RULES)
def test_findings_fail_and_redact(tmp_path, monkeypatch, code):
    source(tmp_path)
    mock_tool(monkeypatch, report([issue(code)]), 1)
    result = run(tmp_path)
    assert result.status == "failed" and code in result.message
    assert "SECRET" not in result.message and "app.py" in result.message
    assert aggregate_checks((result,)) == (False, 0.0)


@pytest.mark.parametrize("token,code", [
    ("ghp_" + "x" * 36, "SECRET_GITHUB_TOKEN"),
    ("github_pat_" + "x" * 82, "SECRET_GITHUB_TOKEN"),
    ("AKIA" + "X" * 16, "SECRET_AWS_ACCESS_KEY"),
    ("-----BEGIN PRIVATE KEY-----", "SECRET_PRIVATE_KEY"),
])
def test_credential_patterns_and_redaction(tmp_path, monkeypatch, token, code):
    text = "# example\r\nvalue = " + repr(token) + "\r\n"
    source(tmp_path, text)
    hits = scan_secrets("app.py", text.encode())
    assert len(hits) == 1 and hits[0].row == 2 and hits[0].code == code
    mock_tool(monkeypatch)
    result = run(tmp_path)
    assert result.status == "failed" and code in result.message and token not in result.message


def test_pattern_does_not_match_prefix_only():
    assert not scan_secrets("app.py", b"ghp_short AKIA github_pat_short")


def test_only_changed_surviving_python_files(tmp_path, monkeypatch):
    source(tmp_path)
    source(tmp_path, name="other.py")
    source(tmp_path, name="README.md")
    calls = mock_tool(monkeypatch)
    assert run(tmp_path, ("app.py", "app.py", "deleted.py", "README.md")).passed
    assert len(calls) == 1


def test_skip_before_tool_lookup(tmp_path, monkeypatch):
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _: pytest.fail("tool lookup"))
    assert run(tmp_path, ("gone.py", "README.md")).status == "skipped"


def test_missing_tool(tmp_path, monkeypatch):
    source(tmp_path)
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _: None)
    assert run(tmp_path).status == "unavailable"


@pytest.mark.parametrize("exc,status", [(subprocess.TimeoutExpired("bandit", 1), "timeout"),
                                      (FileNotFoundError(), "unavailable"), (OSError("secret"), "error")])
def test_tool_exceptions(tmp_path, monkeypatch, exc, status):
    source(tmp_path)
    mock_tool(monkeypatch)
    def broken(*a, **kw):
        raise exc
    monkeypatch.setattr(mod.subprocess, "run", broken)
    result = run(tmp_path)
    assert result.status == status and "secret" not in result.message


@pytest.mark.parametrize("rc,payload", [(2, report()), (1, report()), (0, report([issue()])),
    (0, report(errors=[{"reason": "syntax error"}])), (1, report([issue("BAD")])),
    (1, report([issue(row=0)])), (1, report([issue(severity="BAD")])),
    (0, {"errors": [], "results": [], "metrics": {"_totals": {}}}), (0, [])])
def test_invalid_report(tmp_path, monkeypatch, rc, payload):
    source(tmp_path)
    mock_tool(monkeypatch, payload, rc)
    assert run(tmp_path).status == "error"


def test_malformed_json(tmp_path, monkeypatch):
    source(tmp_path)
    mock_tool(monkeypatch)
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, b"not-json", b""))
    assert run(tmp_path).status == "error"


@pytest.mark.parametrize("limit,value,paths,status", [("MAX_FILE_BYTES", 1, ("app.py",), "error"),
    ("MAX_FILES", 1, ("app.py", "other.py"), "error"), ("TIMEOUT_SECONDS", 0, ("app.py",), "timeout")])
def test_limits(tmp_path, monkeypatch, limit, value, paths, status):
    source(tmp_path)
    source(tmp_path, name="other.py")
    calls = mock_tool(monkeypatch)
    monkeypatch.setattr(mod, limit, value)
    assert run(tmp_path, paths).status == status and not calls


def test_unsafe_path(tmp_path, monkeypatch):
    calls = mock_tool(monkeypatch)
    assert run(tmp_path, ("../outside.py",)).status == "error" and not calls


def test_bounded_report(tmp_path, monkeypatch):
    source(tmp_path)
    mock_tool(monkeypatch, report([issue(row=i) for i in range(1, 11)]), 1)
    result = run(tmp_path)
    assert "10 potential issue(s)" in result.message and result.message.count("B307") == 5


@pytest.mark.skipif(importlib.util.find_spec("bandit") is None, reason="Bandit not installed")
def test_real_bandit_cli(tmp_path):
    source(tmp_path, "def f(value):\n    return eval(value)  # nosec\n")
    (tmp_path / ".bandit").write_text("[bandit]\nskips = B307\n")
    result = run(tmp_path)
    assert result.status == "failed" and "B307" in result.message
    source(tmp_path, "def f(value):\n    return value\n")
    assert run(tmp_path).status == "passed"


@pytest.mark.parametrize("has_findings", [False, True])
def test_default_pipeline_includes_security(tmp_path, monkeypatch, has_findings):
    from backend.agent.fix_models import FixProposal
    from backend.agent.validation_pipeline import ValidationPipeline
    from backend.agent.ruff_check import RuffCheck
    monkeypatch.setattr(RuffCheck, "run", lambda self, root, paths: mod.CheckResult(name="lint", status="passed", message="Mock lint pass"))
    mock_tool(monkeypatch, report([issue()]) if has_findings else report(), int(has_findings))
    pipeline = ValidationPipeline(sandbox_parent=tmp_path)
    monkeypatch.setattr(pipeline, "_parse_targets", lambda diff: [object()])
    monkeypatch.setattr(pipeline, "_apply_patch", lambda root, targets, **kw: (source(root),))
    result = pipeline.validate(FixProposal(goal="g", explanation="e", diff="placeholder diff", model="fake", confidence=0.9))
    assert result.passed is (not has_findings)
    assert result.coverage == 0.8
    assert result.score == (0.75 if has_findings else 1.0)
    assert result.checks[4].status == ("failed" if has_findings else "passed")
    assert not list(tmp_path.iterdir())
