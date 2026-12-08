"""Baseline comparison tests, independent of optional external analyzers."""
from types import SimpleNamespace

import pytest

from backend.agent.differential_validation import SourceBaseline, split_findings
from backend.agent.ruff_check import RuffCheck, LintFinding
from backend.agent.bandit_check import BanditCheck, SecurityFinding
from backend.agent.validation_pipeline import ValidationPipeline
from backend.agent.validation_runner import run_checks, CheckUnavailable
from backend.agent.fix_models import FixProposal


def lint(row, code="F821", column=1, path="app.py"):
    return LintFinding(path, code, row, column)


def identity(f):
    return f.path, f.code, f.column


def test_shifted_finding_matches_exact_line():
    baseline = SourceBaseline(b"x\n", ((3, 1, 1),))
    assert split_findings([lint(3)], [lint(1)], baseline, identity=identity) == ((), 1)


@pytest.mark.parametrize("new", [lint(1), lint(3, "F401"), lint(3, column=2), lint(3, path="other.py")])
def test_nonmatching_findings_are_new(new):
    baseline = SourceBaseline(b"x\n", ((3, 1, 1),))
    assert split_findings([new], [lint(1)], baseline, identity=identity) == ((new,), 0)


def test_multiplicity_and_replacement_not_masked():
    baseline = SourceBaseline(b"x\n", ((3, 1, 1),))
    current = (lint(3), lint(3), lint(2))
    assert split_findings(current, [lint(1)], baseline, identity=identity) == ((lint(3), lint(2)), 1)


class Hunk(list):
    def __init__(self, rows, start):
        super().__init__(SimpleNamespace(value=text, is_context=kind==" ", is_added=kind=="+", is_removed=kind=="-") for kind, text in rows)
        self.source_start = start
        self.source_length = sum(line.is_context or line.is_removed for line in self)


class PatchedFile(list):
    is_added_file = False
    is_removed_file = False


def patch(*hunks):
    return PatchedFile(hunks)


def test_applier_maps_shifted_hunk_context_and_tail(tmp_path):
    original = b"a = 0\r\nb = 1\r\nc = 2\r\nd = 3\r\n"
    (tmp_path / "app.py").write_bytes(original)
    # Header incorrectly predicts the first line; strict applier locates b instead.
    file = patch(Hunk([(" ", "b = 1\n"), ("+", "z = 9\n"), ("-", "c = 2\n"), ("+", "c = 2\n")], 1))
    baselines = {}
    p = ValidationPipeline(checks=(RuffCheck(),))
    assert p._apply_patch(tmp_path, [(file, "app.py")], strict_missing=True, baselines=baselines) == ("app.py",)
    b = baselines["app.py"]
    assert b.data == original
    assert [b.old_row(i) for i in range(1, 7)] == [1, 2, None, None, 4, None]
    assert (tmp_path / "app.py").read_text() == "a = 0\nb = 1\nz = 9\nc = 2\nd = 3\n"


def test_multiple_hunks_and_deletion(tmp_path):
    (tmp_path / "app.py").write_bytes(b"a\nb\nc\nd\ne\n")
    file = patch(Hunk([("-", "b\n")], 2), Hunk([(" ", "d\n"), ("+", "x\n")], 4))
    b = {}
    ValidationPipeline(checks=(RuffCheck(),))._apply_patch(tmp_path, [(file, "app.py")], strict_missing=True, baselines=b)
    assert [b["app.py"].old_row(i) for i in range(1, 6)] == [1, 3, 4, None, 5]


def test_no_baseline_for_new_file(tmp_path):
    file = patch(Hunk([("+", "x\n")], 0))
    file.is_added_file = True
    b = {}
    ValidationPipeline(checks=(RuffCheck(),))._apply_patch(tmp_path, [(file, "app.py")], strict_missing=True, baselines=b)
    assert b == {}


def test_duplicate_target_disables_baseline(tmp_path):
    (tmp_path / "app.py").write_bytes(b"a\n")
    b = {}
    first = patch(Hunk([("-", "a\n"), ("+", "b\n")], 1))
    second = patch(Hunk([("-", "b\n"), ("+", "c\n")], 1))
    ValidationPipeline(checks=(RuffCheck(),))._apply_patch(tmp_path, [(first, "app.py"), (second, "app.py")], strict_missing=True, baselines=b)
    assert b == {}


def configure(monkeypatch, check, scanner):
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(check, "scan", staticmethod(scanner))


@pytest.mark.parametrize("has_new", [False, True])
def test_ruff_baseline_and_new_findings(tmp_path, monkeypatch, has_new):
    original = b"return_missing = missing\n"
    updated = b"# insert\n" + original + (b"other = missing\n" if has_new else b"")
    (tmp_path / "app.py").write_bytes(updated)
    calls = []
    def scan(rel, data, *, timeout):
        calls.append((data, timeout))
        if data == original:
            return (lint(1),)
        return (lint(2), lint(3)) if has_new else (lint(2),)
    configure(monkeypatch, RuffCheck, scan)
    b = {"app.py": SourceBaseline(original, ((2, 1, 1),))}
    result = run_checks((RuffCheck(),), tmp_path, ("app.py",), baselines=b)[0]
    assert result.passed is not has_new
    assert "Pre-existing unchanged-line findings: 1" in result.message
    assert [x[0] for x in calls] == [updated, original]
    assert 0 < calls[1][1] <= calls[0][1]


def test_clean_current_skips_original_scan(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_bytes(b"x = 1\n")
    calls = []
    def scan(rel, data, *, timeout):
        calls.append(data)
        return ()
    configure(monkeypatch, RuffCheck, scan)
    result = run_checks((RuffCheck(),), tmp_path, ("app.py",), baselines={"app.py": SourceBaseline(b"bad\n", ())})[0]
    assert result.passed and calls == [b"x = 1\n"]


@pytest.mark.parametrize("exception,status", [(TimeoutError(), "timeout"), (CheckUnavailable(), "unavailable"), (ValueError("secret"), "error")])
def test_baseline_tool_failure_never_passes(tmp_path, monkeypatch, exception, status):
    (tmp_path / "app.py").write_bytes(b"new\n")
    def scan(rel, data, *, timeout):
        if data == b"old\n":
            raise exception
        return (lint(1),)
    configure(monkeypatch, RuffCheck, scan)
    result = run_checks((RuffCheck(),), tmp_path, ("app.py",), baselines={"app.py": SourceBaseline(b"old\n", ())})[0]
    assert result.status == status and not result.passed and "secret" not in result.message


@pytest.mark.parametrize("severity,confidence,passed", [("LOW", "MEDIUM", True), ("HIGH", "MEDIUM", False), ("LOW", "HIGH", False)])
def test_security_severity_and_confidence_changes(tmp_path, monkeypatch, severity, confidence, passed):
    old = b"x = eval(value)\n"
    (tmp_path / "app.py").write_bytes(b"# note\n" + old)
    def scan(rel, data, *, timeout):
        return (SecurityFinding(rel, "B307", 1, "LOW", "MEDIUM"),) if data == old else (SecurityFinding(rel, "B307", 2, severity, confidence),)
    configure(monkeypatch, BanditCheck, scan)
    result = run_checks((BanditCheck(),), tmp_path, ("app.py",), baselines={"app.py": SourceBaseline(old, ((2, 1, 1),))})[0]
    assert result.passed is passed


def test_new_secret_on_changed_line_is_not_suppressed(tmp_path, monkeypatch):
    old_token = "ghp_" + "a" * 36
    new_token = "ghp_" + "b" * 36
    old = f"value = '{old_token}'\n".encode()
    (tmp_path / "app.py").write_bytes(f"value = '{new_token}'\n".encode())
    configure(monkeypatch, BanditCheck, lambda *a, **kw: ())
    result = run_checks((BanditCheck(),), tmp_path, ("app.py",), baselines={"app.py": SourceBaseline(old, ())})[0]
    assert result.status == "failed" and "SECRET_GITHUB_TOKEN" in result.message
    assert old_token not in result.message and new_token not in result.message


def test_pipeline_forwards_actual_baseline_and_cleans_workspace(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    (base / "app.py").write_bytes(b"x = missing\n")
    file = patch(Hunk([("+", "# comment\n"), (" ", "x = missing\n")], 1))
    def scan(rel, data, *, timeout):
        return (lint(2 if data.startswith(b"#") else 1),)
    configure(monkeypatch, RuffCheck, scan)
    parent = tmp_path / "workspace"
    pipeline = ValidationPipeline(checks=(RuffCheck(),), base_root=base, sandbox_parent=parent)
    monkeypatch.setattr(pipeline, "_parse_targets", lambda _: [(file, "app.py")])
    result = pipeline.validate(FixProposal(goal="test", explanation="test", diff="placeholder", model="fake", confidence=0.9))
    assert result.passed and "Pre-existing unchanged-line findings: 1" in result.checks[0].message
    assert not list(parent.iterdir()) and (base / "app.py").read_bytes() == b"x = missing\n"


@pytest.mark.parametrize("tool,check,original,replacement,code", [
    ("ruff", RuffCheck, "    return missing\n", "    return another_missing\n", "F821"),
    ("bandit", BanditCheck, "    return eval(value)\n", "    return eval(value.strip())\n", "B307"),
])
@pytest.mark.parametrize("changed_line", [False, True])
def test_real_tool_and_patch_parser_baseline(tmp_path, tool, check, original, replacement, code, changed_line):
    import importlib.util
    if any(importlib.util.find_spec(name) is None for name in (tool, "unidiff")):
        pytest.skip("Real analyzer or unidiff not installed")
    base = tmp_path / "base"
    base.mkdir()
    (base / "app.py").write_bytes(("def f(value):\n" + original).encode())
    if changed_line:
        hunk = "@@ -1,2 +1,2 @@\n def f(value):\n-" + original + "+" + replacement
    else:
        hunk = "@@ -1,2 +1,3 @@\n+# note\n def f(value):\n " + original
    diff = "--- a/app.py\n+++ b/app.py\n" + hunk
    result = ValidationPipeline(checks=(check(),), base_root=base, sandbox_parent=tmp_path / "boxes").validate(
        FixProposal(goal="test", explanation="test", diff=diff, model="fake", confidence=0.9))
    assert result.passed is not changed_line, result
    if changed_line:
        assert code in result.checks[0].message
    else:
        assert "Pre-existing unchanged-line findings: 1" in result.checks[0].message
