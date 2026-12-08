"""Regression tests for outcome handling, coverage and failure-safe dispatch."""
from pathlib import Path
from subprocess import TimeoutExpired

import pytest
from pydantic import ValidationError

from backend.agent.fix_models import FixProposal
from backend.agent.validation_checks import NoOpCheck, SyntaxCheck, ImportCheck
from backend.agent.validation_models import CheckResult, ValidationResult
from backend.agent.validation_pipeline import ValidationPipeline
from backend.agent.validation_runner import CheckUnavailable, run_checks, aggregate_checks


@pytest.mark.parametrize("status", ["passed", "failed", "skipped", "timeout", "unavailable", "error"])
def test_status_flags_and_roundtrip(status):
    result = CheckResult(name="lint", status=status)
    assert result.passed is (status == "passed")
    assert result.skipped is (status == "skipped")
    assert CheckResult.model_validate_json(result.model_dump_json()) == result


def test_legacy_skipped_is_not_a_pass():
    result = CheckResult(name="lint", passed=True, skipped=True)
    assert result.status == "skipped" and not result.passed


@pytest.mark.parametrize("kwargs", [{"status": "timeout", "passed": True},
                                    {"status": "passed", "skipped": True},
                                    {"status": "unknown"}])
def test_contradictory_or_invalid_status_rejected(kwargs):
    with pytest.raises(ValidationError):
        CheckResult(name="lint", **kwargs)


@pytest.mark.parametrize("statuses,expected", [
    ([], (False, 0.0)), (["skipped"], (False, 0.0)),
    (["passed", "skipped"], (True, 1.0)),
    (["passed", "failed"], (False, 0.5)),
    (["passed", "timeout"], (False, 0.5)),
    (["passed", "unavailable"], (False, 0.5)),
    (["passed", "error"], (False, 0.5)),
])
def test_aggregate(statuses, expected):
    checks = tuple(CheckResult(name=str(i), status=s) for i,s in enumerate(statuses))
    assert aggregate_checks(checks) == expected


def test_coverage_distinguishes_skips_failures_and_errors():
    checks = tuple(CheckResult(name=str(i), status=s) for i,s in enumerate(
        ["passed", "failed", "skipped", "timeout", "unavailable", "error"]))
    result = ValidationResult(proposal_goal="g", checks=checks, planned_checks=6, passed=False, score=0.2)
    body = result.model_dump()
    assert body["coverage"] == pytest.approx(2/6)
    assert body["completed_checks"] == 2 and body["configured_checks"] == 6
    assert result.failed_check_names == ("1", "3", "4", "5")
    assert ValidationResult.model_validate_json(result.model_dump_json()).checks == checks


class BrokenCheck:
    name = "broken"
    def __init__(self, exc):
        self.exc = exc
    def run(self, root, changed):
        raise self.exc


@pytest.mark.parametrize("exc,status", [
    (TimeoutError("private detail"), "timeout"),
    (TimeoutExpired("private command", 1), "timeout"),
    (CheckUnavailable("private detail"), "unavailable"),
    (RuntimeError("private detail"), "error"),
])
def test_dispatch_continues_and_redacts_exception(tmp_path, exc, status):
    (tmp_path / "a.py").write_text("x = 1\n")
    results = run_checks((BrokenCheck(exc), SyntaxCheck()), tmp_path, ("a.py",))
    assert results[0].status == status and not results[0].passed
    assert "private" not in results[0].message
    assert results[0].duration_ms >= 0
    assert results[1].passed
    assert aggregate_checks(results) == (False, 0.5)


def test_dispatch_rejects_wrong_check_identity(tmp_path):
    class WrongCheck:
        name = "lint"
        def run(self, root, changed):
            return CheckResult(name="syntax", status="passed")
    assert run_checks((WrongCheck(),), tmp_path, ())[0].status == "error"


def test_deleted_python_is_not_counted_as_checked(tmp_path):
    for check in (SyntaxCheck(), ImportCheck()):
        assert check.run(tmp_path, ("deleted.py",)).status == "skipped"


def _proposal():
    return FixProposal(goal="g", explanation="e", diff="placeholder diff", model="fake", confidence=0.9)


@pytest.mark.parametrize("all_skipped", [True, False])
def test_pipeline_dispatch_and_cleanup_without_diff_dependency(tmp_path, monkeypatch, all_skipped):
    checks = (NoOpCheck("lint", "later"),) if all_skipped else (BrokenCheck(RuntimeError("secret")), SyntaxCheck())
    pipeline = ValidationPipeline(checks=checks, sandbox_parent=tmp_path)
    # Isolate this test from the existing diff-parser dependency, not the dispatch/cleanup.
    monkeypatch.setattr(pipeline, "_parse_targets", lambda diff: [object()])
    def apply(root: Path, targets, **kwargs):
        (root / "a.py").write_text("x = 1\n")
        return ("a.py",)
    monkeypatch.setattr(pipeline, "_apply_patch", apply)
    result = pipeline.validate(_proposal())
    assert not result.passed
    assert result.coverage == (0.0 if all_skipped else 0.5)
    assert result.score == (0.0 if all_skipped else 0.5)
    assert not list(tmp_path.iterdir())


def test_fatal_validation_reports_zero_coverage(tmp_path, monkeypatch):
    pipeline = ValidationPipeline(sandbox_parent=tmp_path)
    monkeypatch.setattr(pipeline, "_parse_targets", lambda diff: [])
    result = pipeline.validate(_proposal())
    assert not result.passed and result.coverage == 0
    assert result.configured_checks == 5 and result.completed_checks == 0
