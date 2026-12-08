"""Failure-safe dispatch and aggregation for trusted validation check implementations.

The dispatcher does not execute target source or enforce in-process timeouts.
External-tool adapters must enforce their own process deadlines and limits.
"""
from pathlib import Path
from subprocess import TimeoutExpired
from time import perf_counter

from backend.agent.validation_models import CheckResult


class CheckUnavailable(Exception):
    """A required analysis tool or environment is unavailable."""


def run_checks(checks: tuple, root: Path, changed: tuple, *, baselines=None) -> tuple[CheckResult, ...]:
    results = []
    for check in checks:
        start = perf_counter()
        try:
            differential = getattr(check, "run_with_baseline", None)
            if baselines and callable(differential):
                result = differential(root, changed, baselines)
            else:
                result = check.run(root, changed)
            if not isinstance(result, CheckResult) or result.name != check.name:
                raise ValueError("Invalid validation check result")
        except (TimeoutError, TimeoutExpired):
            result = CheckResult(name=check.name, status="timeout", message="Check exceeded its deadline.",
                                 duration_ms=(perf_counter() - start) * 1000)
        except CheckUnavailable:
            result = CheckResult(name=check.name, status="unavailable", message="Required analysis tool is unavailable.",
                                 duration_ms=(perf_counter() - start) * 1000)
        except Exception as exc:
            # Do not echo arbitrary exception text: it can include paths or secrets.
            result = CheckResult(name=check.name, status="error", message=f"Check could not complete ({type(exc).__name__}).",
                                 duration_ms=(perf_counter() - start) * 1000)
        results.append(result)
    return tuple(results)


def aggregate_checks(results: tuple[CheckResult, ...]) -> tuple[bool, float]:
    required = [result for result in results if not result.skipped]
    if not required:
        return False, 0.0
    passed_count = sum(result.passed for result in required)
    return passed_count == len(required), passed_count / len(required)
