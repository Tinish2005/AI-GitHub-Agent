"""Explicit local-only demonstration. Run: python scripts/check_trusted_runtime.py --enable-trusted-fixtures"""
from __future__ import annotations

import argparse
import difflib
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.agent.fix_models import FixProposal
from backend.agent.runtime_fixture_check import FIXTURE_PATH, ORIGINAL, GOOD, BAD, TrustedFixtureTestCheck
from backend.agent.validation_checks import default_checks
from backend.agent.validation_pipeline import ValidationPipeline


def run_demo() -> bool:
    checks = tuple(TrustedFixtureTestCheck(enabled=True) if c.name == "tests" else c for c in default_checks())
    with tempfile.TemporaryDirectory(prefix="runtime-demo-base-") as directory:
        root = Path(directory)
        (root / FIXTURE_PATH).write_bytes(ORIGINAL.encode("utf-8"))
        pipeline = ValidationPipeline(checks=checks, base_root=root)
        ok = True
        for label, candidate, expected in (("correct patch", GOOD, True), ("incorrect patch", BAD, False)):
            diff = "".join(difflib.unified_diff(ORIGINAL.splitlines(keepends=True), candidate.splitlines(keepends=True),
                                               fromfile=f"a/{FIXTURE_PATH}", tofile=f"b/{FIXTURE_PATH}"))
            proposal = FixProposal(goal=label, explanation=label, diff=diff, model="trusted-fixture", confidence=1.0)
            result = pipeline.validate(proposal)
            print(f"\n{label}: passed={result.passed}, coverage={result.coverage:.0%}")
            for check in result.checks:
                print(f"  {check.name}: {check.status} — {check.message}")
            if result.error:
                print(result.error)
            runtime = next((c for c in result.checks if c.name == "tests"), None)
            static_ok = len(result.checks) == 5 and all(c.passed for c in result.checks if c.name != "tests")
            case_ok = (not result.error and static_ok and runtime is not None and
                       runtime.status == ("passed" if expected else "failed") and result.passed is expected)
            ok = ok and case_ok
        return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enable-trusted-fixtures", action="store_true", help="Run the fixed built-in demonstration only.")
    args = parser.parse_args()
    if not args.enable_trusted_fixtures:
        print("Runtime testing disabled. Explicit --enable-trusted-fixtures required.")
        return 2
    ok = run_demo()
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
