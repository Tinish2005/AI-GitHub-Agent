"""Local-only runtime demonstration with a closed set of trusted fixture code.

Not a sandbox for arbitrary Python. No caller-supplied code is executed, even
when it matches an approved fixture: the child receives only embedded constants.
Never register this check in the public API's default suite.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from backend.agent.validation_models import CheckResult
from backend.agent.validation_runner import CheckUnavailable

FIXTURE_PATH = "calculator.py"
ORIGINAL = "def divide(a, b):\n    return a / b\n"
GOOD = "def divide(a, b):\n    if b == 0:\n        raise ValueError('zero divisor')\n    return a / b\n"
BAD = "def divide(a, b):\n    if b == 0:\n        raise ValueError('zero divisor')\n    return a * b\n"
TRUSTED_VARIANTS = (ORIGINAL, GOOD, BAD)
TIMEOUT_SECONDS = 15.0
MAX_FIXTURE_BYTES = 4096
TEST_SOURCE = """
import pytest

@pytest.mark.parametrize('a,b,expected', [(6, 2, 3), (-6, 2, -3), (0, 2, 0)])
def test_division(a, b, expected):
    assert divide(a, b) == expected

def test_zero_divisor():
    with pytest.raises(ValueError):
        divide(6, 0)
"""


class TrustedFixtureTestCheck:
    """Validate only the fixed calculator fixture; explicit local opt-in required."""
    name = "tests"

    def __init__(self, *, enabled: bool = False):
        self.enabled = enabled is True

    def run(self, sandbox_root: Path, changed_files: tuple) -> CheckResult:
        start = perf_counter()
        if not self.enabled:
            return CheckResult(name=self.name, status="skipped", message="Trusted fixture runtime testing is disabled.")
        if changed_files != (FIXTURE_PATH,):
            return CheckResult(name=self.name, status="unavailable", message="Only the single trusted calculator fixture is supported.")
        root = sandbox_root.resolve()
        target = root / FIXTURE_PATH
        if target.is_symlink() or not target.is_file() or not target.resolve().is_relative_to(root):
            return CheckResult(name=self.name, status="unavailable", message="Trusted fixture file is missing or unsafe.")
        with target.open("rb") as source:
            data = source.read(MAX_FIXTURE_BYTES + 1)
        if len(data) > MAX_FIXTURE_BYTES:
            return CheckResult(name=self.name, status="unavailable", message="Fixture exceeds the size limit.")
        normalized = data.replace(b"\r\n", b"\n")
        # Exact allowlist, no AST-based claims of safety. Run the constant, not data.
        trusted = next((code for code in TRUSTED_VARIANTS if code.encode("utf-8") == normalized), None)
        if trusted is None:
            return CheckResult(name=self.name, status="unavailable", message="Fixture content is not an approved built-in variant; no code executed.")
        if importlib.util.find_spec("pytest") is None:
            raise CheckUnavailable("Pytest is not installed")
        with tempfile.TemporaryDirectory(prefix="trusted-runtime-") as directory:
            work = Path(directory)
            test = work / "test_trusted_fixture.py"
            test.write_bytes((trusted + "\n" + TEST_SOURCE).encode("utf-8"))
            config = work / "pytest.ini"
            config.write_bytes(b"[pytest]\n")
            env = {key: value for key, value in os.environ.items()
                   if key.upper() in {"SYSTEMROOT", "WINDIR"}}
            env.update({"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "TEMP": directory,
                        "TMP": directory, "TMPDIR": directory})
            command = [sys.executable, "-I", "-m", "pytest", "-q", "-c", str(config),
                       "--noconftest", "--import-mode=importlib", "-p", "no:cacheprovider", str(test)]
            try:
                result = subprocess.run(command, cwd=work, env=env, shell=False,
                                        capture_output=True, check=False, timeout=TIMEOUT_SECONDS)
            except FileNotFoundError as exc:
                raise CheckUnavailable("Trusted Python executable unavailable") from exc
        duration = (perf_counter() - start) * 1000
        if result.returncode == 0:
            return CheckResult(name=self.name, status="passed", duration_ms=duration,
                               message="All four built-in calculator behavior cases passed (trusted fixture only).")
        if result.returncode == 1:
            return CheckResult(name=self.name, status="failed", duration_ms=duration,
                               message="Built-in calculator behavior tests failed (trusted fixture only).")
        return CheckResult(name=self.name, status="error", duration_ms=duration,
                           message="Trusted fixture pytest did not complete normally.")
