"""Read-only, bounded Ruff analysis of changed Python source.

The analyzer runs in the trusted interpreter, not the repository environment.
Repository files are passed as text on stdin; no repository code is imported.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from backend.agent.validation_models import CheckResult
from backend.agent.differential_validation import split_findings
from backend.agent.validation_runner import CheckUnavailable
from backend.github.repo_snapshot import safe_repo_path

RULES = ("F401", "F811", "F821", "F823", "F841")
MAX_FILES = 20
MAX_FILE_BYTES = 1_000_000
MAX_OUTPUT_BYTES = 8_000_000
TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True)
class LintFinding:
    path: str
    code: str
    row: int
    column: int


class RuffCheck:
    name = "lint"

    def run(self, sandbox_root: Path, changed_files: tuple) -> CheckResult:
        return self.run_with_baseline(sandbox_root, changed_files, {})

    def run_with_baseline(self, sandbox_root: Path, changed_files: tuple, baselines) -> CheckResult:
        start = perf_counter()
        root = sandbox_root.resolve()
        paths = []
        for raw in changed_files:
            rel = safe_repo_path(str(raw))
            if not rel.endswith(".py"):
                continue
            full = (root / rel).resolve()
            if not full.is_relative_to(root):
                raise ValueError("Lint target outside workspace")
            if full.is_file() and (rel, full) not in paths:
                paths.append((rel, full))
        if not paths:
            return CheckResult(name=self.name, status="skipped",
                               message="No surviving Python files to lint.")
        if len(paths) > MAX_FILES:
            return CheckResult(name=self.name, status="error",
                               message="Ruff file-count limit exceeded.")
        if importlib.util.find_spec("ruff") is None:
            raise CheckUnavailable("Ruff is not installed")
        findings = []
        retained = 0
        for rel, full in paths:
            with full.open("rb") as source:
                data = source.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                return CheckResult(name=self.name, status="error",
                                   message="Ruff source-size limit exceeded.")
            remaining = TIMEOUT_SECONDS - (perf_counter() - start)
            if remaining <= 0:
                raise TimeoutError("Ruff deadline exceeded")
            current = self.scan(rel, data, timeout=remaining)
            baseline = baselines.get(rel)
            if current and baseline is not None:
                remaining = TIMEOUT_SECONDS - (perf_counter() - start)
                if remaining <= 0:
                    raise TimeoutError("Ruff baseline deadline exceeded")
                original = self.scan(rel, baseline.data, timeout=remaining)
                current, count = split_findings(current, original, baseline,
                    identity=lambda f: (f.path, f.code, f.column))
                retained += count
            findings.extend(current)
        duration = (perf_counter() - start) * 1000
        note = f" Pre-existing unchanged-line findings: {retained} (not counted)." if retained else ""
        if findings:
            # Do not expose raw diagnostics, source text, or analyzer stderr.
            examples = "; ".join(
                f"{ascii(f.path)[:180]}:{f.row}:{f.column} {f.code}"
                for f in findings[:5]
            )
            return CheckResult(name=self.name, status="failed", duration_ms=duration,
                               message=f"Ruff found {len(findings)} issue(s): {examples}"
                               + ("; additional findings omitted." if len(findings) > 5 else "") + note)
        return CheckResult(name=self.name, status="passed", duration_ms=duration,
                           message=f"Ruff found no new selected-rule violations in {len(paths)} Python file(s)." + note)

    @staticmethod
    def scan(rel: str, data: bytes, *, timeout: float) -> tuple[LintFinding, ...]:
        """Return normalized diagnostics; a malformed report is a tool error."""
        # Use an isolated Python interpreter and a fixed working directory;
        # never use a repository executable, config, or shell command.
        command = [sys.executable, "-I", "-m", "ruff", "check", "--isolated",
                   "--no-cache", "--ignore-noqa", "--no-fix", "--output-format=json",
                   "--select=" + ",".join(RULES), "--stdin-filename=" + rel, "-"]
        # Retain only OS necessities, not API credentials or Ruff/Python overrides.
        env = {key: value for key, value in os.environ.items()
               if key.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR"}}
        try:
            result = subprocess.run(command, input=data, capture_output=True,
                                    cwd=Path(__file__).resolve().parent, env=env,
                                    timeout=timeout, shell=False, check=False)
        except FileNotFoundError as exc:
            raise CheckUnavailable("Analyzer executable unavailable") from exc
        if result.returncode not in (0, 1) or len(result.stdout) > MAX_OUTPUT_BYTES:
            raise RuntimeError("Ruff execution or report limit failure")
        report = json.loads(result.stdout)
        if not isinstance(report, list) or bool(report) != (result.returncode == 1):
            raise ValueError("Inconsistent Ruff report")
        findings = []
        for item in report:
            code = item["code"]
            if code not in (*RULES, "invalid-syntax"):
                raise ValueError("Unexpected Ruff diagnostic code")
            row, column = item["location"]["row"], item["location"]["column"]
            if type(row) is not int or type(column) is not int or min(row, column) < 1:
                raise ValueError("Invalid Ruff diagnostic location")
            findings.append(LintFinding(rel, code, row, column))
        return tuple(findings)
