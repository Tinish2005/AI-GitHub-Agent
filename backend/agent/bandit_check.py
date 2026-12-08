"""Bounded read-only security analysis of changed Python source.

Only trusted analyzer code runs; repository source is supplied via stdin.
Neither raw diagnostics nor matched credential values enter the report.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from backend.agent.validation_models import CheckResult
from backend.agent.differential_validation import split_findings
from backend.agent.validation_runner import CheckUnavailable
from backend.github.repo_snapshot import safe_repo_path

# Deliberate narrow policy: credentials, unsafe execution/deserialization,
# shell injection, insecure TLS, and unsafe temporary file creation.
RULES = ("B105", "B106", "B107", "B301", "B307", "B501", "B506", "B601", "B602", "B604", "B108")
MAX_FILES = 20
MAX_FILE_BYTES = 1_000_000
MAX_OUTPUT_BYTES = 8_000_000
TIMEOUT_SECONDS = 20.0
LEVELS = frozenset(("LOW", "MEDIUM", "HIGH"))
# Format heuristics only; no network validation, entropy claims or raw values.
SECRET_PATTERNS = (
    ("SECRET_PRIVATE_KEY", re.compile(rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----")),
    ("SECRET_GITHUB_TOKEN", re.compile(rb"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{82})(?![A-Za-z0-9_])")),
    ("SECRET_AWS_ACCESS_KEY", re.compile(rb"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])")),
)


@dataclass(frozen=True)
class SecurityFinding:
    path: str
    code: str
    row: int
    severity: str
    confidence: str


def scan_secrets(rel: str, data: bytes) -> tuple[SecurityFinding, ...]:
    findings = []
    # Enumerate lines once (CRLF and LF have the same line locations).
    for row, line in enumerate(data.splitlines(), 1):
        for code, pattern in SECRET_PATTERNS:
            for _ in pattern.finditer(line):
                findings.append(SecurityFinding(rel, code, row, "HIGH", "MEDIUM"))
    return tuple(findings)


class BanditCheck:
    name = "security"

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
                raise ValueError("Security target outside workspace")
            if full.is_file() and (rel, full) not in paths:
                paths.append((rel, full))
        if not paths:
            return CheckResult(name=self.name, status="skipped",
                               message="No surviving Python files to scan for security issues.")
        if len(paths) > MAX_FILES:
            raise ValueError("Security file-count limit exceeded")
        if importlib.util.find_spec("bandit") is None:
            raise CheckUnavailable("Bandit is not installed")
        findings = []
        retained = 0
        for rel, full in paths:
            with full.open("rb") as source:
                data = source.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                raise ValueError("Security source-size limit exceeded")
            current_secrets = scan_secrets(rel, data)
            remaining = TIMEOUT_SECONDS - (perf_counter() - start)
            if remaining <= 0:
                raise TimeoutError("Security deadline exceeded")
            current = current_secrets + self.scan(rel, data, timeout=remaining)
            baseline = baselines.get(rel)
            if current and baseline is not None:
                original_secrets = scan_secrets(rel, baseline.data)
                remaining = TIMEOUT_SECONDS - (perf_counter() - start)
                if remaining <= 0:
                    raise TimeoutError("Security baseline deadline exceeded")
                original = original_secrets + self.scan(rel, baseline.data, timeout=remaining)
                current, count = split_findings(current, original, baseline,
                    identity=lambda f: (f.path, f.code, f.severity, f.confidence))
                retained += count
            findings.extend(current)
        duration = (perf_counter() - start) * 1000
        note = f" Pre-existing unchanged-line findings: {retained} (not counted)." if retained else ""
        if findings:
            examples = "; ".join(f"{ascii(f.path)[:180]}:{f.row} {f.code} ({f.severity}/{f.confidence})"
                                 for f in findings[:5])
            return CheckResult(name=self.name, status="failed", duration_ms=duration,
                               message=f"Security scan found {len(findings)} potential issue(s): {examples}"
                               + ("; additional findings omitted." if len(findings) > 5 else "") + note)
        return CheckResult(name=self.name, status="passed", duration_ms=duration,
                           message=f"Bandit and credential-pattern scan found no new selected issues in {len(paths)} Python file(s)." + note)

    @staticmethod
    def scan(rel: str, data: bytes, *, timeout: float) -> tuple[SecurityFinding, ...]:
        """Run the pinned CLI; reject incomplete or inconsistent reports."""
        command = [sys.executable, "-I", "-m", "bandit", "-q", "--ignore-nosec",
                   "-f", "json", "-t", ",".join(RULES), "-"]
        env = {key: value for key, value in os.environ.items()
               if key.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR"}}
        try:
            result = subprocess.run(command, input=data, capture_output=True,
                                    cwd=Path(__file__).resolve().parent, env=env,
                                    timeout=timeout, shell=False, check=False)
        except FileNotFoundError as exc:
            raise CheckUnavailable("Analyzer executable unavailable") from exc
        if result.returncode not in (0, 1) or len(result.stdout) > MAX_OUTPUT_BYTES:
            raise RuntimeError("Bandit execution or report limit failure")
        report = json.loads(result.stdout)
        if not isinstance(report, dict) or report.get("errors") != []:
            raise ValueError("Bandit scan incomplete")
        items = report.get("results")
        if not isinstance(items, list) or bool(items) != (result.returncode == 1):
            raise ValueError("Inconsistent Bandit report")
        # The JSON formatter reports the scanned stdin file in metrics.
        metrics = report.get("metrics")
        if not isinstance(metrics, dict) or not isinstance(metrics.get("<stdin>"), dict):
            raise ValueError("Bandit did not report a scanned source")
        findings = []
        for item in items:
            code, row = item["test_id"], item["line_number"]
            severity, confidence = item["issue_severity"], item["issue_confidence"]
            if code not in RULES or type(row) is not int or row < 1 or severity not in LEVELS or confidence not in LEVELS:
                raise ValueError("Invalid Bandit diagnostic")
            findings.append(SecurityFinding(rel, code, row, severity, confidence))
        return tuple(findings)
