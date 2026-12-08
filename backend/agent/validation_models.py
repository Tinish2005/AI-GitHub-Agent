"""
Typed models for the validation pipeline.

A ValidationResult is what a validated FixProposal gets back:
per-check pass/fail, a top-level score, and a decision on whether
the fix is safe to hand to the draft-PR stage.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator


CheckStatus = Literal["passed", "failed", "skipped", "timeout", "unavailable", "error"]


class CheckResult(BaseModel):
    """The outcome of running a single ValidationCheck."""

    model_config = {"frozen": True}

    name: str = Field(min_length=1, description="Human-readable check name.")
    passed: bool = Field(description="True only when the check succeeded.")
    message: str = Field(default="", description="Detail line for humans / logs.")
    duration_ms: float = Field(ge=0.0, default=0.0, description="Wall-clock time in ms.")
    skipped: bool = Field(default=False, description="True when the check was intentionally skipped.")
    status: CheckStatus

    @model_validator(mode="before")
    @classmethod
    def _normalize_outcome(cls, value):
        if not isinstance(value, dict):
            return value
        data = dict(value)
        if "status" not in data:
            if data.get("skipped") is True:
                # Older callers represented a skip as passed=True, skipped=True.
                data.update(status="skipped", passed=False)
            elif data.get("passed") is True:
                data["status"] = "passed"
            elif data.get("passed") is False:
                data["status"] = "failed"
        elif data["status"] in ("passed", "failed", "skipped", "timeout", "unavailable", "error"):
            passed = data["status"] == "passed"
            skipped = data["status"] == "skipped"
            if ("passed" in data and data["passed"] is not passed) or (
                "skipped" in data and data["skipped"] is not skipped
            ):
                raise ValueError("Check status contradicts legacy outcome flags.")
            data.update(passed=passed, skipped=skipped)
        return data

    @property
    def marker(self) -> str:
        # Preserve the existing Execute/MCP output grammar.
        return "[skipped]" if self.skipped else ("[pass]" if self.passed else "[fail]")

    @property
    def report_message(self) -> str:
        if self.status in ("timeout", "unavailable", "error"):
            return f"{self.status}: {self.message}"
        return self.message


class RepoTarget(BaseModel):
    """Which GitHub repo (and branch, tag or commit) a patch should be checked against."""

    model_config = {"frozen": True}

    owner: str = Field(min_length=1)
    repo: str = Field(min_length=1)
    ref: str | None = Field(default=None, description="Branch, tag or commit. Default branch if empty.")


class ValidationResult(BaseModel):
    """Aggregate result of running the whole ValidationPipeline."""

    model_config = {"frozen": True}

    proposal_goal: str = Field(min_length=1, description="Goal of the FixProposal that was validated.")
    checks: tuple[CheckResult, ...] = Field(default_factory=tuple, description="Per-check results.")
    planned_checks: int = Field(default=0, ge=0, description="Number of configured checks, including ones not reached.")
    passed: bool = Field(description="True when at least one check passed and every non-skipped check passed.")
    score: float = Field(ge=0.0, le=1.0, description="Fraction of non-skipped checks that passed; zero when none ran.")
    error: str = Field(default="", description="Fatal error, if the pipeline aborted early.")
    base_commit: str = Field(default="", description="Commit SHA the patch was checked against, if any.")
    base_description: str = Field(default="", description="What the patch was checked against, in plain words.")
    diff_sha256: str = Field(default="", description="SHA-256 of the diff that was checked.")
    diff_source: str = Field(default="", description='"reviewed" (sent by the client) or "regenerated" (made by the server).')
    warning: str = Field(default="", description="Something the user should know about how this result was made.")

    @field_validator("score")
    @classmethod
    def _clamp_score(cls, v: float) -> float:
        if v < 0.0:
            return 0.0
        if v > 1.0:
            return 1.0
        return v

    @property
    def total_checks(self) -> int:
        return len(self.checks)

    @computed_field
    @property
    def configured_checks(self) -> int:
        return max(self.planned_checks, self.total_checks)

    @computed_field
    @property
    def completed_checks(self) -> int:
        return sum(c.status in ("passed", "failed") for c in self.checks)

    @computed_field
    @property
    def coverage(self) -> float:
        return self.completed_checks / self.configured_checks if self.configured_checks else 0.0

    @property
    def failed_check_names(self) -> tuple:
        return tuple(c.name for c in self.checks if not c.passed and not c.skipped)
