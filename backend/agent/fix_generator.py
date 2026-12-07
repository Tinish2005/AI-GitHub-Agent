"""
FixGenerator service.

Takes a goal + retrieved context and asks an LLM to produce a unified
diff plus a short explanation, returned as a JSON object. We then
validate the diff via the `unidiff` library so downstream steps
(validation, PR creation) can trust the shape of the payload.

Design notes:
    - The LLM must return a JSON object with `explanation`, `diff`, and
      an optional `confidence`. Anything else is a hard error, exposed
      via `FixProposal.is_valid=False` and a filled `validation_error`.
    - `unidiff` gives us per-file stats for free.
    - We NEVER apply the diff here. Applying and testing belongs to
      a later stage. This module is purely "propose and describe".
"""

from __future__ import annotations

import json
import math

from backend.agent.fix_models import (
    MAX_DIFF_CHARS,
    FixHunk,
    FixProposal,
    ReviewedDiffError,
    ReviewedProposal,
    diff_fingerprint,
)
from backend.rag.llm import LLMClient
from backend.github.repo_snapshot import SnapshotError, safe_repo_path


FIX_SYSTEM_PROMPT: str = (
    "You are an expert software engineer producing minimal, well-scoped code fixes. "
    "Given a goal and code context, output a JSON object with EXACTLY these keys: "
    "'explanation' (string, plain English), 'diff' (string, a valid unified diff), "
    "and 'confidence' (float, 0.0 to 1.0). Return ONLY the JSON - no prose. "
    "Never invent bugs, code or file paths. If no patch is justified, explain why "
    "and return an empty diff. If context is insufficient, say so explicitly; "
    "do not claim the code is correct without evidence."
)


FIX_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "diff": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["explanation", "diff", "confidence"],
}


class FixGenerator:
    """Produces FixProposal objects from a goal and code context."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def propose(self, goal: str, context: str) -> FixProposal:
        """Ask the LLM for a fix, parse it, validate the diff."""
        if not goal or not goal.strip():
            raise ValueError("Goal must not be empty.")
        goal = goal.strip()

        user_prompt = self._build_user_prompt(goal, context)
        structured = getattr(self.llm, "complete_json", None)
        if callable(structured):
            response = structured(FIX_SYSTEM_PROMPT, user_prompt, schema=FIX_RESPONSE_SCHEMA)
        else:
            response = self.llm.complete(FIX_SYSTEM_PROMPT, user_prompt)
        parsed = self._parse_json(response)

        if parsed is None:
            return FixProposal(
                goal=goal,
                explanation="(LLM did not return valid JSON)",
                diff="(invalid response)",
                hunks=(),
                model=self.llm.model,
                confidence=0.0,
                is_valid=False,
                validation_error="Response was not valid JSON.",
            )

        raw_explanation = parsed.get("explanation")
        raw_diff = parsed.get("diff")
        explanation = raw_explanation.strip() if isinstance(raw_explanation, str) else ""
        # Preserve spaces in context lines, including a final blank context line.
        diff = raw_diff.strip("\r\n") if isinstance(raw_diff, str) else ""
        confidence = self._parse_confidence(parsed.get("confidence", 0.5))

        if not explanation or "diff" not in parsed or not isinstance(raw_diff, str):
            return FixProposal(
                goal=goal, explanation=explanation or "(missing)", diff="(missing)",
                hunks=(), model=self.llm.model, confidence=confidence, is_valid=False,
                validation_error="Response was missing 'explanation' or 'diff', or had invalid field types.",
            )

        # A well-formed response with an explicitly empty diff is not a patch.
        if not diff.strip():
            return FixProposal(
                goal=goal, explanation=explanation, diff="", hunks=(),
                model=self.llm.model, confidence=confidence, is_valid=True,
            )

        hunks, is_valid, err = self._validate_diff(diff)

        return FixProposal(
            goal=goal,
            explanation=explanation,
            diff=diff,
            hunks=hunks,
            model=self.llm.model,
            confidence=confidence,
            is_valid=is_valid,
            validation_error=err,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_user_prompt(goal: str, context: str) -> str:
        return (
            f"Goal: {goal}\n\n"
            f"Code context (retrieved chunks):\n{context if context.strip() else '(none)'}\n\n"
            "Produce the JSON object as described in the system prompt."
        )

    @staticmethod
    def _parse_json(text: str) -> dict | None:
        """Parse an object, retaining support for fenced and prose-wrapped JSON."""
        if not isinstance(text, str):
            return None
        text = text.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # Do not extract an object from a malformed JSON container.
            if text.startswith(("{", "[")):
                return None
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end < start:
                return None
            try:
                parsed = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None
        return parsed if isinstance(parsed, dict) else None

    @staticmethod
    def _parse_confidence(value: object) -> float:
        """Keep bad confidence values from crashing the Pydantic response."""
        if isinstance(value, bool):
            return 0.5
        try:
            confidence = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.5
        if not math.isfinite(confidence):
            return 0.5
        return max(0.0, min(1.0, confidence))

    @staticmethod
    def _validate_diff(diff_text: str) -> tuple:
        """Check patch shape, not applicability to the real repository."""
        if len(diff_text) > MAX_DIFF_CHARS:
            return (), False, "Diff exceeds the maximum supported size."
        try:
            from unidiff import PatchSet
        except ImportError:
            return (), False, "unidiff not installed - run pip install -r requirements.txt"

        try:
            patch = PatchSet(diff_text)
        except Exception as exc:
            return (), False, f"Failed to parse diff: {type(exc).__name__}: {exc}"

        if len(patch) == 0:
            return (), False, "Diff contains no file changes."

        hunks: list = []
        seen: set[str] = set()
        for patched_file in patch:
            if patched_file.is_binary_file:
                return (), False, "Binary file changes are not supported."
            try:
                source, target = (
                    None if raw == "/dev/null" else safe_repo_path(
                        raw[2:] if raw.startswith(("a/", "b/")) else raw
                    )
                    for raw in (patched_file.source_file, patched_file.target_file)
                )
            except SnapshotError as exc:
                return (), False, str(exc)
            if source is not None and target is not None and source != target:
                return (), False, "File renames are not supported."
            path = target or source
            if not path or path in seen:
                return (), False, "Diff has a missing or duplicate file path."
            seen.add(path)
            if not patched_file or not (patched_file.added or patched_file.removed):
                return (), False, "Diff contains a file without actual line changes."
            # Reject metadata-only and unsupported mode changes (e.g. submodules).
            for line in patched_file.patch_info or ():
                if line.startswith(("old mode ", "new mode ", "copy from ", "copy to ", "rename from ", "rename to ")):
                    return (), False, "File mode changes, copies and renames are not supported."
                fields = line.split()
                if ((line.startswith(("new file mode ", "deleted file mode ")) or
                     (line.startswith("index ") and len(fields) == 3)) and
                        fields[-1] in {"160000", "120000"}):
                    return (), False, "Submodule and symbolic link changes are not supported."
            hunks.append(
                FixHunk(
                    file_path=str(path),
                    is_new_file=bool(patched_file.is_added_file),
                    is_deleted_file=bool(patched_file.is_removed_file),
                    added_lines=int(patched_file.added),
                    removed_lines=int(patched_file.removed),
                )
            )
        return tuple(hunks), True, ""


def proposal_from_reviewed(reviewed: ReviewedProposal) -> FixProposal:
    """Rebuild a FixProposal from a diff the user reviewed.

    The diff is used exactly as sent. The server checks it again itself and does
    not trust any "valid" flag from the client. If the client sent a fingerprint
    that does not match the diff, the diff changed after review and is refused.
    """
    claimed = (reviewed.diff_sha256 or "").strip().lower()
    if claimed and claimed != diff_fingerprint(reviewed.diff):
        raise ReviewedDiffError(
            "The diff does not match its diff_sha256: it changed after it was reviewed."
        )
    hunks, is_valid, error = FixGenerator._validate_diff(reviewed.diff)
    return FixProposal(
        goal=reviewed.goal,
        explanation=reviewed.explanation,
        diff=reviewed.diff,
        hunks=hunks,
        model=reviewed.model,
        confidence=reviewed.confidence,
        is_valid=is_valid,
        validation_error=error,
    )
