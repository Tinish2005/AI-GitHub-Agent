"""Conservative repair of under-declared unified-diff hunk counts.

Only the count fields may change. Ambiguous or possibly truncated patches are
left alone; callers must run the full validator again before accepting output.
"""
from __future__ import annotations

import re

from backend.agent.fix_models import MAX_DIFF_CHARS


_HEADER = re.compile(r"@@ -([0-9]{1,10})(?:,([0-9]{1,10}))? \+([0-9]{1,10})(?:,([0-9]{1,10}))? @@([^\r\n]*)")


def repair_hunk_counts(diff: str) -> str | None:
    """Repair explicit undercounts in an unambiguous single-file text edit.

    Do not guess missing lines, move hunks, interpret metadata, or repair a
    possible truncated response (actual counts below declared counts). Reject
    ambiguous file-header-like body lines, new/deleted files and special markers.
    Preserve the original body and line endings byte-for-byte.
    """
    if not diff or len(diff) > MAX_DIFF_CHARS or "\x00" in diff:
        return None
    lines = diff.split("\n")
    limit = len(lines) - int(lines[-1] == "")

    def content(i: int) -> str:
        return lines[i].removesuffix("\r")

    if limit < 4 or not content(0).startswith("--- ") or not content(1).startswith("+++ "):
        return None
    if any(not content(i)[4:].strip() or content(i)[4:].strip() == "/dev/null" for i in (0, 1)):
        return None
    i = 2
    changed = False
    old_end = new_end = 0
    while i < limit:
        header = _HEADER.fullmatch(content(i))
        if header is None:
            return None
        old_start, old_count, new_start, new_count, suffix = header.groups()
        declared_old = int(old_count) if old_count is not None else 1
        declared_new = int(new_count) if new_count is not None else 1
        j = i + 1
        actual_old = actual_new = edits = 0
        while j < limit and not content(j).startswith("@@ "):
            line = content(j)
            if not line or line[0] not in " +-" or line.startswith(("--- ", "+++ ")):
                return None
            actual_old += line[0] in " -"
            actual_new += line[0] in " +"
            edits += line[0] in "-+"
            j += 1
        if not edits or actual_old < declared_old or actual_new < declared_new:
            return None
        a, b = int(old_start), int(new_start)
        # A zero-length range refers to the position after its starting line.
        a0, b0 = a - bool(actual_old), b - bool(actual_new)
        if a0 < old_end or b0 < new_end:
            return None
        old_end, new_end = a0 + actual_old, b0 + actual_new
        if (actual_old, actual_new) != (declared_old, declared_new):
            ending = "\r" if lines[i].endswith("\r") else ""
            # Preserve unchanged count fields, start positions and suffix.
            left = f",{actual_old}" if actual_old != declared_old else (f",{old_count}" if old_count is not None else "")
            right = f",{actual_new}" if actual_new != declared_new else (f",{new_count}" if new_count is not None else "")
            lines[i] = f"@@ -{old_start}{left} +{new_start}{right} @@{suffix}{ending}"
            changed = True
        i = j
    repaired = "\n".join(lines)
    return repaired if changed and len(repaired) <= MAX_DIFF_CHARS else None
