"""Conservative source-overlap checks for retrieval and context assembly.

Compare actual source lines, not just symbol names or cosine similarity. Never
compare different repository snapshots or paths. Missing/inconsistent metadata
is not evidence of redundancy.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SourceSpan:
    scope: tuple[str, ...]
    name: str
    start: int
    end: int
    lines: tuple[str, ...]


def source_span(document: str, meta: dict[str, str]) -> SourceSpan | None:
    path = str(meta.get("file_path", "")).replace("\\", "/").removeprefix("./")
    if not path:
        return None
    try:
        start, end = int(meta["start_line"]), int(meta["end_line"])
    except (KeyError, TypeError, ValueError):
        return None
    lines = tuple(document.splitlines())
    if start < 1 or end - start + 1 != len(lines):
        return None
    scope = (str(meta.get("repo", "")).strip().lower(), path,
             str(meta.get("commit", "")), str(meta.get("ref", "")))
    return SourceSpan(scope, str(meta.get("qualified_name", "")), start, end, lines)


def covered_fraction(candidate: SourceSpan | None, previous: SourceSpan | None) -> float:
    """Fraction of candidate covered by identical source in one previous span."""
    if candidate is None or previous is None or candidate.scope != previous.scope:
        return 0.0
    # Equal coordinates with conflicting symbols are ambiguous metadata.
    if ((candidate.start, candidate.end) == (previous.start, previous.end)
            and candidate.name != previous.name):
        return 0.0
    start, end = max(candidate.start, previous.start), min(candidate.end, previous.end)
    if end < start:
        return 0.0
    left = candidate.lines[start-candidate.start:end-candidate.start+1]
    right = previous.lines[start-previous.start:end-previous.start+1]
    if left != right:
        return 0.0
    return len(left) / len(candidate.lines)


def diversify_ranked(ranked: Sequence[int], documents: Sequence[str],
                     metadatas: Sequence[dict[str, str]], k: int,
                     *, reserved: Sequence[int] = ()) -> list[int]:
    """Defer candidates >=80% covered by an already selected source span.

    Keep explicit-file representatives; fill spare slots with deferred hits if
    no distinct candidates remain. Preserve original relevance ordering.
    """
    order = list(dict.fromkeys(int(i) for i in ranked))
    selected = list(dict.fromkeys(int(i) for i in reserved))[:k]
    selected_set = set(selected)
    spans = [source_span(documents[i], metadatas[i]) for i in selected]
    deferred = []
    for i in order:
        if len(selected) >= k:
            break
        if i in selected_set:
            continue
        span = source_span(documents[i], metadatas[i])
        if any(covered_fraction(span, previous) >= 0.8 for previous in spans):
            deferred.append(i)
            continue
        selected.append(i)
        selected_set.add(i)
        spans.append(span)
    selected_set.update(deferred[:max(0, k - len(selected))])
    return [i for i in order if i in selected_set]
