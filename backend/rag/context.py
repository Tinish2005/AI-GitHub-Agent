"""
Context assembler.

Takes raw retrieval results from the vector store and prepares them
for the LLM:
    - Dedups by chunk_id.
    - Ranks by fused relevance when available, otherwise distance.
    - Fits complete chunks or explicitly marked, line-aligned excerpts
      within a strict character budget.
    - Renders a numbered, citation-friendly context block.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from backend.indexing.vector_store import QueryResult, retrieval_order
from backend.indexing.retrieval_diversity import covered_fraction, source_span


DEFAULT_CONTEXT_BUDGET_CHARS: int = 6000
MAX_ADAPTIVE_CONTEXT_BUDGET_CHARS: int = 18000
CONTEXT_CHARS_PER_RESULT: int = 1200


def adaptive_context_budget(result_count: int) -> int:
    """Scale the Q&A budget with available results, within fixed bounds."""
    return min(MAX_ADAPTIVE_CONTEXT_BUDGET_CHARS,
               max(DEFAULT_CONTEXT_BUDGET_CHARS,
                   result_count * CONTEXT_CHARS_PER_RESULT))


@dataclass(frozen=True)
class AssembledContext:
    """The fully-prepared context block plus the chunks that were kept."""

    text: str
    kept: tuple[QueryResult, ...]
    used_chars: int


def assemble_context(
    results: list[QueryResult],
    *,
    budget_chars: int = DEFAULT_CONTEXT_BUDGET_CHARS,
) -> AssembledContext:
    """
    Build a single string of code chunks for the LLM, within the budget.

    Keep retrieval relevance order but reserve space for later results. Complete
    chunks are preferred; oversized chunks may be shortened to a marked
    prefix with an accurate citation range. Skip chunks that cannot fit.
    Headers, fences and separators all count toward `budget_chars`.
    """
    if budget_chars < 1:
        raise ValueError("budget_chars must be >= 1.")

    deduped: list[QueryResult] = []
    seen: set[str] = set()
    for r in sorted(results, key=retrieval_order):
        if r.chunk_id in seen:
            continue
        seen.add(r.chunk_id)
        deduped.append(r)

    blocks: list[str] = []
    kept: list[QueryResult] = []
    used = 0
    kept_spans = []
    for pos, r in enumerate(deduped):
        span = source_span(r.document, r.metadata or {})
        if any(covered_fraction(span, previous) == 1.0 for previous in kept_spans):
            continue
        index = len(kept) + 1
        separator = 2 if kept else 0
        remaining = budget_chars - used - separator
        if remaining <= 0:
            break

        # Reserve a fair share for later candidates, but return unused space
        # from small chunks to the current one. Never stop at a single miss.
        share = remaining // (len(deduped) - pos)
        reserved = sum(
            min(share, len(_render_block(index + offset, other)) + 2)
            for offset, other in enumerate(deduped[pos + 1:], start=1)
        )
        fitted = _fit_block(index, r, remaining - reserved)
        if fitted is None:
            continue
        result, block = fitted
        blocks.append(block)
        kept.append(result)
        kept_spans.append(source_span(result.document, result.metadata or {}))
        used += separator + len(block)

    # A tiny budget may make every reserved share too small. If possible,
    # salvage one result in relevance order without exceeding the limit.
    if not kept:
        for r in deduped:
            fitted = _fit_block(1, r, budget_chars)
            if fitted is not None:
                result, block = fitted
                kept.append(result)
                blocks.append(block)
                used = len(block)
                break

    # Return any unused budget from skipped/redundant candidates to retained
    # excerpts. Expand only the original prefix, never change its start line.
    originals = {r.chunk_id: r for r in deduped}
    for i, result in enumerate(kept):
        remaining = budget_chars - used
        if remaining <= 0:
            break
        original = originals[result.chunk_id]
        if original is result:
            continue
        fitted = _fit_block(i + 1, original, len(blocks[i]) + remaining)
        if fitted is not None:
            expanded, block = fitted
            # A larger prefix must not swallow another retained citation.
            expanded_span = source_span(expanded.document, expanded.metadata or {})
            if any(j != i and covered_fraction(source_span(other.document, other.metadata or {}),
                                                expanded_span) == 1.0
                   for j, other in enumerate(kept)):
                continue
            used += len(block) - len(blocks[i])
            kept[i], blocks[i] = expanded, block

    return AssembledContext(
        text="\n\n".join(blocks),
        kept=tuple(kept),
        used_chars=used,
    )


def _fit_block(index: int, r: QueryResult, allowance: int) -> tuple[QueryResult, str] | None:
    """Fit a full block or a truthful prefix, never cutting a source line."""
    block = _render_block(index, r)
    if len(block) <= allowance:
        return r, block

    lines = r.document.rstrip().split("\n")
    meta = r.metadata or {}
    try:
        start, end = int(meta["start_line"]), int(meta["end_line"])
    except (KeyError, TypeError, ValueError):
        return None
    # Do not invent excerpt coordinates for incomplete/inconsistent metadata.
    if start < 1 or end - start + 1 != len(lines):
        return None

    best = None
    for count, line in enumerate(lines[:-1], start=1):
        if not line.strip():
            continue
        excerpt = replace(
            r,
            document="\n".join(lines[:count]),
            metadata={**meta, "end_line": str(start + count - 1)},
        )
        block = _render_block(index, excerpt) + "\n(excerpt: remaining source lines omitted)"
        if len(block) > allowance:
            break
        best = (excerpt, block)
    return best


def _render_block(index: int, r: QueryResult) -> str:
    """Render one retrieved chunk as a citation-numbered code block."""
    meta = r.metadata or {}
    qname = meta.get("qualified_name", "<unknown>")
    fpath = meta.get("file_path", "<unknown>")
    start = meta.get("start_line", "?")
    end = meta.get("end_line", "?")
    fragment = " [source section]" if meta.get("is_fragment") == "true" else ""
    return (
        f"[{index}] {qname}{fragment}  ({fpath}:{start}-{end})\n"
        f"```\n{r.document.rstrip()}\n```"
    )