"""Unit tests for `backend.rag.context`."""

from __future__ import annotations

import pytest

from backend.indexing.vector_store import QueryResult
from backend.rag.context import assemble_context


def _result(chunk_id: str, distance: float, doc: str = "def foo():\n    pass") -> QueryResult:
    return QueryResult(
        chunk_id=chunk_id,
        document=doc,
        metadata={
            "qualified_name": f"mod.{chunk_id}",
            "file_path": "mod.py",
            "start_line": "1",
            "end_line": "2",
        },
        distance=distance,
    )


def test_assemble_orders_by_distance() -> None:
    out = assemble_context(
        [
            _result("c", 0.9),
            _result("a", 0.1),
            _result("b", 0.5),
        ]
    )
    ids = [r.chunk_id for r in out.kept]
    assert ids == ["a", "b", "c"]


def test_assemble_dedupes_by_chunk_id() -> None:
    out = assemble_context(
        [
            _result("a", 0.1),
            _result("a", 0.2),  # duplicate id
            _result("b", 0.3),
        ]
    )
    assert [r.chunk_id for r in out.kept] == ["a", "b"]


def test_assemble_respects_budget() -> None:
    big_doc = "x" * 1000
    out = assemble_context(
        [_result("a", 0.1, big_doc), _result("b", 0.2, big_doc), _result("c", 0.3, big_doc)],
        budget_chars=1500,
    )
    assert len(out.kept) >= 1
    assert out.used_chars == len(out.text) <= 1500


def test_assemble_returns_empty_when_budget_cannot_fit_header() -> None:
    """The character limit is strict even when no chunk can fit."""
    out = assemble_context([_result("a", 0.1, "x" * 5000)], budget_chars=10)
    assert out.kept == ()
    assert out.text == ""
    assert out.used_chars == 0


def test_assemble_handles_empty_input() -> None:
    out = assemble_context([])
    assert out.text == ""
    assert out.kept == ()
    assert out.used_chars == 0


def test_assemble_rejects_zero_budget() -> None:
    with pytest.raises(ValueError):
        assemble_context([], budget_chars=0)


def test_render_includes_citation_numbers() -> None:
    out = assemble_context([_result("a", 0.1), _result("b", 0.2)])
    assert "[1] mod.a" in out.text
    assert "[2] mod.b" in out.text


def _multiline(chunk_id: str, distance: float, count: int = 100) -> QueryResult:
    doc = "\n".join(f"    value_{i} = {i}" for i in range(count))
    return QueryResult(chunk_id, doc, {
        "qualified_name": f"mod.{chunk_id}", "file_path": f"{chunk_id}.py",
        "start_line": "21", "end_line": str(20 + count),
    }, distance)


def test_oversized_first_chunk_leaves_room_for_other_files() -> None:
    large = _multiline("large", 0.1, 500)
    small = _result("small", 0.2)
    out = assemble_context([large, small], budget_chars=400)
    assert [r.chunk_id for r in out.kept] == ["large", "small"]
    assert out.used_chars == len(out.text) <= 400
    assert "[2] mod.small" in out.text
    assert "excerpt: remaining source lines omitted" in out.text
    excerpt = out.kept[0]
    assert excerpt.document == "\n".join(large.document.split("\n")[:len(excerpt.document.split("\n"))])
    assert int(excerpt.metadata["end_line"]) == 20 + len(excerpt.document.split("\n"))
    assert f"large.py:21-{excerpt.metadata['end_line']}" in out.text
    assert large.metadata["end_line"] == "520"
    assert len(large.document.split("\n")) == 500
    assert out.kept[1] is small


def test_multiple_large_chunks_share_budget() -> None:
    items = [_multiline(str(i), i / 10, 500) for i in range(5)]
    out = assemble_context(items, budget_chars=6000)
    assert len(out.kept) == 5
    assert out.used_chars == len(out.text) <= 6000
    assert all(len(r.document) < len(original.document) for r, original in zip(out.kept, items))
    assert out.text.count("excerpt: remaining source lines omitted") == 5


def test_skips_unfittable_chunk_and_continues_with_contiguous_citations() -> None:
    bad = _result("bad", 0.1, "x" * 5000)
    out = assemble_context([bad, _result("b", 0.2), _result("c", 0.3)], budget_chars=300)
    assert [r.chunk_id for r in out.kept] == ["b", "c"]
    assert "[1] mod.b" in out.text and "[2] mod.c" in out.text
    assert "[3]" not in out.text
    assert out.used_chars == len(out.text) <= 300


def test_keeps_full_chunks_when_all_fit_and_counts_separators() -> None:
    items = [_multiline("a", 0.1, 5), _result("b", 0.2)]
    original = assemble_context(items)
    exact = assemble_context(items, budget_chars=len(original.text))
    assert exact.kept == tuple(items)
    assert exact.text == original.text
    assert exact.used_chars == len(exact.text)
    assert "excerpt:" not in exact.text
    smaller = assemble_context(items, budget_chars=len(original.text) - 1)
    assert smaller.used_chars == len(smaller.text) < len(original.text)


def test_inconsistent_line_metadata_is_not_used_to_invent_excerpt() -> None:
    bad = _result("bad", 0.1, "\n".join(["line"] * 100))
    out = assemble_context([bad, _result("good", 0.2)], budget_chars=200)
    assert [r.chunk_id for r in out.kept] == ["good"]
    assert "excerpt:" not in out.text


def test_long_first_line_is_not_cut_midline() -> None:
    bad = _result("bad", 0.1, "x" * 5000 + "\npass")
    out = assemble_context([bad], budget_chars=200)
    assert out.kept == ()
    assert out.used_chars == 0


@pytest.mark.parametrize("budget", [1, 10, 40, 80, 100, 149, 200, 500, 1000, 6000])
def test_strict_budget_with_mixed_results(budget: int) -> None:
    items = [_multiline("a", 0.1), _result("b", 0.2),
             _multiline("a", 0.3), _multiline("c", 0.4)]
    out = assemble_context(items, budget_chars=budget)
    assert out.used_chars == len(out.text) <= budget
    assert len({r.chunk_id for r in out.kept}) == len(out.kept)
    assert [r.distance for r in out.kept] == sorted(r.distance for r in out.kept)
    for index, r in enumerate(out.kept, start=1):
        assert f"[{index}] {r.metadata['qualified_name']}" in out.text
