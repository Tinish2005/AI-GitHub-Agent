"""Ranking diversity and citation-safe context assembly regressions."""
from __future__ import annotations

import pytest

from backend.indexing.retrieval_diversity import covered_fraction, diversify_ranked, source_span
from backend.indexing.vector_store import QueryResult, VectorStore
from backend.rag.context import assemble_context
from tests.test_hybrid_search import FakeEmbeddings, _state


def _hit(name, lines, start=1, path='a.py', repo='o/a', commit='abc', score=None, distance=.1):
    doc = '\n'.join(lines)
    return QueryResult(name, doc, {'qualified_name': name, 'name': name,
                        'file_path': path, 'repo': repo, 'commit': commit,
                        'start_line': str(start), 'end_line': str(start + len(lines) - 1)},
                       distance, score)


def _span(hit):
    return source_span(hit.document, hit.metadata)


def _diverse(hits, k, reserved=()):
    return diversify_ranked(list(range(len(hits))), [h.document for h in hits],
                           [h.metadata for h in hits], k, reserved=reserved)


LINES = ['class A:', '    def get(self):', '        return 42', '    def send(self):', '        return 3']


def test_contained_method_deferred_for_distinct_source():
    hits = [_hit('A', LINES), _hit('A.get', LINES[1:3], 2), _hit('other', ['def other(): pass'], 10)]
    assert _diverse(hits, 2) == [0, 2]
    assert _diverse(hits, 3) == [0, 1, 2]  # fallback preserves top-k


def test_larger_chunk_with_novel_lines_not_deferred():
    hits = [_hit('A.get', LINES[1:3], 2), _hit('A', LINES), _hit('other', ['pass'], 10)]
    assert _diverse(hits, 2) == [0, 1]


def test_high_partial_overlap_deferred():
    lines = [f'x = {i}' for i in range(12)]
    hits = [_hit('a', lines[:10]), _hit('b', lines[2:12], 3), _hit('c', ['pass'], 15)]
    assert covered_fraction(_span(hits[1]), _span(hits[0])) == .8
    assert _diverse(hits, 2) == [0, 2]


@pytest.mark.parametrize('kwargs', [{'path':'b.py'}, {'repo':'o/b'}, {'commit':'def'}, {'path':'A.py'}])
def test_never_dedup_different_source_locations(kwargs):
    a = _hit('A', LINES)
    b = _hit('A.get', LINES[1:3], 2, **kwargs)
    assert covered_fraction(_span(b), _span(a)) == 0
    assert _diverse([a, b, _hit('other', ['pass'], 10)], 2) == [0, 1]


def test_mismatched_source_and_metadata_not_deduped():
    a = _hit('A', LINES)
    b = _hit('A.get', ['    def get(self):', '        return 100'], 2)
    assert covered_fraction(_span(b), _span(a)) == 0
    assert source_span('one line', a.metadata) is None
    assert source_span('one line', {}) is None


def test_reserved_coverage_survives_diversification():
    hits = [_hit('A', LINES), _hit('A.get', LINES[1:3], 2), _hit('other', ['pass'], path='b.py')]
    assert _diverse(hits, 2, reserved=[2]) == [0, 2]


def test_context_removes_only_redundant_source_and_keeps_citations_contiguous():
    hits = [_hit('A', LINES, distance=.1), _hit('A.get', LINES[1:3], 2, distance=.2),
            _hit('other', ['pass'], path='b.py', distance=.3)]
    ctx = assemble_context(hits)
    assert [r.chunk_id for r in ctx.kept] == ['A', 'other']
    assert '[2] other' in ctx.text and '[3]' not in ctx.text
    assert ctx.used_chars == len(ctx.text)


def test_context_does_not_discard_method_outside_parent_excerpt():
    lines = ['class A:'] + [f'    value_{i} = {i}' for i in range(100)] + ['    def get(self):', '        return 42']
    hits = [_hit('A', lines, distance=.1), _hit('A.get', lines[-2:], 102, distance=.2)]
    ctx = assemble_context(hits, budget_chars=400)
    assert [r.chunk_id for r in ctx.kept] == ['A', 'A.get']
    assert int(ctx.kept[0].metadata['end_line']) < 102
    assert ctx.used_chars == len(ctx.text) <= 400


def test_context_reclaims_unused_budget_after_unfittable_candidate():
    lines = [f'x_{i} = {i}' for i in range(100)]
    a = _hit('large', lines, distance=.1)
    bad = _hit('bad', ['x' * 10000], path='b.py', distance=.2)
    alone = assemble_context([a], budget_chars=400)
    ctx = assemble_context([a, bad], budget_chars=400)
    assert ctx == alone
    assert ctx.used_chars <= 400


def test_hybrid_integration_backfills_distinct_chunk_and_preserves_semantic_baseline(tmp_path):
    hits = [_hit('Client', LINES), _hit('Client.get', LINES[1:3], 2),
            _hit('Client.send', LINES[3:], 4), _hit('other', ['def other(): return 1'], path='b.py')]
    _state(tmp_path, [(h.chunk_id, h.document, h.metadata, [1,0]) for h in hits])
    svc = FakeEmbeddings()
    store = VectorStore(tmp_path, embedding_service=svc)
    query = 'Client'
    baseline = store.query(query, top_k=2, repo='o/a', hybrid=False)
    assert [h.chunk_id for h in baseline] == ['Client', 'Client.get']
    result = store.query(query, top_k=2, repo='o/a')
    assert [h.chunk_id for h in result] == ['Client', 'other']
    assert all(h.distance == 0 for h in result)
    assert svc.calls == [query, query]


def test_explicit_file_coverage_with_overlap(tmp_path):
    hits = [_hit('A', LINES), _hit('A.get', LINES[1:3], 2),
            _hit('A.send', LINES[3:], 4), _hit('other', ['def other(): return 1'], path='b.py')]
    _state(tmp_path, [(h.chunk_id, h.document, h.metadata, [1,0]) for h in hits])
    store = VectorStore(tmp_path, embedding_service=FakeEmbeddings())
    result = store.query('A get send a.py b.py', top_k=2, repo='o/a')
    assert {h.metadata['file_path'] for h in result} == {'a.py', 'b.py'}
