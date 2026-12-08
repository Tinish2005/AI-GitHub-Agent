"""Graph-aware search integration, using real AST metadata and offline vectors."""
from pathlib import Path

import pytest

from backend.indexing import vector_store as vs
from backend.indexing.ast_parser import parse_source
from backend.indexing.metadata import extract_metadata_for_chunks
from backend.indexing.vector_store import VectorStore, _meta_to_dict
from backend.rag.context import assemble_context
from tests.test_hybrid_search import FakeEmbeddings, _state


def make_rows(files, *, repo='o/r', commit='abc', legacy=False):
    result = []
    for filename, source in files.items():
        path = Path(filename)
        chunks = parse_source(source, path)
        metadata = extract_metadata_for_chunks(chunks, file_sources={path: source})
        for c, m in zip(chunks, metadata):
            meta = dict(_meta_to_dict(c, m), repo=repo, commit=commit)
            if legacy:
                meta.pop('dependency_facts', None)
            # Direct semantic ranking intentionally misses the callees.
            vector = [0, 1] if c.name in ('callee', 'leaf', 'other_target') else [1, 0]
            result.append((f'{repo}:{commit}:{filename}:{c.qualified_name}:{c.start_line}', c.source, meta, vector))
    return result


FILES = {'pkg/a.py': 'from .b import callee\ndef entry():\n    callee()\n',
         'pkg/b.py': 'from .c import leaf\ndef callee():\n    leaf()\n',
         'pkg/c.py': 'def leaf():\n    pass\n',
         'pkg/noise.py': '\n'.join(f'def noise{i}():\n    pass\n' for i in range(5))}


def names(hits):
    return [h.metadata['qualified_name'] for h in hits]


@pytest.fixture
def search(tmp_path):
    _state(tmp_path, make_rows(FILES))
    svc = FakeEmbeddings()
    return VectorStore(tmp_path, embedding_service=svc), svc


def test_graph_adds_missed_cross_file_callees(search):
    store, _ = search
    direct = store.query('entry', top_k=5, repo='o/r', dependency_aware=False)
    hits = store.query('entry', top_k=5, repo='o/r')
    assert 'callee' not in names(direct) and 'leaf' not in names(direct)
    assert names(hits)[:2] == names(direct)[:2]
    assert names(hits)[-2:] == ['callee', 'leaf']
    assert len(hits) == 5
    assert all(h.distance == pytest.approx(1.0) for h in hits[-2:])
    assert [h.selection_rank for h in hits] == list(range(5))


def test_selection_order_survives_context_assembly(search):
    store, _ = search
    hits = store.query('entry', top_k=5, repo='o/r')
    assert names(assemble_context(list(reversed(hits))).kept) == names(hits)
    assert assemble_context(hits).used_chars <= 6000


def test_no_extra_embedding_calls(search):
    store, svc = search
    store.query('entry', top_k=5, repo='o/r')
    assert svc.calls == ['entry']


@pytest.mark.parametrize('k', [1, 2])
def test_small_top_k_preserves_direct_search(search, k):
    store, _ = search
    assert store.query('entry', top_k=k) == store.query('entry', top_k=k, dependency_aware=False)


def test_semantic_only_disables_graph(search):
    store, _ = search
    hits = store.query('entry', top_k=5, hybrid=False)
    assert hits == store.query('entry', top_k=5, hybrid=False, dependency_aware=False)
    assert all(h.selection_rank is None for h in hits)


def test_explicit_file_protection(search):
    store, _ = search
    query = 'entry in pkg/a.py pkg/noise.py pkg/c.py'
    hits = store.query(query, top_k=3, repo='o/r')
    assert {h.metadata['file_path'].replace('\\', '/') for h in hits} == {'pkg/a.py', 'pkg/noise.py', 'pkg/c.py'}
    assert hits == store.query(query, top_k=3, repo='o/r', dependency_aware=False)


def test_legacy_index_uses_original_ranking(tmp_path):
    _state(tmp_path, make_rows(FILES, legacy=True))
    store = VectorStore(tmp_path, embedding_service=FakeEmbeddings())
    assert store.query('entry') == store.query('entry', dependency_aware=False)


def test_no_cross_repo_or_commit_edges(tmp_path):
    files = {'pkg/a.py': FILES['pkg/a.py'], 'pkg/noise.py': FILES['pkg/noise.py']}
    data = make_rows(files)
    data += make_rows({'pkg/b.py': FILES['pkg/b.py']}, repo='other/r')
    data += make_rows({'pkg/b.py': FILES['pkg/b.py']}, commit='different')
    _state(tmp_path, data)
    store = VectorStore(tmp_path, embedding_service=FakeEmbeddings())
    assert store.query('entry', repo='o/r') == store.query('entry', repo='o/r', dependency_aware=False)
    assert all(h.metadata['repo'] == 'o/r' for h in store.query('entry', repo='o/r'))


def test_snapshot_graph_reused_and_replaced(tmp_path, monkeypatch):
    vs.clear_index_cache()
    _state(tmp_path, make_rows(FILES))
    real = vs.DependencyGraph
    calls = []
    def counting(meta):
        calls.append(len(meta))
        return real(meta)
    monkeypatch.setattr(vs, 'DependencyGraph', counting)
    store = VectorStore(tmp_path, embedding_service=FakeEmbeddings())
    assert 'callee' in names(store.query('entry'))
    assert 'callee' in names(VectorStore(tmp_path, embedding_service=FakeEmbeddings()).query('entry'))
    assert len(calls) == 1
    new_files = {**FILES, 'pkg/a.py': 'from .b import other_target\ndef entry():\n    other_target()\n',
                 'pkg/b.py': 'def other_target():\n    pass\n'}
    _state(tmp_path, make_rows(new_files))
    hits = store.query('entry')
    assert 'other_target' in names(hits) and 'callee' not in names(hits)
    assert len(calls) == 2


def test_local_removal_does_not_reuse_old_graph_rows(tmp_path):
    data = make_rows(FILES, repo='other/r') + make_rows(FILES)
    _state(tmp_path, data)
    store = VectorStore(tmp_path, embedding_service=FakeEmbeddings())
    store.query('entry', repo='o/r')
    assert store.remove_repo('other/r') == len(data)//2
    hits = store.query('entry', repo='o/r')
    assert names(hits)[-2:] == ['callee', 'leaf']
    assert all(h.metadata['repo'] == 'o/r' for h in hits)


def test_graph_does_not_replace_hits_when_dependencies_already_present(search):
    store, _ = search
    hits = store.query('entry', top_k=99)
    assert hits == store.query('entry', top_k=99, dependency_aware=False)
