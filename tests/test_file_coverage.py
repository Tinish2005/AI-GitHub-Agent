"""Cross-file retrieval with deterministic embeddings and no external API."""
import pytest

from backend.indexing.file_coverage import requested_files, select_file_coverage
from backend.indexing.vector_store import VectorStore
from backend.rag.context import assemble_context
from tests.test_hybrid_search import FakeEmbeddings, _row, _state


@pytest.mark.parametrize('query,expected', [
    ('Trace `api.py`, sessions.py and models.py.', ('api.py', 'sessions.py', 'models.py')),
    (r'Compare src\requests\models.py and models.py', ('src/requests/models.py', 'models.py')),
    ('Use ./src/api.py and API.PY twice api.py', ('src/api.py', 'api.py')),
    ('Do not confuse api.pyc or api.py.txt with Python', ()),
    ('explain Session.request()', ()),
])
def test_parse_file_references(query, expected):
    assert requested_files(query) == expected


def test_full_path_not_substring_and_basename_not_duplicate():
    meta = [{'file_path': p} for p in ['other/notmodels.py', 'other/models.py', 'src/requests/models.py', 'api.py']]
    assert select_file_coverage(('src/requests/models.py', 'models.py', 'api.py'), [0, 1, 2, 3], meta, 2) == [2, 3]


@pytest.fixture
def corpus(tmp_path):
    rows = [_row(f'session{i}', 'def session():\n    return request()\n', [1, 0], path='src/requests/sessions.py') for i in range(50)]
    rows += [_row('api', 'def get():\n    return request()\n', [0, 1], path='src/requests/api.py'),
             _row('model', 'def prepare():\n    return request()\n', [0, 1], path='src/requests/models.py'),
             _row('adapter', 'def send():\n    return request()\n', [0, 1], path=r'src\requests\adapters.py'),
             _row('outside', 'def send():\n    return request()\n', [1, 0], path='src/requests/adapters.py', repo='o/b')]
    _state(tmp_path, rows)
    svc = FakeEmbeddings()
    return VectorStore(tmp_path, embedding_service=svc), svc


QUERY = 'Trace request through sessions.py, api.py, models.py and adapters.py'


def test_cross_file_coverage_and_context(corpus):
    store, svc = corpus
    hits = store.query(QUERY, repo='o/a', top_k=5)
    assert len(hits) == 5
    assert {'api', 'model', 'adapter'} <= {h.chunk_id for h in hits}
    assert len({h.metadata['file_path'] for h in hits}) == 4
    assert all(h.metadata['repo'] == 'o/a' for h in hits)
    ctx = assemble_context(hits)
    assert len({h.metadata['file_path'] for h in ctx.kept}) == 4
    assert ctx.used_chars <= 6000
    assert svc.calls == [QUERY]


def test_outside_pool_explicit_file(corpus):
    store, _ = corpus
    hits = store.query('request sessions.py and src/requests/adapters.py', repo='o/a', top_k=2)
    assert {h.chunk_id for h in hits} & {'adapter'}
    assert any(h.chunk_id.startswith('session') for h in hits)


def test_semantic_only_unchanged(corpus):
    store, _ = corpus
    hits = store.query(QUERY, repo='o/a', top_k=5, hybrid=False)
    assert all(h.chunk_id.startswith('session') for h in hits)
    assert all(h.retrieval_score is None for h in hits)


def test_more_files_than_slots(corpus):
    store, _ = corpus
    hits = store.query(QUERY, repo='o/a', top_k=2)
    assert len(hits) == 2
    assert len({h.metadata['file_path'] for h in hits}) == 2
    assert hits == store.query(QUERY, repo='o/a', top_k=2)


def test_missing_file_does_not_consume_slot(corpus):
    store, _ = corpus
    hits = store.query('request sessions.py nonexistent.py', repo='o/a', top_k=5)
    assert len(hits) == 5
    assert any(h.chunk_id.startswith('session') for h in hits)


def test_no_forced_diversity_for_single_function(corpus):
    store, _ = corpus
    hits = store.query('session', repo='o/a', top_k=5)
    assert all(h.chunk_id.startswith('session') for h in hits)


def test_short_filename_with_no_lexical_terms(tmp_path):
    _state(tmp_path, [_row('near', 'pass', [1, 0]),
                      _row('target', 'pass', [0, 1], path='a.py')])
    store = VectorStore(tmp_path, embedding_service=FakeEmbeddings())
    assert store.query('a.py', top_k=1, repo='o/a')[0].chunk_id == 'target'


def test_file_coverage_can_escape_bounded_fusion_pool(corpus, monkeypatch):
    # Simulate a lexical ranking crowded out by a large class; neither initial
    # top-20 ranking contains the requested adapter. Coverage uses all candidates.
    from backend.indexing import vector_store
    monkeypatch.setattr(vector_store, 'lexical_rank', lambda *args: list(range(50)))
    store, _ = corpus
    hits = store.query('sessions.py adapters.py', repo='o/a', top_k=2)
    assert {h.chunk_id for h in hits} & {'adapter'}
    assert any(h.chunk_id.startswith('session') for h in hits)
