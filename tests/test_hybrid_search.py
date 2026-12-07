"""Hybrid retrieval tests with deterministic embeddings (no API calls)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.indexing.lexical_search import lexical_rank, fuse_rankings
from backend.indexing.vector_store import (
    DEFAULT_COLLECTION, EmbeddingMismatchError, QueryResult, VectorStore,
)
from backend.rag.context import assemble_context


class FakeEmbeddings:
    active_model_name = "test-model"

    def __init__(self):
        self.calls = []

    def embed_text(self, text):
        self.calls.append(text)
        return [1.0, 0.0]


def _state(tmp_path, rows):
    path = tmp_path / DEFAULT_COLLECTION / "store.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "ids": [r[0] for r in rows],
        "documents": [r[1] for r in rows],
        "metadatas": [r[2] for r in rows],
        "vectors": [r[3] for r in rows],
        "embedding": {"model": "test-model"},
    }), encoding="utf-8")
    return path


def _row(name, doc, vector, repo="o/a", path="module.py", qualified=None):
    return (name, doc, {"name": name, "qualified_name": qualified or name,
                       "file_path": path, "repo": repo,
                       "start_line": "1", "end_line": str(len(doc.splitlines()))}, vector)


@pytest.fixture
def fixture_store(tmp_path):
    rows = [
        _row("near", "def near():\n    pass", [1, 0]),
        _row("other", "def other():\n    pass", [.8, .6]),
        _row("iter_content", "def iter_content():\n    pass", [0, 1], path="src/requests/models.py"),
        _row("unrelated", "def unrelated():\n    iter_content()", [.6, .8]),
        _row("outside", "def iter_content():\n    pass", [1, 0], repo="o/b", path="models.py", qualified="Response.iter_content"),
        _row("unlabelled", "def iter_content():\n    pass", [1, 0], repo="", path="models.py"),
    ]
    _state(tmp_path, rows)
    svc = FakeEmbeddings()
    return VectorStore(tmp_path, embedding_service=svc), svc


def test_hybrid_promotes_identifier_over_semantic_only(fixture_store):
    store, _ = fixture_store
    query = "Response.iter_content in models.py"
    assert store.query(query, top_k=1, repo="o/a", hybrid=False)[0].chunk_id == "near"
    hit = store.query(query, top_k=1, repo="o/a")[0]
    assert hit.chunk_id == "iter_content"
    assert hit.distance == pytest.approx(1.0)
    assert hit.retrieval_score is not None


def test_context_keeps_fused_ranking_not_cosine_order(fixture_store):
    store, _ = fixture_store
    hits = store.query("iter_content models.py", top_k=4, repo="o/a")
    assert hits[0].chunk_id == "iter_content"
    assert [h.chunk_id for h in assemble_context(hits).kept] == [h.chunk_id for h in hits]
    assert assemble_context(list(reversed(hits))).kept[0].chunk_id == "iter_content"


def test_single_embedding_per_hybrid_query(fixture_store):
    store, svc = fixture_store
    store.query("iter_content", repo="o/a")
    assert svc.calls == ["iter_content"]


def test_repo_scope_in_both_rankings(fixture_store):
    store, _ = fixture_store
    hits = store.query("iter_content models.py", top_k=100, repo=" O/A ")
    assert len(hits) == 4
    assert all(h.metadata["repo"] == "o/a" for h in hits)
    assert len({h.chunk_id for h in hits}) == 4


def test_empty_scope_needs_no_embedding(fixture_store):
    store, svc = fixture_store
    assert store.query("iter_content", repo="o/missing") == []
    assert svc.calls == []


@pytest.mark.parametrize("query", ["zxqvzz", "the and to", "!!!"])
def test_no_lexical_matches_fall_back_to_cosine(fixture_store, query):
    store, _ = fixture_store
    assert store.query(query, repo="o/a") == store.query(query, repo="o/a", hybrid=False)


def test_model_mismatch_is_not_hidden_by_keyword_match(fixture_store):
    store, svc = fixture_store
    svc.active_model_name = "wrong-model"
    with pytest.raises(EmbeddingMismatchError):
        store.query("iter_content", repo="o/a")


def test_keyword_search_sees_updates_and_deletion(fixture_store):
    store, _ = fixture_store
    assert store.query("iter_content models.py", repo="o/a")[0].chunk_id == "iter_content"
    writer = VectorStore(store.persist_directory, embedding_service=FakeEmbeddings())
    assert writer.remove_repo("o/a") == 4
    assert store.query("iter_content", repo="o/a") == []
    assert {h.chunk_id for h in store.query("iter_content")} == {"outside", "unlabelled"}


def test_snapshot_reload_replaces_old_lexical_content(fixture_store):
    store, _ = fixture_store
    assert store.query("iter_content models.py", repo="o/a")[0].chunk_id == "iter_content"
    _state(store.persist_directory, [_row("new", "def new():\n    pass", [1, 0])])
    assert [h.chunk_id for h in store.query("iter_content", repo="o/a")] == ["new"]


def test_lexical_symbols_and_path_beat_incidental_repetition():
    docs = ["iter_content " * 100, "def iter_content(): pass", "nothing"]
    meta = [{}, {"name": "iter_content", "file_path": "src/models.py"}, {}]
    assert lexical_rank("iter_content models.py", docs, meta, [0, 1, 2]) == [1, 0]


@pytest.mark.parametrize("query,symbol", [("http adapter", "HTTPAdapter"),
                                        ("strip auth", "should_strip_auth"),
                                        ("rebuild auth", "rebuildAuth")])
def test_split_identifiers(query, symbol):
    assert lexical_rank(query, ["irrelevant", "pass"], [{}, {"name": symbol}], [0, 1]) == [1]


def test_fusion_uses_both_rankings_and_no_duplicate_ids():
    scores = fuse_rankings([0, 1, 2], [2, 3])
    assert set(scores) == {0, 1, 2, 3}
    assert scores[2] > scores[0]
    assert scores[2] > scores[3]


def test_hybrid_is_repeatable(fixture_store):
    store, _ = fixture_store
    assert store.query("iter_content", repo="o/a") == store.query("iter_content", repo="o/a")


def test_legacy_context_distance_sort_still_works():
    near = QueryResult("near", "pass", {}, .1)
    far = QueryResult("far", "pass", {}, .8)
    assert assemble_context([far, near]).kept == (near, far)
