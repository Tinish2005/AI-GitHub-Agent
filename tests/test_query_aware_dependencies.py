"""Offline regression cases for relevance-aware graph selection."""
from backend.indexing.dependency_graph import DependencyGraph
from backend.indexing.dependency_retrieval import expand_dependencies, select_with_dependencies
from backend.indexing.vector_store import VectorStore
from tests.test_graph_augmented_search import make_rows, names
from tests.test_hybrid_search import FakeEmbeddings, _state


def fixture(files):
    rows = make_rows(files)
    meta = [r[2] for r in rows]
    docs = [r[1] for r in rows]
    graph = DependencyGraph(meta)
    def row(name):
        return next(i for i, m in enumerate(meta) if m['qualified_name'] == name)
    return graph, meta, docs, row


def select(g, meta, docs, direct, scores, protected=(), lexical=()):
    ranked = sorted(scores, key=lambda i: (-scores[i], i))
    return select_with_dependencies(g, direct, ranked_rows=ranked,
                                    allowed_rows=range(len(meta)), documents=docs,
                                    metadatas=meta, protected=protected,
                                    relevance=scores, lexical_rows=lexical)


def test_relevant_dependency_beats_first_alphabetical_neighbor():
    g, m, d, row = fixture({'a.py': 'def entry():\n    aa_helper()\n    zz_auth()\ndef aa_helper():\n    pass\ndef zz_auth():\n    pass\ndef keep():\n    pass\ndef noise():\n    pass\n'})
    a, z, e, k, n = map(row, ('aa_helper','zz_auth','entry','keep','noise'))
    assert select(g,m,d,[e,k,n],{e:.03,k:.025,n:.015,a:.008,z:.024}) == [e,k,z]


def test_weak_dependency_does_not_eject_strong_lexical_hit():
    g,m,d,row = fixture({'a.py': 'def entry():\n    helper()\ndef helper():\n    pass\ndef keep():\n    pass\ndef auth():\n    pass\n'})
    e,k,a,h = map(row, ('entry','keep','auth','helper'))
    assert select(g,m,d,[e,k,a],{e:.03,k:.028,a:.026,h:.006},lexical=[a]) == [e,k,a]


def test_requested_file_can_be_represented_by_different_symbol():
    g,m,d,row = fixture({'pkg/a.py': 'from .b import target\ndef entry():\n    target()\n', 'pkg/b.py':'def noise():\n    pass\ndef target():\n    pass\n', 'pkg/c.py':'def keep():\n    pass\n'})
    e,k,n,t = map(row, ('entry','keep','noise','target'))
    assert select(g,m,d,[e,k,n],{e:.03,k:.028,n:.019,t:.024},protected=[e,k,n]) == [e,k,t]


def test_cannot_lose_requested_file_coverage():
    g,m,d,row = fixture({'pkg/a.py': 'from .b import target\ndef entry():\n    target()\n', 'pkg/b.py':'def target():\n    pass\n', 'pkg/c.py':'def keep():\n    pass\n', 'pkg/d.py':'def noise():\n    pass\n'})
    e,k,n,t = map(row, ('entry','keep','noise','target'))
    assert select(g,m,d,[e,k,n],{e:.03,k:.028,n:.019,t:.03},protected=[e,k,n]) == [e,k,n]


def test_distinct_top_symbol_fragments_protected_with_required_files():
    g,m,d,row = fixture({'pkg/a.py':'from .b import target\ndef entry():\n    target()\n',
        'pkg/b.py':'def target():\n    pass\n',
        'pkg/c.py':'def keep():\n    pass\n', 'pkg/d.py':'def other():\n    pass\n',
        'pkg/e.py':'def long_func():\n'+'    print(123456789)\n'*220})
    fragments = next(v for key,v in g.nodes.items() if key.name=='long_func')
    e,k,o,t = map(row, ('entry','keep','other','target'))
    direct = [fragments[0],fragments[1],e,k,o]
    scores = {i:.03-r*.002 for r,i in enumerate(direct)} | {t:.024}
    assert select(g,m,d,direct,scores,protected=[fragments[0],e,k,o]) == direct


def test_ranked_neighbor_discovery_before_cap():
    g,m,d,row = fixture({'a.py': 'def entry():\n'+''.join(f'    helper{i}()\n' for i in range(12)) + ''.join(f'def helper{i}():\n    pass\n' for i in range(12))})
    hit = expand_dependencies(g,[row('entry')],ranked_rows=[row('helper9')],max_candidates=1,prioritize_ranked=True)
    assert hit[0].symbol.name=='helper9'


def test_second_hop_relevant_dependency_can_beat_weak_first_hop():
    g,m,d,row = fixture({'a.py':'def entry():\n    intermediate()\ndef intermediate():\n    important()\ndef important():\n    pass\ndef keep():\n    pass\ndef noise():\n    pass\n'})
    e,k,n,i,t = map(row, ('entry','keep','noise','intermediate','important'))
    assert select(g,m,d,[e,k,n],{e:.03,k:.028,n:.015,i:.009,t:.025}) == [e,k,t]


def test_vector_store_uses_query_ranking_and_one_embedding(tmp_path):
    files = {'a.py':'def entry():\n    aa_helper()\n    zz_auth()\ndef aa_helper():\n    pass\ndef zz_auth():\n    pass\n'+''.join(f'def noise{i}():\n    pass\n' for i in range(4))}
    rows = make_rows(files)
    rows = [(id,doc,meta,[0,1] if meta['name'] in ('aa_helper','zz_auth') else vec) for id,doc,meta,vec in rows]
    _state(tmp_path, rows)
    svc = FakeEmbeddings()
    store = VectorStore(tmp_path, embedding_service=svc)
    hits = store.query('entry authentication zz_auth',top_k=3)
    assert 'zz_auth' in names(hits)
    assert svc.calls==['entry authentication zz_auth']


def test_disjoint_lower_ranked_sections_survive_graph_expansion():
    g,m,d,row = fixture({'a.py': 'def entry():\n    target()\ndef target():\n    pass\ndef keep():\n    pass\ndef noise():\n    pass\ndef long_func():\n' + '    print(123456789)\n'*220})
    fragments = next(v for key,v in g.nodes.items() if key.name=='long_func')
    e,k,n,t = map(row, ('entry','keep','noise','target'))
    direct = [e,k,fragments[0],fragments[1],n]
    scores = {e:.03,k:.028,fragments[0]:.024,fragments[1]:.016,n:.02,t:.026}
    assert select(g,m,d,direct,scores) == [e,k,fragments[0],fragments[1],t]
