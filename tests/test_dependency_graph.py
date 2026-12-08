"""Graph construction from real AST-derived metadata, without API calls."""
from backend.indexing.dependency_graph import DependencyGraph, EdgeEvidence
from backend.indexing.symbol_resolution import SymbolKey
from tests.test_symbol_resolution import rows


def node(graph, name):
    return next(key for key in graph.nodes if key.name == name)


def test_directed_call_and_reverse_lookup():
    g = DependencyGraph(rows({'a.py': 'def f():\n    g()\ndef g():\n    pass\n'}))
    f, target = node(g, 'f'), node(g, 'g')
    edge, = g.outgoing(f)
    assert edge.target == target and edge.kind == 'call'
    assert g.incoming(target) == (edge,)
    assert not g.outgoing(target) and not g.incoming(f)
    assert edge.evidence == (EdgeEvidence(2, 'g'),)


def test_cross_module_alias():
    g = DependencyGraph(rows({'pkg/a.py': 'from .b import g as alias\ndef f():\n    alias()\n',
                              'pkg/b.py': 'def g():\n    pass\n'}))
    edge, = g.edges
    assert edge.source.path == 'pkg/a.py' and edge.target.path == 'pkg/b.py'
    assert edge.evidence == (EdgeEvidence(3, 'alias'),)


def test_inheritance_and_method_call():
    g = DependencyGraph(rows({'a.py': 'class Base:\n    def go(self):\n        pass\nclass Child(Base):\n    def go(self):\n        super().go()\n'}))
    assert {(e.source.name, e.target.name, e.kind) for e in g.edges} == {
        ('Child', 'Base', 'inherits'), ('Child.go', 'Base.go', 'call')}


def test_repeated_calls_are_one_edge_with_multiple_sites():
    g = DependencyGraph(rows({'a.py': 'def f():\n    g()\n    g()\ndef g():\n    pass\n'}))
    edge, = g.edges
    assert edge.evidence == (EdgeEvidence(2, 'g'), EdgeEvidence(3, 'g'))


def test_duplicate_chunk_rows_do_not_duplicate_edges():
    data = rows({'a.py': 'def f():\n    g()\ndef g():\n    pass\n'})
    g = DependencyGraph(data + data)
    edge, = g.edges
    assert len(edge.evidence) == 1
    assert len(g.chunks_for_symbol(edge.source)) == 2


def test_fragments_grouped_and_calls_combined():
    data = rows({'a.py': 'def f():\n    g()\n' + '    print(123456789)\n'*200 +
                 '    h()\ndef g():\n    pass\ndef h():\n    pass\n'})
    g = DependencyGraph(data)
    f = node(g, 'f')
    assert len(g.chunks_for_symbol(f)) > 1
    assert {e.target.name for e in g.outgoing(f)} == {'g', 'h'}
    assert all(g.symbol_for_chunk(i) == f for i in g.chunks_for_symbol(f))


def test_cycles_and_self_calls_retained():
    g = DependencyGraph(rows({'a.py': 'def f():\n    f()\n    g()\ndef g():\n    f()\n'}))
    assert {(e.source.name, e.target.name) for e in g.edges} == {('f','f'),('f','g'),('g','f')}


def test_unresolved_and_external_calls_not_edges():
    g = DependencyGraph(rows({'a.py': 'import external\ndef f():\n    external.g()\n    obj.g()\n',
                              'b.py': 'def g():\n    pass\n'}))
    assert len(g.nodes) == 2 and not g.edges


def test_duplicate_definitions_remain_distinct():
    g = DependencyGraph(rows({'a.py': 'def f():\n    g()\ndef g():\n    pass\ndef g():\n    pass\n'}))
    assert len(g.nodes) == 3 and not g.edges


def test_repo_and_commit_isolation():
    data = rows({'a.py': 'from b import g\ndef f():\n    g()\n'})
    data += rows({'b.py': 'def g():\n    pass\n'}, repo='other/r')
    data += rows({'b.py': 'def g():\n    pass\n'}, commit='other')
    assert not DependencyGraph(data).edges
    data += rows({'b.py': 'def g():\n    pass\n'})
    edge, = DependencyGraph(data).edges
    assert edge.target.repo == 'o/r' and edge.target.snapshot == 'abc'


def test_legacy_and_invalid_rows_preserve_positions():
    data = rows({'a.py': 'def f():\n    g()\ndef g():\n    pass\n'})
    g = DependencyGraph([{}, dict(data[0], dependency_facts='bad'), *data])
    assert g.symbol_for_chunk(0) is None and g.symbol_for_chunk(1) is None
    assert g.symbol_for_chunk(2).name == data[0]['qualified_name']
    assert len(g.edges) == 1


def test_empty_graph_and_unknown_symbol():
    g = DependencyGraph([])
    key = SymbolKey('o/r', 'abc', 'a.py', 'f', 1)
    assert not g.nodes and not g.edges
    assert g.chunks_for_symbol(key) == g.outgoing(key) == g.incoming(key) == ()
    assert g.symbol_for_chunk(0) is None


def test_deterministic_edges_independent_of_row_order():
    data = rows({'a.py': 'def f():\n    g()\n    h()\ndef g():\n    pass\ndef h():\n    pass\n'})
    assert DependencyGraph(data).edges == DependencyGraph(reversed(data)).edges
