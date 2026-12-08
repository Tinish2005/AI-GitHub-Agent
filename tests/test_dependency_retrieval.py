"""Offline dependency expansion tests on AST-derived graphs."""
import pytest

from backend.indexing.dependency_graph import DependencyGraph
from backend.indexing.dependency_retrieval import expand_dependencies
from tests.test_symbol_resolution import rows


def graph(source):
    return DependencyGraph(rows({'a.py': source}))


def seed(g, name):
    return next(indices[0] for key, indices in g.nodes.items() if key.name == name)


def names(hits):
    return [h.symbol.name for h in hits]


def chain():
    return graph('def a():\n    b()\ndef b():\n    c()\ndef c():\n    d()\ndef d():\n    pass\n')


def test_default_breadth_first_depth_and_evidence():
    g = chain()
    hits = expand_dependencies(g, [seed(g, 'a')])
    assert names(hits) == ['b', 'c']
    assert [h.depth for h in hits] == [1, 2]
    assert all(h.seed.name == 'a' and h.direction == 'outgoing' for h in hits)
    assert hits[1].edge.source.name == 'b'
    assert hits[1].edge.evidence[0].expression == 'c'


def test_depth_one():
    g = chain()
    assert names(expand_dependencies(g, [seed(g, 'a')], max_depth=1)) == ['b']


def test_candidate_cap():
    g = chain()
    assert names(expand_dependencies(g, [seed(g, 'a')], max_depth=8, max_candidates=1)) == ['b']


@pytest.mark.parametrize('kwargs', [{'max_depth': 0}, {'max_candidates': 0}])
def test_zero_limits(kwargs):
    g = chain()
    assert not expand_dependencies(g, [seed(g, 'a')], **kwargs)


@pytest.mark.parametrize('kwargs', [{'max_depth': -1}, {'max_candidates': -1}])
def test_negative_limits(kwargs):
    with pytest.raises(ValueError):
        expand_dependencies(chain(), [], **kwargs)


def test_cycles_and_recursion_do_not_repeat_seeds():
    g = graph('def a():\n    a()\n    b()\ndef b():\n    a()\n    b()\n')
    assert names(expand_dependencies(g, [seed(g, 'a')]*3, max_depth=100)) == ['b']


def test_multiple_seeds_find_nearest_dependency():
    g = chain()
    hits = expand_dependencies(g, [seed(g, 'a'), seed(g, 'c')])
    assert names(hits) == ['b', 'd']
    assert [h.depth for h in hits] == [1, 1]
    assert [h.seed.name for h in hits] == ['a', 'c']


def test_callers_are_opt_in():
    g = chain()
    assert not expand_dependencies(g, [seed(g, 'd')])
    hits = expand_dependencies(g, [seed(g, 'd')], include_callers=True)
    assert names(hits) == ['c', 'b']
    assert all(h.direction == 'incoming' for h in hits)
    assert hits[0].edge.target.name == 'd'


def test_allowed_rows_prevent_disallowed_bridge():
    g = chain()
    assert not expand_dependencies(g, [seed(g, 'a')], allowed_rows=[seed(g, 'a'), seed(g, 'c')])
    assert not expand_dependencies(g, [seed(g, 'a')], allowed_rows=[seed(g, 'b')])


def test_prefer_ranked_fragment_and_skip_duplicate_symbols():
    g = graph('def a():\n    b()\ndef b():\n' + '    print(123456789)\n'*220)
    b = next(k for k in g.nodes if k.name == 'b')
    fragments = g.chunks_for_symbol(b)
    assert len(fragments) > 1
    hits = expand_dependencies(g, [seed(g, 'a')], ranked_rows=[fragments[-1], fragments[0]])
    assert len(hits) == 1 and hits[0].row == fragments[-1]
    assert not expand_dependencies(g, [seed(g, 'a'), fragments[-1]])
    hits = expand_dependencies(g, [seed(g, 'a')], ranked_rows=[fragments[-1]],
                               allowed_rows=[seed(g, 'a'), fragments[0]])
    assert hits[0].row == fragments[0]


def test_legacy_unknown_and_empty_seeds():
    g = DependencyGraph([{}, *rows({'a.py': 'def f():\n    pass\n'})])
    assert not expand_dependencies(g, [0, 999])
    assert not expand_dependencies(g, [])
    assert not expand_dependencies(DependencyGraph([]), [0])


def test_cross_file_dependencies_stay_in_snapshot():
    data = rows({'pkg/a.py': 'from .b import g\ndef f():\n    g()\n',
                 'pkg/b.py': 'def g():\n    pass\n'})
    data += rows({'pkg/b.py': 'def g():\n    pass\n'}, repo='other/r')
    data += rows({'pkg/b.py': 'def g():\n    pass\n'}, commit='other')
    g = DependencyGraph(data)
    hits = expand_dependencies(g, [seed(g, 'f')])
    assert len(hits) == 1
    assert hits[0].symbol.path == 'pkg/b.py'
    assert (hits[0].symbol.repo, hits[0].symbol.snapshot) == ('o/r', 'abc')


def test_inheritance_edge():
    g = graph('class Base:\n    pass\nclass Child(Base):\n    pass\n')
    hits = expand_dependencies(g, [seed(g, 'Child')])
    assert names(hits) == ['Base'] and hits[0].edge.kind == 'inherits'


def test_unresolved_dynamic_calls_not_expanded():
    g = graph('def f(obj):\n    obj.g()\ndef g():\n    pass\n')
    assert not expand_dependencies(g, [seed(g, 'f')])


def test_breadth_first_across_branches():
    g = graph('def a():\n    b()\n    c()\ndef b():\n    d()\ndef c():\n    e()\ndef d():\n    pass\ndef e():\n    pass\n')
    hits = expand_dependencies(g, [seed(g, 'a')], max_candidates=3)
    assert names(hits) == ['b', 'c', 'd']
