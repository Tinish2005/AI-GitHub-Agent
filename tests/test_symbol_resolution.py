"""Static dependency candidates; all tests offline."""
from pathlib import Path

import pytest

from backend.indexing.ast_parser import parse_source
from backend.indexing.metadata import extract_metadata_for_chunks
from backend.indexing.symbol_resolution import SymbolIndex
from backend.indexing.vector_store import _meta_to_dict


def rows(files, repo='o/r', commit='abc'):
    out = []
    for filename, source in files.items():
        path = Path(filename)
        chunks = parse_source(source, path)
        metas = extract_metadata_for_chunks(chunks, file_sources={path: source})
        out.extend(dict(_meta_to_dict(c, m), repo=repo, commit=commit) for c, m in zip(chunks, metas))
    return out


def hits(data, name, path=None):
    index = SymbolIndex(data)
    return [r for i, m in enumerate(data) if m['qualified_name'] == name and
            (path is None or m['file_path'] == str(Path(path))) for r in index.resolve(i)]


def targets(data, name, path=None):
    return {(r.expression, r.target.path, r.target.name, r.kind) for r in hits(data, name, path)}


def test_same_module_function():
    data = rows({'a.py': 'def f():\n    g()\ndef g():\n    pass\n'})
    assert targets(data, 'f') == {('g', 'a.py', 'g', 'call')}


@pytest.mark.parametrize('binding,expr', [('from .b import g as alias', 'alias'),
    ('from . import b as alias', 'alias.g'), ('import pkg.b as alias', 'alias.g'),
    ('import pkg.b', 'pkg.b.g'), ('from pkg.b import g', 'g')])
def test_import_resolution(binding, expr):
    data = rows({'src/pkg/a.py': f'{binding}\ndef f():\n    {expr}()\n',
                 'src/pkg/b.py': 'def g():\n    pass\n'})
    assert targets(data, 'f') == {(expr, 'src/pkg/b.py', 'g', 'call')}


def test_parent_relative_import():
    data = rows({'pkg/sub/a.py': 'from ..b import g\ndef f():\n    g()\n',
                 'pkg/b.py': 'def g():\n    pass\n'})
    assert hits(data, 'f')[0].target.path == 'pkg/b.py'


def test_package_init_relative_import():
    data = rows({'pkg/__init__.py': 'from .b import g\ndef f():\n    g()\n',
                 'pkg/b.py': 'def g():\n    pass\n'})
    assert hits(data, 'f')[0].target.path == 'pkg/b.py'


def test_local_import():
    data = rows({'pkg/a.py': 'def f():\n    from .b import g\n    g()\n',
                 'pkg/b.py': 'def g():\n    pass\n'})
    assert hits(data, 'f')[0].target.name == 'g'


@pytest.mark.parametrize('body', ['    g()\n    from .b import g\n',
    '    if flag:\n        from .b import g\n    g()\n',
    '    g = factory()\n    g()\n', '    g()\n    g = factory()\n'])
def test_ambiguous_local_binding(body):
    data = rows({'pkg/a.py': 'from .b import g\ndef f():\n'+body,
                 'pkg/b.py': 'def g():\n    pass\n'})
    assert not hits(data, 'f')


def test_parameter_shadows_module_import():
    data = rows({'pkg/a.py': 'from .b import g\ndef f(g):\n    g()\n',
                 'pkg/b.py': 'def g():\n    pass\n'})
    assert not hits(data, 'f')


def test_module_rebinding():
    data = rows({'pkg/a.py': 'from .b import g\ng = factory()\ndef f():\n    g()\n',
                 'pkg/b.py': 'def g():\n    pass\n'})
    assert not hits(data, 'f')


def test_duplicate_names_no_global_guess():
    data = rows({'a.py': 'def f():\n    g()\n    adapter.g()\n',
                 'b.py': 'def g():\n    pass\n', 'c.py': 'def g():\n    pass\n'})
    assert not hits(data, 'f')


def test_duplicate_definitions_ambiguous():
    data = rows({'a.py': 'def f():\n    g()\ndef g():\n    pass\ndef g():\n    pass\n'})
    assert not hits(data, 'f')


def test_self_and_super_and_inheritance():
    data = rows({'pkg/base.py': 'class Base:\n    def go(self):\n        pass\n',
        'pkg/sub.py': 'from .base import Base as Parent\nclass Child(Parent):\n    def go(self):\n        super().go()\n        self.other()\n    def other(self):\n        pass\n'})
    assert targets(data, 'Child.go') == {('super().go', 'pkg/base.py', 'Base.go', 'call'),
        ('self.other', 'pkg/sub.py', 'Child.other', 'call')}
    assert targets(data, 'Child') == {('Parent', 'pkg/base.py', 'Base', 'inherits')}


def test_inherited_method_single_base():
    data = rows({'a.py': 'class Base:\n    def go(self):\n        pass\nclass Child(Base):\n    def f(self):\n        self.go()\n'})
    assert hits(data, 'Child.f')[0].target.name == 'Base.go'


def test_multiple_inheritance_not_guessed():
    data = rows({'a.py': 'class A:\n    def go(self):\n        pass\nclass B:\n    def go(self):\n        pass\nclass C(A,B):\n    def f(self):\n        super().go()\n'})
    assert not hits(data, 'C.f')


def test_cycle_is_bounded():
    data = rows({'a.py': 'class A(B):\n    def f(self):\n        self.go()\nclass B(A):\n    pass\n'})
    assert not hits(data, 'A.f')


def test_classmethod_receiver_and_staticmethod():
    data = rows({'a.py': 'class A:\n    @classmethod\n    def f(cls):\n        cls.go()\n    @staticmethod\n    def bad(self):\n        self.go()\n    def go(self):\n        pass\n'})
    assert hits(data, 'A.f')[0].target.name == 'A.go'
    assert not hits(data, 'A.bad')


def test_fragments_grouped_as_one_definition():
    data = rows({'a.py': 'def f():\n    g()\ndef g():\n'+''.join('    print(123456789)\n' for _ in range(200))})
    index = SymbolIndex(data)
    ref = hits(data, 'f')[0]
    assert len(index.symbols[ref.target]) > 1


def test_repository_and_commit_isolation():
    caller = rows({'a.py': 'from b import g\ndef f():\n    g()\n'})
    assert not hits(caller + rows({'b.py': 'def g():\n    pass\n'}, repo='other/r'), 'f')
    assert not hits(caller + rows({'b.py': 'def g():\n    pass\n'}, commit='def'), 'f')


def test_missing_legacy_and_invalid_metadata_are_skipped():
    data = rows({'a.py': 'def f():\n    g()\ndef g():\n    pass\n'})
    for raw in ('', 'bad json', '{"definition_line":1}'):
        modified = [dict(m, dependency_facts=raw) for m in data]
        assert not hits(modified, 'f')


def test_same_stem_different_module():
    data = rows({'pkg/a.py': 'from .b import g\ndef f():\n    g()\n',
                 'pkg/b.py': 'def g():\n    pass\n', 'other/b.py': 'def g():\n    pass\n'})
    assert hits(data, 'f')[0].target.path == 'pkg/b.py'


def test_unknown_base_does_not_turn_multiple_inheritance_into_single():
    data = rows({'a.py': 'class A:\n    def go(self):\n        pass\nclass C(factory(), A):\n    def f(self):\n        super().go()\n'})
    assert not hits(data, 'C.f')


def test_class_binding_may_override_method():
    data = rows({'a.py': 'class A:\n    def go(self):\n        pass\n    go = replacement\n    def f(self):\n        self.go()\n'})
    assert not hits(data, 'A.f')
