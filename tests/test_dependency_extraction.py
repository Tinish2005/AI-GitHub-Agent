"""Offline tests for raw dependency evidence (not graph resolution)."""
from pathlib import Path

import pytest

from backend.indexing.ast_parser import parse_source
from backend.indexing.dependency_extraction import extract_file_dependencies
from backend.indexing.metadata import extract_metadata, extract_metadata_for_chunks
from backend.indexing.models import DependencyFacts
from tests.test_index_safety import _store

PATH = Path('src/pkg/session.py')
SOURCE = '''import pkg.transport as t
import pkg.tools
from .base import Base as Parent
from .. import helpers
from . import *

class Session(Parent, t.Mixin):
    initialize()
    def send(self, adapter):
        from .utils import prepare as prep
        self.send()
        adapter.send()
        super().send()
        t.execute()
        prep()
        def nested():
            hidden()
        return factory().run()

async def work():
    await helpers.start()
'''


def _metadata(source=SOURCE):
    chunks = parse_source(source, PATH)
    return chunks, extract_metadata_for_chunks(chunks, file_sources={PATH: source})


def _facts(name, source=SOURCE):
    _, metas = _metadata(source)
    return next(m.dependency_facts for m in metas if m.qualified_name == name)


def test_receiver_names_are_preserved():
    facts = _facts('Session.send')
    calls = {c.expression for c in facts.call_sites}
    assert {'self.send', 'adapter.send', 'super().send', 't.execute', 'prep'} <= calls
    assert 'send' not in calls


def test_absolute_import_alias_and_dotted_import_binding():
    imports = _facts('Session.send').module_imports
    assert (imports[0].module, imports[0].local_name, imports[0].level) == ('pkg.transport', 't', 0)
    assert (imports[1].module, imports[1].local_name) == ('pkg.tools', 'pkg')


def test_relative_imports_and_wildcard_remain_raw():
    a, b, c = _facts('Session.send').module_imports[2:]
    assert (a.module, a.imported_name, a.local_name, a.level) == ('base', 'Base', 'Parent', 1)
    assert (b.module, b.imported_name, b.level) == ('', 'helpers', 2)
    assert c.imported_name == '*' and c.level == 1


def test_local_imports_are_not_exported_to_other_owners():
    facts = _facts('Session.send')
    binding, = facts.local_imports
    assert (binding.module, binding.imported_name, binding.local_name, binding.line) == ('utils', 'prepare', 'prep', 10)
    assert _facts('work').local_imports == ()


def test_inheritance_preserves_alias_and_qualified_base():
    assert _facts('Session').base_classes == ('Parent', 't.Mixin')
    assert _facts('Session.send').base_classes == ()


def test_class_calls_do_not_include_method_calls():
    assert {c.expression for c in _facts('Session').call_sites} == {'initialize'}


def test_nested_and_dynamic_targets_not_guessed():
    calls = {c.expression for c in _facts('Session.send').call_sites}
    assert 'hidden' not in calls and 'run' not in calls and 'factory().run' not in calls
    assert 'factory' in calls


def test_async_calls_and_real_line_numbers():
    facts = _facts('work')
    assert facts.definition_line == 20
    assert [(c.expression, c.line) for c in facts.call_sites] == [('helpers.start', 21)]


def test_fragment_calls_are_scoped_to_actual_lines():
    source = 'def long():\n    import pkg as p\n' + ''.join(f'    p.call_{i}()\n' for i in range(200))
    chunks, metas = _metadata(source)
    assert len(chunks) >= 3
    for chunk, meta in zip(chunks, metas):
        facts = meta.dependency_facts
        assert facts.definition_line == 1
        assert facts.local_imports[0].local_name == 'p'
        assert all(chunk.start_line <= c.line <= chunk.end_line for c in facts.call_sites)
        assert {c.expression for c in facts.call_sites} == {f'p.call_{i}' for i in range(200) if chunk.start_line <= i + 3 <= chunk.end_line}


def test_duplicate_definitions_keep_distinct_line_identity():
    source = 'def f():\n    a()\n\ndef f():\n    b()\n'
    _, metas = _metadata(source)
    assert [m.dependency_facts.definition_line for m in metas] == [1, 4]
    assert [m.dependency_facts.call_sites[0].expression for m in metas] == ['a', 'b']


def test_full_source_parse_cached_per_file(monkeypatch):
    from backend.indexing import metadata
    calls = []
    original = metadata.extract_file_dependencies
    def spy(source):
        calls.append(source)
        return original(source)
    monkeypatch.setattr(metadata, 'extract_file_dependencies', spy)
    _metadata()
    assert calls == [SOURCE]


@pytest.mark.parametrize('source', [None, 'def broken('])
def test_missing_or_invalid_source_has_no_evidence(source):
    assert extract_file_dependencies(source) is None


def test_missing_file_keeps_legacy_metadata(tmp_path):
    chunk, = parse_source('def f():\n    a()\n', tmp_path / 'missing.py')
    meta = extract_metadata(chunk)
    assert meta.calls == ('a',)
    assert meta.dependency_facts is None


def test_single_chunk_disk_extraction(tmp_path):
    path = tmp_path / 'session.py'
    path.write_text(SOURCE, encoding='utf-8')
    chunk = next(c for c in parse_source(SOURCE, path) if c.qualified_name == 'Session.send')
    assert extract_metadata(chunk).dependency_facts == _facts('Session.send')


def test_vector_store_round_trip_and_old_index_compatibility(tmp_path):
    chunks, metas = _metadata()
    store = _store(tmp_path)
    store.add_chunks(chunks, metas, extra_metadata={'repo': 'o/r'})
    old_chunk, = parse_source('def old():\n    pass\n', Path('old.py'))
    store.add_chunks([old_chunk], extra_metadata={'repo': 'o/old'})
    loaded = _store(tmp_path).all_metadata()
    for meta in metas:
        raw = next(m for m in loaded if m['qualified_name'] == meta.qualified_name)
        assert DependencyFacts.model_validate_json(raw['dependency_facts']) == meta.dependency_facts
        assert raw['repo'] == 'o/r'
    assert 'dependency_facts' not in next(m for m in loaded if m['repo'] == 'o/old')
    assert _store(tmp_path).query('old', repo='o/old')


def test_conditionally_imported_names_are_not_direct_bindings():
    source = 'if flag:\n    import pkg as p\ndef f():\n    if flag:\n        import alt as a\n    p.go()\n'
    facts = _facts('f', source)
    assert facts.module_imports == facts.local_imports == ()
    assert facts.call_sites[0].expression == 'p.go'
