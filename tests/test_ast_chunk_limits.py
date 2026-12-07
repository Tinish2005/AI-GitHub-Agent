"""Regression tests for bounded AST chunking and truthful source coordinates."""
from pathlib import Path

from backend.indexing.ast_parser import MAX_CHUNK_CHARS, MAX_CHUNK_LINES, parse_source
from backend.indexing.metadata import extract_metadata_for_chunks
from backend.rag.context import assemble_context
from tests.test_index_safety import _store

PATH = Path('src/example.py')


def _long_function():
    return 'def work():\n' + ''.join(f'    value_{i} = call_{i}({i})\n' for i in range(210)) + '    return value_209\n'


def test_oversized_function_sections_cover_all_nonblank_source_lines():
    text = _long_function()
    chunks = parse_source(text, PATH)
    assert len(chunks) > 2
    assert all(c.qualified_name == 'work' and c.is_fragment for c in chunks)
    assert all(len(c.source) <= MAX_CHUNK_CHARS and c.line_count <= MAX_CHUNK_LINES for c in chunks)
    assert '\n'.join(c.source for c in chunks) == text.rstrip('\n')
    assert all(a.end_line + 1 == b.start_line for a, b in zip(chunks, chunks[1:]))


def test_large_class_keeps_header_and_attributes_without_duplicate_methods():
    text = ('class Big(Base):\n    """Class docs."""\n    before = 1\n'
            + ''.join(f'    def m{i}(self):\n        return {i}\n\n' for i in range(80))
            + '    after = 2\n')
    chunks = parse_source(text, PATH)
    sections = [c for c in chunks if c.qualified_name == 'Big']
    assert len(sections) == 2
    assert 'class Big(Base):' in sections[0].source and 'before = 1' in sections[0].source
    assert 'after = 2' in sections[-1].source
    assert all(c.is_fragment and 'def m' not in c.source for c in sections)
    assert all(c.docstring == 'Class docs.' for c in sections)
    methods = [c for c in chunks if c.parent == 'Big']
    assert len(methods) == 80 and all(not c.is_fragment for c in methods)
    for c in sections:
        assert c.source == '\n'.join(text.splitlines()[c.start_line - 1:c.end_line])


def test_large_method_retains_class_identity_and_line_ranges():
    text = 'class Worker:\n' + '\n'.join('    ' + line for line in _long_function().splitlines()) + '\n'
    chunks = parse_source(text, PATH)
    methods = [c for c in chunks if c.parent == 'Worker']
    assert len(methods) > 2
    assert all(c.qualified_name == 'Worker.work' and c.is_fragment for c in methods)
    for c in methods:
        assert c.source == '\n'.join(text.splitlines()[c.start_line - 1:c.end_line])


def test_decorators_are_included_in_source_and_coordinates():
    text = 'class Box:\r\n    @staticmethod\r\n    def value():\r\n        return 42\r\n'
    method = next(c for c in parse_source(text, PATH) if c.parent)
    assert method.start_line == 2 and method.end_line == 4
    assert method.source.startswith('    @staticmethod\n')
    assert not method.is_fragment


def test_small_class_remains_complete():
    chunks = parse_source('class Small:\n    def f(self):\n        return 1\n', PATH)
    assert len(chunks) == 2
    assert all(not c.is_fragment for c in chunks)
    assert 'def f' in chunks[0].source


def test_single_overlong_line_is_not_cut_or_dropped():
    line = '    text = ' + repr('a' * (MAX_CHUNK_CHARS + 100))
    chunks = parse_source('def f():\n' + line + '\n    return text\n', PATH)
    assert any(c.source == line for c in chunks)
    assert all(c.line_count == 1 for c in chunks if len(c.source) > MAX_CHUNK_CHARS)


def test_fragment_calls_come_from_original_source_with_correct_coordinates():
    text = _long_function()
    chunks = parse_source(text, PATH)
    metas = extract_metadata_for_chunks(chunks, file_sources={PATH: text})
    for c, m in zip(chunks, metas):
        expected = {f'call_{i}' for i in range(210) if c.start_line <= i + 2 <= c.end_line}
        assert set(m.calls) == expected


def test_sections_have_stable_distinct_vector_ids_and_context_labels(tmp_path):
    chunks = parse_source(_long_function(), PATH)
    store = _store(tmp_path)
    ids = store.add_chunks(chunks, extra_metadata={'repo': 'o/r'})
    assert len(ids) == len(set(ids)) == len(chunks)
    assert store.add_chunks(chunks, extra_metadata={'repo': 'o/r'}) == ids
    assert store.count() == len(chunks)
    results = store.query('work', top_k=2, repo='o/r')
    assert all(r.metadata['is_fragment'] == 'true' for r in results)
    context = assemble_context(results)
    assert '[source section]' in context.text
    assert context.used_chars <= 6000


def test_line_limit_applies_even_to_short_lines():
    chunks = parse_source('def f():\n' + '    pass\n' * 200, PATH)
    assert len(chunks) == 3
    assert all(c.line_count <= MAX_CHUNK_LINES for c in chunks)
