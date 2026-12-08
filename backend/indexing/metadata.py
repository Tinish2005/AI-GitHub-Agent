"""
Metadata extractor for `CodeChunk` objects.

For each chunk we compute:
    - A SHA-256 content hash (for change detection + dedup in later loops).
    - The dotted module path derived from the file path.
    - The set of top-level imports visible in the file the chunk lives in.
    - The set of function/method call names referenced inside the chunk.

Design notes:
    - File-level imports are computed once per file and cached, so a file
      with N chunks is only re-parsed once.
    - All returned collections are tuples (immutable, hashable) sorted
      alphabetically for deterministic output.
"""

from __future__ import annotations

import ast
import hashlib
import textwrap
from pathlib import Path

from backend.indexing.models import ChunkMetadata, CodeChunk
from backend.indexing.dependency_extraction import FileDependencyFacts, extract_file_dependencies


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_metadata(
    chunk: CodeChunk,
    *,
    project_root: Path | None = None,
) -> ChunkMetadata:
    """
    Build a `ChunkMetadata` for a single chunk.

    `project_root`, when provided, is used to compute the chunk's dotted
    `module_path` (e.g. `backend.indexing.ast_parser`). When omitted, the
    module path falls back to the file's stem (e.g. `ast_parser`).
    """
    file_imports = _extract_file_imports(chunk.file_path)
    text = _read_source(chunk.file_path)
    dependencies = extract_file_dependencies(text)
    chunk_calls = (
        _fragment_calls(chunk, text)
        if chunk.is_fragment else _extract_calls(chunk.source)
    )
    return ChunkMetadata(
        qualified_name=chunk.qualified_name,
        file_path=chunk.file_path,
        module_path=_derive_module_path(chunk.file_path, project_root),
        content_hash=_content_hash(chunk.source),
        imports=file_imports,
        calls=chunk_calls,
        dependency_facts=dependencies.for_chunk(chunk) if dependencies is not None else None,
    )


def extract_metadata_for_chunks(
    chunks: list[CodeChunk],
    *,
    project_root: Path | None = None,
    file_sources: dict[Path, str] | None = None,
) -> list[ChunkMetadata]:
    """
    Build metadata for a batch of chunks, caching file-level imports.

    Two chunks from the same file share the same `imports` tuple, so we
    parse each file's imports exactly once. Fragment call locations are also
    cached per file, since a source excerpt may not parse by itself.

    `file_sources` maps a file path to its full text. Use it when the files
    are not on disk (for example, files fetched from the GitHub API): the
    imports are then read from that text instead of from a file on disk.
    """
    imports_cache: dict[Path, tuple[str, ...]] = {}
    result: list[ChunkMetadata] = []
    calls_cache: dict[Path, list[tuple[int, str]] | None] = {}
    dependency_cache: dict[Path, FileDependencyFacts | None] = {}
    source_cache: dict[Path, str | None] = {}

    for chunk in chunks:
        if chunk.file_path not in source_cache:
            source_cache[chunk.file_path] = (
                file_sources[chunk.file_path]
                if file_sources is not None and chunk.file_path in file_sources
                else _read_source(chunk.file_path)
            )
            dependency_cache[chunk.file_path] = extract_file_dependencies(source_cache[chunk.file_path])
        dependencies = dependency_cache[chunk.file_path]
        file_imports = imports_cache.get(chunk.file_path)
        if file_imports is None:
            if file_sources is not None and chunk.file_path in file_sources:
                file_imports = _imports_from_text(
                    file_sources[chunk.file_path], str(chunk.file_path)
                )
            else:
                file_imports = _extract_file_imports(chunk.file_path)
            imports_cache[chunk.file_path] = file_imports

        if chunk.is_fragment and chunk.file_path not in calls_cache:
            calls_cache[chunk.file_path] = _calls_with_lines(source_cache[chunk.file_path])
        calls = (
            _fragment_calls(chunk, None, indexed=calls_cache.get(chunk.file_path))
            if chunk.is_fragment else _extract_calls(chunk.source)
        )

        result.append(
            ChunkMetadata(
                qualified_name=chunk.qualified_name,
                file_path=chunk.file_path,
                module_path=_derive_module_path(chunk.file_path, project_root),
                content_hash=_content_hash(chunk.source),
                imports=file_imports,
                calls=calls,
                dependency_facts=dependencies.for_chunk(chunk) if dependencies is not None else None,
            )
        )

    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _content_hash(source: str) -> str:
    """Return the lowercase hex SHA-256 of the chunk source."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _derive_module_path(file_path: Path, project_root: Path | None) -> str:
    """
    Convert a file path into a dotted Python module path.

    Example:
        file_path    = /repo/backend/indexing/ast_parser.py
        project_root = /repo
        result       = "backend.indexing.ast_parser"

    Falls back to the file's stem when project_root is missing or unrelated.
    """
    if project_root is not None:
        try:
            relative = file_path.resolve().relative_to(project_root.resolve())
        except ValueError:
            return file_path.stem
        parts = list(relative.with_suffix("").parts)
        # Strip a trailing __init__ — modules are addressed by their package.
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts) if parts else file_path.stem
    return file_path.stem


def _extract_file_imports(file_path: Path) -> tuple[str, ...]:
    """
    Return the deduped, sorted tuple of top-level imports for a file.

    Handles both `import x` and `from a.b import c` styles. Missing or
    unparseable files yield an empty tuple instead of raising.
    """
    if not file_path.is_file():
        return ()

    try:
        text = file_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return ()
    return _imports_from_text(text, str(file_path))


def _imports_from_text(text: str, filename: str) -> tuple[str, ...]:
    """Return the deduped, sorted imports found in Python source text."""
    try:
        tree = ast.parse(text, filename=filename)
    except (SyntaxError, ValueError):
        return ()

    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)

    return tuple(sorted(names))


def _read_source(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _calls_with_lines(text: str | None) -> list[tuple[int, str]] | None:
    if text is None:
        return None
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    return [(n.lineno, n.func.id if isinstance(n.func, ast.Name) else n.func.attr)
            for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))]


def _fragment_calls(chunk: CodeChunk, text: str | None, *, indexed: list[tuple[int, str]] | None = None) -> tuple[str, ...]:
    calls = indexed if indexed is not None else _calls_with_lines(text)
    if calls is None:
        return _extract_calls(chunk.source)
    return tuple(sorted({name for line, name in calls if chunk.start_line <= line <= chunk.end_line}))


def _extract_calls(source: str) -> tuple[str, ...]:
    """
    Return the deduped, sorted tuple of call names found in a chunk.

    For `foo()` we record "foo"; for `obj.bar()` we record "bar".
    Unparseable source yields an empty tuple.
    """
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return ()

    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)

    return tuple(sorted(names))