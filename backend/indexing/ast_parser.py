"""
AST-based parser for Python source files.

Walks a Python file's abstract syntax tree and produces a list of `CodeChunk`s
— small functions/classes/methods stay intact; oversized symbols are split into
line-aligned sections, with methods indexed independently of large classes.
Functions marked @overload are type-hint stubs and are skipped when the real
function is defined too (small, intact class chunks still contain them).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable

from backend.indexing.models import ChunkType, CodeChunk

# Type alias for "anything we treat as a function-like node".
FuncNode = ast.FunctionDef | ast.AsyncFunctionDef

# Character rather than token limits: matches the context assembler's units.
MAX_CHUNK_CHARS = 3000
MAX_CHUNK_LINES = 90


def _is_overload(node: FuncNode) -> bool:
    """True for a function marked @overload (also typing.overload, t.overload, ...)."""
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Name) and decorator.id == "overload":
            return True
        if isinstance(decorator, ast.Attribute) and decorator.attr == "overload":
            return True
    return False


def _skip_stubs(nodes: Iterable[FuncNode]) -> list[FuncNode]:
    """Drop @overload type-hint stubs, but only when the real function is also defined.

    The stubs hold no logic, and they would otherwise fill the search results
    with near-identical one-line chunks. A name that has only stubs keeps them.
    """
    nodes = list(nodes)
    implemented = {n.name for n in nodes if not _is_overload(n)}
    return [n for n in nodes if not (_is_overload(n) and n.name in implemented)]


def _function_chunk_type(node: FuncNode, *, is_method: bool) -> ChunkType:
    """Map an AST node to the correct `ChunkType`."""
    if isinstance(node, ast.AsyncFunctionDef):
        return ChunkType.ASYNC_METHOD if is_method else ChunkType.ASYNC_FUNCTION
    return ChunkType.METHOD if is_method else ChunkType.FUNCTION


def _build_chunk(
    node: ast.AST,
    *,
    source: str,
    file_path: Path,
    chunk_type: ChunkType,
    name: str,
    qualified_name: str,
    parent: str | None,
) -> CodeChunk | None:
    """Construct a `CodeChunk` from an AST node, returning None if extraction fails."""
    segment = ast.get_source_segment(source, node)
    if segment is None or not segment.strip():
        return None

    start_line = getattr(node, "lineno", None)
    end_line = getattr(node, "end_lineno", None)
    if start_line is None or end_line is None:
        return None

    docstring: str | None = None
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        docstring = ast.get_docstring(node)

    return CodeChunk(
        chunk_type=chunk_type,
        name=name,
        qualified_name=qualified_name,
        source=segment,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        docstring=docstring,
        parent=parent,
    )


def _iter_methods(class_node: ast.ClassDef) -> Iterable[FuncNode]:
    """Yield only direct method definitions inside a class body."""
    for child in class_node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield child


def _start(node: FuncNode | ast.ClassDef) -> int:
    return min([node.lineno, *(d.lineno for d in node.decorator_list)])


def _fits(lines: list[str], start: int, end: int) -> bool:
    return end - start + 1 <= MAX_CHUNK_LINES and len("\n".join(lines[start - 1:end])) <= MAX_CHUNK_CHARS


def _sections(chunk: CodeChunk, lines: list[str], start: int, end: int) -> list[CodeChunk]:
    """Split a contiguous source range without inventing lines or symbol names.

    Keep an indivisible overlong source line intact. A section is a retrieval
    excerpt, not necessarily an independently executable Python program.
    """
    out = []
    while start <= end:
        while start <= end and not lines[start - 1].strip():
            start += 1
        if start > end:
            break
        stop = start
        size = len(lines[start - 1])
        while stop < end and stop - start + 1 < MAX_CHUNK_LINES:
            extra = 1 + len(lines[stop])
            if size + extra > MAX_CHUNK_CHARS:
                break
            size += extra
            stop += 1
        last = stop
        while last > start and not lines[last - 1].strip():
            last -= 1
        out.append(chunk.model_copy(update={
            "source": "\n".join(lines[start - 1:last]),
            "start_line": start, "end_line": last, "is_fragment": True,
        }))
        start = stop + 1
    return out


def _bounded(chunk: CodeChunk, node: FuncNode | ast.ClassDef, lines: list[str]) -> list[CodeChunk]:
    start, end = _start(node), chunk.end_line
    if _fits(lines, start, end):
        # Retain decorators which ast.get_source_segment omits.
        if start != chunk.start_line:
            return [chunk.model_copy(update={"start_line": start, "source": "\n".join(lines[start - 1:end])})]
        return [chunk]
    if isinstance(node, ast.ClassDef):
        # Keep the class declaration, docstring and non-method body regions;
        # the direct methods (including overload stubs) are handled separately.
        out = []
        cursor = start
        for method in _iter_methods(node):
            out.extend(_sections(chunk, lines, cursor, _start(method) - 1))
            cursor = method.end_lineno + 1
        out.extend(_sections(chunk, lines, cursor, end))
        return out
    return _sections(chunk, lines, start, end)


def parse_source(source: str, file_path: Path) -> list[CodeChunk]:
    """Parse a Python source string into a flat list of `CodeChunk`s."""
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    lines = source.split("\n")
    try:
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError:
        return []

    chunks: list[CodeChunk] = []

    top_level_functions = _skip_stubs(
        n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    )

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node not in top_level_functions:
                continue
            chunk = _build_chunk(
                node,
                source=source,
                file_path=file_path,
                chunk_type=_function_chunk_type(node, is_method=False),
                name=node.name,
                qualified_name=node.name,
                parent=None,
            )
            if chunk is not None:
                chunks.extend(_bounded(chunk, node, lines))

        elif isinstance(node, ast.ClassDef):
            class_chunk = _build_chunk(
                node,
                source=source,
                file_path=file_path,
                chunk_type=ChunkType.CLASS,
                name=node.name,
                qualified_name=node.name,
                parent=None,
            )
            if class_chunk is not None:
                chunks.extend(_bounded(class_chunk, node, lines))

            for method in _skip_stubs(_iter_methods(node)):
                method_chunk = _build_chunk(
                    method,
                    source=source,
                    file_path=file_path,
                    chunk_type=_function_chunk_type(method, is_method=True),
                    name=method.name,
                    qualified_name=f"{node.name}.{method.name}",
                    parent=node.name,
                )
                if method_chunk is not None:
                    chunks.extend(_bounded(method_chunk, method, lines))

    return chunks


def parse_file(file_path: Path) -> list[CodeChunk]:
    """Read a `.py` file from disk and return its chunks."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Source file not found: {file_path}")
    if file_path.suffix != ".py":
        raise ValueError(f"Only .py files are supported: {file_path}")

    source = file_path.read_text(encoding="utf-8")
    return parse_source(source, file_path)


def parse_directory(
    directory: Path,
    *,
    exclude_dirs: frozenset[str] = frozenset(
        {".venv", "venv", "__pycache__", ".git", "node_modules"}
    ),
) -> list[CodeChunk]:
    """Recursively parse every `.py` file under `directory`."""
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    all_chunks: list[CodeChunk] = []
    for path in directory.rglob("*.py"):
        if any(part in exclude_dirs for part in path.parts):
            continue
        all_chunks.extend(parse_file(path))
    return all_chunks