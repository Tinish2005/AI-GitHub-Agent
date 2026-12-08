"""Collect conservative AST dependency evidence, without resolving symbols.

Only indexed top-level functions, classes and direct methods are owners.
Direct imports are recorded including aliases and relative levels. Nested
scope bodies and dynamic call targets (except super().method) are excluded.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

from backend.indexing.models import CallSite, CodeChunk, DependencyFacts, ImportBinding

_Symbol = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (*_FUNCTIONS, ast.ClassDef, ast.Lambda)


def _dotted(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    elif (parts and isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id == "super" and not node.args and not node.keywords):
        parts.append("super()")
    else:
        return None
    return ".".join(reversed(parts))


def _imports(body: list[ast.stmt]) -> tuple[ImportBinding, ...]:
    out = []
    for node in body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append(ImportBinding(module=alias.name,
                    local_name=alias.asname or alias.name.split(".")[0], line=node.lineno))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                out.append(ImportBinding(module=node.module or "", imported_name=alias.name,
                    local_name=alias.asname or alias.name, level=node.level, line=node.lineno))
    return tuple(out)


def _calls(body: list[ast.stmt]) -> tuple[CallSite, ...]:
    out = set()
    stack: list[ast.AST] = list(reversed(body))
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPES):
            continue
        if isinstance(node, ast.Call):
            target = _dotted(node.func)
            if target is not None:
                out.add((node.lineno, target))
        stack.extend(reversed(list(ast.iter_child_nodes(node))))
    return tuple(CallSite(expression=target, line=line) for line, target in sorted(out))


def _uncertain(body: list[ast.stmt], *, arguments: ast.arguments | None = None,
               receiver: str | None = None) -> tuple[str, ...]:
    """Collect names that may shadow a binding; deliberately over-approximate."""
    names: set[str] = set()
    if arguments:
        args = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
        args.extend(a for a in (arguments.vararg, arguments.kwarg) if a is not None)
        names.update(a.arg for a in args if a.arg != receiver)
    direct = {id(n) for n in body}
    stack: list[ast.AST] = list(body)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if id(n) not in direct or arguments is not None:
                names.add(n.name)
            continue
        if isinstance(n, ast.Lambda):
            continue
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)) and id(n) not in direct:
            names.update(a.asname or (a.name.split('.')[0] if isinstance(n, ast.Import) else a.name) for a in n.names)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            names.update(n.names)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            names.add(n.name)
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            names.add(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            names.add(n.rest)
        stack.extend(ast.iter_child_nodes(n))
    return tuple(sorted(names))


@dataclass(frozen=True)
class _Owner:
    start: int
    end: int
    definition_line: int
    local_imports: tuple[ImportBinding, ...]
    calls: tuple[CallSite, ...]
    bases: tuple[str, ...]
    uncertain: tuple[str, ...]
    receiver: str | None


def _owner(node: _Symbol, *, method: bool = False) -> _Owner:
    bases = ()
    if isinstance(node, ast.ClassDef):
        bases = tuple(_dotted(base) or "<dynamic>" for base in node.bases)
    args = node.args if isinstance(node, _FUNCTIONS) else None
    positional = [*args.posonlyargs, *args.args] if args else []
    receiver = None
    if method and positional and positional[0].arg in ('self', 'cls'):
        # Unknown decorators can change binding semantics. Recognize only classmethod or none.
        if all(isinstance(d, ast.Name) and d.id == 'classmethod' for d in node.decorator_list):
            receiver = positional[0].arg
    return _Owner(min([node.lineno, *(d.lineno for d in node.decorator_list)]),
        node.end_lineno or node.lineno, node.lineno, _imports(node.body), _calls(node.body), bases,
        _uncertain(node.body, arguments=args, receiver=receiver), receiver)


@dataclass(frozen=True)
class FileDependencyFacts:
    module_imports: tuple[ImportBinding, ...]
    owners: dict[str, tuple[_Owner, ...]]
    module_uncertain_names: tuple[str, ...]

    def for_chunk(self, chunk: CodeChunk) -> DependencyFacts | None:
        # Match actual source range, including when symbols have overloads.
        matches = [owner for owner in self.owners.get(chunk.qualified_name, ())
                   if owner.start <= chunk.start_line <= chunk.end_line <= owner.end]
        if len(matches) != 1:
            return None
        owner = matches[0]
        return DependencyFacts(definition_line=owner.definition_line,
            module_imports=self.module_imports, local_imports=owner.local_imports,
            call_sites=tuple(c for c in owner.calls if chunk.start_line <= c.line <= chunk.end_line),
            base_classes=owner.bases if chunk.start_line <= owner.definition_line <= chunk.end_line else (),
            module_uncertain_names=self.module_uncertain_names, local_uncertain_names=owner.uncertain,
            receiver=owner.receiver)


def extract_file_dependencies(source: str | None) -> FileDependencyFacts | None:
    """Parse full source once; missing/invalid source yields no new evidence."""
    if source is None:
        return None
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None
    owners: dict[str, list[_Owner]] = {}
    for node in tree.body:
        if isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            owners.setdefault(node.name, []).append(_owner(node))
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, _FUNCTIONS):
                    owners.setdefault(f"{node.name}.{method.name}", []).append(_owner(method, method=True))
    return FileDependencyFacts(_imports(tree.body), {name: tuple(items) for name, items in owners.items()}, _uncertain(tree.body))
