"""Conservative static symbol candidates from one indexed snapshot.

No execution, network access, or guessing from a globally unique short name.
Results are static evidence, not proof of Python runtime dispatch.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterable

from pydantic import ValidationError

from backend.indexing.models import DependencyFacts, ImportBinding


@dataclass(frozen=True, order=True)
class SymbolKey:
    repo: str
    snapshot: str
    path: str
    name: str
    definition_line: int


@dataclass(frozen=True)
class ResolvedReference:
    target: SymbolKey
    kind: str
    expression: str
    line: int


def _path_module(meta: dict[str, str]) -> tuple[str, str] | None:
    path = PurePosixPath(meta.get('file_path', '').replace('\\', '/'))
    if path.suffix != '.py' or '..' in path.parts:
        return None
    parts = list(path.with_suffix('').parts)
    package = parts[-1] == '__init__'
    if package:
        parts.pop()
    if path.is_absolute() or (parts and parts[0].endswith(':')):
        module = meta.get('module_path', '')
        # A bare stem is insufficient to identify a nested absolute module.
        if not module or '.' not in module:
            return None
    else:
        if parts and parts[0] == 'src':
            parts.pop(0)
        module = '.'.join(parts)
    if not module or not all(p.isidentifier() for p in module.split('.')):
        return None
    return module, module if package else module.rpartition('.')[0]


def _scope(meta: dict[str, str]) -> tuple[str, str]:
    return meta.get('repo', ''), meta.get('commit') or meta.get('ref', '')


class SymbolIndex:
    """Group fragments by definition; preserve duplicate definition identities."""

    def __init__(self, metadatas: Iterable[dict[str, str]]):
        self.symbols: dict[SymbolKey, list[int]] = defaultdict(list)
        self._names: dict[tuple[str, str, str, str], set[SymbolKey]] = defaultdict(set)
        self._rows: dict[int, tuple[SymbolKey, str, str, DependencyFacts]] = {}
        self._kinds: dict[SymbolKey, str] = {}
        for i, meta in enumerate(metadatas):
            raw = meta.get('dependency_facts')
            modules = _path_module(meta)
            name = meta.get('qualified_name')
            if not raw or not modules or not name:
                continue
            try:
                facts = DependencyFacts.model_validate_json(raw)
            except (ValidationError, ValueError, TypeError):
                continue
            if facts.module_uncertain_names is None or facts.local_uncertain_names is None:
                continue  # legacy evidence: no safe binding analysis
            scope = _scope(meta)
            key = SymbolKey(*scope, meta['file_path'].replace('\\', '/'), name, facts.definition_line)
            module, package = modules
            self.symbols[key].append(i)
            self._names[(*scope, module, name)].add(key)
            self._rows[i] = (key, module, package, facts)
            self._kinds[key] = meta.get('chunk_type', '')

    def _lookup(self, source: SymbolKey, module: str, name: str) -> SymbolKey | None:
        matches = self._names.get((source.repo, source.snapshot, module, name), ())
        return next(iter(matches)) if len(matches) == 1 else None

    def _absolute_import(self, binding: ImportBinding, package: str) -> str | None:
        if not binding.level:
            return binding.module
        parts = package.split('.') if package else []
        if binding.level > len(parts):
            return None
        prefix = parts[:len(parts) - binding.level + 1]
        return '.'.join([*prefix, *([binding.module] if binding.module else [])])

    def _resolve_name(self, row: tuple, expression: str, line: int, *, base=False) -> SymbolKey | None:
        key, module, package, facts = row
        root, *tail = expression.split('.')
        if not root or any(not p.isidentifier() for p in [root, *tail]):
            return None
        local = () if base else facts.local_imports
        if root in facts.module_uncertain_names or (not base and root in facts.local_uncertain_names):
            return None
        if '*' in facts.module_uncertain_names or (not base and '*' in facts.local_uncertain_names):
            return None
        bindings = [b for b in local if b.local_name == root]
        if bindings:
            if len(bindings) != 1 or bindings[0].line >= line:
                return None
        else:
            bindings = [b for b in facts.module_imports if b.local_name == root]
        if any(b.imported_name == '*' for b in (*local, *facts.module_imports)):
            return None
        own = self._lookup(key, module, root)
        if len(bindings) > 1 or (bindings and own and not any(b in local for b in bindings)):
            return None
        if bindings:
            b = bindings[0]
            imported = self._absolute_import(b, package)
            if imported is None:
                return None
            if b.imported_name is not None:
                parts = [*imported.split('.'), b.imported_name, *tail]
            elif b.local_name == b.module.split('.')[0] and '.' in b.module:
                parts = [root, *tail]
                if '.'.join(parts[:len(b.module.split('.'))]) != b.module:
                    return None
            else:
                parts = [*imported.split('.'), *tail]
            candidates = {hit for j in range(1, len(parts))
                          if (hit := self._lookup(key, '.'.join(parts[:j]), '.'.join(parts[j:]))) is not None}
            return next(iter(candidates)) if len(candidates) == 1 else None
        if own is None:
            return None
        if not tail:
            return own
        if self._kinds[own] == 'class' and len(tail) == 1:
            return self._lookup(key, module, expression)
        return None

    def _class_row(self, row: tuple) -> tuple | None:
        key, module, _, _ = row
        if '.' not in key.name:
            return None
        parent = self._lookup(key, module, key.name.rsplit('.', 1)[0])
        if parent is None or self._kinds[parent] != 'class':
            return None
        return next((self._rows[i] for i in self.symbols[parent]
                     if self._rows[i][3].base_classes), self._rows[self.symbols[parent][0]])

    def _method(self, row: tuple, name: str, *, parent_only: bool) -> SymbolKey | None:
        seen = set()
        for _ in range(8):
            key, module, _, facts = row
            if key in seen:
                return None
            seen.add(key)
            if not parent_only:
                if name in facts.local_uncertain_names or any(b.local_name == name for b in facts.local_imports):
                    return None
                match = self._lookup(key, module, f'{key.name}.{name}')
                if match is not None:
                    return match
                # Duplicate methods are ambiguous, not missing.
                if self._names.get((key.repo, key.snapshot, module, f'{key.name}.{name}')):
                    return None
            if len(facts.base_classes) != 1:
                return None
            base = self._resolve_name(row, facts.base_classes[0], facts.definition_line, base=True)
            if base is None or self._kinds[base] != 'class':
                return None
            row = next((self._rows[i] for i in self.symbols[base] if self._rows[i][3].base_classes), self._rows[self.symbols[base][0]])
            parent_only = False
        return None

    def resolve(self, row_index: int) -> tuple[ResolvedReference, ...]:
        """Return statically supported references for one chunk's evidence."""
        row = self._rows.get(row_index)
        if row is None:
            return ()
        key, _, _, facts = row
        out = []
        for call in facts.call_sites:
            parts = call.expression.split('.')
            if len(parts) == 2 and (parts[0] == 'super()' or parts[0] == facts.receiver):
                parent = self._class_row(row)
                receiver = facts.receiver
                target = (self._method(parent, parts[1], parent_only=parts[0] == 'super()')
                          if parent and receiver and receiver not in facts.local_uncertain_names
                          and not any(b.local_name == receiver for b in facts.local_imports)
                          and (parts[0] != 'super()' or 'super' not in facts.local_uncertain_names
                               and 'super' not in facts.module_uncertain_names
                               and not any(b.local_name == 'super' for b in (*facts.local_imports, *facts.module_imports))) else None)
            else:
                target = self._resolve_name(row, call.expression, call.line)
            if target is not None:
                out.append(ResolvedReference(target, 'call', call.expression, call.line))
        for expression in facts.base_classes:
            target = self._resolve_name(row, expression, facts.definition_line, base=True)
            if target is not None and self._kinds[target] == 'class':
                out.append(ResolvedReference(target, 'inherits', expression, facts.definition_line))
        return tuple(out)
