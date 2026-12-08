"""Read-only, snapshot-scoped graph of statically resolved code symbols.

Only references supported by SymbolIndex become edges. Index positions refer
exclusively to the metadata sequence used at construction time.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable

from backend.indexing.symbol_resolution import SymbolIndex, SymbolKey


@dataclass(frozen=True, order=True)
class EdgeEvidence:
    line: int
    expression: str


@dataclass(frozen=True, order=True)
class DependencyEdge:
    source: SymbolKey
    target: SymbolKey
    kind: str
    evidence: tuple[EdgeEvidence, ...]


class DependencyGraph:
    """One node per definition, with directed call/inheritance edges.

    Multiple fragments and repeated call sites do not create duplicate edges.
    Recursive calls are retained; traversal must handle cycles separately.
    """

    def __init__(self, metadatas: Iterable[dict[str, str]]):
        index = SymbolIndex(metadatas)
        nodes = {key: tuple(rows) for key, rows in sorted(index.symbols.items())}
        owners = {row: key for key, rows in nodes.items() for row in rows}
        evidence: dict[tuple[SymbolKey, SymbolKey, str], set[EdgeEvidence]] = defaultdict(set)
        for row, source in owners.items():
            for ref in index.resolve(row):
                target = ref.target
                if target not in nodes or (source.repo, source.snapshot) != (target.repo, target.snapshot):
                    continue
                evidence[source, target, ref.kind].add(EdgeEvidence(ref.line, ref.expression))
        edges = tuple(DependencyEdge(*key, tuple(sorted(sites)))
                      for key, sites in sorted(evidence.items()))
        outgoing: dict[SymbolKey, list[DependencyEdge]] = defaultdict(list)
        incoming: dict[SymbolKey, list[DependencyEdge]] = defaultdict(list)
        for edge in edges:
            outgoing[edge.source].append(edge)
            incoming[edge.target].append(edge)
        self.nodes = MappingProxyType(nodes)
        self.edges = edges
        self._owners = MappingProxyType(owners)
        self._outgoing = MappingProxyType({key: tuple(items) for key, items in outgoing.items()})
        self._incoming = MappingProxyType({key: tuple(items) for key, items in incoming.items()})

    def symbol_for_chunk(self, row: int) -> SymbolKey | None:
        return self._owners.get(row)

    def chunks_for_symbol(self, symbol: SymbolKey) -> tuple[int, ...]:
        return self.nodes.get(symbol, ())

    def outgoing(self, symbol: SymbolKey) -> tuple[DependencyEdge, ...]:
        return self._outgoing.get(symbol, ())

    def incoming(self, symbol: SymbolKey) -> tuple[DependencyEdge, ...]:
        return self._incoming.get(symbol, ())
