"""Bounded, offline graph expansion of ranked code-search seeds.

Return additional chunk candidates, not a new final ranking. The caller must
still enforce its retrieval scope, top-k, diversity and context budget.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from backend.indexing.retrieval_diversity import covered_fraction, source_span

from backend.indexing.dependency_graph import DependencyEdge, DependencyGraph
from backend.indexing.symbol_resolution import SymbolKey


@dataclass(frozen=True)
class DependencyCandidate:
    row: int
    symbol: SymbolKey
    depth: int
    seed: SymbolKey
    edge: DependencyEdge
    direction: str


def expand_dependencies(
    graph: DependencyGraph,
    seeds: Iterable[int],
    *,
    ranked_rows: Iterable[int] = (),
    allowed_rows: Iterable[int] | None = None,
    max_depth: int = 2,
    max_candidates: int = 8,
    include_callers: bool = False,
    prioritize_ranked: bool = False,
) -> tuple[DependencyCandidate, ...]:
    """Multi-source BFS over resolved calls and inheritance.

    Exclude all seed symbols, visit each symbol at most once, and return at
    most one eligible chunk per discovered symbol. Prefer the best-ranked
    available fragment, otherwise use the graph's first indexed fragment.
    Depth counts edges from the nearest seed. Caller expansion is opt-in.
    The row filter applies to both seeds and intermediate nodes, so traversal
    cannot reach another allowed symbol through a disallowed one.
    """
    if max_depth < 0 or max_candidates < 0:
        raise ValueError('Dependency expansion limits must be non-negative')
    if not max_depth or not max_candidates:
        return ()
    allowed = None if allowed_rows is None else set(allowed_rows)
    rank = {row: i for i, row in enumerate(dict.fromkeys(ranked_rows))}

    def representative(symbol: SymbolKey) -> int | None:
        eligible = (row for row in graph.chunks_for_symbol(symbol)
                    if allowed is None or row in allowed)
        return min(eligible, key=lambda row: (rank.get(row, len(rank)), row), default=None)

    seen: set[SymbolKey] = set()
    queue: deque[tuple[SymbolKey, SymbolKey, int]] = deque()
    for row in seeds:
        if allowed is not None and row not in allowed:
            continue
        symbol = graph.symbol_for_chunk(row)
        if symbol is not None and symbol not in seen:
            seen.add(symbol)
            queue.append((symbol, symbol, 0))

    out: list[DependencyCandidate] = []
    while queue and len(out) < max_candidates:
        source, seed, depth = queue.popleft()
        if depth >= max_depth:
            continue
        groups = [(graph.outgoing(source), 'outgoing')]
        if include_callers:
            groups.append((graph.incoming(source), 'incoming'))
        for edges, direction in groups:
            if prioritize_ranked:
                def edge_rank(edge: DependencyEdge) -> tuple[int, SymbolKey]:
                    target = edge.target if direction == 'outgoing' else edge.source
                    row = representative(target)
                    return rank.get(row, len(rank)), target
                edges = sorted(edges, key=edge_rank)
            for edge in edges:
                target = edge.target if direction == 'outgoing' else edge.source
                if target in seen or (source.repo, source.snapshot) != (target.repo, target.snapshot):
                    continue
                row = representative(target)
                if row is None:
                    continue
                seen.add(target)
                out.append(DependencyCandidate(row, target, depth + 1, seed, edge, direction))
                if len(out) >= max_candidates:
                    return tuple(out)
                if depth + 1 < max_depth:
                    queue.append((target, seed, depth + 1))
    return tuple(out)


def select_with_dependencies(
    graph: DependencyGraph,
    direct: Sequence[int],
    *,
    ranked_rows: Sequence[int],
    allowed_rows: Iterable[int],
    documents: Sequence[str],
    metadatas: Sequence[dict[str, str]],
    protected: Sequence[int] = (),
    relevance: Mapping[int, float],
    lexical_rows: Iterable[int] = (),
) -> list[int]:
    """Bounded query-aware expansion with flexible explicit-file coverage.

    Explore up to 32 symbols within two hops, then rank by full-query RRF
    with a small depth discount. Keep up to eight candidates for selection.
    Preserve the first direct hit and the second unless it is a substantially
    overlapping fragment of the same symbol. Explicit-file coverage is a
    constraint on the result, not on individual chunks. Distinct sections
    of a selected symbol are not interchangeable. Replace at most two hits.
    """
    order = list(dict.fromkeys(int(i) for i in direct))
    if len(order) < 3:
        return order
    def file_key(i: int) -> tuple[str, str, str]:
        m = metadatas[i]
        return (m.get('repo', ''), m.get('commit') or m.get('ref', ''),
                m.get('file_path', '').replace('\\', '/'))

    required = {file_key(i) for i in protected}
    first, second = (graph.symbol_for_chunk(i) for i in order[:2])
    spans = {i: source_span(documents[i], metadatas[i]) for i in order}
    mandatory = {order[0]}
    if (first is None or first != second
            or covered_fraction(spans[order[1]], spans[order[0]]) < 0.8):
        mandatory.add(order[1])
    hits = expand_dependencies(graph, order, ranked_rows=ranked_rows,
                               allowed_rows=allowed_rows, max_candidates=32,
                               prioritize_ranked=True)
    hits = sorted(hits, key=lambda h: (-relevance.get(h.row, 0.0) * (1.0 if h.depth == 1 else 0.9),
                                       h.depth, h.row))[:8]
    original_symbols = {graph.symbol_for_chunk(i) for i in order}
    lexical = set(lexical_rows)
    added: list[int] = []
    limit = min(2, len(order) // 2)
    for hit in hits:
        if len(added) >= limit:
            break
        if hit.symbol in original_symbols or hit.row in added:
            continue
        span = source_span(documents[hit.row], metadatas[hit.row])
        victims = []
        for i in order:
            if i in mandatory:
                continue
            keep = [j for j in order if j != i] + added
            if not required.issubset({file_key(j) for j in [*keep, hit.row]}):
                continue
            if any(covered_fraction(span, spans[j]) >= 0.8 for j in keep):
                continue
            symbol = graph.symbol_for_chunk(i)
            same_symbol = [j for j in keep if symbol is not None
                           and graph.symbol_for_chunk(j) == symbol]
            redundant = any(covered_fraction(spans[i], spans[j]) >= 0.8
                            for j in same_symbol)
            # Same-symbol fragments can contain different branches or stages.
            # Do not discard one merely because its owner is already selected.
            if same_symbol and not redundant:
                continue
            # A graph connection alone should not eject a substantially stronger
            # query match. Only genuinely overlapping fragments get preference.
            ratio = 0.5 if redundant or i not in lexical else 0.8
            if relevance.get(hit.row, 0.0) < ratio * relevance.get(i, 0.0):
                continue
            victims.append((not redundant, relevance.get(i, 0.0), -order.index(i), i))
        if not victims:
            continue
        victim = min(victims)[-1]
        order.remove(victim)
        spans[hit.row] = span
        added.append(hit.row)
    return [*order, *added]
