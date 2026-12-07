"""Lightweight, code-aware lexical ranking and reciprocal rank fusion.

No new model, network requests, or persistent index format. Score term coverage
in source code and give extra weight to filenames and symbol metadata.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

_WORD = re.compile(r"[A-Za-z0-9_]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_STOP = frozenset("""
a an the to of and or in on for from with by at as is are was were be been
it its this that these those how what which where when why who does do did
can could would should will please explain describe show tell me my about
using use code source file files function method class implementation
python py def self return none true false if else elif import pass
""".split())
_RRF_K = 60


def _terms(text: str) -> set[str]:
    """Keep intact identifiers and their snake_case/camelCase components."""
    terms = set()
    for word in _WORD.findall(text):
        terms.add(word.lower())
        terms.update(part.lower() for piece in word.split("_")
                     for part in _CAMEL.split(piece) if part)
    return {term for term in terms if len(term) > 1 and term not in _STOP
            and not term.isdigit() and term.strip("_")}


def lexical_rank(text: str, documents: Sequence[str], metadatas: Sequence[dict[str, str]],
                 candidates: Sequence[int]) -> list[int]:
    """Rank only matching candidates, using corpus rarity and metadata boosts.

    Repetition of a term in a large chunk does not boost its score. The ranking
    is computed from the same loaded snapshot as the cosine search.
    """
    wanted = _terms(text)
    if not wanted or not len(candidates):
        return []
    matches = []
    frequencies: Counter[str] = Counter()
    for i in candidates:
        meta = metadatas[i]
        symbols = wanted & _terms(" ".join(str(meta.get(key, "")) for key in
                                           ("name", "qualified_name", "parent")))
        paths = wanted & _terms(str(meta.get("file_path", "")))
        body = wanted & _terms(documents[i])
        found = symbols | paths | body
        if found:
            frequencies.update(found)
            matches.append((int(i), symbols, paths, body))
    total = len(candidates)
    weights = {term: 1.0 + math.log((total + 1) / (count + 1))
               for term, count in frequencies.items()}
    scored = []
    for i, symbols, paths, body in matches:
        # A match in metadata is stronger evidence than incidental use in code.
        score = sum(weights[t] * (4 if t in symbols else 3 if t in paths else 1)
                    for t in sorted(symbols | paths | body))
        scored.append((i, score))
    return [i for i, _ in sorted(scored, key=lambda pair: (-pair[1], pair[0]))]


def fuse_rankings(semantic: Sequence[int], lexical: Sequence[int]) -> dict[int, float]:
    """Reciprocal rank fusion: combine rankings without mixing score units."""
    scores: dict[int, float] = {}
    for ranking in (semantic, lexical):
        for rank, index in enumerate(ranking, start=1):
            i = int(index)
            scores[i] = scores.get(i, 0.0) + 1.0 / (_RRF_K + rank)
    return scores
