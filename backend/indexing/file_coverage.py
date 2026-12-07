"""Explicit Python file coverage over already repository-scoped candidates.

No filesystem access: references are matched only against indexed metadata.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

# Accept basenames, relative paths and either path separator. Do not interpret
# .pyc or dotted module names as Python filenames.
_FILE = re.compile(r"(?<![\w./\\-])(?:[\w.-]+[/\\])*[\w-][\w.-]*\.py(?![\w/\\-]|\.[\w])", re.IGNORECASE)


def _path(value: str) -> str:
    return value.replace("\\", "/").removeprefix("./").casefold()


def requested_files(text: str) -> tuple[str, ...]:
    """Distinct explicit references, most specific paths first."""
    refs = dict.fromkeys(_path(m.group()) for m in _FILE.finditer(text))
    return tuple(sorted(refs, key=lambda ref: -ref.count("/")))


def _matches(path: str, ref: str) -> bool:
    return path == ref or path.endswith("/" + ref)


def reserve_file_coverage(
    refs: Sequence[str], ranked: Sequence[int], metadatas: Sequence[dict[str, str]], k: int,
) -> list[int]:
    """Reserve one best-ranked chunk per resolvable reference.

    An ambiguous basename reserves only one representative, not every matching
    file. More specific paths are considered first to avoid redundant coverage.
    If there are more distinct representatives than slots, keep the best ranked.
    Without matching references this returns an empty list.
    """
    paths = {i: _path(str(metadatas[i].get("file_path", ""))) for i in ranked}
    chosen: set[int] = set()
    for ref in refs:
        if any(_matches(paths[i], ref) for i in chosen):
            continue
        best = next((i for i in ranked if _matches(paths[i], ref)), None)
        if best is not None:
            chosen.add(best)
    return [i for i in ranked if i in chosen][:k]


def select_file_coverage(
    refs: Sequence[str], ranked: Sequence[int], metadatas: Sequence[dict[str, str]], k: int,
) -> list[int]:
    """Reserve explicit-file representatives, then fill remaining slots by rank."""
    reserved = reserve_file_coverage(refs, ranked, metadatas, k)
    selected = set(reserved)
    for i in ranked:
        if len(selected) >= k:
            break
        selected.add(i)
    return [i for i in ranked if i in selected]
