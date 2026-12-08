"""Compare static diagnostics using exact, unchanged source-line provenance.

Only the patch applier can establish a baseline. A line emitted as an addition
never inherits an old diagnostic, even if it happens to have identical text.
"""
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass

MAX_BASELINE_BYTES = 1_000_000


@dataclass(frozen=True)
class SourceBaseline:
    data: bytes
    # (new first line, old first line, count), one-based, nonoverlapping.
    ranges: tuple[tuple[int, int, int], ...]

    def old_row(self, new_row: int) -> int | None:
        i = bisect_right(self.ranges, (new_row, float("inf"))) - 1
        if i >= 0:
            new, old, count = self.ranges[i]
            if new <= new_row < new + count:
                return old + new_row - new
        return None


def split_findings(current, original, baseline: SourceBaseline, *, identity):
    """Return (new findings, pre-existing count), preserving multiplicity.

    identity includes rule, path, and any relevant location/severity fields.
    Changed or unmatched lines are always treated as new. No raw source or
    diagnostic text is included in public results.
    """
    old = Counter((f.row, identity(f)) for f in original)
    new = []
    retained = 0
    for finding in current:
        row = baseline.old_row(finding.row)
        key = (row, identity(finding))
        if row is not None and old[key] > 0:
            old[key] -= 1
            retained += 1
        else:
            new.append(finding)
    return tuple(new), retained
