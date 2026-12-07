// Lightweight UI check only; the server is responsible for validating patches.
export function hasRealChanges(diff) {
  if (typeof diff !== 'string') return false;
  let oldLeft = 0;
  let newLeft = 0;
  for (const line of diff.split(/\r?\n/)) {
    const hunk = line.match(/^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/);
    if (hunk) {
      oldLeft = Number(hunk[2] ?? 1);
      newLeft = Number(hunk[4] ?? 1);
      continue;
    }
    if (!oldLeft && !newLeft) continue;
    if ((line.startsWith('+') && newLeft > 0) || (line.startsWith('-') && oldLeft > 0)) return true;
    if (line.startsWith(' ')) {
      oldLeft = Math.max(0, oldLeft - 1);
      newLeft = Math.max(0, newLeft - 1);
    } else if (!line.startsWith('\\')) {
      oldLeft = 0;
      newLeft = 0;
    }
  }
  return false;
}

// Explicit backend status takes precedence. Support old responses during deployment,
// but never enable patch actions for contradictory or malformed responses.
export function proposalOutcome(proposal) {
  if (!proposal || proposal.is_valid !== true || typeof proposal.diff !== 'string') return 'invalid_response';
  const empty = !proposal.diff.trim();
  const status = proposal.status;
  if (status === 'no_changes' || (status === undefined && empty)) {
    return empty ? 'no_changes' : 'invalid_response';
  }
  if (status === 'fix_proposed' || status === undefined) {
    return !empty && hasRealChanges(proposal.diff) ? 'fix_proposed' : 'invalid_response';
  }
  return 'invalid_response';
}
