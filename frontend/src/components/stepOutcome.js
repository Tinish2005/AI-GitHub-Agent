// True when the analysis step said it could not find anything relevant in the retrieved code.
export function analysisFoundNothing(step) {
  if (step.kind !== 'analyze' || step.status !== 'completed') return false;
  return /does not contain|doesn't contain|do not contain|cannot provide|can't provide|no information|not enough information|unable to/i.test(step.output || '');
}

// Only read the server's summary header, not arbitrary model explanation text.
export function generationOutcome(step) {
  if (step.kind !== 'generate' || step.status !== 'completed') return null;
  const head = String(step.output || '').split(/\r?\n/, 1)[0];
  const match = head.match(/^Fix proposal \(.*?, files_changed=(\d+), is_valid=(True|False)(?:, status=([a-z_]+))?\)$/);
  if (!match) return null;
  const [, files, valid, status] = match;
  if (valid !== 'True') return 'invalid_response';
  if (status === 'no_changes' || status === undefined && Number(files) === 0) {
    return Number(files) === 0 ? 'no_changes' : 'invalid_response';
  }
  if (status === 'fix_proposed' || status === undefined) {
    return Number(files) > 0 ? 'fix_proposed' : 'invalid_response';
  }
  return 'invalid_response';
}

// How a step should look. The server marks a step "completed" when it ran, even if its validation said no,
// so the validate step's text is read to show the real outcome.
export function stepOutcome(step) {
  const out = step.output || '';
  if (step.status === 'skipped') return { tone: 'skip', label: 'skipped' };
  if (step.status === 'failed') return { tone: 'bad', label: 'failed' };
  if (step.kind === 'validate') {
    const m = out.match(/Validation \(passed=(True|False)/);
    if (m && m[1] === 'False') return { tone: 'bad', label: 'validation failed' };
    if (m && m[1] === 'True') return { tone: 'ok', label: 'validation passed' };
  }
  const generated = generationOutcome(step);
  if (generated === 'no_changes') return { tone: 'neutral', label: 'no changes' };
  if (generated === 'invalid_response') return { tone: 'warn', label: 'no usable diff' };
  if (generated === 'fix_proposed') return { tone: 'ok', label: 'fix proposed' };
  return { tone: 'ok', label: 'completed' };
}

