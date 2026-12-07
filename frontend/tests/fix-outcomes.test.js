import test from 'node:test';
import assert from 'node:assert/strict';
import { hasRealChanges, proposalOutcome } from '../src/components/diffUtil.js';
import { generationOutcome, stepOutcome, analysisFoundNothing } from '../src/components/stepOutcome.js';

const patch = '--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-old\n+new';
const contextOnly = '--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n unchanged';
const headers = '--- a/app.py\n+++ b/app.py';
const prefixPatch = '--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n---old\n+++new';
const noChange = { status: 'no_changes', is_valid: true, diff: '', explanation: 'No necessary change.' };
const proposed = { status: 'fix_proposed', is_valid: true, diff: patch, explanation: 'Fix bug.' };

for (const [name, diff, expected] of [
  ['replacement', patch, true],
  ['CRLF replacement', patch.replaceAll('\n', '\r\n'), true],
  ['new file', '--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+x', true],
  ['deleted file', '--- a/app.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x', true],
  ['header-like changed content', prefixPatch, true],
  ['headers only', headers, false],
  ['context only', contextOnly, false],
  ['multiple context-only files', `${contextOnly}\n${contextOnly}`, false],
  ['unified diff metadata only', 'diff --git a/app.py b/app.py\nold mode 100644\nnew mode 100755', false],
  ['plain text with plus', '+not a diff', false],
  ['empty', '', false],
  ['wrong type', { diff: patch }, false],
]) test(`diff detection: ${name}`, () => assert.equal(hasRealChanges(diff), expected));

for (const [name, proposal, expected] of [
  ['new valid patch', proposed, 'fix_proposed'],
  ['new no-change result', noChange, 'no_changes'],
  ['blank no-change diff', { ...noChange, diff: ' \r\n' }, 'no_changes'],
  ['invalid response', { ...proposed, status: 'invalid_response', is_valid: false }, 'invalid_response'],
  ['invalid flag wins', { ...proposed, is_valid: false }, 'invalid_response'],
  ['no-change with a patch', { ...noChange, diff: patch }, 'invalid_response'],
  ['no-change with missing diff', { ...noChange, diff: undefined }, 'invalid_response'],
  ['no-change with null diff', { ...noChange, diff: null }, 'invalid_response'],
  ['fix status with empty diff', { ...proposed, diff: '' }, 'invalid_response'],
  ['fix status with context-only diff', { ...proposed, diff: contextOnly }, 'invalid_response'],
  ['fix status with malformed diff', { ...proposed, diff: 'not a diff' }, 'invalid_response'],
  ['unknown status', { ...proposed, status: 'unknown' }, 'invalid_response'],
  ['explicit invalid status with true flag', { ...proposed, status: 'invalid_response' }, 'invalid_response'],
  ['nonboolean flag', { ...proposed, is_valid: 'true' }, 'invalid_response'],
  ['legacy valid patch', { is_valid: true, diff: patch }, 'fix_proposed'],
  ['legacy empty diff', { is_valid: true, diff: '' }, 'no_changes'],
  ['legacy invalid empty diff', { is_valid: false, diff: '' }, 'invalid_response'],
  ['legacy header-only patch', { is_valid: true, diff: headers }, 'invalid_response'],
  ['missing proposal', null, 'invalid_response'],
]) test(`proposal outcome: ${name}`, () => assert.equal(proposalOutcome(proposal), expected));

const step = (files, valid, status, body = '') => ({
  kind: 'generate', status: 'completed',
  output: `Fix proposal (model=gemini-2.5-flash, confidence=0.90, files_changed=${files}, is_valid=${valid}${status ? `, status=${status}` : ''})\n${body}`,
});
for (const [name, value, expected, label] of [
  ['valid patch', step(1, 'True', 'fix_proposed'), 'fix_proposed', 'fix proposed'],
  ['no-change result', step(0, 'True', 'no_changes'), 'no_changes', 'no changes'],
  ['invalid response', step(0, 'False', 'invalid_response'), 'invalid_response', 'no usable diff'],
  ['legacy patch', step(2, 'True'), 'fix_proposed', 'fix proposed'],
  ['legacy invalid response', step(0, 'False'), 'invalid_response', 'no usable diff'],
  ['legacy no-change response', step(0, 'True'), 'no_changes', 'no changes'],
  ['contradictory status', step(1, 'True', 'no_changes'), 'invalid_response', 'no usable diff'],
  ['contradictory validity', step(1, 'False', 'fix_proposed'), 'invalid_response', 'no usable diff'],
  ['no files for fix', step(0, 'True', 'fix_proposed'), 'invalid_response', 'no usable diff'],
  ['unknown status', step(1, 'True', 'other'), 'invalid_response', 'no usable diff'],
  ['model body cannot override header', step(0, 'True', 'no_changes', step(1, 'True', 'fix_proposed').output), 'no_changes', 'no changes'],
]) test(`execution outcome: ${name}`, () => {
  assert.equal(generationOutcome(value), expected);
  assert.equal(stepOutcome(value).label, label);
});

test('no-change result is neutral, not a failed or skipped execution step', () => {
  assert.deepEqual(stepOutcome(step(0, 'True', 'no_changes')), { tone: 'neutral', label: 'no changes' });
});
test('failed generation remains failed', () => {
  const value = { ...step(1, 'True', 'fix_proposed'), status: 'failed' };
  assert.equal(generationOutcome(value), null);
  assert.deepEqual(stepOutcome(value), { tone: 'bad', label: 'failed' });
});
test('skipped validation stays skipped', () => {
  assert.deepEqual(stepOutcome({ kind: 'validate', status: 'skipped' }), { tone: 'skip', label: 'skipped' });
});
test('completed validation failure remains a failed check', () => {
  assert.deepEqual(stepOutcome({ kind: 'validate', status: 'completed', output: 'Validation (passed=False, score=0.00, checks=1)' }), { tone: 'bad', label: 'validation failed' });
});
test('completed validation success stays successful', () => {
  assert.deepEqual(stepOutcome({ kind: 'validate', status: 'completed', output: 'Validation (passed=True, score=1.00, checks=1)' }), { tone: 'ok', label: 'validation passed' });
});
test('analysis without information and no patch does not imply guessed patch', () => {
  const analysis = { kind: 'analyze', status: 'completed', output: 'Not enough information' };
  const steps = [analysis, step(0, 'True', 'no_changes')];
  assert.equal(steps.some(analysisFoundNothing) && steps.some(s => generationOutcome(s) === 'fix_proposed'), false);
});
test('analysis without information and real patch retains caution', () => {
  const analysis = { kind: 'analyze', status: 'completed', output: 'Not enough information' };
  const steps = [analysis, step(1, 'True', 'fix_proposed')];
  assert.equal(steps.some(analysisFoundNothing) && steps.some(s => generationOutcome(s) === 'fix_proposed'), true);
});
