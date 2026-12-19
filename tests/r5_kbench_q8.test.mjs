// R5 unit tests for the bench (docs/R5_WORKORDER.md Festlegung 11): the q8 ways, their parity rule,
// their ORT opponent mapping and the way filter. The default ways stay the R1 to R8 set.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  ALL_WAYS, MODELS, ORT_OPPONENT, Q8_WAYS, WAYS, cellMatrix, isQ8, isWasm, missingReason, parityVerdict,
  parseFilters, q8SimDelta,
} from '../bench/kbench/runner-lib.mjs';

const DISTIL = 'distilbert__distilbert-base-uncased-finetuned-sst-2-english';
const MINI = 'sentence-transformers__all-MiniLM-L6-v2';

test('default ways are the R1 to R8 set; q8 ways run only when named', () => {
  assert.deepEqual(WAYS, ['webgpu-f16', 'webgpu-f32', 'wasm']);
  assert.deepEqual(parseFilters([]).ways, WAYS);
  assert.deepEqual(parseFilters(['--browsers', 'chromium']).ways, WAYS);
  assert.deepEqual(parseFilters(['--ways', 'q8']).ways, ['webgpu-q8']);
  assert.deepEqual(parseFilters(['--ways', 'q8,q8f32']).ways, ['webgpu-q8', 'webgpu-q8f32']);
  assert.deepEqual(parseFilters(['--ways', 'wasm-q8']).ways, ['wasm-q8']);
  assert.deepEqual(parseFilters(['--ways', 'q8dec']).ways, ['webgpu-q8dec']);
  assert.deepEqual(parseFilters(['--ways', 'q8int8']).ways, ['webgpu-q8int8']);
  assert.deepEqual(parseFilters(['--ways', 'f16,wasm-q8']).ways, ['webgpu-f16', 'wasm-q8']);
  assert.deepEqual(parseFilters(['--ways', 'wasm']).ways, ['wasm']);
  assert.throws(() => parseFilters(['--ways', 'q4']));
  assert.deepEqual(ALL_WAYS, [...WAYS, ...Q8_WAYS]);
});

test('way classes', () => {
  assert.equal(isWasm('wasm'), true);
  assert.equal(isWasm('wasm-q8'), true);
  assert.equal(isWasm('webgpu-q8'), false);
  assert.equal(isQ8('webgpu-q8f32'), true);
  assert.equal(isQ8('webgpu-f32'), false);
});

test('cell matrix adds the q8 ways in run order and keeps firefox-reg to WASM', () => {
  const cells = cellMatrix({ browsers: ['chromium', 'firefox-reg'], ways: ALL_WAYS, models: [MINI], lengths: ['128'] });
  assert.deepEqual(cells.filter((c) => c.browser === 'chromium').map((c) => c.way), ALL_WAYS);
  assert.deepEqual(cells.filter((c) => c.browser === 'firefox-reg').map((c) => c.way), ['wasm', 'wasm-q8']);
});

test('ORT opponent of the WebGPU q8 ways is the f16 resp. f32 way; wasm-q8 has its own ORT run', () => {
  assert.deepEqual(ORT_OPPONENT, { 'webgpu-q8': 'webgpu-f16', 'webgpu-q8f32': 'webgpu-f32', 'webgpu-q8dec': 'webgpu-f16', 'webgpu-q8int8': 'webgpu-f16' });
  assert.equal(ORT_OPPONENT['wasm-q8'], undefined);
});

test('missing reasons: wasm-q8 needs no WebGPU, webgpu-q8 does', () => {
  const probe = { env: { webgpu: false, adapter: { shaderF16: false } }, capability: {} };
  assert.equal(missingReason('chromium', 'wasm-q8', 'kleinhirn', probe), null);
  assert.equal(missingReason('chromium', 'webgpu-q8', 'kleinhirn', probe), 'fehlt: kein WebGPU');
});

test('parity q8 WebGPU: decisions 99.5 %, embedding cosine 0.999, 3 x delta_sim bound', () => {
  const dec = (a) => ({ argmaxAgreement: a, finite: true });
  assert.equal(parityVerdict('webgpu-q8', 'sequence-classification', dec(0.995), null, 0.01).pass, true);
  assert.equal(parityVerdict('webgpu-q8', 'sequence-classification', dec(0.99), null, 0.01).pass, false);
  assert.equal(parityVerdict('webgpu-q8', 'sequence-classification', { ...dec(1), maxAbsLogitDiff: 0.029 }, null, 0.01).pass, true);
  assert.equal(parityVerdict('webgpu-q8', 'sequence-classification', { ...dec(1), maxAbsLogitDiff: 0.031 }, null, 0.01).pass, false);
  assert.equal(parityVerdict('webgpu-q8', 'embeddings', { minCosine: 0.9991, finite: true }, null, 0.01, true).pass, true);
  assert.equal(parityVerdict('webgpu-q8', 'embeddings', { minCosine: 0.9985, finite: true }, null, 0.01, true).pass, false);
  // 0.9995 passes the q8 bar (0.999) and fails the f16 bar (0.9999)
  assert.equal(parityVerdict('webgpu-f16', 'embeddings', { minCosine: 0.9995, finite: true }, null, 0.01, true).pass, false);
});

test('parity q8f32 and wasm-q8 use the same bounds; the reference comparison counts too', () => {
  const ok = { argmaxAgreement: 1, maxAbsLogitDiff: 0.02, finite: true };
  // bound 3 x delta_sim: 0.015 fails 0.02, 0.06 passes it
  assert.equal(parityVerdict('webgpu-q8f32', 'sequence-classification', ok, null, 0.005).pass, false);
  assert.equal(parityVerdict('webgpu-q8f32', 'sequence-classification', ok, null, 0.02).pass, true);
  assert.equal(parityVerdict('wasm-q8', 'sequence-classification', ok, null, 0.02).pass, true);
  const vsRef = { maxAbsDiff: 0.07, argmaxAgreement: 1, minCosine: 1 };
  const v = parityVerdict('wasm-q8', 'sequence-classification', { argmaxAgreement: 1, finite: true }, vsRef, 0.02);
  assert.equal(v.pass, false);
  assert.match(v.reasons.join(';'), /gegen CPU f32/);
  // the absolute bound does not apply to a normalized embedding head (MiniLM): the cosine decides
  assert.equal(parityVerdict('webgpu-q8', 'embeddings', { minCosine: 0.9999, finite: true }, { maxAbsDiff: 0.5, minCosine: 0.9999 }, 0.01, true).pass, true);
});

test('f16 and f32 rules stay as they were', () => {
  assert.equal(parityVerdict('webgpu-f32', 'sequence-classification', { argmaxAgreement: 0.995, finite: true }, null, 0.01).pass, false);
  assert.equal(parityVerdict('webgpu-f16', 'sequence-classification', { argmaxAgreement: 0.995, maxAbsLogitDiff: 0.029, finite: true }, null, 0.01).pass, true);
  assert.equal(parityVerdict('webgpu-f16', 'embeddings', { minCosine: 0.9998, finite: true }, null, 0.01).pass, false);
});

test('q8 delta_sim comes from the int8 simulation of the matching activation mode', () => {
  const f16 = q8SimDelta(DISTIL, 'webgpu-q8');
  const f32 = q8SimDelta(DISTIL, 'webgpu-q8f32');
  assert.equal(typeof f16, 'number');
  assert.equal(typeof f32, 'number');
  assert.equal(q8SimDelta(DISTIL, 'wasm-q8'), f32);
  // webgpu-q8dec runs f16 activations: the same simulation as webgpu-q8
  assert.equal(q8SimDelta(DISTIL, 'webgpu-q8dec'), f16);
  assert.equal(q8SimDelta(DISTIL, 'webgpu-q8int8'), f16);
  assert.ok(f16 > 0 && f32 > 0);
  for (const m of MODELS) assert.equal(typeof q8SimDelta(m.slug, 'webgpu-q8'), 'number', m.short);
});
