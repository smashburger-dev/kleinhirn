// kbench browser close (14.10.): close with a time limit, then SIGKILL to the own browser's process
// group if it still lives. A fake browser stands in for Chrome: a detached node process (own group,
// like Playwright's launch) that ignores SIGTERM and keeps a child in its group, like Chrome's helpers.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { test } from 'node:test';
import { closeBrowserTree, groupMembers, ownChildren } from '../bench/kbench/runner-lib.mjs';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fakeBrowser() {
  const script = `process.on('SIGTERM', () => {});
    require('child_process').spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { stdio: 'ignore' });
    setInterval(() => {}, 1000);`;
  const proc = spawn(process.execPath, ['-e', script], { detached: true, stdio: 'ignore' });
  for (let i = 0; i < 100 && groupMembers(proc.pid).length < 2; i += 1) await sleep(50);
  assert.equal(groupMembers(proc.pid).length, 2, 'fake browser and its helper are up');
  return proc;
}

const collect = () => { const lines = []; return { lines, log: (l) => lines.push(l) }; };

test('ownChildren: a detached child leads its own process group', async () => {
  const proc = await fakeBrowser();
  try {
    const me = ownChildren().find((c) => c.pid === proc.pid);
    assert.ok(me, 'the fake browser is a direct child');
    assert.equal(me.pgid, proc.pid);
  } finally {
    try { process.kill(-proc.pid, 'SIGKILL'); } catch { /* gone */ }
  }
});

test('closeBrowserTree: a hanging close runs into the limit, the group gets SIGKILL', async () => {
  const proc = await fakeBrowser();
  const { lines, log } = collect();
  const r = await closeBrowserTree('fake', () => new Promise(() => {}), proc.pid, { timeoutMs: 300, log });
  assert.match(r.error, /no close within 300 ms/);
  assert.equal(r.killed.length, 2);
  assert.deepEqual(r.survivors, []);
  assert.deepEqual(groupMembers(proc.pid), []);
  assert.ok(lines.some((l) => l.includes('no close within')), 'the timeout is logged');
  assert.ok(lines.some((l) => l.includes('SIGKILL')), 'the kill is logged');
});

test('closeBrowserTree: a close that throws is logged, the live group still gets killed', async () => {
  const proc = await fakeBrowser();
  const { lines, log } = collect();
  const r = await closeBrowserTree('fake', async () => { throw new Error('Target closed'); }, proc.pid, { timeoutMs: 300, log });
  assert.equal(r.error, 'Target closed');
  assert.equal(r.killed.length, 2);
  assert.deepEqual(groupMembers(proc.pid), []);
  assert.equal(lines[0], 'close fake: Target closed');
});

test('closeBrowserTree: a clean close kills nothing and logs nothing', async () => {
  const proc = await fakeBrowser();
  const { lines, log } = collect();
  const r = await closeBrowserTree('fake', async () => { process.kill(-proc.pid, 'SIGKILL'); }, proc.pid, { timeoutMs: 300, log });
  assert.equal(r.error, null);
  assert.deepEqual(r.killed, []);
  assert.deepEqual(lines, []);
});

test('closeBrowserTree: without a group only the close outcome counts', async () => {
  const { lines, log } = collect();
  const r = await closeBrowserTree('fake', () => new Promise(() => {}), null, { timeoutMs: 100, log });
  assert.match(r.error, /no close within/);
  assert.deepEqual(r.killed, []);
  assert.equal(lines.length, 1);
});
