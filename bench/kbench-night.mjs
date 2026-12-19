// Night runner for the kbench table (docs/MESSPROTOKOLL.md); replaces the logic of tools/r5_table_rest.sh.
//
// start: checks the run worktree (committed runner files, no second night), then starts `run` detached
// and returns at once. run: waits until its parent is launchd (pid 1), keeps the Mac awake, guards the
// Chrome memory, runs the preflight, then one table per browser and the summary. Night 14./15.10.: the
// waiting script died with the Claude app; a detached night has launchd as its parent and survives it.
// Exit codes: start 2 on refusal; run 0 when every step is done, 1 otherwise, 6 when the preflight or the requeue fails.
// run-kbench.mjs exit codes: 3 pause (retry here after 60 s), 6 automation failed twice (failed step),
// 7 standard profile violated (failed step; Messprotokoll, Standardprofil).
// --requeue <tag>: before the preflight, run-kbench requeue moves the off-profile kleinhirn-WASM records of this
// night's tag out to <tag>, so the table measures them again (idempotent; a restarted night may run it again).
//
// Usage: node bench/kbench-night.mjs start --run <run-worktree> --tag <KBENCH_TAG> --ways <list>
//        [--browsers chromium,safari,webkit,firefox] [--stop HH:MM] [--at HH:MM] [--max-load n] [--log file] [--requeue <tag>]

import { execFileSync, spawn } from 'node:child_process';
import { closeSync, existsSync, openSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HHMM = /^([01]\d|2[0-3]):[0-5]\d$/;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const CHROME_LIMIT_MB = 6000;
// A browser whose table the memory guard stops this often counts as failed, not as another pause.
const MAX_GUARD_STOPS = 3;
const FLAGS = {
  '--run': 'run', '--tag': 'tag', '--ways': 'ways', '--browsers': 'browsers', '--stop': 'stop', '--at': 'at',
  '--max-load': 'maxLoad', '--log': 'log', '--requeue': 'requeue',
};

// The runner files of a table: the run worktree must have them committed (Messprotokoll).
export const RUNNER_PATHS = ['src', 'bench/kbench', 'bench/kbench.ts', 'bench/kbench.html', 'bench/run-kbench.mjs',
  'bench/kbench-night.mjs', 'bench/metrics.ts', 'vite.config.ts', 'package.json'];

export function parseNightArgs(argv) {
  const [mode, ...rest] = argv;
  if (mode !== 'start' && mode !== 'run') throw new Error('usage: kbench-night.mjs start|run --run <dir> --tag <tag> --ways <list> [...]');
  const opts = {};
  for (let i = 0; i < rest.length; i += 2) {
    const key = FLAGS[rest[i]];
    if (!key) throw new Error(`unknown flag ${rest[i]}`);
    const value = rest[i + 1];
    if (value === undefined || value.startsWith('--')) throw new Error(`${rest[i]} needs a value`);
    opts[key] = value;
  }
  for (const k of ['run', 'tag', 'ways']) if (!opts[k]) throw new Error(`--${k} is required`);
  for (const k of ['stop', 'at']) if (opts[k] !== undefined && !HHMM.test(opts[k])) throw new Error(`--${k}: ${opts[k]} is no HH:MM`);
  let maxLoad = null;
  if (opts.maxLoad !== undefined) {
    maxLoad = Number(opts.maxLoad);
    if (!Number.isFinite(maxLoad) || maxLoad <= 0) throw new Error(`--max-load: ${opts.maxLoad} is no positive number`);
  }
  return {
    mode, run: opts.run, tag: opts.tag, ways: opts.ways, browsers: opts.browsers ?? 'chromium,safari,webkit,firefox',
    stop: opts.stop ?? null, at: opts.at ?? null, maxLoad, log: opts.log ?? `/tmp/kbench-night-${opts.tag}.log`,
    requeue: opts.requeue ?? null,
  };
}

// Epoch ms of the next HH:MM local time: today when still ahead, else tomorrow.
export function nextTime(hhmm, now = new Date()) {
  const [h, m] = hhmm.split(':').map(Number);
  const t = new Date(now);
  t.setHours(h, m, 0, 0);
  if (t.getTime() <= now.getTime()) t.setDate(t.getDate() + 1);
  return t.getTime();
}

// 0 done, 3 pause (load or foreign process: retry), anything else failed (also a signal, code null).
export function classifyExit(code) {
  if (code === 0) return 'done';
  if (code === 3) return 'pause';
  return 'failed';
}

// results: [{ browser, outcome: 'done' | 'failed' | 'stopped', code }]. ok only when every step is done.
export function nightStatus(results, stop = null) {
  if (results.length && results.every((r) => r.outcome === 'done')) return { ok: true, line: 'end: ok' };
  const failed = results.filter((r) => r.outcome === 'failed').map((r) => `${r.browser} (exit ${r.code ?? 'signal'})`);
  const stopped = results.filter((r) => r.outcome === 'stopped').map((r) => r.browser);
  const parts = [];
  if (failed.length) parts.push(`FAILED ${failed.join(', ')}`);
  if (stopped.length) parts.push(`STOPPED${stop ? ` at ${stop}` : ''} ${stopped.join(', ')}`);
  return { ok: false, line: `end: ${parts.join('; ') || 'no step ran'}` };
}

function say(msg) {
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  console.log(`== ${p(d.getDate())}.${p(d.getMonth() + 1)}. ${p(d.getHours())}:${p(d.getMinutes())} ${msg}`);
}

function fail(code, msg) {
  console.error(msg);
  process.exit(code);
}

function git(dir, args) {
  return execFileSync('git', ['-C', dir, ...args], { encoding: 'utf8' }).trim();
}

function alive(pid) {
  try { process.kill(pid, 0); return true; } catch (e) { return e.code === 'EPERM'; }
}

function start(opts) {
  const run = resolve(opts.run);
  if (!existsSync(run)) fail(2, `no run worktree at ${run}`);
  if (!existsSync(join(run, 'bench/kbench-night.mjs'))) {
    fail(2, `${run} has no bench/kbench-night.mjs: its commit predates the night script`);
  }
  let dirty;
  let head;
  try {
    dirty = git(run, ['status', '--porcelain', '--', ...RUNNER_PATHS]);
    head = git(run, ['rev-parse', '--short', 'HEAD']);
  } catch (e) {
    fail(2, `${run} is no git worktree: ${e.message.split('\n')[0]}`);
  }
  if (dirty) fail(2, `uncommitted runner files in ${run} (the run worktree measures committed code):\n${dirty}`);
  const pidFile = `${opts.log}.pid`;
  if (existsSync(pidFile)) {
    const pid = Number(readFileSync(pidFile, 'utf8'));
    if (alive(pid)) fail(2, `night already running (pid ${pid}), log ${opts.log}`);
  }
  const childArgs = [join(run, 'bench/kbench-night.mjs'), 'run', '--run', run, '--tag', opts.tag, '--ways', opts.ways,
    '--browsers', opts.browsers, '--log', opts.log];
  if (opts.stop) childArgs.push('--stop', opts.stop);
  if (opts.at) childArgs.push('--at', opts.at);
  if (opts.maxLoad !== null) childArgs.push('--max-load', String(opts.maxLoad));
  if (opts.requeue) childArgs.push('--requeue', opts.requeue);
  // detached: the child leads a new session; once this launcher exits, its parent is launchd (pid 1)
  const fd = openSync(opts.log, 'a');
  const child = spawn(process.execPath, childArgs, { cwd: run, detached: true, stdio: ['ignore', fd, fd], env: process.env });
  child.unref();
  closeSync(fd);
  writeFileSync(pidFile, `${child.pid}\n`);
  console.log(`night started: pid ${child.pid}, log ${opts.log}, run ${run} at ${head}`);
  console.log(`tail -f ${opts.log}`);
}

// Sum of the RSS of the Chrome for Testing processes, in MB.
function chromeMb() {
  let out = '';
  try { out = execFileSync('ps', ['-Ao', 'rss=,command='], { encoding: 'utf8' }); } catch { return 0; }
  const kb = out.split('\n').filter((l) => l.includes('Chrome for Testing'))
    .reduce((s, l) => s + (Number(l.trim().split(/\s+/)[0]) || 0), 0);
  return Math.round(kb / 1024);
}

function spawnQuiet(cmd, args) {
  const p = spawn(cmd, args, { stdio: 'ignore' });
  p.on('error', () => {});
  return p;
}

async function run(opts) {
  // a shell or a plain terminal run has another parent: refuse, the night would die with it
  for (let i = 0; i < 30 && process.ppid !== 1; i += 1) await sleep(500);
  if (process.ppid !== 1) {
    say(`ABORT: parent is pid ${process.ppid}, not 1; start with "kbench-night.mjs start"`);
    process.exit(2);
  }
  const pidFile = `${opts.log}.pid`;
  const cwd = process.cwd();
  const st = { child: null, stopped: false, guard: false, stopAt: opts.stop ? nextTime(opts.stop) : null };
  const killChild = () => { if (st.child) { try { process.kill(-st.child.pid, 'SIGTERM'); } catch { /* gone */ } } };
  const finish = (code) => {
    try { unlinkSync(pidFile); } catch { /* gone */ }
    process.exit(code);
  };
  const outcomeOf = (code) => {
    if (st.stopped) return 'stopped';
    if (st.guard) return 'pause';
    return classifyExit(code);
  };
  const runStep = (stage, args) => new Promise((res) => {
    st.guard = false;
    let done = false;
    const end = (code) => { if (!done) { done = true; st.child = null; res(code); } };
    const child = spawn(process.execPath, [join(cwd, 'bench/run-kbench.mjs'), stage, ...args], {
      cwd,
      env: { ...process.env, KBENCH_TAG: opts.tag, ...(opts.maxLoad !== null ? { KBENCH_MAX_LOAD: String(opts.maxLoad) } : {}) },
      stdio: 'inherit', detached: true,
    });
    child.on('error', () => end(null));
    child.on('exit', (code) => end(code));
    st.child = child;
  });

  const commit = git(cwd, ['rev-parse', '--short', 'HEAD']);
  say(`night ${opts.tag}: commit ${commit}, ${process.argv.slice(2).join(' ')}`);
  // Watchdog every 20 s: Chrome memory guard, stop time, and the user-activity tick that keeps the screen
  // saver from locking the screen (caffeinate -u); the display and the system stay awake for the whole night.
  spawnQuiet('caffeinate', ['-d', '-i', '-w', String(process.pid)]).unref();
  const watchdog = setInterval(() => {
    if (st.stopAt && Date.now() >= st.stopAt && !st.stopped) {
      st.stopped = true;
      say(`stop time ${opts.stop} reached`);
      killChild();
    }
    const mb = chromeMb();
    if (mb > CHROME_LIMIT_MB) {
      say(`GUARD chrome ${mb} MB > ${CHROME_LIMIT_MB}`);
      st.guard = true;
      killChild();
      spawnQuiet('pkill', ['-f', 'Google Chrome for Testing']);
    }
    if (!st.stopped) spawnQuiet('caffeinate', ['-u', '-t', '1']);
  }, 20000);

  if (opts.at) {
    const at = nextTime(opts.at);
    say(`waiting for ${opts.at}`);
    while (Date.now() < at && !st.stopped) await sleep(30000);
  }

  if (opts.requeue && !st.stopped) {
    say(`requeue off-profile entries ${opts.tag} -> ${opts.requeue}`);
    const code = await runStep('requeue', ['--to', opts.requeue, '--browsers', opts.browsers, '--ways', opts.ways]);
    if (code === 0) say('requeue done');
    else {
      say(`REQUEUE FAILED (exit ${code}), night aborted`);
      clearInterval(watchdog);
      finish(6);
    }
  }

  const browsers = opts.browsers.split(',');
  const results = [];
  let preflightOk = false;
  while (!st.stopped) {
    const code = await runStep('preflight', ['--browsers', opts.browsers, '--ways', opts.ways]);
    const outcome = outcomeOf(code);
    if (outcome === 'done') { say('preflight ok'); preflightOk = true; break; }
    if (outcome === 'pause') { say(`preflight paused (exit ${code}), retry in 60 s`); await sleep(60000); continue; }
    if (outcome === 'stopped') break;
    say(`PREFLIGHT FAILED (exit ${code}), night aborted, no table cells were run`);
    clearInterval(watchdog);
    finish(6);
  }

  if (!preflightOk) {
    for (const b of browsers) results.push({ browser: b, outcome: 'stopped', code: null });
  } else {
    for (const b of browsers) {
      if (st.stopped) { results.push({ browser: b, outcome: 'stopped', code: null }); continue; }
      let guards = 0;
      for (;;) {
        if (st.stopped) { results.push({ browser: b, outcome: 'stopped', code: null }); break; }
        say(`table ${b} ${opts.ways}`);
        const code = await runStep('table', ['--browsers', b, '--ways', opts.ways]);
        let outcome = outcomeOf(code);
        if (st.guard && ++guards >= MAX_GUARD_STOPS) { say(`table ${b}: memory guard stopped it ${guards} times`); outcome = 'failed'; }
        if (outcome === 'pause') { say(`table ${b} paused (exit ${code}), retry in 60 s`); await sleep(60000); continue; }
        if (outcome === 'done') say(`table ${b} done`);
        else if (outcome === 'failed') say(`table ${b} FAILED (exit ${code})`);
        else say(`table ${b} stopped`);
        results.push({ browser: b, outcome, code });
        break;
      }
    }
    if (!st.stopped) {
      const code = await runStep('summary', ['--ways', opts.ways]);
      if (code === 0) say('summary done');
      else say(`summary FAILED (exit ${code})`);
      results.push({ browser: 'summary', outcome: code === 0 ? 'done' : 'failed', code });
    }
  }
  clearInterval(watchdog);
  const status = nightStatus(results, opts.stop);
  say(status.line);
  finish(status.ok ? 0 : 1);
}

async function main(argv) {
  const opts = parseNightArgs(argv);
  if (opts.mode === 'start') return start(opts);
  return run(opts);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main(process.argv.slice(2)).catch((e) => {
    console.error(`kbench-night: ${e.message}`);
    process.exit(2);
  });
}
