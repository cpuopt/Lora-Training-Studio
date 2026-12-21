'use strict';
// Offline, additive conversion. Keep legacy files for older servers and rollback.
const fs = require('node:fs');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { createInterface } = require('node:readline');
const sql = require('../lib/perf/sqlite');

function alive(pid) {
  if (!Number.isSafeInteger(pid) || pid < 1) return true;
  try { process.kill(pid, 0); return true; }
  catch (err) { return err.code !== 'ESRCH'; }
}

async function* source(dir) {
  const files = fs.readdirSync(dir).filter(name => /^events-\d{8}\.jsonl$/.test(name)).sort();
  for (const name of files) {
    const lines = createInterface({ input: fs.createReadStream(path.join(dir, name)), crlfDelay: Infinity });
    for await (const line of lines) if (line.trim()) yield JSON.parse(line);
  }
}

async function migrate(dir) {
  if (fs.existsSync(sql.file(dir))) return 'already migrated';
  const manifest = path.join(dir, 'manifest.json');
  const raw = fs.readFileSync(manifest, 'utf8');
  const meta = JSON.parse(raw);
  if (meta.runId !== path.basename(dir)) throw Error('run ID mismatch');
  if (meta.status === 'running' && alive(meta.pid)) return 'skipped possible active writer';
  const tmp = path.join(dir, randomUUID() + '.staging');
  let writer;
  try {
    const original = meta.cursor;
    meta.v = 2;
    meta.updatedMs = Math.floor(fs.statSync(manifest).mtimeMs);
    if (meta.status === 'running') {
      meta.status = 'interrupted';
      meta.end = meta.updatedMs;
    }
    writer = new sql.Writer(tmp, meta);
    let count = 0, batch = [];
    for await (const e of source(dir)) {
      if (e.cursor !== ++count) throw Error('non-contiguous cursor at ' + count);
      batch.push(e);
      if (batch.length === 512) {
        await writer.append(batch, meta);
        batch = [];
      }
      if (count > original && meta.status === 'interrupted') meta.end = Math.max(meta.end, e.tsMs);
    }
    if (count < original) throw Error('missing events');
    meta.cursor = count;
    await writer.append(batch, meta);
    if (writer.db.prepare('PRAGMA integrity_check').get().integrity_check !== 'ok') throw Error('integrity check failed');
    const saved = writer.db.prepare('SELECT payload FROM events ORDER BY cursor').iterate();
    for await (const e of source(dir)) {
      if (saved.next().value?.payload !== JSON.stringify(e)) throw Error('event mismatch at ' + e.cursor);
    }
    if (!saved.next().done || fs.readFileSync(manifest, 'utf8') !== raw) throw Error('source changed');
    writer.close();
    writer = null;
    // Atomic no-overwrite publication after SQLite has checkpointed and closed.
    fs.linkSync(tmp, sql.file(dir));
    return count + ' verified events (manifest ' + original + ')';
  } finally {
    writer?.close();
    for (const suffix of ['', '-wal', '-shm']) fs.rmSync(tmp + suffix, {force:true});
  }
}

async function main() {
  const root = path.resolve(__dirname, '../jobs');
  for (const job of fs.readdirSync(root, {withFileTypes:true})) {
    const base = path.join(root, job.name, 'logs', 'perf');
    if (!job.isDirectory() || !fs.existsSync(base)) continue;
    for (const run of fs.readdirSync(base, {withFileTypes:true})) {
      if (!run.isDirectory() || !/^[0-9a-f-]{36}$/.test(run.name)) continue;
      const dir = path.join(base, run.name);
      if (!fs.existsSync(path.join(dir, 'manifest.json'))) continue;
      try { console.log(run.name, await migrate(dir)); }
      catch (err) { console.error(run.name, err.message); process.exitCode = 1; }
    }
  }
}
if (require.main === module) main().catch(err => { console.error(err); process.exitCode = 1; });
module.exports = {migrate};
