'use strict';
const path = require('node:path');
const { setTimeout: delay } = require('node:timers/promises');
const file = dir => path.join(dir, 'performance.sqlite');

function open(filename, readOnly) {
  const { DatabaseSync } = require('node:sqlite');
  return new DatabaseSync(filename, { readOnly });
}

class Writer {
  constructor(filename, meta) {
    const db = this.db = open(filename, false);
    try {
      if (db.prepare('PRAGMA journal_mode=WAL').get().journal_mode !== 'wal')
        throw Error('SQLite WAL unavailable');
      db.exec(`
        PRAGMA synchronous=NORMAL;
        PRAGMA wal_autocheckpoint=512;
        PRAGMA user_version=1;
        CREATE TABLE run(id INTEGER PRIMARY KEY CHECK(id=1), meta TEXT NOT NULL);
        CREATE TABLE events(cursor INTEGER PRIMARY KEY, ts INTEGER NOT NULL, type TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE INDEX events_ts ON events(ts);
        CREATE INDEX events_type ON events(type, cursor);
      `);
      this.insert = db.prepare('INSERT INTO events VALUES(?,?,?,?)');
      this.save = db.prepare('INSERT OR REPLACE INTO run VALUES(1,?)');
      this.save.run(JSON.stringify(meta));
    } catch (err) {
      db.close();
      throw err;
    }
  }
  async append(events, meta) {
    // Never wait on a lock inside Node's event loop. Retry the entire batch after rollback.
    const snapshot = JSON.stringify(meta);
    for (let retry = 0; ; retry++) {
      try {
        this.db.exec('BEGIN IMMEDIATE');
        for (const e of events) this.insert.run(e.cursor, e.tsMs, e.type, JSON.stringify(e));
        this.save.run(snapshot);
        this.db.exec('COMMIT');
        return;
      } catch (err) {
        if (this.db.isTransaction) this.db.exec('ROLLBACK');
        if (retry >= 7 || ![5, 6].includes(err.errcode & 255)) throw err;
        await delay(20 * 2 ** retry);
      }
    }
  }
  close() { this.db.close(); }
}

function readMeta(dir) {
  const db = open(file(dir), true);
  try { return JSON.parse(db.prepare('SELECT meta FROM run WHERE id=1').get().meta); }
  finally { db.close(); }
}

async function* records(dir, end, after, from, to, type) {
  const db = open(file(dir), true);
  try {
    // Bound each read transaction so slow exports don't pin the WAL. Rows are append-only.
    const query = db.prepare('SELECT cursor,payload FROM events WHERE cursor>? AND cursor<=? AND ts>=? AND ts<?'
      + (type ? ' AND type=?' : '') + ' ORDER BY cursor LIMIT 512');
    while (after < end) {
      const rows = query.all(after, end, from, Math.min(to, Number.MAX_SAFE_INTEGER), ...(type ? [type] : []));
      for (const row of rows) {
        after = row.cursor;
        yield JSON.parse(row.payload);
      }
      if (rows.length < 512) break;
      await new Promise(resolve => setImmediate(resolve));
    }
  } finally { db.close(); }
}

module.exports = { file, Writer, readMeta, records };
