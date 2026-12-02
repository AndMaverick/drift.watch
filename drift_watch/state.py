"""Durable monitoring state: a quantile sketch and a sequential test per named stream, committed atomically in SQLite (WAL).

Each ``observe`` call applies a batch of values to a stream and commits the new sketch, the new test state, the stream
offset and any alerts in one transaction. After a crash the stream is exactly at the last committed batch, and ``offset``
says where to resume, so replaying the source from that offset reproduces the uninterrupted run bit for bit (the sketch's
random generator state is part of what is stored). Alerts inside ``cooldown`` observations of the previous one on the same
stream are counted as suppressed instead of recorded.
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .sequential import MixtureSPRT
from .sketch import QuantileSketch

SCHEMA = """
CREATE TABLE IF NOT EXISTS streams(
  name TEXT PRIMARY KEY, offset INTEGER NOT NULL, sketch TEXT NOT NULL, test TEXT NOT NULL,
  last_alert INTEGER, suppressed INTEGER NOT NULL DEFAULT 0, config TEXT NOT NULL, updated_at REAL);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, stream TEXT NOT NULL, at_offset INTEGER NOT NULL, e_value REAL NOT NULL);
CREATE INDEX IF NOT EXISTS alerts_by_stream ON alerts(stream, at_offset);
"""
SCHEMA_VERSION = 2  # 1 was never released; 0 is the first release (no version stored, no updated_at column, no alert index); 2: this layout


@dataclass(frozen=True)
class Alert:
    stream: str
    at_offset: int
    e_value: float


class StateStore:
    def __init__(self, path: str, busy_ms: int = 5000) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, timeout=busy_ms / 1000, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._migrate()

    def _migrate(self) -> None:
        """Bring the file to ``SCHEMA_VERSION``. Everything happens in one transaction, so a crash leaves the old version intact."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                version = self._db.execute("PRAGMA user_version").fetchone()[0]
                if version > SCHEMA_VERSION:
                    raise RuntimeError(f"database schema {version} is newer than this code understands ({SCHEMA_VERSION})")
                existing = {r[1] for r in self._db.execute("PRAGMA table_info(streams)")}
                if existing and "updated_at" not in existing:
                    self._db.execute("ALTER TABLE streams ADD COLUMN updated_at REAL")
                for stmt in SCHEMA.split(";"):
                    if stmt.strip():
                        self._db.execute(stmt)
                self._db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def schema_version(self) -> int:
        with self._lock:
            return int(self._db.execute("PRAGMA user_version").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def create(self, name: str, mu0: float, sd: float, alpha: float = 0.01, tau: float = 1.0, k: int = 128, seed: int = 0,
               cooldown: int = 0) -> None:
        """Register a stream. Re-registering an existing name is a no-op so a restart can call it unconditionally."""
        cfg = {"mu0": mu0, "sd": sd, "alpha": alpha, "tau": tau, "cooldown": cooldown}
        with self._lock:
            row = self._db.execute("SELECT 1 FROM streams WHERE name=?", (name,)).fetchone()
            if row:
                return
            test = MixtureSPRT(mu0, sd, alpha, tau)
            self._db.execute("INSERT INTO streams(name, offset, sketch, test, config) VALUES(?,?,?,?,?)",
                             (name, 0, QuantileSketch(k, seed).to_json(), json.dumps({"n": test.n, "s": test.s}), json.dumps(cfg)))

    def _load(self, name: str) -> tuple[int, QuantileSketch, MixtureSPRT, int | None, int, dict[str, Any]]:
        row = self._db.execute("SELECT offset, sketch, test, last_alert, suppressed, config FROM streams WHERE name=?", (name,)).fetchone()
        if row is None:
            raise KeyError(name)
        offset, sk, tst, last, supp, cfg = row
        cfg = json.loads(cfg)
        test = MixtureSPRT(cfg["mu0"], cfg["sd"], cfg["alpha"], cfg["tau"])
        t = json.loads(tst)
        test.n, test.s = t["n"], t["s"]
        return offset, QuantileSketch.from_json(sk), test, last, supp, cfg

    def offset(self, name: str) -> int:
        with self._lock:
            return self._load(name)[0]

    def observe(self, name: str, values: Iterable[float]) -> list[Alert]:
        """Apply a batch atomically. Returns the alerts recorded (not the suppressed ones)."""
        vals = [float(v) for v in values]
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")  # take the write lock before reading, so writers in other processes cannot interleave
            try:
                offset, sketch, test, last, supp, cfg = self._load(name)
                alerts: list[Alert] = []
                for v in vals:
                    offset += 1
                    sketch.update(v)
                    if test.update(v):
                        if last is not None and offset - last <= cfg["cooldown"]:
                            supp += 1
                        else:
                            alerts.append(Alert(name, offset, math.exp(test.threshold)))
                            last = offset
                self._db.execute("UPDATE streams SET offset=?, sketch=?, test=?, last_alert=?, suppressed=?, updated_at=? WHERE name=?",
                                 (offset, sketch.to_json(), json.dumps({"n": test.n, "s": test.s}), last, supp, time.time(), name))
                self._db.executemany("INSERT INTO alerts(stream, at_offset, e_value) VALUES(?,?,?)",
                                     [(a.stream, a.at_offset, a.e_value) for a in alerts])
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            return alerts

    def sketch(self, name: str) -> QuantileSketch:
        with self._lock:
            return self._load(name)[1]

    def test_state(self, name: str) -> tuple[int, float]:
        with self._lock:
            t = self._load(name)[2]
            return t.n, t.s

    def alerts(self, name: str | None = None) -> list[Alert]:
        with self._lock:
            q = "SELECT stream, at_offset, e_value FROM alerts" + (" WHERE stream=?" if name else "") + " ORDER BY id"
            return [Alert(*r) for r in self._db.execute(q, (name,) if name else ())]

    def suppressed(self, name: str) -> int:
        with self._lock:
            return self._load(name)[4]
