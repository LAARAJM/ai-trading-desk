"""Base SQLite unique : cache des données, appels IA, décisions, ordres, positions, trades, leçons, performances."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS kv_cache (key TEXT PRIMARY KEY, value TEXT, fetched_at REAL, ttl REAL);
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS llm_calls (
    ts TEXT, day_pt TEXT, model TEXT, agent TEXT, prompt_hash TEXT,
    in_tok INTEGER, out_tok INTEGER, latency REAL, status TEXT, response TEXT);
CREATE TABLE IF NOT EXISTS cycles (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, kind TEXT, equity REAL, cash REAL,
    regime TEXT, gross_cap REAL, notes TEXT, snapshot TEXT);
CREATE TABLE IF NOT EXISTS decisions (
    cycle_id INTEGER, ts TEXT, symbol TEXT, action TEXT, conviction INTEGER, reason_code TEXT,
    rationale TEXT, evidence TEXT, outcome TEXT, rule TEXT, score REAL);
CREATE TABLE IF NOT EXISTS orders (
    cycle_id INTEGER, ts TEXT, day TEXT, symbol TEXT, side TEXT, qty REAL, kind TEXT,
    limit_price REAL, stop_price REAL, decision_price REAL, client_id TEXT, broker_id TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS positions_state (
    symbol TEXT PRIMARY KEY, entry_day TEXT, entry_price REAL, qty REAL, initial_stop REAL, stop REAL,
    highest REAL, partial_taken INTEGER DEFAULT 0, conviction INTEGER, reason TEXT, score REAL);
CREATE TABLE IF NOT EXISTS trades (
    symbol TEXT, entry_day TEXT, exit_day TEXT, entry_price REAL, exit_price REAL, qty REAL,
    r_multiple REAL, pnl REAL, exit_reason TEXT, conviction INTEGER, reason TEXT, score REAL);
CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, text TEXT, condition TEXT,
    evidence TEXT, confidence REAL, expires TEXT);
CREATE TABLE IF NOT EXISTS equity (day TEXT PRIMARY KEY, equity REAL, spy REAL);
CREATE TABLE IF NOT EXISTS shadow (day TEXT, name TEXT, value REAL, PRIMARY KEY (day, name));
CREATE TABLE IF NOT EXISTS features (day TEXT, symbol TEXT, data TEXT, PRIMARY KEY (day, symbol));
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def ex(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self.lock:
            cur = self.db.execute(sql, params)
            self.db.commit()
            return cur

    def q(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self.lock:
            return self.db.execute(sql, params).fetchall()

    # ---------- cache clé/valeur avec durée de vie ----------
    def cache_get(self, key: str) -> Any | None:
        row = self.q("SELECT value, fetched_at, ttl FROM kv_cache WHERE key=?", (key,))
        if row and time.time() - row[0][1] < row[0][2]:
            return json.loads(row[0][0])
        return None

    def cache_put(self, key: str, value: Any, ttl: float):
        self.ex("INSERT OR REPLACE INTO kv_cache VALUES (?,?,?,?)",
                (key, json.dumps(value, default=str), time.time(), ttl))

    def cached(self, key: str, ttl: float, fn):
        v = self.cache_get(key)
        if v is None:
            v = fn()
            self.cache_put(key, v, ttl)
        return v

    # ---------- état persistant ----------
    def get(self, key: str, default=None):
        row = self.q("SELECT value FROM state WHERE key=?", (key,))
        return json.loads(row[0][0]) if row else default

    def set(self, key: str, value):
        self.ex("INSERT OR REPLACE INTO state VALUES (?,?)", (key, json.dumps(value, default=str)))

    # ---------- raccourcis métier ----------
    def entries_today(self, day: str) -> int:
        return self.q("SELECT COUNT(*) FROM orders WHERE day=? AND side='BUY' AND status NOT LIKE 'erreur%'",
                      (day,))[0][0]

    def rejects_today(self, day: str) -> int:
        return self.q("SELECT COUNT(*) FROM orders WHERE day=? AND status LIKE 'erreur%'", (day,))[0][0]

    def last_exit(self, symbol: str) -> tuple[str, str] | None:
        row = self.q("SELECT exit_day, exit_reason FROM trades WHERE symbol=? ORDER BY exit_day DESC LIMIT 1",
                     (symbol,))
        return row[0] if row else None

    def turnover_since(self, day: str) -> float:
        return self.q("SELECT COALESCE(SUM(qty * COALESCE(decision_price, 0)), 0) FROM orders "
                      "WHERE day>=? AND status NOT LIKE 'erreur%' AND status!='dry_run'", (day,))[0][0]

    def active_lessons(self, today: str, limit: int = 5) -> list[dict]:
        rows = self.q("SELECT text, condition, confidence FROM lessons WHERE expires>=? "
                      "ORDER BY confidence DESC LIMIT ?", (today, limit))
        return [{"lesson": r[0], "when": r[1], "confidence": r[2]} for r in rows]

    def position_state(self, symbol: str) -> dict | None:
        cols = ["symbol", "entry_day", "entry_price", "qty", "initial_stop", "stop", "highest",
                "partial_taken", "conviction", "reason", "score"]
        row = self.q(f"SELECT {','.join(cols)} FROM positions_state WHERE symbol=?", (symbol,))  # nosec B608 - constant column list, values parameterised
        return dict(zip(cols, row[0])) if row else None

    def all_position_states(self) -> dict[str, dict]:
        syms = [r[0] for r in self.q("SELECT symbol FROM positions_state")]
        return {s: self.position_state(s) for s in syms}

    def upsert_position(self, p: dict):
        cols = ["symbol", "entry_day", "entry_price", "qty", "initial_stop", "stop", "highest",
                "partial_taken", "conviction", "reason", "score"]
        self.ex(f"INSERT OR REPLACE INTO positions_state ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                tuple(p.get(c) for c in cols))  # nosec B608 - constant column list

    def delete_position(self, symbol: str):
        self.ex("DELETE FROM positions_state WHERE symbol=?", (symbol,))


def today_str(d: date | None = None) -> str:
    return (d or date.today()).isoformat()
