"""Persistent memory: every experiment, decision, trade, lesson and note lives here."""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path

from ..util import now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS strategies(name TEXT PRIMARY KEY, kind TEXT, spec_json TEXT, status TEXT DEFAULT 'candidate', created TEXT);
CREATE TABLE IF NOT EXISTS deployments(strategy TEXT, symbol TEXT, timeframe TEXT, params_json TEXT, metrics_json TEXT,
  status TEXT DEFAULT 'active', ts TEXT, PRIMARY KEY(strategy,symbol,timeframe));
CREATE TABLE IF NOT EXISTS experiments(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, strategy TEXT, symbol TEXT, timeframe TEXT,
  kind TEXT, n_trials INTEGER DEFAULT 0, params_json TEXT, metrics_json TEXT, verdict TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS holdout(strategy TEXT, symbol TEXT, timeframe TEXT, ts TEXT, result_json TEXT, PRIMARY KEY(strategy,symbol,timeframe));
CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, bar_ts TEXT, mode TEXT, symbol TEXT, strategy TEXT,
  action TEXT, rationale TEXT, context_json TEXT, model TEXT, tokens_in INTEGER DEFAULT 0, tokens_out INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS ix_dec ON decisions(symbol,strategy,bar_ts);
CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY AUTOINCREMENT, mode TEXT, symbol TEXT, side INTEGER, qty REAL, entry REAL,
  exit REAL, ts_open TEXT, ts_close TEXT, pnl REAL, fees REAL, ret_pct REAL, strategy TEXT, regime TEXT, exit_reason TEXT, source TEXT);
CREATE TABLE IF NOT EXISTS lessons(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, text TEXT, tags TEXT, regime TEXT, strategy TEXT,
  validated INTEGER DEFAULT 0, evidence INTEGER);
CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, text TEXT, tags TEXT);
CREATE TABLE IF NOT EXISTS approvals(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, status TEXT, order_json TEXT, rationale TEXT, decided_ts TEXT);
CREATE TABLE IF NOT EXISTS token_usage(day TEXT, model TEXT, tokens_in INTEGER, tokens_out INTEGER, PRIMARY KEY(day,model));
CREATE TABLE IF NOT EXISTS equity(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, scope TEXT, equity REAL);
-- learning layer -------------------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS journal(id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, evidence TEXT, scope TEXT, status TEXT,
  ts_open TEXT, ts_close TEXT, symbol TEXT, timeframe TEXT, strategy TEXT, version TEXT, params_json TEXT, context_json TEXT,
  signal TEXT, side INTEGER, planned_entry REAL, planned_stop REAL, planned_tp REAL, planned_qty REAL, planned_risk_usd REAL,
  planned_risk_pct REAL, assumed_cost_pct REAL, fill_price REAL, slippage_pct REAL, fees REAL, exit_price REAL, pnl REAL,
  ret_pct REAL, r_multiple REAL, exit_reason TEXT, bars_held INTEGER, trade_id INTEGER, experiment_id INTEGER,
  review_json TEXT, outcome_json TEXT);
CREATE INDEX IF NOT EXISTS ix_j ON journal(scope, status, symbol);
CREATE TABLE IF NOT EXISTS failure_cases(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, day TEXT, journal_id INTEGER, scope TEXT,
  symbol TEXT, timeframe TEXT, strategy TEXT, version TEXT, regime TEXT, cause TEXT, cause_detail TEXT, confidence TEXT,
  loss_r REAL, context_json TEXT, status TEXT DEFAULT 'open', check_id INTEGER);
CREATE TABLE IF NOT EXISTS checks(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, name TEXT UNIQUE, status TEXT, action TEXT, scale REAL,
  strategy TEXT, symbol TEXT, spec_json TEXT, source_cases_json TEXT, evidence_json TEXT, human_approved INTEGER DEFAULT 0,
  activated_ts TEXT, retired_ts TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS strategy_versions(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, strategy TEXT, symbol TEXT, timeframe TEXT,
  version TEXT, params_json TEXT, status TEXT, parent_id INTEGER, evidence_json TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS change_proposals(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, strategy TEXT, symbol TEXT, timeframe TEXT,
  base_version TEXT, candidate TEXT, hypothesis TEXT, case_ids_json TEXT, status TEXT, comparison_json TEXT, decision_reason TEXT,
  decided_ts TEXT, decided_by TEXT);
"""

MIGRATIONS = [("trades", "evidence", "TEXT DEFAULT 'exploratory'"), ("approvals", "reply", "TEXT"), ("approvals", "fingerprint", "TEXT")]


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_\-\|/\.]{3,}", (s or "").lower()))


class MemoryDB:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.conn.executescript(SCHEMA)
            for table, col, ddl in MIGRATIONS:      # additive, idempotent: old databases keep working
                if col not in {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

    # -- low level -------------------------------------------------------
    def q(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def x(self, sql, args=()):
        with self.lock:
            return self.conn.execute(sql, args).lastrowid

    def insert(self, table, row: dict) -> int:
        cols = ",".join(row)
        return self.x(f"INSERT INTO {table}({cols}) VALUES({','.join('?' * len(row))})", tuple(row.values()))

    def update(self, table, id_, row: dict):
        self.x(f"UPDATE {table} SET {','.join(k + '=?' for k in row)} WHERE id=?", (*row.values(), id_))

    def select(self, table, where: dict | None = None, order="rowid", limit=None):
        sql, args = f"SELECT * FROM {table}", []
        if where:
            sql += " WHERE " + " AND ".join(f"{k}=?" for k in where)
            args = list(where.values())
        sql += f" ORDER BY {order}" + (f" LIMIT {int(limit)}" if limit else "")
        return self.q(sql, args)

    # -- key/value -------------------------------------------------------
    def kv_get(self, key, default=None):
        rows = self.q("SELECT value FROM kv WHERE key=?", (key,))
        return json.loads(rows[0]["value"]) if rows else default

    def kv_set(self, key, val):
        self.x("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
               (key, json.dumps(val)))

    def kv_del(self, key):
        self.x("DELETE FROM kv WHERE key=?", (key,))

    # -- strategies / deployments ----------------------------------------
    def upsert_strategy(self, name, kind, spec=None, status="candidate"):
        self.x("INSERT INTO strategies(name,kind,spec_json,status,created) VALUES(?,?,?,?,?) "
               "ON CONFLICT(name) DO UPDATE SET spec_json=excluded.spec_json, kind=excluded.kind",
               (name, kind, json.dumps(spec) if spec is not None else None, status, now_iso()))

    def get_strategy(self, name):
        rows = self.q("SELECT * FROM strategies WHERE name=?", (name,))
        return rows[0] if rows else None

    def list_strategies(self):
        return self.q("SELECT name,kind,status FROM strategies ORDER BY created")

    def set_strategy_status(self, name, status):
        self.x("UPDATE strategies SET status=? WHERE name=?", (status, name))

    def set_deployment(self, strategy, symbol, timeframe, params, metrics, status="active"):
        self.x("INSERT INTO deployments(strategy,symbol,timeframe,params_json,metrics_json,status,ts) VALUES(?,?,?,?,?,?,?) "
               "ON CONFLICT(strategy,symbol,timeframe) DO UPDATE SET params_json=excluded.params_json, "
               "metrics_json=excluded.metrics_json, status=excluded.status, ts=excluded.ts",
               (strategy, symbol, timeframe, json.dumps(params), json.dumps(metrics), status, now_iso()))

    def set_deployment_status(self, strategy, symbol, timeframe, status):
        self.x("UPDATE deployments SET status=? WHERE strategy=? AND symbol=? AND timeframe=?", (status, strategy, symbol, timeframe))

    def list_deployments(self, symbol=None, timeframe=None, status="active"):
        sql, args = "SELECT * FROM deployments WHERE status=?", [status]
        if symbol:
            sql += " AND symbol=?"; args.append(symbol)
        if timeframe:
            sql += " AND timeframe=?"; args.append(timeframe)
        rows = self.q(sql, args)
        for r_ in rows:
            r_["params"] = json.loads(r_["params_json"])
            r_["metrics"] = json.loads(r_["metrics_json"])
        return rows

    # -- experiments / holdout -------------------------------------------
    def add_experiment(self, strategy, symbol, timeframe, kind, params, metrics, verdict, n_trials=0, notes=""):
        return self.x("INSERT INTO experiments(ts,strategy,symbol,timeframe,kind,n_trials,params_json,metrics_json,verdict,notes) "
                      "VALUES(?,?,?,?,?,?,?,?,?,?)",
                      (now_iso(), strategy, symbol, timeframe, kind, int(n_trials), json.dumps(params, default=str),
                       json.dumps(metrics, default=str), verdict, notes))

    def count_trials(self, symbol, timeframe) -> int:
        rows = self.q("SELECT COALESCE(SUM(n_trials),0) n FROM experiments WHERE symbol=? AND timeframe=?", (symbol, timeframe))
        return int(rows[0]["n"])

    def recent_experiments(self, limit=10):
        return self.q("SELECT id,ts,strategy,symbol,timeframe,kind,verdict,notes FROM experiments ORDER BY id DESC LIMIT ?", (limit,))

    def get_holdout(self, strategy, symbol, timeframe):
        rows = self.q("SELECT result_json FROM holdout WHERE strategy=? AND symbol=? AND timeframe=?", (strategy, symbol, timeframe))
        return json.loads(rows[0]["result_json"]) if rows else None

    def set_holdout(self, strategy, symbol, timeframe, result):
        self.x("INSERT OR REPLACE INTO holdout(strategy,symbol,timeframe,ts,result_json) VALUES(?,?,?,?,?)",
               (strategy, symbol, timeframe, now_iso(), json.dumps(result, default=str)))

    def count_holdouts(self, symbol, timeframe) -> int:
        return int(self.q("SELECT COUNT(*) n FROM holdout WHERE symbol=? AND timeframe=?", (symbol, timeframe))[0]["n"])

    # -- decisions / trades ----------------------------------------------
    def add_decision(self, mode, symbol, strategy, action, rationale="", context=None, bar_ts="", model="", tin=0, tout=0):
        return self.x("INSERT INTO decisions(ts,bar_ts,mode,symbol,strategy,action,rationale,context_json,model,tokens_in,tokens_out) "
                      "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                      (now_iso(), str(bar_ts), mode, symbol, strategy, action, (rationale or "")[:500],
                       json.dumps(context, default=str) if context is not None else None, model, tin, tout))

    def has_decision(self, symbol, strategy, bar_ts) -> bool:
        return bool(self.q("SELECT 1 FROM decisions WHERE symbol=? AND strategy=? AND bar_ts=? LIMIT 1", (symbol, strategy, str(bar_ts))))

    def add_trade(self, mode, symbol, side, qty, entry, exit_, ts_open, ts_close, pnl, fees, strategy="", regime="",
                  exit_reason="", source="", ret_pct=None, evidence="exploratory"):
        if ret_pct is None and entry and qty:
            ret_pct = pnl / (abs(qty) * entry) * 100
        return self.x("INSERT INTO trades(mode,symbol,side,qty,entry,exit,ts_open,ts_close,pnl,fees,ret_pct,strategy,regime,exit_reason,source,evidence) "
                      "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (mode, symbol, int(side), qty, entry, exit_, str(ts_open), str(ts_close), pnl, fees, ret_pct,
                       strategy, regime, exit_reason, source, evidence))

    def trades(self, mode=None, since=None, strategy=None, evidence=None):
        sql, args = "SELECT * FROM trades WHERE 1=1", []
        if mode:
            sql += " AND mode=?"; args.append(mode)
        if since:
            sql += " AND ts_close>=?"; args.append(str(since))
        if strategy:
            sql += " AND strategy=?"; args.append(strategy)
        if evidence:
            sql += " AND evidence=?"; args.append(evidence)
        return self.q(sql + " ORDER BY ts_close", args)

    def count_trades_opened_on(self, mode, day: str) -> int:
        return int(self.q("SELECT COUNT(*) n FROM trades WHERE mode=? AND substr(ts_open,1,10)=?", (mode, day))[0]["n"])

    # -- lessons / notes -------------------------------------------------
    def add_lesson(self, text, tags="", regime="", strategy="", validated=False, evidence=None):
        return self.x("INSERT INTO lessons(ts,text,tags,regime,strategy,validated,evidence) VALUES(?,?,?,?,?,?,?)",
                      (now_iso(), text[:600], tags, regime, strategy, int(validated), evidence))

    def search_lessons(self, query="", limit=5):
        rows = self.q("SELECT * FROM lessons ORDER BY id DESC LIMIT 500")
        qw = _words(query)
        scored = []
        for i, row in enumerate(rows):
            hay = _words(f"{row['text']} {row['tags']} {row['regime']} {row['strategy']}")
            s = len(qw & hay) * 2 + (1.5 if row["validated"] else 0) + max(0.0, 1.0 - i / 200)
            if not qw or qw & hay:
                scored.append((s, row))
        scored.sort(key=lambda t: -t[0])
        return [r_ for _, r_ in scored[:limit]]

    def add_note(self, text, tags=""):
        return self.x("INSERT INTO notes(ts,text,tags) VALUES(?,?,?)", (now_iso(), text, tags))

    # -- approvals -------------------------------------------------------
    def add_approval(self, order: dict, rationale="", fingerprint=""):
        return self.x("INSERT INTO approvals(ts,status,order_json,rationale,fingerprint) VALUES(?,?,?,?,?)",
                      (now_iso(), "pending", json.dumps(order), rationale, fingerprint))

    def get_approval(self, aid):
        rows = self.q("SELECT * FROM approvals WHERE id=?", (aid,))
        if not rows:
            return None
        rows[0]["order"] = json.loads(rows[0]["order_json"])
        return rows[0]

    def list_approvals(self, status="pending"):
        rows = self.q("SELECT * FROM approvals WHERE status=? ORDER BY id", (status,))
        for r_ in rows:
            r_["order"] = json.loads(r_["order_json"])
        return rows

    def set_approval(self, aid, status, reply=None):
        self.x("UPDATE approvals SET status=?, decided_ts=?, reply=COALESCE(?,reply) WHERE id=?", (status, now_iso(), reply, aid))

    # -- tokens / equity -------------------------------------------------
    def add_tokens(self, model, tin, tout):
        day = now_iso()[:10]
        self.x("INSERT INTO token_usage(day,model,tokens_in,tokens_out) VALUES(?,?,?,?) "
               "ON CONFLICT(day,model) DO UPDATE SET tokens_in=tokens_in+excluded.tokens_in, tokens_out=tokens_out+excluded.tokens_out",
               (day, model, int(tin), int(tout)))

    def tokens_today(self) -> int:
        rows = self.q("SELECT COALESCE(SUM(tokens_in+tokens_out),0) n FROM token_usage WHERE day=?", (now_iso()[:10],))
        return int(rows[0]["n"])

    def add_equity(self, scope, equity, ts=None):
        self.x("INSERT INTO equity(ts,scope,equity) VALUES(?,?,?)", (str(ts or now_iso()), scope, float(equity)))
