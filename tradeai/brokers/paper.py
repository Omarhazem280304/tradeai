"""Paper broker with realistic frictions. State persists in SQLite so memory survives restarts.
Entries fill at the reference price +/- slippage (a stand-in for next-bar open), stops/targets are checked
against the high/low of every bar that closes AFTER entry, commissions charged on both sides."""
from __future__ import annotations

from .base import Broker


class PaperBroker(Broker):
    kind = "paper"

    def __init__(self, db, settings, scope="paper"):
        self.db, self.s, self.scope = db, settings, scope
        self.key = f"broker:{scope}"
        st = db.kv_get(self.key) or {"cash": settings.initial_equity, "positions": {}}
        self.state = st
        self.on_close = None   # callback(trade_dict)

    def _save(self):
        self.db.kv_set(self.key, self.state)

    def account(self, prices=None) -> dict:
        eq, pos = self.state["cash"], []
        for sym, p in self.state["positions"].items():
            px = (prices or {}).get(sym, p["entry"])
            eq += p["side"] * p["qty"] * (px - p["entry"])
            pos.append({"symbol": sym, "side": p["side"], "qty": p["qty"], "entry": p["entry"], "stop": p["stop"],
                        "tp": p["tp"], "strategy": p["strategy"], "ts": p["ts"]})
        return {"equity": eq, "cash": self.state["cash"], "positions": pos}

    def place(self, order, price, ts) -> dict:
        if order.symbol in self.state["positions"]:
            return {"status": "rejected", "reason": "position exists"}
        slip, fee = self.s.costs.slippage_pct / 100, self.s.costs.commission_pct / 100
        fill = price * (1 + order.dir * slip)
        efee = order.qty * fill * fee
        self.state["cash"] -= efee
        self.state["positions"][order.symbol] = {
            "side": order.dir, "qty": order.qty, "entry": fill, "stop": order.stop_loss, "tp": order.take_profit,
            "entry_fee": efee, "ts": str(ts), "last_bar": str(ts), "strategy": order.strategy, "regime": order.regime,
            "evidence": order.evidence, "ref_price": price}
        self._save()
        return {"status": "filled", "fill": fill, "ref_price": price, "qty": order.qty, "fee": efee,
                "slippage_pct": order.dir * (fill - price) / price * 100}

    def _close(self, symbol, px, ts, reason):
        p = self.state["positions"].pop(symbol)
        fee = self.s.costs.commission_pct / 100
        gross = p["side"] * p["qty"] * (px - p["entry"])
        xfee = p["qty"] * px * fee
        self.state["cash"] += gross - xfee
        net = gross - xfee - p["entry_fee"]
        tr = {"mode": self.scope, "symbol": symbol, "side": p["side"], "qty": p["qty"], "entry": p["entry"], "exit": px,
              "ts_open": p["ts"], "ts_close": str(ts), "pnl": net, "fees": p["entry_fee"] + xfee,
              "strategy": p["strategy"], "regime": p["regime"], "exit_reason": reason, "source": "paper",
              "evidence": p.get("evidence", "exploratory")}
        tr["id"] = self.db.add_trade(**{("exit_" if k == "exit" else k): v for k, v in tr.items()})
        self._save()
        if self.on_close:
            self.on_close(tr)
        return tr

    def close(self, symbol, price, ts, reason="manual"):
        p = self.state["positions"].get(symbol)
        if not p:
            return None
        return self._close(symbol, price * (1 - p["side"] * self.s.costs.slippage_pct / 100), ts, reason)

    def on_bars(self, symbol, df) -> list:
        """Process bars that closed after the position's last checked bar (stop first, pessimistic)."""
        closed = []
        p = self.state["positions"].get(symbol)
        if not p:
            return closed
        slip = self.s.costs.slippage_pct / 100
        new = df[df.index > _ts(p["last_bar"])]
        for ts, bar in new.iterrows():
            d, stop, tp = p["side"], p["stop"], p["tp"]
            hit = None
            if d == 1:
                if stop and bar["low"] <= stop:
                    hit = (min(stop, bar["open"]) * (1 - slip), "stop")
                elif tp and bar["high"] >= tp:
                    hit = (max(tp, bar["open"]), "tp")
            else:
                if stop and bar["high"] >= stop:
                    hit = (max(stop, bar["open"]) * (1 + slip), "stop")
                elif tp and bar["low"] <= tp:
                    hit = (min(tp, bar["open"]), "tp")
            if hit:
                closed.append(self._close(symbol, hit[0], ts, hit[1]))
                return closed
            p["last_bar"] = str(ts)
        self._save()
        return closed


def _ts(s):
    import pandas as pd
    t = pd.Timestamp(s)
    return t.tz_localize("UTC") if t.tzinfo is None else t
