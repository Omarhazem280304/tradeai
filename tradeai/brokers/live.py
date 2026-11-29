"""LIVE brokers (real money). Every method re-checks the guard; they refuse to act unless the system is
(a) enabled in config, (b) env TRADEAI_ALLOW_LIVE=1, (c) in a live mode granted via signed human authorization.

IMPORTANT: written against the official client libraries but NOT exercised against a real exchange/broker in
development. Test on the broker's sandbox/testnet/paper endpoint first (the defaults below).
Stops are placed exchange-side. If the protective stop cannot be placed, the position is flattened immediately."""
from __future__ import annotations

import os

from .base import Broker


class LiveBroker(Broker):
    kind = "live"
    scope = "live"

    def __init__(self, settings, db, modes):
        self.s, self.db, self.modes = settings, db, modes

    def _guard(self):
        if not self.modes.live_allowed():
            raise PermissionError("live trading is not enabled (config.live_enabled + TRADEAI_ALLOW_LIVE=1 required)")
        if self.modes.current().value not in ("semi_live", "full_live"):
            raise PermissionError("system is not in a live mode")


class CCXTBroker(LiveBroker):
    """Crypto spot via ccxt. sandbox=True uses the exchange testnet where supported."""

    def __init__(self, settings, db, modes, exchange="binance", sandbox=True, api_key=None, api_secret=None):
        super().__init__(settings, db, modes)
        import ccxt  # lazy
        key, sec = api_key or os.environ.get("EXCHANGE_API_KEY"), api_secret or os.environ.get("EXCHANGE_API_SECRET")
        if not key or not sec:
            raise RuntimeError("set EXCHANGE_API_KEY / EXCHANGE_API_SECRET (use a key WITHOUT withdrawal rights)")
        self.ex = getattr(ccxt, exchange)({"apiKey": key, "secret": sec, "enableRateLimit": True})
        if sandbox:
            self.ex.set_sandbox_mode(True)
        self.state_key = f"live_positions:{exchange}"
        self.trade_mode = "live"

    def _pos(self):
        return self.db.kv_get(self.state_key, {})

    def account(self, prices=None) -> dict:
        self._guard()
        bal = self.ex.fetch_balance()
        cash = float(bal.get("total", {}).get("USDT", 0.0))
        pos, eq = [], cash
        for sym, p in self._pos().items():
            px = (prices or {}).get(sym, p["entry"])
            eq += p["qty"] * px
            pos.append({"symbol": sym, "side": 1, "qty": p["qty"], "entry": p["entry"], "stop": p["stop"], "tp": p.get("tp"),
                        "strategy": p.get("strategy", "")})
        return {"equity": eq, "cash": cash, "positions": pos}

    def place(self, order, price, ts) -> dict:
        self._guard()
        if order.dir != 1:
            return {"status": "rejected", "reason": "spot broker: long only"}
        o = self.ex.create_order(order.symbol, "market", "buy", order.qty)
        fill = float(o.get("average") or o.get("price") or price)
        try:
            self.ex.create_order(order.symbol, "market", "sell", order.qty, None, {"stopLossPrice": order.stop_loss})
        except Exception as e:  # never leave an unprotected position
            self.ex.create_order(order.symbol, "market", "sell", order.qty)
            return {"status": "rejected", "reason": f"stop could not be placed, position flattened: {e}"}
        pos = self._pos()
        pos[order.symbol] = {"qty": order.qty, "entry": fill, "stop": order.stop_loss, "tp": order.take_profit,
                             "ts": str(ts), "strategy": order.strategy, "regime": order.regime}
        self.db.kv_set(self.state_key, pos)
        return {"status": "filled", "fill": fill, "qty": order.qty, "order_id": o.get("id")}

    def close(self, symbol, price, ts, reason="manual"):
        self._guard()
        pos = self._pos()
        p = pos.pop(symbol, None)
        if not p:
            return None
        try:
            self.ex.cancel_all_orders(symbol)
        except Exception:
            pass
        o = self.ex.create_order(symbol, "market", "sell", p["qty"])
        px = float(o.get("average") or price)
        pnl = p["qty"] * (px - p["entry"])
        self.db.add_trade(self.trade_mode, symbol, 1, p["qty"], p["entry"], px, p["ts"], str(ts), pnl, 0.0, p.get("strategy", ""),
                          p.get("regime", ""), reason, "ccxt")
        self.db.kv_set(self.state_key, pos)
        return {"symbol": symbol, "exit": px, "pnl": pnl}


class BinanceSpotTestnetBroker(CCXTBroker):
    """Binance Spot testnet only. It deliberately bypasses live-mode gates only because
    the CCXT client is pinned to Binance's sandbox endpoints; it never uses production URLs."""
    scope = "testnet"

    def __init__(self, settings, db, modes, api_key, api_secret):
        super().__init__(settings, db, modes, exchange="binance", sandbox=True, api_key=api_key, api_secret=api_secret)
        self.state_key = "testnet_positions:binance_spot"
        self.trade_mode = "testnet"
        self.sandbox_only = True

    def _guard(self):
        if not getattr(self, "sandbox_only", False):
            raise PermissionError("Binance Testnet broker is not in sandbox mode")


class AlpacaBroker(LiveBroker):
    """US stocks via alpaca-py with native bracket orders. paper=True uses Alpaca's paper endpoint."""

    def __init__(self, settings, db, modes, paper=True):
        super().__init__(settings, db, modes)
        from alpaca.trading.client import TradingClient  # lazy
        self.c = TradingClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"], paper=paper)

    def account(self, prices=None) -> dict:
        self._guard()
        a = self.c.get_account()
        pos = [{"symbol": p.symbol, "side": 1 if float(p.qty) > 0 else -1, "qty": abs(float(p.qty)),
                "entry": float(p.avg_entry_price), "stop": None, "tp": None, "strategy": ""} for p in self.c.get_all_positions()]
        return {"equity": float(a.equity), "cash": float(a.cash), "positions": pos}

    def place(self, order, price, ts) -> dict:
        self._guard()
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest, StopLossRequest, TakeProfitRequest
        tp = order.take_profit or (price + order.dir * 4 * abs(price - order.stop_loss))
        req = MarketOrderRequest(symbol=order.symbol, qty=int(order.qty), side=OrderSide.BUY if order.dir == 1 else OrderSide.SELL,
                                 time_in_force=TimeInForce.GTC, order_class=OrderClass.BRACKET,
                                 take_profit=TakeProfitRequest(limit_price=round(tp, 2)),
                                 stop_loss=StopLossRequest(stop_price=round(order.stop_loss, 2)))
        o = self.c.submit_order(req)
        return {"status": "submitted", "order_id": str(o.id), "qty": int(order.qty)}

    def close(self, symbol, price, ts, reason="manual"):
        self._guard()
        self.c.close_position(symbol)
        return {"symbol": symbol, "status": "close_requested"}


class MT5Broker(LiveBroker):
    """Forex/CFD via MetaTrader 5. Not implemented: the MetaTrader5 Python package is Windows-only and needs
    a running terminal. Implement place/close/account with mt5.order_send() on that machine, keep the same guard."""

    def __init__(self, *a, **k):
        raise NotImplementedError("MT5 integration must run on a Windows host with the terminal; see docstring")
