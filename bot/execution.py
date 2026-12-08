"""Exécution des ordres sur le compte DÉMO Alpaca (paper=True forcé) et réconciliation."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, OrderType, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (GetCalendarRequest, GetOrdersRequest, LimitOrderRequest, MarketOrderRequest,
                                     ReplaceOrderRequest, StopLossRequest, StopOrderRequest)

log = logging.getLogger(__name__)


class Broker:
    def __init__(self, key: str, secret: str):
        self.t = TradingClient(key, secret, paper=True)  # compte démo uniquement

    # ---------------- lecture ----------------
    def clock(self):
        return self.t.get_clock()

    def trading_day(self, day) -> dict | None:
        cal = self.t.get_calendar(GetCalendarRequest(start=day, end=day))
        if not cal:
            return None
        c = cal[0]
        return {"open": c.open, "close": c.close}

    def account(self) -> dict:
        a = self.t.get_account()
        return {"equity": float(a.equity), "last_equity": float(a.last_equity), "cash": float(a.cash),
                "buying_power": float(a.buying_power), "daytrade_count": int(a.daytrade_count or 0)}

    def positions(self) -> dict[str, dict]:
        return {p.symbol: {"qty": float(p.qty), "avg_entry": float(p.avg_entry_price),
                           "price": float(p.current_price), "market_value": float(p.market_value),
                           "unrealized_plpc": float(p.unrealized_plpc)}
                for p in self.t.get_all_positions()}

    def open_orders(self, symbol: str | None = None):
        req = GetOrdersRequest(status=QueryOrderStatus.OPEN, nested=True, limit=500,
                               symbols=[symbol] if symbol else None)
        return self.t.get_orders(req)

    def stop_orders(self, symbol: str) -> list:
        out = []
        for o in self.open_orders(symbol):
            for x in [o] + list(o.legs or []):
                if x.side == OrderSide.SELL and x.order_type in (OrderType.STOP, OrderType.STOP_LIMIT) \
                        and x.status not in ("filled", "canceled"):
                    out.append(x)
        return out

    # ---------------- ordres ----------------
    def buy_with_stop(self, symbol: str, qty: int, limit: float, stop: float, client_id: str):
        """Achat à cours limité + stop-loss attaché (OTO). Les deux restent actifs (GTC)."""
        req = LimitOrderRequest(symbol=symbol, qty=qty, side=OrderSide.BUY, limit_price=round(limit, 2),
                                time_in_force=TimeInForce.GTC, order_class=OrderClass.OTO,
                                stop_loss=StopLossRequest(stop_price=round(stop, 2)), client_order_id=client_id)
        return self.t.submit_order(req)

    def _cancel_stops(self, symbol: str):
        for o in self.stop_orders(symbol):
            try:
                self.t.cancel_order_by_id(o.id)
            except Exception as e:  # noqa: BLE001
                log.warning("Annulation stop %s : %s", symbol, e)

    def sell_all(self, symbol: str, client_id: str):
        self._cancel_stops(symbol)
        for attempt in range(5):
            try:
                pos_qty = float(self.t.get_open_position(symbol).qty)
                return self.t.submit_order(MarketOrderRequest(symbol=symbol, qty=pos_qty, side=OrderSide.SELL,
                                                              time_in_force=TimeInForce.DAY, client_order_id=client_id))
            except Exception as e:  # noqa: BLE001
                if attempt == 4:
                    raise
                log.info("Vente %s pas encore possible (%s)", symbol, e)
                time.sleep(2)

    def sell_part(self, symbol: str, qty: int, stop_price: float, client_id: str):
        """Vente partielle : on remplace le stop par un stop sur la quantité restante, puis on vend."""
        pos_qty = int(float(self.t.get_open_position(symbol).qty))
        remaining = pos_qty - qty
        self._cancel_stops(symbol)
        time.sleep(1)
        res = self.t.submit_order(MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide.SELL,
                                                     time_in_force=TimeInForce.DAY, client_order_id=client_id))
        if remaining > 0:
            self.place_stop(symbol, remaining, stop_price)
        return res

    def place_stop(self, symbol: str, qty: float, stop_price: float):
        return self.t.submit_order(StopOrderRequest(symbol=symbol, qty=qty, side=OrderSide.SELL,
                                                    stop_price=round(stop_price, 2), time_in_force=TimeInForce.GTC))

    def move_stop(self, symbol: str, new_stop: float) -> bool:
        stops = self.stop_orders(symbol)
        if not stops:
            return False
        for o in stops:
            self.t.replace_order_by_id(o.id, ReplaceOrderRequest(stop_price=round(new_stop, 2)))
        return True

    def cancel_stale_entries(self, max_age_min: int = 25) -> int:
        """Annule les ordres d'achat limités non exécutés (le prix est parti sans nous)."""
        n = 0
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=max_age_min)
        for o in self.open_orders():
            if o.side == OrderSide.BUY and o.submitted_at and o.submitted_at < cutoff \
                    and o.status in ("new", "accepted", "pending_new"):
                self.t.cancel_order_by_id(o.id)
                n += 1
        return n

    def ensure_stops(self, positions: dict, states: dict, features: dict, stop_atr: float) -> list[str]:
        """Vérifie que CHAQUE position a un stop actif chez le courtier ; sinon en pose un. Renvoie les anomalies."""
        issues = []
        for s, p in positions.items():
            stops = self.stop_orders(s)
            covered = sum(float(o.qty) for o in stops)
            if covered + 1e-9 < p["qty"]:
                st = states.get(s) or {}
                atr = (features.get(s) or {}).get("atr14") or p["price"] * 0.03
                price = st.get("stop") or round(p["price"] - stop_atr * atr, 2)
                self._cancel_stops(s)
                time.sleep(1)
                self.place_stop(s, p["qty"], min(price, p["price"] * 0.995))
                issues.append(f"{s} : stop manquant, reposé à {price:.2f}")
        return issues

    def flatten_all(self):
        self.t.close_all_positions(cancel_orders=True)
