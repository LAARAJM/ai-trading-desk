"""Risk manager : règles fixes du directeur des risques. Aucune IA ne peut les contourner.

Chaque refus porte un identifiant de règle (R01...) enregistré dans le journal, pour savoir
quelles règles bloquent le plus souvent et si elles ont eu raison.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time

import numpy as np
import pandas as pd

from .universe import CLUSTERS, INDEX_ETF_LOOKTHROUGH, is_etf, sector_weights

CONVICTION_MULT = {3: 0.75, 4: 1.0, 5: 1.25}


@dataclass
class PlannedOrder:
    symbol: str
    side: str                 # BUY / SELL
    qty: int
    kind: str                 # entry, exit, partial, time_stop, earnings_trim, kill
    reason: str = ""
    limit: float | None = None
    stop: float | None = None
    decision_price: float | None = None
    conviction: int | None = None
    score: float | None = None


@dataclass
class Rejection:
    symbol: str
    action: str
    rule: str
    why: str


@dataclass
class RiskContext:
    day: date
    now_et: datetime
    equity: float
    last_equity: float
    cash: float
    hwm: float
    daytrade_count: int
    positions: dict[str, dict]           # courtier : qty, market_value, price, avg_entry
    states: dict[str, dict]              # suivi local : entry_day, entry_price, initial_stop, stop, ...
    features: dict[str, dict]
    quotes: dict[str, dict]
    regime: dict                         # règles fixes : level, gross_cap, m_regime
    macro_cap: float = 1.0               # plafond d'exposition proposé par le stratège (ne peut que réduire)
    tier1_event_today: bool = False
    fomc_today: bool = False
    early_data_event_today: bool = False  # CPI / NFP publiés à 8h30 ET
    earnings_days: dict[str, int] = field(default_factory=dict)
    returns: pd.DataFrame | None = None
    entries_today: int = 0
    rejects_today: int = 0
    turnover_30d: float = 0.0
    last_exits: dict[str, tuple[str, str]] = field(default_factory=dict)
    halted: bool = False
    reduce_only: bool = False


def trading_days_between(a: date | str, b: date | str) -> int:
    return int(np.busday_count(str(a)[:10], str(b)[:10]))


# ------------------------------------------------------------------ multiplicateurs globaux
def drawdown(ctx: RiskContext) -> float:
    return ctx.equity / ctx.hwm - 1 if ctx.hwm else 0.0


def m_drawdown(ctx: RiskContext, ladder: list) -> float:
    dd, m = drawdown(ctx), 1.0
    for threshold, mult in ladder:
        if dd <= threshold:
            m = mult
    return m


def daily_pl(ctx: RiskContext) -> float:
    return ctx.equity / ctx.last_equity - 1 if ctx.last_equity else 0.0


def gross_cap(ctx: RiskContext) -> float:
    return min(ctx.regime["gross_cap"], ctx.macro_cap)


# ------------------------------------------------------------------ expositions du portefeuille
def _book(ctx: RiskContext) -> dict[str, float]:
    return {s: p["market_value"] for s, p in ctx.positions.items()}


def sector_exposure(book: dict[str, float], equity: float) -> dict[str, float]:
    out: dict[str, float] = {}
    for s, mv in book.items():
        for sec, w in sector_weights(s).items():
            out[sec] = out.get(sec, 0) + w * mv / equity
    return out


def cluster_exposure(book: dict[str, float], equity: float, name: str) -> float:
    mem = CLUSTERS[name]["members"]
    return sum(mem.get(s, 0) * mv for s, mv in book.items()) / equity


def open_risk(ctx: RiskContext) -> float:
    tot = 0.0
    for s, p in ctx.positions.items():
        st = ctx.states.get(s)
        if st and st.get("stop"):
            tot += max(0.0, p["price"] - st["stop"]) * p["qty"]
    return tot / ctx.equity


def beta_exposure(book: dict[str, float], equity: float, feats: dict) -> float:
    return sum((feats.get(s, {}).get("beta_120") or 1.0) * mv for s, mv in book.items()) / equity


def portfolio_vol(book: dict[str, float], equity: float, rets: pd.DataFrame | None) -> float | None:
    if rets is None or rets.empty:
        return None
    syms = [s for s in book if s in rets.columns]
    if not syms:
        return 0.0
    r = rets[syms].dropna()
    if len(r) < 20:
        return None
    cov = r.cov().values
    cov = 0.7 * cov + 0.3 * np.diag(np.diag(cov))  # rétrécissement vers la diagonale (estimation plus stable)
    w = np.array([book[s] / equity for s in syms])
    return float(math.sqrt(max(w @ cov @ w, 0) * 252))


def correlated_holdings(sym: str, book: dict[str, float], rets: pd.DataFrame | None, thr: float) -> list[str]:
    if rets is None or sym not in rets.columns:
        return []
    out = []
    for h in book:
        if h != sym and h in rets.columns:
            pair = rets[[sym, h]].dropna()
            if len(pair) >= 30 and pair.corr().iloc[0, 1] > thr:
                out.append(h)
    return out


# ------------------------------------------------------------------ entrées
def entry_window_ok(ctx: RiskContext) -> str | None:
    t = ctx.now_et.time()
    if ctx.reduce_only:
        return "cycle de fin de journée : réduction uniquement"
    if t < time(9, 45):
        return "15 premières minutes de bourse"
    if t >= time(15, 30):
        return "fin de séance"
    if ctx.early_data_event_today and t < time(10, 0):
        return "jour de CPI/emploi : pas d'entrée avant 10h ET"
    if ctx.fomc_today and time(13, 30) <= t < time(15, 0):
        return "annonce de la Fed en cours"
    return None


def plan_entries(ctx: RiskContext, rk: dict, buys: list[dict], candidates: set[str],
                 review: dict[str, dict] | None = None) -> tuple[list[PlannedOrder], list[Rejection]]:
    """buys : [{symbol, conviction, rationale, score}] proposés par le gérant."""
    review = review or {}
    orders: list[PlannedOrder] = []
    rej: list[Rejection] = []
    book = _book(ctx)
    cash = ctx.cash - 0.05 * ctx.equity
    n_pos = len(ctx.positions)
    entries = ctx.entries_today
    mdd = m_drawdown(ctx, rk["drawdown_ladder"])
    m_event = 0.5 if ctx.tier1_event_today else 1.0
    open_r = open_risk(ctx)
    month_turnover_cap = rk["max_monthly_turnover"] * ctx.equity

    for b in sorted(buys, key=lambda x: (-x["conviction"], -(x.get("score") or 0))):
        s, conv = b["symbol"], int(b["conviction"])

        def no(rule: str, why: str):
            rej.append(Rejection(s, "BUY", rule, why))

        if ctx.halted:
            no("R01", "bot en arrêt de sécurité"); continue
        if daily_pl(ctx) <= rk["daily_halt_buys"]:
            no("R02", f"perte du jour {daily_pl(ctx):.1%} : plus d'achat aujourd'hui"); continue
        if mdd <= 0:
            no("R03", f"baisse de {drawdown(ctx):.1%} depuis le plus haut : achats suspendus"); continue
        w = entry_window_ok(ctx)
        if w:
            no("R04", w); continue
        if entries >= rk["max_new_entries_per_day"]:
            no("R05", "déjà le maximum d'achats aujourd'hui"); continue
        if ctx.equity < 25_000 and ctx.daytrade_count >= 2:
            no("R06", "règle des day traders (compte < 25 000 $)"); continue
        if s not in candidates or s in ctx.positions:
            no("R07", "hors liste des candidats ou déjà détenue"); continue
        if conv < rk["min_conviction_buy"]:
            no("R08", f"conviction {conv}/5 trop faible"); continue
        le = ctx.last_exits.get(s)
        if le:
            wait = rk["cooldown_days_after_stop"] if le[1] == "stop" else rk["cooldown_days"]
            if trading_days_between(le[0], ctx.day) < wait:
                no("R09", f"revendue récemment ({le[0]}) : délai de {wait} j"); continue
        dte = ctx.earnings_days.get(s)
        if dte is not None and 0 <= dte <= rk["earnings_blackout_days"]:
            no("R10", f"résultats dans {dte} j de bourse"); continue
        if ctx.regime["level"] == 2 and s not in INDEX_ETF_LOOKTHROUGH:
            no("R13", "marché défensif : seuls SPY/QQQ autorisés"); continue
        if n_pos >= rk["max_positions"]:
            no("R14", "nombre maximum de positions atteint"); continue

        f, q = ctx.features.get(s, {}), ctx.quotes.get(s, {})
        atr = f.get("atr14")
        ask, bid, last = q.get("ask"), q.get("bid"), q.get("last")
        ref = last or f.get("price")
        if not atr or not ref:
            no("R12", "données de prix manquantes"); continue
        if ask and bid and ask > bid:
            spread_bps = (ask - bid) / ((ask + bid) / 2) * 1e4
            if spread_bps > rk["max_spread_bps"]:
                no("R12", f"écart achat/vente trop large ({spread_bps:.0f} pb)"); continue
        if f.get("price") and abs(ref / f["price"] - 1) > rk["max_price_drift"]:
            no("R12", "prix trop éloigné de l'analyse"); continue
        if (f.get("gap_atr") or 0) > 1.5:
            no("R12", "ouverture en fort gap : on ne court pas après le prix"); continue

        entry = round((ask or ref) * 1.0005, 2)  # ordre limite « agressif » : ask + 5 pb
        stop = round(entry - rk["stop_atr"] * atr, 2)
        per_share = entry - stop
        rv = review.get(s, {})
        m_rev = 0.5 if 0.4 <= rv.get("severity", 0) < 0.7 else 1.0
        risk_usd = ctx.equity * rk["risk_per_trade"] * ctx.regime["m_regime"] * mdd * m_event \
            * CONVICTION_MULT.get(min(conv, 5), 1.0) * m_rev
        qty = math.floor(risk_usd / per_share)

        # Plafonds : on réduit la taille jusqu'à respecter toutes les limites.
        cap_pos = rk["max_etf_position_pct"] if is_etf(s) else rk["max_position_pct"]
        qty = min(qty, math.floor(cap_pos * ctx.equity / entry), math.floor(max(cash, 0) / entry))

        def breaches(n: int) -> str | None:
            nb = dict(book)
            nb[s] = nb.get(s, 0) + n * entry
            gross = sum(nb.values()) / ctx.equity
            if gross > gross_cap(ctx) + 1e-9:
                return f"exposition totale > {gross_cap(ctx):.0%} (climat {ctx.regime['label']})"
            for sec, v in sector_exposure(nb, ctx.equity).items():
                if v > rk["max_sector_pct"] + 1e-9:
                    return f"secteur {sec} > {rk['max_sector_pct']:.0%}"
            for cname, c in CLUSTERS.items():
                if cluster_exposure(nb, ctx.equity, cname) > c["cap"] + 1e-9:
                    return f"groupe {cname} > {c['cap']:.0%}"
            corr = correlated_holdings(s, book, ctx.returns, rk["pair_corr_threshold"])
            if corr and (nb[s] + sum(nb[h] for h in corr)) / ctx.equity > rk["pair_cluster_cap"] + 1e-9:
                return f"trop corrélée à {', '.join(corr)}"
            if open_r + n * per_share / ctx.equity > rk["max_open_risk_pct"] + 1e-9:
                return "risque total ouvert > 4 %"
            if beta_exposure(nb, ctx.equity, ctx.features) > gross_cap(ctx) + 1e-9:
                return "exposition au marché (bêta) trop forte"
            pv = portfolio_vol(nb, ctx.equity, ctx.returns)
            if pv is not None and pv > rk["max_portfolio_vol"] + 1e-9:
                return f"volatilité du portefeuille {pv:.0%} > {rk['max_portfolio_vol']:.0%}"
            return None

        reason = breaches(qty) if qty >= 1 else "taille < 1 action"
        while qty >= 1 and reason:
            qty = int(qty * 0.8) if qty > 5 else qty - 1
            reason = breaches(qty) if qty >= 1 else reason
        if qty < 1:
            no("R15", reason or "taille < 1 action"); continue
        if ctx.turnover_30d + qty * entry > month_turnover_cap:
            no("R16", "rotation mensuelle du portefeuille trop élevée"); continue

        orders.append(PlannedOrder(s, "BUY", qty, "entry", b.get("rationale", ""), limit=entry, stop=stop,
                                   decision_price=ref, conviction=conv, score=b.get("score")))
        book[s] = qty * entry
        cash -= qty * entry
        open_r += qty * per_share / ctx.equity
        n_pos += 1
        entries += 1
        ctx.turnover_30d += qty * entry
    return orders, rej


# ------------------------------------------------------------------ sorties
def plan_discretionary_sells(ctx: RiskContext, rk: dict, sells: list[dict]) -> tuple[list[PlannedOrder], list[Rejection]]:
    orders, rej = [], []
    for d in sells:
        s, conv = d["symbol"], int(d["conviction"])
        p, st = ctx.positions.get(s), ctx.states.get(s) or {}
        if not p:
            rej.append(Rejection(s, "SELL", "R20", "pas de position (vente à découvert interdite)")); continue
        if conv < rk["min_conviction_sell"]:
            rej.append(Rejection(s, "SELL", "R21", f"conviction {conv}/5 insuffisante pour vendre")); continue
        if st.get("entry_day") == ctx.day.isoformat():
            rej.append(Rejection(s, "SELL", "R22", "achetée aujourd'hui : détention minimale 1 jour")); continue
        orders.append(PlannedOrder(s, "SELL", int(p["qty"]), "exit", d.get("rationale", ""),
                                   decision_price=p["price"], conviction=conv))
    return orders, rej


def plan_rule_exits(ctx: RiskContext, rk: dict) -> list[PlannedOrder]:
    """Sorties automatiques : arrêt d'urgence, stop temporel, avant résultats, prise de bénéfice partielle."""
    out: list[PlannedOrder] = []
    if drawdown(ctx) <= rk["kill_drawdown"]:
        return [PlannedOrder(s, "SELL", int(p["qty"]), "kill", "arrêt d'urgence : -15 % depuis le plus haut",
                             decision_price=p["price"]) for s, p in ctx.positions.items()]
    for s, p in ctx.positions.items():
        st = ctx.states.get(s)
        if not st or not st.get("initial_stop") or st.get("entry_day") == ctx.day.isoformat():
            continue
        r_unit = st["entry_price"] - st["initial_stop"]
        if r_unit <= 0:
            continue
        pnl_r = (p["price"] - st["entry_price"]) / r_unit
        held = trading_days_between(st["entry_day"], ctx.day)
        qty = int(p["qty"])
        flags = st.get("partial_taken") or 0
        dte = ctx.earnings_days.get(s)
        if held >= rk["time_stop_days"] and pnl_r < 0.5:
            out.append(PlannedOrder(s, "SELL", qty, "time_stop",
                                    f"{held} jours sans progrès ({pnl_r:+.1f} R)", decision_price=p["price"]))
        elif dte is not None and 0 <= dte <= 1 and pnl_r < 1 and not flags & 2 and qty >= 2:
            out.append(PlannedOrder(s, "SELL", qty // 2, "earnings_trim",
                                    f"résultats dans {dte} j : on réduit de moitié", decision_price=p["price"]))
        elif pnl_r >= rk["partial_take_at_r"] and not flags & 1 and qty >= 3:
            out.append(PlannedOrder(s, "SELL", qty // 3, "partial",
                                    f"+{pnl_r:.1f} R : on encaisse un tiers", decision_price=p["price"]))
    return out


def trail_stop(st: dict, rk: dict, high_today: float, atr: float) -> tuple[float, float]:
    """Stop suiveur du soir : seuil de rentabilité à +1 R, puis « chandelier » (plus haut - 3 ATR).
    Renvoie (nouveau stop, nouveau plus haut). Le stop ne descend jamais."""
    highest = max(st.get("highest") or st["entry_price"], high_today)
    r_unit = st["entry_price"] - st["initial_stop"]
    new = st["stop"]
    if highest >= st["entry_price"] + rk["breakeven_at_r"] * r_unit:
        new = max(new, st["entry_price"])
        new = max(new, highest - rk["chandelier_atr"] * atr)
    return round(new, 2), highest
