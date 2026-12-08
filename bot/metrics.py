"""Évaluation : le bot fait-il mieux que le S&P 500 et que la stratégie quantitative seule (sans IA) ?"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .store import Store


def perf_stats(values: pd.Series) -> dict:
    v = values.dropna()
    if len(v) < 3:
        return {}
    r = v.pct_change().dropna()
    dd = (v / v.cummax() - 1).min()
    sd = r.std()
    neg = r[r < 0].std()
    return {
        "total_return": round(float(v.iloc[-1] / v.iloc[0] - 1), 4),
        "sharpe": round(float(r.mean() / sd * math.sqrt(252)), 2) if sd else None,
        "sortino": round(float(r.mean() / neg * math.sqrt(252)), 2) if neg and not np.isnan(neg) else None,
        "max_drawdown": round(float(dd), 4),
        "days": len(v),
    }


def trade_stats(store: Store) -> dict:
    rows = store.q("SELECT r_multiple, pnl, conviction FROM trades WHERE r_multiple IS NOT NULL")
    if not rows:
        return {"trades": 0}
    r = np.array([x[0] for x in rows], dtype=float)
    wins, losses = r[r > 0], r[r <= 0]
    by_conv: dict[int, list[float]] = {}
    for rm, _, c in rows:
        by_conv.setdefault(int(c or 0), []).append(rm)
    return {
        "trades": len(r),
        "hit_rate": round(float((r > 0).mean()), 3),
        "avg_win_R": round(float(wins.mean()), 2) if len(wins) else None,
        "avg_loss_R": round(float(losses.mean()), 2) if len(losses) else None,
        "expectancy_R": round(float(r.mean()), 3),
        "profit_factor": round(float(wins.sum() / -losses.sum()), 2) if len(losses) and losses.sum() < 0 else None,
        # Calibration : la conviction annoncée par l'IA prédit-elle vraiment le résultat ?
        "avg_R_by_conviction": {k: round(float(np.mean(v)), 2) for k, v in sorted(by_conv.items())},
    }


def comparison(store: Store) -> dict:
    eq = store.q("SELECT day, equity, spy FROM equity ORDER BY day")
    out: dict = {}
    if eq:
        df = pd.DataFrame(eq, columns=["day", "equity", "spy"]).set_index("day")
        out["bot"] = perf_stats(df["equity"])
        out["spy_buy_hold"] = perf_stats(df["spy"])
    for name in ("quant_only", "equal_weight"):
        rows = store.q("SELECT day, value FROM shadow WHERE name=? ORDER BY day", (name,))
        if rows:
            out[name] = perf_stats(pd.Series([r[1] for r in rows], index=[r[0] for r in rows]))
    return out


def update_shadows(store: Store, day: str, closes_today: dict[str, float], closes_prev: dict[str, float],
                   quant_top: list[str], universe: list[str]):
    """Portefeuilles fantômes (sans coût d'IA) : top 5 quantitatif rééquilibré chaque jour, et équipondéré."""
    def basket_ret(syms):
        rs = [closes_today[s] / closes_prev[s] - 1 for s in syms if s in closes_today and s in closes_prev]
        return float(np.mean(rs)) if rs else 0.0

    prev_top = store.get("shadow_quant_top", quant_top)
    for name, syms in (("quant_only", prev_top), ("equal_weight", universe)):
        last = store.q("SELECT value FROM shadow WHERE name=? AND day<? ORDER BY day DESC LIMIT 1", (name, day))
        base = last[0][0] if last else 100.0
        store.ex("INSERT OR REPLACE INTO shadow VALUES (?,?,?)", (day, name, base * (1 + basket_ret(syms))))
    store.set("shadow_quant_top", quant_top)


def signal_ic(store: Store, horizon_days: int = 5) -> dict:
    """Pouvoir prédictif de chaque signal : corrélation de rang entre le signal et le rendement futur."""
    rows = store.q("SELECT day, symbol, data FROM features ORDER BY day")
    if not rows:
        return {}
    import json
    df = pd.DataFrame([{"day": d, "symbol": s, **json.loads(x)} for d, s, x in rows])
    if "price" not in df:
        return {}
    px = df.pivot(index="day", columns="symbol", values="price").astype(float)
    fwd = px.shift(-horizon_days) / px - 1
    out = {}
    for col in ("mom_12_1_volscaled", "resid_rs_60d", "rev_5d", "rs_sector_20d", "score"):
        if col not in df:
            continue
        sig = df.pivot(index="day", columns="symbol", values=col).astype(float)
        ics = [sig.loc[d].corr(fwd.loc[d], method="spearman") for d in sig.index if d in fwd.index]
        ics = [x for x in ics if x is not None and not np.isnan(x)]
        if len(ics) >= 5:
            m, sd = float(np.mean(ics)), float(np.std(ics))
            out[col] = {"ic_mean": round(m, 3), "t_stat": round(m / sd * math.sqrt(len(ics)), 2) if sd else None,
                        "days": len(ics)}
    return out
