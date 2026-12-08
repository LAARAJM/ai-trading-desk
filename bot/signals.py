"""Moteur de signaux quantitatifs (aucune IA ici : que des calculs vérifiables).

Signaux retenus par le comité (documentés dans la recherche académique) :
- momentum 12-1 mois, ajusté de la volatilité (Jegadeesh-Titman ; Barroso & Santa-Clara)
- force relative résiduelle vs le S&P 500 et vs le secteur (Blitz et al.)
- retour à la moyenne court terme, uniquement dans une tendance haussière (timing d'entrée)
- surprises de résultats (dérive post-publication)
- volume relatif intrajournalier et position vs le VWAP
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .universe import SECTOR_ETF, sector_of


# ---------------------------------------------------------------- indicateurs de base
def wilder_atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> float:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    return 100.0 if dn == 0 else float(100 - 100 / (1 + up / dn))


def _ret(close: pd.Series, n: int, skip: int = 0) -> float | None:
    if len(close) <= n:
        return None
    return float(close.iloc[-1 - skip] / close.iloc[-1 - n] - 1)


def beta_and_resid(r: pd.Series, rm: pd.Series, window: int) -> tuple[float | None, float | None]:
    """Bêta vs le marché et rendement résiduel cumulé (la partie propre à l'action)."""
    j = pd.concat([r, rm], axis=1, join="inner").dropna().tail(window)
    if len(j) < window * 0.8:
        return None, None
    x, y = j.iloc[:, 1], j.iloc[:, 0]
    var = x.var()
    if var == 0:
        return None, None
    b = float(np.cov(y, x)[0, 1] / var)
    return b, float((y - b * x).sum())


# ---------------------------------------------------------------- caractéristiques par action
def daily_features(sym: str, df: pd.DataFrame, bars: dict[str, pd.DataFrame]) -> dict | None:
    if df is None or len(df) < 70:
        return None
    c = df["close"]
    rets = np.log(c).diff()
    atr = wilder_atr(df)
    f: dict = {"price": round(float(c.iloc[-1]), 2), "sector": sector_of(sym)}
    for n in (1, 5, 20, 60):
        v = _ret(c, n)
        f[f"ret_{n}d"] = None if v is None else round(v, 4)
    f["mom_12_1"] = _ret(c, 252, skip=21)
    vol252 = float(rets.tail(252).std() * math.sqrt(252)) if len(rets) > 60 else None
    f["vol_252"] = vol252
    f["mom_12_1_volscaled"] = (f["mom_12_1"] / vol252) if f["mom_12_1"] is not None and vol252 else None
    f["realized_vol_20"] = round(float(rets.tail(20).std() * math.sqrt(252)), 4)
    f["sma50"] = float(c.tail(50).mean())
    f["sma200"] = float(c.tail(200).mean()) if len(c) >= 200 else None
    f["above_sma50"] = bool(c.iloc[-1] > f["sma50"])
    f["above_sma200"] = None if f["sma200"] is None else bool(c.iloc[-1] > f["sma200"])
    f["rsi14"] = round(rsi(c), 1)
    f["atr14"] = round(float(atr.iloc[-1]), 3)
    f["atr_pct"] = round(f["atr14"] / float(c.iloc[-1]), 4)
    f["adv20_usd"] = float((df["close"] * df["volume"]).tail(20).mean())
    f["high_52w_dist"] = round(float(c.iloc[-1] / df["high"].tail(252).max() - 1), 4)
    f["rev_5d"] = -f["ret_5d"] if f["ret_5d"] is not None else None

    spy = bars.get("SPY")
    if spy is not None and sym != "SPY":
        rm = np.log(spy["close"]).diff()
        b120, _ = beta_and_resid(rets, rm, 120)
        _, res60 = beta_and_resid(rets, rm, 60)
        _, res20 = beta_and_resid(rets, rm, 20)
        f["beta_120"] = None if b120 is None else round(b120, 2)
        f["resid_rs_60d"] = None if res60 is None else round(res60, 4)
        f["resid_rs_20d"] = None if res20 is None else round(res20, 4)
    else:
        f["beta_120"] = 1.0
        f["resid_rs_60d"] = f["resid_rs_20d"] = 0.0
    etf = SECTOR_ETF.get(f["sector"])
    if etf and etf != sym and etf in bars and f["ret_20d"] is not None:
        se = _ret(bars[etf]["close"], 20)
        f["rs_sector_20d"] = None if se is None else round(f["ret_20d"] - se, 4)
    else:
        f["rs_sector_20d"] = 0.0
    f["last_bar"] = str(df.index[-1])[:10]
    return f


def intraday_features(df15: pd.DataFrame, prev_close: float, atr: float) -> dict:
    """Écart d'ouverture, position vs VWAP, volume relatif à la même heure (barres 15 min)."""
    if df15 is None or df15.empty:
        return {}
    idx = df15.index.tz_convert("America/New_York")
    df = df15.copy()
    df.index = idx
    df = df.between_time("09:30", "15:59")
    days = sorted(set(df.index.date))
    if not days:
        return {}
    today = df[df.index.date == days[-1]]
    if today.empty:
        return {}
    o = float(today["open"].iloc[0])
    vwap = float((today["close"] * today["volume"]).sum() / max(today["volume"].sum(), 1))
    last = float(today["close"].iloc[-1])
    n_bars = len(today)
    hist = [df[df.index.date == d]["volume"].head(n_bars).sum() for d in days[-21:-1]]
    avg = float(np.mean(hist)) if hist else 0.0
    out = {
        "gap_pct": round(o / prev_close - 1, 4) if prev_close else None,
        "gap_atr": round((o - prev_close) / atr, 2) if atr else None,
        "above_vwap": last > vwap,
        "vs_vwap_pct": round(last / vwap - 1, 4),
        "rvol": round(float(today["volume"].sum()) / avg, 2) if avg else None,
        "ret_first_30m": round(float(today["close"].iloc[min(1, n_bars - 1)]) / o - 1, 4),
        "intraday_ret": round(last / o - 1, 4),
        "last_bar": str(today.index[-1]),
    }
    return out


# ---------------------------------------------------------------- score composite
def _z(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    sd = s.std()
    if not sd or np.isnan(sd):
        return s * 0
    return ((s - s.mean()) / sd).clip(-3, 3).fillna(0)


def composite_scores(feats: dict[str, dict], weights: dict[str, float],
                     surprises: dict[str, float] | None = None) -> pd.DataFrame:
    df = pd.DataFrame(feats).T
    if df.empty:
        return df
    surprises = surprises or {}
    cols = {}
    cols["mom_12_1_volscaled"] = _z(df["mom_12_1_volscaled"])
    cols["resid_rs_60d"] = _z(df["resid_rs_60d"])
    uptrend = df["above_sma200"].fillna(False).astype(bool)
    cols["reversal_5d_uptrend"] = _z(df["rev_5d"].where(uptrend, 0.0))
    cols["earnings_surprise"] = _z(pd.Series({s: surprises.get(s, 0.0) for s in df.index}))
    if "rvol" in df.columns:
        sign = df.get("above_vwap", pd.Series(False, index=df.index)).map(lambda v: 1.0 if v is True else -1.0)
        cols["intraday_rvol_vwap"] = _z(df["rvol"].astype(float).clip(0, 4).fillna(1.0) * sign)
    else:
        cols["intraday_rvol_vwap"] = pd.Series(0.0, index=df.index)
    cols["rs_sector_20d"] = _z(df["rs_sector_20d"])
    z = pd.DataFrame(cols)
    z["score"] = sum(z[k] * w for k, w in weights.items() if k in z)
    z["score_pct"] = (z["score"].rank(pct=True) * 100).round()
    z["mom_pct"] = (df["mom_12_1_volscaled"].astype(float).rank(pct=True) * 100).round()
    return z


def passes_filters(f: dict, cfg: dict, days_to_earnings: int | None, blackout: int) -> str | None:
    """Renvoie la raison du rejet, ou None si l'action est éligible à l'achat."""
    if f["price"] < cfg["min_price"]:
        return "prix trop bas"
    if f["adv20_usd"] < cfg["min_adv_usd"]:
        return "pas assez liquide"
    if f.get("above_sma200") is False:
        return "sous sa moyenne 200 jours (tendance baissière)"
    if f["atr_pct"] > cfg["max_atr_pct"]:
        return "trop volatile"
    if days_to_earnings is not None and 0 <= days_to_earnings <= blackout:
        return f"résultats dans {days_to_earnings} j"
    return None


# ---------------------------------------------------------------- climat de marché
def breadth(feats: dict[str, dict]) -> dict:
    vals = [f for f in feats.values() if f.get("sma200")]
    n = len(vals) or 1
    return {
        "pct_above_sma50": round(100 * sum(f["above_sma50"] for f in vals) / n),
        "pct_above_sma200": round(100 * sum(bool(f["above_sma200"]) for f in vals) / n),
        "pct_positive_20d": round(100 * sum((f["ret_20d"] or 0) > 0 for f in vals) / n),
    }


def market_regime(spy: dict, macro: dict, vixy_intraday: float | None = None) -> dict:
    """Règles fixes (directeur des risques) : 0 = favorable, 1 = mitigé, 2 = défensif."""
    vix = (macro.get("VIXCLS") or {}).get("level")
    vix3m = (macro.get("VXVCLS") or {}).get("level")
    hy_chg = (macro.get("BAMLH0A0HYM2") or {}).get("chg_1m")
    above200 = bool(spy.get("above_sma200"))
    reasons = []
    v = vix if vix is not None else 20.0
    if not above200 and v > 25 or v > 30:
        level = 2
    elif above200 and v < 20:
        level = 0
    else:
        level = 1
    reasons.append(f"SPY {'au-dessus' if above200 else 'sous'} sa moyenne 200j, VIX {v:.1f}")
    if vix and vix3m and vix > vix3m:
        level = min(2, level + 1)
        reasons.append("courbe du VIX inversée (stress)")
    if hy_chg is not None and hy_chg > 0.75:
        level = min(2, level + 1)
        reasons.append(f"spread crédit +{hy_chg:.2f} pt sur 1 mois")
    if vixy_intraday is not None and vixy_intraday > 0.10:
        level = min(2, level + 1)
        reasons.append("volatilité en forte hausse aujourd'hui")
    gross = {0: 0.95, 1: 0.60, 2: 0.30}[level]
    mult = {0: 1.0, 1: 0.6, 2: 0.3}[level]
    return {"level": level, "label": ["favorable", "mitigé", "défensif"][level],
            "gross_cap": gross, "m_regime": mult, "reasons": reasons}


def returns_matrix(bars: dict[str, pd.DataFrame], symbols: list[str], n: int = 60) -> pd.DataFrame:
    cols = {s: np.log(bars[s]["close"]).diff() for s in symbols if s in bars}
    return pd.DataFrame(cols).dropna(how="all").tail(n)
