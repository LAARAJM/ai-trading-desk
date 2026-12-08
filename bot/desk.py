"""La salle de marché : enchaîne données -> signaux -> agents IA -> risk manager -> ordres.

Tâches (heure de New York) :
  premarket   08:45  données du jour, fondamentaux, analyste événements, stratège macro
  cycle       09:45 -> 15:15 toutes les 30 min  (actus, débat, gérant, contrôle, ordres)
  reduce-only 15:45  sorties uniquement
  reconcile   15:50  vérification courtier <-> journal, chaque position a un stop
  eod         16:15  stops suiveurs, performance, portefeuilles fantômes
  reflection  16:30  bilan et leçons
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

from . import metrics
from .agents import (Debater, EventAnalyst, MacroStrategist, NewsAnalyst, PortfolioManager, Reflection,
                     RiskReviewer)
from .data.events import build_calendar, events_on, upcoming
from .llm import LLM, BudgetExhausted
from .risk import (PlannedOrder, RiskContext, plan_discretionary_sells, plan_entries, plan_rule_exits,
                   trading_days_between, trail_stop)
from .settings import Settings
from .signals import (breadth, composite_scores, daily_features, intraday_features, market_regime,
                      passes_filters, returns_matrix)
from .store import Store, utcnow
from .universe import MACRO_TAPE, SECTOR_ETF, STOCKS, tradable_universe

log = logging.getLogger("desk")
ET = ZoneInfo("America/New_York")
FEAT_KEYS = ["score_pct", "mom_pct", "price", "ret_1d", "ret_5d", "ret_20d", "ret_60d", "resid_rs_60d",
             "rs_sector_20d", "rsi14", "atr_pct", "above_sma50", "above_sma200", "high_52w_dist", "beta_120",
             "gap_atr", "rvol", "above_vwap", "intraday_ret", "sector"]


def _r(x, n=4):
    return round(x, n) if isinstance(x, float) else x


class Desk:
    def __init__(self, s: Settings, broker=None, data=None, llm=None, fred=None, finnhub=None, sec=None,
                 store: Store | None = None, fear_greed=None):
        self.s = s
        self.store = store or Store(s.db_path)
        if broker is None:
            from .execution import Broker
            broker = Broker(s.alpaca_key, s.alpaca_secret)
        if data is None:
            from .data.alpaca_data import AlpacaData
            data = AlpacaData(s.alpaca_key, s.alpaca_secret)
        if fred is None:
            from .data.fred import Fred
            fred = Fred(s.fred_key)
        if finnhub is None:
            from .data.fundamentals import Finnhub
            finnhub = Finnhub(s.finnhub_key)
        if sec is None:
            from .data.fundamentals import SecEdgar
            sec = SecEdgar(s.sec_user_agent)
        if fear_greed is None:
            from .data.fundamentals import fear_greed as fg
            fear_greed = fg
        self.broker, self.data, self.fred, self.finnhub, self.sec, self.fear_greed = \
            broker, data, fred, finnhub, sec, fear_greed
        self.llm = llm or LLM(s.gemini_key, s.llm, self.store)
        self.macro_agent = MacroStrategist(self.llm)
        self.event_agent = EventAnalyst(self.llm)
        self.news_agent = NewsAnalyst(self.llm)
        self.debater = Debater(self.llm)
        self.pm = PortfolioManager(self.llm)
        self.reviewer = RiskReviewer(self.llm)
        self.reflector = Reflection(self.llm)
        self.bars: dict = {}
        self.feats: dict[str, dict] = {}
        self.bars_day: str | None = None

    # ================================================================ utilitaires
    def now_et(self) -> datetime:
        return datetime.now(ET)

    def today(self) -> date:
        return self.now_et().date()

    def notify(self, msg: str):
        log.info("NOTIF %s", msg)
        if self.s.ntfy_topic:
            try:
                requests.post(f"https://ntfy.sh/{self.s.ntfy_topic}", data=msg.encode(), timeout=10)
            except Exception:  # noqa: BLE001
                pass

    def halted(self) -> bool:
        return self.s.kill_file.exists() or bool(self.store.get("halted", False))

    # ================================================================ données & signaux
    def load_market(self, force: bool = False):
        day = self.today().isoformat()
        if self.bars_day == day and not force:
            return
        syms = sorted(set(tradable_universe()) | set(MACRO_TAPE) | set(SECTOR_ETF.values()))
        self.bars = self.data.daily_bars(syms)
        self.feats = {}
        for s in tradable_universe():
            f = daily_features(s, self.bars.get(s), self.bars)
            if f:
                self.feats[s] = f
        surprises = {}
        for s in self.feats:
            prof = self.store.cache_get(f"profile:{s}")
            if prof and prof.get("eps_surprises_pct"):
                surprises[s] = float(prof["eps_surprises_pct"][0])
        z = composite_scores(self.feats, self.s.signals["weights"], surprises)
        for s in self.feats:
            if s in z.index:
                self.feats[s].update({"score": round(float(z.loc[s, "score"]), 3),
                                      "score_pct": int(z.loc[s, "score_pct"]), "mom_pct": int(z.loc[s, "mom_pct"])})
        self.bars_day = day
        for s, f in self.feats.items():
            self.store.ex("INSERT OR REPLACE INTO features VALUES (?,?,?)",
                          (day, s, json.dumps({k: f.get(k) for k in ("price", "score", "mom_12_1_volscaled",
                                                                     "resid_rs_60d", "rev_5d", "rs_sector_20d")})))

    def earnings_days(self) -> dict[str, int]:
        cal = self.store.get("earnings_calendar", {}) or {}
        today = self.today()
        return {s: trading_days_between(today, v["date"]) for s, v in cal.items() if v["date"] >= today.isoformat()}

    def shortlist(self) -> tuple[list[str], dict[str, str]]:
        edays = self.earnings_days()
        eligible, rejected = [], {}
        for s, f in self.feats.items():
            why = passes_filters(f, self.s.signals, edays.get(s), self.s.risk["earnings_blackout_days"])
            if why:
                rejected[s] = why
            else:
                eligible.append(s)
        eligible.sort(key=lambda s: -(self.feats[s].get("score") or -99))
        return eligible[: self.s.signals["shortlist_size"]], rejected

    def tape(self, syms: list[str]) -> dict:
        out = {}
        for s in syms:
            f = self.feats.get(s) or daily_features(s, self.bars.get(s), self.bars)
            if f:
                out[s] = {k: _r(f.get(k)) for k in ("ret_1d", "ret_5d", "ret_20d", "ret_60d", "above_sma50",
                                                     "above_sma200", "realized_vol_20")}
        return out

    # ================================================================ synchronisation des positions
    def sync_positions(self, positions: dict) -> list[str]:
        """Aligne le suivi local sur le courtier : nouvelles positions, positions fermées (=> trade clôturé)."""
        events = []
        states = self.store.all_position_states()
        today = self.today().isoformat()
        for s, p in positions.items():
            st = states.get(s)
            if not st:
                row = self.store.q("SELECT day, stop_price, cycle_id FROM orders WHERE symbol=? AND side='BUY' "
                                   "ORDER BY ts DESC LIMIT 1", (s,))
                d = self.store.q("SELECT conviction, rationale, score FROM decisions WHERE symbol=? AND action='BUY' "
                                 "ORDER BY ts DESC LIMIT 1", (s,))
                atr = (self.feats.get(s) or {}).get("atr14") or p["avg_entry"] * 0.03
                stop = (row[0][1] if row and row[0][1] else None) or round(p["avg_entry"] - self.s.risk["stop_atr"] * atr, 2)
                self.store.upsert_position({
                    "symbol": s, "entry_day": row[0][0] if row else today, "entry_price": p["avg_entry"],
                    "qty": p["qty"], "initial_stop": stop, "stop": stop, "highest": p["avg_entry"], "partial_taken": 0,
                    "conviction": d[0][0] if d else None, "reason": d[0][1] if d else "", "score": d[0][2] if d else None})
                events.append(f"Achat exécuté : {s} x{p['qty']:g} à {p['avg_entry']:.2f} (stop {stop:.2f})")
            elif abs(st["qty"] - p["qty"]) > 1e-6:
                st["qty"] = p["qty"]
                self.store.upsert_position(st)
        for s, st in states.items():
            if s in positions:
                continue
            sell = self.store.q("SELECT kind, decision_price FROM orders WHERE symbol=? AND side='SELL' AND day>=? "
                                "ORDER BY ts DESC LIMIT 1", (s, st["entry_day"]))
            if sell:
                reason, px = sell[0][0], sell[0][1]
            else:
                reason, px = "stop", st["stop"]
            r_unit = st["entry_price"] - st["initial_stop"]
            r_mult = (px - st["entry_price"]) / r_unit if r_unit > 0 and px else None
            self.store.ex("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                          (s, st["entry_day"], today, st["entry_price"], px, st["qty"],
                           None if r_mult is None else round(r_mult, 2),
                           None if not px else round((px - st["entry_price"]) * st["qty"], 2),
                           reason, st.get("conviction"), st.get("reason"), st.get("score")))
            self.store.delete_position(s)
            events.append(f"Position clôturée : {s} ({reason}, {r_mult:+.2f} R)" if r_mult is not None
                          else f"Position clôturée : {s} ({reason})")
        return events

    # ================================================================ PRÉ-OUVERTURE
    def premarket(self):
        log.info("=== Pré-ouverture ===")
        today = self.today()
        self.load_market(force=True)
        # Macro FRED (1 fois / jour)
        fred_pack = self.store.cached(f"fred:{today}", 20 * 3600, self.fred.pack)
        rel = {}
        for rid in (10, 50, 54, 53):
            try:
                rel[rid] = self.store.cached(f"fred_rel:{rid}:{today}", 20 * 3600,
                                             lambda r=rid: self.fred.release_dates(r))
            except Exception as e:  # noqa: BLE001
                log.warning("Calendrier FRED %s : %s", rid, e)
        cal = build_calendar(rel)
        self.store.set("calendar", cal)
        # Calendrier des résultats
        try:
            ec = self.finnhub.earnings_calendar()
            if ec:
                self.store.set("earnings_calendar", ec)
        except Exception as e:  # noqa: BLE001
            log.warning("Calendrier résultats : %s", e)
        # Candidats + positions -> fondamentaux & SEC
        positions = self.broker.positions()
        cands, _ = self.shortlist()
        focus = sorted(set(cands) | set(positions))
        edays = self.earnings_days()
        per_symbol = {}
        for s in focus:
            if s not in STOCKS:
                continue
            prof = self.store.cached(f"profile:{s}", 20 * 3600, lambda x=s: self.finnhub.profile(x))
            try:
                filings = self.sec.recent_8k(s)
            except Exception as e:  # noqa: BLE001
                log.info("SEC %s : %s", s, e)
                filings = []
            per_symbol[s] = {"id": f"EVT:{s}", "days_to_earnings": edays.get(s), **prof, "sec_8k_72h": filings}
        self.store.set("sec_red_flags", [s for s, v in per_symbol.items()
                                         if any(f["red_flag"] for f in v["sec_8k_72h"])])
        as_of = utcnow()
        if per_symbol:
            try:
                ev = self.event_agent.run(as_of, per_symbol)
                self.store.set("event_view", {e.symbol: e.model_dump() for e in ev.items if e.symbol in per_symbol})
            except BudgetExhausted as e:
                log.warning("%s", e)
        # Stratège macro
        self.run_macro(fred_pack, cal, reason="pré-ouverture")
        self.store.set("premarket_day", today.isoformat())
        self.store.set("pm_last_shortlist", [])
        self.store.set("macro_reruns", 0)
        mv = self.store.get("macro_view", {})
        self.notify(f"Pré-ouverture : climat {mv.get('regime', '?')} — {mv.get('summary', '')[:200]}")

    def run_macro(self, fred_pack=None, cal=None, reason=""):
        today = self.today()
        fred_pack = fred_pack if fred_pack is not None else (self.store.cache_get(f"fred:{today}") or {})
        cal = cal if cal is not None else self.store.get("calendar", [])
        spy = self.feats.get("SPY") or {}
        det = market_regime(spy, fred_pack)
        try:
            mv = self.macro_agent.run(utcnow(), fred_pack, self.tape(MACRO_TAPE),
                                      self.tape(sorted(SECTOR_ETF.values())), breadth(self.feats), det,
                                      upcoming(cal, today, 7), self.fear_greed())
            self.store.set("macro_view", {**mv.model_dump(), "as_of": utcnow(), "reason": reason})
        except BudgetExhausted as e:
            log.warning("%s", e)

    # ================================================================ CYCLE DE TRADING
    def cycle(self, reduce_only: bool = False) -> int | None:
        now = self.now_et()
        today = now.date()
        clock = self.broker.clock()
        if not clock.is_open:
            log.info("Bourse fermée : pas de cycle")
            return None
        if self.store.get("premarket_day") != today.isoformat():
            self.premarket()
        self.load_market()
        rk = self.s.risk
        notes: list[str] = []

        acct = self.broker.account()
        positions = self.broker.positions()
        for e in self.sync_positions(positions):
            self.notify(e)
        try:
            n = self.broker.cancel_stale_entries()
            if n:
                notes.append(f"{n} ordre(s) d'achat non exécuté(s) annulé(s)")
        except Exception as e:  # noqa: BLE001
            log.warning("Annulation ordres : %s", e)
        states = self.store.all_position_states()

        hwm = max(self.store.get("hwm", acct["equity"]), acct["equity"])
        self.store.set("hwm", hwm)
        cands, filtered = self.shortlist()
        red_flags = set(self.store.get("sec_red_flags", []))
        cands = [c for c in cands if c not in red_flags]
        focus = sorted(set(cands) | set(positions))

        # Données en direct
        live = sorted(set(focus) | {"SPY", "VIXY"})
        quotes = self.data.snapshots(live)
        intra = self.data.intraday_bars(live)
        feats = {s: dict(self.feats.get(s, {})) for s in live}
        for s in live:
            df = self.bars.get(s)
            if df is not None and len(df) > 1 and s in intra:
                prev_close = float(df["close"].iloc[-2]) if str(df.index[-1])[:10] == today.isoformat() \
                    else float(df["close"].iloc[-1])
                feats[s].update(intraday_features(intra[s], prev_close, feats[s].get("atr14") or 0))
        vixy_intra = feats.get("VIXY", {}).get("intraday_ret")

        fred_pack = self.store.cache_get(f"fred:{today}") or {}
        det = market_regime(feats.get("SPY", {}), fred_pack, vixy_intra)
        prev_level = self.store.get("det_level_today")
        if prev_level is not None and det["level"] > prev_level and self.store.get("macro_reruns", 0) < 2 \
                and self.llm.tier_available("strong"):
            self.store.set("macro_reruns", self.store.get("macro_reruns", 0) + 1)
            self.run_macro(reason="rupture de climat en séance")
            notes.append("stratège macro relancé (rupture de climat)")
        self.store.set("det_level_today", det["level"])
        mv = self.store.get("macro_view", {}) or {}
        macro_cap = (mv.get("gross_exposure_cap_pct", 100) or 100) / 100

        cal = self.store.get("calendar", [])
        ev_today = events_on(cal, today)
        edays = self.earnings_days()
        last_exits = {}
        for s in focus:
            le = self.store.last_exit(s)
            if le:
                last_exits[s] = le
        ctx = RiskContext(
            day=today, now_et=now, equity=acct["equity"], last_equity=acct["last_equity"], cash=acct["cash"],
            hwm=hwm, daytrade_count=acct["daytrade_count"], positions=positions, states=states, features=feats,
            quotes=quotes, regime=det, macro_cap=macro_cap,
            tier1_event_today=any(e["tier"] == 1 for e in ev_today),
            fomc_today=any("FOMC" in e["event"] for e in ev_today),
            early_data_event_today=any(e["event"].startswith(("CPI", "Emploi")) for e in ev_today),
            earnings_days=edays, returns=returns_matrix(self.bars, sorted(set(focus) | set(positions))),
            entries_today=self.store.entries_today(today.isoformat()),
            rejects_today=self.store.rejects_today(today.isoformat()),
            turnover_30d=self.store.turnover_since((today - timedelta(days=30)).isoformat()),
            last_exits=last_exits, halted=self.halted(), reduce_only=reduce_only)

        # ---- arrêts de sécurité
        dpl = acct["equity"] / acct["last_equity"] - 1 if acct["last_equity"] else 0
        halt_all = dpl <= rk["daily_halt_all"]
        if halt_all:
            notes.append(f"perte du jour {dpl:.1%} : décisions IA suspendues jusqu'à demain")
        if ctx.rejects_today > 3:
            ctx.halted = True
            notes.append("trop d'ordres refusés aujourd'hui : achats suspendus")
        if self.store.get("llm_fail_streak", 0) >= 3:
            ctx.halted = True
            notes.append("3 cycles IA en échec : achats suspendus")
        last_bar = (feats.get("SPY") or {}).get("last_bar")
        if not last_bar or trading_days_between(last_bar, today) > 2:
            ctx.halted = True
            notes.append("données de cours périmées : achats suspendus")
        if self.store.get("reconcile_mismatch"):
            ctx.halted = True
            notes.append("anomalie de réconciliation : achats suspendus")

        cycle_id = self.store.ex("INSERT INTO cycles (ts, kind, equity, cash, regime, gross_cap) VALUES (?,?,?,?,?,?)",
                                 (utcnow(), "reduce_only" if reduce_only else "cycle", acct["equity"], acct["cash"],
                                  f"{det['label']} / IA:{mv.get('regime', '?')}",
                                  min(det["gross_cap"], macro_cap))).lastrowid

        # ---- 1) sorties automatiques (règles)
        orders: list[PlannedOrder] = plan_rule_exits(ctx, rk)
        if any(o.kind == "kill" for o in orders):
            self.store.set("halted", True)
            self.notify("ARRÊT D'URGENCE : -15 % depuis le plus haut. Tout est vendu, intervention humaine requise.")
        ruled = {o.symbol for o in orders}

        # ---- 2) actualités (seulement les nouvelles depuis le dernier cycle)
        news_view = self.store.get(f"news_view:{today}", {}) or {}
        since = datetime.fromisoformat(self.store.get("news_since") or
                                       (datetime.now(timezone.utc) - timedelta(hours=18)).isoformat())
        material_news = False
        try:
            seen = set(self.store.get("news_seen", []))
            news = [n for n in self.data.news_since(focus, since) if n["id"] not in seen]
            self.store.set("news_since", datetime.now(timezone.utc).isoformat())
            if news and not halt_all:
                moves = {s: {k: feats.get(s, {}).get(k) for k in ("gap_pct", "intraday_ret", "ret_5d")} for s in focus}
                nr = self.news_agent.run(utcnow(), focus, news[:40], moves)
                ids = {n["id"] for n in news}
                for it in nr.items:
                    if it.symbol in focus:
                        it.cited_news_ids = [i for i in it.cited_news_ids if i in ids]
                        news_view[it.symbol] = it.model_dump()
                        material_news |= it.materiality >= 2
                self.store.set(f"news_view:{today}", news_view)
                self.store.set("news_seen", list(seen | ids)[-2000:])
        except BudgetExhausted as e:
            log.warning("%s", e)
        except Exception as e:  # noqa: BLE001
            log.warning("Actualités : %s", e)

        # ---- 3) faut-il réunir le gérant ?
        triggers = []
        if self.store.get("pm_last_day") != today.isoformat():
            triggers.append("premier cycle du jour")
        if set(cands) != set(self.store.get("pm_last_shortlist", [])):
            triggers.append("candidats modifiés")
        if material_news:
            triggers.append("actualité importante")
        if det["level"] != self.store.get("pm_last_regime"):
            triggers.append("climat de marché modifié")
        for s, p in positions.items():
            st, atr = states.get(s) or {}, (feats.get(s) or {}).get("atr14")
            if st.get("stop") and atr and p["price"] - st["stop"] < 0.5 * atr:
                triggers.append(f"{s} proche de son stop")
        decisions_log: list[dict] = []
        pm_ran = False
        killed = any(o.kind == "kill" for o in orders)
        if triggers and not halt_all and not killed and (not ctx.halted or positions):
            pm_ran = True
            pm_tier = "strong" if self.llm.tier_available("strong") else "cheap"
            if pm_tier == "cheap":
                ctx.reduce_only = True
                notes.append("quota du modèle principal épuisé : mode réduction uniquement")
            event_view = self.store.get("event_view", {}) or {}
            dossier = {s: {"FEAT": {k: _r(feats.get(s, {}).get(k)) for k in FEAT_KEYS},
                           "EVT": event_view.get(s), "NEWS": news_view.get(s),
                           "days_to_earnings": edays.get(s)} for s in focus}
            bull = bear = None
            debate_set = [s for s in cands[:6]] + [s for s in positions if s not in ruled][:4]
            if debate_set and not ctx.reduce_only:
                try:
                    b1, b2 = self.debater.run(utcnow(), {s: dossier[s] for s in debate_set if s in dossier})
                    bull = {t.symbol: t.model_dump() for t in b1.items}
                    bear = {t.symbol: t.model_dump() for t in b2.items}
                except BudgetExhausted as e:
                    log.warning("%s", e)
            held = {}
            for s, p in positions.items():
                st = states.get(s) or {}
                r_unit = (st.get("entry_price") or 0) - (st.get("initial_stop") or 0)
                held[s] = {"qty": p["qty"], "entry": st.get("entry_price"), "price": p["price"],
                           "pnl_R": round((p["price"] - st["entry_price"]) / r_unit, 2) if r_unit > 0 else None,
                           "days_held": trading_days_between(st["entry_day"], today) if st.get("entry_day") else None,
                           "stop": st.get("stop"), "entry_reason": st.get("reason"),
                           "auto_exit_planned": s in ruled}
            gross = sum(p["market_value"] for p in positions.values()) / acct["equity"]
            pack = {
                "macro_view": {k: mv.get(k) for k in ("regime", "quadrant", "risk_on_score", "favored_sectors",
                                                      "avoid_sectors", "key_risks", "event_risk_today", "summary")},
                "deterministic_regime": det,
                "events_today": ev_today,
                "candidates": {s: dossier[s] for s in cands},
                "held": {s: {**held[s], **dossier.get(s, {})} for s in held},
                "bull_cases": bull, "bear_cases": bear,
                "book": {"equity": round(acct["equity"]), "cash_pct": round(acct["cash"] / acct["equity"], 3),
                         "gross_exposure": round(gross, 3), "max_gross": min(det["gross_cap"], macro_cap),
                         "new_entries_left_today": max(0, rk["max_new_entries_per_day"] - ctx.entries_today),
                         "reduce_only": ctx.reduce_only},
                "lessons_learned": self.store.active_lessons(today.isoformat()),
            }
            try:
                dec = self.pm.run(utcnow(), pack, tier=pm_tier)
                self.store.set("llm_fail_streak", 0)
                self.store.set("pm_last_view", dec.market_view)
                valid_ids = self._valid_ids(pack, news_view)
                for a in dec.actions:
                    sym = a.symbol.upper()
                    ok_refs = [r for r in a.evidence_refs if self._ref_ok(r, sym, valid_ids)]
                    decisions_log.append({"symbol": sym, "action": a.action, "conviction": a.conviction,
                                          "reason_code": a.reason_code, "rationale": a.rationale,
                                          "evidence": ok_refs, "score": feats.get(sym, {}).get("score"),
                                          "refs_ok": len(ok_refs)})
            except BudgetExhausted as e:
                log.warning("%s", e)
                self.store.set("llm_fail_streak", self.store.get("llm_fail_streak", 0) + 1)
                notes.append("gérant indisponible (quota IA) : on conserve")
            self.store.set("pm_last_day", today.isoformat())
            self.store.set("pm_last_shortlist", cands)
            self.store.set("pm_last_regime", det["level"])

        # ---- 4) risk manager
        rejections = []
        allowed = set(cands) | set(positions)
        sells = [d for d in decisions_log if d["action"] == "SELL" and d["symbol"] not in ruled]
        s_orders, s_rej = plan_discretionary_sells(ctx, rk, sells)
        orders += s_orders
        rejections += s_rej
        buys = []
        for d in decisions_log:
            if d["action"] != "BUY":
                continue
            if d["symbol"] not in allowed:
                rejections.append(_rej(d["symbol"], "BUY", "R30", "action inventée par l'IA (hors univers)"))
            elif d["refs_ok"] < 2:
                rejections.append(_rej(d["symbol"], "BUY", "R30", "justification non vérifiable (preuves insuffisantes)"))
            else:
                buys.append(d)
        if ctx.reduce_only and buys:
            rejections += [_rej(b["symbol"], "BUY", "R04", "mode réduction uniquement") for b in buys]
            buys = []
        if buys:
            pre, pre_rej = plan_entries(ctx, rk, buys, set(cands))
            if pre:
                review = {}
                try:
                    proposals = [{"symbol": o.symbol, "rationale": next(b["rationale"] for b in buys
                                                                         if b["symbol"] == o.symbol),
                                  "FEAT": {k: _r(feats.get(o.symbol, {}).get(k)) for k in FEAT_KEYS},
                                  "NEWS": news_view.get(o.symbol), "days_to_earnings": edays.get(o.symbol),
                                  "macro": mv.get("summary")} for o in pre]
                    rv = self.reviewer.run(utcnow(), proposals)
                    review = {r.symbol: r.model_dump() for r in rv.items}
                except BudgetExhausted as e:
                    log.warning("%s", e)
                    review = None
                if review is None:
                    rejections += [_rej(o.symbol, "BUY", "R31", "contrôleur indisponible : aucun achat (sécurité)")
                                   for o in pre]
                else:
                    keep = []
                    for b in buys:
                        r = review.get(b["symbol"], {})
                        if r.get("factual_error") or r.get("severity", 0) >= 0.7:
                            rejections.append(_rej(b["symbol"], "BUY", "R31", "veto du contrôleur : "
                                                   + "; ".join(r.get("reasons", []))[:200]))
                        else:
                            keep.append(b)
                    ctx2 = ctx
                    e_orders, e_rej = plan_entries(ctx2, rk, keep, set(cands), review)
                    orders += e_orders
                    rejections += e_rej
            else:
                rejections += pre_rej

        # ---- 5) exécution
        for o in orders:
            self._execute(cycle_id, o, today, states)

        # ---- 6) journal
        rej_by = {(r.symbol, r.action): r for r in rejections}
        sent = {(o.symbol, o.side) for o in orders}
        for d in decisions_log:
            key = (d["symbol"], d["action"])
            if key in sent:
                outcome, rule = ("ordre simulé" if self.s.dry_run else "ordre envoyé"), ""
            elif key in rej_by:
                outcome, rule = "refusé : " + rej_by[key].why, rej_by[key].rule
            else:
                outcome, rule = "conserver", ""
            self.store.ex("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                          (cycle_id, utcnow(), d["symbol"], d["action"], d["conviction"], d["reason_code"],
                           d["rationale"], json.dumps(d["evidence"]), outcome, rule, d.get("score")))
        snapshot = {"triggers": triggers, "pm_ran": pm_ran, "candidates": cands, "notes": notes,
                    "filtered_out": dict(list(filtered.items())[:30]), "det_regime": det,
                    "pm_view": self.store.get("pm_last_view") if pm_ran else None,
                    "budget": self.llm.budget_report()}
        self.store.ex("UPDATE cycles SET notes=?, snapshot=? WHERE id=?",
                      ("; ".join(notes), json.dumps(snapshot, ensure_ascii=False, default=str), cycle_id))
        for n in notes:
            log.info("Note : %s", n)
        return cycle_id

    def _execute(self, cycle_id: int, o: PlannedOrder, today: date, states: dict):
        cid = f"{today:%Y%m%d}-{cycle_id}-{o.symbol}-{o.kind}"[:48]
        status, bid = "dry_run", ""
        log.info("%s %s x%s (%s) %s", o.side, o.symbol, o.qty, o.kind, o.reason)
        if not self.s.dry_run:
            try:
                if o.side == "BUY":
                    res = self.broker.buy_with_stop(o.symbol, o.qty, o.limit, o.stop, cid)
                elif o.kind in ("partial", "earnings_trim"):
                    st = states.get(o.symbol) or {}
                    res = self.broker.sell_part(o.symbol, o.qty, st.get("stop") or o.decision_price * 0.95, cid)
                    st["partial_taken"] = (st.get("partial_taken") or 0) | (1 if o.kind == "partial" else 2)
                    self.store.upsert_position(st)
                elif o.kind == "kill":
                    res = self.broker.sell_all(o.symbol, cid)
                else:
                    res = self.broker.sell_all(o.symbol, cid)
                status, bid = str(getattr(res, "status", "ok")), str(getattr(res, "id", ""))
                self.notify(f"{'Achat' if o.side == 'BUY' else 'Vente'} {o.symbol} x{o.qty} ({o.kind}) — {o.reason[:150]}")
            except Exception as e:  # noqa: BLE001
                status = f"erreur : {e}"[:300]
                log.error("Ordre %s %s refusé : %s", o.side, o.symbol, e)
        self.store.ex("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (cycle_id, utcnow(), today.isoformat(), o.symbol, o.side, o.qty, o.kind, o.limit, o.stop,
                       o.decision_price, cid, bid, status))

    @staticmethod
    def _valid_ids(pack: dict, news_view: dict) -> set[str]:
        ids = set()
        for nv in news_view.values():
            ids |= set(nv.get("cited_news_ids", []))
        return ids

    @staticmethod
    def _ref_ok(ref: str, sym: str, news_ids: set[str]) -> bool:
        ref = ref.strip()
        if ref in news_ids:
            return True
        return ref.startswith((f"FEAT:{sym}", f"EVT:{sym}", "FRED:", "TAPE:", "MACRO", "BEAR", "BULL",
                               f"NEWS:{sym}", "deterministic_regime", "macro_view"))

    # ================================================================ RÉCONCILIATION
    def reconcile(self):
        positions = self.broker.positions()
        for e in self.sync_positions(positions):
            self.notify(e)
        issues = self.broker.ensure_stops(positions, self.store.all_position_states(), self.feats,
                                          self.s.risk["stop_atr"]) if not self.s.dry_run else []
        mismatch = set(positions) ^ set(self.store.all_position_states())
        self.store.set("reconcile_mismatch", bool(mismatch))
        if issues or mismatch:
            self.notify("Réconciliation : " + "; ".join(issues + [f"écart sur {', '.join(mismatch)}"] if mismatch
                                                         else issues))

    # ================================================================ FIN DE JOURNÉE
    def eod(self):
        today = self.today()
        positions = self.broker.positions()
        self.sync_positions(positions)
        held = sorted(positions)
        syms = sorted(set(held) | {"SPY"} | set(tradable_universe()))
        bars = self.data.daily_bars(syms, years=0.1)
        # Stops suiveurs (une fois par jour, jamais en séance sur du bruit)
        for s in held:
            st = self.store.position_state(s)
            df = bars.get(s)
            if not st or df is None or df.empty:
                continue
            atr = (self.feats.get(s) or {}).get("atr14") or float((df["high"] - df["low"]).tail(14).mean())
            new_stop, highest = trail_stop(st, self.s.risk, float(df["high"].iloc[-1]), atr)
            st["highest"] = highest
            if new_stop > (st["stop"] or 0) + 0.01:
                moved = self.s.dry_run or self.broker.move_stop(s, new_stop)
                if moved:
                    self.notify(f"Stop de {s} remonté : {st['stop']:.2f} -> {new_stop:.2f}")
                    st["stop"] = new_stop
            self.store.upsert_position(st)
        # Performance et portefeuilles fantômes
        acct = self.broker.account()
        spy_close = float(bars["SPY"]["close"].iloc[-1]) if "SPY" in bars else None
        self.store.ex("INSERT OR REPLACE INTO equity VALUES (?,?,?)", (today.isoformat(), acct["equity"], spy_close))
        closes = {s: float(df["close"].iloc[-1]) for s, df in bars.items() if len(df) >= 2}
        prev = {s: float(df["close"].iloc[-2]) for s, df in bars.items() if len(df) >= 2}
        top = sorted((s for s in self.feats if self.feats[s].get("score") is not None and s in STOCKS),
                     key=lambda s: -self.feats[s]["score"])[:5]
        metrics.update_shadows(self.store, today.isoformat(), closes, prev, top, sorted(STOCKS))
        hwm = max(self.store.get("hwm", acct["equity"]), acct["equity"])
        self.store.set("hwm", hwm)
        cmp_ = metrics.comparison(self.store)
        bot, spy = cmp_.get("bot", {}), cmp_.get("spy_buy_hold", {})
        self.notify(f"Clôture : capital {acct['equity']:.0f} $ | bot {bot.get('total_return', 0):+.2%} "
                    f"vs S&P 500 {spy.get('total_return', 0):+.2%} | {len(held)} positions")

    def reflection(self):
        today = self.today()
        since = (today - timedelta(days=30)).isoformat()
        rows = self.store.q("SELECT rowid, symbol, entry_day, exit_day, r_multiple, exit_reason, conviction, reason "
                            "FROM trades WHERE exit_day>=?", (since,))
        if len(rows) < 3 or not self.llm.tier_available("deep"):
            return
        trades = [{"trade_id": f"T{r[0]}", "symbol": r[1], "entry": r[2], "exit": r[3], "R": r[4],
                   "exit_reason": r[5], "conviction": r[6], "entry_rationale": (r[7] or "")[:200]} for r in rows]
        try:
            rep = self.reflector.run(utcnow(), trades, metrics.trade_stats(self.store))
        except BudgetExhausted as e:
            log.warning("%s", e)
            return
        ids = {t["trade_id"] for t in trades}
        for lesson in rep.lessons:
            ev = [i for i in lesson.evidence_trade_ids if i in ids]
            if len(ev) >= 3:  # une leçon sans au moins 3 trades réels derrière est ignorée
                self.store.ex("INSERT INTO lessons (created, text, condition, evidence, confidence, expires) "
                              "VALUES (?,?,?,?,?,?)", (today.isoformat(), lesson.text, lesson.condition,
                                                       json.dumps(ev), min(1.0, len(ev) / 10),
                                                       (today + timedelta(days=28)).isoformat()))
        self.notify("Bilan du jour : " + rep.daily_summary[:300])


def _rej(sym, action, rule, why):
    from .risk import Rejection
    return Rejection(sym, action, rule, why)
