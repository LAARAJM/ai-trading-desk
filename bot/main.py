"""Point d'entrée : planificateur (heure de New York) + commandes manuelles.

    python -m bot.main               # tourne en continu, selon le planning
    python -m bot.main --premarket   # lance la préparation du jour maintenant (même bourse fermée) : bon test
    python -m bot.main --cycle       # un cycle de trading maintenant (bourse ouverte uniquement)
    python -m bot.main --eod         # fin de journée maintenant
    python -m bot.main --report      # résumé : capital, positions, comparaison vs S&P 500, signaux
    python -m bot.main --resume      # relance après un arrêt d'urgence (après vérification humaine)
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta

from .desk import ET, Desk
from .settings import load_settings

log = logging.getLogger("main")


def guarded(desk: Desk, name: str, fn):
    def run():
        now = datetime.now(ET)
        try:
            day = desk.broker.trading_day(now.date())
            if not day:
                log.info("%s : pas de bourse aujourd'hui", name)
                return
            close = day["close"]
            close_t = close.time() if hasattr(close, "time") else close
            if name == "cycle":
                if now.time() < datetime.strptime(desk.s.schedule["first_cycle"], "%H:%M").time():
                    return
                close_dt = datetime.combine(now.date(), close_t)
                if now.replace(tzinfo=None) >= close_dt:
                    return
                reduce_only = now.replace(tzinfo=None) >= close_dt - timedelta(minutes=20)
                desk.cycle(reduce_only=reduce_only)
            else:
                fn()
        except Exception:  # noqa: BLE001
            log.exception("Erreur pendant %s", name)
            desk.notify(f"Erreur pendant {name} (voir les logs)")
    return run


def serve(desk: Desk):
    from apscheduler.schedulers.blocking import BlockingScheduler
    sch = BlockingScheduler(timezone=ET)
    sc = desk.s.schedule

    def hm(key):
        h, m = sc[key].split(":")
        return {"hour": int(h), "minute": int(m)}

    opts = {"day_of_week": "mon-fri", "max_instances": 1, "coalesce": True, "misfire_grace_time": 300}
    sch.add_job(guarded(desk, "premarket", desk.premarket), "cron", **hm("premarket"), **opts)
    sch.add_job(guarded(desk, "cycle", None), "cron", hour="9-15", minute="15,45", **opts)
    sch.add_job(guarded(desk, "reconcile", desk.reconcile), "cron", **hm("reconcile"), **opts)
    sch.add_job(guarded(desk, "eod", desk.eod), "cron", **hm("eod"), **opts)
    sch.add_job(guarded(desk, "reflection", desk.reflection), "cron", **hm("reflection"), **opts)
    log.info("Salle de marché démarrée (compte DÉMO, %s)", "simulation sans ordres" if desk.s.dry_run else "ordres actifs")
    desk.notify("Bot de trading démarré")
    sch.start()


def report(desk: Desk):
    from . import metrics
    a = desk.broker.account()
    print(f"Capital {a['equity']:.2f} $ | jour {a['equity'] / a['last_equity'] - 1:+.2%} | liquidités {a['cash']:.2f} $"
          f" | arrêt de sécurité : {'OUI' if desk.halted() else 'non'}")
    print("\nPositions :")
    for s, p in desk.broker.positions().items():
        st = desk.store.position_state(s) or {}
        print(f"  {s:6} x{p['qty']:<5g} entrée {p['avg_entry']:.2f} actuel {p['price']:.2f} "
              f"({p['unrealized_plpc']:+.2%}) stop {st.get('stop')}")
    mv = desk.store.get("macro_view", {}) or {}
    print(f"\nStratège macro : {mv.get('regime')} — {mv.get('summary')}")
    print("\nComparaison :", json.dumps(metrics.comparison(desk.store), indent=1, ensure_ascii=False))
    print("Trades :", json.dumps(metrics.trade_stats(desk.store), ensure_ascii=False))
    print("Pouvoir prédictif des signaux :", json.dumps(metrics.signal_ic(desk.store), ensure_ascii=False))
    print("Quotas IA aujourd'hui :", json.dumps(desk.llm.budget_report()))
    print("\nDernières décisions :")
    for r in desk.store.q("SELECT ts, symbol, action, conviction, outcome, rationale FROM decisions "
                          "WHERE action!='HOLD' ORDER BY ts DESC LIMIT 10"):
        print(f"  {r[0][:16]} {r[2]:4} {r[1]:6} conv {r[3]} -> {r[4]}\n      {r[5]}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser()
    for flag in ("premarket", "cycle", "eod", "reflection", "reconcile", "report", "resume"):
        p.add_argument(f"--{flag}", action="store_true")
    args = p.parse_args()
    desk = Desk(load_settings())
    if args.resume:
        desk.store.set("halted", False)
        desk.store.set("reconcile_mismatch", False)
        desk.store.set("llm_fail_streak", 0)
        print("Arrêt de sécurité levé. (Supprime aussi le fichier KILL s'il existe.)")
    elif args.premarket:
        desk.premarket()
    elif args.cycle:
        desk.cycle()
    elif args.eod:
        desk.eod()
    elif args.reflection:
        desk.reflection()
    elif args.reconcile:
        desk.reconcile()
    elif args.report:
        report(desk)
    else:
        serve(desk)


if __name__ == "__main__":
    main()
