"""Tableau de bord web en lecture seule (aucune action possible depuis la page, aucun secret affiché)."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from . import metrics
from .store import Store

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
DB = str(Path(os.getenv("DATA_DIR", "/data")) / "desk.db")


def _line_chart(series: dict[str, list[tuple[str, float]]], w=760, h=240) -> str:
    pts = [v for s in series.values() for _, v in s]
    if not pts:
        return "<p>Pas encore de données (la courbe apparaît après la 1re clôture).</p>"
    colors = ["#2563eb", "#9ca3af", "#16a34a", "#d97706"]
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px">']
    days = sorted({d for s in series.values() for d, _ in s})
    for i, (name, s) in enumerate(series.items()):
        if len(s) < 1:
            continue
        base = s[0][1]
        norm = [(d, v / base * 100) for d, v in s]
        series[name] = norm
    allv = [v for s in series.values() for _, v in s]
    lo, hi = min(allv), max(allv)
    span = (hi - lo) or 1
    for i, (name, s) in enumerate(series.items()):
        xy = " ".join(f"{20 + (w - 40) * days.index(d) / max(len(days) - 1, 1):.1f},"
                      f"{h - 30 - (h - 50) * (v - lo) / span:.1f}" for d, v in s)
        out.append(f'<polyline fill="none" stroke="{colors[i % 4]}" stroke-width="2" points="{xy}"/>')
        out.append(f'<text x="{20 + 150 * i}" y="{h - 8}" fill="{colors[i % 4]}" font-size="12">{name}</text>')
    out.append("</svg>")
    return "".join(out)


@app.get("/", response_class=HTMLResponse)
def home():
    st = Store(DB)
    e = st.q("SELECT day, equity, spy FROM equity ORDER BY day")
    series = {"Bot": [(d, v) for d, v, _ in e], "S&P 500": [(d, s) for d, _, s in e if s]}
    for name, label in (("quant_only", "Quant seul (sans IA)"), ("equal_weight", "Équipondéré")):
        series[label] = st.q("SELECT day, value FROM shadow WHERE name=? ORDER BY day", (name,))
    mv = st.get("macro_view", {}) or {}
    cyc = st.q("SELECT ts, kind, equity, regime, notes, snapshot FROM cycles ORDER BY id DESC LIMIT 1")
    pos = st.q("SELECT symbol, entry_day, entry_price, qty, stop, conviction, reason FROM positions_state")
    dec = st.q("SELECT ts, symbol, action, conviction, reason_code, outcome, rationale FROM decisions "
               "WHERE action!='HOLD' ORDER BY ts DESC LIMIT 25")
    calls = st.q("SELECT model, COUNT(*) FROM llm_calls WHERE day_pt=(SELECT MAX(day_pt) FROM llm_calls) "
                 "GROUP BY model")
    esc = html.escape
    halted = st.get("halted", False) or (Path(DB).parent / "KILL").exists()
    snap = json.loads(cyc[0][5]) if cyc and cyc[0][5] else {}
    rows_pos = "".join(f"<tr><td>{esc(p[0])}</td><td>{p[1]}</td><td>{p[2]:.2f}</td><td>{p[3]:g}</td>"
                       f"<td>{p[4]}</td><td>{p[5]}</td><td>{esc((p[6] or '')[:140])}</td></tr>" for p in pos)
    rows_dec = "".join(f"<tr><td>{d[0][5:16]}</td><td>{d[2]}</td><td>{esc(d[1])}</td><td>{d[3]}</td><td>{d[4]}</td>"
                       f"<td>{esc(d[5] or '')}</td><td>{esc((d[6] or '')[:180])}</td></tr>" for d in dec)
    page = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="120">
<title>Trading Desk IA</title><style>
body{{font-family:system-ui,sans-serif;margin:16px;color:#111;max-width:1100px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid #eee;padding:4px;text-align:left}}
.k{{display:inline-block;margin:4px 12px 4px 0;padding:8px 12px;border:1px solid #e5e7eb;border-radius:8px}}
.bad{{color:#b91c1c;font-weight:700}}</style></head><body>
<h2>Trading Desk IA <small>(compte démo)</small></h2>
{'<p class="bad">ARRÊT DE SÉCURITÉ ACTIF</p>' if halted else ''}
<div class="k">Dernier cycle : {cyc[0][0][:16] if cyc else '-'} UTC</div>
<div class="k">Capital : {f"{cyc[0][2]:,.0f}" if cyc else '-'} $</div>
<div class="k">Climat : {esc(cyc[0][3] if cyc else '-')}</div>
<div class="k">Appels IA aujourd'hui : {', '.join(f'{m}: {n}' for m, n in calls) or '0'}</div>
<h3>Performance (base 100)</h3>{_line_chart(series)}
<pre>{esc(json.dumps(metrics.comparison(st), ensure_ascii=False, indent=1))}</pre>
<p>Trades : {esc(json.dumps(metrics.trade_stats(st), ensure_ascii=False))}</p>
<h3>Vue du stratège macro</h3><p><b>{esc(str(mv.get('regime')))}</b> ({esc(str(mv.get('quadrant')))}) —
{esc(mv.get('summary') or '')}</p><p>Risques : {esc(', '.join(mv.get('key_risks') or []))}</p>
<h3>Dernier cycle</h3><p>Déclencheurs : {esc(', '.join(snap.get('triggers', [])))} | Notes : {esc((cyc[0][4] or '') if cyc else '')}</p>
<p>Candidats : {esc(', '.join(snap.get('candidates', [])))}</p>
<h3>Positions</h3><table><tr><th>Action</th><th>Entrée le</th><th>Prix</th><th>Qté</th><th>Stop</th><th>Conv.</th><th>Raison</th></tr>{rows_pos}</table>
<h3>Décisions récentes</h3><table><tr><th>Heure UTC</th><th>Ordre</th><th>Action</th><th>Conv.</th><th>Motif</th><th>Résultat</th><th>Raisonnement</th></tr>{rows_dec}</table>
</body></html>"""
    return page
