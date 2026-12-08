# AI Trading Desk — a multi-agent trading floor on a homelab

A Python system in which a team of LLM agents analyses the US equity market and trades on its own, on an **Alpaca paper (demo) account**. A deterministic risk manager oversees every decision. It runs 24/7 in Docker on an old laptop that I turned into an Ubuntu home server.

> **Status:** under forward evaluation on a paper account. No performance claims. The bot benchmarks itself against the S&P 500 and against a no-AI version of itself. Paper-only mode is enforced in code (`paper=True`).

🇫🇷 French documentation: [README.fr.md](README.fr.md)

## Why

I wanted to answer one question honestly: **does an LLM add anything on top of a well-known quantitative strategy?**

Research and recent benchmarks suggest that most LLM trading agents do not beat buy-and-hold over long periods. So this project is built as a **measurement system**:

- the quant engine produces the ideas;
- the LLM agents can only filter, challenge and explain them;
- a shadow "quant-only" portfolio runs in parallel to isolate the AI's contribution.

## Architecture

```mermaid
flowchart TB
    subgraph Data["Data (free APIs, cached in SQLite)"]
        A1[Alpaca: 2y daily + 15-min bars, quotes, Benzinga news]
        A2[FRED: 27 macro series<br/>rates, curve, credit spreads, inflation, jobs]
        A3[Finnhub: earnings calendar, surprises,<br/>analyst trends, insider buys]
        A4[SEC EDGAR: 8-K filings]
        A5[Fed calendar: FOMC, CPI, NFP]
    end
    Data --> Q[Quant engine, no AI<br/>12-1 momentum, residual relative strength,<br/>reversal, volatility, breadth, regime]
    Q -->|top 8 candidates + holdings| M[Macro strategist]
    Q --> E[Fundamental / event analyst]
    Q --> N[News analyst]
    M & E & N --> D[Bull vs Bear debate]
    D --> PM[Portfolio manager<br/>BUY / SELL / HOLD + conviction 1-5]
    PM --> R[Deterministic risk manager]
    R --> V[Devil's-advocate reviewer<br/>can veto, never add]
    V --> X[Alpaca paper orders<br/>limit entry + attached stop-loss]
    X --> J[(SQLite journal)] --> W[Read-only dashboard]
    J --> F[Nightly reflection<br/>lessons backed by ≥3 real trades]
```

| Agent | Model tier | When it runs |
|---|---|---|
| Macro strategist (growth × inflation quadrant + liquidity overlay) | strong | pre-market, plus re-runs on a regime break |
| Fundamental / event analyst | cheap | once a day |
| News analyst (new items only, de-duplicated) | cheap | each cycle, only if there is news |
| Bull and bear debaters | cheap | when the PM meets |
| Portfolio manager | strong | only on triggers (new candidates, material news, regime change, stop nearby) |
| Risk reviewer (veto only) | cheap | before any buy |
| Reflection | deep | after the close |

All of this runs within the **Gemini API free tier**. A per-model daily budget never uses more than 70% of the quota, with model fallbacks and a "reduce-only" degraded mode.

## Risk management (deterministic, the AI cannot override it)

- **Risk-based sizing.** 0.5% of equity is risked per trade, with the stop at 2.5 × ATR. The size is then scaled by market regime, drawdown, event risk and conviction.
- **Portfolio limits.** 10% per name, 25% per sector (with ETF look-through), cluster caps (semis 15%, mega-cap tech 40%), a correlation cap, 4% maximum open risk and a 12% maximum ex-ante portfolio volatility.
- **Regime caps.** Gross exposure is capped at 95%, 60% or 30%, based on SPY vs its 200-day average, VIX level and term structure, and credit spreads.
- **Drawdown ladder.** Size is cut at -5% and -8% from the equity high, new entries stop at -10%, and a kill switch at -15% flattens everything and waits for human review.
- **Event filters.** No entries within 3 days before earnings, positions are trimmed into the print, and FOMC/CPI/NFP time windows are blocked.
- **Exits.** A stop is always live at the broker. The stop moves to breakeven at +1R, then trails a chandelier stop (high minus 3 × ATR). One third is taken at +2R, with a time stop after 10 days.
- **Anti-churn and safety.** Max 3 entries per day, cooldowns after a sale, PDT guard, open/close windows, and broker vs journal reconciliation. Further kill switches cover stale data, LLM failures and order rejects, plus a manual `KILL` file.

## Security (DevSecOps)

- **Paper-only.** `TradingClient(..., paper=True)` is hard-coded.
- **Hardened containers.** Each container runs as a non-root user (UID 1000) with a read-only root filesystem, `cap_drop: ALL` and `no-new-privileges`. The dashboard binds to `127.0.0.1` only and is reached through an SSH tunnel or `tailscale serve`.
- **Secrets.** They live only in `.env` (`chmod 600`), which is git-ignored. Nothing is ever logged or sent to the LLM.
- **LLM output is untrusted.**
  - Every response must match a strict JSON schema validated with Pydantic, with one automatic repair attempt before falling back to HOLD.
  - Tickers are whitelisted, and every BUY must cite at least 2 pieces of evidence that exist in the input.
  - The LLM never sets prices, quantities or stops.
- **Prompt-injection defence.** News headlines are sanitised (links, HTML and instruction-like phrases are removed) and passed to the model as untrusted data.
- **CI.** Unit tests and a Bandit SAST scan run on every push.
- **Homelab audit.** Work done on the host while deploying this project:
  - found that Docker-published ports bypass UFW;
  - checked IPv6 exposure (CGNAT protects IPv4 only);
  - fixed a DNS conflict caused by Tailscale MagicDNS;
  - removed a plaintext password from a dashboard config.

## Run it

```bash
cp .env.example .env && chmod 600 .env   # Alpaca paper, Gemini, FRED, Finnhub keys (all free)
mkdir -p data
docker compose build
docker compose run --rm bot python -m bot.main --premarket   # dry run, works while the market is closed
docker compose up -d                                          # scheduler (New York time)
docker compose run --rm bot python -m bot.main --report
```

`DRY_RUN=true` runs the whole pipeline without sending orders.

## Evaluation

- **Benchmarks.** Daily equity is compared with SPY buy-and-hold, a pure-quant top-5 portfolio and an equal-weight universe.
- **Trade statistics.** Hit rate, expectancy in R, profit factor, Sharpe/Sortino and max drawdown.
- **Calibration.** Does the LLM's stated conviction actually predict the R-multiple?
- **Signal IC.** Spearman rank correlation of each signal with 5-day forward returns.

LLM decisions cannot be backtested honestly, because models have seen past prices and news. Evaluation is therefore forward-only.

## Tests

```bash
pip install -r requirements.txt pytest && python -m pytest tests
```

The suite covers a full simulated trading day with a fake broker and a fake LLM, every risk rule, LLM JSON repair, budget handling, news sanitising, trailing stops and metrics.

## Stack

Python 3.12 · pandas · alpaca-py · google-genai · Pydantic · APScheduler · FastAPI · SQLite · Docker Compose · Ubuntu Server · Tailscale

## Disclaimer

This is an educational project on a paper account, not investment advice.

---

Built by [Mohamed Laaraj](https://mohamedlaaraj.com), computer engineering student at CESI Strasbourg, focusing on infrastructure security and DevSecOps · [LinkedIn](https://www.linkedin.com/in/mohamed-laaraj)
