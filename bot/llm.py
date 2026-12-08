"""Client Gemini : sortie JSON validée, budget d'appels par modèle, modèles de secours, réparation."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ValidationError

from .store import Store, utcnow

log = logging.getLogger(__name__)
PT = ZoneInfo("America/Los_Angeles")  # Google remet les quotas à zéro à minuit, heure du Pacifique


class BudgetExhausted(Exception):
    pass


class LLM:
    def __init__(self, api_key: str, llm_cfg: dict, store: Store, client=None):
        if client is None:
            from google import genai
            client = genai.Client(api_key=api_key)
        self.client = client
        self.cfg = llm_cfg
        self.store = store
        self._last_call: dict[str, float] = {}

    # ---------------- budget ----------------
    def _day(self) -> str:
        return datetime.now(PT).date().isoformat()

    def used_today(self, model: str) -> int:
        return self.store.q("SELECT COUNT(*) FROM llm_calls WHERE day_pt=? AND model=? AND status!='cache'",
                            (self._day(), model))[0][0]

    def remaining(self, model: str) -> int:
        q = self.cfg["quotas"].get(model, {"rpd": 20})
        return int(q["rpd"] * self.cfg["budget_fraction"]) - self.used_today(model)

    def tier_available(self, tier: str) -> bool:
        return any(self.remaining(m) > 0 for m in self.cfg[tier])

    def _pace(self, model: str):
        rpm = self.cfg["quotas"].get(model, {"rpm": 5})["rpm"]
        wait = 60 / rpm + 1 - (time.time() - self._last_call.get(model, 0))
        if wait > 0:
            time.sleep(wait)
        self._last_call[model] = time.time()

    # ---------------- appel ----------------
    def ask(self, tier: str, agent: str, system: str, prompt: str, schema: type[BaseModel],
            temperature: float = 0.2) -> BaseModel:
        """Essaie les modèles du niveau demandé dans l'ordre. Lève BudgetExhausted si plus rien n'est dispo."""
        h = hashlib.sha256(f"{agent}|{system}|{prompt}".encode()).hexdigest()[:16]
        cached = self.store.q("SELECT response FROM llm_calls WHERE prompt_hash=? AND status='ok' AND day_pt=? "
                              "ORDER BY ts DESC LIMIT 1", (h, self._day()))
        if cached:
            try:
                return schema.model_validate_json(cached[0][0])
            except ValidationError:
                pass

        last_err: Exception | None = None
        for model in self.cfg[tier]:
            if self.remaining(model) <= 0:
                continue
            for attempt in range(3):
                self._pace(model)
                t0 = time.time()
                text = ""
                try:
                    text, tin, tout = self._generate(model, system, prompt, schema, temperature)
                    obj = self._parse(text, schema)
                    self._log(model, agent, h, tin, tout, time.time() - t0, "ok", obj.model_dump_json())
                    return obj
                except (ValidationError, ValueError) as e:
                    self._log(model, agent, h, 0, 0, time.time() - t0, "invalid", str(e)[:500])
                    repaired = self._repair(text, schema, str(e))
                    if repaired:
                        return repaired
                    last_err = e
                    break
                except Exception as e:  # noqa: BLE001  (quota, réseau...)
                    msg = str(e)
                    self._log(model, agent, h, 0, 0, time.time() - t0, "error", msg[:500])
                    last_err = e
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                        if "per day" in msg.lower() or "PerDay" in msg:
                            break  # quota du jour épuisé : modèle suivant
                        time.sleep(min(60, 15 * (attempt + 1)))
                    else:
                        time.sleep(5 * (attempt + 1))
        raise BudgetExhausted(f"{agent} : aucun modèle {tier} disponible ({last_err})")

    def _generate(self, model, system, prompt, schema, temperature):
        from google.genai import types
        resp = self.client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system, temperature=temperature,
                response_mime_type="application/json",
                response_json_schema=schema.model_json_schema(),
            ),
        )
        um = getattr(resp, "usage_metadata", None)
        return (resp.text or "", getattr(um, "prompt_token_count", 0) or 0,
                getattr(um, "candidates_token_count", 0) or 0)

    @staticmethod
    def _parse(text: str, schema: type[BaseModel]) -> BaseModel:
        text = text.strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        return schema.model_validate_json(text)

    def _repair(self, bad: str, schema: type[BaseModel], err: str) -> BaseModel | None:
        """Une seule tentative de correction par un modèle économique."""
        for model in self.cfg["cheap"]:
            if self.remaining(model) <= 0:
                continue
            try:
                self._pace(model)
                text, tin, tout = self._generate(
                    model, "You fix malformed JSON so that it matches the schema exactly. Change nothing else.",
                    f"Validation error:\n{err[:800]}\n\nJSON to fix:\n{bad[:6000]}", schema, 0.0)
                obj = self._parse(text, schema)
                self._log(model, "repair", "", tin, tout, 0, "ok", obj.model_dump_json())
                return obj
            except Exception as e:  # noqa: BLE001
                self._log(model, "repair", "", 0, 0, 0, "invalid", str(e)[:300])
                return None
        return None

    def _log(self, model, agent, h, tin, tout, lat, status, response):
        self.store.ex("INSERT INTO llm_calls VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (utcnow(), self._day(), model, agent, h, tin, tout, round(lat, 2), status, response))

    def budget_report(self) -> dict:
        models = {m for t in ("strong", "cheap", "deep") for m in self.cfg[t]}
        return {m: {"used": self.used_today(m),
                    "cap": int(self.cfg["quotas"].get(m, {"rpd": 20})["rpd"] * self.cfg["budget_fraction"])}
                for m in sorted(models)}


def compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)
