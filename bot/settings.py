"""Chargement de la configuration : config.yaml (réglages) + variables d'environnement (secrets)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Settings:
    alpaca_key: str
    alpaca_secret: str
    gemini_key: str
    fred_key: str = ""
    finnhub_key: str = ""
    sec_user_agent: str = "TradingDeskLab contact@example.com"
    ntfy_topic: str = ""
    data_dir: str = "/data"
    dry_run: bool = True
    cfg: dict = field(default_factory=dict)

    @property
    def db_path(self) -> str:
        return str(Path(self.data_dir) / "desk.db")

    @property
    def kill_file(self) -> Path:
        return Path(self.data_dir) / "KILL"

    # Raccourcis
    @property
    def risk(self) -> dict:
        return self.cfg["risk"]

    @property
    def signals(self) -> dict:
        return self.cfg["signals"]

    @property
    def llm(self) -> dict:
        return self.cfg["llm"]

    @property
    def schedule(self) -> dict:
        return self.cfg["schedule"]


def load_settings(config_path: str | None = None) -> Settings:
    path = Path(config_path or os.getenv("CONFIG_PATH", Path(__file__).parent.parent / "config.yaml"))
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))

    def need(name: str) -> str:
        v = os.getenv(name, "")
        if not v:
            raise RuntimeError(f"Variable manquante dans .env : {name}")
        return v

    return Settings(
        alpaca_key=need("ALPACA_API_KEY"),
        alpaca_secret=need("ALPACA_SECRET_KEY"),
        gemini_key=need("GEMINI_API_KEY"),
        fred_key=os.getenv("FRED_API_KEY", ""),
        finnhub_key=os.getenv("FINNHUB_API_KEY", ""),
        sec_user_agent=os.getenv("SEC_USER_AGENT", "TradingDeskLab contact@example.com"),
        ntfy_topic=os.getenv("NTFY_TOPIC", ""),
        data_dir=os.getenv("DATA_DIR", "/data"),
        dry_run=os.getenv("DRY_RUN", "true").lower() in ("1", "true", "yes"),
        cfg=cfg,
    )
