"""Formats de réponse imposés aux agents IA (validés strictement : sinon, la réponse est rejetée)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class MacroView(BaseModel):
    regime: Literal["risk_on", "neutral", "risk_off"]
    quadrant: Literal["goldilocks", "reflation", "stagflation", "slowdown", "unclear"]
    risk_on_score: int = Field(ge=-2, le=2)
    gross_exposure_cap_pct: int = Field(ge=0, le=100)
    favored_sectors: list[str] = Field(max_length=4)
    avoid_sectors: list[str] = Field(max_length=4)
    key_risks: list[str] = Field(max_length=4)
    event_risk_today: str
    summary: str
    evidence: list[str] = Field(max_length=8, description="identifiants de données utilisés, ex. 'FRED:T10Y2Y'")


class EventView(BaseModel):
    symbol: str
    quality: int = Field(ge=-2, le=2)
    catalyst: str
    event_block: bool
    rationale: str
    evidence: list[str] = Field(max_length=6)


class EventReport(BaseModel):
    items: list[EventView]


class NewsView(BaseModel):
    symbol: str
    sentiment: int = Field(ge=-2, le=2)
    materiality: int = Field(ge=0, le=3)
    already_priced: bool
    summary: str
    cited_news_ids: list[str] = Field(max_length=5)


class NewsReport(BaseModel):
    items: list[NewsView]


class Point(BaseModel):
    point: str
    source_ref: str


class Thesis(BaseModel):
    symbol: str
    thesis: str
    points: list[Point] = Field(max_length=3)
    invalidation: str


class DebateReport(BaseModel):
    items: list[Thesis]


ReasonCode = Literal[
    "MOMENTUM_CONFIRMED", "QUALITY_CATALYST", "NEWS_POSITIVE", "PULLBACK_IN_UPTREND",
    "NEWS_NEGATIVE", "THESIS_BROKEN", "MACRO_CONFLICT", "EVENT_RISK", "BETTER_OPPORTUNITY",
    "NO_EDGE", "OTHER",
]


class Action(BaseModel):
    symbol: str
    action: Literal["BUY", "SELL", "HOLD"]
    conviction: int = Field(ge=1, le=5, description="1 = faible, 3 = correcte, 5 = exceptionnelle (rare)")
    reason_code: ReasonCode
    rationale: str
    evidence_refs: list[str] = Field(max_length=6)


class PMDecision(BaseModel):
    market_view: str
    actions: list[Action]


class Review(BaseModel):
    symbol: str
    severity: float = Field(ge=0, le=1)
    factual_error: bool
    reasons: list[str] = Field(max_length=3)


class ReviewReport(BaseModel):
    items: list[Review]


class Lesson(BaseModel):
    text: str
    condition: str
    evidence_trade_ids: list[str]


class ReflectionReport(BaseModel):
    daily_summary: str
    lessons: list[Lesson] = Field(max_length=3)
