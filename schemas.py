from __future__ import annotations
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class Confidence(str, Enum):
    high = "High"; medium = "Medium"; low = "Low"


class Outlook(str, Enum):
    favourable = "Favourable"; competitive = "Competitive"; hard = "Hard to fill"


class JobPosting(BaseModel):
    id: str
    title: str
    company: str = ""
    location: str = ""
    created: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_period: str = "yearly"
    currency: str = ""
    description: str = ""
    url: str = ""


class SearchPlan(BaseModel):
    title_variants: List[str]
    location: str
    country: str = ""
    days: int = 30
    target_postings: int = 50
    rationale: str = ""


class ClarityDecision(BaseModel):
    is_clear: bool
    questions: List[str] = Field(default_factory=list)


class Insight(BaseModel):
    finding: str
    confidence: Confidence
    postings_behind: int


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str
    top_skills: List[str]


class BriefNarrative(BaseModel):
    summary: str
    recommendations: Recommendations
    hiring_outlook: Outlook
    outlook_reason: str


class MarketBrief(BaseModel):
    summary: str
    insights: List[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    outlook_reason: str
    run_notes: str = ""