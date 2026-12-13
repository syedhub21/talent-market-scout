from __future__ import annotations
import operator
from typing import Annotated, Any, Dict, List
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class ScoutState(TypedDict, total=False):
    request: Dict[str, Any]          # role, location, seniority, remote, currency, details
    is_clear: bool                   # routing decision 1 input
    clarified: bool                  # True once paused+resumed -> never pause again
    questions: List[str]             # clarifying questions shown at the pause
    answers: Dict[str, Any]          # user's resume payload merged into request
    plan: Dict[str, Any]             # SearchPlan as dict (titles/location/country/days/target)
    postings: Annotated[List[dict], operator.add]   # deduped posting dicts (append-only)
    retries: int                     # broaden attempts used (max 2)
    batch_results: Annotated[List[dict], operator.add]  # per-batch partial stats (Send)
    stats: Dict[str, Any]            # merged deterministic market stats
    brief: Dict[str, Any]            # final MarketBrief dumped
    assumptions: Annotated[List[str], operator.add]  # honest notes for run_notes
    messages: Annotated[list, add_messages]          # LLM/tool trace