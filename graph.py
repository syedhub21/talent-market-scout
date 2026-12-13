from __future__ import annotations
import json
import os
import re
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command, Send
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from state import ScoutState
from schemas import SearchPlan, ClarityDecision, BriefNarrative, MarketBrief, Insight, Recommendations
from llm import get_llm, get_fallback_llm
from tools import adzuna_search, dedupe, CCY
from analysis import partial_stats, merge_stats, confidence

llm = get_llm()
llm_tools = llm.bind_tools([adzuna_search])
llm_fb = get_fallback_llm()          # None unless GEMINI_FALLBACK_MODEL is set

# ------------------------------------------------- LLM structured-output ladder
# Good-to-have: "Retries or a fallback model when the LLM returns malformed
# output". Every with_structured_output call goes through this ladder:
#   1. primary model, up to LLM_STRUCTURED_ATTEMPTS tries (malformed output raises)
#   2. fallback model, if GEMINI_FALLBACK_MODEL is configured
#   3. deterministic fallback, so a run NEVER dies because of a malformed LLM answer
LLM_ATTEMPTS = max(1, int(os.getenv("LLM_STRUCTURED_ATTEMPTS", "2")))


def _structured(schema, prompt: str, fallback):
    last_exc = None
    for _ in range(LLM_ATTEMPTS):
        try:
            return llm.with_structured_output(schema).invoke(prompt)
        except Exception as e:
            last_exc = e
    if llm_fb is not None:
        try:
            return llm_fb.with_structured_output(schema).invoke(prompt)
        except Exception:
            pass
    return fallback()

# ------------------------------------------------- long-term memory (Store)
# Stretch goal: a LangGraph Store that remembers user preferences such as
# currency across runs. The store is injected into nodes that declare a
# `store: BaseStore` parameter; entries live under the ("preferences", user_id)
# namespace. main.py / app.py pass a FileStore so memory survives restarts.
PREF_KEYS = ("currency", "seniority", "remote")


def _user_id(config: RunnableConfig | None) -> str:
    return ((config or {}).get("configurable") or {}).get("user_id") or "default"


def _load_prefs(store: BaseStore, user_id: str) -> dict:
    prefs = {}
    for key in PREF_KEYS:
        item = store.get(("preferences", user_id), key)
        if item is not None and item.value:
            prefs[key] = item.value.get("value", item.value)
    return prefs


def _remember(store: BaseStore, user_id: str, **kv) -> None:
    for k, v in kv.items():
        if v:
            store.put(("preferences", user_id), k, {"value": v})

COUNTRY_HINTS = [("bangalore", "in"), ("bengaluru", "in"), ("india", "in"), ("delhi", "in"),
                 ("mumbai", "in"), ("hyderabad", "in"), ("pune", "in"), ("chennai", "in"),
                 ("texas", "us"), ("austin", "us"), ("usa", "us"), ("united states", "us"),
                 ("new york", "us"), ("california", "us"), ("seattle", "us"),
                 ("london", "gb"), ("united kingdom", "gb"), ("uk", "gb")]

GENERIC_ROLES = {"engineer", "developer", "manager", "analyst", "consultant",
                 "scientist", "designer", "intern", "technician"}
BROAD_LOCATIONS = {"texas", "california", "india", "usa", "us", "uk", "europe",
                   "maharashtra", "karnataka", "canada", "australia"}


def _infer_country(location: str) -> str:
    loc = (location or "").lower()
    for kw, cc in COUNTRY_HINTS:
        if kw in loc:
            return cc
    return os.getenv("ADZUNA_COUNTRY", "in")


def intake(s: ScoutState, config: RunnableConfig, store: BaseStore) -> dict:
    orig = dict(s.get("request", {}))
    uid = _user_id(config)
    prefs = _load_prefs(store, uid)         # long-term memory across runs
    r = dict(orig)
    used = []
    for k in PREF_KEYS:                     # fill gaps with remembered preferences
        if not r.get(k) and prefs.get(k):
            r[k] = prefs[k]
            used.append(f"{k}={prefs[k]}")
    r.setdefault("details", "")
    # remember what THIS run pinned down explicitly (e.g. --currency USD)
    explicit = {k: orig[k] for k in PREF_KEYS if orig.get(k)}
    if explicit:
        _remember(store, uid, **explicit)
    notes = []
    if used:
        notes.append("Long-term memory: applied preferences remembered for this user - "
                     + ", ".join(used) + ".")
    return {"request": r, "retries": 0, "postings": [], "assumptions": notes}


def clarify_check(s: ScoutState) -> dict:
    r = s["request"]
    role = (r.get("role") or "").strip().lower()
    loc = (r.get("location") or "").strip().lower()
    if role in GENERIC_ROLES or loc in BROAD_LOCATIONS:
        prompt = (f"Request: role={r.get('role')!r}, location={r.get('location')!r}. "
                  "It is ambiguous. Write 1-3 targeted clarifying questions "
                  "(specialisation and/or exact city). Return is_clear=false.")
        d = _structured(ClarityDecision, prompt,
                        lambda: ClarityDecision(is_clear=False, questions=[]))
        qs = d.questions or ["Which specialisation?", "Which city or area?"]
        return {"is_clear": False, "questions": qs}
    if role and loc:
        return {"is_clear": True, "questions": []}
    prompt = (f"Request: role={r.get('role')!r}, location={r.get('location')!r}, details={r.get('details')!r}. "
              "Decide if specific enough to search a jobs API. Examples: 'Data Analyst, Bangalore' -> clear. "
              "'Engineer, Texas' -> ambiguous. 'Software Engineer, Austin' -> clear. 'Manager, India' -> ambiguous. "
              "Only mark ambiguous if the role lacks a specialisation or the location is broader than a city. "
              "Do NOT ask about seniority, industry or technology preferences.")
    d = _structured(ClarityDecision, prompt, lambda: ClarityDecision(is_clear=True, questions=[]))
    return {"is_clear": d.is_clear, "questions": d.questions}


def route_clarity(s: ScoutState) -> str:
    if s.get("clarified"):            # already paused + resumed once -> never pause again
        return "plan"
    return "clarify_pause" if not s["is_clear"] else "plan"


def clarify_pause(s: ScoutState, config: RunnableConfig, store: BaseStore) -> dict:
    answers = interrupt({"kind": "clarify", "questions": s["questions"]})  # resumes via Command(resume=...)
    # main.py / app.py resume with {"skipped": True} when the user skips (LangGraph
    # re-raises the same interrupt if the resume value is empty/falsy), so strip the marker.
    answers = {k: v for k, v in (answers or {}).items() if k != "skipped"}
    pref_answers = {k: answers[k] for k in PREF_KEYS if answers.get(k)}
    if pref_answers:                        # e.g. an answered currency -> remember it
        _remember(store, _user_id(config), **pref_answers)
    r = {**s["request"], **answers}
    note = [] if answers else ["No answers provided; proceeded with original request."]
    return {"request": r, "answers": answers, "is_clear": True,
            "clarified": True, "assumptions": note}


def plan(s: ScoutState) -> dict:
    r = s["request"]
    prefs = {k: r[k] for k in PREF_KEYS if r.get(k)}
    prompt = (f"Draft a job-search plan for role={r.get('role')}, location={r.get('location')}, "
              f"details={r.get('details')}. Give title variants, location, days, target_postings "
              f"(aim for 100-150 postings), and country: the 2-letter Adzuna market code for the "
              f"location (in, us, gb, au, ca, sg, de, ...). "
              f"Preferences remembered from this user's past runs: {json.dumps(prefs)} - "
              "honour them when consistent with the request.")
    p = _structured(SearchPlan, prompt,
                    lambda: SearchPlan(title_variants=[r.get("role", "")],
                                       location=r.get("location", ""),
                                       days=30, target_postings=100,
                                       rationale="fallback default plan"))
    d = p.model_dump()
    if not d.get("title_variants"):
        d["title_variants"] = [r.get("role", "")]
    loc = d.get("location") or r.get("location", "")
    cc = str(d.get("country") or "").strip().lower()
    if cc not in CCY:                       # LLM country preferred; hints only as fallback
        cc = _infer_country(loc)
    d["country"] = cc
    d["currency"] = CCY.get(cc, "INR")      # one currency per run, stated in the brief
    out = {"plan": d}
    pref_ccy = r.get("currency")            # honest note if memory disagrees with the market
    if pref_ccy and pref_ccy != d["currency"]:
        out["assumptions"] = [f"Remembered preference currency={pref_ccy} differs from the "
                              f"{cc.upper()} market currency {d['currency']}; kept {d['currency']} "
                              "(no FX conversion between markets)."]
    return out


# ------------------------------------------------- second pause (good-to-have)
# The user approves or edits the drafted search plan BEFORE anything is fetched.
PLAN_FIELDS = {"title_variants", "location", "country", "days", "target_postings"}


def plan_pause(s: ScoutState) -> dict:
    res = interrupt({"kind": "plan", "plan": s["plan"]})   # resumes via Command(resume=...)
    res = res or {}
    p = dict(s["plan"])
    edit = res.get("edit")
    if isinstance(edit, dict):
        for k, v in edit.items():
            if k not in PLAN_FIELDS or v in (None, ""):
                continue
            if k in ("days", "target_postings"):
                try:
                    v = max(1, int(v))
                except (TypeError, ValueError):
                    continue                      # ignore junk instead of crashing
            if k == "title_variants" and isinstance(v, str):
                v = [t.strip() for t in v.split(",") if t.strip()]
            if v:
                p[k] = v
        if not p.get("title_variants"):
            p["title_variants"] = [s["request"].get("role", "")]
        cc = str(p.get("country") or "").strip().lower()
        if cc not in CCY:                         # re-validate an edited market code
            cc = _infer_country(p.get("location", ""))
        p["country"] = cc
        p["currency"] = CCY.get(cc, "INR")
        note = ["Search plan edited by the user before fetching."]
    else:
        note = []
    return {"plan": p, "assumptions": note}


def fetch(s: ScoutState) -> dict:
    plan_d = s["plan"]
    country = plan_d.get("country") or os.getenv("ADZUNA_COUNTRY", "in")
    variants = plan_d.get("title_variants") or [s["request"].get("role", "")]
    target = plan_d.get("target_postings", 100)
    prompt = (f"Using the adzuna_search tool with country={country}, fetch job postings for this "
              f"plan: {json.dumps(plan_d)}. Each call returns at most 50 postings; you may call the "
              f"tool up to 3 times with different pages (1, 2, 3) to approach the target of {target}. "
              "Choose what/where/days yourself.")
    resp = None
    try:
        resp = llm_tools.invoke(prompt)
    except Exception:
        resp = None
    new, executed = [], False
    if resp is not None:
        for call in (getattr(resp, "tool_calls", []) or [])[:3]:
            try:
                args = dict(call["args"])
                args.setdefault("what", " ".join(variants[:3]))
                args.setdefault("where", plan_d.get("location", ""))
                args.setdefault("days", plan_d.get("days", 30))
                args.setdefault("results", 50)
                args.setdefault("country", country)
                new += json.loads(adzuna_search.invoke(args))
                executed = True
            except Exception:
                continue
    if not executed:                        # model silent or every call failed -> direct call
        new += json.loads(adzuna_search.invoke(
            {"what": " ".join(variants[:3]), "where": plan_d.get("location", ""),
             "days": plan_d.get("days", 30), "results": 50, "country": country}))
    return {"postings": dedupe(new, s.get("postings", [])),
            "messages": [resp] if resp is not None else []}


def route_enough(s: ScoutState) -> str:
    target = s["plan"].get("target_postings", 100)
    if len(s.get("postings", [])) >= target or s.get("retries", 0) >= 2:
        return "dispatch"
    return "broaden"


def broaden(s: ScoutState) -> dict:
    p = dict(s["plan"])
    p["days"] = min(90, p.get("days", 30) * 2)
    p["title_variants"] = list(dict.fromkeys((p.get("title_variants") or []) + [s["request"].get("role", "")]))
    return {"plan": p, "retries": s.get("retries", 0) + 1,
            "assumptions": [f"Broadened search (retry {s.get('retries', 0) + 1}); still few postings."]}


def make_batches(s: ScoutState):
    posts = s.get("postings", [])
    if not posts:
        return [Send("analyze_batch", {"batch": [], "request": s["request"]})]
    chunks = [posts[i:i + 200] for i in range(0, len(posts), 200)]
    return [Send("analyze_batch", {"batch": c, "request": s["request"]}) for c in chunks]


def analyze_batch(payload: dict) -> dict:
    return {"batch_results": [partial_stats(payload.get("batch", []))]}


def merge(s: ScoutState) -> dict:
    return {"stats": merge_stats(s.get("batch_results", []))}


def _insights(st: dict, ccy: str) -> list:
    n, disc = st["n"], st["disclose_n"]
    out = [Insight(finding=f"{n} relevant postings; {st['recent_n']} in last 30 days; "
                           f"top employers: {', '.join(list(st['employers'])[:3]) or 'n/a'}.",
                   confidence=confidence(n), postings_behind=n)]
    if st["median"]:
        out.append(Insight(finding=f"Median annual pay {ccy} {st['median']:,.0f}; middle 50% "
                                   f"{ccy} {st['p25']:,.0f}-{st['p75']:,.0f}; "
                                   f"{st['disclose_share']:.0%} disclose pay (annualised).",
                           confidence=confidence(disc), postings_behind=disc))
    else:
        out.append(Insight(finding="No postings disclose pay; compensation is directional only.",
                           confidence="Low", postings_behind=0))
    top = ", ".join(f"{k}({v})" for k, v in list(st["skills"].items())[:5]) or "n/a"
    out.append(Insight(finding=f"Most-requested skills (once/posting): {top}.",
                       confidence=confidence(n), postings_behind=n))
    return out


def _fallback_narrative(st: dict, role: str, ccy: str) -> BriefNarrative:
    n = st["n"]
    outlook = "Hard to fill" if n < 15 else ("Competitive" if n < 60 else "Favourable")
    band = f"{ccy} {st['p25']:,.0f}-{st['p75']:,.0f}" if st["median"] else "market rate (no pay disclosed)"
    return BriefNarrative(summary=f"{n} open postings for {role}. Pay and skill mix from live Adzuna data.",
                          recommendations=Recommendations(suggested_title=role, salary_band=band,
                                                          top_skills=list(st["skills"])[:5]),
                          hiring_outlook=outlook, outlook_reason=f"Based on {n} relevant postings.")


# ---------------------------------------------------------------- numbers guard
# The LLM narrates, but CODE owns every number. Its summary is validated against
# the deterministic stats; a garbled pay figure (e.g. 1,100,000 rendered as
# 11,000,000, or lakh/million confusion) swaps in a deterministic summary.
_NUM_RX = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(lakh|crore|million|billion|k\b)?", re.I)
_MULT = {"lakh": 1e5, "crore": 1e7, "million": 1e6, "billion": 1e9, "k": 1e3}


def _parse_numbers(text: str) -> list:
    # comma-grouping-agnostic: "11,00,000" and "1,100,000" both parse to 1100000
    vals = []
    for m in _NUM_RX.finditer(text or ""):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        vals.append(v * _MULT.get((m.group(2) or "").lower().strip(), 1.0))
    return vals


def _check_summary(summary: str, st: dict) -> bool:
    if not st.get("median"):
        return True                      # no pay data -> nothing to contradict
    med = st["median"]
    tol = max(0.005 * med, 1.0)          # allow rounding, e.g. 135,462 vs 135,461.72
    return any(abs(v - med) <= tol for v in _parse_numbers(summary))


def _det_band(st: dict, ccy: str) -> str:
    if st.get("median"):
        return f"{ccy} {st['p25']:,.0f} - {ccy} {st['p75']:,.0f} annual"
    return "market rate (no pay disclosed)"


def _det_summary(st: dict, role: str, loc: str, ccy: str) -> str:
    n = st["n"]
    if st.get("median"):
        pay = (f"Median annual pay {ccy} {st['median']:,.0f} "
               f"(middle 50%: {ccy} {st['p25']:,.0f} - {ccy} {st['p75']:,.0f}); "
               f"{st['disclose_share']:.0%} of postings disclose pay.")
    else:
        pay = "No postings disclose pay."
    emp = ", ".join(list(st["employers"])[:3]) or "n/a"
    sk = ", ".join(list(st["skills"])[:5]) or "n/a"
    return (f"Based on {n} live Adzuna postings for {role} in {loc}: {pay} "
            f"Top employers: {emp}. Most-requested skills: {sk}.")


def _guard_numbers(nar: BriefNarrative, st: dict, request: dict, ccy: str) -> BriefNarrative:
    rec = nar.recommendations
    rec.salary_band = _det_band(st, ccy)      # always rebuilt from stats, consistent format
    if _check_summary(nar.summary, st):
        return nar                            # prose survives when its numbers check out
    return BriefNarrative(
        summary=_det_summary(st, request.get("role", ""), request.get("location", ""), ccy),
        recommendations=rec,
        hiring_outlook=nar.hiring_outlook,
        outlook_reason=nar.outlook_reason)


def write_brief(s: ScoutState) -> dict:
    st = s["stats"]
    r = s["request"]
    ccy = s["plan"].get("currency", "INR")
    prompt = (f"Role={r.get('role')}, location={r.get('location')}. "
              f"Stats={json.dumps({**st, 'currency': ccy, 'period': 'annual'})}. "
              f"All pay figures are annual, in {ccy}. "
              "Write a 2-3 sentence summary, recommendations (title, salary band, top skills), "
              "and one hiring outlook (Favourable/Competitive/Hard to fill) with a one-line reason. "
              "Use only the stats provided; always state the currency with pay figures. "
              "Copy every pay figure EXACTLY as given in Stats - same digits with Western "
              "thousands separators (e.g. 1,100,000); never convert to lakh/crore/million.")
    nar = _structured(BriefNarrative, prompt,
                      lambda: _fallback_narrative(st, r.get("role", ""), ccy))
    nar = _guard_numbers(nar, st, r, ccy)
    notes = (f"Questions={s.get('questions', [])}; Answers={s.get('answers', {})}; "
             f"postings_analysed={st['n']}; currency={ccy}; assumptions={s.get('assumptions', [])}")
    if st["n"] == 0:
        notes += "; No relevant postings found for this role/location - try a broader role or location."
    brief = MarketBrief(summary=nar.summary, insights=_insights(st, ccy),
                        recommendations=nar.recommendations, hiring_outlook=nar.hiring_outlook,
                        outlook_reason=nar.outlook_reason, run_notes=notes)
    return {"brief": brief.model_dump()}


def build_graph(store: BaseStore | None = None):
    g = StateGraph(ScoutState)
    for name, fn in [("intake", intake), ("clarify_check", clarify_check),
                     ("clarify_pause", clarify_pause), ("plan", plan),
                     ("plan_pause", plan_pause), ("fetch", fetch),
                     ("broaden", broaden), ("analyze_batch", analyze_batch),
                     ("merge", merge), ("write_brief", write_brief),
                     ("enough_check", lambda s: {}), ("dispatch", lambda s: {})]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "clarify_check")
    g.add_conditional_edges("clarify_check", route_clarity,
                            {"clarify_pause": "clarify_pause", "plan": "plan"})
    g.add_edge("clarify_pause", "plan")          # resume goes FORWARD, never back to clarify_check
    g.add_edge("plan", "plan_pause")             # second pause: approve/edit the plan
    g.add_edge("plan_pause", "fetch")            # always forward, so this pause cannot loop
    g.add_edge("fetch", "enough_check")
    g.add_conditional_edges("enough_check", route_enough,
                            {"dispatch": "dispatch", "broaden": "broaden"})
    g.add_edge("broaden", "fetch")
    g.add_conditional_edges("dispatch", make_batches, ["analyze_batch"])
    g.add_edge("analyze_batch", "merge")
    g.add_edge("merge", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=MemorySaver(), store=store or InMemoryStore())
