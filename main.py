from __future__ import annotations
import argparse
import json
import os
import pathlib
from langgraph.types import Command
from graph import build_graph
from memory import FileStore


def _resume_payload(value: dict, auto: bool) -> dict:
    """Build the Command(resume=...) payload for whichever pause fired.
    Resume values must be non-empty: LangGraph re-raises the interrupt when the
    resume value is falsy, so 'skip'/'approve' are sent as explicit markers."""
    kind = value.get("kind", "clarify")
    if kind == "plan":
        plan = value.get("plan", {})
        if auto:
            return {"approved": True}
        print("PAUSED. Proposed search plan - Enter approves it, or paste edits as JSON:")
        print(json.dumps(plan, indent=2))
        while True:
            raw = input('Edits as JSON (Enter = approve as proposed): ')
            if not raw.strip():
                return {"approved": True}
            try:
                edit = json.loads(raw)
            except json.JSONDecodeError:
                print("Invalid JSON - Enter approves, or try again.")
                continue
            if isinstance(edit, dict):
                return {"approved": True, "edit": edit}
            print("Not a JSON object - try again.")
    # default: the clarifying pause
    if auto:
        return {"skipped": True}
    print("PAUSED. Clarifying questions:")
    for q in value.get("questions", []):
        print(" -", q)
    while True:
        raw = input('Answers as JSON (or press Enter to skip): ')
        if not raw.strip():
            return {"skipped": True}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            print("Invalid JSON - try again, or press Enter to skip.")


def run(role, location, details, thread, out=None, user="default",
        auto=False, currency=None):
    # one FileStore per run: it re-loads the memory file, so preferences saved by
    # earlier CLI runs (separate processes) are visible here - the stretch goal.
    store = FileStore(os.getenv("SCOUT_STORE_PATH", ".cache/long_term_memory.json"))
    g = build_graph(store=store)
    cfg = {"configurable": {"thread_id": thread, "user_id": user}}
    req = {"role": role, "location": location, "details": details}
    if currency:
        req["currency"] = currency
    result = g.invoke({"request": req}, cfg)
    pauses = 0
    while "__interrupt__" in result and pauses < 4:   # up to 2 pauses per run
        pauses += 1
        payload = _resume_payload(result["__interrupt__"][0].value, auto)
        result = g.invoke(Command(resume=payload), cfg)
    if "__interrupt__" in result:
        print("Agent paused repeatedly; stopping to avoid an infinite loop.")
        return
    brief = result["brief"]
    print(json.dumps(brief, indent=2))
    if out:
        d = pathlib.Path(out)
        d.mkdir(parents=True, exist_ok=True)
        (d / "brief.json").write_text(json.dumps(brief, indent=2))
        (d / "brief.md").write_text(to_md(brief))
        (d / "questions.json").write_text(json.dumps(
            {"user_id": user, "questions": result.get("questions", []),
             "answers": result.get("answers", {}), "final_plan": result.get("plan", {})},
            indent=2))


def to_md(b):
    lines = [f"# Market brief: {b['recommendations']['suggested_title']}", "", b["summary"], "", "## Insights"]
    lines += [f"- [{i['confidence']}] {i['finding']} (n={i['postings_behind']})" for i in b["insights"]]
    lines += ["", "## Recommendations",
              f"- Title: {b['recommendations']['suggested_title']}",
              f"- Salary band: {b['recommendations']['salary_band']}",
              f"- Top skills: {', '.join(b['recommendations']['top_skills'])}", "",
              f"## Hiring outlook: {b['hiring_outlook']}", b["outlook_reason"], "",
              "## Run notes", b["run_notes"]]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="Data Analyst")
    ap.add_argument("--location", default="Bangalore")
    ap.add_argument("--details", default="")
    ap.add_argument("--thread", default="run-1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--user", default="default", help="user id for long-term memory")
    ap.add_argument("--currency", default=None, help="explicit currency; remembered for next runs")
    ap.add_argument("--auto", action="store_true",
                    help="skip clarifying questions and auto-approve the plan (scripted runs)")
    ap.add_argument("--quota", action="store_true")
    a = ap.parse_args()
    if a.quota:
        from tools import quota_left, MAX_CALLS
        print(f"Adzuna calls left: {quota_left()}/{MAX_CALLS}")
        raise SystemExit
    run(a.role, a.location, a.details, a.thread, a.out, a.user, a.auto, a.currency)
