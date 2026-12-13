"""Minimal web UI for the Talent Market Scout (good-to-have).

A small Flask app is enough: it runs the SAME LangGraph graph as the CLI and
surfaces the two human-in-the-loop pauses (clarifying questions, plan
approval) as JSON, so a single HTML page can drive the whole flow.

Endpoints:
  GET  /             -> the UI page (ui.html)
  POST /api/start    -> {role, location, details, user_id}; starts a run
  POST /api/resume   -> {thread_id, resume}; continues a paused run
  GET  /api/quota    -> Adzuna calls left today

The graph (with its MemorySaver checkpointer and FileStore long-term memory)
lives for the whole server lifetime, so a paused run can be resumed from a
later HTTP request and preferences persist across runs and browsers.

Run:  python app.py            ->  http://localhost:5000
"""
from __future__ import annotations

import os
import pathlib
import uuid

from flask import Flask, jsonify, request as flask_request, send_file
from langgraph.types import Command

from graph import build_graph
from memory import FileStore

app = Flask(__name__, static_folder=None)
UI = pathlib.Path(__file__).with_name("ui.html")

# One process-long graph instance: the checkpointer (in-memory) lets a paused
# thread resume from any request, and the file-backed Store keeps preferences
# across restarts. Note: this is a single-process demo server - run one
# instance only (see README, "Deploy").
STORE = FileStore(os.getenv("SCOUT_STORE_PATH", ".cache/long_term_memory.json"))
GRAPH = build_graph(store=STORE)


def _norm(result: dict, thread_id: str):
    """Turn a graph result into the JSON the UI understands."""
    if "__interrupt__" in result:
        v = result["__interrupt__"][0].value
        return jsonify({"status": "paused", "thread_id": thread_id,
                        "kind": v.get("kind", "clarify"), "value": v})
    if "brief" not in result:
        return jsonify({"status": "error", "error": "run ended without a brief"}), 500
    return jsonify({"status": "done", "thread_id": thread_id,
                    "brief": result["brief"],
                    "final_plan": result.get("plan", {})})


@app.get("/")
def index():
    return send_file(UI)


@app.post("/api/start")
def start():
    body = flask_request.get_json(silent=True) or {}
    role = (body.get("role") or "").strip()
    if not role:
        return jsonify({"status": "error", "error": "role is required"}), 400
    thread_id = uuid.uuid4().hex
    req = {"role": role,
           "location": (body.get("location") or "").strip(),
           "details": (body.get("details") or "").strip()}
    if body.get("currency"):
        req["currency"] = body["currency"]
    cfg = {"configurable": {"thread_id": thread_id,
                            "user_id": body.get("user_id") or "web-user"}}
    try:
        result = GRAPH.invoke({"request": req}, cfg)
    except Exception as e:
        return jsonify({"status": "error", "error": f"{type(e).__name__}: {e}"}), 500
    return _norm(result, thread_id)


@app.post("/api/resume")
def resume():
    body = flask_request.get_json(silent=True) or {}
    thread_id = body.get("thread_id")
    if not thread_id or "resume" not in body:
        return jsonify({"status": "error",
                        "error": "thread_id and resume are required"}), 400
    cfg = {"configurable": {"thread_id": thread_id,
                            "user_id": body.get("user_id") or "web-user"}}
    try:
        result = GRAPH.invoke(Command(resume=body["resume"]), cfg)
    except Exception as e:
        return jsonify({"status": "error", "error": f"{type(e).__name__}: {e}"}), 500
    return _norm(result, thread_id)


@app.get("/api/quota")
def quota():
    from tools import quota_left, MAX_CALLS
    return jsonify({"left": quota_left(), "max": MAX_CALLS})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
