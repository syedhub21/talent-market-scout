"""Long-term memory for the Scout agent.

To handle the stretch goal of long-term memory, I needed a way to remember user 
preferences (like currency) across separate CLI runs. LangGraph’s built-in InMemoryStore 
is great, but it wipes clean the moment the process exits—which doesn't work when every 
CLI command is a fresh process. I solved this by writing a custom FileStore that subclasses 
InMemoryStore. It keeps the standard BaseStore interface intact but quietly mirrors every 
write to a local JSON file. It’s a simple, lightweight way to make memory persistent across 
restarts without dragging in a full database.

Only synchronous operations are used by this project (nodes, main.py and the
web UI are all sync), so the inherited async methods never run. Deleting
the JSON file resets the memory.
"""
from __future__ import annotations

import json
import os
import pathlib

from langgraph.store.memory import InMemoryStore


class FileStore(InMemoryStore):
    """InMemoryStore whose contents survive process restarts via a JSON file."""

    def __init__(self, path: str | os.PathLike):
        super().__init__()
        self._path = pathlib.Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._mirror: dict = {}          # (namespace_tuple, key) -> value; avoids
        if self._path.exists():          # touching InMemoryStore internals
            try:
                rows = json.loads(self._path.read_text() or "[]")
            except json.JSONDecodeError:
                rows = []                # corrupt file -> start empty, never crash
            for ns, key, value in rows:
                self._mirror[(tuple(ns), key)] = value
                super().put(tuple(ns), key, value)

    def put(self, namespace, key, value) -> None:
        super().put(namespace, key, value)
        self._mirror[(tuple(namespace), key)] = value
        self._save()

    def _save(self) -> None:
        self._path.write_text(json.dumps(
            [[list(ns), key, val] for (ns, key), val in self._mirror.items()]))
