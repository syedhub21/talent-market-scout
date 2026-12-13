"""Long-term memory for the Scout agent (stretch goal).

The assessment asks for "a LangGraph Store that remembers user preferences
such as currency across runs". `InMemoryStore` is the documented zero-config
Store, but it forgets everything when the process exits - and the CLI runs
one request per process, which would make the feature impossible to
demonstrate. `FileStore` keeps the exact same Store interface (it subclasses
`InMemoryStore`) and mirrors every `put` into a small JSON file, so
preferences survive restarts while staying a real `BaseStore`.

Only synchronous operations are used by this project (nodes, main.py and the
Flask app are all sync), so the inherited async methods never run. Deleting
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
