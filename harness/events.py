"""Realtime event plumbing: one append-only log per job, one hub for all listeners.

Durable events get a sequence number and are written to `events.jsonl`, so a
browser that connects late (or opens an old job) can replay the whole run.
Token deltas are ephemeral: they are only pushed to listeners that are
connected right now, while the log keeps the partial reply so that a late
listener still sees what has been streamed so far.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any


def finite(value: Any) -> Any:
    """`value` with every number that is not one - NaN, infinity - replaced by None.

    A step can leave such numbers in the scene (0/0 in the model's own arithmetic), and its measurements carry them
    on. JSON has no way to write them: Python writes `NaN` all the same, a browser then refuses the whole message -
    and with it every event of the job that was sent along."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def dumps(value: Any) -> str:
    """`value` as JSON text that every reader accepts: see finite()."""
    try:
        return json.dumps(value, ensure_ascii=False, default=str, allow_nan=False)
    except ValueError:
        return json.dumps(finite(value), ensure_ascii=False, default=str, allow_nan=False)


def _no_number(_name: str) -> None:
    """What `NaN`, `Infinity` and `-Infinity` in a stored event are read as (events written before dumps() was used)."""
    return None


class Hub:
    """Fan-out of events to every connected listener."""

    def __init__(self, queue_size: int = 4000):
        self.queue_size = queue_size
        self.listeners: set[asyncio.Queue] = set()

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self.queue_size)
        self.listeners.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.listeners.discard(q)

    def publish(self, message: dict) -> None:
        for q in list(self.listeners):
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                # a listener that cannot keep up is cut loose; its socket handler notices the sentinel
                self.listeners.discard(q)
                try:
                    while True:
                        q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                q.put_nowait({"type": "_overflow"})


class EventLog:
    """The event stream of one job."""

    def __init__(self, job_id: str, path: Path, hub: Hub | None = None):
        self.job_id = job_id
        self.path = path
        self.hub = hub
        self.events: list[dict] = []
        self.seq = 0
        self.partial: dict | None = None        # the reply being streamed right now
        self._file = None
        self.loaded = False

    def load(self) -> "EventLog":
        if self.loaded:
            return self
        self.loaded = True
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line, parse_constant=_no_number)
                    except ValueError:
                        continue
                    if isinstance(ev, dict) and isinstance(ev.get("seq"), int):
                        self.events.append(ev)
                        self.seq = max(self.seq, ev["seq"])
        except OSError:
            pass
        return self

    def emit(self, type: str, ephemeral: bool = False, **data: Any) -> dict:
        event: dict[str, Any] = {"job": self.job_id, "type": type, "t": round(time.time(), 3)}
        event.update(data)
        if ephemeral:
            if type == "llm.delta":
                if self.partial is None or self.partial.get("turn") != data.get("turn"):
                    self.partial = {"turn": data.get("turn"), "reasoning": "", "content": ""}
                key = "reasoning" if data.get("kind") == "reasoning" else "content"
                self.partial[key] += data.get("text", "")
            elif type == "llm.wait" and data.get("discard") and self.partial is not None:
                self.partial = {"turn": self.partial.get("turn"), "reasoning": "", "content": ""}   # it is asked for again
            if self.hub:
                self.hub.publish(event)
            return event
        if type == "llm.start":
            self.partial = {"turn": data.get("turn"), "reasoning": "", "content": ""}
        elif type in ("llm.message", "llm.error"):
            self.partial = None
        self.seq += 1
        event["seq"] = self.seq
        # freeze the payload now: callers may keep mutating the objects they passed in
        line = dumps(event)
        event = json.loads(line)
        self.events.append(event)
        try:
            if self._file is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._file = open(self.path, "a", encoding="utf-8")
            self._file.write(line + "\n")
            self._file.flush()
        except OSError:
            pass
        if self.hub:
            self.hub.publish(event)
        return event

    def since(self, seq: int = 0) -> list[dict]:
        return [e for e in self.events if e["seq"] > seq]

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None
