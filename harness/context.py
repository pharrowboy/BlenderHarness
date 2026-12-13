"""The conversation with the model, kept inside a token budget.

Local servers re-use their prompt cache only for an unchanged prefix, so the
history is never trimmed a little on every turn. Instead nothing changes until
the budget (or the image cap) is exceeded, and then everything older than the
last few steps is compacted in one go - one cache miss per many turns.

Images are stored as file paths and encoded only when a request is built, so
the saved conversation stays small and a job can be resumed later.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
from dataclasses import dataclass, field
from typing import Any

CHARS_PER_TOKEN = 3.3


@dataclass
class Message:
    role: str                       # system | user | assistant
    text: str
    images: list[str] = field(default_factory=list)   # paths relative to the conversation root
    kind: str = ""                  # pinned | feedback | error | nudge | reply | note
    step: int = 0                   # the successful step this message belongs to (feedback / reply)
    summary: str = ""               # replaces `text` (and drops images) when compacted
    failed: bool = False            # reply whose step did not run (error / rejected / truncated)
    compacted: bool = False

    def to_json(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v not in ("", [], 0, False) or k in ("role", "text")}

    @classmethod
    def from_json(cls, d: dict) -> "Message":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class Conversation:
    def __init__(self, root: str, budget_tokens: int = 32000, keep_recent: int = 3, max_images: int = 4,
                 image_tokens: int = 1400):
        self.root = root
        self.budget = max(4000, int(budget_tokens))
        self.keep_recent = max(1, int(keep_recent))
        self.max_images = max(1, int(max_images))
        self.image_tokens = image_tokens
        self.messages: list[Message] = []
        self.scale = 1.0                 # measured prompt tokens / estimated tokens
        self.compactions = 0
        self._cache: dict[str, str] = {}

    # ------------------------------------------------------------------ building

    def add(self, role: str, text: str, images: list[str] | None = None, **meta: Any) -> Message:
        msg = Message(role=role, text=text, images=list(images or []), **meta)
        if self.messages and self.messages[-1].role == role and role != "system":
            # keep strict user/assistant alternation: fold into the previous message
            prev = self.messages[-1]
            prev.text = (prev.text + "\n\n" + text).strip()
            prev.images += [i for i in msg.images if i not in prev.images]
            for key in ("kind", "step", "summary"):
                if getattr(msg, key):
                    setattr(prev, key, getattr(msg, key))
            return prev
        self.messages.append(msg)
        return msg

    def reset(self, keep_system: bool = True) -> None:
        self.messages = [m for m in self.messages if m.role == "system"] if keep_system else []

    # ------------------------------------------------------------------ size

    def _estimate(self, msg: Message) -> float:
        return len(msg.text) / CHARS_PER_TOKEN + 6 + self.image_tokens * len(msg.images)

    def tokens(self) -> int:
        return int(sum(self._estimate(m) for m in self.messages) * self.scale)

    def image_count(self, pinned: bool = False) -> int:
        return sum(len(m.images) for m in self.messages if pinned or m.kind != "pinned")

    def calibrate(self, prompt_tokens: int | None, estimated_before: int) -> None:
        """Adopt the server's real token count for the prompt that was just sent."""
        if prompt_tokens and estimated_before > 200:
            raw = estimated_before / self.scale
            self.scale = min(3.0, max(0.4, prompt_tokens / raw))

    # ------------------------------------------------------------------ compaction

    def compact(self, force: bool = False) -> bool:
        """Shrink old history when over budget. Returns True when something changed."""
        over = self.tokens() > self.budget or self.image_count() > self.max_images
        if not (over or force):
            return False
        keep_from = self._recent_boundary(self.keep_recent)
        changed = self._compact_before(keep_from, drop_code=False)
        if self.tokens() > self.budget:
            changed |= self._compact_before(keep_from, drop_code=True)
        if self.tokens() > self.budget and self.keep_recent > 1:
            keep_from = self._recent_boundary(1)
            changed |= self._compact_before(keep_from, drop_code=True)
        changed |= self._cap_images()
        if changed:
            self.compactions += 1
        return changed

    def _cap_images(self) -> bool:
        """The image limit is strict: recent messages give up their pictures too, oldest first. The newest stays."""
        excess = self.image_count() - self.max_images
        holders = [m for m in self.messages if m.images and m.kind != "pinned" and m.role != "system"]
        changed = False
        for m in holders[:-1]:
            if excess <= 0:
                break
            excess -= len(m.images)
            m.images = []
            m.text += "\n[the images of this message were removed to save space]"
            changed = True
        return changed

    def _recent_boundary(self, keep: int) -> int:
        """Index of the first message that must stay untouched."""
        seen = 0
        for i in range(len(self.messages) - 1, -1, -1):
            m = self.messages[i]
            if m.kind == "pinned" or m.role == "system":
                return i + 1
            if m.role == "user" and m.kind == "feedback":
                seen += 1
                if seen >= keep:
                    # keep the reply that produced this feedback too
                    return i - 1 if i > 0 and self.messages[i - 1].role == "assistant" else i
        return 0

    def _compact_before(self, boundary: int, drop_code: bool) -> bool:
        changed = False
        out: list[Message] = []
        i = 0
        msgs = self.messages
        while i < len(msgs):
            m = msgs[i]
            if i >= boundary or m.role == "system" or m.kind == "pinned":
                out.append(m)
                i += 1
                continue
            # a failed attempt and the error message that answered it changed nothing: drop the pair
            if m.role == "assistant" and m.failed and i + 1 < boundary and msgs[i + 1].role == "user" \
                    and msgs[i + 1].kind in ("error", "nudge"):
                i += 2
                changed = True
                continue
            if m.role == "user" and (m.images or not m.compacted) and m.kind in ("feedback", "error", "nudge", "note"):
                if m.summary and not m.compacted:
                    m.text, m.compacted = m.summary, True
                    changed = True
                if m.images:
                    m.images = []
                    changed = True
            elif m.role == "assistant" and drop_code and m.summary and not m.compacted:
                m.text, m.compacted = m.summary, True
                changed = True
            out.append(m)
            i += 1
        # dropping pairs can leave two same-role neighbours only if the history was already irregular; repair it
        fixed: list[Message] = []
        for m in out:
            if fixed and fixed[-1].role == m.role and m.role != "system":
                fixed[-1].text = (fixed[-1].text + "\n\n" + m.text).strip()
                fixed[-1].images += m.images
            else:
                fixed.append(m)
        self.messages = fixed
        return changed

    # ------------------------------------------------------------------ wire format

    def _data_url(self, rel: str) -> str | None:
        if rel in self._cache:
            return self._cache[rel]
        path = os.path.join(self.root, rel)
        try:
            with open(path, "rb") as fh:
                raw = fh.read()
        except OSError:
            return None
        mime = mimetypes.guess_type(path)[0] or "image/jpeg"
        url = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
        if len(self._cache) > 24:
            self._cache.pop(next(iter(self._cache)))
        self._cache[rel] = url
        return url

    def payload(self, files: bool = False) -> list[dict]:
        """Messages in OpenAI chat format. files: pictures are named as files ({"type": "image_file", "path": ...})
        for a client that reads them itself, instead of being put into the request as data URLs."""
        out: list[dict] = []
        for m in self.messages:
            if files:
                paths = [os.path.abspath(os.path.join(self.root, p)) for p in m.images]
                pictures: list[dict] = [{"type": "image_file", "path": p} for p in paths if os.path.isfile(p)]
            else:
                pictures = [{"type": "image_url", "image_url": {"url": u}}
                            for u in (self._data_url(p) for p in m.images) if u]
            if pictures:
                out.append({"role": m.role, "content": [{"type": "text", "text": m.text}, *pictures]})
            else:
                out.append({"role": m.role, "content": m.text})
        return out

    # ------------------------------------------------------------------ persistence

    def save(self, path: str) -> None:
        data = {"scale": self.scale, "compactions": self.compactions, "messages": [m.to_json() for m in self.messages]}
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, path)

    def load(self, path: str) -> bool:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return False
        self.messages = [Message.from_json(d) for d in data.get("messages", [])]
        self.scale = float(data.get("scale", 1.0))
        self.compactions = int(data.get("compactions", 0))
        return bool(self.messages)
