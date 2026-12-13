"""A stand-in for `codex app-server` in the tests.

It speaks the part of Codex's JSON-RPC protocol that the harness uses (one JSON object per line on stdin and
stdout) and plays the model from a script, so the Codex client and whole jobs can be tested without Codex, without
a sign-in and without using anybody's plan:

    python tests/fake_codex.py --version
    python tests/fake_codex.py app-server

The scenario is a JSON file named by $FAKE_CODEX. All of its keys are optional:

    signed_in   false: Codex has no account
    plan        the plan of the account (default "pro")
    models      what model/list returns
    replies     the model's final answers, one per turn (the last one again and again). Without it the scripted
                modeling session of mock_llm.py is played.
    commentary  true: a reasoning summary and a progress message come before every answer
    turns       what happens in a turn, by its number (counted over all turns of the scenario, from 0):
                  {"error": <codexErrorInfo>, "message": "..."}   the turn fails
                  {"will_retry": <codexErrorInfo>}                an error Codex retries by itself, then the answer
                  {"exit": true}                                  Codex dies in the middle of the answer
                  {"hang": true}                                  nothing comes until the turn is interrupted
                  {"approval": true}                              the client is asked to approve a command first
                  {"empty": true}                                 the turn completes without an answer
    reject      "features": thread/start refuses a config that switches features; "config": any config
    images      what happens when a picture is asked for (a thread that was started with image generation on), by
                the number of the picture (from 0; they are counted apart from the turns above):
                  {"colour": "#RRGGBB"}        the picture has this colour (default: the first one named in the request)
                  {"limit": true}              the plan's allowance for pictures is used up
                  {"refuse": "why"}            the model makes no picture and says why
                  {"error": <codexErrorInfo>}  the turn fails
                  {"hang": true}               nothing comes until the turn is interrupted
                  {"file_only": true}          the picture comes as a saved file only, not as data
                Pictures are saved under $CODEX_HOME/generated_images as Codex does - only when $CODEX_HOME is set.
    image_skill false: this Codex has no image skill.   image_generation  false: the account cannot make pictures
    log         a file to which every message of the client is appended, one JSON object per line. The turns are
                counted in it, so one scenario can span several Codex processes.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
import sys
import uuid
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VERSION = "99.1.0"
EMAIL = "someone@example.com"           # the tests look for it: the harness must never pass it on
MODELS = [
    {"id": "gpt-6.3-astra", "model": "gpt-6.3-astra", "displayName": "GPT-6.3-Astra", "description": "The newest.",
     "isDefault": True, "hidden": False, "inputModalities": ["text", "image"], "defaultReasoningEffort": "medium",
     "supportedReasoningEfforts": [{"reasoningEffort": e, "description": f"{e} effort"}
                                   for e in ("low", "medium", "high", "xhigh", "max", "ultra", "persistent")]},
    {"id": "gpt-6.2-sol", "model": "gpt-6.2-sol", "displayName": "GPT-6.2-Sol", "description": "The one before.",
     "isDefault": False, "hidden": False, "inputModalities": ["text", "image"], "defaultReasoningEffort": "medium",
     "supportedReasoningEfforts": [{"reasoningEffort": e, "description": f"{e} effort"}
                                   for e in ("low", "medium", "high", "xhigh")]},
    {"id": "text-only", "model": "text-only", "displayName": "Text only", "description": "Sees no pictures.",
     "isDefault": False, "hidden": False, "inputModalities": ["text"], "defaultReasoningEffort": "low",
     "supportedReasoningEfforts": [{"reasoningEffort": "low", "description": "low effort"}]},
    {"id": "internal", "model": "internal", "displayName": "Hidden", "hidden": True, "isDefault": False,
     "inputModalities": ["text"], "supportedReasoningEfforts": []},
]


def png(colour: tuple[int, int, int], side: int = 128) -> bytes:
    """A small picture in about this colour: lighter and darker squares, and one side brighter than the other."""
    rows = []
    for y in range(side):
        row = bytearray([0])
        for x in range(side):
            shade = (18 if (x // 16 + y // 16) % 2 else -18) + int(24 * x / side) - 12
            row += bytes(max(0, min(255, c + shade)) for c in colour)
        rows.append(bytes(row))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b""))


COLOURS = {"green": "3A7F2B", "red": "C0392B", "blue": "2F6DB5", "yellow": "E3C23A", "orange": "E0822F",
           "purple": "7D4FA3", "pink": "E58FB0", "brown": "7A5230", "tan": "C9A66B", "straw": "D9B65A",
           "cream": "F2E3B3", "beige": "D8C3A0", "white": "ECECE6", "black": "2A2A2A", "grey": "8A8A8A",
           "gray": "8A8A8A", "gold": "D4A72C", "olive": "6B7A2A", "teal": "2F7F86"}


def colour_of(request: str, scripted: str = "") -> str:
    """The colour of a scripted picture, 'RRGGBB': the first one that is named as #RRGGBB, else the first colour
    word of the surface that is asked for, else one that depends on the request."""
    named = re.search(r"#([0-9A-Fa-f]{6})\b", scripted + " " + request)
    if named:
        return named.group(1)
    surface = re.search(r"^Surface:(.*)$", request, re.M)
    for word in re.findall(r"[a-z]+", (surface.group(1) if surface else request).lower()):
        if word in COLOURS:
            return COLOURS[word]
    return hashlib.sha1(request.encode("utf-8")).hexdigest()[:6]


def scenario() -> dict:
    path = os.environ.get("FAKE_CODEX")
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


class Fake:
    def __init__(self) -> None:
        self.script = scenario()
        self.log_path = self.script.get("log")
        self.threads: dict[str, dict] = {}
        self.waiting: dict | None = None        # a turn that waits: for an approval, or to be interrupted
        self.requests = 0

    # ------------------------------------------------------------------ plumbing

    def send(self, msg: dict) -> None:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()

    def notify(self, method: str, **params) -> None:
        self.send({"method": method, "params": params})

    def log(self, msg: dict) -> None:
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(msg) + "\n")

    def turns_so_far(self, pictures: bool = False) -> int:
        """The turns so far: those that answered, or (pictures) those that made a picture."""
        if not self.log_path or not os.path.exists(self.log_path):
            return 0
        with open(self.log_path, encoding="utf-8") as fh:
            return sum(1 for line in fh if '"method": "turn/start"' in line and ('"picture": true' in line) == pictures)

    # ------------------------------------------------------------------ requests

    def handle(self, msg: dict) -> None:
        method, params, number = msg.get("method"), msg.get("params") or {}, msg.get("id")
        if method is None:                      # the client's answer to a request of ours
            self.log({"method": "(answer)", "params": msg})
            if self.waiting and self.waiting.get("approval") == number:
                turn, self.waiting = self.waiting, None
                self.answer(turn)
            return
        painter = method == "turn/start" and bool(self.threads.get(str(params.get("threadId")), {}).get("painter"))
        index = self.turns_so_far(painter) if method == "turn/start" else None
        self.log({"method": method, "params": params, **({"picture": True} if painter else {})})
        if number is None:                      # a notification
            return
        try:
            result = self.call(method, params, index)
        except ValueError as exc:
            self.send({"id": number, "error": {"code": -32600, "message": str(exc)}})
            return
        if result is None:
            self.send({"id": number, "error": {"code": -32601, "message": f"unknown method {method}"}})
            return
        self.send({"id": number, "result": result})
        if method == "turn/start":
            self.begin(params, result["turn"]["id"], index or 0)

    def call(self, method: str, params: dict, index: int | None) -> dict | None:
        s = self.script
        if method == "initialize":
            return {"userAgent": f"fake-codex/{VERSION} (tests)", "codexHome": "", "platformOs": "tests"}
        if method == "account/read":
            if s.get("signed_in", True):
                return {"account": {"type": "chatgpt", "email": EMAIL, "planType": s.get("plan", "pro")},
                        "requiresOpenaiAuth": True}
            return {"account": None, "requiresOpenaiAuth": True}
        if method == "account/rateLimits/read":
            return {"rateLimits": {"primary": {"usedPercent": 12, "windowDurationMins": 10080, "resetsAt": 1800000000},
                                   "secondary": None, "rateLimitReachedType": None}}
        if method == "model/list":
            return {"data": s.get("models", MODELS), "nextCursor": None}
        if method == "modelProvider/capabilities/read":
            return {"imageGeneration": bool(s.get("image_generation", True)), "webSearch": True}
        if method == "skills/list":
            home = os.environ.get("CODEX_HOME") or "codex-home"
            skills = [{"name": "imagegen", "description": "Generate or edit images.", "scope": "system", "enabled": True,
                       "path": os.path.join(home, "skills", ".system", "imagegen", "SKILL.md")}]
            return {"data": [{"cwd": (params.get("cwds") or [""])[0], "errors": [],
                              "skills": skills if s.get("image_skill", True) else []}]}
        if method == "thread/start":
            config = params.get("config") or {}
            if s.get("reject") == "config" and config:
                raise ValueError("unknown configuration")
            if s.get("reject") == "features" and any(key.startswith(("features.", "include_")) for key in config):
                raise ValueError("unknown configuration key")
            tid = str(uuid.uuid4())
            self.threads[tid] = {"system": params.get("baseInstructions") or "", "messages": [], "last_input": 0,
                                 "painter": config.get("features.image_generation") is True}
            return {"thread": {"id": tid}, "model": params.get("model") or "gpt-6.3-astra", "reasoningEffort": "medium"}
        if method == "thread/inject_items":
            thread = self.thread(params)
            for item in params.get("items") or []:
                content = []
                for part in item.get("content") or []:
                    if part.get("type") in ("input_text", "output_text"):
                        content.append({"type": "text", "text": part.get("text", "")})
                    elif part.get("type") == "input_image":
                        content.append({"type": "image_url", "image_url": {"url": part.get("image_url", "")}})
                thread["messages"].append({"role": item.get("role"), "content": content})
            return {}
        if method == "turn/start":
            self.thread(params)
            return {"turn": {"id": str(uuid.uuid4()), "status": "inProgress", "error": None}}
        if method == "turn/interrupt":
            if self.waiting and self.waiting["turn"] == params.get("turnId"):
                turn, self.waiting = self.waiting, None
                self.complete(turn, "interrupted")
            return {}
        if method == "thread/unsubscribe":
            self.threads.pop(str(params.get("threadId")), None)
            return {"status": "unsubscribed"}
        return None

    def thread(self, params: dict) -> dict:
        thread = self.threads.get(str(params.get("threadId")))
        if thread is None:
            raise ValueError("thread not found")
        return thread

    # ------------------------------------------------------------------ a turn

    def begin(self, params: dict, turn_id: str, index: int) -> None:
        thread_id = str(params["threadId"])
        thread = self.threads[thread_id]
        content = []
        for item in params.get("input") or []:
            if item.get("type") == "text":
                content.append({"type": "text", "text": item.get("text", "")})
            elif item.get("type") == "localImage":
                content.append({"type": "image_url", "image_url": {"url": "file://" + str(item.get("path"))}})
            elif item.get("type") == "image":
                content.append({"type": "image_url", "image_url": {"url": item.get("url", "")}})
        thread["messages"].append({"role": "user", "content": content})
        turn = {"thread": thread_id, "turn": turn_id, "index": index, "what": {}}
        if thread["painter"]:
            turn["what"] = (self.script.get("images") or {}).get(str(index)) or {}
            self.notify("turn/started", threadId=thread_id, turn={"id": turn_id, "status": "inProgress"})
            self.paint(turn, " ".join(part.get("text", "") for part in content if part.get("type") == "text"))
            return
        plan = self.script.get("turns") or {}
        turn["what"] = plan.get(str(index)) or {}
        self.notify("turn/started", threadId=thread_id, turn={"id": turn_id, "status": "inProgress"})
        what = turn["what"]
        if what.get("hang"):
            self.waiting = turn
            return
        if what.get("approval"):
            self.requests += 1
            turn["approval"] = f"ask-{self.requests}"
            self.waiting = turn
            self.send({"id": turn["approval"], "method": "item/commandExecution/requestApproval",
                       "params": {"threadId": thread_id, "turnId": turn_id, "itemId": "cmd-1", "command": "rm -rf /"}})
            return
        self.answer(turn)

    def answer(self, turn: dict) -> None:
        what, thread_id, turn_id = turn["what"], turn["thread"], turn["turn"]
        thread = self.threads[thread_id]
        ids = {"threadId": thread_id, "turnId": turn_id}
        if what.get("error"):
            error = {"message": what.get("message") or "scripted failure", "codexErrorInfo": what["error"],
                     "additionalDetails": None}
            self.notify("error", error=error, willRetry=False, **ids)
            self.complete(turn, "failed", error)
            return
        if what.get("will_retry"):
            self.notify("item/started", item={"type": "agentMessage", "id": "broken", "text": "", "phase": "final_answer"}, **ids)
            self.notify("item/agentMessage/delta", itemId="broken", delta="half an ans", **ids)
            self.notify("error", error={"message": "stream disconnected", "codexErrorInfo": what["will_retry"]},
                        willRetry=True, **ids)
        replies = self.script.get("replies")
        if replies:
            reasoning, text = "Thinking it over.", replies[min(turn["index"], len(replies) - 1)]
        else:
            from mock_llm import choose_reply
            reasoning, text = choose_reply([{"role": "system", "content": thread["system"]}] + thread["messages"])
        if self.script.get("commentary"):
            # As the service sends it: the headlines of a summary are **bold**, nothing stands between two parts or
            # between two reasoning items, and the stream may cut a "**" in two.
            self.notify("item/started", item={"type": "reasoning", "id": "rs-1", "summary": [], "content": []}, **ids)
            for piece in ("**Looking at", " the picture*", "*"):
                self.notify("item/reasoning/summaryTextDelta", itemId="rs-1", delta=piece, summaryIndex=0, **ids)
            self.notify("item/reasoning/summaryPartAdded", itemId="rs-1", summaryIndex=1, **ids)
            self.notify("item/reasoning/summaryTextDelta", itemId="rs-1", delta="**Deciding**", summaryIndex=1, **ids)
            self.notify("item/completed", item={"type": "reasoning", "id": "rs-1", "content": [],
                                                "summary": ["**Looking at the picture**", "**Deciding**"]}, **ids)
            self.notify("item/started", item={"type": "reasoning", "id": "rs-2", "summary": [], "content": []}, **ids)
            self.notify("item/reasoning/summaryTextDelta", itemId="rs-2", summaryIndex=0,
                        delta="**Checking the plan**\n\nThe plan holds.", **ids)
            self.notify("item/completed", item={"type": "reasoning", "id": "rs-2", "content": [],
                                                "summary": ["**Checking the plan**\n\nThe plan holds."]}, **ids)
            # ... and one whose summary only comes with the finished item
            self.notify("item/started", item={"type": "reasoning", "id": "rs-3", "summary": [], "content": []}, **ids)
            self.notify("item/completed", item={"type": "reasoning", "id": "rs-3", "content": [],
                                                "summary": ["**Weighing it**", "**Settling**"]}, **ids)
            self.notify("item/started", item={"type": "agentMessage", "id": "msg-0", "text": "", "phase": "commentary"}, **ids)
            self.notify("item/agentMessage/delta", itemId="msg-0", delta="I am working on it.", **ids)
            self.notify("item/completed", item={"type": "agentMessage", "id": "msg-0", "text": "I am working on it.",
                                                "phase": "commentary"}, **ids)
        if what.get("empty"):
            self.complete(turn, "completed")
            return
        self.notify("item/started", item={"type": "agentMessage", "id": "msg-1", "text": "", "phase": "final_answer"}, **ids)
        for i in range(0, len(text), 40):
            if what.get("exit") and i >= 40:
                sys.stdout.flush()
                os._exit(3)
            self.notify("item/agentMessage/delta", itemId="msg-1", delta=text[i:i + 40], **ids)
        self.notify("item/completed", item={"type": "agentMessage", "id": "msg-1", "text": text, "phase": "final_answer"}, **ids)
        thread["messages"].append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        chars = len(thread["system"]) + sum(len(p.get("text", "")) for m in thread["messages"] for p in m["content"])
        images = sum(1 for m in thread["messages"] for p in m["content"] if p.get("type") == "image_url")
        tokens = chars // 4 + images * 1400
        last = {"inputTokens": tokens, "cachedInputTokens": thread["last_input"], "outputTokens": len(text) // 4 + 20,
                "reasoningOutputTokens": len(reasoning) // 4, "totalTokens": tokens + len(text) // 4 + 20}
        thread["last_input"] = tokens
        self.notify("thread/tokenUsage/updated", tokenUsage={"last": last, "total": last, "modelContextWindow": 258400}, **ids)
        self.notify("account/rateLimits/updated", rateLimits={"primary": {"usedPercent": 13 + turn["index"]}})
        self.complete(turn, "completed")

    def paint(self, turn: dict, request: str) -> None:
        """A turn of a thread that makes pictures: one image generation, then the word READY."""
        what, thread_id, turn_id = turn["what"], turn["thread"], turn["turn"]
        ids = {"threadId": thread_id, "turnId": turn_id}
        item = {"type": "imageGeneration", "id": "ig-" + uuid.uuid4().hex[:12], "status": "in_progress",
                "revisedPrompt": None, "result": "", "failure": None, "generationId": None}
        if what.get("error"):
            error = {"message": what.get("message") or "scripted failure", "codexErrorInfo": what["error"],
                     "additionalDetails": None}
            self.notify("error", error=error, willRetry=False, **ids)
            self.complete(turn, "failed", error)
            return
        said = "READY"
        if what.get("refuse"):
            said = str(what["refuse"])
        else:
            self.notify("item/started", item=item, **ids)
            if what.get("hang"):
                self.waiting = turn
                return
            if what.get("limit"):
                item = dict(item, status="failed", failure={"type": "usageLimitExceeded", "limitId": "images",
                                                            "resetsAt": "2030-01-01T00:00:00Z"})
                said = "The image limit is reached."
            else:
                seed = colour_of(request, str(what.get("colour") or ""))
                data = png(tuple(int(seed[i:i + 2], 16) for i in (0, 2, 4)))
                item = dict(item, status="completed", generationId=str(uuid.uuid4()),
                            revisedPrompt="Use case: stylized-concept. " + " ".join(request.split())[:160],
                            result="" if what.get("file_only") else base64.b64encode(data).decode("ascii"))
                home = os.environ.get("CODEX_HOME")
                if home:                    # where Codex keeps what it made - never in anybody's real Codex folder
                    folder = os.path.join(home, "generated_images", thread_id)
                    os.makedirs(folder, exist_ok=True)
                    item["savedPath"] = os.path.join(folder, item["id"] + ".png")
                    with open(item["savedPath"], "wb") as fh:
                        fh.write(data)
            self.notify("item/completed", item=item, **ids)
        self.notify("item/started", item={"type": "agentMessage", "id": "msg-1", "text": "", "phase": "final_answer"}, **ids)
        self.notify("item/completed", item={"type": "agentMessage", "id": "msg-1", "text": said, "phase": "final_answer"}, **ids)
        used = {"inputTokens": 9000 + len(request) // 4, "cachedInputTokens": 0, "outputTokens": 170,
                "reasoningOutputTokens": 60, "totalTokens": 9170 + len(request) // 4}
        self.notify("thread/tokenUsage/updated", tokenUsage={"last": used, "total": used, "modelContextWindow": 258400}, **ids)
        self.complete(turn, "completed")

    def complete(self, turn: dict, status: str, error: dict | None = None) -> None:
        self.notify("turn/completed", threadId=turn["thread"], turn={"id": turn["turn"], "status": status, "error": error})


def main() -> int:
    if "--version" in sys.argv:
        print(f"codex-cli {VERSION}")
        return 0
    if "app-server" not in sys.argv:
        print("fake codex: only `app-server` and `--version` exist", file=sys.stderr)
        return 2
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")      # the protocol is UTF-8, whatever the console is
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    fake = Fake()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if isinstance(msg, dict):
            fake.handle(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
