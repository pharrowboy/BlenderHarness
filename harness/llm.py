"""OpenAI-compatible chat client tuned for local model servers.

Talks plain HTTP + SSE (no SDK) so it can cope with the quirks of llama.cpp,
LM Studio, Ollama, vLLM and friends: reasoning in `reasoning_content` /
`reasoning` / inline <think> tags, optional usage chunks, servers that reject
unknown request fields, and replies that never stop.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, TypeVar
from urllib.parse import urlsplit

import httpx

DeltaCallback = Callable[[str, str], None]  # (kind: "reasoning" | "content", text)
WaitCallback = Callable[["LLMError", float, float], None]  # (what went wrong, seconds until the next try, seconds waited)
T = TypeVar("T")


@dataclass
class LLMConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = ""
    model: str = ""
    temperature: float | None = 0.6
    top_p: float | None = None
    max_tokens: int = 0              # 0 = let the server decide
    reasoning_effort: str = ""       # passed through verbatim when set (e.g. "low", "high", "off")
    extra_body: dict = field(default_factory=dict)   # merged into every request (server-specific knobs)
    timeout: float = 900.0           # seconds of silence tolerated (prompt processing can be slow)
    max_turn_seconds: float = 1800.0
    max_reply_chars: int = 160_000
    retries: int = 2                 # extra tries after an error of the server itself (HTTP 5xx)
    patience: float = 90.0           # seconds to keep trying while the server cannot be reached (down, restarting)
    busy_patience: float = 600.0     # ... and while it answers "503 unavailable" (loading its model, no free slot)

    def public(self) -> dict:
        d = asdict(self)
        d["api_key"] = "***" if self.api_key else ""
        return d


class LLMError(Exception):
    """kind: connection | timeout | auth | context | vision | http | protocol | aborted | limit | model | image"""

    def __init__(self, message: str, kind: str = "http", status: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.partial = False             # part of the reply had already arrived when this happened
        self.retry = False               # Codex: a failure of OpenAI's side that is worth another try
        self.code: Any = ""              # Codex: its own name for the error


@dataclass
class LLMResult:
    content: str
    reasoning: str
    finish_reason: str | None
    usage: dict
    seconds: float
    first_token_seconds: float | None
    tokens_per_second: float | None
    model: str
    truncated: bool = False


def normalize_base_url(url: str) -> str:
    """Accept 'host:port', 'host:port/v1', or a pasted full endpoint URL."""
    u = (url or "").strip()
    if not u:
        raise LLMError("No API base URL is configured.", kind="connection")
    if "://" not in u:
        u = "http://" + u
    u = u.rstrip("/")
    for suffix in ("/chat/completions", "/completions", "/models"):
        if u.endswith(suffix):
            u = u[: -len(suffix)]
    if urlsplit(u).path in ("", "/"):
        u += "/v1"
    return u


class ThinkSplitter:
    """Separates inline <think>...</think> reasoning from content across chunk boundaries."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.in_think = False
        self.buf = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while self.buf:
            tag = self.CLOSE if self.in_think else self.OPEN
            kind = "reasoning" if self.in_think else "content"
            i = self.buf.find(tag)
            if i >= 0:
                if i:
                    out.append((kind, self.buf[:i]))
                self.buf = self.buf[i + len(tag):]
                self.in_think = not self.in_think
                continue
            keep = 0
            for k in range(min(len(tag) - 1, len(self.buf)), 0, -1):
                if tag.startswith(self.buf[-k:]):
                    keep = k
                    break
            emit = self.buf[: len(self.buf) - keep]
            if emit:
                out.append((kind, emit))
            self.buf = self.buf[len(self.buf) - keep:]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        rest, self.buf = self.buf, ""
        return [("reasoning" if self.in_think else "content", rest)] if rest else []


def _error_from_response(status: int, text: str) -> LLMError:
    message = text.strip()[:1500]
    try:
        data = json.loads(text)
        err = data.get("error", data) if isinstance(data, dict) else data
        if isinstance(err, dict):
            message = str(err.get("message") or err.get("detail") or err)[:1500]
        elif isinstance(err, str):
            message = err[:1500]
    except (ValueError, AttributeError):
        pass
    low = message.lower()
    if status in (401, 403):
        return LLMError(f"The model server rejected the API key ({status}): {message}", "auth", status)
    if "context" in low and any(w in low for w in ("exceed", "too long", "too large", "maximum", "overflow", "available")):
        return LLMError(f"The conversation no longer fits the model's context window: {message}", "context", status)
    if any(w in low for w in ("image", "multimodal", "mmproj", "vision")) and any(
            w in low for w in ("not support", "unsupported", "no mmproj", "cannot", "does not", "invalid")):
        return LLMError(f"The model server did not accept image input - load a vision model (with its projector): {message}",
                        "vision", status)
    return LLMError(f"Model server error {status}: {message}", "http", status)


class LLMClient:
    takes_files = False          # pictures travel inside the request, as data URLs

    def __init__(self, config: LLMConfig):
        self.config = config
        self.base_url = normalize_base_url(config.base_url)
        self._sleep = asyncio.sleep          # both are replaced in the tests
        self._clock = time.monotonic

    def where(self) -> str:
        """One line about what answers: for logs."""
        return self.base_url

    async def close(self) -> None:
        """Nothing is kept open between requests."""

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    async def _patiently(self, call: Callable[[], Awaitable[T]], on_wait: WaitCallback | None = None) -> T:
        """Run `call()`, and again while the server is away or stumbles.

        A local model server is often just restarting, or still loading its model. A server that cannot be
        reached is tried again for `patience` seconds, one that answers "503 unavailable" for `busy_patience`
        seconds. A reply that breaks off half-way is thrown away and asked for again, and any other error of
        the server itself (5xx) is tried again - both `retries` times. A server that accepted the request and
        then stays silent for the whole request timeout is not asked again: that would only queue a second
        request behind the first. `on_wait` is told before every wait; `exc.partial` says that a part of
        the reply had already been handed out.
        """
        cfg = self.config
        away_since: float | None = None      # when the server stopped answering
        tries = errors = broken = 0
        while True:
            try:
                return await call()
            except LLMError as exc:
                now = self._clock()
                if exc.partial or away_since is None:
                    away_since, tries = now, 0           # it had been answering until now
                tries += 1
                pause = min(15.0, 2.0 * tries)
                waited = now - away_since
                if exc.kind == "connection" or (exc.kind == "http" and exc.status in (502, 503)):
                    if exc.partial:
                        broken += 1
                        if broken > cfg.retries:
                            raise
                    if waited + pause > (cfg.busy_patience if exc.status == 503 else cfg.patience):
                        if tries == 1:
                            raise
                        late = LLMError(f"{exc} - gave up after {waited:.0f} s", exc.kind, exc.status)
                        late.partial = exc.partial
                        raise late from exc
                elif exc.kind == "http" and exc.status is not None and exc.status >= 500 and exc.status != 501:
                    errors += 1
                    if errors > cfg.retries:
                        raise
                else:
                    raise
                if on_wait is not None:
                    on_wait(exc, pause, waited)
                await self._sleep(pause)

    async def list_models(self, timeout: float = 8.0, patient: bool = False,
                          on_wait: WaitCallback | None = None) -> list[dict[str, Any]]:
        """Models offered by the server, with vision/context hints when the server exposes them.

        With `patient`, a server that is away is waited for as in chat(); without, the answer comes at once.
        """
        if not patient:
            return await self._models(timeout)
        return await self._patiently(lambda: self._models(timeout), on_wait)

    async def _models(self, timeout: float) -> list[dict[str, Any]]:
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.get(self.base_url + "/models", headers=self._headers())
        except httpx.HTTPError as exc:
            raise LLMError(f"Cannot reach {self.base_url}: {str(exc) or type(exc).__name__}", "connection") from exc
        if resp.status_code != 200:
            raise _error_from_response(resp.status_code, resp.text)
        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMError("The server's /models reply is not JSON.", "protocol") from exc
        out: dict[str, dict[str, Any]] = {}
        entries = data.get("data") if isinstance(data, dict) else data
        for item in entries or []:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            mid = str(item["id"])
            arch = item.get("architecture") if isinstance(item.get("architecture"), dict) else {}
            meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            mods = arch.get("input_modalities")
            vision = ("image" in mods) if isinstance(mods, list) else None
            if vision is None and isinstance(item.get("capabilities"), list):
                caps = [str(c).lower() for c in item["capabilities"]]
                vision = any(c in ("vision", "multimodal", "image") for c in caps) or None
            lowered = mid.lower()
            embedding = any(k in lowered for k in ("embed", "rerank", "bge-", "e5-")) or item.get("type") == "embeddings"
            out[mid] = {"id": mid, "vision": vision, "context": meta.get("n_ctx") or item.get("context_length")
                        or item.get("max_context_length") or item.get("loaded_context_length"),
                        "embedding": bool(embedding)}
        for item in (data.get("models") if isinstance(data, dict) else None) or []:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or item.get("name") or item.get("model") or "")
            if not mid:
                continue
            entry = out.setdefault(mid, {"id": mid, "vision": None, "context": None, "embedding": False})
            caps = [str(c).lower() for c in item.get("capabilities") or []]
            if entry["vision"] is None and caps:
                entry["vision"] = any(c in ("vision", "multimodal", "image") for c in caps) or None
        return list(out.values())

    def _body(self, messages: list[dict], stream_usage: bool, overrides: dict | None = None) -> dict:
        cfg = self.config
        body: dict[str, Any] = {"model": cfg.model, "messages": messages, "stream": True}
        if stream_usage:
            body["stream_options"] = {"include_usage": True}
        if cfg.temperature is not None:
            body["temperature"] = cfg.temperature
        if cfg.top_p is not None:
            body["top_p"] = cfg.top_p
        if cfg.max_tokens and cfg.max_tokens > 0:
            body["max_tokens"] = int(cfg.max_tokens)
        if cfg.reasoning_effort:
            body["reasoning_effort"] = cfg.reasoning_effort
        body.update(cfg.extra_body or {})
        body.update(overrides or {})
        return body

    async def chat(self, messages: list[dict], on_delta: DeltaCallback | None = None,
                   overrides: dict | None = None, on_wait: WaitCallback | None = None) -> LLMResult:
        """Stream one assistant reply. While the server is away, or when the reply breaks off, it is asked for
        again (see _patiently): `on_wait` is told before every such wait, and what `on_delta` got until then
        is void when its `exc.partial` is set."""
        if not self.config.model:
            raise LLMError("No model is selected.", "connection")
        usage_chunk = True

        async def once() -> LLMResult:
            nonlocal usage_chunk
            try:
                return await self._stream(self._body(messages, usage_chunk, overrides), on_delta)
            except LLMError as exc:
                low = str(exc).lower()
                if usage_chunk and exc.status in (400, 422) and any(word in low for word in (
                        "stream_options", "include_usage", "unknown", "extra", "unrecognized", "not permitted")):
                    usage_chunk = False          # this server does not know the request for a usage chunk
                    return await self._stream(self._body(messages, False, overrides), on_delta)
                raise

        return await self._patiently(once, on_wait)

    async def _stream(self, body: dict, on_delta: DeltaCallback | None) -> LLMResult:
        cfg = self.config
        started = time.monotonic()
        first: float | None = None
        content: list[str] = []
        reasoning: list[str] = []
        total_chars = 0
        finish: str | None = None
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        model = cfg.model
        splitter = ThinkSplitter()
        truncated = False
        got_any = False
        last_line, repeats = "", 0
        line_buf = ""

        def emit(kind: str, text: str) -> None:
            nonlocal total_chars
            if not text:
                return
            (reasoning if kind == "reasoning" else content).append(text)
            total_chars += len(text)
            if on_delta is not None:
                on_delta(kind, text)

        timeout = httpx.Timeout(connect=15.0, read=cfg.timeout, write=120.0, pool=15.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", self.base_url + "/chat/completions", headers=self._headers(),
                                         json=body) as resp:
                    if resp.status_code != 200:
                        text = (await resp.aread()).decode("utf-8", errors="replace")
                        raise _error_from_response(resp.status_code, text)
                    ctype = resp.headers.get("content-type", "")
                    if "text/event-stream" not in ctype and "application/json" in ctype:
                        # server ignored stream=true and answered in one piece
                        data = json.loads((await resp.aread()).decode("utf-8", errors="replace"))
                        msg = (data.get("choices") or [{}])[0].get("message") or {}
                        emit("reasoning", str(msg.get("reasoning_content") or msg.get("reasoning") or ""))
                        for kind, text in splitter.feed(str(msg.get("content") or "")) + splitter.flush():
                            emit(kind, text)
                        finish = (data.get("choices") or [{}])[0].get("finish_reason")
                        usage = data.get("usage") or {}
                        timings = data.get("timings") or {}
                    else:
                        async for line in resp.aiter_lines():
                            if not line or line.startswith(":"):
                                continue
                            if not line.startswith("data:"):
                                continue
                            payload = line[5:].strip()
                            if payload == "[DONE]":
                                break
                            try:
                                chunk = json.loads(payload)
                            except ValueError:
                                continue
                            if isinstance(chunk, dict) and chunk.get("error"):
                                err = chunk["error"]
                                failure = _error_from_response(500, json.dumps(err) if not isinstance(err, str) else err)
                                failure.partial = got_any
                                raise failure
                            got_any = True
                            if chunk.get("usage"):
                                usage = chunk["usage"]
                            if chunk.get("timings"):
                                timings = chunk["timings"]
                            model = chunk.get("model") or model
                            for choice in chunk.get("choices") or []:
                                delta = choice.get("delta") or {}
                                r = delta.get("reasoning_content") or delta.get("reasoning")
                                if isinstance(r, str) and r:
                                    if first is None:
                                        first = time.monotonic() - started
                                    emit("reasoning", r)
                                c = delta.get("content")
                                if isinstance(c, str) and c:
                                    if first is None:
                                        first = time.monotonic() - started
                                    for kind, text in splitter.feed(c):
                                        emit(kind, text)
                                    # runaway guard: the same line repeated over and over
                                    line_buf += c
                                    while "\n" in line_buf:
                                        ln, line_buf = line_buf.split("\n", 1)
                                        ln = ln.strip()
                                        if ln and ln == last_line:
                                            repeats += 1
                                        elif ln:
                                            last_line, repeats = ln, 0
                                if choice.get("finish_reason"):
                                    finish = choice["finish_reason"]
                            if total_chars > cfg.max_reply_chars or repeats > 80 or \
                                    time.monotonic() - started > cfg.max_turn_seconds:
                                truncated = True
                                finish = "length"
                                break
                        for kind, text in splitter.flush():
                            emit(kind, text)
        except httpx.TimeoutException as exc:
            # no connection at all is a server that is away; one that took the request and went silent is stuck
            err = LLMError(f"The model server at {self.base_url} stopped responding ({type(exc).__name__}).",
                           "connection" if isinstance(exc, httpx.ConnectTimeout) else "timeout")
            err.partial = got_any
            raise err from exc
        except httpx.HTTPError as exc:
            what = str(exc) or type(exc).__name__
            err = LLMError(f"The reply from {self.base_url} broke off ({what})" if got_any
                           else f"Connection to {self.base_url} failed: {what}", "connection")
            err.partial = got_any
            raise err from exc

        text = "".join(content)
        think = "".join(reasoning)
        if "</think>" in text and "<think>" not in text:
            # template pre-filled the opening tag: everything before the close tag was reasoning
            head, _, tail = text.partition("</think>")
            think = (think + "\n" + head).strip()
            text = tail
        seconds = time.monotonic() - started
        tps = timings.get("predicted_per_second")
        completion = usage.get("completion_tokens")
        if not tps and completion and first is not None and seconds - first > 0.2:
            tps = completion / (seconds - first)
        return LLMResult(content=text.strip(), reasoning=think.strip(), finish_reason=finish, usage={
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": completion,
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", timings.get("cache_n")),
        }, seconds=round(seconds, 2), first_token_seconds=round(first, 2) if first is not None else None,
            tokens_per_second=round(float(tps), 1) if tps else None, model=model, truncated=truncated)
