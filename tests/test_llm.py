"""The model client and a server that is away: down, restarting, or still loading its model."""
from __future__ import annotations

import json

import httpx
import pytest

from harness import llm
from harness.llm import LLMClient, LLMConfig, LLMError

BASE = "http://model.test/v1"
REAL_CLIENT = httpx.AsyncClient
MODELS = {"object": "list", "data": [{"id": "vlm", "architecture": {"input_modalities": ["text", "image"]}}]}
LOADING = {"error": {"message": "Loading model", "type": "unavailable_error", "code": 503}}


def reply(text: str = "hello") -> httpx.Response:
    chunks = [{"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]},
              {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def refused(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("All connection attempts failed", request=request)


def breaks_off(request: httpx.Request) -> httpx.Response:
    """A reply that begins and then loses its connection."""
    async def body():
        yield b'data: {"choices": [{"index": 0, "delta": {"content": "The seat"}}]}\n\n'
        raise httpx.ReadError("")

    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())


def in_stream_error(message: str):
    body = 'data: {"choices": [{"index": 0, "delta": {"content": "The"}}]}\n\n' \
           + "data: " + json.dumps({"error": {"message": message}}) + "\n\n"
    return lambda request: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


class Server:
    """Plays a list of answers, one per request; the last one is repeated for ever."""

    def __init__(self, monkeypatch, *answers):
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []
        monkeypatch.setattr(llm.httpx, "AsyncClient",
                            lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(self.handle), **kw))

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers[min(len(self.requests), len(self.answers)) - 1]
        return answer(request) if callable(answer) else answer


class Patient:
    """A client whose waits take no time: the clock jumps ahead instead."""

    def __init__(self, **config):
        self.client = LLMClient(LLMConfig(base_url=BASE, model="vlm", **config))
        self.now = 1000.0
        self.pauses: list[float] = []
        self.told: list[tuple[str, float, float]] = []
        self.void: list[bool] = []           # per wait: was a part of the reply already handed out?
        self.seen: list[str] = []
        self.client._clock = lambda: self.now
        self.client._sleep = self.sleep

    async def sleep(self, seconds: float) -> None:
        self.pauses.append(seconds)
        self.now += seconds

    def on_wait(self, exc: LLMError, pause: float, waited: float) -> None:
        self.told.append((str(exc), pause, waited))
        self.void.append(exc.partial)

    def chat(self):
        return self.client.chat([{"role": "user", "content": "hi"}], on_wait=self.on_wait,
                                on_delta=lambda kind, text: self.seen.append(text))


def test_a_server_that_is_away_is_waited_for(monkeypatch, run):
    server = Server(monkeypatch, refused, refused, refused, httpx.Response(503, json=LOADING), reply("hello"))
    p = Patient()
    result = run(p.chat())
    assert result.content == "hello" and len(server.requests) == 5
    assert p.pauses == [2.0, 4.0, 6.0, 8.0], "it waits a little longer every time"
    assert [t[1:] for t in p.told] == [(2.0, 0.0), (4.0, 2.0), (6.0, 6.0), (8.0, 12.0)], "the job is told before every wait"
    assert "All connection attempts failed" in p.told[0][0] and "Loading model" in p.told[3][0]


def test_it_gives_up_when_the_server_stays_away(monkeypatch, run):
    server = Server(monkeypatch, refused)
    p = Patient()
    with pytest.raises(LLMError) as failure:
        run(p.chat())
    assert failure.value.kind == "connection"
    assert "All connection attempts failed" in str(failure.value) and "gave up after 86 s" in str(failure.value)
    assert sum(p.pauses) == 86.0 and max(p.pauses) == 15.0 and len(server.requests) == 10
    assert sum(p.pauses) <= p.client.config.patience


def test_a_server_that_says_unavailable_gets_more_time(monkeypatch, run):
    """llama.cpp answers 503 while it loads the model - that can take minutes for a large one."""
    Server(monkeypatch, httpx.Response(503, json=LOADING))
    p = Patient()
    with pytest.raises(LLMError) as failure:
        run(p.chat())
    assert failure.value.status == 503 and "Loading model" in str(failure.value)
    assert p.client.config.patience < sum(p.pauses) <= p.client.config.busy_patience


def test_a_bad_gateway_counts_as_away(monkeypatch, run):
    server = Server(monkeypatch, httpx.Response(502, text="Bad Gateway"), reply("there"))
    p = Patient()
    assert run(p.chat()).content == "there" and len(server.requests) == 2 and p.pauses == [2.0]


def test_other_server_errors_are_tried_three_times(monkeypatch, run):
    server = Server(monkeypatch, httpx.Response(500, json={"error": {"message": "template error"}}))
    p = Patient()
    with pytest.raises(LLMError) as failure:
        run(p.chat())
    assert failure.value.status == 500 and "gave up" not in str(failure.value)
    assert len(server.requests) == 3 and p.pauses == [2.0, 4.0]


@pytest.mark.parametrize("status, kind", [(400, "http"), (401, "auth"), (404, "http"), (501, "http")])
def test_a_request_the_server_rejects_is_not_repeated(monkeypatch, run, status, kind):
    server = Server(monkeypatch, httpx.Response(status, json={"error": {"message": "no"}}))
    p = Patient()
    with pytest.raises(LLMError) as failure:
        run(p.chat())
    assert failure.value.kind == kind and failure.value.status == status
    assert len(server.requests) == 1 and p.pauses == [] and p.told == []


def test_a_reply_that_breaks_off_is_asked_for_again(monkeypatch, run):
    """The server dies while it writes - the likeliest moment, because writing is what it does most of the time."""
    server = Server(monkeypatch, breaks_off, refused, reply("The seat is done."))
    p = Patient()
    result = run(p.chat())
    assert result.content == "The seat is done.", "the half reply is not glued to the whole one"
    assert len(server.requests) == 3 and p.pauses == [2.0, 4.0]
    assert p.void == [True, False], "the listener is told that what it got is void"
    assert "broke off (ReadError)" in p.told[0][0] and p.seen == ["The seat", "The seat is done."]


def test_a_reply_is_asked_for_again_twice_at_most(monkeypatch, run):
    """Something cuts every reply (a proxy with a short timeout, a server that runs out of memory)."""
    server = Server(monkeypatch, breaks_off)
    p = Patient()
    with pytest.raises(LLMError) as failure:
        run(p.chat())
    assert failure.value.kind == "connection" and failure.value.partial and "broke off" in str(failure.value)
    assert len(server.requests) == 3 and p.pauses == [2.0, 2.0] and p.void == [True, True]


def test_the_wait_starts_anew_after_a_reply_that_had_begun(monkeypatch, run):
    server = Server(monkeypatch, refused, refused, refused, breaks_off, refused, reply("done"))
    p = Patient()
    assert run(p.chat()).content == "done" and len(server.requests) == 6
    assert p.pauses == [2.0, 4.0, 6.0, 2.0, 4.0]
    assert [t[2] for t in p.told] == [0.0, 2.0, 6.0, 0.0, 2.0], "the outage is timed from the last sign of life"


def test_a_silent_server_is_not_asked_again(monkeypatch, run):
    """No answer within the request timeout: the request may still be running there - a second one would queue."""
    def silent(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    server = Server(monkeypatch, silent)
    p = Patient()
    with pytest.raises(LLMError) as failure:
        run(p.chat())
    assert failure.value.kind == "timeout" and "stopped responding (ReadTimeout)" in str(failure.value)
    assert len(server.requests) == 1 and p.pauses == []


def test_a_host_that_does_not_take_the_connection_counts_as_away(monkeypatch, run):
    def no_route(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    server = Server(monkeypatch, no_route, reply("up"))
    p = Patient()
    assert run(p.chat()).content == "up" and len(server.requests) == 2 and p.pauses == [2.0]


def test_an_error_inside_the_stream_is_tried_again_unless_asking_again_cannot_help(monkeypatch, run):
    server = Server(monkeypatch, in_stream_error("slot failed"), reply("fine"))
    p = Patient()
    assert run(p.chat()).content == "fine" and len(server.requests) == 2 and p.void == [True]

    full = Server(monkeypatch, in_stream_error("the request exceeds the available context size"))
    q = Patient()
    with pytest.raises(LLMError) as failure:
        run(q.chat())
    assert failure.value.kind == "context" and len(full.requests) == 1 and q.pauses == []


def test_the_usage_chunk_is_not_asked_for_when_the_server_rejects_it(monkeypatch, run):
    server = Server(monkeypatch, httpx.Response(400, json={"error": {"message": "Unknown field: stream_options"}}),
                    reply("fine"))
    p = Patient()
    assert run(p.chat()).content == "fine" and p.pauses == []
    first, second = (json.loads(r.content) for r in server.requests)
    assert "stream_options" in first and "stream_options" not in second


def test_models_are_listed_at_once_unless_asked_to_wait(monkeypatch, run):
    server = Server(monkeypatch, refused, refused, httpx.Response(200, json=MODELS))
    p = Patient()
    with pytest.raises(LLMError) as failure:
        run(p.client.list_models())
    assert failure.value.kind == "connection" and "Cannot reach" in str(failure.value)
    assert len(server.requests) == 1 and p.pauses == [], "the status check of the web UI must answer at once"

    found = run(p.client.list_models(patient=True, on_wait=p.on_wait))
    assert [m["id"] for m in found] == ["vlm"] and found[0]["vision"] is True
    assert len(server.requests) == 3 and p.pauses == [2.0] and len(p.told) == 1
