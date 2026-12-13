"""A scripted OpenAI-compatible "vision model" for tests and UI development.

It plays a fixed modeling session (blueprint -> OK -> four steps with one
spatial bug and one Python error on the way -> DONE -> a detail pass in which
it first forgets a colour patch that it built as a solid, is reminded, and
makes it flush -> DONE) so the whole harness can be exercised without a real
model. Its blueprint plans six steps and says what the parts are made of;
with "plan-short" in the notes it plans two and asks for more as it goes;
with "with-texture" in the notes it asks for a generated texture in its
colour pass, when the harness offers them:

    python tests/mock_llm.py --port 8099
    python -m harness run some.png --base-url http://127.0.0.1:8099/v1
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

BLUEPRINT = {
    "subject": "wooden chair",
    "summary": "A simple four-legged chair with a tall backrest, slightly chunky.",
    "view": {"azimuth": 32, "elevation": 18},
    "subject_bbox": [22, 12, 80, 90],
    "symmetry": "x",
    "dimensions": [0.46, 0.46, 0.95],
    "steps": 6,
    "palette": ["#9C6B3F", "#7B4A22", "#C0392B"],
    "parts": [
        {"name": "seat", "shape": "box", "size": [0.46, 0.44, 0.05], "center": [0, 0, 0.475], "color": "#9C6B3F",
         "material": "wood"},
        {"name": "leg_front", "shape": "box", "size": [0.05, 0.05, 0.45], "center": [0.19, -0.18, 0.225],
         "color": "#7B4A22", "material": "wood", "mirror_x": True},
        {"name": "leg_back", "shape": "box", "size": [0.05, 0.05, 0.45], "center": [0.19, 0.18, 0.225],
         "color": "#7B4A22", "material": "wood", "mirror_x": True},
        {"name": "backrest", "shape": "box", "size": [0.46, 0.05, 0.45], "center": [0, 0.195, 0.725],
         "color": "#9C6B3F", "material": "wooden", "note": "slightly tapered towards the top"},
        {"name": "cushion", "shape": "sphere", "size": [0.36, 0.34, 0.07], "center": [0, -0.02, 0.535],
         "color": "#C0392B", "material": "fabric"},
        {"name": "back_label", "shape": "patch", "on": "backrest", "size": [0.2, 0.01, 0.12], "center": [0, 0.17, 0.76],
         "color": "#F2E3B3", "note": "oval painted on the front of the backrest"},
    ],
    "details": ["a button in the middle of the cushion"],
}

STEPS = [
    ("The big masses first: the seat at z 0.45-0.50 and the four legs under its corners.",
     """seat = hh.box('seat', size=(0.46, 0.44, 0.05), at=(0, 0, 0.45), anchor='bottom', color='#9C6B3F')
hh.beam('leg_front_R', (0.19, -0.18, 0), (0.19, -0.18, 0.45), width=0.05, color='#7B4A22')
hh.beam('leg_back_R', (0.19, 0.18, 0), (0.19, 0.18, 0.45), width=0.05, color='#7B4A22')
hh.mirror('leg_front_R')
hh.mirror('leg_back_R')
print(hh.bounds().size)"""),
    ("Now the backrest on the rear edge of the seat, and the cushion.",
     """back = hh.box('backrest', size=(0.46, 0.05, 0.45), color='#9C6B3F')
hh.place_on(back, 'seat', 'top', offset=(0, 0.195, 0))
hh.taper(back, top=0.85)
hh.sphere('cushion', size=(0.36, 0.34, 0.07), at=(0, -0.02, 0.62), color='#C0392B')
hh.sphere('back_label', size=(0.2, 0.03, 0.12), at=(0, 0.168, 0.76), color='#F2E3B3')"""),
    ("The report says the cushion floats 0.05 m above the seat. I will rest it on the seat and sink it in a little.",
     """hh.place_on('cushon', 'seat', 'top', gap=-0.012, align='keep')"""),
    ("Colour pass: a darker-to-lighter gradient on the wood and a softer cushion.",
     """for name in ('seat', 'backrest'):
    hh.gradient(name, '#7B4A22', '#B98552')
hh.paint('cushion', '#C0392B', roughness=0.85)
hh.bevel('seat', 0.008)"""),
]
FIXES = {2: """hh.place_on('cushion', 'seat', 'top', gap=-0.012, align='keep')"""}
# the colour pass of a model that asks for a generated texture (see GENERATED TEXTURES in the system prompt)
TEXTURED = ("Colour pass: the cushion is a checked cloth - a pattern, so I ask for a texture. A gradient on the wood.",
            "TEXTURE cushion_cloth: red and cream checked cotton cloth, #C0392B and #F2E3B3",
            """for name in ('seat', 'backrest'):
    hh.gradient(name, '#7B4A22', '#B98552')
hh.paint('cushion', 'cushion_cloth', roughness=0.85)
hh.texture(None, 'cushion_cloth', size=0.09)
hh.bevel('seat', 0.008)""")
DETAIL = ("The close-ups show the cushion has no button. It is a painted dot, so it goes on as a flush colour area.",
          """hh.patch('cushion', '#F6C445', at='top', size=0.07)""")
FLUSH = ("Right - the label on the backrest is paint, not a solid.",
         """hh.inlay('back_label', 'backrest')""")
FOLLOWUP = ("The user wants a change; applying it to the cushion.",
            """hh.paint('cushion', '#2E6FD9', roughness=0.8)
hh.scale('cushion', (1.0, 1.0, 1.4))
hh.place_on('cushion', 'seat', 'top', gap=-0.012, align='keep')""")


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text")


def choose_reply(messages: list[dict]) -> tuple[str, str]:
    """(reasoning, content) for the next assistant turn."""
    last_user = next((_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"), "")
    if "SPATIAL BLUEPRINT" in last_user and "STEP 0" in last_user:
        plan = dict(BLUEPRINT, steps=2) if "plan-short" in last_user else BLUEPRINT
        return ("The image shows a chair seen from the front right. I measure it on the grid: the seat sits at about "
                "half the height; the backrest takes the upper half.",
                "```json\n" + json.dumps(plan, indent=1) + "\n```")
    if "BLOCKOUT" in last_user:
        return ("Tile 2 shows the same sides as the reference and the proportions agree.", "OK")
    if "FINAL CHECK" in last_user:
        return ("Silhouette, parts and colours match the reference.", "The model matches the reference.\n\nDONE")
    if "Before finishing: your blueprint planned" in last_user:
        return ("", f"{FLUSH[0]}\n\n```python\n{FLUSH[1]}\n```")
    if "DETAIL PASS. " in last_user:
        return ("Comparing the close-up pairs A, B and C.", f"{DETAIL[0]}\n\n```python\n{DETAIL[1]}\n```")
    if "Not finished yet" in last_user:
        return ("", "DONE")
    if "REQUEST FROM THE USER" in last_user:
        return ("", f"{FOLLOWUP[0]}\n\n```python\n{FOLLOWUP[1]}\n```")
    failed = re.search(r"STEP (\d+) FAILED", last_user)
    if failed:
        index = int(failed.group(1)) - 1
        code = FIXES.get(index, STEPS[min(index, len(STEPS) - 1)][1])
        return ("The name was misspelled.", f"The object name was wrong; corrected.\n\n```python\n{code}\n```")
    done = [int(n) for n in re.findall(r"STEP (\d+) RESULT: ok", "\n".join(_text(m.get("content")) for m in messages
                                                                              if m.get("role") == "user"))]
    index = max(done) if done else 0
    if any("REQUEST FROM THE USER" in _text(m.get("content")) for m in messages) or index >= len(STEPS):
        return ("", "DONE")
    reasoning, code = STEPS[index]
    # told that its planned steps are running out while there is still work to do, it asks for more
    more = "MORE STEPS: 2\n\n" if "add the line MORE STEPS: n" in last_user else ""
    everything = "\n".join(_text(m.get("content")) for m in messages)
    if index == 3 and "with-texture" in everything and "GENERATED TEXTURES" in everything:
        reasoning, wanted, code = TEXTURED
        return (f"Thinking about step {index + 1}. " + reasoning, f"{more}{reasoning}\n{wanted}\n\n```python\n{code}\n```")
    return (f"Thinking about step {index + 1}. " + reasoning, f"{more}{reasoning}\n\n```python\n{code}\n```")


def create_app(delay: float = 0.01) -> FastAPI:
    app = FastAPI()
    app.state.requests = []
    app.state.auth = []          # the Authorization header of every request, for the key-handling tests
    app.state.break_replies = 0  # so many of the next replies break off in the middle (the connection is lost)

    @app.get("/v1/models")
    async def models(request: Request):
        app.state.auth.append(request.headers.get("authorization"))
        return {"object": "list", "data": [{"id": "mock-vlm", "object": "model",
                                            "architecture": {"input_modalities": ["text", "image"]},
                                            "meta": {"n_ctx": 65536}}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        app.state.auth.append(request.headers.get("authorization"))
        messages = body.get("messages") or []
        images = sum(1 for m in messages if isinstance(m.get("content"), list)
                     for p in m["content"] if p.get("type") == "image_url")
        app.state.requests.append({"messages": len(messages), "images": images, "body_keys": sorted(body)})
        reasoning, content = choose_reply(messages)
        prompt_tokens = sum(len(_text(m.get("content"))) for m in messages) // 4 + images * 1300
        if not body.get("stream"):
            return JSONResponse({"choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": content,
                                                          "reasoning_content": reasoning}}],
                                 "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(content) // 4}})

        async def stream():
            started = time.time()

            def chunk(delta: dict, finish=None) -> str:
                return "data: " + json.dumps({"id": "mock", "object": "chat.completion.chunk", "model": "mock-vlm",
                                              "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"

            yield chunk({"role": "assistant"})
            for i in range(0, len(reasoning), 12):
                yield chunk({"reasoning_content": reasoning[i:i + 12]})
                await asyncio.sleep(delay)
            for i in range(0, len(content), 9):
                if i >= 27 and app.state.break_replies > 0:
                    app.state.break_replies -= 1
                    raise ConnectionError("scripted: the connection is lost in the middle of the reply")
                yield chunk({"content": content[i:i + 9]})
                await asyncio.sleep(delay)
            yield chunk({}, "stop")
            completion = (len(reasoning) + len(content)) // 4
            usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion,
                     "prompt_tokens_details": {"cached_tokens": 0}}
            yield "data: " + json.dumps({"choices": [], "usage": usage, "timings": {
                "predicted_per_second": completion / max(time.time() - started, 1e-3)}}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--delay", type=float, default=0.02, help="seconds between streamed chunks")
    args = parser.parse_args()
    uvicorn.run(create_app(args.delay), host="127.0.0.1", port=args.port, log_level="warning")
