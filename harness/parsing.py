"""Turn a model reply into an action: a Python step, a JSON blueprint, DONE/OK, or nothing."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+.\-]*)[^\n]*\n(.*?)```", re.S)
_OPEN_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+.\-]*)[^\n]*\n(.*)\Z", re.S)
_PY_LANGS = {"python", "py", "python3", "bpy", "blender"}
_OTHER_LANGS = {"json", "jsonc", "json5", "text", "txt", "bash", "sh", "shell", "console", "markdown", "md", "yaml",
                "xml", "html", "output", "diff", "plaintext", "none"}
_DONE_LINE = re.compile(r"^[\s>*_`#\-]*(DONE|FINISHED|FINISH|COMPLETE)[\s.!*_`]*$", re.M)
_OK_LINE = re.compile(r"^[\s>*_`#\-]*(OK|OKAY|APPROVED|LGTM)[\s.!*_`]*$", re.M)
# "MORE STEPS: 4" on a line of its own - the model is not finished and says how many more steps it needs
_MORE_LINE = re.compile(r"^[\s>*_`#\-]*(?:MORE[ _\-]?STEPS?|EXTRA[ _\-]?STEPS?|ADD[ _\-]?STEPS?|EXTEND(?:[ _\-]?STEPS?)?)"
                        r"[\s*_`]*[:=]?[\s*_`]*\+?(\d{1,3})\b", re.M | re.I)
_MORE_PROSE = re.compile(r"\b(?:need|needs|want|request|requesting|asking for|ask for)\s+(\d{1,3})\s+(?:more|extra|additional)"
                         r"\s+steps?\b", re.I)
# "TEXTURE frog_skin: bumpy green skin with darker warts" on a line of its own - the model asks for an image that
# is made for it. The word is in capitals as the harness writes it: "Texture detail: ..." is prose.
_TEXTURE_LINE = re.compile(r"^[ \t>*_`#\-]*TEXTURE[ \t*_`]*:?[ \t*_`\"']*([A-Za-z0-9][A-Za-z0-9_ \-]{0,47}?)[ \t*_`\"']*"
                           r"(?::|=|[ \t]+[-\u2013\u2014][ \t]+)[ \t*_`]*(\S[^\n]*?)[ \t*_`]*$", re.M)
# The same line inside a code block, where models put it too. Only in its plain form - the word, a name without
# spaces, a colon - which cannot be Python: "TEXTURE_size = 0.3" is a variable and "# TEXTURE ..." a comment.
_TEXTURE_IN_CODE = re.compile(r"^[ \t]*TEXTURE[ \t]+([A-Za-z0-9][A-Za-z0-9_\-]{0,47})[ \t]*:[ \t]*(\S[^\n]*?)[ \t]*$")


@dataclass
class Action:
    kind: str                 # "code" | "json" | "done" | "ok" | "none"
    text: str = ""            # the prose around the payload
    code: str = ""
    data: object = None
    incomplete: bool = False  # the reply ended inside a code block
    also_done: bool = False   # code and DONE in the same reply
    more_steps: int = 0       # the reply asks for this many more steps (0 = it does not)
    textures: list = field(default_factory=list)     # the textures the reply asks for: [(name, description), ...]
    error: str = ""


def _looks_like_python(body: str) -> bool:
    s = body.strip()
    if not s or s[0] in "{[":
        return False
    return bool(re.search(r"\b(hh|bpy|bmesh)\.|^\s*(import|from|for|def|if)\b|=", s, re.M))


def split_reply(text: str) -> tuple[list[tuple[str, str]], str, tuple[str, str] | None]:
    """Return (closed fenced blocks, prose with the blocks removed, trailing unterminated block)."""
    blocks = [(m.group(1).lower(), m.group(2)) for m in _FENCE.finditer(text)]
    prose = _FENCE.sub("\n", text)
    tail = None
    m = _OPEN_FENCE.search(prose)
    if m:
        tail = (m.group(1).lower(), m.group(2))
        prose = prose[: m.start()]
    return blocks, prose.strip(), tail


def strip_json_noise(text: str) -> str:
    """Remove // and /* */ comments (outside strings) and trailing commas."""
    out, i, n, in_str, esc = [], 0, len(text), False, False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            out.append(ch)
            i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def _balanced(text: str, start: int) -> str | None:
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def loads_lenient(text: str) -> object:
    """Parse JSON that may carry comments, trailing commas, Python literals or surrounding prose."""
    candidates = [text.strip()]
    for i, ch in enumerate(text):
        if ch in "{[":
            chunk = _balanced(text, i)
            if chunk:
                candidates.append(chunk)
            break
    last: Exception | None = None
    for cand in candidates:
        for variant in (cand, strip_json_noise(cand)):
            try:
                return json.loads(variant)
            except ValueError as exc:
                last = exc
        fixed = re.sub(r"\bTrue\b", "true", re.sub(r"\bFalse\b", "false", re.sub(r"\bNone\b", "null", strip_json_noise(cand))))
        try:
            return json.loads(fixed)
        except ValueError as exc:
            last = exc
    raise ValueError(f"invalid JSON: {last}")


def parse_blueprint_reply(text: str) -> Action:
    """Blueprint phase: expect a JSON object, or OK to accept the current blueprint."""
    blocks, prose, tail = split_reply(text)
    payloads = [body for lang, body in blocks if lang in ("json", "jsonc", "json5")]
    payloads += [body for lang, body in blocks if lang not in ("json", "jsonc", "json5") and body.strip()[:1] in "{["]
    if tail is not None and tail[1].strip()[:1] in "{[":
        payloads.append(tail[1])
    if not payloads and "{" in prose:
        payloads.append(prose)
    errors = []
    for body in payloads:
        try:
            data = loads_lenient(body)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if isinstance(data, (dict, list)):
            return Action("json", text=prose, data=data)
    if _OK_LINE.search(prose) or prose.strip().strip(".!*_` ").lower() in ("ok", "okay"):
        return Action("ok", text=prose)
    if errors:
        return Action("none", text=prose, error=errors[0], incomplete=tail is not None)
    return Action("none", text=prose, incomplete=tail is not None)


def more_steps(prose: str) -> int:
    """How many more steps a reply asks for: the line 'MORE STEPS: n', or the same wish in plain words."""
    found = _MORE_LINE.search(prose) or _MORE_PROSE.search(prose)
    return int(found.group(1)) if found else 0


def texture_requests(prose: str, in_blocks: list[tuple[str, str]] | None = None) -> list[tuple[str, str]]:
    """The generated textures a reply asks for, as (name as written, description): the lines 'TEXTURE name: what it
    looks like'. A name that is asked for twice counts once, with its last description.
    in_blocks: such lines that stood inside fenced blocks - see textures_in_block()."""
    found: dict[str, tuple[str, str]] = {}
    for name, description in [(m.group(1), m.group(2)) for m in _TEXTURE_LINE.finditer(prose)] + list(in_blocks or []):
        name, description = " ".join(name.split()), " ".join(description.split())
        if name.isupper() or len(description) < 3:       # "TEXTURE NOTE: ..." is a heading, not a name
            continue
        found[name.lower()] = (name, description)
    return list(found.values())


def textures_in_block(body: str) -> tuple[str, list[tuple[str, str]]]:
    """A model may write its TEXTURE lines inside the code block instead of above it. They are no Python - the step
    would fail on them - so they are taken out and read as what they are: (the block without them, [(name,
    description)])."""
    kept, found = [], []
    for line in body.split("\n"):
        m = _TEXTURE_IN_CODE.match(line)
        if m:
            found.append((m.group(1), m.group(2)))
        else:
            kept.append(line)
    return ("\n".join(kept) if found else body), found


def parse_action(text: str) -> Action:
    """Build phase: expect one python step, or DONE. Either may come with a request for more steps, and a step
    with requests for textures."""
    blocks, prose, tail = split_reply(text)
    more = more_steps(prose)
    code_parts, inside = [], []
    for lang, body in blocks:
        body, asked = textures_in_block(body)
        inside += asked
        if lang in _PY_LANGS or (lang not in _OTHER_LANGS and _looks_like_python(body)):
            if asked and not any(line.strip() and not line.strip().startswith("#") for line in body.split("\n")):
                continue                     # the block held nothing but requests for textures
            code_parts.append(body.strip("\n"))
    wanted = texture_requests(prose, inside)
    done = bool(_DONE_LINE.search(prose)) or prose.strip().strip(".!*_` ").lower() in ("done", "finished")
    incomplete = tail is not None and (tail[0] in _PY_LANGS or _looks_like_python(tail[1]))
    if code_parts:
        code = "\n\n".join(p for p in code_parts if p.strip())
        if code.strip():
            return Action("code", text=prose, code=code, incomplete=incomplete, also_done=done, more_steps=more,
                          textures=wanted)
    if incomplete:
        return Action("none", text=prose, incomplete=True, more_steps=more)
    if done and not more and not wanted:     # "MORE STEPS: 3" or a texture request next to DONE means: not done
        return Action("done", text=prose)
    return Action("none", text=prose, more_steps=more, textures=wanted)
