"""Notices when the feedback loop has stopped working.

Two things waste a small model's steps:

* a measured difference that no edit changes. The outlines are then usually not comparable at that place (a
  shadow that was taken for subject, another camera angle), yet repeated every step it reads like an order.
  `repeats()` counts how often a finding has been reported without getting better, so the feedback can first
  say so and then drop it.
* a part that is moved one way, then back, then again. `churn()` reports parts that changed in each of the
  last few steps while the overlap with the reference did not improve.  It only calls that "going back and
  forth" when the changes really undid each other: a part that is rebuilt a few times in a row - a sphere, then
  a cylinder, then with a cut-out - is being worked on, and a part in the middle of the model cannot change the
  outline whatever is done to it.  That case gets a question, not a verdict.

And one thing loses a good model without anybody noticing:

* a step that takes the model AWAY from the reference. A part is lifted or shrunk for a reason of its own ("so
  that the eyes show"), the outline fits worse than before, and twenty steps of detail are then built on the
  worse proportions.  `worse()` keeps the best overlap there was, with where every part was at that time, and
  says so when a step lowers it - which parts changed, and where they were before.
"""

from __future__ import annotations

import math

STALE_AFTER = 3     # reported this often without progress: the hint is marked as unchanged
DROP_AFTER = 5      # ... and after this often it is no longer repeated
CHURN_AFTER = 4     # a part changed in this many steps in a row
TRAIL = CHURN_AFTER + 1   # boxes kept of a part that keeps changing: enough to see the last changes turn round
WORSE_STEP = 0.02   # one step lowered the overlap with the reference by this much: say so
WORSE_BEST = 0.04   # ... or the overlap is this far below the best it has been
REMIND_GAP = 3      # steps between two reminders that it was better before
REMIND_TIMES = 3    # ... and how often it is said at most, until the overlap changes again


class Tracker:
    def __init__(self, state: dict | None = None) -> None:
        state = state if isinstance(state, dict) else {}

        def table(key: str) -> dict:
            value = state.get(key)
            return value if isinstance(value, dict) else {}

        self._hints: dict[str, dict] = {str(k): {"n": int(v.get("n", 1)), "gap": float(v.get("gap", 0.0))}
                                        for k, v in table("hints").items() if isinstance(v, dict)}
        self._moved: dict[str, int] = {str(k): int(v) for k, v in table("moved").items() if isinstance(v, int)}
        overlap = state.get("overlap")
        self._overlap: list[float | None] = [v if isinstance(v, (int, float)) else None
                                             for v in (overlap if isinstance(overlap, list) else [])][-12:]
        # the boxes (min + max) a part had while it kept changing, oldest first
        self._boxes: dict[str, list[list[float]]] = {}
        for name, trail in table("boxes").items():
            if isinstance(trail, list) and all(isinstance(b, list) and len(b) == 6 and all(
                    isinstance(c, (int, float)) and not isinstance(c, bool) for c in b) for b in trail):
                self._boxes[str(name)] = [[float(c) for c in b] for b in trail][-TRAIL:]
        # the best overlap with the reference so far, and where every part was then
        best = state.get("best")
        self._best: dict | None = None
        if isinstance(best, dict) and _number(best.get("overlap")) and isinstance(best.get("boxes"), dict):
            self._best = {"overlap": float(best["overlap"]), "step": int(best.get("step") or 0),
                          "boxes": {str(n): [float(c) for c in b] for n, b in best["boxes"].items() if _is_box(b)}}
        last = state.get("last")
        self._last: float | None = float(last) if _number(last) else None
        told = state.get("told")
        self._told: dict = ({"n": int(told.get("n", 0)), "step": int(told.get("step", 0))}
                            if isinstance(told, dict) else {"n": 0, "step": 0})

    def state(self) -> dict:
        return {"hints": self._hints, "moved": self._moved, "overlap": self._overlap, "boxes": self._boxes,
                "best": self._best, "last": self._last, "told": self._told}

    # ------------------------------------------------------------------ hints that do not change

    def repeats(self, findings: list[dict]) -> dict[str, int]:
        """How often each of these findings was already reported without getting better.

        findings: [{"key": stable name, "gap": size of the difference, "tried": bool}]. A finding counts as
        getting better once its gap has shrunk by a quarter since the count began; the count then starts again.
        "tried": False = the model did not work on the parts concerned in this step, so the step says nothing
        about whether the difference can be removed, and it is not counted.  (Without this a real difference
        that the model had not got round to was called "not comparable" after three steps, and then dropped.)
        """
        seen: dict[str, dict] = {}
        for f in findings:
            key, gap = str(f["key"]), float(f.get("gap", 0.0))
            old = self._hints.get(key)
            if old is None or gap < 0.75 * float(old.get("gap", gap)):
                seen[key] = {"n": 1, "gap": gap}
            else:
                seen[key] = {"n": int(old.get("n", 1)) + (1 if f.get("tried", True) else 0),
                             "gap": float(old.get("gap", gap))}
        self._hints = seen
        return {k: v["n"] - 1 for k, v in seen.items()}

    # ------------------------------------------------------------------ steps that make it worse

    def worse(self, step: int, overlap: float | None, before: list[dict] | None, after: list[dict] | None) -> str | None:
        """A sentence for the model when this step took the model away from the reference, else None.

        Two cases. The overlap fell in this very step: what the step changed is named, with where it was before.
        Or it has slid, step by step, well below the best it has been: the parts that are somewhere else than
        at that time are named - at most a few times, a reminder and not a refrain.
        """
        after = [o for o in after or [] if o.get("min") and o.get("max")]
        if overlap is None or not after:
            return None
        spans = [o["max"][i] - o["min"][i] for o in after for i in range(3)]
        tol = 0.02 * max(spans, default=0.0)
        now = {o["name"]: _box(o) for o in after}
        last, self._last = self._last, float(overlap)
        best = self._best
        if best is None or overlap >= best["overlap"] - 0.005:
            # as good as it has been (or better): this is the state to come back to
            self._best = {"overlap": max(float(overlap), best["overlap"] if best else 0.0), "step": int(step), "boxes": now}
            self._told = {"n": 0, "step": 0}
            return None
        if last is not None and last - overlap >= WORSE_STEP:
            prev = {o["name"]: _box(o) for o in before or [] if o.get("min") and o.get("max")}
            self._told = {"n": self._told["n"], "step": int(step)}
            moved, added, _removed = _changes(prev, now, tol)
            was = (f" (the best so far was {best['overlap'] * 100:.0f}% after step {best['step']})"
                   if best["overlap"] - last > 0.01 else "")
            text = (f"This step made the outline fit the reference WORSE: overlap {last * 100:.0f}% -> "
                    f"{overlap * 100:.0f}%{was}.")
            if moved:
                text += (f" It changed {moved}. If this step was not meant to change the proportions, put those parts "
                         "back where they were and solve the problem another way - for example by changing the OTHER "
                         "part involved.")
            elif added:
                text += (f" New in this step: {added}. Check their size and position against tile 1: they reach outside "
                         "the reference's outline, or hide a part of it.")
            else:
                text += " Compare tile 2 with tile 1 before you go on."
            return text
        if best["overlap"] - overlap >= WORSE_BEST and self._told["n"] < REMIND_TIMES \
                and step - self._told["step"] >= REMIND_GAP:
            self._told = {"n": self._told["n"] + 1, "step": int(step)}
            moved, _added, _removed = _changes(best["boxes"], now, tol)
            what = f" Since then: {moved}." if moved else ""
            return (f"The outline fitted the reference better after step {best['step']} (overlap "
                    f"{best['overlap'] * 100:.0f}%) than it does now ({overlap * 100:.0f}%).{what} Compare tile 2 with "
                    "tile 1 again: sizes and positions come before details.")
        return None

    def best(self) -> dict | None:
        """{"overlap", "step"} of the best outline so far."""
        return {"overlap": self._best["overlap"], "step": self._best["step"]} if self._best else None

    # ------------------------------------------------------------------ parts moved back and forth

    def churn(self, before: list[dict] | None, after: list[dict] | None, overlap: float | None = None) -> str | None:
        """A sentence for the model when parts keep changing without the result getting better, else None."""
        after = after or []
        prev = {o["name"]: o for o in before or [] if o.get("min") and o.get("max")}
        spans = [o["max"][i] - o["min"][i] for o in after if o.get("min") and o.get("max") for i in range(3)]
        tol = 0.02 * max(spans, default=0.0)
        moved = set()
        for o in after:
            p = prev.get(o.get("name"))
            if p is None or not o.get("min") or not o.get("max"):
                continue
            if max(abs(a - b) for a, b in zip(list(p["min"]) + list(p["max"]), list(o["min"]) + list(o["max"]))) > tol > 0:
                moved.add(o["name"])
        self._moved = {name: self._moved.get(name, 0) + 1 for name in moved}
        self._overlap = (self._overlap + [overlap])[-12:]
        by_name = {o.get("name"): o for o in after}
        self._boxes = {name: ((self._boxes.get(name) or [_box(prev[name])]) + [_box(by_name[name])])[-TRAIL:]
                       for name in moved}
        longest = max(self._moved.values(), default=0)
        if longest < CHURN_AFTER or (longest - CHURN_AFTER) % 2:
            return None
        recent = [v for v in self._overlap[-(longest + 1):] if v is not None]
        if len(recent) >= 3 and recent[-1] >= max(recent[:-1]) + 0.02:
            return None                                             # it is still getting better
        names = sorted(n for n, c in self._moved.items() if c >= CHURN_AFTER)
        circling = [n for n in names if _turns(self._boxes.get(n) or []) >= 2]
        steady = [n for n in names if n not in circling]
        overlaps = " -> ".join(f"{v * 100:.0f}%" for v in recent[-5:]) if len(recent) >= 3 else ""

        def listed(some: list[str]) -> str:
            return ", ".join(f"'{n}'" for n in some[:4]) + (" ..." if len(some) > 4 else "")

        out = []
        if circling:
            trend = f", and the overlap with the reference did not improve ({overlaps})" if overlaps else ""
            out.append(f"{listed(circling)} {'has' if len(circling) == 1 else 'have'} been changed in each of the last "
                       f"{longest} steps, one way and then back again{trend}. That is going back and forth. Keep the "
                       "version you have now and use your steps for other parts.")
        if steady:
            one = len(steady) == 1
            trend = f"; the overlap with the reference went {overlaps} meanwhile" if overlaps and not circling else ""
            out.append(f"{listed(steady)} {'has' if one else 'have'} been changed in each of the last {longest} "
                       f"steps{trend}. If the views do not show {'it' if one else 'them'} getting better, leave "
                       f"{'it as it is' if one else 'them as they are'} now and use your steps for other parts.")
        return " ".join(out)


def _box(o: dict) -> list[float]:
    return [float(v) for v in list(o["min"]) + list(o["max"])]


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_box(b) -> bool:
    return isinstance(b, list) and len(b) == 6 and all(_number(c) for c in b)


def _changes(old: dict[str, list[float]], new: dict[str, list[float]], tol: float, limit: int = 3) -> tuple[str, str, str]:
    """What is different between two sets of part boxes: (moved or resized, new, gone), each in words.

    The changes that matter most for the outline come first - a big part that moved a little before a small one
    that moved a lot - and they are written so that the model can undo them:
    "'cap' (centre z 0.92 -> 0.96, height 0.58 -> 0.50)". A mirrored pair that changed alike is one entry.
    """
    found: list[dict] = []
    for name, b in new.items():
        a = old.get(name)
        if a is None or tol <= 0:
            continue
        deltas = []
        for i, (axis, extent) in enumerate((("x", "width"), ("y", "depth"), ("z", "height"))):
            c0, c1 = (a[i] + a[i + 3]) / 2, (b[i] + b[i + 3]) / 2
            s0, s1 = a[i + 3] - a[i], b[i + 3] - b[i]
            if abs(c1 - c0) > tol:
                deltas.append((abs(c1 - c0), f"centre {axis}", c0, c1, axis == "x"))
            if abs(s1 - s0) > tol:
                deltas.append((abs(s1 - s0), extent, s0, s1, False))
        if not deltas:
            continue
        deltas.sort(key=lambda d: -d[0])
        deltas = deltas[:3]
        weight = deltas[0][0] * max(b[i + 3] - b[i] for i in range(3))
        # a twin on the other side of x = 0 has the same numbers with the sign of its x centre turned round
        same = tuple((what, round(abs(v0), 2), round(abs(v1), 2)) if mirrored else (what, round(v0, 2), round(v1, 2))
                     for _, what, v0, v1, mirrored in deltas)
        twin = next((f for f in found if f["same"] == same), None)
        if twin:
            twin["names"].append(name)
            continue
        found.append({"weight": weight, "names": [name], "same": same,
                      "words": ", ".join(f"{what} {v0:.2f} -> {v1:.2f}" for _, what, v0, v1, _m in deltas)})
    found.sort(key=lambda f: -f["weight"])
    top = found[0]["weight"] if found else 0.0
    shown = [f for f in found[:limit] if f["weight"] >= 0.2 * top]

    def listed(names: list[str]) -> str:
        return ", ".join(f"'{n}'" for n in names[:5]) + (" ..." if len(names) > 5 else "")

    moved = "; ".join([f"{listed(f['names'])} ({f['words']})" for f in shown]
                      + ([f"and {len(found) - len(shown)} smaller change{'s' if len(found) - len(shown) != 1 else ''}"]
                         if len(found) > len(shown) else []))
    return moved, listed([n for n in new if n not in old]), listed([n for n in old if n not in new])


def _turns(trail: list[list[float]]) -> int:
    """How often a part turned round: a change that undoes the direction of the change before it."""
    moves = [[b[i] - a[i] for i in range(6)] for a, b in zip(trail[:-1], trail[1:])]
    count = 0
    for u, v in zip(moves[:-1], moves[1:]):
        dot = sum(p * q for p, q in zip(u, v))
        if dot < -0.5 * math.sqrt(sum(p * p for p in u) * sum(q * q for q in v)):
            count += 1
    return count
