"""Screen index: the fast path that takes the model off the critical path for simple clicks.

The model's time to first token (>1 s on every measured call) is most of the delay between the
end of speech and the first action. But the screen is usually still while the user talks, so the
model can look at it *before* the instruction arrives: whenever the screen changes and settles,
the agent asks the model once for every visible interactive element and its bounding box.

When the final transcript is a simple single-target command ("click the green save button",
"open the settings tab"), `resolve` matches it against that list locally, with no model call, and
the click can run as soon as the transcript is final. Anything else (typing, several steps,
ambiguity, a colour that doesn't match, a target that changed since the index was taken) returns
None and the agent falls back to the normal model call. Wrong clicks are worse than slow ones, so
the matcher is deliberately strict.
"""
from __future__ import annotations

import colorsys
import json
import re
from dataclasses import dataclass, field

from .state import Frame

INDEX_PROMPT = """List every visible interactive element on this screenshot (buttons, links, tabs, text inputs, checkboxes, menu items).
One JSON object per line, no prose, no code fences:
{"l":"<visible label text>","k":"<button|tab|input|checkbox|link|menu>","c":"<main fill colour as #rrggbb, or empty>","b":[ymin,xmin,ymax,xmax]}
b is normalised 0-1000 over the screenshot (0,0 = top-left). Ignore the browser's own window, tabs and toolbar."""


@dataclass
class Element:
    label: str
    kind: str
    colour: str  # a colour name derived from the hex the model reported ("" if unknown)
    box: tuple[float, float, float, float]  # ymin, xmin, ymax, xmax on 0-1000

    @property
    def center(self) -> tuple[float, float]:
        y0, x0, y1, x1 = self.box
        return ((y0 + y1) / 2, (x0 + x1) / 2)


@dataclass
class ScreenIndex:
    frame: Frame
    elements: list[Element] = field(default_factory=list)
    t_ready: float = 0.0


def colour_name(hex_colour: str) -> str:
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", (hex_colour or "").strip())
    if not m:
        return ""
    r, g, b = (int(m.group(1)[i:i + 2], 16) / 255 for i in (0, 2, 4))
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.2:
        return "black"
    if s < 0.25:
        return "white" if v > 0.9 else "grey"
    hue = h * 360
    for name, upper in (("red", 15), ("orange", 40), ("yellow", 70), ("green", 170), ("blue", 255),
                        ("purple", 300), ("pink", 345)):
        if hue < upper:
            return name
    return "red"


def parse_index(text: str) -> list[Element]:
    out = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if not line.startswith("{"):
            continue
        try:
            o = json.loads(line)
            b = [float(v) for v in o["b"]]
        except (ValueError, KeyError, TypeError):
            continue
        if len(b) != 4 or not all(0 <= v <= 1000 for v in b) or b[0] >= b[2] or b[1] >= b[3]:
            continue
        out.append(Element(label=str(o.get("l") or ""), kind=str(o.get("k") or ""),
                           colour=colour_name(str(o.get("c") or "")), box=tuple(b)))
    return out


VERBS = {"click", "press", "tap", "hit", "select", "open", "tick", "check", "choose", "push"}
COLOURS = {"red", "orange", "yellow", "green", "blue", "purple", "pink", "grey", "gray", "black", "white"}
FILLER = {"the", "a", "an", "on", "button", "tab", "checkbox", "box", "link", "field", "menu", "option",
          "item", "icon", "please", "to", "of"}
# anything that needs more than one action, or typing/scrolling, goes to the model
COMPLEX = {"and", "then", "type", "write", "enter", "scroll", "drag", "double", "right", "after", "next"}
CORRECTION = re.compile(r"\b(?:no|nope|actually|sorry|wait|i mean)\b[\s,.!]+")
LEADING = {"please", "now", "ok", "okay", "so", "and", "can", "you", "could", "just"}


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def resolve(instruction: str, elements: list[Element]) -> Element | None:
    """The single element a simple click instruction refers to, or None if not certain."""
    # "click the red delete button, no, click the green save button" -> the part after the correction
    seg = CORRECTION.split(instruction.lower())[-1]
    seg = re.sub(r"\bcheck\s+box\b", "checkbox", seg)  # Whisper writes both
    words = _words(seg)
    while words and words[0] in LEADING:
        words = words[1:]
    if not words or words[0] not in VERBS or any(w in COMPLEX for w in words[1:]):
        return None
    rest = words[1:]
    colours = {("grey" if w == "gray" else w) for w in rest if w in COLOURS}
    content = [w for w in rest if w not in FILLER and w not in COLOURS]
    if not content or len(colours) > 1:
        return None
    wanted = "".join(content)  # "log out" == "logout", "check box" == "checkbox"
    matches = []
    for el in elements:
        lw = _words(el.label)
        label = "".join([w for w in lw if w not in FILLER] or lw)  # "Account ▾" -> "account"
        if not label or label != wanted:
            continue
        if colours and el.colour and el.colour not in colours:
            continue  # "the green save" must not click a grey Save
        if colours and not el.colour:
            continue  # colour asked for but unknown: let the model decide
        matches.append(el)
    return matches[0] if len(matches) == 1 else None
