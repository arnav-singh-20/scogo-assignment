"""Incremental command parser.

The model streams one JSON object per line. We do not wait for the full response: as soon as a
line is complete it becomes a Command and can be executed while the model is still generating
the next one.
"""
from __future__ import annotations

import json
import re

from .state import Command

VALID_ACTIONS = {"click", "double_click", "right_click", "type", "key", "scroll", "done", "say"}
_FENCE = re.compile(r"^```\w*$")


class StreamParser:
    def __init__(self) -> None:
        self.buf = ""
        self.errors: list[str] = []

    def feed(self, chunk: str) -> list[Command]:
        self.buf += chunk
        out: list[Command] = []
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            cmd = self._parse_line(line)
            if cmd:
                out.append(cmd)
        # a complete object is ready to run; don't wait for the chunk that carries its newline
        tail = self.buf.strip()
        if tail.startswith("{") and tail.endswith("}"):
            try:
                obj = json.loads(tail)
            except json.JSONDecodeError:
                return out
            self.buf = ""
            cmd = to_command(obj, self.errors)
            if cmd:
                out.append(cmd)
        return out

    def flush(self) -> list[Command]:
        line, self.buf = self.buf, ""
        cmd = self._parse_line(line)
        return [cmd] if cmd else []

    def _parse_line(self, line: str) -> Command | None:
        line = line.strip().rstrip(",")
        if not line or _FENCE.match(line) or line in ("[", "]"):
            return None
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            self.errors.append(line)
            return None
        return to_command(obj, self.errors)


def to_command(obj: dict, errors: list[str] | None = None) -> Command | None:
    if not isinstance(obj, dict):
        return None
    action = str(obj.get("a") or obj.get("action") or "").lower()
    if action not in VALID_ACTIONS:
        if errors is not None:
            errors.append(f"unknown action: {obj}")
        return None
    point = obj.get("p") or obj.get("point")
    if point is not None:
        try:
            y, x = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            if errors is not None:
                errors.append(f"bad point: {obj}")
            return None
        if not (0 <= y <= 1000 and 0 <= x <= 1000):
            if errors is not None:
                errors.append(f"point out of range: {obj}")
            return None
        point = (y, x)
    if action in ("click", "double_click", "right_click") and point is None:
        if errors is not None:
            errors.append(f"click without point: {obj}")
        return None
    keys = obj.get("keys")
    if isinstance(keys, str):
        keys = [k.strip() for k in keys.split("+") if k.strip()]
    return Command(
        action=action,
        point=point,
        text=obj.get("text"),
        keys=keys,
        dy=int(obj.get("dy", 0) or 0),
        target=str(obj.get("t") or obj.get("target") or ""),
        raw=obj,
    )
