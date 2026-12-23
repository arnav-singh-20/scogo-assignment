"""Action execution backends and pre-execution validation."""
from __future__ import annotations

from typing import Protocol

from .state import Command
from .telemetry import Telemetry, now_ms

import platform

_COMMON = {
    "ctrl": "ctrl", "control": "ctrl", "shift": "shift", "enter": "enter", "return": "enter",
    "esc": "esc", "escape": "esc", "tab": "tab", "space": "space", "backspace": "backspace",
    "delete": "delete", "up": "up", "down": "down", "left": "left", "right": "right",
}
if platform.system() == "Darwin":
    KEY_ALIASES = {**_COMMON, "cmd": "command", "command": "command", "alt": "option", "option": "option", "opt": "option"}
else:  # Windows / Linux: a stray "cmd" from the model means the primary modifier, ctrl
    KEY_ALIASES = {**_COMMON, "cmd": "ctrl", "command": "ctrl", "alt": "alt", "option": "alt", "win": "win", "super": "win"}


class Backend(Protocol):
    def screen_size(self) -> tuple[int, int]: ...
    def run(self, cmd: Command) -> None: ...


def to_screen(point: tuple[float, float], size: tuple[int, int]) -> tuple[int, int]:
    """Normalised (y, x) in 0-1000 -> screen coordinates (x, y) in the backend's units."""
    w, h = size
    return int(round(point[1] / 1000 * w)), int(round(point[0] / 1000 * h))


class PyAutoGuiBackend:
    """Real mouse/keyboard. macOS needs Accessibility permission for the terminal.

    pyautogui's FAILSAFE stays on: slam the mouse into a screen corner to abort.
    """

    def __init__(self) -> None:
        import pyautogui

        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = True
        self.g = pyautogui
        self._size = pyautogui.size()  # logical points, so Retina scaling is handled

    def screen_size(self) -> tuple[int, int]:
        return int(self._size[0]), int(self._size[1])

    def run(self, cmd: Command) -> None:
        g = self.g
        if cmd.action in ("click", "double_click", "right_click", "scroll"):
            x, y = to_screen(cmd.point, self.screen_size()) if cmd.point else g.position()
        if cmd.action == "click":
            g.click(x, y)
        elif cmd.action == "double_click":
            g.doubleClick(x, y)
        elif cmd.action == "right_click":
            g.rightClick(x, y)
        elif cmd.action == "scroll":
            g.moveTo(x, y)
            # Windows takes raw wheel units (120 per notch); macOS and Linux take notches/lines
            g.scroll((cmd.dy or -5) * (120 if platform.system() == "Windows" else 1))
        elif cmd.action == "type":
            g.write(cmd.text or "", interval=0)
        elif cmd.action == "key":
            keys = [KEY_ALIASES.get(k.lower(), k.lower()) for k in (cmd.keys or [])]
            if keys:
                g.hotkey(*keys)


class DryRunBackend:
    """Records actions instead of performing them."""

    def __init__(self, size: tuple[int, int] = (1440, 900), tel: Telemetry | None = None):
        self._size = size
        self.done: list[Command] = []
        self.tel = tel

    def screen_size(self) -> tuple[int, int]:
        return self._size

    def run(self, cmd: Command) -> None:
        self.done.append(cmd)


def describe(cmd: Command) -> str:
    if cmd.action in ("click", "double_click", "right_click"):
        return f"{cmd.action} '{cmd.target}' at {list(cmd.point) if cmd.point else None}"
    if cmd.action == "type":
        return f"type {cmd.text!r}"
    if cmd.action == "key":
        return f"key {'+'.join(cmd.keys or [])}"
    if cmd.action == "scroll":
        return f"scroll {cmd.dy}"
    return cmd.action


def execute(backend: Backend, cmd: Command, tel: Telemetry) -> float:
    t0 = now_ms()
    backend.run(cmd)
    t1 = now_ms()
    tel.log("action", action=cmd.action, target=cmd.target, desc=describe(cmd), run_id=cmd.run_id,
            utterance=cmd.utterance_id, frame_id=cmd.frame_id, exec_ms=round(t1 - t0, 2),
            parse_to_exec_ms=round(t0 - cmd.t_parsed, 2))
    return t1
