"""Offline simulation: a fake screen, a fake UI that reacts to clicks, and scripted speech.

Used by the test-suite and by `bench/simulate.py` to check the pipeline logic (speculation,
cancellation, staleness, back-pressure) without a display, a microphone or an API key.
Latency numbers from the simulation reflect the mock model's settings, not Gemini.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import numpy as np

from .actions import DryRunBackend
from .state import Command


@dataclass
class Widget:
    name: str
    box: tuple[int, int, int, int]  # y0, x0, y1, x1 in pixels
    color: tuple[int, int, int]


@dataclass
class FakeUI:
    """A tiny screen with coloured buttons. Clicking a button marks it pressed (turns grey)."""
    h: int = 900
    w: int = 1440
    widgets: list[Widget] = field(default_factory=list)
    pressed: list[str] = field(default_factory=list)
    typed: str = ""
    noise: bool = True      # a blinking cursor/clock so the screen is never perfectly static

    def render(self, t_ms: float) -> np.ndarray:
        img = np.full((self.h, self.w, 3), 245, dtype=np.uint8)
        for wdg in self.widgets:
            y0, x0, y1, x1 = wdg.box
            img[y0:y1, x0:x1] = (150, 150, 150) if wdg.name in self.pressed else wdg.color
        if self.noise and int(t_ms / 500) % 2:
            img[10:20, self.w - 40 : self.w - 10] = 0  # blinking clock in the corner
        return img

    def hit(self, y: int, x: int) -> Widget | None:
        for wdg in self.widgets:
            y0, x0, y1, x1 = wdg.box
            if y0 <= y < y1 and x0 <= x < x1:
                return wdg
        return None

    def norm_center(self, name: str) -> tuple[float, float]:
        for wdg in self.widgets:
            if wdg.name == name:
                y0, x0, y1, x1 = wdg.box
                return ((y0 + y1) / 2 / self.h * 1000, (x0 + x1) / 2 / self.w * 1000)
        raise KeyError(name)

    def move(self, name: str, dy: int, dx: int) -> None:
        for wdg in self.widgets:
            if wdg.name == name:
                y0, x0, y1, x1 = wdg.box
                wdg.box = (y0 + dy, x0 + dx, y1 + dy, x1 + dx)


class FakeScreenSource:
    def __init__(self, ui: FakeUI, clock):
        self.ui = ui
        self.clock = clock

    def grab(self) -> np.ndarray:
        return self.ui.render(self.clock())


class FakeUIBackend(DryRunBackend):
    """Dry-run backend that also applies clicks to the FakeUI, so the screen reacts."""

    def __init__(self, ui: FakeUI):
        super().__init__(size=(ui.w, ui.h))
        self.ui = ui

    def run(self, cmd: Command) -> None:
        super().run(cmd)
        if cmd.action == "click" and cmd.point:
            y = int(cmd.point[0] / 1000 * self.ui.h)
            x = int(cmd.point[1] / 1000 * self.ui.w)
            wdg = self.ui.hit(y, x)
            if wdg and wdg.name not in self.ui.pressed:
                self.ui.pressed.append(wdg.name)
        elif cmd.action == "type":
            self.ui.typed += cmd.text or ""


def default_ui() -> FakeUI:
    return FakeUI(widgets=[
        Widget("blue", (400, 300, 460, 500), (40, 90, 220)),
        Widget("red", (400, 700, 460, 900), (220, 50, 50)),
        Widget("green", (600, 500, 660, 700), (40, 170, 80)),
    ])


def oracle_planner_fn(ui: FakeUI):
    """A 'perfect' model: clicks the colour named last in the instruction, then says done."""

    def respond(instruction: str, history: list[str]) -> list[str]:
        words = instruction.lower().replace(",", " ").split()
        colours = [w for w in words if w in {"blue", "red", "green"}]
        if not colours:
            return ['{"a":"say","text":"Which button?"}']
        target = colours[-1]
        if target in ui.pressed:
            return ['{"a":"done"}']
        y, x = ui.norm_center(target)
        return [f'{{"a":"click","p":[{y:.0f},{x:.0f}],"t":"{target} button"}}', '{"a":"done"}']

    return respond


async def wait_until(pred, timeout_s: float = 5.0, poll_s: float = 0.01) -> bool:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout_s
    while loop.time() < end:
        if pred():
            return True
        await asyncio.sleep(poll_s)
    return pred()
