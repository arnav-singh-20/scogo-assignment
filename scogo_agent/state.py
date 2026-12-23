"""Shared state between the loops.

- LatestFrame: a single-slot buffer. Producers overwrite, consumers always read the newest
  frame. This is the back-pressure strategy: a 30 FPS producer and a 2 FPS consumer never
  build a queue, old frames are simply dropped.
- Intent: the user's instruction with a version number. Every transcript update bumps the
  version, so work started for an older version can be recognised as stale and cancelled.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Frame:
    id: int
    t: float                    # capture time (ms, monotonic)
    image: np.ndarray           # RGB uint8, full capture
    thumb: np.ndarray           # small grayscale float32, used for change detection
    jpeg: bytes = b""           # pre-encoded model input (encoded once, off the hot path)
    size: tuple[int, int] = (0, 0)  # (width, height) of `image`


class LatestFrame:
    def __init__(self) -> None:
        self._frame: Frame | None = None
        self._changed = asyncio.Event()
        self._consumed = True
        self.dropped = 0        # frames overwritten before anyone read them

    def replace(self, frame: Frame) -> None:
        if self._frame is not None and not self._consumed:
            self.dropped += 1
        self._frame = frame
        self._consumed = False
        self._changed.set()

    def get(self) -> Frame | None:
        self._consumed = True
        return self._frame

    async def wait_changed(self) -> None:
        await self._changed.wait()
        self._changed.clear()


@dataclass
class Intent:
    text: str = ""
    version: int = 0
    final: bool = False
    t_speech_end: float | None = None   # when VAD decided the user stopped talking
    utterance_id: int = 0
    paused: bool = True                 # heard during a pause, so worth speculating on


class IntentState:
    """Holds the current instruction and wakes the inference loop when it changes."""

    def __init__(self) -> None:
        self.current = Intent()
        self._changed = asyncio.Event()

    def update(self, text: str, final: bool, utterance_id: int, t_speech_end: float | None = None,
               paused: bool = True) -> Intent:
        text = text.strip()
        cur = self.current
        if (text == cur.text and final == cur.final and utterance_id == cur.utterance_id
                and paused == cur.paused):
            return cur
        self.current = Intent(
            text=text,
            version=cur.version + 1,
            final=final,
            t_speech_end=t_speech_end if t_speech_end is not None else (cur.t_speech_end if utterance_id == cur.utterance_id else None),
            utterance_id=utterance_id,
            paused=paused,
        )
        self._changed.set()
        return self.current

    async def wait_changed(self) -> Intent:
        await self._changed.wait()
        self._changed.clear()
        return self.current


@dataclass
class Command:
    action: str                       # click | double_click | right_click | type | key | scroll | done | say
    point: tuple[float, float] | None = None   # (y, x) normalised 0-1000, Gemini convention
    text: str | None = None
    keys: list[str] | None = None
    dy: int = 0
    target: str = ""
    # provenance, filled by the inference loop
    run_id: int = 0
    intent_version: int = 0
    utterance_id: int = 0
    frame_id: int = 0
    t_parsed: float = 0.0
    raw: dict = field(default_factory=dict)
