"""Screen perception.

The capture loop grabs frames at `fps`, compares a tiny grayscale thumbnail with the last
published frame, and only publishes (and JPEG-encodes) when something actually changed.
Encoding happens here, in a worker thread, so the inference loop never waits for it.
"""
from __future__ import annotations

import asyncio
import io
import threading
import time
from typing import Protocol

import numpy as np
from PIL import Image

from .state import Frame, LatestFrame
from .telemetry import Telemetry, now_ms

THUMB_W = 160


def make_thumb(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    step = max(1, w // THUMB_W)
    small = rgb[::step, ::step].astype(np.float32)
    return small @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def thumb_diff(a: np.ndarray, b: np.ndarray, pixel_threshold: float = 10.0) -> float:
    """Number of thumbnail pixels that changed noticeably.

    A mean over the whole screen would miss a button changing colour (it is <1% of the area),
    so we count changed pixels instead.
    """
    if a.shape != b.shape:
        return float(a.size)
    return float((np.abs(a - b) > pixel_threshold).sum())


def region_diff(a: np.ndarray, b: np.ndarray, point: tuple[float, float], radius_frac: float = 0.04) -> float:
    """Change around a normalised (y, x) point, compared on full-size frames."""
    if a.shape != b.shape:
        return 255.0
    h, w = a.shape[:2]
    cy, cx = int(point[0] / 1000 * h), int(point[1] / 1000 * w)
    r = max(8, int(radius_frac * max(h, w)))
    ys, ye = max(0, cy - r), min(h, cy + r)
    xs, xe = max(0, cx - r), min(w, cx + r)
    pa = a[ys:ye:2, xs:xe:2].astype(np.int16)
    pb = b[ys:ye:2, xs:xe:2].astype(np.int16)
    if pa.size == 0:
        return 0.0
    return float(np.abs(pa - pb).mean())


def encode_jpeg(rgb: np.ndarray, max_side: int, quality: int) -> bytes:
    img = Image.fromarray(rgb)
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1:
        img = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class FrameSource(Protocol):
    def grab(self) -> np.ndarray: ...


class MssSource:
    """Real screen capture (macOS needs Screen Recording permission for the terminal)."""

    def __init__(self, monitor: int = 1):
        import mss  # imported lazily so tests run without a display

        # capture handles are tied to a thread on Windows/X11, and captures run in a thread pool
        self._new = getattr(mss, "MSS", None) or mss.mss
        self._local = threading.local()
        with self._new() as sct:
            self.monitor = sct.monitors[monitor]

    def grab(self) -> np.ndarray:
        if not hasattr(self._local, "sct"):
            self._local.sct = self._new()
        shot = self._local.sct.grab(self.monitor)
        arr = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)
        return arr[:, :, 2::-1].copy()  # BGRA -> RGB


class ScreenObserver:
    def __init__(
        self,
        source: FrameSource,
        latest: LatestFrame,
        tel: Telemetry,
        fps: float = 15.0,
        change_threshold: float = 3,   # changed thumbnail pixels needed to publish a frame
        max_side: int = 1280,
        jpeg_quality: int = 70,
    ):
        self.source = source
        self.latest = latest
        self.tel = tel
        self.fps = fps
        self.change_threshold = change_threshold
        self.max_side = max_side
        self.jpeg_quality = jpeg_quality
        self.frame_id = 0
        self.captured = 0
        self.published = 0
        self._last_thumb: np.ndarray | None = None
        self._last_publish_t = 0.0
        self.keepalive_ms = 5000.0  # republish occasionally even when static

    def capture_once(self, force: bool = False) -> Frame | None:
        t0 = now_ms()
        rgb = self.source.grab()
        self.captured += 1
        thumb = make_thumb(rgb)
        changed = self._last_thumb is None or thumb_diff(thumb, self._last_thumb) > self.change_threshold
        if not (changed or force or t0 - self._last_publish_t > self.keepalive_ms):
            return None
        self.frame_id += 1
        jpeg = encode_jpeg(rgb, self.max_side, self.jpeg_quality)
        frame = Frame(id=self.frame_id, t=t0, image=rgb, thumb=thumb, jpeg=jpeg, size=(rgb.shape[1], rgb.shape[0]))
        self._last_thumb = thumb
        self._last_publish_t = t0
        self.published += 1
        self.tel.log("frame", frame_id=frame.id, capture_ms=round(now_ms() - t0, 2), jpeg_kb=round(len(jpeg) / 1024, 1))
        return frame

    async def run(self, stop: asyncio.Event) -> None:
        period = 1.0 / self.fps
        while not stop.is_set():
            t = time.perf_counter()
            frame = await asyncio.to_thread(self.capture_once)
            if frame:
                self.latest.replace(frame)
            await asyncio.sleep(max(0.0, period - (time.perf_counter() - t)))

    def refresh_now(self) -> Frame:
        """Synchronous capture used by the sequential baseline and by staleness checks."""
        frame = self.capture_once(force=True)
        assert frame is not None
        self.latest.replace(frame)
        return frame
