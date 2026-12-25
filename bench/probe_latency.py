"""Where does the model's response time go? Times the same click request with different settings.

    python bench/probe_latency.py

Sends a generated picture (not your screen) about 25 times, spaced out for free-tier limits.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import statistics
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent.parent))

from scogo_agent.cli import DEFAULT_MODEL  # noqa: E402
from scogo_agent.model import GeminiPlanner  # noqa: E402
from scogo_agent.parser import StreamParser  # noqa: E402
from scogo_agent.telemetry import Telemetry, now_ms  # noqa: E402

BUTTONS = [("Submit", (37, 99, 235), 300, 200), ("Delete", (220, 38, 38), 800, 150), ("Save", (22, 163, 74), 900, 560)]
TARGET = (590 / 832 * 1000, 975 / 1280 * 1000)  # centre of Save as [y, x] on a 0-1000 scale


def picture(width: int) -> bytes:
    img = Image.new("RGB", (1280, 832), (245, 245, 245))
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=26)
    for text, colour, x, y in BUTTONS:
        d.rounded_rectangle((x, y, x + 150, y + 60), 10, fill=colour)
        d.text((x + 75, y + 30), text, fill="white", font=font, anchor="mm")
    out = io.BytesIO()
    img.resize((width, round(832 * width / 1280)), Image.LANCZOS).save(out, "JPEG", quality=80)
    return out.getvalue()


async def one_call(planner: GeminiPlanner, jpeg: bytes | None) -> tuple[float, bool, int]:
    if jpeg:
        contents = planner._contents(jpeg, "Click the green Save button.", [])
    else:
        contents = 'Reply with exactly {"a":"done"}'
    t0, first, thoughts, parser, cmds = now_ms(), None, 0, StreamParser(), []
    async for chunk in await planner.client.aio.models.generate_content_stream(
            model=planner.name, contents=contents, config=planner.config):
        if chunk.usage_metadata:
            thoughts = chunk.usage_metadata.thoughts_token_count or thoughts
        if chunk.text:
            first = first or now_ms() - t0
            cmds += parser.feed(chunk.text)
    cmds += parser.flush()
    ok = bool(cmds) if jpeg is None else any(
        c.action == "click" and c.point and abs(c.point[0] - TARGET[0]) < 40 and abs(c.point[1] - TARGET[1]) < 60 for c in cmds)
    return first or now_ms() - t0, ok, thoughts


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--also", default="", help="other model names to compare, comma separated")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--gap", type=float, default=4.0, help="seconds between calls")
    args = ap.parse_args()

    base = GeminiPlanner(args.model, Telemetry())
    others = [m for m in args.also.split(",") if m]
    if not others:
        names = [(m.name or "").removeprefix("models/") async for m in await base.client.aio.models.list()]
        skip = ("preview", "image", "tts", "live", "audio", "latest", args.model)
        others = [n for n in names if "flash-lite" in n and not any(s in n for s in skip) and not n[-3:].isdigit()][-2:]

    pings = []
    for _ in range(4):
        t0 = now_ms()
        await base.client.aio.models.get(model=args.model)
        pings.append(now_ms() - t0)
    print(f"Round trip to Google without any inference: {statistics.median(pings[1:]):.0f} ms (first, new connection: {pings[0]:.0f} ms)\n")

    cases = [(args.model, "text only, no picture", "medium", None), (args.model, "current settings", "medium", 1280),
             (args.model, "low media resolution", "low", 1280), (args.model, "smaller picture", "medium", 896)]
    cases += [(m, "current settings", "medium", 1280) for m in others]
    print(f"{'model':<28}{'setting':<24}{'first token p50':>16}{'fastest':>9}{'correct':>9}{'thinking tokens':>17}")
    for model, label, res, width in cases:
        planner = GeminiPlanner(model, Telemetry(), thinking="off" if "2.5" in model else "minimal", media_resolution=res)
        planner.client = base.client  # share the warm connection
        jpeg = picture(width) if width else None
        times, good, thoughts, error = [], 0, 0, ""
        for _ in range(args.runs):
            await asyncio.sleep(args.gap)
            try:
                ms, ok, th = await one_call(planner, jpeg)
                times.append(ms); good += ok; thoughts = max(thoughts, th)
            except Exception as e:
                error = str(e)[:110]
        if times:
            print(f"{model:<28}{label:<24}{statistics.median(times):>13.0f} ms{min(times):>6.0f} ms{good:>6}/{len(times)}{thoughts:>17}", flush=True)
        if error:
            print(f"{model:<28}{label:<24}{args.runs - len(times)} failed: {error}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
