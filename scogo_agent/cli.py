"""Command-line entry point.

    python -m scogo_agent run                      # concurrent agent, microphone, real mouse/keyboard
    python -m scogo_agent run --mode sequential    # traditional loop, same model (baseline)
    python -m scogo_agent run --text               # type instructions instead of speaking
    python -m scogo_agent run --audio cmd.wav      # feed a recorded instruction (benchmarks)
    python -m scogo_agent run --dry-run            # plan and log actions without performing them
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time

from .agent import AgentConfig, ConcurrentAgent
from .baseline import SequentialAgent
from .model import GeminiPlanner
from .screen import MssSource, ScreenObserver
from .state import IntentState, LatestFrame
from .telemetry import Telemetry

def load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()  # before reading SCOGO_MODEL below
DEFAULT_MODEL = os.environ.get("SCOGO_MODEL", "gemini-3.5-flash-lite")


class StdinListener:
    """Each line typed on stdin becomes a final instruction (no speech, no STT latency)."""

    def __init__(self, intents: IntentState, tel: Telemetry):
        self.intents, self.tel, self.uid = intents, tel, 0

    async def run(self, stop: asyncio.Event) -> None:
        loop = asyncio.get_running_loop()
        print("Type an instruction and press Enter (Ctrl-C to quit).", flush=True)
        while not stop.is_set():
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                await asyncio.sleep(0.1)
                continue
            self.uid += 1
            from .telemetry import now_ms

            t = now_ms()
            self.tel.log("speech_end", utterance=self.uid, t_last_voiced=t, vad_delay_ms=0)
            self.tel.log("stt_final", utterance=self.uid, text=line.strip(), stt_ms=0)
            self.intents.update(line.strip(), final=True, utterance_id=self.uid, t_speech_end=t)


def build_agent(args):
    tel = Telemetry(args.log, echo=not args.quiet)
    latest, intents = LatestFrame(), IntentState()
    observer = ScreenObserver(MssSource(args.monitor), latest, tel, fps=args.fps, max_side=args.max_side,
                              jpeg_quality=args.jpeg_quality)
    planner = GeminiPlanner(args.model, tel, thinking=args.thinking, media_resolution=args.media_resolution)

    if args.text:
        listener = StdinListener(intents, tel)
    else:
        from .audio import Listener, MicSource, WavFileSource, EnergyVAD, whisper_transcriber

        source = WavFileSource(args.audio) if args.audio else MicSource(args.mic)
        print(f"Loading Whisper '{args.whisper}'...", flush=True)
        listener = Listener(source, whisper_transcriber(args.whisper), intents, tel,
                            vad=EnergyVAD(hangover_ms=args.hangover_ms), partial_interval_ms=args.partial_ms)

    if args.dry_run:
        from .actions import DryRunBackend

        import pyautogui
        w, h = pyautogui.size()
        backend = DryRunBackend(size=(int(w), int(h)))
    else:
        from .actions import PyAutoGuiBackend

        backend = PyAutoGuiBackend()

    if args.mode == "sequential":
        agent = SequentialAgent(planner, observer, latest, intents, backend, tel, listener, settle_ms=args.settle_ms)
    else:
        cfg = AgentConfig(speculative=not args.no_speculation, settle_ms=args.settle_ms,
                          check_staleness=not args.no_stale_check, fast_path=not args.no_fast_path)
        agent = ConcurrentAgent(planner, observer, latest, intents, backend, tel, listener, cfg)
    return agent, tel


async def amain(args) -> None:
    agent, tel = build_agent(args)
    runner = asyncio.create_task(agent.run_forever())
    try:
        if args.duration:
            await asyncio.sleep(args.duration)
            agent.stop.set()
        await runner
    finally:
        tel.close()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="scogo_agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mode", choices=["concurrent", "sequential"], default="concurrent")
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--thinking", choices=["minimal", "off", "default"], default="minimal")
    r.add_argument("--media-resolution", choices=["low", "medium", "high"], default="high",
                   help="medium gave clicks ~200 px too low on a real 1470x956 Mac screen; high is accurate")
    r.add_argument("--text", action="store_true", help="type instructions instead of speaking")
    r.add_argument("--audio", help="16 kHz mono WAV to use as the spoken instruction")
    r.add_argument("--mic", default=None, help="sounddevice input device")
    r.add_argument("--whisper", default="base.en")
    r.add_argument("--hangover-ms", type=int, default=400)
    r.add_argument("--partial-ms", type=int, default=250)
    r.add_argument("--fps", type=float, default=15)
    r.add_argument("--monitor", type=int, default=1)
    r.add_argument("--max-side", type=int, default=1280)
    r.add_argument("--jpeg-quality", type=int, default=70)
    r.add_argument("--settle-ms", type=float, default=350)
    r.add_argument("--no-speculation", action="store_true")
    r.add_argument("--no-fast-path", action="store_true",
                   help="don't list the screen's elements in the background (saves one model call per screen change)")
    r.add_argument("--no-stale-check", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = run until Ctrl-C)")
    r.add_argument("--log", default=f"logs/run-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    r.add_argument("--quiet", action="store_true")
    sub.add_parser("models", help="list Gemini models your API key can use")
    args = ap.parse_args(argv)
    if args.cmd == "models":
        from google import genai

        for m in genai.Client().models.list():
            if "generateContent" in (m.supported_actions or []):
                print(m.name.removeprefix("models/"))
        return
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        pass
    except Exception as e:
        if type(e).__name__ != "FailSafeException":
            raise
        print("Stopped: the mouse was moved into a screen corner.")


if __name__ == "__main__":
    main()
