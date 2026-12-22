"""Offline simulation of both architectures (no display, microphone or API key needed).

It drives the real agent code with a fake screen, a scripted transcript timeline and a mock
model whose latency you choose. It checks the *logic*: speculation, cancellation, stale-target
handling and back-pressure. Its numbers show how much latency the architecture can hide for
the chosen model latency; they are not Gemini measurements. Real numbers: bench/run_bench.py.

    python bench/simulate.py --ttft 600 --stt 250 --hangover 400
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scogo_agent.agent import AgentConfig, ConcurrentAgent  # noqa: E402
from scogo_agent.audio import ScriptedListener  # noqa: E402
from scogo_agent.baseline import SequentialAgent  # noqa: E402
from scogo_agent.model import MockPlanner  # noqa: E402
from scogo_agent.screen import ScreenObserver  # noqa: E402
from scogo_agent.sim import FakeScreenSource, FakeUIBackend, default_ui, oracle_planner_fn, wait_until  # noqa: E402
from scogo_agent.state import IntentState, LatestFrame  # noqa: E402
from scogo_agent.telemetry import Telemetry, now_ms  # noqa: E402

SCENARIOS = {
    # partial transcripts every ~250 ms while speaking, then the user stops at the last entry
    "simple": [(300, "click the blue", False), (550, "click the blue button", False), (900, "click the blue button", True)],
    "correction": [(300, "click the red button", False), (650, "click the red button no the green", False),
                   (900, "click the red button no the green button", True)],
}


async def one(mode: str, scenario: str, args) -> dict:
    ui = default_ui()
    tel = Telemetry()
    latest, intents = LatestFrame(), IntentState()
    obs = ScreenObserver(FakeScreenSource(ui, now_ms), latest, tel, fps=30, max_side=640)
    backend = FakeUIBackend(ui)
    planner = MockPlanner(oracle_planner_fn(ui), ttft_ms=args.ttft, line_ms=args.line_ms)
    listener = ScriptedListener(SCENARIOS[scenario], intents, tel, final_delay_ms=args.hangover + args.stt)
    if mode == "concurrent":
        agent = ConcurrentAgent(planner, obs, latest, intents, backend, tel, listener, AgentConfig(settle_ms=150))
    else:
        agent = SequentialAgent(planner, obs, latest, intents, backend, tel, listener, settle_ms=150)
    target = SCENARIOS[scenario][-1][1].split()[-2]
    task = asyncio.create_task(agent.run_forever())
    ok = await wait_until(lambda: target in ui.pressed, 8)
    agent.stop.set()
    await asyncio.gather(task, return_exceptions=True)
    end = tel.first("speech_end")["t_last_voiced"]
    act = tel.first("action")
    wrong = [c.target for c in backend.done if target not in c.target]
    return {"ok": ok and not wrong, "first_action": act["t"] - end if act else None,
            "frames_captured": obs.captured, "frames_published": obs.published, "model_calls": planner.calls}


async def main(args) -> None:
    print(f"mock model TTFT={args.ttft} ms, VAD hangover={args.hangover} ms, final STT={args.stt} ms\n")
    print(f"{'scenario':<11}{'mode':<12}{'first action p50':>18}{'ok':>6}{'model calls':>13}{'frames cap/pub':>16}")
    for sc in SCENARIOS:
        for mode in ("sequential", "concurrent"):
            rs = [await one(mode, sc, args) for _ in range(args.runs)]
            fa = [r["first_action"] for r in rs if r["first_action"] is not None]
            print(f"{sc:<11}{mode:<12}{statistics.median(fa):>15.0f} ms{sum(r['ok'] for r in rs):>4}/{len(rs)}"
                  f"{statistics.mean(r['model_calls'] for r in rs):>13.1f}"
                  f"{rs[-1]['frames_captured']:>9}/{rs[-1]['frames_published']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ttft", type=float, default=600)
    ap.add_argument("--line-ms", type=float, default=60)
    ap.add_argument("--hangover", type=float, default=400)
    ap.add_argument("--stt", type=float, default=250)
    ap.add_argument("--runs", type=int, default=3)
    asyncio.run(main(ap.parse_args()))
