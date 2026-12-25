"""Benchmark: concurrent agent vs. traditional sequential loop, same model, same tasks.

Usage (macOS):
    bash bench/make_audio.sh                       # once: create the spoken instructions
    python bench/run_bench.py --repeats 3          # then switch to the browser window when asked

For every task and repeat, both modes run back to back on the same page layout and the same
audio file. Metrics are measured from the moment the recorded voice stops (last voiced audio
chunk) to (a) the first executed action and (b) the page confirming the task succeeded.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
import zlib
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from scogo_agent.agent import AgentConfig, ConcurrentAgent  # noqa: E402
from scogo_agent.audio import Listener, WavFileSource, EnergyVAD, whisper_transcriber  # noqa: E402
from scogo_agent.baseline import SequentialAgent  # noqa: E402
from scogo_agent.cli import DEFAULT_MODEL  # noqa: E402
from scogo_agent.model import GeminiPlanner  # noqa: E402
from scogo_agent.screen import MssSource, ScreenObserver  # noqa: E402
from scogo_agent.state import IntentState, LatestFrame  # noqa: E402
from scogo_agent.telemetry import Telemetry, now_ms  # noqa: E402
from server import serve  # noqa: E402

LEAD_MS = 300
MAX_CALLS_PER_RUN = 8  # the agents stop after 6 model steps; plus up to 2 screen-index calls


class MeteredPlanner:
    """Wraps the planner shared by both modes. Counts requests so the benchmark can pace itself
    under the API's requests-per-minute limit (between runs, never inside the measured time),
    and saves the first screenshot each run sends to the model, for checking clicks afterwards."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.calls: list[float] = []
        self.frame_path: Path | None = None

    @property
    def tel(self):
        return self.inner.tel

    @tel.setter
    def tel(self, value):
        self.inner.tel = value

    def _record(self, jpeg: bytes) -> None:
        self.calls.append(now_ms())
        if self.frame_path is not None:
            self.frame_path.write_bytes(jpeg)
            self.frame_path = None

    async def stream(self, jpeg, instruction, history):
        self._record(jpeg)
        async for chunk in self.inner.stream(jpeg, instruction, history):
            yield chunk

    async def complete(self, jpeg, instruction, history):
        self._record(jpeg)
        return await self.inner.complete(jpeg, instruction, history)

    @property
    def supports_index(self) -> bool:
        return getattr(self.inner, "supports_index", False)

    async def index(self, jpeg):
        self.calls.append(now_ms())  # counts against the same per-minute limit
        return await self.inner.index(jpeg)

    async def warmup(self) -> None:
        return None  # one warm-up per process (done in amain), like a long-running agent

    async def keep_warm(self) -> None:
        await self.inner.keep_warm()  # reads model info only: not an inference request

    def wait_s(self, rpm: int, now: float | None = None) -> float:
        """Seconds to wait so that one more run can't push the last minute over `rpm` requests."""
        if rpm <= 0:
            return 0.0
        now = now_ms() if now is None else now
        recent = sorted(t for t in self.calls if now - t < 60_000)
        excess = len(recent) + MAX_CALLS_PER_RUN - rpm
        if excess <= 0:
            return 0.0
        return (recent[excess - 1] + 60_000 - now) / 1000


def quota_error(tel: Telemetry, crash) -> str | None:
    """A rate-limit (429) or overload (503) error from the model API during the run, if any.
    These are the provider refusing service, not the agent failing, so the run is repeated."""
    texts = [e.get("error", "") for e in tel.events if e["event"] == "run_error"] + [repr(crash) if crash else ""]
    return next((t for t in texts if any(k in t for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))), None)


def wav_ms(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate() * 1000


def metrics(tel: Telemetry, state, task: dict) -> dict:
    ev = tel.events
    ends = [e for e in ev if e["event"] == "speech_end"]
    actions = [e for e in ev if e["event"] == "action"]
    succ = state.find(task["success"]["event"], task["success"].get("detail"))
    bad = state.find(task["fail_if"]["event"], task["fail_if"].get("detail")) if task.get("fail_if") else None
    t_end = ends[-1]["t_last_voiced"] if ends else None
    if actions and ends:
        # the user's instruction is over when the last utterance before the first action ends
        before = [e for e in ends if e["t"] <= actions[0]["t"]] or ends
        t_end = before[-1]["t_last_voiced"]
    out = {
        "task": task["id"],
        "success": bool(succ) and not bad,
        "wrong_action": bool(bad),
        "first_action_ms": round(actions[0]["t"] - t_end, 1) if actions and t_end else None,
        "completion_ms": round(succ["t"] - t_end, 1) if succ and t_end else None,
        # every request to the model, including background screen-index calls
        "model_calls": sum(1 for e in ev if e["event"] in ("infer_start", "index_start")),
        "index_calls": sum(1 for e in ev if e["event"] == "index_start"),
        "fast_path": any(e["event"] == "fast_click" for e in ev),
        "fast_fallback": any(e["event"] == "fast_fallback" for e in ev),
        "ttft_ms": [e["ttft_ms"] for e in ev if e["event"] == "first_token"],
        "stt_final_ms": [e["stt_ms"] for e in ev if e["event"] == "stt_final"],
        "vad_delay_ms": [e["vad_delay_ms"] for e in ev if e["event"] == "speech_end"],
        "spec_hit": any(e["event"] == "spec_hit" for e in ev),
        "spec_miss": sum(1 for e in ev if e["event"] == "spec_miss"),
        "stale_drops": sum(1 for e in ev if e["event"] == "stale_drop"),
        "transcript": next((e["text"] for e in reversed(ev) if e["event"] == "stt_final"), ""),
        "actions": [e["desc"] for e in actions],
        # the page saw success before the agent did anything: someone else (usually the user's
        # own click) completed the task, so this run says nothing about the agent
        "premature": bool(succ) and (not actions or succ["t"] < actions[0]["t"]),
    }
    return out


async def wait_until_ready(state) -> None:
    """The agent acts on whatever is on screen, so never start unless the page is in front."""
    shown = None
    while (problem := state.problem()) is not None:
        if problem != shown:
            print(f"  waiting: {problem}", flush=True)
            shown = problem
        await asyncio.sleep(0.2)
    if shown:
        await asyncio.sleep(1.0)


async def run_one(mode: str, task: dict, rep: int, args, shared, state) -> dict:
    planner, source, transcribe, backend = shared
    audio = HERE / "audio" / f"{task['id']}.wav"
    nonce = f"{task['id']}-{rep}-{mode}-{time.time():.3f}"
    # move_ms=0: the moving target jumps when we tell it to (below), 250 ms after the speech ends
    state.set_task(task["id"], seed=1000 * rep + zlib.crc32(task["id"].encode()) % 997, move_ms=0, nonce=nonce)
    await asyncio.sleep(args.page_wait)

    log = Path(args.out) / "logs" / f"{mode}-{task['id']}-r{rep}.jsonl"
    log.unlink(missing_ok=True)  # a repeated run replaces the log of the attempt it repeats
    tel = Telemetry(str(log), echo=args.verbose)
    tel.log("page_geometry", **{k: v for k, v in state.page.items() if k != "t"})
    planner.frame_path = log.with_suffix(".jpg")
    latest, intents = LatestFrame(), IntentState()
    observer = ScreenObserver(source, latest, tel, fps=args.fps, max_side=args.max_side)
    planner.tel = tel
    speak = asyncio.Event()  # the recorded instruction starts playing when this is set
    listener = Listener(WavFileSource(str(audio), lead_silence_ms=LEAD_MS, start=speak), transcribe, intents, tel,
                        vad=EnergyVAD(hangover_ms=args.hangover_ms))
    if mode == "concurrent":
        agent = ConcurrentAgent(planner, observer, latest, intents, backend, tel, listener,
                                AgentConfig(fast_path=not args.no_fast_path))
    else:
        agent = SequentialAgent(planner, observer, latest, intents, backend, tel, listener)
    runner = asyncio.create_task(agent.run_forever())
    if mode == "concurrent" and not args.no_fast_path and args.index_wait > 0:
        # A user looks at the screen before speaking, and the concurrent agent watches it all the
        # time. Give it the time to list the page's elements before the voice starts, as it would
        # have in real use. The baseline only looks after the speech, so it gains nothing from
        # waiting. Latency is measured from the end of speech in both modes.
        t0 = now_ms()
        while getattr(agent, "index", None) is None and now_ms() - t0 < args.index_wait * 1000:
            await asyncio.sleep(0.05)
        tel.log("index_wait", ms=round(now_ms() - t0, 1), ready=getattr(agent, "index", None) is not None)
    speak.set()
    t_audio = now_ms()
    if task["id"] == "moving":
        async def jump_after_speech():
            await asyncio.sleep((LEAD_MS + wav_ms(audio) + 250) / 1000)
            state.jump()
        jumper = asyncio.create_task(jump_after_speech())
    deadline = t_audio + LEAD_MS + wav_ms(audio) + args.timeout * 1000
    fail_ev = task.get("fail_if")
    while now_ms() < deadline:
        if state.find(task["success"]["event"], task["success"].get("detail")):
            break
        if fail_ev and state.find(fail_ev["event"], fail_ev.get("detail")):
            break
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.3)
    if task["id"] == "moving":
        jumper.cancel()
    agent.stop.set()
    crash = (await asyncio.gather(runner, return_exceptions=True))[0]
    if isinstance(crash, BaseException):
        tel.log("agent_crash", error=repr(crash))
    else:
        crash = None
    with state.lock:
        for e in state.events:  # what the page itself saw, on the same clock as the agent's events
            tel.log("page_event", page_t=e["t"], page_event=e["event"], detail=e.get("detail"))
    tel.close()
    m = metrics(tel, state, task)
    quota = quota_error(tel, crash)
    m.update(mode=mode, rep=rep, model=planner.name, quota_error=bool(quota),
             invalid=state.left_front or m["premature"] or bool(quota))
    if m["invalid"]:
        why = ("the page recorded success before the agent acted (was the Mac touched?)" if m["premature"]
               else "the model API refused a request (429 quota / 503 overloaded)" if quota
               else "the browser lost focus")
        print(f"SKIP {mode:<10} {task['id']:<9} r{rep}  {why}; this run will be repeated", flush=True)
        return m
    flag = "OK " if m["success"] else "FAIL"
    print(f"{flag} {mode:<10} {task['id']:<9} r{rep}  first_action={m['first_action_ms']} ms  "
          f"done={m['completion_ms']} ms  calls={m['model_calls']}  heard={m['transcript']!r}", flush=True)
    return m


async def amain(args) -> None:
    state = serve(args.port)
    tasks = json.load(open(HERE / "tasks.json"))
    if args.tasks:
        tasks = [t for t in tasks if t["id"] in args.tasks.split(",")]
    missing = [t["id"] for t in tasks if not (HERE / "audio" / f"{t['id']}.wav").exists()]
    if missing:
        sys.exit(f"Missing audio for {missing}. Run: bash bench/make_audio.sh")

    from scogo_agent.actions import PyAutoGuiBackend

    print(f"Loading Whisper '{args.whisper}' and warming up {args.model} ...")
    transcribe = whisper_transcriber(args.whisper)
    tel0 = Telemetry(echo=True)
    planner = GeminiPlanner(args.model, tel0, thinking=args.thinking, media_resolution=args.media_resolution)
    await planner.warmup()
    planner = MeteredPlanner(planner)
    shared = (planner, MssSource(args.monitor), transcribe, PyAutoGuiBackend())

    print(f"\nOpen http://127.0.0.1:{args.port}/ in your browser and make the window full screen.")
    input("Press Enter here, then switch to the browser and click an empty part of the page.\n"
          "The benchmark starts by itself. Don't use the Mac until it finishes. ")

    results = []
    modes = args.modes.split(",")
    for rep in range(args.repeats):
        for task in tasks:
            order = modes if (rep + zlib.crc32(task["id"].encode())) % 2 == 0 else list(reversed(modes))  # alternate order
            for mode in order:
                while True:
                    if (w := planner.wait_s(args.rpm)) > 0:
                        print(f"  pacing: waiting {w:.0f} s to stay under {args.rpm} requests/minute", flush=True)
                        await asyncio.sleep(w)
                    await wait_until_ready(state)
                    m = await run_one(mode, task, rep, args, shared, state)
                    if not m["invalid"]:
                        break
                    await asyncio.sleep(60.0 if m["quota_error"] else 1.0)
                results.append(m)
                await asyncio.sleep(args.gap)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = out / f"results-{stamp}.json"
    json.dump({"model": args.model, "args": vars(args), "results": results}, open(path, "w"), indent=1)
    print(f"\nSaved {path}")
    from analyze import summarise

    print(summarise(path, write_benchmarks_md=not args.no_write))



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--modes", default="concurrent,sequential")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--timeout", type=float, default=12.0)
    ap.add_argument("--gap", type=float, default=3.0, help="pause between runs (free-tier rate limits)")
    ap.add_argument("--page-wait", type=float, default=1.2)
    ap.add_argument("--whisper", default="base.en")
    ap.add_argument("--hangover-ms", type=int, default=400)
    ap.add_argument("--thinking", default="minimal")
    ap.add_argument("--media-resolution", default="high")  # medium misplaced clicks: see BENCHMARKS.md
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--monitor", type=int, default=1)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-fast-path", action="store_true", help="concurrent mode without the screen index")
    ap.add_argument("--index-wait", type=float, default=15.0,
                    help="seconds the concurrent agent may look at the page before the voice starts")
    ap.add_argument("--rpm", type=int, default=15, help="model requests per minute allowed (free tier: 15); 0 = no pacing")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--no-write", action="store_true", help="don't update BENCHMARKS.md")
    ap.add_argument("--verbose", action="store_true")
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
