"""The concurrent agent: observe, listen, infer and execute run as independent asyncio tasks.

    observe  -> LatestFrame (single slot, stale frames dropped)
    listen   -> IntentState (versioned; partial + final transcripts)
    infer    -> streams the model, turns each completed JSON line into a Command at once
    execute  -> validates each Command (still current? UI unchanged at the target?) and runs it

Speculation: when a partial transcript is heard during a short pause, inference starts
before the user has finished speaking. Its commands are held back. When the final transcript
arrives and matches, they are released immediately; if it differs, the run is cancelled and
replaced. Nothing speculative ever reaches the mouse or keyboard.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field

import numpy as np

from .actions import Backend, describe, execute
from .model import Planner
from .parser import StreamParser
from .screen import ScreenObserver, region_diff
from .index import ScreenIndex, parse_index, resolve
from .screen import thumb_diff
from .state import Command, Frame, Intent, IntentState, LatestFrame
from .telemetry import Telemetry, now_ms

STOP_WORDS = {"stop", "cancel", "stop it", "never mind", "nevermind", "abort"}


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def same_instruction(a: str, b: str) -> bool:
    """Whisper's partial and final transcripts often differ only in spacing or case
    ("check box" vs "checkbox"); a speculative plan for one is valid for the other."""
    return normalise(a).replace(" ", "") == normalise(b).replace(" ", "")


@dataclass
class AgentConfig:
    speculative: bool = True
    spec_delay_ms: float = 0.0        # extra wait after a pause before we speculate
    spec_min_words: int = 3
    max_steps: int = 6                # model calls per instruction (multi-step tasks)
    settle_ms: float = 350.0          # wait for the UI to react before the next step
    stale_threshold: float = 12.0     # mean abs diff (0-255) around a click target
    check_staleness: bool = True
    # fast path (index.py): list the screen's elements in the background, click simple
    # single-target commands from that list without a model call after speech ends
    fast_path: bool = True
    index_settle_ms: float = 300.0    # the screen must be still this long before it is indexed
    index_change_px: float = 20.0     # changed thumbnail pixels that make the index out of date
    index_min_interval_ms: float = 2000.0  # at most one index call per this interval (credits)
    index_max_screen_change: float = 0.3   # fraction of the screen changed: index no longer trusted


@dataclass
class Run:
    id: int
    intent: Intent
    speculative: bool
    committed: asyncio.Event = field(default_factory=asyncio.Event)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    held: list[Command] = field(default_factory=list)
    pending: int = 0
    idle: asyncio.Event = field(default_factory=asyncio.Event)
    frames: dict[int, np.ndarray] = field(default_factory=dict)
    history: list[str] = field(default_factory=list)
    stale: bool = False
    done: bool = False

    def __post_init__(self):
        self.idle.set()


def report_first_action(tel: Telemetry, intent: Intent, t_action: float, mode: str) -> None:
    if intent.t_speech_end is None:
        return
    ms = t_action - intent.t_speech_end
    tel.log("first_action_latency", utterance=intent.utterance_id, ms=round(ms, 1), mode=mode)
    print(f"  >> first action {ms:,.0f} ms after you stopped speaking  [{mode}]  \"{intent.text}\"", flush=True)


async def supervise(tasks: list[asyncio.Task], stop: asyncio.Event) -> None:
    """Run until `stop` is set. If any loop crashes, stop them all and raise its error, so a
    missing permission or the mouse fail-safe never leaves a half-dead agent running."""
    stopper = asyncio.create_task(stop.wait())
    pending = {stopper, *tasks}
    crash = None
    while not stop.is_set() and crash is None:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        crash = next((t.exception() for t in done if not t.cancelled() and t.exception()), None)
    stop.set()
    for t in (*tasks, stopper):
        t.cancel()
    await asyncio.gather(*tasks, stopper, return_exceptions=True)
    if crash:
        raise crash


class ConcurrentAgent:
    def __init__(self, planner: Planner, observer: ScreenObserver, latest: LatestFrame, intents: IntentState,
                 backend: Backend, tel: Telemetry, listener, config: AgentConfig | None = None):
        self.planner = planner
        self.observer = observer
        self.latest = latest
        self.intents = intents
        self.backend = backend
        self.tel = tel
        self.listener = listener
        self.cfg = config or AgentConfig()
        self.actions: asyncio.Queue[Command] = asyncio.Queue()
        self.run: Run | None = None
        self._run_ids = 0
        self._spec_timer: asyncio.Task | None = None
        self.stop = asyncio.Event()
        self.completed: list[Run] = []
        self.index: ScreenIndex | None = None
        self._last_index_t = -1e18

    # ------------------------------------------------------------------ infer
    async def infer_loop(self) -> None:
        while not self.stop.is_set():
            intent = await self.intents.wait_changed()
            if not intent.text:
                continue
            if intent.final:
                await self._on_final(intent)
            elif self.cfg.speculative:
                self._on_partial(intent)

    def _on_partial(self, intent: Intent) -> None:
        if self._spec_timer and not self._spec_timer.done():
            self._spec_timer.cancel()
        if not intent.paused:
            return  # still talking: a call now would almost certainly be thrown away
        if normalise(intent.text) in STOP_WORDS:  # stopping early is always safe, so don't wait
            self._cancel_run("user said stop")
            self.tel.log("stopped", utterance=intent.utterance_id)
            return
        if len(intent.text.split()) < self.cfg.spec_min_words:
            return
        run = self.run
        if run and run.committed.is_set() and not run.finished.is_set():
            return  # a confirmed task is running; only a finished instruction or "stop" replaces it
        if run and run.intent.utterance_id == intent.utterance_id and same_instruction(run.intent.text, intent.text):
            return  # already speculating on this text
        if self._fast_target(intent.text) is not None:
            return  # the screen index already answers this: no need to spend a model call

        async def fire(version: int):
            await asyncio.sleep(self.cfg.spec_delay_ms / 1000)
            cur = self.intents.current
            if cur.version != version or cur.final:
                return
            if self.run and self.run.committed.is_set() and not self.run.finished.is_set():
                return
            self._cancel_run("superseded by newer partial")
            self._start_run(cur, speculative=True)

        self._spec_timer = asyncio.create_task(fire(intent.version))

    async def _on_final(self, intent: Intent) -> None:
        if self._spec_timer and not self._spec_timer.done():
            self._spec_timer.cancel()
        if normalise(intent.text) in STOP_WORDS:
            self._cancel_run("user said stop")
            self.tel.log("stopped", utterance=intent.utterance_id)
            return
        hit = self._fast_target(intent.text)
        if hit is not None:
            self._cancel_run("fast path")
            self._start_fast_run(intent, *hit)
            return
        run = self.run
        if (run and run.speculative and not run.committed.is_set()
                and run.intent.utterance_id == intent.utterance_id
                and same_instruction(run.intent.text, intent.text)):
            run.intent = intent  # carries t_speech_end for the metrics
            self.tel.log("spec_hit", run_id=run.id, utterance=intent.utterance_id, held=len(run.held))
            self._commit(run)
            return
        if run and run.speculative:
            self.tel.log("spec_miss", run_id=run.id, spec_text=run.intent.text, final_text=intent.text)
        self._cancel_run("new final instruction")
        self._start_run(intent, speculative=False)

    # ------------------------------------------------------------- fast path
    def _fast_target(self, text: str):
        """(element, index) if the screen index answers this instruction with certainty."""
        idx = self.index
        if not (self.cfg.fast_path and idx and idx.elements):
            return None
        cur = self.latest._frame
        if cur is not None and cur.id != idx.frame.id:
            changed = thumb_diff(cur.thumb, idx.frame.thumb) / max(1, cur.thumb.size)
            if changed > self.cfg.index_max_screen_change:
                return None  # a different screen: the list no longer describes it
        el = resolve(text, idx.elements)
        return (el, idx) if el is not None else None

    def _start_fast_run(self, intent: Intent, el, idx: ScreenIndex) -> Run:
        self._run_ids += 1
        run = Run(id=self._run_ids, intent=intent, speculative=False)
        run.committed.set()
        self.run = run
        self.tel.log("run_start", run_id=run.id, utterance=intent.utterance_id, text=intent.text,
                     speculative=False, intent_version=intent.version, fast=True)
        cmd = Command(action="click", point=el.center, target=el.label, run_id=run.id,
                      intent_version=intent.version, utterance_id=intent.utterance_id,
                      frame_id=idx.frame.id, t_parsed=now_ms())
        self.tel.log("fast_click", run_id=run.id, target=el.label, point=[round(v, 1) for v in el.center],
                     index_frame=idx.frame.id, index_age_ms=round(now_ms() - idx.t_ready, 1))
        run.task = asyncio.create_task(self._fast_task(run, cmd, idx))
        return run

    async def _fast_task(self, run: Run, cmd: Command, idx: ScreenIndex) -> None:
        run.frames = {idx.frame.id: idx.frame.image}  # the stale check compares against the indexed frame
        # The newest published frame can be ~70 ms old (15 FPS), so a button that moved just now
        # would still look unmoved. Capture once more (~50 ms) so the stale check sees the screen
        # as it is at click time. Found in the benchmark: a target that jumped 60 ms before the
        # click was missed without this.
        await asyncio.to_thread(self.observer.refresh_now)
        self._enqueue(run, cmd)
        await run.idle.wait()
        if not run.stale:
            run.done = True
            self.tel.log("run_end", run_id=run.id, done=True, steps=0, fast=True)
            run.finished.set()
            self.completed.append(run)
            if self.run is run:
                self.run = None
            return
        # the target changed since the index was taken: do it the normal way, on a fresh frame
        self.tel.log("fast_fallback", run_id=run.id, reason="target changed since indexing")
        self.index = None
        await self._run_task(run)

    async def index_loop(self) -> None:
        """Keep a list of the screen's elements up to date, cheaply: only when the screen has
        changed and then stayed still, only while no instruction is being carried out, and at
        most once per `index_min_interval_ms`."""
        if not (self.cfg.fast_path and getattr(self.planner, "supports_index", False)):
            return
        while not self.stop.is_set():
            await asyncio.sleep(0.05)
            f = self.latest._frame
            if f is None or (self.run and not self.run.finished.is_set()):
                continue
            if now_ms() - f.t < self.cfg.index_settle_ms:
                continue  # still changing
            if self.index and (f.id == self.index.frame.id or
                               thumb_diff(f.thumb, self.index.frame.thumb) <= self.cfg.index_change_px):
                continue  # the list still describes this screen
            if now_ms() - self._last_index_t < self.cfg.index_min_interval_ms:
                continue
            self._last_index_t = t0 = now_ms()
            self.tel.log("index_start", frame_id=f.id)
            try:
                text = await self.planner.index(f.jpeg)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.tel.log("index_error", frame_id=f.id, error=repr(e))
                continue
            els = parse_index(text)
            self.index = ScreenIndex(frame=f, elements=els, t_ready=now_ms())
            self.tel.log("index_ready", frame_id=f.id, elements=len(els), ms=round(now_ms() - t0, 1),
                         labels=[e.label for e in els][:60])

    def _start_run(self, intent: Intent, speculative: bool) -> Run:
        self._run_ids += 1
        run = Run(id=self._run_ids, intent=intent, speculative=speculative)
        if not speculative:
            run.committed.set()
        self.run = run
        self.tel.log("run_start", run_id=run.id, utterance=intent.utterance_id, text=intent.text,
                     speculative=speculative, intent_version=intent.version)
        run.task = asyncio.create_task(self._run_task(run))
        return run

    def _commit(self, run: Run) -> None:
        run.committed.set()
        self.tel.log("commit", run_id=run.id, utterance=run.intent.utterance_id)
        for cmd in run.held:
            self._enqueue(run, cmd)
        run.held.clear()

    def _cancel_run(self, reason: str) -> None:
        run = self.run
        if run and not run.finished.is_set():
            if run.task:
                run.task.cancel()
            run.finished.set()
            self.tel.log("run_cancel", run_id=run.id, reason=reason)
        self.run = None

    def _enqueue(self, run: Run, cmd: Command) -> None:
        run.pending += 1
        run.idle.clear()
        self.actions.put_nowait(cmd)

    def _frame_for_inference(self) -> Frame:
        frame = self.latest.get()
        if frame is None:
            frame = self.observer.refresh_now()
        return frame

    async def _run_task(self, run: Run) -> None:
        try:
            for step in range(self.cfg.max_steps):
                frame = self._frame_for_inference()
                run.frames = {frame.id: frame.image}  # only the frame this step is based on
                run.stale = False
                parser = StreamParser()
                t0 = now_ms()
                first = True
                self.tel.log("infer_start", run_id=run.id, step=step, frame_id=frame.id,
                             frame_age_ms=round(t0 - frame.t, 1), speculative=not run.committed.is_set())
                async for chunk in self.planner.stream(frame.jpeg, run.intent.text, run.history):
                    if first:
                        self.tel.log("first_token", run_id=run.id, step=step, ttft_ms=round(now_ms() - t0, 1))
                        first = False
                    if run.stale:
                        break  # UI moved under us: abandon this generation, re-plan on a fresh frame
                    for cmd in parser.feed(chunk):
                        self._emit(run, cmd, frame, step)
                if not run.stale:
                    for cmd in parser.flush():
                        self._emit(run, cmd, frame, step)
                self.tel.log("infer_end", run_id=run.id, step=step, total_ms=round(now_ms() - t0, 1),
                             parse_errors=len(parser.errors))
                if run.done and not (run.pending or run.held or run.stale):
                    break
                # later steps need the effects of earlier actions, so they wait for the commit
                await run.committed.wait()
                await run.idle.wait()
                if run.stale:
                    run.done = False  # "done" assumed a click that was dropped, so plan again
                if run.done:
                    break
                await self._settle()
            # a speculative run that already finished planning stays alive until the final
            # transcript confirms it (commit) or replaces it (cancel)
            await run.committed.wait()
            await run.idle.wait()
            self.tel.log("run_end", run_id=run.id, done=run.done, steps=step + 1)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # keep the agent alive if one request fails
            self.tel.log("run_error", run_id=run.id, error=repr(e))
            if run.committed.is_set():
                print(f"  !! model request failed: {e!r}", flush=True)
        finally:
            run.finished.set()
            self.completed.append(run)
            if self.run is run:
                self.run = None

    def _emit(self, run: Run, cmd: Command, frame: Frame, step: int) -> None:
        cmd.run_id = run.id
        cmd.intent_version = run.intent.version
        cmd.utterance_id = run.intent.utterance_id
        cmd.frame_id = frame.id
        cmd.t_parsed = now_ms()
        self.tel.log("cmd_parsed", run_id=run.id, step=step, action=cmd.action, desc=describe(cmd))
        if cmd.action == "done":
            run.done = True
            return
        if cmd.action == "say":
            self.tel.log("say", run_id=run.id, text=cmd.text)
            run.done = True
            return
        if run.committed.is_set():
            self._enqueue(run, cmd)
        else:
            run.held.append(cmd)

    async def _settle(self) -> None:
        """Give the UI a moment to react, but continue as soon as a frame newer than our last
        action shows a change (the observer only publishes changed frames)."""
        deadline = now_ms() + self.cfg.settle_ms
        while now_ms() < deadline:
            cur = self.latest._frame
            if cur is not None and cur.id > self._last_action_frame_id:
                await asyncio.sleep(0.08)  # let animations land; the slot keeps refreshing
                return
            await asyncio.sleep(0.01)

    _last_action_frame_id: int = 0

    # ---------------------------------------------------------------- execute
    async def execute_loop(self) -> None:
        while not self.stop.is_set():
            cmd = await self.actions.get()
            run = self.run
            owner = run if run and run.id == cmd.run_id else None
            if owner is None or not owner.committed.is_set():
                self.tel.log("drop_cancelled", run_id=cmd.run_id, desc=describe(cmd))
                continue
            if self._is_stale(owner, cmd):
                owner.stale = True
                self.tel.log("stale_drop", run_id=cmd.run_id, desc=describe(cmd))
            else:
                try:
                    t_done = await asyncio.to_thread(execute, self.backend, cmd, self.tel)
                except Exception as e:
                    if type(e).__name__ == "FailSafeException":
                        raise  # mouse pushed into a corner: run_forever shuts everything down
                    self.tel.log("action_failed", run_id=cmd.run_id, desc=describe(cmd), error=repr(e))
                    print(f"  !! action failed: {describe(cmd)}: {e!r}", flush=True)
                    owner.pending = 0
                    self._cancel_run("action failed")
                    continue
                if not owner.history:
                    report_first_action(self.tel, owner.intent, t_done, "concurrent")
                owner.history.append(describe(cmd))
                cur = self.latest._frame
                self._last_action_frame_id = cur.id if cur else 0
            owner.pending -= 1
            if owner.pending <= 0:
                owner.pending = 0
                owner.idle.set()

    def _is_stale(self, run: Run, cmd: Command) -> bool:
        if run.stale:
            return True
        if not (self.cfg.check_staleness and cmd.point):
            return False
        base = run.frames.get(cmd.frame_id)
        cur = self.latest._frame  # peek without marking consumed
        if base is None or cur is None or cur.id == cmd.frame_id:
            return False
        if base.shape != cur.image.shape:
            return True
        diff = region_diff(base, cur.image, cmd.point)
        if diff > self.cfg.stale_threshold:
            self.tel.log("stale_region", run_id=run.id, diff=round(diff, 1), frame_id=cmd.frame_id, now_frame=cur.id)
            return True
        return False

    # -------------------------------------------------------------------- run
    async def run_forever(self) -> None:
        await self.planner.warmup()
        keep_warm = getattr(self.planner, "keep_warm", None)
        if keep_warm:
            def on_speech_start() -> None:
                self._warm_task = asyncio.create_task(keep_warm())
            self.listener.on_speech_start = on_speech_start
        tasks = [
            asyncio.create_task(self.observer.run(self.stop), name="observe"),
            asyncio.create_task(self.listener.run(self.stop), name="listen"),
            asyncio.create_task(self.infer_loop(), name="infer"),
            asyncio.create_task(self.execute_loop(), name="execute"),
            asyncio.create_task(self.index_loop(), name="index"),
        ]
        try:
            await supervise(tasks, self.stop)
        finally:
            # an in-flight model request must not outlive the agent: it would keep using
            # credits (and the per-minute quota) after the user has moved on
            leftovers = [t for t in (self.run.task if self.run else None, self._spec_timer,
                                     getattr(self, "_warm_task", None)) if t and not t.done()]
            for t in leftovers:
                t.cancel()
            await asyncio.gather(*leftovers, return_exceptions=True)
