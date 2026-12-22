"""The traditional sequential loop, used as the benchmark baseline.

    wait for the final transcript -> capture screenshot -> encode -> send to model
    -> wait for the complete response -> parse -> execute every action -> repeat

Same STT, same model, same prompt, same persistent client as the concurrent agent.
"""
from __future__ import annotations

import asyncio

from .actions import Backend, describe, execute
from .agent import report_first_action
from .model import Planner
from .parser import StreamParser
from .screen import ScreenObserver
from .state import IntentState, LatestFrame
from .telemetry import Telemetry, now_ms


class SequentialAgent:
    def __init__(self, planner: Planner, observer: ScreenObserver, latest: LatestFrame, intents: IntentState,
                 backend: Backend, tel: Telemetry, listener, max_steps: int = 6, settle_ms: float = 350.0):
        self.planner = planner
        self.observer = observer
        self.latest = latest
        self.intents = intents
        self.backend = backend
        self.tel = tel
        self.listener = listener
        self.max_steps = max_steps
        self.settle_ms = settle_ms
        self.stop = asyncio.Event()
        self._run_ids = 0

    async def handle(self, text: str, utterance_id: int, intent=None) -> None:
        self._run_ids += 1
        rid = self._run_ids
        history: list[str] = []
        self.tel.log("run_start", run_id=rid, utterance=utterance_id, text=text, speculative=False)
        for step in range(self.max_steps):
            t0 = now_ms()
            frame = await asyncio.to_thread(self.observer.refresh_now)  # screenshot + encode on demand
            self.tel.log("infer_start", run_id=rid, step=step, frame_id=frame.id, capture_ms=round(now_ms() - t0, 1))
            t1 = now_ms()
            text_out = await self.planner.complete(frame.jpeg, text, history)
            self.tel.log("first_token", run_id=rid, step=step, ttft_ms=round(now_ms() - t1, 1))  # == full response
            parser = StreamParser()
            cmds = parser.feed(text_out + "\n")
            self.tel.log("infer_end", run_id=rid, step=step, total_ms=round(now_ms() - t1, 1), parse_errors=len(parser.errors))
            done = False
            for cmd in cmds:
                cmd.run_id, cmd.utterance_id, cmd.frame_id, cmd.t_parsed = rid, utterance_id, frame.id, now_ms()
                self.tel.log("cmd_parsed", run_id=rid, step=step, action=cmd.action, desc=describe(cmd))
                if cmd.action in ("done", "say"):
                    done = True
                    break
                t_done = await asyncio.to_thread(execute, self.backend, cmd, self.tel)
                if not history and intent is not None:
                    report_first_action(self.tel, intent, t_done, "sequential")
                history.append(describe(cmd))
            if done:
                break
            await asyncio.sleep(self.settle_ms / 1000)
        self.tel.log("run_end", run_id=rid, steps=step + 1)

    async def loop(self) -> None:
        while not self.stop.is_set():
            intent = await self.intents.wait_changed()
            if intent.final and intent.text:
                await self.handle(intent.text, intent.utterance_id, intent)

    async def run_forever(self) -> None:
        await self.planner.warmup()
        tasks = [asyncio.create_task(self.listener.run(self.stop)), asyncio.create_task(self.loop())]
        await self.stop.wait()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
