import asyncio

import numpy as np
import pytest

from scogo_agent.agent import AgentConfig, ConcurrentAgent
from scogo_agent.audio import EnergyVAD, ScriptedListener, CHUNK
from scogo_agent.baseline import SequentialAgent
from scogo_agent.model import MockPlanner
from scogo_agent.parser import StreamParser
from scogo_agent.screen import ScreenObserver, region_diff
from scogo_agent.sim import FakeScreenSource, FakeUIBackend, default_ui, oracle_planner_fn, wait_until
from scogo_agent.state import Frame, IntentState, LatestFrame
from scogo_agent.telemetry import Telemetry, now_ms


# ---------------------------------------------------------------- parser
def test_parser_emits_commands_as_lines_complete():
    p = StreamParser()
    assert p.feed('{"a":"click","p":[100,') == []
    out = p.feed('200],"t":"ok"}\n{"a":"ty')
    assert len(out) == 1 and out[0].action == "click" and out[0].point == (100.0, 200.0)
    out = p.feed('pe","text":"hi"}\n')
    assert out[0].action == "type" and out[0].text == "hi"


def test_parser_rejects_bad_lines_and_fences():
    p = StreamParser()
    out = p.feed('```json\n{"a":"click"}\n{"a":"fly"}\n{"a":"click","p":[2000,5]}\nnot json\n{"a":"done"}\n```\n')
    assert [c.action for c in out] == ["done"]
    assert len(p.errors) == 4


def test_parser_key_string():
    c = StreamParser().feed('{"a":"key","keys":"cmd+l"}\n')[0]
    assert c.keys == ["cmd", "l"]


# ---------------------------------------------------------- back-pressure
def test_latest_frame_drops_unread_frames():
    lf = LatestFrame()
    img = np.zeros((2, 2, 3), np.uint8)
    for i in range(30):
        lf.replace(Frame(id=i, t=0, image=img, thumb=img[..., 0].astype(np.float32)))
    assert lf.get().id == 29
    assert lf.dropped == 29


def test_observer_publishes_only_on_change():
    ui = default_ui()
    ui.noise = False
    tel = Telemetry()
    obs = ScreenObserver(FakeScreenSource(ui, lambda: 0), LatestFrame(), tel, max_side=320)
    obs.keepalive_ms = 1e9
    assert obs.capture_once() is not None
    assert obs.capture_once() is None          # nothing changed
    ui.pressed.append("blue")
    assert obs.capture_once() is not None      # changed -> published


def test_region_diff_detects_moved_target():
    ui = default_ui()
    ui.noise = False
    a = ui.render(0)
    p = ui.norm_center("blue")
    ui.move("blue", 0, 300)
    b = ui.render(0)
    assert region_diff(a, b, p) > 12
    assert region_diff(a, a, p) == 0


def test_vad_start_and_end():
    vad = EnergyVAD(hangover_ms=100)
    loud = (np.sin(np.arange(CHUNK) / 3) * 8000).astype(np.int16)
    quiet = np.zeros(CHUNK, np.int16)
    events = [vad.update(quiet)[0] for _ in range(5)] + [vad.update(loud)[0] for _ in range(5)] + [vad.update(quiet)[0] for _ in range(8)]
    assert events.count("start") == 1 and events.count("end") == 1


# ------------------------------------------------------- agent harness
def build(script, mode="concurrent", ttft=300.0, cfg=None, final_delay_ms=400.0):
    ui = default_ui()
    tel = Telemetry()
    latest = LatestFrame()
    intents = IntentState()
    obs = ScreenObserver(FakeScreenSource(ui, now_ms), latest, tel, fps=30, max_side=480)
    backend = FakeUIBackend(ui)
    planner = MockPlanner(oracle_planner_fn(ui), ttft_ms=ttft, line_ms=40)
    listener = ScriptedListener(script, intents, tel, final_delay_ms=final_delay_ms)
    if mode == "concurrent":
        agent = ConcurrentAgent(planner, obs, latest, intents, backend, tel, listener, cfg or AgentConfig(settle_ms=150))
    else:
        agent = SequentialAgent(planner, obs, latest, intents, backend, tel, listener, settle_ms=150)
    return ui, tel, agent, backend, planner


async def run_agent(agent, until, timeout=5.0):
    task = asyncio.create_task(agent.run_forever())
    ok = await wait_until(until, timeout)
    agent.stop.set()
    await asyncio.wait_for(task, 3)
    return ok


def e2e(tel):
    end = tel.first("speech_end")["t_last_voiced"]
    act = tel.first("action")
    return act["t"] - end


@pytest.mark.asyncio
async def test_concurrent_speculation_hit_acts_fast():
    script = [(100, "click the", False), (250, "click the blue button", False), (700, "click the blue button", True)]
    ui, tel, agent, backend, _ = build(script, ttft=300)
    assert await run_agent(agent, lambda: "blue" in ui.pressed)
    assert tel.first("spec_hit") is not None
    # speculation started ~450 ms before speech end, so the action lands within the 400 ms
    # final-transcript delay instead of 400 ms + 300 ms model latency
    assert e2e(tel) < 600, e2e(tel)


@pytest.mark.asyncio
async def test_mid_sentence_change_never_executes_speculation():
    script = [(100, "click the red button", False), (500, "click the red button no the blue", False),
              (900, "click the red button no the blue button", True)]
    ui, tel, agent, backend, _ = build(script, ttft=300)
    assert await run_agent(agent, lambda: "blue" in ui.pressed)
    assert "red" not in ui.pressed
    assert all(c.target != "red button" for c in backend.done)


@pytest.mark.asyncio
async def test_stop_cancels_everything():
    script = [(100, "click the green button", True), (150, "stop", True)]
    ui, tel, agent, backend, _ = build(script, ttft=600, final_delay_ms=0)
    await run_agent(agent, lambda: tel.first("stopped") is not None, timeout=2)
    await asyncio.sleep(0.8)
    assert backend.done == []


@pytest.mark.asyncio
async def test_stale_click_is_dropped_and_replanned():
    """The target moves while the model is generating. The old coordinates must not be clicked."""
    script = [(100, "click the blue button", True)]
    ui, tel, agent, backend, _ = build(script, ttft=400, final_delay_ms=0, cfg=AgentConfig(speculative=False, settle_ms=150))

    async def mover():
        await asyncio.sleep(0.25)   # during generation
        ui.move("blue", 0, 400)

    asyncio.create_task(mover())
    assert await run_agent(agent, lambda: "blue" in ui.pressed, timeout=6)
    assert tel.first("stale_drop") is not None
    assert len([c for c in backend.done if c.action == "click"]) == 1  # one click, at the new position


@pytest.mark.asyncio
async def test_concurrent_beats_sequential_with_same_model():
    script = [(100, "click the", False), (250, "click the blue button", False), (700, "click the blue button", True)]
    ui_c, tel_c, agent_c, _, _ = build(script, mode="concurrent", ttft=300)
    assert await run_agent(agent_c, lambda: "blue" in ui_c.pressed)
    ui_s, tel_s, agent_s, _, _ = build(script, mode="sequential", ttft=300)
    assert await run_agent(agent_s, lambda: "blue" in ui_s.pressed)
    assert e2e(tel_c) < e2e(tel_s)


# ------------------------------------------------------------ listener
@pytest.mark.asyncio
async def test_listener_partials_and_final_from_wav(tmp_path):
    import wave
    from scogo_agent.audio import Listener, WavFileSource, SR

    t = np.arange(int(SR * 1.2)) / SR
    tone = (np.sin(2 * np.pi * 220 * t) * 6000).astype(np.int16)
    path = tmp_path / "cmd.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(tone.tobytes())

    def fake_stt(pcm):  # longer audio -> longer transcript, like a real streaming decoder
        return "click the blue button" if len(pcm) > SR * 0.9 else "click the"

    tel, intents = Telemetry(), IntentState()
    lis = Listener(WavFileSource(str(path), tail_silence_ms=800), fake_stt, intents, tel,
                   vad=EnergyVAD(hangover_ms=300), partial_interval_ms=200)
    stop = asyncio.Event()
    task = asyncio.create_task(lis.run(stop))
    assert await wait_until(lambda: intents.current.final, 4)
    stop.set(); task.cancel()
    assert intents.current.text == "click the blue button"
    assert tel.first("stt_partial") is not None
    end = tel.first("speech_end")
    assert 250 <= end["vad_delay_ms"] <= 400
    assert tel.first("stt_final")["reused_partial"] is True


@pytest.mark.asyncio
async def test_long_instruction_does_not_call_model_per_partial(tmp_path):
    """Partials change all through a long sentence; only the one heard at the pause may cost a call."""
    import wave
    from scogo_agent.audio import Listener, WavFileSource, SR

    t = np.arange(int(SR * 3.0)) / SR
    path = tmp_path / "long.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.sin(2 * np.pi * 220 * t) * 6000).astype(np.int16).tobytes())
    words = "please go and click the big blue button".split()

    def growing_stt(pcm):
        voiced = np.count_nonzero(np.abs(pcm) > 100) / SR
        return " ".join(words[: max(1, int(voiced / 0.33))])

    ui, tel, agent, _, planner = build([], ttft=300)
    agent.listener = Listener(WavFileSource(str(path), tail_silence_ms=1500), growing_stt,
                              agent.intents, tel, vad=EnergyVAD(hangover_ms=400))
    assert await run_agent(agent, lambda: "blue" in ui.pressed, timeout=8)
    assert tel.first("spec_hit") is not None
    assert planner.calls <= 2, planner.calls


@pytest.mark.asyncio
async def test_target_moves_after_speculative_plan_finished():
    """The model has already answered "click, done" when the button jumps: re-plan, don't give up."""
    script = [(100, "click the blue button", False), (600, "click the blue button", True)]
    ui, tel, agent, backend, _ = build(script, ttft=100)

    async def mover():
        await asyncio.sleep(0.75)
        ui.move("blue", 0, 400)

    asyncio.create_task(mover())
    assert await run_agent(agent, lambda: "blue" in ui.pressed)
    assert tel.first("stale_drop") is not None
    assert len(backend.done) == 1


@pytest.mark.asyncio
async def test_unfinished_speech_does_not_cancel_confirmed_task():
    script = [(50, "click the blue button", True), (200, "so anyway I was saying", False)]
    ui, tel, agent, _, _ = build(script, ttft=400, final_delay_ms=0)
    assert await run_agent(agent, lambda: "blue" in ui.pressed)


@pytest.mark.asyncio
async def test_failsafe_stops_the_agent():
    class FailSafeException(Exception):
        pass

    ui, tel, agent, backend, _ = build([(50, "click the blue button", True)], ttft=50, final_delay_ms=0)

    def boom(cmd):
        raise FailSafeException()

    backend.run = boom
    with pytest.raises(FailSafeException):
        await asyncio.wait_for(agent.run_forever(), 3)


@pytest.mark.asyncio
async def test_failed_action_does_not_hang_the_agent():
    script = [(50, "click the blue button", True), (600, "click the green button", True)]
    ui, tel, agent, backend, _ = build(script, ttft=50, final_delay_ms=0)
    real, first = backend.run, []

    def flaky(cmd):
        if not first:
            first.append(1)
            raise RuntimeError("boom")
        real(cmd)

    backend.run = flaky
    assert await run_agent(agent, lambda: "green" in ui.pressed)
    assert tel.first("action_failed") is not None


def test_env_file_model_is_used(tmp_path):
    import os, subprocess, sys
    from pathlib import Path

    (tmp_path / ".env").write_text("SCOGO_MODEL=my-model\n")
    env = {k: v for k, v in os.environ.items() if k != "SCOGO_MODEL"} | {"PYTHONPATH": str(Path(__file__).parent.parent)}
    out = subprocess.run([sys.executable, "-c", "from scogo_agent.cli import DEFAULT_MODEL; print(DEFAULT_MODEL)"],
                         cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "my-model"


def test_parser_does_not_wait_for_newline():
    p = StreamParser()
    assert [c.action for c in p.feed('{"a":"type","text":"a } b"}')] == ["type"]
    assert [c.action for c in p.feed('\n{"a":"done"}\n')] == ["done"]
    assert p.flush() == [] and p.errors == []


@pytest.mark.asyncio
async def test_stop_acts_on_a_partial():
    script = [(50, "click the green button", True), (200, "stop", False)]
    ui, tel, agent, backend, _ = build(script, ttft=500, final_delay_ms=0)
    await run_agent(agent, lambda: tel.first("stopped") is not None, timeout=2)
    assert backend.done == []


def test_model_connection_outlives_idle_periods():
    from scogo_agent.model import long_lived_http_client

    assert long_lived_http_client()._transport._pool._keepalive_expiry >= 300


@pytest.mark.asyncio
async def test_done_after_a_dropped_click_still_replans():
    """Real responses deliver whole lines per chunk, so "done" can land right after the drop."""
    script = [(100, "click the blue button", True)]
    ui, tel, agent, backend, planner = build(script, final_delay_ms=0)

    async def whole_lines(jpeg, instruction, history):
        lines = planner.respond(instruction, history)
        await asyncio.sleep(0.4)
        for line in lines:
            yield line + "\n"
            await asyncio.sleep(0.04)

    planner.stream = whole_lines

    async def mover():
        await asyncio.sleep(0.25)
        ui.move("blue", 0, 400)

    asyncio.create_task(mover())
    assert await run_agent(agent, lambda: "blue" in ui.pressed)
    assert tel.first("stale_drop") is not None


@pytest.mark.asyncio
async def test_speculation_works_with_slow_speech_to_text(tmp_path):
    """On a MacBook Air one Whisper pass takes over 300 ms, longer than the pause before the end of
    speech is confirmed. Planning must still start before that confirmation."""
    import time, wave
    from scogo_agent.audio import Listener, WavFileSource, SR

    t = np.arange(int(SR * 1.8)) / SR
    path = tmp_path / "slow.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.sin(2 * np.pi * 220 * t) * 6000).astype(np.int16).tobytes())

    def slow_stt(pcm):
        time.sleep(0.33)
        voiced = np.count_nonzero(np.abs(pcm) > 100) / SR
        return "Click the..." if voiced < 1.0 else "Click the blue button."

    ui, tel, agent, _, planner = build([], ttft=300)
    agent.listener = Listener(WavFileSource(str(path), tail_silence_ms=1500), slow_stt,
                              agent.intents, tel, vad=EnergyVAD(hangover_ms=400))
    assert await run_agent(agent, lambda: "blue" in ui.pressed, timeout=8)
    start, end = tel.first("run_start"), tel.first("speech_end")
    assert start["speculative"] and start["t"] - end["t_last_voiced"] < 300
    assert planner.calls == 1


@pytest.mark.asyncio
async def test_stopping_mid_request_leaves_no_model_call_running():
    script = [(100, "click the green button", True)]
    ui, tel, agent, backend, _ = build(script, ttft=2000, final_delay_ms=0)
    await run_agent(agent, lambda: tel.first("infer_start") is not None, timeout=2)
    run = agent.run or (agent.completed[-1] if agent.completed else None)
    assert run is not None and run.task.done()


def test_spacing_difference_keeps_speculation():
    from scogo_agent.agent import same_instruction

    assert same_instruction("Tick the Remember Me check box.", "Tick the Remember Me checkbox.")
    assert not same_instruction("Open the Account menu and click Log", "Open the Account menu and click Logout")
