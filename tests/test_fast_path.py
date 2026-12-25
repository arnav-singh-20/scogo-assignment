"""Screen-index fast path: simple clicks without a model call after speech ends."""
import asyncio
import json

import pytest

from scogo_agent.agent import AgentConfig, ConcurrentAgent
from scogo_agent.audio import ScriptedListener
from scogo_agent.index import Element, colour_name, parse_index, resolve
from scogo_agent.model import MockPlanner
from scogo_agent.screen import ScreenObserver
from scogo_agent.sim import FakeScreenSource, FakeUIBackend, default_ui, oracle_planner_fn, wait_until
from scogo_agent.state import IntentState, LatestFrame
from scogo_agent.telemetry import Telemetry, now_ms

LABELS = {"blue": "Submit", "red": "Delete", "green": "Save"}

ELEMENTS = [
    Element("Submit", "button", "blue", (441, 375, 495, 453)),
    Element("Save", "button", "green", (618, 443, 670, 511)),
    Element("Cancel", "button", "grey", (630, 217, 684, 294)),
    Element("Delete", "button", "red", (736, 169, 790, 245)),
    Element("Settings", "tab", "white", (284, 650, 337, 733)),
    Element("Remember me", "link", "black", (531, 148, 552, 238)),
    Element("Account ▾", "button", "purple", (657, 696, 712, 793)),
]


def test_resolve_simple_commands():
    assert resolve("Press the green Save button.", ELEMENTS).label == "Save"
    assert resolve("Click the blue submit button.", ELEMENTS).label == "Submit"
    assert resolve("Open the Settings tab.", ELEMENTS).label == "Settings"
    assert resolve("Tick the Remember Me check box.", ELEMENTS).label == "Remember me"
    assert resolve("Click the red delete button, no, click the green save button.", ELEMENTS).label == "Save"


def test_resolve_refuses_anything_uncertain():
    assert resolve("Open the Account menu and click Logout", ELEMENTS) is None  # two steps
    assert resolve("Type Hello World in the name field.", ELEMENTS) is None
    assert resolve("Scroll down and click load more.", ELEMENTS) is None
    assert resolve("Click the red save button", ELEMENTS) is None  # colour contradicts the screen
    assert resolve("Click the download button", ELEMENTS) is None  # not on this screen
    assert resolve("Click the save button at the top", ELEMENTS) is None  # extra words: ask the model
    twins = ELEMENTS + [Element("Save", "button", "grey", (100, 100, 150, 200))]
    assert resolve("Click the save button", twins) is None  # ambiguous
    assert resolve("Click the green save button", twins).label == "Save"  # colour disambiguates


def test_parse_index_and_colours():
    text = '{"l":"Save","k":"button","c":"#45a153","b":[618,443,670,511]}\nnot json\n{"l":"x","b":[5,5,1,1]}'
    els = parse_index(text)
    assert [e.label for e in els] == ["Save"] and els[0].colour == "green"
    assert colour_name("#3a6ae6") == "blue" and colour_name("#dc423a") == "red" and colour_name("#6b7385") == "grey"


def index_lines(ui):
    def fn():
        out = []
        for w in ui.widgets:
            y0, x0, y1, x1 = w.box
            b = [y0 / ui.h * 1000, x0 / ui.w * 1000, y1 / ui.h * 1000, x1 / ui.w * 1000]
            out.append(json.dumps({"l": LABELS[w.name], "k": "button", "c": "#%02x%02x%02x" % w.color, "b": b}))
        return out
    return fn


def build(script, final_delay_ms=400.0, ttft=600.0):
    ui = default_ui()
    tel = Telemetry()
    latest, intents = LatestFrame(), IntentState()
    obs = ScreenObserver(FakeScreenSource(ui, now_ms), latest, tel, fps=30, max_side=480)
    backend = FakeUIBackend(ui)
    planner = MockPlanner(oracle_planner_fn(ui), ttft_ms=ttft, line_ms=40, index_fn=index_lines(ui), index_ms=200)
    listener = ScriptedListener(script, intents, tel, final_delay_ms=final_delay_ms)
    agent = ConcurrentAgent(planner, obs, latest, intents, backend, tel, listener, AgentConfig(settle_ms=150))
    return ui, tel, agent, backend, planner


async def run(agent, until, timeout=5.0):
    task = asyncio.create_task(agent.run_forever())
    ok = await wait_until(until, timeout)
    agent.stop.set()
    await asyncio.wait_for(task, 3)
    return ok


@pytest.mark.asyncio
async def test_fast_path_clicks_at_the_final_transcript_without_a_model_call():
    script = [(1200, "click the green", False), (1500, "click the green save button", False),
              (1700, "click the green save button", True)]
    ui, tel, agent, backend, planner = build(script)
    assert await run(agent, lambda: "green" in ui.pressed)
    # the half-heard "click the green" may start one speculative call (it can't be matched yet);
    # once the partial names the button, no further model call is made
    assert planner.calls <= 1
    assert planner.index_calls >= 1
    fast = tel.first("fast_click")
    assert fast is not None and tel.first("action")["run_id"] == fast["run_id"]
    end = tel.first("speech_end")["t_last_voiced"]
    # the click lands when the final transcript arrives (400 ms here), not 400 ms + model time
    assert tel.first("action")["t"] - end < 550


@pytest.mark.asyncio
async def test_fast_path_falls_back_to_the_model_when_the_target_moved():
    script = [(1500, "click the green save button", True)]
    ui, tel, agent, backend, planner = build(script, final_delay_ms=0)
    task = asyncio.create_task(agent.run_forever())
    assert await wait_until(lambda: agent.index is not None, 3)
    agent.cfg.index_min_interval_ms = 1e9  # no re-index: the list is now out of date
    ui.move("green", 150, 300)
    await wait_until(lambda: "green" in ui.pressed, 4)
    agent.stop.set()
    await asyncio.wait_for(task, 3)
    assert "green" in ui.pressed
    assert tel.first("fast_fallback") is not None or tel.first("fast_click") is None
    assert planner.calls >= 1  # the model planned the click on a fresh frame
    old = (630, 600)  # centre of the old green box in pixels
    assert not any(c.point and abs(c.point[0] / 1000 * ui.h - old[0]) < 5 and abs(c.point[1] / 1000 * ui.w - old[1]) < 5
                   for c in backend.done)


@pytest.mark.asyncio
async def test_complex_instruction_still_uses_the_model():
    script = [(1500, "click the red delete button and then click the green save button", True)]
    ui, tel, agent, backend, planner = build(script, final_delay_ms=0)
    assert await run(agent, lambda: "green" in ui.pressed)
    assert tel.first("fast_click") is None and planner.calls >= 1


@pytest.mark.asyncio
async def test_fast_click_rechecks_a_target_that_moved_just_before_the_click():
    """The target moves after the last published frame but before the click: a fresh capture
    must catch it, so the old position is never clicked."""
    script = [(2500, "click the green save button", True)]
    ui, tel, agent, backend, planner = build(script, final_delay_ms=0)
    task = asyncio.create_task(agent.run_forever())
    assert await wait_until(lambda: agent.index is not None, 2)
    agent.cfg.index_min_interval_ms = 1e9
    # freeze the regular capture loop: only a forced (pre-click) capture can see the move
    orig = agent.observer.capture_once
    agent.observer.capture_once = lambda force=False: orig(force=True) if force else None
    ui.move("green", 150, 300)
    await wait_until(lambda: "green" in ui.pressed, 4)
    agent.stop.set()
    await asyncio.wait_for(task, 3)
    assert tel.first("fast_fallback") is not None
    assert "green" in ui.pressed
