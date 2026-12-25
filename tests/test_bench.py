"""Benchmark harness checks: false passes, caching and background tabs."""
import sys
import urllib.request
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH))

import server  # noqa: E402
from run_bench import metrics  # noqa: E402
from scogo_agent.telemetry import Telemetry, now_ms  # noqa: E402

TASK = {"id": "submit", "say": "x", "success": {"event": "click", "detail": "submit"}}


def _state_with_success(t):
    st = server.BenchState()
    st.set_task("submit", 1, 0, "n")
    st.events.append({"task": "submit", "event": "click", "detail": "submit", "t": t})
    return st


def test_success_without_any_agent_action_is_premature():
    tel = Telemetry()
    m = metrics(tel, _state_with_success(now_ms()), TASK)
    assert m["success"] and m["premature"]


def test_success_before_first_action_is_premature_after_is_not():
    tel = Telemetry()
    tel.log("speech_end", t_last_voiced=now_ms(), vad_delay_ms=400)
    t_before = now_ms()
    tel.log("action", desc="click 'Submit'")
    t_after = now_ms() + 1
    assert metrics(tel, _state_with_success(t_before - 1), TASK)["premature"]
    assert not metrics(tel, _state_with_success(t_after), TASK)["premature"]


def test_background_tab_cannot_hide_front_tab():
    st = server.BenchState()
    st.report(True, 1470)
    st.report(False, 1470)  # stale background copy polling right after
    assert st.page["front"] and not st.left_front
    st.last_front_t -= server.FRONT_HOLD_MS + 1  # the front tab went quiet: believe front=0 now
    st.report(False, 1470)
    assert not st.page["front"] and st.left_front


def test_every_response_has_no_store_exactly_once():
    from http.server import ThreadingHTTPServer
    import threading

    st = server.BenchState()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(st))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        for path in ("/", "/?task=save&seed=1", "/control?front=1&width=1470"):
            with urllib.request.urlopen(base + path) as r:
                assert r.headers.get_all("Cache-Control") == ["no-store"], path
    finally:
        httpd.shutdown()


def test_pacing_keeps_the_last_minute_under_the_limit():
    from run_bench import MAX_CALLS_PER_RUN, MeteredPlanner

    mp = MeteredPlanner(type("P", (), {"name": "m", "tel": None})())
    assert mp.wait_s(15, now=0) == 0
    mp.calls = [float(i * 1000) for i in range(10)]  # 10 calls at t = 0..9 s
    # 10 recent + MAX_CALLS_PER_RUN for the next run is over 15: wait until enough of the
    # oldest calls are a minute old (call k was made at k seconds)
    excess = 10 + MAX_CALLS_PER_RUN - 15
    assert mp.wait_s(15, now=10_000) == (excess - 1) + 60 - 10
    assert mp.wait_s(0, now=10_000) == 0  # pacing disabled
    mp.calls = mp.calls[: 15 - MAX_CALLS_PER_RUN]
    assert mp.wait_s(15, now=10_000) == 0


def test_quota_error_marks_run():
    from run_bench import quota_error

    tel = Telemetry()
    assert quota_error(tel, None) is None
    tel.log("run_error", error="ClientError('429 RESOURCE_EXHAUSTED')")
    assert quota_error(tel, None)
    assert quota_error(Telemetry(), RuntimeError("429 RESOURCE_EXHAUSTED"))


def test_overloaded_model_marks_run():
    from run_bench import quota_error

    assert quota_error(Telemetry(), RuntimeError("503 UNAVAILABLE high demand"))
