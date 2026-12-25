"""Local server for the benchmark page. Records UI events with the agent's monotonic clock."""
from __future__ import annotations

import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

if __package__ is None or __package__ == "":  # run directly: python bench/server.py
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scogo_agent.telemetry import now_ms  # noqa: E402

ROOT = Path(__file__).parent / "testapp"
MIN_WIDTH = 1380  # the layout places elements up to this x position
FRONT_HOLD_MS = 500  # a background copy of the page can't override the front tab for this long


class BenchState:
    def __init__(self) -> None:
        self.control = {"task": "0", "seed": 1, "move_ms": 2500, "nonce": "", "jump": False}
        self.events: list[dict] = []
        self.lock = threading.Lock()
        self.page = {"t": 0.0, "front": False, "width": 0, "height": 0, "top": 0}  # last report from the browser page
        self.left_front = False  # set if the page lost focus since set_task
        self.last_front_t = -1e18  # when a tab last reported being in front

    def report(self, front: bool, width: int, height: int = 0, top: int = 0) -> None:
        """A page polling /control says whether it is the focused, visible tab.

        Stale background copies of the page (other tabs, old windows) poll too and always say
        front=0. Ignore them while the real front tab is reporting, or they would hide it."""
        t = now_ms()
        with self.lock:
            if front:
                self.last_front_t = t
            elif t - self.last_front_t < FRONT_HOLD_MS:
                return
            # top = where the page's content starts on screen (browser toolbar height)
            self.page = {"t": t, "front": front, "width": width, "height": height, "top": top}
            self.left_front = self.left_front or not front

    def set_task(self, task: str, seed: int, move_ms: int, nonce: str) -> None:
        with self.lock:
            self.control = {"task": task, "seed": seed, "move_ms": move_ms, "nonce": nonce, "jump": False}
            self.events = []
            self.left_front = False

    def jump(self) -> None:
        """Tell the page to move the target of the `moving` task now."""
        with self.lock:
            self.control = {**self.control, "jump": True}

    def problem(self) -> str | None:
        """Why the page can't be tested right now, or None if it is ready."""
        if now_ms() - self.page["t"] > 1500:
            return "the benchmark page isn't open in a browser"
        if not self.page["front"]:
            return "the browser isn't in front: switch to it and click an empty part of the page"
        if self.page["width"] < MIN_WIDTH:
            return f"the page is too narrow ({self.page['width']} px, needs {MIN_WIDTH}): use full screen or zoom out"
        return None

    def find(self, event: str, detail: str | None = None) -> dict | None:
        with self.lock:
            for e in self.events:
                if e["event"] == event and (detail is None or e.get("detail") == detail):
                    return e
        return None


def make_handler(state: BenchState):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(ROOT), **kw)

        def log_message(self, *a):  # keep the terminal clean
            pass

        def end_headers(self):
            # every response, once: the browser must never show an old saved copy of the page
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_GET(self):
            if self.path.startswith("/control"):
                q = parse_qs(urlparse(self.path).query)
                if "front" in q:
                    num = lambda k: int(float(q.get(k, ["0"])[0]))
                    state.report(q["front"][0] == "1", num("width"), num("height"), num("top"))
                body = json.dumps(state.control).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/?") or self.path == "/":
                self.path = "/index.html"
            return super().do_GET()

        def do_POST(self):
            if self.path == "/event":
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                data["t"] = now_ms()
                with state.lock:
                    if data.get("task") == state.control["task"]:
                        state.events.append(data)
                self.send_response(204)
                self.end_headers()

    return Handler


def serve(port: int = 8765) -> BenchState:
    state = BenchState()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return state


if __name__ == "__main__":
    import time

    serve()
    print("Benchmark page: http://127.0.0.1:8765/")
    while True:
        time.sleep(1)
