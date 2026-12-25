"""Local server for the benchmark page. Records UI events with the agent's monotonic clock."""
from __future__ import annotations

import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from scogo_agent.telemetry import now_ms

ROOT = Path(__file__).parent / "testapp"
MIN_WIDTH = 1380  # the layout places elements up to this x position


class BenchState:
    def __init__(self) -> None:
        self.control = {"task": "0", "seed": 1, "move_ms": 2500, "nonce": ""}
        self.events: list[dict] = []
        self.lock = threading.Lock()
        self.page = {"t": 0.0, "front": False, "width": 0}  # last report from the browser page
        self.left_front = False  # set if the page lost focus since set_task

    def set_task(self, task: str, seed: int, move_ms: int, nonce: str) -> None:
        with self.lock:
            self.control = {"task": task, "seed": seed, "move_ms": move_ms, "nonce": nonce}
            self.events = []
            self.left_front = False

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

        def do_GET(self):
            if self.path.startswith("/control"):
                q = parse_qs(urlparse(self.path).query)
                if "front" in q:
                    front = q["front"][0] == "1"
                    state.page = {"t": now_ms(), "front": front, "width": int(q["width"][0])}
                    state.left_front = state.left_front or not front
                body = json.dumps(state.control).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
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
