"""Model access. One persistent client, streamed responses, minimal reasoning.

The same model and prompt are used by both the concurrent agent and the sequential baseline,
so benchmark differences come from the architecture, not the model.
"""
from __future__ import annotations

import asyncio
import os
from typing import AsyncIterator, Callable, Protocol

from .telemetry import Telemetry, now_ms

SYSTEM_PROMPT_TEMPLATE = """You control a @OS@ computer by emitting UI actions for the user's instruction.
You see the current screenshot. Respond ONLY with actions, one JSON object per line, no prose, no code fences.

Actions:
{"a":"click","p":[y,x],"t":"<short target label>"}
{"a":"double_click","p":[y,x],"t":"..."}
{"a":"right_click","p":[y,x],"t":"..."}
{"a":"type","text":"<text to type>"}
{"a":"key","keys":["@MOD@","l"]}         (modifier names: @MODS@; keys like enter, tab, esc, space, a-z)
{"a":"scroll","p":[y,x],"dy":-5}          (negative = scroll down)
{"a":"done"}                               (the instruction is fully satisfied on screen)
{"a":"say","text":"<question>"}            (only if the instruction is impossible or ambiguous)

Rules:
- p is [y, x], each normalised to 0-1000 over the screenshot (0,0 = top-left).
- Emit the FIRST action first, as early as possible. Keep it short.
- Emit only actions that are valid on THIS screenshot. If later steps depend on the UI changing,
  stop after the actions you can see and do not emit done; you will get a new screenshot.
- To type into a field, click it first unless it is clearly focused.
- Emit done when the instruction is already complete on screen.
"""


def system_prompt(os_name: str) -> str:
    if os_name == "macOS":
        mod, mods = "cmd", "cmd, ctrl, alt, shift"
    else:
        mod, mods = "ctrl", "ctrl, alt, shift, win"
    return SYSTEM_PROMPT_TEMPLATE.replace("@OS@", os_name).replace("@MOD@", mod).replace("@MODS@", mods)


def current_os() -> str:
    import platform

    return {"Darwin": "macOS", "Windows": "Windows"}.get(platform.system(), "Linux")


SYSTEM_PROMPT = system_prompt(current_os())



class Planner(Protocol):
    name: str

    def stream(self, jpeg: bytes, instruction: str, history: list[str]) -> AsyncIterator[str]: ...

    async def complete(self, jpeg: bytes, instruction: str, history: list[str]) -> str: ...

    async def warmup(self) -> None: ...


def build_user_text(instruction: str, history: list[str]) -> str:
    text = f"Instruction: {instruction}"
    if history:
        text += "\nActions already executed for this instruction:\n" + "\n".join(history[-8:])
    return text


def long_lived_http_client():
    """The SDK's default client closes idle connections after 5 seconds, so almost every spoken
    instruction would pay for a new TCP + TLS handshake. This one keeps them open."""
    try:
        import httpx2 as httpx  # used by recent google-genai releases
    except ImportError:
        import httpx
    return httpx.AsyncClient(timeout=30.0, follow_redirects=True,
                             limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=600.0))


class GeminiPlanner:
    def __init__(self, model: str, tel: Telemetry, api_key: str | None = None, thinking: str = "minimal",
                 media_resolution: str | None = "high", max_output_tokens: int = 256):
        from google import genai
        from google.genai import types

        self.types = types
        self.name = model
        self.tel = tel
        self.client = genai.Client(api_key=api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
                                   http_options=types.HttpOptions(httpx_async_client=long_lived_http_client()))
        self._last_used = 0.0
        tc = None
        if thinking == "minimal":
            tc = types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
        elif thinking == "off":
            tc = types.ThinkingConfig(thinking_budget=0)
        res = {
            "low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
            "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
            "high": types.MediaResolution.MEDIA_RESOLUTION_HIGH,
        }.get(media_resolution or "")
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,  # constant prefix, kept first and identical (cache-friendly)
            temperature=0.0,
            max_output_tokens=max_output_tokens,
            thinking_config=tc,
            media_resolution=res,
        )

    def _contents(self, jpeg: bytes, instruction: str, history: list[str]):
        t = self.types
        return [t.Content(role="user", parts=[
            t.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
            t.Part.from_text(text=build_user_text(instruction, history)),
        ])]

    async def stream(self, jpeg: bytes, instruction: str, history: list[str]) -> AsyncIterator[str]:
        self._last_used = now_ms()
        resp = await self.client.aio.models.generate_content_stream(
            model=self.name, contents=self._contents(jpeg, instruction, history), config=self.config)
        async for chunk in resp:
            if chunk.text:
                yield chunk.text

    async def complete(self, jpeg: bytes, instruction: str, history: list[str]) -> str:
        resp = await self.client.aio.models.generate_content(
            model=self.name, contents=self._contents(jpeg, instruction, history), config=self.config)
        return resp.text or ""

    supports_index = True

    async def index(self, jpeg: bytes) -> str:
        """List the screen's interactive elements (see index.py). Runs in the background when
        the screen settles, never on the path between the end of speech and the click."""
        from .index import INDEX_PROMPT

        cfg = self.config.model_copy(update={"system_instruction": INDEX_PROMPT, "max_output_tokens": 2048})
        t = self.types
        resp = await self.client.aio.models.generate_content(
            model=self.name, contents=[t.Content(role="user", parts=[t.Part.from_bytes(data=jpeg, mime_type="image/jpeg")])],
            config=cfg)
        self._last_used = now_ms()
        return resp.text or ""

    async def warmup(self) -> None:
        """Opens the HTTPS connection (TCP + TLS) and primes caches before the first real request."""
        t0 = now_ms()
        try:
            await self.client.aio.models.generate_content(
                model=self.name, contents="Reply with {\"a\":\"done\"}",
                config=self.types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, max_output_tokens=16,
                                                        thinking_config=self.config.thinking_config))
            self._last_used = now_ms()
            self.tel.log("warmup", model=self.name, ms=round(now_ms() - t0, 1))
        except Exception as e:  # warm-up failures must not stop the agent
            self.tel.log("warmup_failed", error=repr(e))
            print(f"  !! could not reach {self.name}: {e!r}", flush=True)

    async def keep_warm(self, idle_ms: float = 60_000) -> None:
        """Called when the user starts talking. After a long idle spell the server may have closed
        the connection, so reopen it while they speak. Reads model info: no inference credits."""
        if now_ms() - self._last_used < idle_ms:
            return
        self._last_used = now_ms()
        try:
            await self.client.aio.models.get(model=self.name)
            self.tel.log("keep_warm")
        except Exception as e:
            self.tel.log("keep_warm_failed", error=repr(e))


class MockPlanner:
    """Deterministic stand-in with configurable latency, for tests and offline simulation.

    `respond(instruction, history)` returns the lines the 'model' would emit.
    """

    def __init__(self, respond: Callable[[str, list[str]], list[str]], ttft_ms: float = 450.0,
                 line_ms: float = 60.0, name: str = "mock", index_fn: Callable[[], list[str]] | None = None,
                 index_ms: float = 800.0):
        self.respond = respond
        self.index_fn = index_fn
        self.index_ms = index_ms
        self.index_calls = 0
        self.supports_index = index_fn is not None
        self.ttft = ttft_ms
        self.line_ms = line_ms
        self.name = name
        self.calls = 0

    async def stream(self, jpeg: bytes, instruction: str, history: list[str]) -> AsyncIterator[str]:
        self.calls += 1
        lines = self.respond(instruction, history)
        await asyncio.sleep(self.ttft / 1000)
        for i, line in enumerate(lines):
            if i:
                await asyncio.sleep(self.line_ms / 1000)
            half = len(line) // 2  # split lines across chunks, like a real token stream
            yield line[:half]
            yield line[half:] + "\n"

    async def complete(self, jpeg: bytes, instruction: str, history: list[str]) -> str:
        self.calls += 1
        lines = self.respond(instruction, history)
        await asyncio.sleep((self.ttft + self.line_ms * max(0, len(lines) - 1)) / 1000)
        return "\n".join(lines)

    async def index(self, jpeg: bytes) -> str:
        self.index_calls += 1
        await asyncio.sleep(self.index_ms / 1000)
        return "\n".join(self.index_fn() if self.index_fn else [])

    async def warmup(self) -> None:
        return None
