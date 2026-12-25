"""Audio input, voice activity detection and streaming speech-to-text.

Pipeline: 20 ms PCM chunks -> VAD -> utterance buffer -> partial transcripts every
`partial_interval_ms` while the user is speaking -> final transcript at end of speech.

Partial transcripts let the inference loop start *speculatively* before the user has
finished talking. The final transcript then either confirms the speculation (and its
commands run immediately) or replaces it.
"""
from __future__ import annotations

import asyncio
import threading
import wave
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Protocol

import numpy as np

from .state import IntentState
from .telemetry import Telemetry, now_ms

SR = 16000
CHUNK_MS = 20
CHUNK = SR * CHUNK_MS // 1000


@dataclass
class Chunk:
    pcm: np.ndarray  # int16 mono 16 kHz
    t: float         # time the chunk became available (ms)


class AudioSource(Protocol):
    def stream(self) -> AsyncIterator[Chunk]: ...


class MicSource:
    def __init__(self, device: int | str | None = None):
        self.device = device

    async def stream(self) -> AsyncIterator[Chunk]:
        import sounddevice as sd  # lazy: not needed for tests

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Chunk] = asyncio.Queue()

        def cb(indata, frames, t_info, status):  # runs on the audio thread
            pcm = indata[:, 0].copy()
            loop.call_soon_threadsafe(q.put_nowait, Chunk(pcm, now_ms()))

        with sd.InputStream(samplerate=SR, channels=1, dtype="int16", blocksize=CHUNK, device=self.device, callback=cb):
            while True:
                yield await q.get()


class WavFileSource:
    """Plays a 16 kHz mono WAV in real time, so timings match a live speaker. Used by benchmarks."""

    def __init__(self, path: str, lead_silence_ms: int = 300, tail_silence_ms: int = 1200,
                 start: asyncio.Event | None = None):
        self.path = path
        self.start = start  # optional: playback waits for this (the benchmark sets it)
        self.lead = lead_silence_ms
        self.tail = tail_silence_ms

    def load(self) -> np.ndarray:
        with wave.open(self.path, "rb") as w:
            assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, "need 16 kHz mono int16 WAV"
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        lead = np.zeros(SR * self.lead // 1000, dtype=np.int16)
        tail = np.zeros(SR * self.tail // 1000, dtype=np.int16)
        return np.concatenate([lead, pcm, tail])

    async def stream(self) -> AsyncIterator[Chunk]:
        pcm = self.load()
        if self.start is not None:
            await self.start.wait()
        start = now_ms()
        for i in range(0, len(pcm) - CHUNK + 1, CHUNK):
            due = start + (i // CHUNK + 1) * CHUNK_MS
            delay = (due - now_ms()) / 1000
            if delay > 0:
                await asyncio.sleep(delay)
            yield Chunk(pcm[i : i + CHUNK], now_ms())


class EnergyVAD:
    """Adaptive energy VAD. Cheap, no model, good enough for a quiet room.

    `hangover_ms` of silence ends an utterance. It is the floor on how fast we can know the
    user stopped talking, which is why we also act on partial transcripts.
    """

    def __init__(self, start_frames: int = 3, hangover_ms: int = 400, ratio: float = 3.0, min_rms: float = 300.0):
        self.start_frames = start_frames
        self.hangover = hangover_ms // CHUNK_MS
        self.ratio = ratio
        self.min_rms = min_rms
        self.noise = 200.0
        self.voiced_run = 0
        self.silence_run = 0
        self.in_speech = False

    def update(self, pcm: np.ndarray) -> tuple[str | None, bool]:
        """Returns (event, voiced). event is 'start', 'end' or None."""
        rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
        voiced = rms > max(self.min_rms, self.noise * self.ratio)
        if not voiced:
            self.noise = 0.95 * self.noise + 0.05 * rms
        event = None
        if voiced:
            self.voiced_run += 1
            self.silence_run = 0
            if not self.in_speech and self.voiced_run >= self.start_frames:
                self.in_speech = True
                event = "start"
        else:
            self.voiced_run = 0
            if self.in_speech:
                self.silence_run += 1
                if self.silence_run >= self.hangover:
                    self.in_speech = False
                    event = "end"
        return event, voiced


Transcriber = Callable[[np.ndarray], str]


def whisper_transcriber(model_size: str = "base.en", compute_type: str = "int8") -> Transcriber:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type=compute_type)
    lock = threading.Lock()

    def run(pcm: np.ndarray) -> str:
        audio = pcm.astype(np.float32) / 32768.0
        with lock:
            segs, _ = model.transcribe(audio, language="en", beam_size=1, vad_filter=False,
                                       condition_on_previous_text=False, without_timestamps=True)
            return " ".join(s.text.strip() for s in segs).strip()

    run(np.zeros(SR // 2, dtype=np.int16))  # warm-up so the first real call is fast
    return run


class Listener:
    def __init__(self, source: AudioSource, transcribe: Transcriber, intents: IntentState, tel: Telemetry,
                 vad: EnergyVAD | None = None, partial_interval_ms: int = 250, min_partial_ms: int = 400, pause_ms: int = 100):
        self.source = source
        self.transcribe = transcribe
        self.intents = intents
        self.tel = tel
        self.vad = vad or EnergyVAD()
        self.partial_interval = partial_interval_ms
        self.min_partial = min_partial_ms
        self.pause_frames = pause_ms // CHUNK_MS
        self.utterance_id = 0
        self.on_speech_start: Callable[[], None] | None = None

    async def run(self, stop: asyncio.Event) -> None:
        buf: list[np.ndarray] = []
        pre_roll: list[np.ndarray] = []
        last_voiced_t = 0.0
        last_partial_t = 0.0
        partial_task: asyncio.Task | None = None
        pause_heard = False  # one extra partial per pause; only these start speculation
        covered = {"uid": 0, "t_audio_end": 0.0, "text": ""}  # what the newest partial has heard

        async def partial(pcm: np.ndarray, uid: int, t_audio_end: float):
            t0 = now_ms()
            text = await asyncio.to_thread(self.transcribe, pcm)
            if uid != self.utterance_id or not text:
                return
            covered.update(uid=uid, t_audio_end=t_audio_end, text=text)
            self.tel.log("stt_partial", utterance=uid, text=text, stt_ms=round(now_ms() - t0, 1))
            # Whisper can take longer than the pause itself, so what counts is whether the user is
            # quiet now, not whether they were when this partial started
            self.intents.update(text, final=False, utterance_id=uid,
                                paused=self.vad.silence_run >= self.pause_frames and not text.endswith("..."))

        async for ch in self.source.stream():
            if stop.is_set():
                break
            event, voiced = self.vad.update(ch.pcm)
            if voiced:
                last_voiced_t = ch.t
            if event == "start":
                pause_heard = False
                self.utterance_id += 1
                buf = pre_roll[-10:] + [ch.pcm]
                last_partial_t = ch.t
                self.tel.log("speech_start", utterance=self.utterance_id)
                if self.on_speech_start:
                    self.on_speech_start()
            elif self.vad.in_speech:
                buf.append(ch.pcm)
                speech_ms = len(buf) * CHUNK_MS
                if voiced:
                    pause_heard = False
                paused = self.vad.silence_run >= self.pause_frames
                due = paused and not pause_heard
                if (self.vad.silence_run == self.pause_frames and covered["uid"] == self.utterance_id
                        and covered["t_audio_end"] >= last_voiced_t - 400 and not covered["text"].endswith("...")):
                    # the latest partial has probably heard the whole sentence: start planning on it
                    # now. If the next pass or the final transcript differs, that plan is discarded.
                    self.intents.update(covered["text"], final=False, utterance_id=self.utterance_id, paused=True)
                periodic = self.vad.silence_run == 0 and ch.t - last_partial_t >= self.partial_interval
                if speech_ms >= self.min_partial and (due or periodic) and (partial_task is None or partial_task.done()):
                    last_partial_t = ch.t
                    pause_heard = pause_heard or paused
                    partial_task = asyncio.create_task(
                        partial(np.concatenate(buf), self.utterance_id, ch.t))
            elif event == "end":
                uid = self.utterance_id
                pcm = np.concatenate(buf)
                self.tel.log("speech_end", utterance=uid, t_last_voiced=last_voiced_t,
                             vad_delay_ms=round(ch.t - last_voiced_t, 1))
                t0 = now_ms()
                if partial_task and not partial_task.done():
                    await partial_task
                if covered["uid"] == uid and covered["t_audio_end"] >= last_voiced_t + self.pause_frames * CHUNK_MS - 30 and covered["text"]:
                    # the newest partial already heard all the speech plus some silence: it IS the
                    # final transcript, so skip a second Whisper pass (saves its whole latency)
                    text, reused = covered["text"], True
                else:
                    text, reused = await asyncio.to_thread(self.transcribe, pcm), False
                self.tel.log("stt_final", utterance=uid, text=text, stt_ms=round(now_ms() - t0, 1), reused_partial=reused)
                if text:
                    self.intents.update(text, final=True, utterance_id=uid, t_speech_end=last_voiced_t)
                buf = []
            pre_roll = (pre_roll + [ch.pcm])[-10:]


class ScriptedListener:
    """Feeds transcript events on a timeline. Used by tests and the offline simulation."""

    def __init__(self, script: list[tuple[float, str, bool]], intents: IntentState, tel: Telemetry,
                 final_delay_ms: float = 0.0):
        # script: list of (delay_ms_from_start, text, final). For a final entry, the delay is
        # when the user stops talking; the final transcript arrives `final_delay_ms` later
        # (VAD hangover + final STT pass), just like the real Listener.
        self.script = script
        self.intents = intents
        self.tel = tel
        self.final_delay_ms = final_delay_ms

    async def run(self, stop: asyncio.Event) -> None:
        t0 = now_ms()
        uid = 1
        self.tel.log("speech_start", utterance=uid)
        for delay, text, final in self.script:
            wait = (t0 + delay - now_ms()) / 1000
            if wait > 0:
                await asyncio.sleep(wait)
            if final:
                t_end = now_ms()
                if self.final_delay_ms:
                    await asyncio.sleep(self.final_delay_ms / 1000)
                self.tel.log("speech_end", utterance=uid, t_last_voiced=t_end, vad_delay_ms=self.final_delay_ms)
                self.tel.log("stt_final", utterance=uid, text=text, stt_ms=0)
                self.intents.update(text, final=True, utterance_id=uid, t_speech_end=t_end)
                uid += 1
                self.tel.log("speech_start", utterance=uid)
            else:
                self.tel.log("stt_partial", utterance=uid, text=text, stt_ms=0)
                self.intents.update(text, final=False, utterance_id=uid)
        await stop.wait()
