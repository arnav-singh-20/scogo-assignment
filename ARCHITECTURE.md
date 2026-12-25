# Architecture

## The problem with the usual loop

Most computer-use agents run one step at a time:

```
wait for the user to finish → screenshot → encode → upload → wait for the whole model response → parse → act → repeat
```

Every stage waits for the one before it, so the latencies add up. With a voice interface it gets
worse: the agent cannot know the user has finished until it has heard a stretch of silence (the
VAD "hangover"), then it runs speech-to-text on the whole utterance, and only then does the
screenshot and model call even start.

This agent keeps the same model and removes the waiting. Perception, listening, inference and
execution run as four independent asyncio tasks that talk through two small pieces of shared
state.

```
                ┌───────────────┐   newest frame only    ┌──────────────────┐
  screen ─────► │   observe     │ ─────────────────────► │                  │
  (mss, 15 fps) │ change detect │      LatestFrame       │                  │
                │ JPEG encode   │     (single slot)      │      infer       │  streamed JSONL   ┌──────────────┐
                └───────────────┘                        │                  │ ─── Commands ───► │   execute    │──► mouse /
                ┌───────────────┐   versioned intent     │ speculate on     │   (one per line,  │ stale check  │    keyboard
  mic ────────► │    listen     │ ─────────────────────► │ pause partials,  │    as soon as     │ owner check  │   (pyautogui)
  (16 kHz)      │ VAD + Whisper │      IntentState       │ commit on final  │    complete)      └──────────────┘
                │ partial/final │                        └──────────────────┘
                └───────────────┘
```

Code map: `scogo_agent/screen.py` (observe), `audio.py` (listen), `agent.py` (infer + execute),
`baseline.py` (the sequential loop), `model.py` (Gemini client and prompt), `parser.py` (streaming
command parser), `actions.py` (mouse and keyboard), `state.py` (shared state), `telemetry.py`
(timestamps for every stage).

## The four loops

### observe: perception with back-pressure

- Captures the screen with `mss` at 15 FPS (configurable).
- Each capture is reduced to a 160-pixel-wide grayscale thumbnail and compared with the last
  published frame by **counting changed pixels**. An average over the whole screen missed small
  but important changes, such as a single button changing colour, so it counts instead.
- Only changed frames are published, and they are JPEG-encoded (1280 px long side, quality 70)
  **at capture time, in a worker thread**, so the inference loop never waits for encoding.
- Published frames go into `LatestFrame`, a single-slot buffer. A new frame overwrites the old
  one; nothing ever queues. This is the answer to "the screen streams at 30 FPS but the model
  handles 2 FPS": the model always gets the newest frame and old frames are dropped (the
  `dropped` counter shows how many).

### listen: streaming speech

- 20 ms PCM chunks from the microphone go through an adaptive energy VAD.
- While the user speaks, the utterance so far is re-transcribed every 250 ms with
  `faster-whisper` running locally (`base.en`, int8). Each result is a **partial transcript**.
  After 100 ms of silence the newest partial is marked as heard during a pause, and one extra
  partial is taken to check it.
- The utterance ends after 400 ms of silence (the hangover). If the newest partial already
  covers all of the speech, it becomes the final transcript directly; otherwise one last
  Whisper pass runs. Skipping the redundant pass takes the final STT step off the critical path.
- Every transcript update creates a new `Intent` version in `IntentState`, so older work can be
  recognised as out of date.

### infer: speculative, streamed inference

- When a partial transcript heard during a pause has at least 3 words, inference starts
  **speculatively**, before the 400 ms hangover confirms the user has finished. Partials heard
  while the user is still talking never call the model, because they are about to change.
- Commands from a speculative run are **held, never executed**. When the final transcript
  arrives:
  - same text → the run is committed and its held commands are released at once (`spec_hit`);
  - different text (the user corrected themselves) → the run is cancelled, its HTTP stream is
    closed, and a new run starts on the final text (`spec_miss`).
- The model streams one JSON action per line. `StreamParser` turns each line into a `Command`
  the moment the newline arrives, so the first click can run while the model is still writing
  the rest of its answer.
- Multi-step tasks (open a menu, then choose an item) loop: after this step's actions have run,
  the loop waits for the UI to react (the next changed frame, at most 350 ms) and calls the model
  again with the new screenshot and the list of actions already taken, up to 6 steps.
- Requests reuse one client and connection. The SDK's default client drops idle connections after
  5 seconds, which is shorter than the gap between most instructions, so the agent supplies its own
  with a 10-minute limit. If it has been idle for a minute, it reconnects as soon as speech starts.
  A warm-up call at start-up opens the TLS connection
  before the first real instruction. The system prompt is kept identical and first on every
  call so it is cache-friendly, but it is only a few hundred tokens, likely below the minimum size
  for Gemini's implicit caching. The measured win comes from connection reuse, not caching.
- Reasoning is set to the minimum (`thinking_level=MINIMAL`) and output is capped at 256 tokens.

### index: the fast path (model off the critical path for simple clicks)

The first full benchmark showed that the model's time to first token (above 1 s on every call,
median ~2.8 s) was ~85 % of the delay, and that speculation could not hide it: an instruction is
only about 2 s long, and the target is named at the very end. So for simple commands the model
now does its work **before** the instruction instead of after it:

- `index_loop` watches the latest frame. When the screen has changed (more than 20 changed
  thumbnail pixels since the last index) and then stayed still for 300 ms, and no instruction is
  being carried out, it asks the same model once to list every visible interactive element with
  its label, kind, colour and bounding box (`scogo_agent/index.py`). At most one such call every
  2 s; a static screen costs nothing.
- When the final transcript arrives, `resolve` checks whether it is a simple single-target
  command ("click/press/open/tick … X", optionally with a colour, optionally after a correction
  such as "… no, click the green save button") whose words match exactly one listed element. If
  so, the agent clicks the centre of that element's box at once: no model call after the speech.
- It refuses whenever it is not certain: typing, scrolling, two steps ("and", "then"), extra
  words, an unknown or contradicting colour, two matching elements, or a screen that changed by
  more than 30 % since the index. Those go to the normal model path below, unchanged.
- Safety is the same as for model clicks: just before the click the agent captures one fresh
  frame (~50 ms) and the executor compares the target region in the indexed frame with it. If
  the target moved since the list was made, the click is dropped and the instruction is planned
  by the model on a fresh screenshot (`fast_fallback`).
- When a partial transcript heard at a pause already resolves against the index, no speculative
  model call is made: the list already has the answer.

Measured: simple clicks went from a median of ~3.3 s to **~480 ms** after the end of speech, of
which 400 ms is the silence hangover (BENCHMARKS.md).

### execute: validate, then act

Before a command runs, the executor checks that it is still valid:

1. **Ownership**: it belongs to the current, committed run. Commands from a cancelled or
   superseded run are dropped (`drop_cancelled`).
2. **Staleness**: for anything with coordinates, the region around the target (about 4% of the
   screen) in the frame the model looked at is compared with the newest frame. If that area has
   changed (mean difference above 12/255), the UI moved while the model was generating. The
   command is dropped (`stale_drop`) and the run re-plans on a fresh screenshot instead of
   clicking where the button used to be. A `done` that came with the dropped click is ignored.

Coordinates are normalised to 0–1000 (`[y, x]`, Gemini's convention for spatial output) and
mapped to logical screen points, so Retina scaling on macOS is handled. pyautogui's fail-safe
stays on: moving the mouse into a screen corner aborts.

## Answers to the four hard questions

| Question | Design |
|---|---|
| Screen at 30 FPS, model at 2 FPS: back-pressure? | Single-slot `LatestFrame`. Capture, change detection and encoding run on their own; the model always reads the newest frame and unread frames are overwritten, so memory and latency stay flat. |
| The UI changes while the model is generating a click | Every command carries the ID of the frame it was planned on. The executor compares the target region in that frame with the newest frame and drops the command if it changed, then re-plans on a fresh screenshot. |
| The user changes the instruction mid-sentence | Intents are versioned. Speculative runs are never executed until the final transcript confirms them. A changed transcript cancels the in-flight model stream. Saying "stop" or "cancel" cancels everything. |
| Staying aware without burning inference credits | Perception is local and free: capture, diffing and encoding cost no API calls. The model is called only when there is an instruction to act on, plus one index call when the screen has changed and settled (only while idle, at most every 2 s), so an idle agent on a static screen makes zero model calls. Speculation costs one call per pause in the speech, not one per partial transcript, and is skipped when the index already answers the instruction. |

## The baseline

`baseline.py` is the traditional loop, run with **the same STT, the same model, the same prompt,
the same warmed-up client and the same parser**: wait for the final transcript → take a
screenshot → encode → call the model without streaming → parse → execute → repeat. That way the
benchmark measures the architecture, not a different model.

## Measuring

Every stage writes a timestamped event (`time.perf_counter_ns`) to `logs/*.jsonl`: speech
start/end, partial/final transcripts, run start, first token, each parsed command, each action,
stale drops, speculation hits and misses. **Latency is measured from the last voiced audio chunk
(when the user actually stopped talking) to the first executed action**. The challenge does not
define the measurement; I chose this one because it is the delay a user feels.
Task-completion time is reported separately. See `BENCHMARKS.md`.

## Failures

- If any loop crashes (for example, a missing permission), all loops stop and the error is shown.
- Moving the mouse into a screen corner stops the agent.
- A failed action or model request ends that instruction; the agent keeps listening.
- "Stop" acts on a partial transcript, because stopping early is safe. Unfinished speech never
  cancels a task that is already confirmed.

## Known limits

- A pause longer than the 400 ms hangover ends the instruction. "Click the red button ... no, the
  green one" with a long pause can click red before the correction is heard.

- The energy VAD suits a quiet room; noisy environments would need Silero or WebRTC VAD.
- The 400 ms hangover is the floor on knowing an utterance has ended. Speculation hides model
  latency inside it but cannot remove it. A shorter hangover lowers latency but risks cutting
  users off mid-sentence.
- The staleness check is visual. It catches moved or replaced targets, but not a change that
  looks identical (for example, a different but same-looking dialog).
- Whisper runs on the CPU. On Apple Silicon `base.en` is fast enough for 250 ms partials;
  `tiny.en` trades accuracy for speed.
- The fast path only covers simple single-target clicks whose words match one listed element
  exactly (English, label text). Everything else still waits for the model, which on this model
  and key means 2–6 s. A list made just before a big screen change is out of date until the
  screen settles and is listed again (at least 2 s later); until then the agent uses the model.
- The index makes model calls on screen changes even if the user never speaks; they are rate
  limited (idle only, every 2 s at most) but not free.
