# Low-latency voice computer-use agent

A computer-use agent that watches the screen continuously, listens to spoken instructions and
performs mouse and keyboard actions. The target is **under one second from the end of speech to
the first action**, without changing the underlying model.

On my setup (`gemini-3.5-flash-lite`, free tier, MacBook Air M2) it reaches that target for simple
click commands: over 60 benchmark runs, the median first action was **604 ms** for the concurrent
agent against **3,401 ms** for the traditional loop with the same model, and simple clicks took a
median of ~480 ms. Typing, multi-step and scroll tasks still wait for the model (2–6 s). Details,
costs and failures are in [BENCHMARKS.md](BENCHMARKS.md). The design runs perception, listening,
inference and execution as concurrent loops instead of one sequential loop:

- **observe**: captures the screen, detects changes and pre-encodes only changed frames into a
  single-slot buffer, so the model always reads the newest frame and nothing queues up.
- **listen**: local streaming Whisper turns speech into partial transcripts while you speak.
- **infer**: starts the model speculatively when the speaker pauses, streams the response,
  and turns each JSON line into an action the moment it is complete.
- **execute**: checks every action is still valid (not superseded, target not moved) before
  clicking or typing.
- **index** (the fast path): when the screen changes and settles, the same model lists every
  visible element in the background, so a simple command like "click the green save button" is
  matched locally and clicked as soon as the transcript is final, with no model call after speech.

A sequential baseline (screenshot → model → wait → act) using the same model is included, and a
benchmark compares the two. Design: [ARCHITECTURE.md](ARCHITECTURE.md) · Results:
[BENCHMARKS.md](BENCHMARKS.md)

## Setup (macOS; written to support Windows, not yet tested there)

```bash
git clone [https://github.com/arnav-singh-20/scogo-voice-agent.git](https://github.com/arnav-singh-20/scogo-assignment)
cd scogo-voice-agent
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # add your Gemini API key
python -m scogo_agent models                             # optional: models your key can use
```

macOS permissions (System Settings → Privacy & Security), granted to your terminal app:

- **Screen Recording**: to see the screen
- **Accessibility**: to move the mouse and type
- **Microphone**: to hear you

Restart the terminal after granting them.

## Run

```bash
python -m scogo_agent run                         # concurrent agent, speak into the mic
python -m scogo_agent run --mode sequential       # baseline, same model
python -m scogo_agent run --text                  # type instructions instead of speaking
python -m scogo_agent run --dry-run               # plan and log actions without performing them
python -m scogo_agent run --model gemini-3.5-flash-lite --whisper tiny.en --hangover-ms 300
```

After each instruction the terminal prints the measured delay, for example
`>> first action 2,748 ms after you stopped speaking [concurrent]`. Every event is logged with
timestamps to `logs/run-*.jsonl`.

Say **"stop"** or **"cancel"** to abort the current instruction. Move the mouse into a screen
corner to stop all automation immediately (pyautogui fail-safe).

## Benchmark

```bash
bash bench/make_audio.sh             # macOS: turns each task into a WAV with `say`
                                     # other OS: python bench/record.py <task_id>
python bench/run_bench.py --repeats 3
```

Open `http://127.0.0.1:8765/` full-screen in a browser when asked. The runner plays each recorded
instruction in real time, runs both modes on the same randomised page layout, records when each
UI event happens, and writes the results table into `BENCHMARKS.md`.

The runner waits until the page is in front and wide enough, and repeats a run if the browser loses
focus. `python bench/probe_latency.py` shows how much of the latency is the model and the network.

No display, microphone or API key? `python bench/simulate.py` runs the same agent code against a
fake screen and a mock model to check the logic.

## Tests

```bash
pytest -q
```

They cover the streaming parser, back-pressure, change detection, VAD, a real WAV through the
listener, speculation hits, mid-sentence corrections (the first, wrong instruction is never
executed), "stop", stale-target handling when a button moves during or after generation, crashes
and the fail-safe, and
concurrent vs sequential on the same mock model.

## Layout

```
scogo_agent/   agent.py (infer + execute loops), baseline.py, screen.py, audio.py, model.py,
               parser.py, actions.py, state.py, telemetry.py, sim.py, cli.py
bench/         testapp/ (benchmark page), tasks.json, make_audio.sh, record.py, server.py,
               run_bench.py, probe_latency.py, analyze.py, simulate.py
tests/         test_core.py
```
