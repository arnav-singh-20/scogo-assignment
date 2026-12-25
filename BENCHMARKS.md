# Benchmarks

## What is measured

**Primary metric: end of speech → first executed action.** The clock starts at the last voiced
20 ms audio chunk (when the speaker actually stopped talking) and stops when the first mouse or
keyboard action has been performed. Scogo confirmed this definition. Time to task completion
(the page confirming success) is reported alongside it.

Both modes use the **same model, prompt, speech-to-text, warmed-up client and parser**. Only the
architecture differs:

| | Sequential baseline | Concurrent agent |
|---|---|---|
| Starts thinking | after the final transcript | at a short pause, on the partial transcript (speculative) |
| Screenshot | taken and encoded on demand | already captured and encoded |
| Model response | waits for the full response | streamed; acts on each completed line |
| Final STT pass | skipped when the last partial already covers the speech | same (shared listener) |
| UI changed mid-generation | not checked, would click the old position | drops the stale action and re-plans |

## Setup

- Machine: _fill in, e.g. MacBook Air M2, 16 GB, macOS 15_
- Network: _fill in, e.g. home Wi-Fi, ~40 ms to Google_
- Model: shown in the results header (`--model`)
- Speech: `faster-whisper base.en` (int8, CPU), energy VAD with a 400 ms hangover
- Screen: captured at 15 FPS, sent as 1280 px JPEG (quality 70), media resolution `high` (`medium` put clicks ~200 px too low on the real screen; see below)
- Tasks: 10 tasks on a local test page (`bench/testapp`). Its layout is randomised per repeat but
  is identical for both modes within a repeat. Instructions are recorded WAVs (macOS `say`), so
  every run hears exactly the same audio, played in real time.

| Task | Instruction | Tests |
|---|---|---|
| submit, delete, save | "Click the blue submit button" … | single click among distractors |
| remember | "Tick the remember me checkbox" | small target |
| settings | "Open the settings tab" | tab bar |
| type | "Type hello world in the name field" | click and type |
| logout | "Open the account menu and click log out" | two steps: the second needs a new screenshot |
| loadmore | "Scroll down and click load more" | scroll, then click below the fold |
| moving | "Click the download button" | the button jumps right after the user stops speaking |
| change | "Click the red delete button, no, click the green save button" | correction mid-sentence; clicking Delete counts as a failure |

The `moving` task favours the baseline: the button jumps about 250 ms after speech ends, before the
baseline has taken its screenshot. The concurrent agent has usually started planning by then, so it
has to drop its click and call the model again. Expect it to be slower on this one task.

Reproduce:

```bash
bash bench/make_audio.sh
python bench/run_bench.py --repeats 3      # writes the table below
```

## Results

<!-- RESULTS:START -->
Model: `gemini-3.5-flash-lite` · runs: 60 · file: `results-20261225-191222.json`

| Mode | Success | First action p50 (ms) | p90 | Task done p50 (ms) | p90 | Model calls / task | TTFT p50 (ms) |
|---|---|---|---|---|---|---|---|
| concurrent | 27/30 | 3,357 | 5,840 | 4,859 | 8,491 | 3.0 | 2,646 |
| sequential | 29/30 | 3,313 | 6,393 | 3,991 | 9,593 | 1.3 | 2,805 |

First-action latency (median): **3,313 ms → 3,357 ms**, -1% lower with the same model.

Per task (median first action, ms):

| Task | concurrent | sequential |
|---|---|---|
| submit | 1,777 (3/3 ok) | 5,463 (3/3 ok) |
| delete | 3,398 (2/3 ok) | 3,210 (3/3 ok) |
| remember | 4,344 (2/3 ok) | 3,934 (3/3 ok) |
| settings | 3,357 (3/3 ok) | 2,706 (3/3 ok) |
| save | 3,127 (3/3 ok) | 3,184 (3/3 ok) |
| type | 4,759 (3/3 ok) | 3,927 (3/3 ok) |
| logout | 1,888 (3/3 ok) | 4,633 (2/3 ok) |
| loadmore | 2,748 (2/3 ok) | 2,887 (3/3 ok) |
| moving | 6,950 (3/3 ok) | 3,956 (3/3 ok) |
| change | 2,259 (3/3 ok) | 5,733 (3/3 ok) |

Concurrent mode: speculation confirmed in 20/30 runs, 8 speculative runs discarded, 3 stale actions dropped before execution. Wrong actions executed (all modes): 0.
<!-- RESULTS:END -->

## Offline simulation (pipeline check, not Gemini numbers)

`python bench/simulate.py` runs the real agent code against a fake screen, a scripted transcript
timeline and a mock model with a fixed 600 ms time to first token, a 400 ms VAD hangover and a
250 ms final STT pass. It checks the logic and shows how much latency the architecture can hide
for that model latency. It does not measure Gemini.

```
scenario   mode          first action p50    ok  model calls
simple     sequential             1318 ms   5/5          1.0
simple     concurrent              651 ms   5/5          2.0
correction sequential             1317 ms   5/5          1.0
correction concurrent             1252 ms   5/5          3.0
```

- **simple**: the transcript was stable before the user stopped, so the speculative run had
  finished planning by the time the final transcript confirmed it. The first action landed
  right when speech-end was confirmed (hangover + STT ≈ 650 ms) instead of 650 ms + model time.
- **correction**: the speculation was wrong ("red"), so it was discarded and nothing was
  clicked. The gain shrinks to what streaming and the pre-encoded frame save. Correct behaviour
  costs latency here, by design.
- The extra model calls are the cost of speculation. This simulation uses a scripted transcript;
  with the real listener, only a pause in the speech triggers a speculative call
  (`test_long_instruction_does_not_call_model_per_partial`).

## Findings

_To be written from the measured results: median and p90 for each mode, which stages dominate
the remaining latency (from the `first_token`, `stt_final` and `speech_end` events in the logs),
the speculation hit rate, and any failures._
