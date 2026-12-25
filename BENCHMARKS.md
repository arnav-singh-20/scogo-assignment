# Benchmarks

## What is measured

**Primary metric: end of speech → first executed action.** The clock starts at the last voiced
20 ms audio chunk (when the speaker actually stopped talking) and stops when the first mouse or
keyboard action has been performed. The challenge does not define the measurement; this is my
choice, because it is the delay a user actually feels. Time to task completion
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

- Machine: MacBook Air (M2, 8 GB), macOS 26.6.2, built-in 2560 × 1664 display (1470 × 956 points),
  Chrome in full screen with the toolbar and bookmarks bar visible (page content starts 155 pt down)
- Network: home Wi-Fi, ~142 ms round trip to the Gemini API without inference (median of 3)
- API: Gemini free tier, 15 requests/minute. The runner paces itself between runs (`--rpm 15`),
  never inside a measured run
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

First-action latency (median), sequential → concurrent: **3,313 ms → 3,357 ms**, 1% higher with the same model.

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

From the full run above (`results-20261225-191222.json`, 30 runs per mode, 25 Dec 2026).
Every pass was checked against the page's own event log: the page recorded the agent's click or
typing after the agent acted, and there were no mouse presses the agent did not make.

**1. On this model and key, the concurrent agent was not faster overall.** Median first action
was 3,357 ms (concurrent) vs 3,313 ms (sequential); p90 5,840 vs 6,393 ms. Success was 27/30 vs
29/30. The per-task medians swing both ways (submit 1,777 vs 5,463 ms, moving 6,950 vs 3,956 ms),
but with 3 runs per task and the model's spread below, those per-task differences are noise.

**2. Where the time goes** (medians over runs with an action, measured from the last voiced audio):

| Stage | Concurrent | Sequential |
|---|---|---|
| Final transcript ready | +496 ms | +510 ms |
| Model call that produced the first action starts | +253 ms | +554 ms |
| Waiting for the model's first token | 2,646 ms | 2,816 ms |
| Parse + execute the click | 50 ms | 15 ms |

The model's time to first token is about 85 % of the delay, and it varies a lot: p10/p90 of
1,395/4,925 ms (concurrent) and 2,077/5,905 ms (sequential) for the same kind of request. A
separate 12-call test on one fixed screenshot ranged from 1.3 s to 4.6 s.

**3. What the concurrent design does save.** When the speculative guess matched the final
transcript and its first plan was used (16 of 30 runs), the model call started at +172 ms instead
of +554 ms, about 380 ms earlier, and those runs had a median first action of 2,748 ms. That
saving is real but smaller than the model's run-to-run variation, so 30 runs cannot show it in
the overall median. The other 14 runs lost time to:
- wrong guesses on a half-heard partial ("click Log" → "Logout", "Tyke Hello World", "settings to"):
  6 of the 8 discarded speculations; the other 2 were "check box" vs "checkbox" (fixed after the
  run, not yet re-measured);
- the `moving` task, where the stale-click check correctly dropped the click on the old position
  (3 stale actions dropped, 0 wrong clicks) and re-planned: a second model call by design.

**4. Why under 1 s was not reached.** Gemini's time to first token alone was above 1 s in every
one of the 81 answered calls in the full run (fastest: 1,070 ms). A rough probe before the benchmark (4 calls
per setting) gave a median of 858 ms for text only and 1,378 ms with a picture, with a 142 ms
network round trip; a smaller picture or lower media resolution was not faster. The architecture
already starts the call within ~170 ms of the end of speech, so with this model and key the
floor is the model itself. Reaching < 1 s would need a model/endpoint with a consistently
sub-second first token, which the challenge rules out changing.

**5. Cost.** Concurrent made 90 model calls vs 39 for sequential:
- 45 were used to plan the task;
- 19 were speculative calls cancelled before they answered (a pause in the speech triggered a
  guess that was then replaced). Input tokens for these may still be billed;
- 26 were the agent checking the screen right after the task was already done. Sequential would
  make the same check, but its 350 ms settle delay means the benchmark stops it first, so this
  count overstates the real difference.
Screenshots are sent at `high` media resolution: 1,417 input tokens per call vs 902 for `medium`.
On the real screen, `medium` returned y = 850–855 for a button at y ≈ 643 in 12/12 calls (x was
right), so every click landed ~200 px too low; `high` was correct in 9/9. In a 12-call interleaved
test, `high` had a higher median first token (2,623 vs 1,672 ms) with the same spread, so it
probably costs ~0.5–1 s; accuracy made it necessary.

**6. Failures (all counted).** Concurrent `delete` r0: the model did not answer within the 12 s
timeout. Concurrent `loadmore` r0: the click after scrolling missed; the screenshot was taken
~140 ms after the scroll, probably while the page was still moving (not proven). Concurrent
`remember` r2: the click missed the checkbox and the model then said "done". Sequential `logout`
r2: the API returned 503 "high demand" (the runner now repeats such runs, like 429s; this run
still counts as a failure).

**Practice runs before the full run** found two benchmark bugs that would have produced wrong
numbers: a run where the page recorded success before the agent did anything was counted as a
pass (now marked invalid and repeated), and the `medium` resolution problem above (every Save
click missed). Those runs are not in the table.
Their raw files are kept in `bench/results/` for transparency: `results-20261225-182633.json`
(false pass, `medium`), `-184706.json` (Save missed, `medium`) and `-185348.json` (first run at
`high`, 4/4 passes). Only `results-20261225-191222.json` is the full benchmark.
