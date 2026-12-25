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
| Screen understanding | only after the instruction | also **before** it: the same model lists the screen's elements in the background whenever the screen changes and settles; simple clicks are resolved from that list with no model call after speech (the *fast path*) |

**Benchmark protocol for the fast path.** In real use the agent watches the screen all the time and
the user looks at the screen before speaking. The runner reproduces that: in concurrent mode the
recorded voice starts once the agent has listed the page (median 3.8 s, max 10.5 s after the page
loaded, limit 15 s). The baseline only looks after the speech, so waiting would not change it.
Latency is measured from the end of speech in both modes, so this wait is not counted in either.
The moving target jumps 250 ms after the speech ends regardless of that wait.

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
Model: `gemini-3.5-flash-lite` · runs: 60 · file: `results-20261225-205301.json`

| Mode | Success | First action p50 (ms) | p90 | Task done p50 (ms) | p90 | Model calls / task | TTFT p50 (ms) |
|---|---|---|---|---|---|---|---|
| concurrent | 26/30 | 604 | 4,804 | 617 | 6,388 | 2.6 | 3,493 |
| sequential | 28/30 | 3,401 | 6,103 | 4,130 | 7,386 | 1.3 | 2,879 |

Runs that succeeded with the first action under 1 s: concurrent 17/30, sequential 0/30.

First-action latency (median), sequential → concurrent: **3,401 ms → 604 ms**, 82% lower with the same model.

Per task (median first action, ms):

| Task | concurrent | sequential |
|---|---|---|
| submit | 492 (3/3 ok) | 2,728 (3/3 ok) |
| delete | 592 (3/3 ok) | 3,464 (3/3 ok) |
| remember | 613 (3/3 ok) | 3,067 (3/3 ok) |
| settings | 433 (3/3 ok) | 2,752 (3/3 ok) |
| save | 454 (3/3 ok) | 3,188 (3/3 ok) |
| type | 1,483 (3/3 ok) | 2,790 (2/3 ok) |
| logout | 5,029 (3/3 ok) | 4,016 (3/3 ok) |
| loadmore | – (0/3 ok) | 2,723 (2/3 ok) |
| moving | 3,616 (2/3 ok) | 6,280 (3/3 ok) |
| change | 463 (3/3 ok) | 4,871 (3/3 ok) |

Concurrent mode: speculation confirmed in 6/30 runs, 3 speculative runs discarded, 3 stale actions dropped before execution. Wrong actions executed (all modes): 0.

Fast path (screen index, no model call after speech): used in 20/30 concurrent runs, 19 succeeded, median first action 492 ms, 17/19 under 1 s; fell back to the model in 2. Background index calls: 38 (included in model calls above).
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

Two full runs of the same 60 tests, both checked run by run against the page's own event log
(every pass: the page recorded the agent's click or typing after the agent acted, and no mouse
press the agent did not make):

| Run | Concurrent agent | First action p50 (concurrent / sequential) | Under 1 s (concurrent / sequential) | Success | Model calls |
|---|---|---|---|---|---|
| `results-20261225-191222.json` | without the fast path | 3,357 / 3,313 ms | 0/30 / 0/30 | 27/30 / 29/30 | 90 / 39 |
| `results-20261225-205301.json` (table above) | **with the fast path** | **604 / 3,401 ms** | **17/30 / 0/30** | 26/30 / 28/30 | 79 / 39 |

**1. With the fast path, simple commands land in under 1 s.** On the six single-click tasks
(submit, delete, remember, settings, save, change) the concurrent agent succeeded 18/18 with a
median first action of **479 ms**, against 3,326 ms for the sequential loop (18/18). Of those 18,
17 were under 1 s; the other (`submit` r1, 4,122 ms) did not use the fast path because the element
list did not give one certain match, so the agent asked the model instead, as designed.
The correction task ("click the red delete button, no, click the green save button") was clicked
correctly in 461–466 ms all three times; Delete was never clicked.

**2. Where the time goes on the fast path** (19 successful fast-path runs, from the last voiced audio):

| Stage | Median |
|---|---|
| End of speech detected (400 ms silence hangover) | +400 ms |
| Final transcript ready (Whisper partial reused or one more pass) | +478 ms |
| Click executed after the match | +16 ms |
| **First action** | **492 ms** |

No model call happens in that window. The floor is the silence hangover: the agent cannot know you
have finished speaking sooner. A shorter hangover (e.g. 250 ms) would bring it to ~350 ms at the
risk of cutting people off mid-pause.

**3. Everything that is not a simple click still waits for the model.** Typing, the two-step
logout, scroll-then-click and the moving target (which correctly drops the old position and
re-plans) had a median first action of 3,616 ms concurrent vs 3,677 ms sequential. For these the
architecture saves little, because Gemini's time to first token dominates: of the 139 answered
planning calls over the two runs, 2 were under 1 s (fastest 968 ms); the median was 2.8 s and
3.1 s and the p90 5.3 s and 5.6 s in the two runs.

**4. Cost.** The fast path costs model calls before the instruction, not after:
- 38 background index calls over 30 concurrent runs (about 1.3 per task): one when the page
  appeared, and sometimes another after a change (an index is only made while the agent is idle,
  after the screen has been still for 300 ms, at most once every 2 s). Each is one screenshot at
  `high` resolution (~1,400 input tokens) plus a list of 11–39 elements as JSON lines (output
  tokens not measured).
- In exchange, the 20 fast-path runs made no planning call after the speech, and speculation
  (which wastes calls on wrong guesses) is skipped when the list already answers the instruction.
- Totals: 79 model calls concurrent vs 39 sequential (90 vs 39 without the fast path). An idle
  agent on a static screen makes no calls.

**5. Failures (all counted).**
- Concurrent `moving` r2: the target jumped 60 ms before the fast click, after the last published
  frame, so the staleness check compared two frames that both showed the old position and the
  click hit the empty spot. **Fixed after the run** (a fresh capture right before every fast click,
  ~50 ms, with a regression test); not yet re-measured. The other two `moving` runs fell back to
  the model correctly.
- Concurrent `loadmore` 0/3, sequential 2/3: after scrolling, the model clicked where "Load more"
  was not (twice, with the screen still for 4.8 s, so not a timing race) or was too slow to finish
  within the 12 s timeout (once). The fast path is not involved (it never handles scrolling).
- Sequential `type` r0: the model clicked the field, then the run timed out before typing.

**6. Why the first run (without the fast path) showed no gain.** In that run the concurrent
agent's only head start was speculation: the model call started ~170 ms after the speech instead
of ~554 ms (median), about 380 ms earlier when the guess was right (16/30 runs), which disappeared
in the model's run-to-run spread (p10/p90 1.4/5.9 s). Wrong guesses on half-heard partials and
the moving task's correct re-plan added the rest. That result is why the fast path was built: the
remaining delay was the model, so the model had to be moved off the path between speech and click.

**7. Two settings that mattered.** Screenshots are sent at `high` media resolution. On the real
screen, `medium` returned y = 850–855 for a button at y ≈ 643 in 12/12 calls (x was right), so
every click landed ~200 px too low; `high` was correct in 9/9 and costs ~57 % more input tokens
(1,417 vs 902) and probably ~0.5–1 s per call. The benchmark paces itself to the free tier's
15 requests/minute between runs and repeats runs refused with 429/503.

**Practice runs** before the full runs found two benchmark bugs that would have produced wrong
numbers: a run where the page recorded success before the agent did anything was counted as a
pass (now marked invalid and repeated), and the `medium` resolution problem above. Their raw files
are kept in `bench/results/` for transparency: `results-20261225-182633.json` (false pass,
`medium`), `-184706.json` (Save missed, `medium`), `-185348.json` (first run at `high`) and
`-203523.json` (first fast-path practice run, 8 runs). The two full runs are the ones in the
table above.
