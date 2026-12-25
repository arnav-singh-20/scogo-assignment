// Builds docs/Challenges_and_Solutions_Arnav_Singh.docx
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, LevelFormat } = require("docx");

const FONT = "Arial";
const p = (text, opts = {}) => new Paragraph({ spacing: { after: 120 }, ...opts,
  children: Array.isArray(text) ? text : [new TextRun({ text, font: FONT, size: 22 })] });
const b = (t) => new TextRun({ text: t, bold: true, font: FONT, size: 22 });
const r = (t) => new TextRun({ text: t, font: FONT, size: 22 });
const bullet = (children) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 },
  children: typeof children === "string" ? [r(children)] : children });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t })] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t })] });

function challenge(n, title, problem, solution, result) {
  return [
    h2(`${n}. ${title}`),
    p([b("Challenge. "), r(problem)]),
    p([b("Solution. "), r(solution)]),
    p([b("Result. "), r(result)]),
  ];
}

const items = [
  ["Latencies add up in the usual loop",
   "A traditional computer-use agent waits for the user to finish, then takes a screenshot, encodes it, uploads it, waits for the whole model answer, parses it and acts. Each stage waits for the one before it, so voice end-of-speech detection, speech-to-text, upload and model time are all added together.",
   "I split the agent into four asyncio loops (observe, listen, infer, execute) that share only two small pieces of state: a single-slot latest frame and a versioned intent. Each loop works on its own, so these stages overlap instead of adding up.",
   "The remaining latency is set mostly by the slowest single stage, not the sum. With the same model, the sequential baseline in the repo is the comparison point."],
  ["Back-pressure: the screen changes faster than the model can look",
   "The screen can produce 30 frames a second while the model handles one or two requests a second. A queue of frames would grow without limit and the model would always be looking at the past.",
   "Frames go into a single-slot buffer that is overwritten, never queued. The capture loop only publishes a frame when it has changed, and JPEG-encodes it at capture time in a worker thread, so the inference loop never waits for encoding.",
   "Memory and latency stay flat however fast the screen changes. The model always reads the newest frame, and the buffer counts how many frames were dropped."],
  ["Change detection missed small but important UI changes",
   "My first change detector compared the average pixel difference over the whole screen. A test showed it ignored a button changing colour, because the button is less than 1% of the screen and the average barely moved.",
   "I switched to counting how many pixels of a 160-pixel-wide grayscale thumbnail changed noticeably. Small, local changes now register while the check stays cheap.",
   "The test that exposed the problem (a button press must publish a new frame) now passes."],
  ["Knowing when the user has finished speaking",
   "A voice agent only knows the user has stopped after a stretch of silence (400 ms here). Waiting for that and then running speech-to-text on the whole sentence puts the model call late.",
   "Local Whisper transcribes the speech so far every 250 ms while the user is talking. At a short pause, the model is called speculatively on the latest partial. Its actions are held, never executed, until the final transcript confirms the same text.",
   "When the speculation is right, the model's work overlaps the silence window and the first action can run as soon as the end of speech is confirmed. In the offline simulation with a 600 ms mock model, the first action came at about 650 ms after speech ended, against about 1,320 ms for the sequential loop."],
  ["A speculative run finished before it was confirmed, and the work was thrown away",
   "Tracing a test showed that when the model finished planning before the user stopped speaking, the speculative run ended and was cleared. The final transcript then found no run to confirm and called the model a second time, losing all the time speculation had saved.",
   "A speculative run now stays alive after planning until the final transcript either confirms it (its held actions are released immediately) or replaces it (it is cancelled).",
   "Speculation hits now act straight away with no second model call. A test checks for the confirmation event and the latency bound."],
  ["The user changes the instruction mid-sentence",
   "If someone says \"click the red button, no, the green one\", an agent that acts on partial speech would click the wrong button.",
   "Every transcript update increments an intent version. Speculative runs are never executed before the final transcript, and a changed transcript cancels the in-flight model stream. Saying \"stop\" or \"cancel\" cancels everything.",
   "In tests and in the simulation, the abandoned instruction (red) is never clicked. The benchmark includes a spoken correction task where clicking the first target counts as a failure."],
  ["The UI changes while the model is generating a click",
   "The model plans coordinates on a screenshot that may be several hundred milliseconds old by the time the click happens. If a dialog appears or the button moves, the click lands in the wrong place.",
   "Each action carries the ID of the frame it was planned on. Before clicking, the executor compares the area around the target in that frame with the newest frame. If the area has changed, it drops the action and re-plans on a fresh screenshot.",
   "In the test where the button moves during generation, the old position is never clicked and exactly one click lands, at the new position. The benchmark has a moving-button task."],
  ["A second, redundant speech-to-text pass",
   "Even after the user stopped, the listener ran Whisper again on the whole utterance to get the final transcript, although the last partial had often already heard everything.",
   "If the newest partial covers all the speech plus some silence, it becomes the final transcript directly and the extra pass is skipped. A listener test with a real WAV file checks this.",
   "The final STT pass is often taken off the critical path entirely."],
  ["Staying aware of the screen without burning inference credits",
   "Sending the screen to the model continuously would be expensive and would hit free-tier rate limits quickly.",
   "Perception is local and free: capture, change detection and encoding make no API calls. The model is called only when there is an instruction to act on. Speculation costs one call per pause in the speech, plus one more if the guess was wrong.",
   "An idle agent makes zero model calls while still holding an up-to-date, pre-encoded frame for the moment an instruction arrives. The cost of speculation is real: in the first full benchmark the concurrent agent made 90 model calls against 39 for the baseline, including 19 speculative calls that were cancelled. With the screen index (see the Mac-run section) it made 79, including 38 background index calls."],
  ["Speculation called the model on almost every partial",
   "My first trigger waited for a partial transcript to stay unchanged for 150 ms. Partials arrive about every 250 ms, so nearly every new one passed that test. A test with the real listener showed 13 model calls for one 15-word instruction.",
   "A model call can now only start when the speaker pauses (100 ms of silence). Partials heard while the user is still talking are never sent.",
   "The same test makes 1 or 2 model calls instead of 13, with a similar time to first action. A new test keeps a long instruction to at most 2 calls."],
  ["The agent gave up after correctly blocking a stale click",
   "The first version passed its moving-button test but failed the moving-button benchmark in a full run with a real browser and a stand-in model. The model sends \"click\" and then \"done\". The click was dropped because the button had moved, but the \"done\" was still believed, so the agent stopped without clicking anything.",
   "A \"done\" that belongs to a dropped click is now ignored and the agent plans again on a fresh screenshot. The old test missed this because its mock split every line in half, so I added tests that send whole lines and that move the button after planning has finished.",
   "The moving-button task passes. It costs a second model call, so it is slower than the other tasks."],
  ["The warm connection was not staying warm",
   "I assumed one client meant one connection. Counting connections on a local server showed that the SDK closes idle ones after 5 seconds, so most spoken instructions would have paid for a new TCP and TLS handshake.",
   "The agent supplies its own HTTP client that keeps connections open for 10 minutes, and reconnects when speech starts if it has been idle for over a minute.",
   "In the same check, the connection is still reused after 20 seconds idle. Before the change it was lost after 8."],
  ["Measuring fairly",
   "A speed-up claim is only meaningful if both versions use the same model, the same audio and the same screen, measured from the same moment.",
   "The baseline shares the model, prompt, speech-to-text, warmed-up client and parser; only the architecture differs. Each instruction is a recorded WAV played in real time, so both modes hear identical audio. The test page has a randomised layout that is identical for both modes within a repeat. The clock starts at the last voiced audio chunk and stops at the first executed action: the delay a user actually feels. The challenge does not define the measurement, so I chose this one and stated it in BENCHMARKS.md.",
   "The benchmark runner writes its results table straight into BENCHMARKS.md, with per-stage timestamps kept in JSONL logs."],
  ["Supporting more than one operating system",
   "I built and recorded the demo on macOS, but Scogo works heavily with Windows.",
   "The prompt tells the model which OS it is controlling and which modifier keys exist, and the key mapping translates modifiers per OS (cmd on macOS, ctrl and win on Windows). Screen capture (mss), input (pyautogui) and audio (sounddevice) are cross-platform.",
   "The code is written to support Windows, but I have not tested it on Windows yet. Benchmark audio there would be recorded with bench/record.py instead of the macOS say command."],
];

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun({ text: "Challenges Faced and Solutions" })] }),
  p([r("Scogo AI Internship Challenge: low-latency voice computer-use agent")]),
  p([r("Arnav Singh · arnavwork08@gmail.com · github.com/arnav-singh-20")]),
  h1("Summary"),
  p("The goal was a computer-use agent that sees the screen, listens to spoken instructions and acts in under one second from the end of speech, without changing the model. The main idea is to stop running perception, listening, inference and execution one after another and run them concurrently, then deal with what concurrency breaks: stale frames, half-finished sentences and a UI that changes under the agent. The challenges below are the ones I ran into, in roughly the order I met them."),
  h1("Challenges and how I solved them"),
  p("Challenges 10 to 12, and the issues in the next section, were found and fixed with the help of Claude, an AI coding assistant. I ran the agent and the full benchmark on my own Mac."),
];
items.forEach((it, i) => children.push(...challenge(i + 1, ...it)));
children.push(
  h1("Issues found on the real Mac run"),
  p("MacBook Air (M2, 8 GB), Chrome in full screen, Gemini free tier. Screen coordinates were not a problem: the screenshot and the mouse both use 1470 × 956 points on the Retina display."),
  bullet([b("Every Save click missed. "), r("The model returned the right x but a y about 200 px too low, in both modes. I made the test page report where every mouse press lands and saved the exact screenshot sent to the model: Save was clearly visible at y ≈ 643 (0–1000 scale), the model said 853. The cause was the media resolution setting: at medium the model was wrong in 12 of 12 calls, at high it was right in 9 of 9. I switched to high. It costs about 57% more input tokens per call (1,417 vs 902) and is probably 0.5–1 s slower per call.")]),
  bullet([b("A false pass. "), r("One baseline run was counted as a success although the agent had heard nothing and made no model call: the page had recorded a click before the agent acted. A run where the page succeeds before the agent's first action is now invalid and repeated automatically, and the page's own events are written into each run's log.")]),
  bullet([b("Old and background copies of the page. "), r("Chrome showed a cached copy of the test page, and background tabs reported \"not in front\", which hid the real tab. The server now sends Cache-Control: no-store on every response and ignores a background report for 500 ms after the front tab has reported.")]),
  bullet([b("Rate limits. "), r("The free tier allows 15 requests a minute; a quick test hit a 429 error. The benchmark now paces itself between runs (never inside the measured time) and repeats any run that gets a 429 or 503 error instead of counting it as an agent failure.")]),
  bullet([b("Requests outliving the agent. "), r("When a run stopped, its in-flight model request kept going (\"Task was destroyed but it is pending\"), using credits and quota. It is now cancelled on stop, with a test.")]),
  bullet([b("Speculation thrown away over spacing. "), r("Whisper's partial said \"check box\" and the final said \"checkbox\", so a correct speculative plan was discarded (2 of 8 discarded guesses). Instructions are now compared ignoring spaces and case. Not yet re-measured.")]),
  bullet([b("The first full benchmark showed no gain. "), r("Over 60 runs, the concurrent agent was not faster overall: median first action 3,357 ms against 3,313 ms for the baseline. The model's time to first token was about 85% of the delay and varied from about 1.1 s to 6 s between calls. When speculation was right, the model call started about 380 ms earlier, but that is smaller than the model's variation. Speculation could not hide more, because an instruction lasts about 2 seconds and names its target at the very end.")]),
  bullet([b("Taking the model off the critical path. "), r("Since the model was the bottleneck and the screen is usually still while the user talks, the model now looks at the screen before the instruction: when the screen changes and settles, the same model lists every visible element with its box, in the background. A simple command such as \"click the green save button\" is matched against that list on the Mac and clicked as soon as the transcript is final, with no model call after the speech. Anything uncertain (typing, several steps, extra words, two matches, a changed screen) still goes to the model, and the usual staleness check runs before the click.")]),
  bullet([b("Result. "), r("In a second full benchmark of 60 runs, the median first action was 604 ms for the concurrent agent against 3,401 ms for the baseline with the same model. On the six simple-click tasks it was 479 ms (18/18 succeeded, 17 under 1 s), and 400 ms of that is the silence needed to know the user has finished. Typing and multi-step tasks still take 2-6 s because they wait for the model. The cost is one extra model call each time the screen changes and settles: 38 over 30 runs.")]),
  bullet([b("A race the benchmark exposed. "), r("In one run the moving button jumped 60 ms before the fast click, after the newest screenshot had been taken, so the staleness check compared two pictures that both showed the old position and the click missed. The agent now captures one fresh frame (about 50 ms) right before every fast click; a regression test covers it. This fix has not been re-measured yet.")]),
  h1("What I would do next"),
  bullet("Replace the energy VAD with Silero VAD for noisy rooms, and use its end-of-turn probability to shorten the silence window safely."),
  bullet("Send screen frames over a persistent streaming connection (for example the Gemini Live API or WebRTC) so the latest frame is already on the server when an instruction arrives."),
  bullet("Read the accessibility tree (macOS AX / Windows UI Automation) alongside the screenshot for exact element positions and an extra staleness check."),
);

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 40, bold: true }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 300, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 220, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1300, right: 1300 } } }, children }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(__dirname + "/Challenges_and_Solutions_Arnav_Singh.docx", buf);
  console.log("written");
});
