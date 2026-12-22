"""Record a benchmark instruction from the microphone (any OS).

    python bench/record.py submit        # speak "Click the blue submit button", then stay quiet
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

SR = 16000
here = Path(__file__).parent
tasks = {t["id"]: t["say"] for t in json.load(open(here / "tasks.json"))}
tid = sys.argv[1]
print(f'Say: "{tasks[tid]}"  (recording 4 s)')
pcm = sd.rec(int(4 * SR), samplerate=SR, channels=1, dtype="int16")
sd.wait()
pcm = pcm[:, 0]
# trim leading/trailing silence so every file starts and ends at speech
energy = np.abs(pcm.astype(np.int32))
idx = np.where(energy > 800)[0]
if len(idx):
    pcm = pcm[max(0, idx[0] - 1600): idx[-1] + 1600]
(here / "audio").mkdir(exist_ok=True)
with wave.open(str(here / "audio" / f"{tid}.wav"), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
print("saved", here / "audio" / f"{tid}.wav")
