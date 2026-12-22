#!/usr/bin/env bash
# Generates one 16 kHz mono WAV per benchmark task with macOS text-to-speech, so every run
# hears exactly the same instruction. On Windows/Linux, record your own WAVs with
# `python bench/record.py <task_id>` instead.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p audio
VOICE="${VOICE:-Samantha}"
python3 - <<'EOF' > /tmp/scogo_tasks.txt
import json
for t in json.load(open("tasks.json")):
    print(f"{t['id']}\t{t['say']}")
EOF
while IFS=$'\t' read -r id text; do
  say -v "$VOICE" --data-format=LEI16@16000 -o "audio/$id.wav" "$text"
  echo "audio/$id.wav  <- \"$text\""
done < /tmp/scogo_tasks.txt
