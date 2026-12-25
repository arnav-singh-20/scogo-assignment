"""Summarise benchmark results and write them into BENCHMARKS.md.

    python bench/analyze.py bench/results/results-<stamp>.json
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def fmt(x: float | None) -> str:
    return "–" if x is None else f"{x:,.0f}"


def summarise(path: str | Path, write_benchmarks_md: bool = False) -> str:
    data = json.load(open(path))
    rs = data["results"]
    modes = sorted({r["mode"] for r in rs}, key=lambda m: m != "concurrent")
    lines = [f"Model: `{data['model']}` · runs: {len(rs)} · file: `{Path(path).name}`", ""]
    lines += ["| Mode | Success | First action p50 (ms) | p90 | Task done p50 (ms) | p90 | Model calls / task | TTFT p50 (ms) |",
              "|---|---|---|---|---|---|---|---|"]
    summary = {}
    for m in modes:
        sub = [r for r in rs if r["mode"] == m]
        fa = [r["first_action_ms"] for r in sub if r["first_action_ms"] is not None and r["success"]]
        dn = [r["completion_ms"] for r in sub if r["completion_ms"] is not None and r["success"]]
        tt = [t for r in sub for t in r["ttft_ms"]]
        calls = statistics.mean(r["model_calls"] for r in sub) if sub else 0
        ok = sum(r["success"] for r in sub)
        summary[m] = {"fa50": pct(fa, .5), "dn50": pct(dn, .5)}
        lines.append(f"| {m} | {ok}/{len(sub)} | {fmt(pct(fa, .5))} | {fmt(pct(fa, .9))} | {fmt(pct(dn, .5))} | "
                     f"{fmt(pct(dn, .9))} | {calls:.1f} | {fmt(pct(tt, .5))} |")
    under = {m: (sum(1 for r in rs if r["mode"] == m and r["success"] and r["first_action_ms"] is not None
                     and r["first_action_ms"] < 1000), sum(1 for r in rs if r["mode"] == m)) for m in modes}
    lines += ["", "Runs that succeeded with the first action under 1 s: " + ", ".join(f"{m} {a}/{n}" for m, (a, n) in under.items()) + "."]
    if {"concurrent", "sequential"} <= set(summary) and summary["sequential"]["fa50"] and summary["concurrent"]["fa50"]:
        s, c = summary["sequential"]["fa50"], summary["concurrent"]["fa50"]
        d = 100 * (s - c) / s
        change = f"{abs(d):.0f}% {'lower' if d >= 0 else 'higher'}" if round(d) else "no real difference"
        lines += ["", f"First-action latency (median), sequential → concurrent: **{fmt(s)} ms → {fmt(c)} ms**, {change} with the same model."]
    lines += ["", "Per task (median first action, ms):", "", "| Task | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    for t in dict.fromkeys(r["task"] for r in rs):
        cells = []
        for m in modes:
            v = [r["first_action_ms"] for r in rs if r["task"] == t and r["mode"] == m and r["success"] and r["first_action_ms"] is not None]
            n = sum(1 for r in rs if r["task"] == t and r["mode"] == m)
            okn = sum(1 for r in rs if r["task"] == t and r["mode"] == m and r["success"])
            cells.append(f"{fmt(pct(v, .5))} ({okn}/{n} ok)")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    conc = [r for r in rs if r["mode"] == "concurrent"]
    if conc:
        hits = sum(r["spec_hit"] for r in conc)
        misses = sum(r["spec_miss"] for r in conc)
        stale = sum(r["stale_drops"] for r in conc)
        wrong = sum(r["wrong_action"] for r in rs)
        lines += ["", f"Concurrent mode: speculation confirmed in {hits}/{len(conc)} runs, {misses} speculative runs discarded, "
                      f"{stale} stale actions dropped before execution. Wrong actions executed (all modes): {wrong}."]
        if any("fast_path" in r for r in conc):
            fast = [r for r in conc if r.get("fast_path")]
            fa = [r["first_action_ms"] for r in fast if r["success"] and r["first_action_ms"] is not None]
            idx = sum(r.get("index_calls", 0) for r in conc)
            under = sum(1 for v in fa if v < 1000)
            lines += ["", f"Fast path (screen index, no model call after speech): used in {len(fast)}/{len(conc)} concurrent runs, "
                          f"{sum(r['success'] for r in fast)} succeeded, median first action {fmt(pct(fa, .5))} ms, "
                          f"{under}/{len(fa)} under 1 s; fell back to the model in {sum(r.get('fast_fallback', False) for r in conc)}. "
                          f"Background index calls: {idx} (included in model calls above)."]
    text = "\n".join(lines)
    if write_benchmarks_md:
        md = ROOT / "BENCHMARKS.md"
        body = md.read_text()
        if START in body and END in body:
            pre, rest = body.split(START, 1)
            _, post = rest.split(END, 1)
            md.write_text(pre + START + "\n" + text + "\n" + END + post)
    return text


if __name__ == "__main__":
    print(summarise(sys.argv[1], write_benchmarks_md="--write" in sys.argv))
