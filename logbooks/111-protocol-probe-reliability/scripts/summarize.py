# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate protocol-probe runs into summary.json and Markdown tables. No traces, so Mochi can be included."""

import json
import re
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

RESULTS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
RUNS = {
    "0.7": {"Snowball SFT 10.05": "t07_sft1005.json", "Snowball v0.1": "t07_snowball.json", "Mochi": "t07_mochi.json"},
    "1.0": {"Snowball v0.1": "t1_snowball.json", "Mochi": "t1_mochi.json"},
}
CHECKS = ("required_file", "tool_execution", "url_loading")
SHOW_K = (1, 4, 16)
REFUSAL = re.compile(r"(?i)can.?t|cannot|unable|don.?t have (access|the ability)|not able|would you like|infeasible")
CALL_TEXT = re.compile(r'<tool_call|"name"\s*:|\{"command"|```json')


def outcome(r):
    if r["server_error"]:
        return "error"
    verdict = r["protocol"][r["check"]]
    assistant = [m for m in r["messages"] if m["role"] == "assistant"]
    final = (assistant[-1].get("content") or "") if assistant else ""
    if r["score"] == 1.0:
        return "pass"
    if verdict["protocol_compliance"]:
        if r["check"] == "required_file":
            return "wrong answer"
        if "<|end_think|>" in final and final.split("<|end_think|>")[-1].strip() == r["expected"]:
            return "</think> leak"
        if r["expected"] in final:
            return "prose-wrapped"
        if assistant and assistant[-1].get("tool_calls"):
            return "out of turns"
        return "wrong answer"
    if verdict["label"] == "not_executed":
        return "out of turns"
    if CALL_TEXT.search(r["response"]):
        return "malformed call"
    if REFUSAL.search(r["response"]):
        return "refused"
    return "no file" if r["check"] == "required_file" else "fabricated"


def pass_hat(rows, metric, k):
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["task"]].append(metric(r))
    return sum(comb(sum(v), k) / comb(len(v), k) for v in tasks.values()) / len(tasks)


def followed(r):
    return bool(r["protocol"][r["check"]]["protocol_compliance"]) and not r["server_error"]


def right(r):
    return r["score"] == 1.0


summary = {}
for temp, models in RUNS.items():
    for model, name in models.items():
        rows = json.loads((RESULTS / name).read_text())
        entry = {
            "rollouts": len(rows),
            "reasoning_leaked": sum(r["protocol"]["thinking_disabled"]["label"] != "respected" for r in rows),
            "checks": {},
        }
        for check in (*CHECKS, "all"):
            rs = [r for r in rows if check == "all" or r["check"] == check]
            entry["checks"][check] = {
                "n": len(rs),
                "followed": sum(map(followed, rs)),
                "right": sum(map(right, rs)),
                "pass_hat_followed": {k: round(pass_hat(rs, followed, k), 3) for k in range(1, 17)},
                "pass_hat_right": {k: round(pass_hat(rs, right, k), 3) for k in range(1, 17)},
                "outcomes": dict(Counter(outcome(r) for r in rs).most_common()),
            }
        summary.setdefault(temp, {})[model] = entry
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))

lines = []
for temp, models in summary.items():
    lines.append(f"\nT={temp}, top_p 1.0. Cells: rate at k=1 / pass^4 / pass^16.\n")
    lines.append("| Model | Check | Followed | Right | Reasoning leaked |")
    lines.append("| --- | --- | --- | --- | --- |")
    for model, entry in models.items():
        for check in (*CHECKS, "all"):
            c = entry["checks"][check]
            f = " / ".join(f"{c['pass_hat_followed'][k]:.2f}" for k in SHOW_K)
            g = " / ".join(f"{c['pass_hat_right'][k]:.2f}" for k in SHOW_K)
            leak = f"{entry['reasoning_leaked']}/{entry['rollouts']}" if check == "all" else ""
            lines.append(f"| {model} | {check} | {f} | {g} | {leak} |")
    lines.append("\nFailure outcomes per check (counts out of 256):\n")
    lines.append("| Model | Check | Outcomes other than pass |")
    lines.append("| --- | --- | --- |")
    for model, entry in models.items():
        for check in CHECKS:
            o = {k: v for k, v in entry["checks"][check]["outcomes"].items() if k != "pass"}
            lines.append(f"| {model} | {check} | " + ", ".join(f"{k} {v}" for k, v in o.items()) + " |")
(OUT / "tables.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
