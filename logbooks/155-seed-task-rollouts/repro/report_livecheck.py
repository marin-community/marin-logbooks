#!/usr/bin/env python3
"""Print a per-task report of a non-agentic live-check JSONL on regional S3."""
from __future__ import annotations

import json
import sys

import fsspec


def main() -> None:
    prefix = sys.argv[1].rstrip("/")
    fs, root = fsspec.core.url_to_fs(prefix)
    root = root.rstrip("/")
    lines = fs.cat_file(f"{root}/livecheck_nonagentic.jsonl").decode().splitlines()
    verbose = "--verbose" in sys.argv
    markdown = "--markdown" in sys.argv
    for line in lines:
        rec = json.loads(line)
        if markdown:
            grades = [t.get("grade") for t in rec.get("tasks", []) if t.get("grade") is not None]
            score = "/".join(str(int(g)) for g in grades) if grades else "n/a"
            causes = sorted({t.get("cause") or t.get("grader_note", "") for t in rec.get("tasks", [])})
            cause = "; ".join(c for c in causes if c)[:180]
            print(f"| {rec['slug']} | {rec.get('status')} | {score} | {cause} |")
            continue
        print(f"\n=== {rec['slug']} | {rec['status']} | {rec.get('grader_kind')} | {rec.get('plan_note','')}")
        if rec.get("cause"):
            print(f"   source-cause: {rec['cause'][:200]}")
        for t in rec.get("tasks", []):
            print(
                f"   task={t.get('task_id')} status={t.get('status')} grade={t.get('grade')} "
                f"prompt={t.get('prompt_chars')}ch cause={t.get('cause','')[:160]}"
            )
            if t.get("grader_note"):
                print(f"      note: {t['grader_note'][:220]}")
            if t.get("reference"):
                print(f"      ref : {t['reference'][:200]}")
            if verbose and t.get("response"):
                print(f"      resp: {t['response'][:700]}")


if __name__ == "__main__":
    main()
