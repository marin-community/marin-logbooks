#!/usr/bin/env python3
"""Independent read of the builder lane's agentic live-check traces.

Prints, per source, the recorded status and the first failure's own words so the partner lane
can accept or dispute a GREEN or UNFIXABLE call without trusting the summary table.
"""
from __future__ import annotations

import json
import sys

import fsspec

FIELDS = ("status", "cause", "error", "reason", "detail", "outcome", "score", "grade", "verdict")


def flatten(obj, prefix="", depth=0):
    if depth > 3:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}{k}"
            if isinstance(v, (dict, list)):
                yield from flatten(v, f"{key}.", depth + 1)
            elif k.lower() in FIELDS or "fail" in k.lower() or "error" in k.lower():
                text = str(v)
                if text.strip():
                    yield key, text


def main() -> None:
    prefix = sys.argv[1].rstrip("/")
    fs, root = fsspec.core.url_to_fs(prefix)
    root = root.rstrip("/")
    summary_path = f"{root}/_summary.json"
    try:
        summary = json.loads(fs.cat_file(summary_path).decode())
    except Exception:  # noqa: BLE001 - fall back to per-source files
        summary = None
    if isinstance(summary, list):
        print(f"# summary entries: {len(summary)}")
        for entry in summary:
            traces = entry.get("traces") or []
            cause = traces[0].get("cause", "") if traces else ""
            print(
                f"\n## {entry.get('slug')} statuses={entry.get('statuses')} "
                f"scores={entry.get('scores')} mean={entry.get('mean_score')}"
            )
            print(f"   cause: {str(cause)[:500]}")
            for t in traces[1:4]:
                print(f"   {t.get('task_id')} -> {t.get('status')} score={t.get('score')} :: {str(t.get('cause',''))[:200]}")
        return
    paths = sorted(p for p in fs.ls(root) if p.endswith(".json"))
    print(f"# {len(paths)} traces under {root}")
    for path in paths:
        slug = path.rsplit("/", 1)[-1].removesuffix(".json")
        try:
            doc = json.loads(fs.cat_file(path).decode())
        except Exception as exc:  # noqa: BLE001 - one broken trace must not stop the audit
            print(f"\n## {slug}: unreadable ({type(exc).__name__}: {exc})")
            continue
        print(f"\n## {slug}")
        if isinstance(doc, dict):
            for key in ("status", "outcome", "verdict", "verdicts", "summary"):
                if key in doc:
                    print(f"   {key}: {json.dumps(doc[key])[:600]}")
            lines = list(flatten(doc))
            for key, text in lines[:12]:
                print(f"   {key}: {text[:400]}")
            if not lines:
                print(f"   keys: {sorted(doc)[:20]}")
        elif isinstance(doc, list):
            print(f"   entries: {len(doc)}")
            for entry in doc[:3]:
                print(f"   - {json.dumps(entry)[:700]}")


if __name__ == "__main__":
    main()
