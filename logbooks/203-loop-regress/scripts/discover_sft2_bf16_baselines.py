# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Discover canonical unmodified Mochi SFT2 step-404731 BF16 marin-2026-12-10 baselines on cw-us-east-08a."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, benchmark_scores, terminal_attempts
from finestore.reader import ReadView

FAMILIES_23 = [
    "tb2",
    "ds-1000",
    "ot-tblite",
    "swebench-multilingual",
    "swebench-pro-hard",
    "swebench-science",
    "gpqa-diamond",
    "arc-agi-2",
    "simpleqa-verified",
    "facts-grounding-v2",
    "imo-answerbench",
    "imo-proofbench",
    "genomeqa",
    "physics-verified",
    "pdbthink",
    "frontierscience-olympiad",
    "frontierscience-research",
    "ifbench",
    "livecodebench",
    "mrcr",
    "longbench-v2",
    "multichallenge",
    "supergpqa-2500",
]

EXCLUDE_SUBSTRINGS = (
    "mxfp8",
    "loopfix",
    "loopv2",
    "loopsae",
    "loopinterp",
    "armc",
    "armd",
    "arme",
    "armf",
    "armg",
    "armh",
    "hook",
    "ablation",
)


def main() -> int:
    roots = [
        "s3://marin-us-east-08a/marin/evals",
    ]
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_404731_names: list[str] = []

    for root in roots:
        fs, base = fs_factory.url_to_fs(root)
        if not fs.exists(base):
            continue
        for entry in sorted(fs.ls(base, detail=False)):
            name = entry.rstrip("/").split("/")[-1]
            low = name.lower()
            if "404731" not in low:
                continue
            all_404731_names.append(name)
            if any(bad in low for bad in EXCLUDE_SUBSTRINGS):
                continue
            matched_fam = None
            for fam in sorted(FAMILIES_23, key=len, reverse=True):
                if f"-{fam}-" in low or low.endswith(f"-{fam}"):
                    matched_fam = fam
                    break
            if not matched_fam:
                continue
            url = f"{root}/{name}"
            rec_url = f"{url}/record.json"
            res_url = f"{url}/results"
            has_rec = fs.exists(fs_factory.url_to_fs(rec_url)[1])
            has_res = fs.exists(fs_factory.url_to_fs(res_url)[1])
            status = "unknown"
            primary_metric = None
            primary_score = None
            n_scored = 0
            n_total = 0
            if has_rec:
                try:
                    rec = read_record(rec_url)
                    status = str(getattr(rec, "status", "unknown"))
                except Exception:
                    status = "record_unreadable"
            if has_res:
                try:
                    reader = ReadView(res_url)
                    att = terminal_attempts(reader)
                    n_total = len(att)
                    n_scored = sum(1 for a in att.values() if a.get("outcome") in SCORED_OUTCOMES)
                    scores = benchmark_scores(reader, include_trials=False)
                    if scores:
                        _, bs = max(scores.items(), key=lambda kv: kv[1].coverage.n_scored)
                        primary_metric = str(bs.protocol.primary_metric)
                        primary_score = round(float(bs.metrics.get(primary_metric, 0.0)), 5)
                except Exception as exc:
                    status = f"{status}:err:{type(exc).__name__}"
            by_fam[matched_fam].append(
                {
                    "family": matched_fam,
                    "run_id": name,
                    "s3_uri": url,
                    "status": status,
                    "n_scored": n_scored,
                    "n_total": n_total,
                    "primary_metric": primary_metric,
                    "primary_score": primary_score,
                    "is_dec2026": "2026-12-10" in low,
                }
            )

    selected: dict[str, dict[str, Any]] = {}
    for fam in FAMILIES_23:
        cands = by_fam.get(fam, [])
        if not cands:
            continue
        cands.sort(
            key=lambda c: (
                1 if c["is_dec2026"] else 0,
                1 if c["status"] == "succeeded" else 0,
                c["n_scored"],
                c["run_id"],
            ),
            reverse=True,
        )
        selected[fam] = cands[0]

    out = {
        "total_404731_dirs_on_08a": len(all_404731_names),
        "sample_404731_dirs": all_404731_names[:40],
        "families_found_bf16_08a": len(selected),
        "missing_bf16_08a": [f for f in FAMILIES_23 if f not in selected],
        "selected": selected,
    }
    print("BF16_DISCOVER_BEGIN", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    print("BF16_DISCOVER_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
