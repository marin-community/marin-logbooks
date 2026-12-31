#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Fast zero-GPU read-only token count audit for SFT1 (and RL200) across all 23 December-policy families on cw-us-east-02a."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts
from finestore.reader import ReadView

EVALS_ROOT_02A = "s3://marin-us-east-02a/marin/evals"
OUT_S3 = "s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/sft1_rl200_tokens_02a.json"

CHAT_17 = [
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
AGENT_6 = [
    "tb2",
    "ds-1000",
    "ot-tblite",
    "swebench-multilingual",
    "swebench-pro-hard",
    "swebench-science",
]
ALL_23 = CHAT_17 + AGENT_6

SLUGS = {
    "sft1": "mochi-sft-step400407",
    "rl200": "mochi-sft-step400407-big-mochi-rl-step200",
}


def _scan_tokens(run_dir: str) -> dict[str, Any]:
    rec_url = f"{run_dir.rstrip('/')}/record.json"
    results_path = f"{run_dir.rstrip('/')}/results"
    try:
        fs, path = fs_factory.url_to_fs(rec_url)
        if fs.exists(path):
            with fs.open(path, "rb") as f:
                raw = json.loads(f.read().decode("utf-8"))
            if raw.get("results_path"):
                results_path = raw["results_path"]
    except Exception:
        pass

    reader = ReadView(results_path)
    attempts = terminal_attempts(reader)
    scored = [a for a in attempts.values() if a.get("outcome") in SCORED_OUTCOMES]
    n_scored = len(scored)
    n_from_attempt = 0
    total_tok = 0
    missing_keys = []
    for k, a in attempts.items():
        if a.get("outcome") not in SCORED_OUTCOMES:
            continue
        ct = a.get("completion_tokens")
        if ct is not None:
            total_tok += int(ct)
            n_from_attempt += 1
        else:
            missing_keys.append((k, a))

    n_from_sample = 0
    if missing_keys:
        samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}
        for k, a in missing_keys:
            dataset, _, trial_num = k
            s = samples_by_key.get((f"{dataset}/{trial_num}/{a['retry']}", a["task_id"]))
            if s is not None:
                conv = s.get("conversation") or {}
                r_ids = conv.get("response_token_ids") or []
                if r_ids:
                    total_tok += len(r_ids)
                    n_from_sample += 1

    return {
        "n_scored": n_scored,
        "n_with_tokens": n_from_attempt + n_from_sample,
        "n_from_attempt": n_from_attempt,
        "n_from_sample": n_from_sample,
        "total_tokens": total_tok,
        "mean_tokens": round(total_tok / max(1, n_from_attempt + n_from_sample), 2),
    }


def main() -> int:
    t0 = time.time()
    coord = json.loads(Path("logbooks/203-loop-regress/evidence/coord_1110_dec2026_ranking.json").read_text())
    by_slug = {r["model_slug"]: r for r in coord["leaderboard_ge15"]}

    out: dict[str, Any] = {"elapsed_sec": 0.0, "families": {}}
    for fam in ALL_23:
        s1_rid = by_slug[SLUGS["sft1"]]["per_family_meta"][fam]["run_id"]
        rl_rid = by_slug[SLUGS["rl200"]]["per_family_meta"][fam]["run_id"]
        s1_tok = _scan_tokens(f"{EVALS_ROOT_02A}/{s1_rid}")
        rl_tok = _scan_tokens(f"{EVALS_ROOT_02A}/{rl_rid}")
        out["families"][fam] = {
            "category": "agent" if fam in AGENT_6 else "chat",
            "sft1": s1_tok,
            "rl200": rl_tok,
        }
        print(
            f"  {fam:24s} | sft1={s1_tok['mean_tokens']:9.1f} ({s1_tok['n_with_tokens']}/{s1_tok['n_scored']}) "
            f"| rl200={rl_tok['mean_tokens']:9.1f} ({rl_tok['n_with_tokens']}/{rl_tok['n_scored']})",
            flush=True,
        )

    out["elapsed_sec"] = round(time.time() - t0, 2)
    fs_out, out_p = fs_factory.url_to_fs(OUT_S3)
    with fs_out.open(out_p, "wb") as f:
        f.write(json.dumps(out, separators=(",", ":")).encode("utf-8"))

    print("SFT1_TOKENS_BEGIN", flush=True)
    print(json.dumps(out, separators=(",", ":")), flush=True)
    print("SFT1_TOKENS_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
