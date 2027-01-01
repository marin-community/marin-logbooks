# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify Hugging Face accessibility, commit SHAs, max_position_embeddings, and
harvested eval coverage for the 60-model stratified Snowball cohort (#193 COORD-0755).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.factory import open_url
from rigging.filesystem.s3_compat import configure_coreweave_s3

# (short_id, hf_repo, stratum, agentic_exposure_level, recipe_note, fallback_s3)
# agentic_exposure_level: 0=none, 1=low/mixed_chat, 2=agentic_sft, 3=agentic_rl_or_post_agentic_merge
COHORT_SPECS: list[tuple[str, str, str, int, str, str | None]] = [
    # --- Stratum 1: No-agentic training (chat-only SFT, thinking-only SFT, non-agentic Math RLVR) ---
    ("sb-27t-s1-wildchat", "penfever/grug-67b-a2b-sft-s1-wildchat-step257", "no_agentic", 0, "2.7T WildChat chat-only SFT (1 epoch)", "s3://marin-us-east-02a/models/penfever--grug-67b-a2b-sft-s1-wildchat-step257"),
    ("sb-27t-s2-thinking", "penfever/grug-67b-a2b-sft-s2-thinking-step630", "no_agentic", 0, "2.7T WildChat -> Nemotron science-reasoning thinking SFT", "s3://marin-us-east-02a/marin/exports/grug/june-67b-a2b-sft-s2-thinking/step-630/hf-bf16-vllm"),
    ("sb-57t-s1-chat", "laion/snowball-67b-a2b-sft-s1-chat-step257", "no_agentic", 0, "5.7T WildChat chat-only SFT (1 epoch)", "s3://marin-us-east-02a/marin/exports/grug/snowball_step105149_sft_s1_chat/2026.08.13.1/step-257/hf-bf16-vllm"),
    ("sb-57t-s2-thinking", "laion/snowball-67b-a2b-sft-s2-thinking-step630", "no_agentic", 0, "5.7T WildChat -> Nemotron science-reasoning thinking SFT", "s3://marin-us-east-02a/marin/exports/grug/snowball_step105149_sft_s2_thinking/2026.08.13.1/step-630/hf-bf16-vllm"),
    ("sb-math-e2-unreg", "open-athena/Snowball-67B-A2B-Math-RL-E2-Unreg-Step20", "no_agentic", 0, "2.7T Thinking SFT -> unregularized Math RL step 20", None),
    ("sb-math-e6-repaired", "open-athena/Snowball-67B-A2B-Math-RL-E6-Step20-Repaired", "no_agentic", 0, "2.7T Thinking SFT -> RLVR-MATH E6 step 20 (repaired)", None),
    ("sb-math-e6-repro", "open-athena/Snowball-67B-A2B-Math-RL-E6-Repro-Step20", "no_agentic", 0, "2.7T Thinking SFT -> RLVR-MATH E6 repro step 20 (frozen bias)", None),
    ("sb-math-hero-v3g", "open-athena/Snowball-67B-A2B-Math-RL-Hero-v3g-Step12", "no_agentic", 0, "2.7T Thinking SFT -> MuonH Math RLVR hero-v3g step 12", None),
    ("sb-math-hero-v3i", "open-athena/Snowball-67B-A2B-Math-RL-Hero-v3i-Step8", "no_agentic", 0, "2.7T Thinking SFT -> AdamW Math RLVR hero-v3i step 8", None),
    ("sb-math-e11-dapo", "open-athena/Snowball-67B-A2B-Math-RL-E11-Step24", "no_agentic", 0, "2.7T Thinking SFT -> DeepScaleR DAPO Math RL step 24", None),
    ("sb-math-e12-grpo", "open-athena/Snowball-67B-A2B-Math-RL-E12-Step8", "no_agentic", 0, "2.7T Thinking SFT -> DeepScaleR GRPO Math RL step 8", None),
    ("sb-math-e14-dapo17k", "open-athena/Snowball-67B-A2B-Math-RL-E14-Step16", "no_agentic", 0, "2.7T Thinking SFT -> DAPO17k GRPO Math RL step 16", None),
    ("sb-math-e15-rep", "open-athena/Snowball-67B-A2B-Math-RL-E15-Step20-Repaired", "no_agentic", 0, "2.7T Thinking SFT -> RLVR-MATH E15 step 20 (repaired)", None),
    ("sb-math-e17a", "open-athena/Snowball-67B-A2B-Math-RL-E17a-Step16", "no_agentic", 0, "2.7T Thinking SFT -> RLVR-MATH E17a step 16 (frozen bias)", None),
    ("sb-math-e17f", "open-athena/Snowball-67B-A2B-Math-RL-E17f-Step16", "no_agentic", 0, "2.7T Thinking SFT -> DeepScaleR E17f step 16 (frozen bias)", None),
    # --- Stratum 2: Broad chat/reasoning Datakit 09.11 & non-agentic RLVR / CruxEval / MMLU-Pro transfers ---
    ("sb-dk-0911", "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.11", "mixed_chat_nonagentic_rlvr", 1, "10T broad cleaned Datakit chat-mixture SFT (80% SFT + 20% replay)", None),
    ("sb-10t-rlvr-step92", "open-athena/Snowball-67B-A2B-10T-Mixed-RLVR-Sync-Step92", "mixed_chat_nonagentic_rlvr", 1, "10T Datakit 09.11 -> sync non-agentic Mixed-RLVR1 step 92", None),
    ("sb-10t-rlvr2-step146", "open-athena/Snowball-67B-A2B-10T-Mixed-RLVR2-Async-Step146", "mixed_chat_nonagentic_rlvr", 1, "10T async non-agentic Mixed-RLVR2 step 146", None),
    ("sb-crux-expert-e", "open-athena/Snowball-67B-A2B-CruxEval-Expert-E-Step272", "mixed_chat_nonagentic_rlvr", 1, "Step92 -> CruxEval SFT expert E (1454 GLM5.3 CruxEval traces)", None),
    ("sb-crux-rs-sft", "open-athena/Snowball-67B-A2B-CruxEval-RS-SFT-Step282", "mixed_chat_nonagentic_rlvr", 1, "Step92 -> CruxEval rejection-sampled SFT step 282", None),
    ("sb-crux-opd", "open-athena/Snowball-67B-A2B-CruxEval-OPD-Step75", "mixed_chat_nonagentic_rlvr", 1, "Step92 -> CruxEval on-policy distillation step 75", None),
    ("sb-mmlupro-e2", "open-athena/Snowball-67B-A2B-MMLUPro-Expert-E2-Step254", "mixed_chat_nonagentic_rlvr", 1, "Step92 -> MMLU-Pro SFT expert E2 (1359 traces)", None),
    ("sb-mixed-rs-sft", "open-athena/Snowball-67B-A2B-MixedRS-SFT-Step727", "mixed_chat_nonagentic_rlvr", 1, "Step92 -> CruxEval+MMLU-Pro mixed RS-SFT step 727", None),
    ("sb-mopd-step100", "open-athena/Snowball-67B-A2B-MOPD-Step100", "mixed_chat_nonagentic_rlvr", 1, "Step92 -> CruxEval+MMLU-Pro MOPD step 100", None),
    ("sb-glm53-rlvr-sft", "open-athena/Grug-67B-A2B-GLM53-RLVR-SFT-2026.09.23", "mixed_chat_nonagentic_rlvr", 1, "10T GLM53 RLVR SFT 2026.09.23", None),
    ("sb-mix-v4-think", "marianna13/Grug-67B-A2B-Antidoom-RLVR1-Step12-SFT-mix-v4-think-step465", "mixed_chat_nonagentic_rlvr", 1, "Antidoom Step12 -> thinking mix v4 SFT step 465", None),
    # --- Stratum 3: Agentic SFT (OpenCode, Nemotron-Terminal, SWE/Datakit, Relay, Shootout) ---
    ("sb-27t-s3-opencode", "laion/grug-67b-a2b-sft-s3-agentic-step1903-repaired", "agentic_sft", 2, "2.7T Thinking -> 29-component OpenCode agentic SFT (repaired)", None),
    ("sb-57t-s3-opencode", "laion/snowball-67b-a2b-sft-s3-opencode-step1888", "agentic_sft", 2, "5.7T Thinking -> 29-component OpenCode agentic SFT", None),
    ("sb-57t-s3-terminal", "laion/snowball-67b-a2b-sft-s3-nemotron-terminal-step1888", "agentic_sft", 2, "5.7T Thinking -> Nemotron-Terminal agentic SFT", None),
    ("sb-dk-0916", "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.16", "agentic_sft", 2, "10T focused SWE-ZERO + OpenThoughts + agent traces SFT", None),
    ("sb-dk-0917", "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.17", "agentic_sft", 2, "10T focused SWE/code/agent SFT (semantic LM-head init)", None),
    ("sb-dk-0920", "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.20", "agentic_sft", 2, "10T focused SWE/code/agent SFT (5-row scaled LR)", None),
    ("sb-dk-0921", "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21", "agentic_sft", 2, "10T Broad 203-leaf Datakit + Terminus SFT", None),
    ("sb-dk-1005", "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05", "agentic_sft", 2, "10T Broad 216-source A/B agentic+general SFT (4750 steps)", None),
    ("sb-relay-acont", "laion/snowball-67b-a2b-relay-sft-acont-step999", "agentic_sft", 2, "10T Relay agentic SFT (acont step 999)", None),
    ("sb-relay-allkimi", "laion/snowball-67b-a2b-relay-sft-allkimi-step1203", "agentic_sft", 2, "10T Relay SWE/Terminal agentic SFT (allkimi step 1203)", None),
    ("sb-dk-repro-222", "open-athena/Grug-67B-A2B-Datakit-SFT-Repro-262K-Step222-2026.10.25", "agentic_sft", 2, "10T Datakit SFT repro step 222", None),
    ("sb-dk-repro-1024", "open-athena/Grug-67B-A2B-Datakit-SFT-Repro-262K-Step1024-2026.10.28", "agentic_sft", 2, "10T Datakit SFT repro step 1024", None),
    ("sb-dk-repro-2048", "open-athena/Grug-67B-A2B-Datakit-SFT-Repro-262K-Step2048-2026.10.29", "agentic_sft", 2, "10T Datakit SFT repro step 2048", None),
    ("sb-shootout-plain", "open-athena/Snowball-67B-A2B-SFT-Shootout-Contributor-Plain-v0.1-2026.10.22", "agentic_sft", 2, "v0.1 -> Contributor plain agentic SFT (#10213)", None),
    ("sb-shootout-plateau", "open-athena/Snowball-67B-A2B-SFT-Shootout-Plateau-Contributor-v0.1-2026.10.23", "agentic_sft", 2, "v0.1 -> Contributor plateau-drop agentic SFT (#10213)", None),
    ("sb-plateau-swe10", "hrshtv/plateau-dropping-grug-67b-a2b-swe-10ep", "agentic_sft", 2, "SWE 10-epoch plateau dropping SFT", None),
    # --- Stratum 4: Agentic RL, Mixed-Task RL, Post-Agentic Merges & Releases ---
    ("sb-r2egym-new24", "laion/snowball-67b-a2b-rl-r2egym-newstack-step24", "agentic_rl_merge", 3, "5.7T Nemotron-Terminal -> R2E-Gym agentic RL step 24", None),
    ("sb-ota-r2egym-30", "laion/snowball-67b-a2b-sft-ota-rl-r2egym-step30", "agentic_rl_merge", 3, "5.7T OTA SFT -> R2E-Gym agentic RL step 30", None),
    ("sb-57t-mixed-rlvr", "open-athena/Snowball-67B-A2B-5.7T-Mixed-RLVR-Step38", "agentic_rl_merge", 3, "5.7T Nemotron-Terminal -> Mixed RLVR step 38", None),
    ("sb-0921-dr-doom", "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom", "agentic_rl_merge", 3, "10T Datakit 09.21 -> Dr-Doom FTPO", None),
    ("sb-antidoom-s12", "open-athena/Grug-67B-A2B-Antidoom-RLVR1-Step12-2026.10.02", "agentic_rl_merge", 3, "10T Antidoom RLVR1 step 12", None),
    ("sb-antidoom-kl20", "open-athena/Grug-67B-A2B-Antidoom-RLVR1-Reference-KL-Step20-2026.10.04", "agentic_rl_merge", 3, "10T Antidoom RLVR1 reference-KL step 20", None),
    ("sb-bfcl-recovery", "open-athena/Grug-67B-A2B-BFCL-Recovery", "agentic_rl_merge", 3, "10T Antidoom -> BFCL DPO recovery", None),
    ("sb-bfcl-ftpo", "open-athena/Grug-67B-A2B-BFCL-Protocol-FTPO", "agentic_rl_merge", 3, "10T BFCL Recovery -> BFCL Protocol FTPO", None),
    ("sb-merge-nupa-100", "open-athena/Grug-67B-A2B-Merge-NUPA-BFCL-Shared100-2026.10.09", "agentic_rl_merge", 3, "10T NUPA/BFCL merge shared 100%", None),
    ("sb-merge-c2-ties", "open-athena/Grug-67B-A2B-Merge-Campaign2-DARE-TIES-02-2026.10.10", "agentic_rl_merge", 3, "10T Campaign-2 DARE-TIES merge", None),
    ("sb-merge-c3-lin", "open-athena/Grug-67B-A2B-Merge-Campaign3-DARE-Linear-02-2026.10.12", "agentic_rl_merge", 3, "10T Campaign-3 DARE-Linear merge (v0)", None),
    ("sb-merge-c4-ad05", "open-athena/Grug-67B-A2B-Merge-Campaign4-Adaptive-Delta-05-2026.10.14", "agentic_rl_merge", 3, "10T Campaign-4 Adaptive-Delta 0.5 merge", None),
    ("sb-v0.1", "open-athena/Marin-Snowball-67B-A2B-v0.1", "agentic_rl_merge", 3, "Release v0.1 (Smartie .32 step 14)", None),
    ("sb-smartie-49-s12", "open-athena/Snowball-Smartie-RL-2026.10.17.49-step12", "agentic_rl_merge", 3, "Smartie .49 six-source continuation RL step 12", None),
    ("sb-smartie-57-s8", "open-athena/Snowball-Smartie-RL-2026.10.19.57-step8", "agentic_rl_merge", 3, "Smartie .57 RL step 8", None),
    ("sb-id-a13", "open-athena/Snowball-67B-A2B-Identity-PathB-A13-2026.10.30", "agentic_rl_merge", 3, "v0.1 -> Identity PathB A13 SFT", None),
    ("sb-arm-a", "open-athena/snowball-arm-a-doom-rlvr-step40", "agentic_rl_merge", 3, "10T Arm A Doom RLVR step 40 (Dec policy)", None),
    ("sb-v0.2", "open-athena/Marin-Snowball-67B-A2B-v0.2", "agentic_rl_merge", 3, "Release v0.2 (RLVR step 40, Dec policy)", None),
    ("sb-v0.25", "open-athena/Marin-Snowball-67B-A2B-v0.25", "agentic_rl_merge", 3, "Release v0.25 (Dec policy)", None),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-catalog", required=True)
    ap.add_argument("--output-path", required=True)
    args = ap.parse_args()

    configure_coreweave_s3()
    with open_url(args.clean_catalog, "r") as f:
        catalog = json.load(f)
    by_cid = {m["canonical_id"]: m for m in catalog["models"]}

    api = HfApi()

    def check_one(spec: tuple[str, str, str, int, str, str | None]) -> dict[str, Any]:
        sid, repo, stratum, level, note, fb = spec
        rec: dict[str, Any] = {
            "short_id": sid,
            "hf_repo": repo,
            "stratum": stratum,
            "agentic_exposure_level": level,
            "recipe_note": note,
            "fallback_s3": fb,
            "hf_accessible": False,
            "hf_sha": None,
            "max_position_embeddings": None,
            "model_type": None,
            "has_tokenizer": False,
            "error": None,
        }
        try:
            info = api.model_info(repo)
            rec["hf_accessible"] = True
            rec["hf_sha"] = info.sha
            siblings = {s.rfilename for s in (info.siblings or [])}
            rec["has_tokenizer"] = "tokenizer.json" in siblings or "tokenizer_config.json" in siblings
            cfg_path = hf_hub_download(repo, "config.json", revision=info.sha)
            cfg = json.loads(Path(cfg_path).read_text())
            rec["max_position_embeddings"] = cfg.get("max_position_embeddings")
            rec["model_type"] = cfg.get("model_type")
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"

        cat = by_cid.get(repo.lower())
        if cat is None and fb:
            cat = by_cid.get(fb.lower().rstrip("/"))
        if cat:
            rec["harvest_gpqa_full"] = cat.get("gpqa_full")
            rec["harvest_gpqa_any"] = cat.get("gpqa_any")
            rec["harvest_gpqa_max_toks"] = cat.get("gpqa_max_toks")
            rec["harvest_agentic"] = cat.get("agentic") or {}
        else:
            rec["harvest_gpqa_full"] = None
            rec["harvest_gpqa_any"] = None
            rec["harvest_gpqa_max_toks"] = []
            rec["harvest_agentic"] = {}
        return rec

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(check_one, COHORT_SPECS))

    with open_url(args.output_path, "w") as f:
        json.dump({"n_models": len(results), "models": results}, f, indent=2)

    ok_n = sum(1 for r in results if r["hf_accessible"])
    print(f"\n=== VERIFIED {ok_n}/{len(results)} HF REPOS ===")
    for r in results:
        status = f"OK@{str(r['hf_sha'])[:8]} maxpos={r['max_position_embeddings']} tok={'Y' if r['has_tokenizer'] else 'N'}" if r["hf_accessible"] else f"ERR({r['error']})"
        gpqa = r["harvest_gpqa_full"] if r["harvest_gpqa_full"] is not None else (f"any:{r['harvest_gpqa_any']}" if r["harvest_gpqa_any"] is not None else "-")
        ag_keys = sorted(k for k in r["harvest_agentic"] if k in ("swebench-verified", "swebench-recovery", "tb2-recovery", "ot-tblite-recovery", "bfcl", "tau3-pi"))
        print(f"  [{r['stratum']:26s} L{r['agentic_exposure_level']}] {r['short_id']:20s} | {status:34s} | gpqa={str(gpqa):10s} | ag={ag_keys}")


if __name__ == "__main__":
    main()
