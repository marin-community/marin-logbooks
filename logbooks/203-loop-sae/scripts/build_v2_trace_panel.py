# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build expanded, leakage-free v2 trace panel for Arm F1 SAE training & calibration.

Combines:
  1. #198 traces/v2 (170 strict, 170 matched controls, 32 rambling)
  2. item5_obs/panel_v1.jsonl.gz (240 complete clean Arm 0 responses + benign finished ARC grids)
  3. item3_copy_suite.py oracle legitimate-copy traces (5 families x 4 look-back distances <500..4800)
  4. loop-collect corpus (sft2_unmodified_real, sft2_unmodified_benign, optional clean_ctrl & aux_real)

Enforces strict anti-leakage split: ANY trace from held-out eval benchmarks
(gpqa-diamond, ifbench, imo-proofbench, livecodebench, pdbthink) + held-out 25% of benign/copy
traces is assigned split='val' and NEVER used for SAE training or feature selection.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "203-mochi-loop-v2" / "scripts"))
from item3_copy_suite import build_suite
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer

TRACES_198_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/traces/v2/trace_set.jsonl.gz"
ITEM5_PANEL_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/item5_obs/panel_v1.jsonl.gz"
CORPUS_V1_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/v1"
OUT_PANEL_S3 = "s3://marin-us-east-08a/marin/experiments/loop-sae/activations/v2/panel_v2.jsonl.gz"

HELDOUT_BENCH_SUBSTRS = (
    "gpqa-diamond",
    "gpqa_diamond",
    "ifbench",
    "imo-proofbench",
    "imo_proofbench",
    "livecodebench",
    "pdbthink",
)


def _is_heldout_family(family: str) -> bool:
    f = family.lower()
    return any(s in f for s in HELDOUT_BENCH_SUBSTRS)


def _read_jsonl_gz(uri: str) -> list[dict[str, Any]]:
    fs, p = fs_factory.url_to_fs(uri)
    if not fs.exists(p):
        return []
    with fs.open(p, "rb") as f:
        raw = gzip.decompress(f.read()).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _oracle_copy_text(it: dict[str, Any]) -> str:
    if it["family"] == "code_edits":
        lines = []
        for h in it["expected"]["handlers"]:
            lines.append(
                f"def {h['fn']}(x: int) -> int:\n    acc = x * {h['scale']}\n    acc = acc + {h['offset']}\n    return acc"
            )
        return "```python\n" + "\n\n".join(lines) + "\n```"
    if it["family"] == "tool_retries" and it["mode"] == "progress_req":
        return "```json\n" + json.dumps(
            {"tool": "abort_task", "args": {"error_code": it["expected"]["error_code"], "reason": "non-retryable"}}
        ) + "\n```"
    return "```json\n" + json.dumps(it["expected"]) + "\n```"


def _make_copy_suite_records(tok: Any, pairs_per_family: int, max_eval_len: int) -> list[dict[str, Any]]:
    """Build teacher-forced oracle legitimate-copy traces (zero LLM generation)."""
    items = build_suite(seed=20261229, pairs_per_family=pairs_per_family)
    out: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        # Use copy_req items (exact faithful copying) as legitimate_copy controls
        if it.get("mode") != "copy_req":
            continue
        msgs = [{"role": "user", "content": it["prompt"]}]
        try:
            prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            prompt_text = f"<|im_start|>user\n{it['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        oracle_resp = _oracle_copy_text(it)
        prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
        resp_ids = tok.encode(oracle_resp, add_special_tokens=False)
        full_ids = prompt_ids + resp_ids
        if len(full_ids) > max_eval_len or len(resp_ids) < 16:
            continue
        # Deterministic 75/25 train/val split by pair index
        h_val = int(hashlib.sha256(it["id"].encode()).hexdigest()[:8], 16) % 4
        split = "val" if h_val == 0 else "train"
        out.append(
            {
                "source": "item3_copy_oracle",
                "benchmark": f"copy_{it['family']}",
                "role": "legitimate_copy",
                "split": split,
                "prompt_len": len(prompt_ids),
                "eval_len": len(full_ids),
                "onset_abs": len(prompt_ids) + max(0, len(resp_ids) // 4),
                "period": 0,
                "eval_token_ids": full_ids,
                "uid": f"copy_oracle|{it['id']}",
            }
        )
    return out


def _stratified_sample(
    recs: list[dict[str, Any]], max_n: int, key_fn: Any, seed: int
) -> list[dict[str, Any]]:
    if max_n <= 0 or len(recs) <= max_n:
        return list(recs)
    rng = random.Random(seed)
    by_k: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_k[key_fn(r)].append(r)
    for k in by_k:
        rng.shuffle(by_k[k])
    keys = sorted(by_k.keys(), key=str)
    selected: list[dict[str, Any]] = []
    while len(selected) < max_n:
        progressed = False
        for k in keys:
            if by_k[k] and len(selected) < max_n:
                selected.append(by_k[k].pop())
                progressed = True
        if not progressed:
            break
    return selected


def _convert_corpus_rec(
    r: dict[str, Any], role: str, tok: Any, max_eval_len: int
) -> dict[str, Any] | None:
    fam = str(r.get("family") or r.get("benchmark") or "unknown")
    split = "val" if _is_heldout_family(fam) else "train"

    tok_ids = r.get("replay_token_ids")
    p_len = r.get("replay_prompt_len")
    if tok_ids and isinstance(tok_ids, list) and len(tok_ids) >= 64:
        full_ids = [int(x) for x in tok_ids[:max_eval_len]]
        prompt_len = int(p_len) if p_len is not None else min(256, len(full_ids) // 4)
    else:
        ptxt = str(r.get("prompt_text") or "")
        rtxt = str(r.get("response_text_prefix") or r.get("pre_onset_window") or "")
        if not rtxt:
            return None
        prompt_ids = tok.encode(ptxt, add_special_tokens=False) if ptxt else []
        resp_ids = tok.encode(rtxt, add_special_tokens=False)
        full_ids = (prompt_ids + resp_ids)[:max_eval_len]
        prompt_len = min(len(prompt_ids), len(full_ids) - 16)
        if len(full_ids) - prompt_len < 32:
            return None

    onset_resp = int(r.get("onset_tok") or r.get("onset_resp") or 0)
    onset_abs = prompt_len + max(0, onset_resp)
    if onset_abs >= len(full_ids) - 16:
        onset_abs = max(prompt_len, len(full_ids) - 128)
    period = max(0, int(r.get("period_tok") or r.get("period") or 0))
    return {
        "source": str(r.get("source") or r.get("checkpoint_tier") or "loop_collect"),
        "benchmark": fam,
        "role": role,
        "split": split,
        "prompt_len": prompt_len,
        "eval_len": len(full_ids),
        "onset_abs": onset_abs,
        "period": period,
        "eval_token_ids": full_ids,
        "uid": str(r.get("record_id") or f"{fam}|{r.get('prompt_id')}|{onset_resp}|{period}"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-198-s3", default=TRACES_198_S3)
    parser.add_argument("--item5-panel-s3", default=ITEM5_PANEL_S3)
    parser.add_argument("--corpus-prefix", default=CORPUS_V1_PREFIX)
    parser.add_argument("--out-s3", default=OUT_PANEL_S3)
    parser.add_argument("--max-eval-len", type=int, default=20480)
    parser.add_argument("--max-collect-real", type=int, default=550)
    parser.add_argument("--max-collect-benign", type=int, default=160)
    parser.add_argument("--max-collect-clean", type=int, default=250)
    parser.add_argument("--max-collect-aux", type=int, default=120)
    parser.add_argument("--copy-pairs-per-family", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()

    t0 = time.monotonic()
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/loopsae_v2_tok"))

    panel: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    def _add(rec: dict[str, Any]) -> bool:
        ids = rec["eval_token_ids"]
        # Dedup by prefix+suffix token fingerprint + role
        sig = f"{rec['role']}|{len(ids)}|{ids[:32]}|{ids[-32:]}"
        h = hashlib.sha1(sig.encode()).hexdigest()
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        panel.append(rec)
        return True

    # 1. #198 traces/v2 (372 traces: strict, control, rambling)
    t198 = _read_jsonl_gz(args.traces_198_s3)
    n_198 = 0
    for r in t198:
        ids = [int(x) for x in r["eval_token_ids"][: args.max_eval_len]]
        fam = str(r["benchmark"])
        split = "val" if (_is_heldout_family(fam) or r.get("split") == "val") else "train"
        rec = {
            "source": "198_traces_v2",
            "benchmark": fam,
            "role": str(r["role"]),
            "split": split,
            "prompt_len": min(int(r["prompt_len"]), len(ids) - 16),
            "eval_len": len(ids),
            "onset_abs": min(int(r["onset_abs"]), len(ids) - 16),
            "period": int(r.get("period", 0)),
            "eval_token_ids": ids,
            "uid": f"198|{r.get('trace_idx')}",
        }
        if _add(rec):
            n_198 += 1

    # 2. Item 5 clean Arm 0 responses + benign finished ARC-AGI-2 grids
    i5 = _read_jsonl_gz(args.item5_panel_s3)
    n_i5_clean = 0
    n_i5_benign = 0
    for r in i5:
        grp = r.get("group")
        if grp not in ("clean_arm0", "benign_arc_grid"):
            continue
        ids = [int(x) for x in r["eval_token_ids"][: args.max_eval_len]]
        fam = str(r["benchmark"])
        if grp == "clean_arm0":
            role = "non_loop_control"
            split = "val" if _is_heldout_family(fam) else "train"
        else:
            role = "legitimate_copy"
            h_v = int(hashlib.sha256(str(r.get("item_key")).encode()).hexdigest()[:8], 16) % 4
            split = "val" if h_v == 0 else "train"
        p_len = min(int(r["prompt_len"]), len(ids) - 16)
        onset_resp = int(r.get("onset_resp", -1))
        onset_abs = p_len + onset_resp if onset_resp >= 0 else p_len + max(0, (len(ids) - p_len) // 2)
        onset_abs = min(onset_abs, len(ids) - 16)
        rec = {
            "source": f"item5_{grp}",
            "benchmark": fam,
            "role": role,
            "split": split,
            "prompt_len": p_len,
            "eval_len": len(ids),
            "onset_abs": onset_abs,
            "period": int(r.get("period", 0)),
            "eval_token_ids": ids,
            "uid": f"item5|{r.get('item_key')}",
        }
        if _add(rec):
            if grp == "clean_arm0":
                n_i5_clean += 1
            else:
                n_i5_benign += 1

    # 3. Item 3 legitimate-copy oracle completions (5 families x 4 distances)
    copy_recs = _make_copy_suite_records(tok, args.copy_pairs_per_family, args.max_eval_len)
    n_copy_oracle = sum(1 for r in copy_recs if _add(r))

    # 4. loop-collect corpus (SFT2 unmodified real + benign + optional clean ctrl + aux real)
    cpfx = args.corpus_prefix.rstrip("/")
    c_real_raw = _read_jsonl_gz(f"{cpfx}/sft2_unmodified_real.jsonl.gz")
    c_benign_raw = _read_jsonl_gz(f"{cpfx}/sft2_unmodified_benign.jsonl.gz")
    c_clean_raw = _read_jsonl_gz(f"{cpfx}/sft2_unmodified_clean_ctrl.jsonl.gz")
    c_aux_raw = _read_jsonl_gz(f"{cpfx}/auxiliary_real.jsonl.gz")

    c_real_conv = [
        x
        for r in c_real_raw
        if (x := _convert_corpus_rec(r, "strict_loop", tok, args.max_eval_len)) is not None
    ]
    c_real_sel = _stratified_sample(
        c_real_conv,
        args.max_collect_real,
        key_fn=lambda x: (x["split"], x["benchmark"], "gt2k" if x["period"] > 2048 else ("le64" if x["period"] <= 64 else "mid")),
        seed=args.seed,
    )
    n_c_real = sum(1 for r in c_real_sel if _add(r))

    c_benign_conv = [
        x
        for r in c_benign_raw
        if (x := _convert_corpus_rec(r, "legitimate_copy", tok, args.max_eval_len)) is not None
    ]
    # Split benign 75/25 if not heldout family
    for x in c_benign_conv:
        if x["split"] == "train":
            hv = int(hashlib.sha256(x["uid"].encode()).hexdigest()[:8], 16) % 4
            if hv == 0:
                x["split"] = "val"
    c_benign_sel = _stratified_sample(c_benign_conv, args.max_collect_benign, key_fn=lambda x: (x["split"], x["benchmark"]), seed=args.seed + 1)
    n_c_benign = sum(1 for r in c_benign_sel if _add(r))

    c_clean_conv = [
        x
        for r in c_clean_raw
        if (x := _convert_corpus_rec(r, "non_loop_control", tok, args.max_eval_len)) is not None
    ]
    c_clean_sel = _stratified_sample(c_clean_conv, args.max_collect_clean, key_fn=lambda x: (x["split"], x["benchmark"]), seed=args.seed + 2)
    n_c_clean = sum(1 for r in c_clean_sel if _add(r))

    # Auxiliary real: train-only non-heldout families for SFT2 text-replay onset enrichment
    c_aux_conv = [
        x
        for r in c_aux_raw
        if (x := _convert_corpus_rec(r, "strict_loop", tok, args.max_eval_len)) is not None
        and x["split"] == "train"
    ]
    c_aux_sel = _stratified_sample(
        c_aux_conv,
        args.max_collect_aux,
        key_fn=lambda x: (x["benchmark"], "gt2k" if x["period"] > 2048 else "le2k"),
        seed=args.seed + 3,
    )
    n_c_aux = sum(1 for r in c_aux_sel if _add(r))

    for i, r in enumerate(panel):
        r["trace_idx"] = i

    gz = gzip.compress("\n".join(json.dumps(r) for r in panel).encode("utf-8"), compresslevel=5)
    ofs, opth = fs_factory.url_to_fs(args.out_s3)
    with ofs.open(opth, "wb") as f:
        f.write(gz)

    by_role_split = Counter((r["split"], r["role"]) for r in panel)
    by_source = Counter(r["source"] for r in panel)
    by_period_strict = Counter(
        (r["split"], "gt2k" if r["period"] > 2048 else ("le64" if r["period"] <= 64 else "mid"))
        for r in panel
        if r["role"] == "strict_loop"
    )
    val_benches = sorted({r["benchmark"] for r in panel if r["split"] == "val"})
    tr_benches = sorted({r["benchmark"] for r in panel if r["split"] == "train"})
    summary = {
        "out_s3": args.out_s3,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_total": len(panel),
        "added_counts": {
            "198_v2": n_198,
            "item5_clean": n_i5_clean,
            "item5_benign_arc": n_i5_benign,
            "item3_copy_oracle": n_copy_oracle,
            "collect_sft2_real": n_c_real,
            "collect_sft2_benign": n_c_benign,
            "collect_sft2_clean": n_c_clean,
            "collect_aux_real": n_c_aux,
        },
        "by_split_role": {f"{s}|{r}": c for (s, r), c in sorted(by_role_split.items())},
        "strict_by_split_period": {f"{s}|{p}": c for (s, p), c in sorted(by_period_strict.items())},
        "by_source": dict(by_source),
        "n_train_benchmarks": len(tr_benches),
        "val_benchmarks": val_benches,
        "total_eval_tokens": sum(r["eval_len"] for r in panel),
    }
    sum_uri = args.out_s3.replace(".jsonl.gz", "_summary.json")
    sfs, spth = fs_factory.url_to_fs(sum_uri)
    payload = json.dumps(summary, indent=2)
    with sfs.open(spth, "wb") as f:
        f.write(payload.encode("utf-8"))

    print("LOOPSAE_V2_PANEL_BEGIN")
    print(payload)
    print("LOOPSAE_V2_PANEL_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
