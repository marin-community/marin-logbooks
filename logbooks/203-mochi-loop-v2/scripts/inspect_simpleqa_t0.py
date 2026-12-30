# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Quick in-region CPU diagnostic for DIRECTIVE-1230-0715 Step 3 mechanism pinpoint.

1. Measures SimpleQA prompt_tokens + first-token distribution across the 4 thinking-entry
   transitions (base_no_think->h3_think n=42 vs no_think->no_think n=920 vs base_think n=38).
2. Computes exact geometric alignment between Arm C's 3 edited heads (L35H01, L46H00, L46H01
   o_proj columns) + F2 v2 probes and the unembedding vectors W_U[<|end_think|>, <|eot_id|>].
3. Checks the onset position distribution of pure unmodified SFT2 strict loops in loop-corpus/v3.
"""

from __future__ import annotations

import json
import struct
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import rigging.filesystem.factory as fs_factory
from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from transformers import AutoTokenizer

CKPT_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
DIAG_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/diagnostics/token_anomalies_simpleqa_ds1000.json"
PROBES_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f2_v2_probes/f2_v2_probes_bundle.npz"
CORPUS_V3_S3 = "s3://marin-us-east-08a/marin/experiments/loop-collect/loop-corpus/v3"
SIMPLEQA_H3_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/marin_2026_12_10/loopv2-armH3-orth-dec2026-a2-simpleqa-verified/results"
SIMPLEQA_BASE_S3 = "s3://marin-us-east-02a/marin/evals/policy-marin-2026-12-10-mochi-sft2-step404731-simpleqa-verified-44872a5d952ac8d10aa7885513429fa2-261fe732011b-a1/results"


def _read_safetensors_tensor(fs: Any, path: str, tensor_name: str) -> np.ndarray:
    with fs.open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        info = header[tensor_name]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        f.seek(8 + hdr_len + start)
        raw = f.read(end - start)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        arr = (u16 << 16).view(np.float32).reshape(shape)
        return arr
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    raise ValueError(f"Unsupported dtype {dtype}")


def main() -> int:
    configure_coreweave_s3()
    tok = AutoTokenizer.from_pretrained("marin-community/marin-tokenizer-tools", revision="3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09")
    special_names = [
        "<|start_think|>",
        "<|end_think|>",
        "<think>",
        "</think>",
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|im_end|>",
    ]
    tok_ids = {}
    for name in special_names:
        tid = tok.convert_tokens_to_ids(name)
        if tid is not None and tid != tok.unk_token_id:
            tok_ids[name] = int(tid)
    print("SPECIAL_TOKEN_IDS:", json.dumps(tok_ids), flush=True)

    # 1. Inspect SimpleQA prompt_tokens and actual token structure from the HF paired parquet (or S3)
    from evalrecords.rollout_results import SCORED_OUTCOMES, terminal_attempts
    from finestore.reader import ReadView

    def _scan_simpleqa_meta(results_uri: str) -> dict[str, dict[str, Any]]:
        rv = ReadView(results_uri)
        atts = terminal_attempts(rv)
        keys = [k for k, a in sorted(atts.items()) if a.get("outcome") in SCORED_OUTCOMES]
        bnames = [atts[k]["result_blob"] for k in keys if atts[k].get("result_blob")]
        blobs: dict[str, bytes] = {}
        for i in range(0, len(bnames), 256):
            blobs.update(rv.read_blobs(bnames[i : i + 256]))
        out = {}
        for k in keys:
            a = atts[k]
            raw = json.loads(blobs[a["result_blob"]]) if a.get("result_blob") in blobs else {}
            ptok = int(a.get("prompt_tokens") or 0)
            ctok = int(a.get("completion_tokens") or 0)
            reas = ""
            cont = ""
            convs = raw.get("conversations") or []
            if convs:
                steps = convs[0].get("steps") or []
                if steps:
                    t0 = (steps[0] or {}).get("turn") or {}
                    rm = (t0.get("metadata") or {}).get("evaluation_raw_message") or t0.get("message") or {}
                    if isinstance(rm, dict):
                        reas = str(rm.get("reasoning_content") or rm.get("reasoning") or "")
                        cont = str(rm.get("content") or "")
            out[f"{k[0]}|{k[1]}|{k[2]}"] = {
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "has_think": bool(reas.strip()),
                "reas_prefix": reas[:80],
                "cont_prefix": cont[:80],
            }
        return out

    b_meta = _scan_simpleqa_meta(SIMPLEQA_BASE_S3)
    h_meta = _scan_simpleqa_meta(SIMPLEQA_H3_S3)
    shared = sorted(set(b_meta) & set(h_meta))
    by_trans: dict[str, list[int]] = {}
    h3_think_prefixes: list[str] = []
    for k in shared:
        bt = b_meta[k]["has_think"]
        ht = h_meta[k]["has_think"]
        tr = f"b{'T' if bt else 'N'}_h{'T' if ht else 'N'}"
        by_trans.setdefault(tr, []).append(b_meta[k]["prompt_tokens"])
        if not bt and ht:
            h3_think_prefixes.append(h_meta[k]["reas_prefix"])
    print("\n=== SIMPLEQA PROMPT_TOKENS BY THINKING TRANSITION ===")
    for tr, ptoks in sorted(by_trans.items()):
        arr = np.asarray(ptoks, dtype=np.float64)
        print(
            f"  {tr}: n={len(ptoks):4d} | prompt_tok min={arr.min():.0f} p10={np.percentile(arr,10):.0f} "
            f"p50={np.percentile(arr,50):.0f} p90={np.percentile(arr,90):.0f} p95={np.percentile(arr,95):.0f} max={arr.max():.0f}",
            flush=True,
        )
    print("Sample bN_hT reasoning starts:", h3_think_prefixes[:10], flush=True)

    # 2. Geometric alignment of Arm C heads (L35H01, L46H00, L46H01) with W_U[<|end_think|>, <|eot_id|>]
    fs_c, pfx_c = fs_factory.url_to_fs(CKPT_S3)
    with fs_c.open(f"{pfx_c}/model.safetensors.index.json", "rb") as f:
        wmap = json.loads(f.read().decode("utf-8"))["weight_map"]

    lm_key = "lm_head.weight"
    lm_head = _read_safetensors_tensor(fs_c, f"{pfx_c}/{wmap[lm_key]}", lm_key)
    print(f"\nlm_head shape: {lm_head.shape}", flush=True)

    # Unit unembedding vectors for exit tokens
    exit_vecs = {}
    for name, tid in tok_ids.items():
        v = lm_head[tid].astype(np.float64)
        exit_vecs[name] = v / (np.linalg.norm(v) + 1e-12)

    # Random baseline alignment for d=lm_head.shape[1], head_dim=128: E[||u^T W_h|| / ||W_h||_F] ~ sqrt(1/d)
    d_model = lm_head.shape[1]
    print(f"Expected random cosine/proj norm for 128-dim head in d={d_model}: {np.sqrt(1.0/d_model):.5f}", flush=True)

    for layer, heads in [(35, [0, 1, 2, 3]), (46, [0, 1, 2, 3])]:
        ok = f"model.layers.{layer}.self_attn.o_proj.weight"
        wo = _read_safetensors_tensor(fs_c, f"{pfx_c}/{wmap[ok]}", ok)  # [d_model, num_heads*128]
        print(f"\nLayer {layer} o_proj shape={wo.shape}:")
        for h in heads:
            wh = wo[:, h * 128 : (h + 1) * 128].astype(np.float64)  # [d_model, 128]
            frob = np.linalg.norm(wh)
            # Energy fraction of W_h along each exit unembedding direction: ||u^T W_h||_2 / ||W_h||_F
            # Compare against median across all 48 heads
            scores = {}
            for name, u in exit_vecs.items():
                proj_norm = float(np.linalg.norm(u @ wh))
                scores[name] = round(proj_norm / max(1e-12, frob), 5)
            print(f"  L{layer}H{h:02d} (||W||_F={frob:.2f}): {scores}", flush=True)

    # 3. Check pure unmodified SFT2 loop onset positions in loop-corpus/v3 (or v2)
    for ver in ("v3", "v2"):
        cand = f"s3://marin-us-east-08a/marin/experiments/loop-collect/loop-corpus/{ver}"
        fs_l, p_l = fs_factory.url_to_fs(cand)
        if fs_l.exists(p_l):
            files = sorted(f for f in fs_l.find(p_l) if f.endswith(".parquet") and "sft2" in f.lower() and "real" in f.lower())
            if not files:
                files = sorted(f for f in fs_l.find(p_l) if f.endswith(".parquet"))
            print(f"\nloop-corpus/{ver} files ({len(files)}): {[Path(x).name for x in files[:8]]}", flush=True)
            for fp in files[:3]:
                with fs_l.open(fp, "rb") as f:
                    tbl = pq.read_table(f)
                cols = tbl.column_names
                print(f"  {Path(fp).name}: rows={tbl.num_rows}, cols={cols[:15]}", flush=True)
                for col in ("onset_token", "loop_start", "strict_onset", "prompt_tokens", "resp_tokens", "response_tokens", "onset_pos"):
                    if col in cols:
                        vals = [v for v in tbl[col].to_pylist() if v is not None and v >= 0]
                        if vals:
                            arr = np.asarray(vals, dtype=np.float64)
                            print(
                                f"    {col}: n={len(vals)} min={arr.min():.0f} p01={np.percentile(arr,1):.0f} "
                                f"p05={np.percentile(arr,5):.0f} p10={np.percentile(arr,10):.0f} "
                                f"p25={np.percentile(arr,25):.0f} p50={np.percentile(arr,50):.0f}",
                                flush=True,
                            )
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
