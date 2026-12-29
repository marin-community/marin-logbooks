# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Score exact paired MRCR-64, RULER-256k, and Item-3 deltas from saved COORD-1800 fixstop probes
and publish byte-identical #202 hook aliases for mochi-lce-redo Item 3 launches."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import logical_samples
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from scipy import stats
from taskcompendium.importers.evalchemy.scorers.long_context import grade_nonce_similarity

SRC_HOOK = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH3-orth-armC-f2v2-L45-L46-urms.npz"
ALIAS_HOOKS = (
    "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-hook-202-pre390k-h3orth.npz",
    "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-hook-202-post393k-h3orth.npz",
)

PROBE_PREFIX = "s3://marin-us-east-08a/marin/experiments/loop-sae/coord1800"
RUNS = {
    "pre_base": "pre390k_fixstop_unrepaired",
    "pre_h3": "pre390k_fixstop_h3orth",
    "post_base": "post393k_fixstop_unrepaired",
    "post_h3": "post393k_fixstop_h3orth",
}

BASELINE_MRCR = {
    "mrcr-32k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-32k-693e54e25dab5401b8597569566e7678/record.json",
    "mrcr-65k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-65k-f649091190115684a8778f04ab2beae0/record.json",
    "mrcr-128k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-128k-0f88b7098a2b5b3a9654fea849821f0f/record.json",
    "mrcr-256k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-256k-c697ee9a086054209f392b3338f71030/record.json",
}
BASELINE_RULER = "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-ruler-256k-858deda2100a55fdad5a9657b1051dce/record.json"


def _read_jsonl_gz(url: str) -> list[dict[str, Any]]:
    fs, p = fs_factory.url_to_fs(url)
    with fs.open(p, "rb") as f:
        raw = gzip.decompress(f.read()).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _publish_aliases() -> dict[str, Any]:
    fs, sp = fs_factory.url_to_fs(SRC_HOOK)
    with fs.open(sp, "rb") as f:
        blob = f.read()
    src_sha = hashlib.sha256(blob).hexdigest()
    published = {}
    for dst in ALIAS_HOOKS:
        dfs, dp = fs_factory.url_to_fs(dst)
        with dfs.open(dp, "wb") as f:
            f.write(blob)
        with dfs.open(dp, "rb") as f:
            chk = hashlib.sha256(f.read()).hexdigest()
        assert chk == src_sha, f"SHA mismatch for {dst}"
        published[dst] = {"bytes": len(blob), "sha256": chk}
    return {"source": SRC_HOOK, "sha256": src_sha, "bytes": len(blob), "aliases": published}


def _load_gold_mrcr() -> dict[tuple[str, str], tuple[str, str]]:
    """Extract (nonce, expected) from FineStore tasks / logical_samples."""
    gold: dict[tuple[str, str], tuple[str, str]] = {}
    for win, rpath in BASELINE_MRCR.items():
        rec = read_record(rpath)
        reader = ReadView(rec.results_path)
        # Inspect logical_samples columns available
        sample_rows = list(logical_samples(reader))
        if sample_rows and win == "mrcr-32k":
            print("DEBUG sample keys:", list(sample_rows[0].keys()), flush=True)
            print("DEBUG sample grading:", str(sample_rows[0].get("grading"))[:300], flush=True)
            print("DEBUG sample target:", repr(str(sample_rows[0].get("target"))[:120]), flush=True)
            print("DEBUG sample metadata:", str(sample_rows[0].get("metadata"))[:300], flush=True)
        for s in sample_rows:
            doc_id = str(s.get("doc_id") or "")
            tgt = str(s.get("target") or "")
            gr = s.get("grading") or {}
            det = gr.get("detail")
            if isinstance(det, str):
                try:
                    det = json.loads(det)
                except Exception:
                    det = None
            nonce = ""
            expected = tgt
            if isinstance(det, dict):
                inner = det.get("detail") if isinstance(det.get("detail"), dict) else det
                nonce = str(inner.get("nonce") or inner.get("random_string_to_prepend") or inner.get("prefix") or "")
                if not expected:
                    expected = str(inner.get("expected") or inner.get("gold") or inner.get("answer") or "")
            gold[(win, doc_id)] = (nonce, expected)
    return gold


def main() -> int:
    configure_coreweave_s3()
    pub = _publish_aliases()
    print("Published aliases:", json.dumps(pub, indent=2), flush=True)

    # Load saved probe rows
    mrcr = {k: _read_jsonl_gz(f"{PROBE_PREFIX}/{v}_mrcr.jsonl.gz") for k, v in RUNS.items()}
    ruler = {k: _read_jsonl_gz(f"{PROBE_PREFIX}/{v}_ruler.jsonl.gz") for k, v in RUNS.items()}
    copy = {k: _read_jsonl_gz(f"{PROBE_PREFIX}/{v}_copy.jsonl.gz") for k, v in RUNS.items()}

    # Inspect MRCR and RULER exact response agreement (unrepaired vs H3-orth) + sample previews
    out: dict[str, Any] = {"aliases": pub, "mrcr_agreement": {}, "ruler_agreement": {}, "copy_paired": {}}
    for ckpt in ("pre", "post"):
        mb = {(r["window"], r["source_row"]): r for r in mrcr[f"{ckpt}_base"]}
        mh = {(r["window"], r["source_row"]): r for r in mrcr[f"{ckpt}_h3"]}
        keys = sorted(set(mb) & set(mh))
        exact_same = sum(1 for k in keys if mb[k]["preview"] == mh[k]["preview"])
        tok_diff = [mh[k]["treat_completion_tokens"] - mb[k]["treat_completion_tokens"] for k in keys]
        out["mrcr_agreement"][ckpt] = {
            "n_paired": len(keys),
            "exact_preview_match": exact_same,
            "exact_preview_match_pct": round(100.0 * exact_same / max(1, len(keys)), 2),
            "mean_tok_diff": round(float(np.mean(tok_diff)), 2),
            "median_tok_diff": round(float(np.median(tok_diff)), 2),
            "base_len_stop": sum(1 for k in keys if mb[k]["treat_len_stop"]),
            "h3_len_stop": sum(1 for k in keys if mh[k]["treat_len_stop"]),
            "base_any_loop": sum(1 for k in keys if mb[k]["treat_any_loop"]),
            "h3_any_loop": sum(1 for k in keys if mh[k]["treat_any_loop"]),
            "sample_diffs": [
                {
                    "win": k[0],
                    "row": k[1],
                    "base_tok": mb[k]["treat_completion_tokens"],
                    "h3_tok": mh[k]["treat_completion_tokens"],
                    "base_prev": mb[k]["preview"][:120],
                    "h3_prev": mh[k]["preview"][:120],
                }
                for k in keys
                if mb[k]["preview"] != mh[k]["preview"]
            ][:5],
        }

        rb = {r["source_row"]: r for r in ruler[f"{ckpt}_base"] if r["ok"]}
        rh = {r["source_row"]: r for r in ruler[f"{ckpt}_h3"] if r["ok"]}
        rkeys = sorted(set(rb) & set(rh))
        rexact = sum(1 for k in rkeys if rb[k]["preview"] == rh[k]["preview"])
        out["ruler_agreement"][ckpt] = {
            "n_paired_ok": len(rkeys),
            "exact_preview_match": rexact,
            "exact_preview_match_pct": round(100.0 * rexact / max(1, len(rkeys)), 2),
            "base_len_stop": sum(1 for k in rkeys if rb[k]["len_stop"]),
            "h3_len_stop": sum(1 for k in rkeys if rh[k]["len_stop"]),
            "base_runaway": sum(1 for k in rkeys if rb[k]["runaway_strict"]),
            "h3_runaway": sum(1 for k in rkeys if rh[k]["runaway_strict"]),
            "base_any_loop": sum(1 for k in rkeys if rb[k]["any_loop"]),
            "h3_any_loop": sum(1 for k in rkeys if rh[k]["any_loop"]),
            "base_mean_tok": round(float(np.mean([rb[k]["completion_tokens"] for k in rkeys])), 1),
            "h3_mean_tok": round(float(np.mean([rh[k]["completion_tokens"] for k in rkeys])), 1),
        }

        cb = {r["id"]: r for r in copy[f"{ckpt}_base"]}
        ch = {r["id"]: r for r in copy[f"{ckpt}_h3"]}
        ckeys = sorted(set(cb) & set(ch))
        wins = sum(1 for k in ckeys if (not cb[k]["passed"]) and ch[k]["passed"])
        losses = sum(1 for k in ckeys if cb[k]["passed"] and (not ch[k]["passed"]))
        pval = float(stats.binomtest(min(wins, losses), wins + losses, 0.5).pvalue) if (wins + losses) else 1.0
        c_wins = sum(1 for k in ckeys if cb[k]["mode"] == "copy_req" and (not cb[k]["passed"]) and ch[k]["passed"])
        c_losses = sum(1 for k in ckeys if cb[k]["mode"] == "copy_req" and cb[k]["passed"] and (not ch[k]["passed"]))
        out["copy_paired"][ckpt] = {
            "n_paired": len(ckeys),
            "base_pass": round(100.0 * np.mean([cb[k]["passed"] for k in ckeys]), 2),
            "h3_pass": round(100.0 * np.mean([ch[k]["passed"] for k in ckeys]), 2),
            "delta_pp": round(100.0 * (wins - losses) / max(1, len(ckeys)), 2),
            "wins": wins,
            "losses": losses,
            "mcnemar_p": round(pval, 5),
            "copy_req_wins": c_wins,
            "copy_req_losses": c_losses,
            "base_e198": sum(1 for k in ckeys if cb[k]["exact_198_hit"]),
            "h3_e198": sum(1 for k in ckeys if ch[k]["exact_198_hit"]),
            "base_any_loop": sum(1 for k in ckeys if cb[k]["any_loop_hit"]),
            "h3_any_loop": sum(1 for k in ckeys if ch[k]["any_loop_hit"]),
            "base_mean_tok": round(float(np.mean([cb[k]["completion_tokens"] for k in ckeys])), 1),
            "h3_mean_tok": round(float(np.mean([ch[k]["completion_tokens"] for k in ckeys])), 1),
        }

    # Also check one logical_samples row for why MRCR target was empty
    _load_gold_mrcr()

    payload = json.dumps(out, indent=2)
    fs, op = fs_factory.url_to_fs(f"{PROBE_PREFIX}/coord1800_paired_transfer_report.json")
    with fs.open(op, "wb") as f:
        f.write(payload.encode("utf-8"))
    print("COORD1800_PAIRED_BEGIN", flush=True)
    print(payload, flush=True)
    print("COORD1800_PAIRED_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
