# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""COORD-1745 Step 3: Upload verified Arm H3-orth export PRIVATELY to open-athena on Hugging Face Hub.

Runs in-region on cw-us-east-08a CPU with `--secret-behavior isolate --secret-ref secret/tasks/users/me/hf-write`.
Follows `.agents/skills/upload-hf-model/SKILL.md` and `experiments/grug/moe_hero_ep/ops/upload_hf.py`:
- Private repository under `open-athena` (`open-athena/mochi-sft2-step404731-armH3-orth`)
- Official OpenMDW 1.1 LICENSE (SHA-256 verified) + `license: openmdw-1.1` YAML metadata
- Exact required research-artifact warning & responsible-use paragraph (verified pre- and post-upload)
- Bounded-disk resumable shard commits (`max_files_per_commit=8`, `min_commit_interval=75s`, 429 backoff)
- Ships `h3_orth_runtime_hook.npz`, `mochi_loop_hook.py`, `h3_orth_export_manifest.json`, and
  `parity_report.json` alongside weights, plus complete `generation_config.json` & tokenizer files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import rigging.filesystem.factory as fs_factory
from huggingface_hub import CommitOperationAdd, HfApi, RepoFile, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import get_secret
from rigging.timing import ExponentialBackoff, RateLimiter

logger = logging.getLogger(__name__)

LICENSE_SHA256 = "2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df"
WARNING = (
    "Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. "
    "Use at your own risk in production settings."
)
RESPONSIBLE_USE = (
    "We release our tools to the public with the intent that they are used safely, ethically, and responsibly. "
    "They are meant to contribute to the public's understanding of science, and aid in its advancement. "
    "By using this Marin model, you agree to comply with all applicable law."
)

DEFAULT_EXPORT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/exports/mochi-sft2-step404731-armH3-orth/hf"
DEFAULT_PARITY_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/exports/mochi-sft2-step404731-armH3-orth/parity_report.json"
DEFAULT_REPO_ID = "open-athena/mochi-sft2-step404731-armH3-orth"
DEFAULT_LICENSE_PATH = "logbooks/203-mochi-loop-v2/configs/LICENSE.OpenMDW-1.1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rate_limit_delay(error: HfHubHTTPError) -> float:
    headers = error.response.headers
    delays = [0.0]
    retry_after = headers.get("Retry-After")
    if retry_after is not None:
        try:
            delays.append(float(retry_after))
        except ValueError:
            delays.append((parsedate_to_datetime(retry_after) - datetime.now(UTC)).total_seconds())
    rate_limit = headers.get("RateLimit", "")
    reset = re.search(r"(?:^|;)\s*t=(\d+(?:\.\d+)?)", rate_limit)
    if reset is not None:
        delays.append(float(reset[1]))
    text = f"{error} {error.response.text}".lower()
    if "commit" in text and ("per hour" in text or "per-hour" in text or "hourly" in text):
        delays.append(3600.0)
    return max(delays)


def _commit_with_retry(
    api: HfApi,
    repo_id: str,
    operations: list[CommitOperationAdd],
    message: str,
    limiter: RateLimiter,
    min_interval: float,
    max_retries: int = 6,
) -> Any:
    backoff = ExponentialBackoff(initial=min_interval, maximum=3600.0, factor=2, jitter=0)
    for attempt in range(max_retries + 1):
        delay = limiter.time_until_next(time.monotonic())
        if delay > 0:
            time.sleep(delay)
        try:
            info = api.model_info(repo_id)
            if not info.private:
                raise ValueError(f"Refusing to commit to non-private repo {repo_id}")
            res = api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=operations,
                commit_message=message,
            )
            limiter.mark_run(time.monotonic())
            return res
        except HfHubHTTPError as err:
            if err.response.status_code != 429 or attempt == max_retries:
                raise
            limiter.mark_run(time.monotonic())
            wait_s = max(_rate_limit_delay(err), backoff.next_interval())
            print(f"[upload] 429 rate-limited (attempt {attempt + 1}); sleeping {wait_s:.1f}s", flush=True)
            time.sleep(wait_s)
    raise AssertionError("unreachable")


def build_model_card(manifest: dict[str, Any], parity: dict[str, Any] | None) -> str:
    lp_block = ""
    if parity is not None:
        ov = parity["logprob_parity"]["overall"]
        by_r = parity["logprob_parity"]["by_regime"]
        c3 = parity["item3_copy_parity"]
        lp_block = f"""
## Live vLLM Parity Verification (Baked Weights + Runtime Hook vs. Unmodified SFT2 + Original H3-orth Hook)

Verified in live BF16 `TP1/DP16/EP16` `FULL_AND_PIECEWISE` CUDA-graph vLLM on `cw-us-east-08a` (`parity_report.json`):

- **Prompt logprob parity (`{ov['n']}` tokens across 18 fixed prompts — clean, copy, and active loop-onset):**
  - Overall: `mean |Δlogprob| = {ov['mean_abs_dlogprob']:.6f}`, `p95 = {ov['p95_abs_dlogprob']:.6f}`, `max = {ov['max_abs_dlogprob']:.6f}`
  - Clean regime (`{by_r['clean']['n']}` tok): `mean = {by_r['clean']['mean_abs_dlogprob']:.6f}`, `max = {by_r['clean']['max_abs_dlogprob']:.6f}`
  - Copy regime (`{by_r['copy']['n']}` tok): `mean = {by_r['copy']['mean_abs_dlogprob']:.6f}`, `max = {by_r['copy']['max_abs_dlogprob']:.6f}`
  - Active loop-onset regime (`{by_r['loop_onset']['n']}` tok, F2 + L45/L46 SAE active): `mean = {by_r['loop_onset']['mean_abs_dlogprob']:.6f}`, `max = {by_r['loop_onset']['max_abs_dlogprob']:.6f}`
  - Greedy 48-token continuation token match: `{parity['logprob_parity']['greedy_token_match']}` (`{parity['logprob_parity']['greedy_token_match_rate'] * 100:.2f}%`)
- **Item-3 legitimate-copy small-sample parity (`{c3['n_items']}` prompts, all 5 families × 3 distances):**
  - Reference (`strat_v1` H3-orth): `{c3['ref_pass']}` (`{c3['ref_strict_loops']}` loops)
  - Exported (baked + runtime hook): `{c3['cand_pass']}` (`{c3['cand_strict_loops']}` loops)
  - Paired agreement: `{c3['paired_agreement']}`
"""

    hook_info = manifest["companion_runtime_hook"]
    return f"""---
license: openmdw-1.1
library_name: transformers
tags:
  - marin
  - mochi
  - grugmoe
  - loop-mitigation
  - research-artifact
---

# Mochi SFT2 (`step-404731`) — Arm H3-orth Export

{WARNING}

{RESPONSIBLE_USE}

## Overview

Exportable BF16 Hugging Face checkpoint + companion nonlinear runtime hook for **Arm H3-orth** from `marin-community/marin-logbooks#203`, prepared as the policy initialization for Mochi SFT2 RL (`sft2-rl r14`).

- **Base checkpoint:** `{manifest['src_ckpt_s3']}` (Mochi SFT2 `step-404731`, 535B-A23B GrugMoE with ShortConv, BF16 schema-3)
- **Export S3 path:** `{manifest['dst_export_s3']}`
- **Originating hook:** `{manifest['src_hook_s3']}` (`sha256: {manifest['src_hook_sha256']}`)

## What Is Baked vs. What Is Runtime

### 1. Baked Directly Into the BF16 Weights (`model.layers.{{35,46}}.self_attn.o_proj.weight`)
All static linear per-head scalings (**Arm C** brake boosts) are folded directly into the input columns `[h*128 : (h+1)*128]` of `self_attn.o_proj.weight` (exact linear fold; untouched tensors preserved byte-for-byte):
- `model.layers.35.self_attn.o_proj.weight` head `1` (`L35H01`): `× 2.0`
- `model.layers.46.self_attn.o_proj.weight` head `0` (`L46H00`): `× 2.0`
- `model.layers.46.self_attn.o_proj.weight` head `1` (`L46H01`): `× 1.5`

Loading the weights **without** the companion runtime hook yields exact **Arm C** (`400/400 = 100.00%` on the Item-3 legitimate-copy suite).

### 2. Companion Nonlinear Runtime Hook (`h3_orth_runtime_hook.npz`, SHA-256 `{hook_info['sha256']}`)
The probe-gated head cuts and sparse SAE residual clamps are nonlinear, input-dependent functions and **cannot** be folded into static linear weights without breaking legitimate-copy fidelity. They are shipped as a versioned `.npz` artifact (`h3_orth_runtime_hook.npz`, `{hook_info['bytes']}` bytes) alongside the exact loader (`mochi_loop_hook.py`, repo path `{hook_info['loader_repo_path']}`):

1. **`F2 v2 @p995` probe-gated copier cuts (`f2_layers = [35, 39, 43, 46]`, `static_layers = []`):**
   - On incoming residual `h_in` entering layer `L`, computes `p_L = sigmoid((h_in @ w_L^T + b_L) * 2.0)` in float32.
   - Applies per-head scale `eff_scale = 1.0 + p_L * delta_scale_L` to `attn_output` right after `apply_xsa` and right before `o_proj`.
   - At `L35` and `L46`, `delta_scale_L` is rescaled by `1 / s_static` (so `L46H00` has `delta = +0.25`, reproducing `2.0 + 0.5*p` identically after the baked `×2.0` in `W_O`).
2. **Latched `L45 d=32k` + `L46 unit_rms d=16k` rank-9 exit-subspace orthogonalized JumpReLU SAE clamp (`f1_layers = [45, 46]`, `f1_latch_layer = 45`, `f1_latch_on_input = False`):**
   - Computes shared latch gate `gp_latch = sigmoid((h_out_45.float() @ f1_latch_w^T + f1_latch_b) * 2.0)` on layer 45's **post-MLP output residual** `h_out_45`.
   - At `L45` (16 features, `alpha = 8.0`, `unit_rms = False`): subtracts `((JumpReLU(x - b_dec; W_enc, b_enc, thresh) * gp_latch) * alpha) @ W_dec^T` from `h_out_45` before passing to `L46`.
   - At `L46` (12 features, `alpha = 8.0`, `unit_rms = True`, reusing `gp_latch`): normalizes `h_out_46` by per-token RMS, applies JumpReLU clamp, rescales delta by RMS, and subtracts from `h_out_46` before final RMSNorm / `lm_head`.
   - Both `W_dec` matrices are orthogonalized against the 9 exit tokens (`<|end_think|>`, `<|eot_id|>`, `Answer`, `Final`, etc.), preserving `99.3%` norm while eliminating premature `<|eot_id|>` empty finals.

## How to Load the Runtime Hook

### In Marin vLLM Serving
1. Set `MOCHI_LOOP_HOOK_FILE=/path/to/h3_orth_runtime_hook.npz` in the vLLM worker environment.
2. Call `mochi_loop_hook.install_from_env()` before importing `vllm.model_executor.models.grugmoe` (handled automatically by `lib/marin/src/marin/inference/vllm_wheel_entrypoint.py` when staged by `vllm_server.py`).
3. Fully branchless and static-shape: compatible with `FULL_AND_PIECEWISE` CUDA graphs (`0.00 GiB` extra graph memory overhead).

### In SkyRL Megatron / RL Training
- Every hook op is strictly token-wise (100% CP-invariant) and differentiable as a frozen fixed op (`requires_grad=False`, subgradient `1_{{z_pre > thresh}}` on JumpReLU).
- Under Tensor Parallelism (`TP > 1`), residual-stream ops run directly on full `d_model = 6144` (zero communication with or without SP), and `f2_L{{L}}_delta_scale` slices along local attention heads `[tp_rank * local_heads : (tp_rank + 1) * local_heads]`.
{lp_block}
## License

Licensed under **OpenMDW 1.1** (`LICENSE`).
"""


def validate_model_card(card_bytes: bytes, license_bytes: bytes) -> None:
    text = card_bytes.decode("utf-8")
    if "license: openmdw-1.1" not in text:
        raise ValueError("Missing license: openmdw-1.1 metadata")
    if text.count(WARNING) != 1:
        raise ValueError(f"Expected exactly 1 WARNING paragraph, found {text.count(WARNING)}")
    if text.count(RESPONSIBLE_USE) != 1:
        raise ValueError(f"Expected exactly 1 RESPONSIBLE_USE paragraph, found {text.count(RESPONSIBLE_USE)}")
    if hashlib.sha256(license_bytes).hexdigest() != LICENSE_SHA256:
        raise ValueError("LICENSE file does not match official OpenMDW 1.1 SHA-256")


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload verified Arm H3-orth export privately to open-athena HF.")
    parser.add_argument("--export-s3", default=DEFAULT_EXPORT_S3)
    parser.add_argument("--parity-s3", default=DEFAULT_PARITY_S3)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--license-file", default=DEFAULT_LICENSE_PATH)
    parser.add_argument("--max-files-per-commit", type=int, default=8)
    parser.add_argument("--min-commit-interval", type=float, default=75.0)
    args = parser.parse_args()

    configure_coreweave_s3()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    token = get_secret("HF_RESTRICTED_WRITE_TOKEN") or get_secret("HF_TOKEN")
    if not token:
        raise RuntimeError("Neither HF_RESTRICTED_WRITE_TOKEN nor HF_TOKEN found in OpenBao secrets")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.model_info(args.repo_id)
    if not info.private:
        raise RuntimeError(f"Target repo {args.repo_id} is NOT private; aborting!")
    print(f"[upload] Verified private HF repo: {args.repo_id}", flush=True)

    fs, prefix = fs_factory.url_to_fs(args.export_s3.rstrip("/"))
    with fs.open(f"{prefix}/h3_orth_export_manifest.json", "rb") as f:
        manifest = json.loads(f.read().decode("utf-8"))

    parity: dict[str, Any] | None = None
    p_fs, p_path = fs_factory.url_to_fs(args.parity_s3)
    if p_fs.exists(p_path):
        with p_fs.open(p_path, "rb") as f:
            parity = json.loads(f.read().decode("utf-8"))
        print("[upload] Loaded parity_report.json from S3", flush=True)
    else:
        raise FileNotFoundError(f"Refusing to upload before Step 2 parity_report.json exists at {args.parity_s3}")

    license_bytes = Path(args.license_file).read_bytes()
    card_bytes = build_model_card(manifest, parity).encode("utf-8")
    validate_model_card(card_bytes, license_bytes)
    print("[upload] Validated local README.md and OpenMDW 1.1 LICENSE", flush=True)

    # Also write README.md and LICENSE into S3 export root for self-contained S3 parity
    with fs.open(f"{prefix}/README.md", "wb") as f:
        f.write(card_bytes)
    with fs.open(f"{prefix}/LICENSE", "wb") as f:
        f.write(license_bytes)
    with fs.open(f"{prefix}/parity_report.json", "wb") as f:
        f.write((json.dumps(parity, indent=2) + "\n").encode("utf-8"))

    # Enumerate clean files in S3 export root (exclude dot-files)
    all_entries = fs.find(prefix)
    rel_files = sorted(
        p[len(prefix) + 1 :]
        for p in all_entries
        if p.startswith(prefix + "/") and not p.endswith("/") and not Path(p).name.startswith(".")
    )
    shard_files = [r for r in rel_files if r.endswith(".safetensors")]
    meta_files = [r for r in rel_files if not r.endswith(".safetensors")]
    print(f"[upload] Found {len(shard_files)} safetensors shards and {len(meta_files)} metadata/hook files", flush=True)

    limiter = RateLimiter(interval_seconds=args.min_commit_interval)

    # Discover already-uploaded files for clean resumability
    existing = {
        item.path: item
        for item in api.list_repo_tree(args.repo_id, repo_type="model", recursive=True)
        if isinstance(item, RepoFile)
    }

    with TemporaryDirectory(prefix="h3orth-hf-") as tmpdir:
        scratch = Path(tmpdir)

        # 1. Commit LICENSE + README.md first (metadata pin)
        if "LICENSE" not in existing or "README.md" not in existing:
            c0 = _commit_with_retry(
                api,
                args.repo_id,
                [
                    CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=license_bytes),
                    CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_bytes),
                ],
                "Initialize private Arm H3-orth repo with OpenMDW 1.1 LICENSE and model card",
                limiter,
                args.min_commit_interval,
            )
            print(f"[upload] Initialized LICENSE + README.md @ {c0.oid}", flush=True)

        # 2. Upload safetensors shards in bounded batches of max_files_per_commit
        pending_paths: list[tuple[str, Path, str]] = []
        skipped = 0
        uploaded = 0
        for idx, rel in enumerate(shard_files, start=1):
            src_size = fs.size(f"{prefix}/{rel}")
            if rel in existing and existing[rel].size == src_size:
                skipped += 1
                continue
            local = scratch / Path(rel).name
            fs.get_file(f"{prefix}/{rel}", str(local))
            sha = _sha256_file(local)
            pending_paths.append((rel, local, sha))
            if len(pending_paths) >= args.max_files_per_commit:
                ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(p)) for r, p, _ in pending_paths]
                c = _commit_with_retry(
                    api,
                    args.repo_id,
                    ops,
                    f"Add Arm H3-orth BF16 shard batch ({uploaded + 1}-{uploaded + len(pending_paths)}/{len(shard_files)})",
                    limiter,
                    args.min_commit_interval,
                )
                uploaded += len(pending_paths)
                print(
                    f"[upload] Committed {len(pending_paths)} shards ({uploaded + skipped}/{len(shard_files)} total) @ {c.oid}",
                    flush=True,
                )
                for _, p, _ in pending_paths:
                    p.unlink(missing_ok=True)
                pending_paths = []

        if pending_paths:
            ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(p)) for r, p, _ in pending_paths]
            c = _commit_with_retry(
                api,
                args.repo_id,
                ops,
                f"Add final Arm H3-orth BF16 shard batch ({uploaded + 1}-{uploaded + len(pending_paths)}/{len(shard_files)})",
                limiter,
                args.min_commit_interval,
            )
            uploaded += len(pending_paths)
            print(f"[upload] Committed final {len(pending_paths)} shards @ {c.oid}", flush=True)
            for _, p, _ in pending_paths:
                p.unlink(missing_ok=True)

        # 3. Upload all metadata, tokenizer, generation_config, runtime hook .npz, loader, manifest, parity report, README, LICENSE
        meta_dir = scratch / "meta"
        meta_dir.mkdir()
        ops = []
        for rel in meta_files:
            if rel in ("README.md", "LICENSE"):
                continue
            local = meta_dir / rel
            local.parent.mkdir(parents=True, exist_ok=True)
            fs.get_file(f"{prefix}/{rel}", str(local))
            ops.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(local)))
        ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_bytes))
        ops.append(CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=license_bytes))

        final_commit = _commit_with_retry(
            api,
            args.repo_id,
            ops,
            "Finalize Arm H3-orth export: configs, tokenizer, runtime hook .npz, loader, parity report, model card",
            limiter,
            args.min_commit_interval,
        )
        rev = final_commit.oid
        print(f"[upload] Finalized commit @ {rev}", flush=True)

    # 4. Post-upload verification (per upload-hf-model SKILL.md)
    pub_card = Path(hf_hub_download(args.repo_id, "README.md", revision=rev, token=token)).read_bytes()
    pub_lic = Path(hf_hub_download(args.repo_id, "LICENSE", revision=rev, token=token)).read_bytes()
    validate_model_card(pub_card, pub_lic)
    pub_gen = json.loads(Path(hf_hub_download(args.repo_id, "generation_config.json", revision=rev, token=token)).read_text())
    assert pub_gen.get("do_sample") is True and pub_gen.get("temperature") == 0.6 and pub_gen.get("top_p") == 0.95
    pub_hook = Path(hf_hub_download(args.repo_id, "h3_orth_runtime_hook.npz", revision=rev, token=token))
    assert _sha256_file(pub_hook) == manifest["companion_runtime_hook"]["sha256"]
    final_files = {
        item.path
        for item in api.list_repo_tree(args.repo_id, revision=rev, repo_type="model", recursive=True)
        if isinstance(item, RepoFile)
    }
    missing = [r for r in shard_files if r not in final_files]
    assert not missing, f"Missing shards on Hub: {missing[:5]}"

    receipt = {
        "repo_id": args.repo_id,
        "private": True,
        "revision": rev,
        "export_s3": args.export_s3,
        "n_shards": len(shard_files),
        "runtime_hook_file": "h3_orth_runtime_hook.npz",
        "runtime_hook_sha256": manifest["companion_runtime_hook"]["sha256"],
        "license_sha256": LICENSE_SHA256,
        "verified": ["private", "README.md", "LICENSE", "generation_config.json", "h3_orth_runtime_hook.npz", "all_shards"],
    }
    receipt_json = json.dumps(receipt, indent=2) + "\n"
    with fs.open(f"{prefix}/hf_upload_receipt.json", "wb") as f:
        f.write(receipt_json.encode("utf-8"))
    print("H3ORTH_HF_UPLOAD_RECEIPT_BEGIN")
    print(receipt_json)
    print("H3ORTH_HF_UPLOAD_RECEIPT_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
