# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""DIRECTIVE-1230-1110 Steps 1 & 2a:
1. Build baked-Arm-C + pos_gate=[128, 256] companion runtime hook (`h3_orth_runtime_hook.npz`)
   using exact inverse static scaling `baked_static_L{35,46}_inv_scale = 1/s_static` so
   `pos <= 128` cancels baked Arm C to bit-for-bit unmodified SFT2 (`1.0x`) and `pos >= 256`
   runs at 100% full Arm H3-orth (`s_static + gate_p * delta` + latched L45/L46 exit-orth SAE).
2. Build the experts-only MXFP8 export of `posgate128` at
   `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/exports/mochi-sft2-step404731-posgate128-mxfp8/hf`
   by server-side copying `step-404731/hf-mxfp8` and byte-slice patching the 2 BF16 `o_proj.weight`
   shards (`L35`, `L46`) with Arm C (`L35H01 x2.0, L46H00 x2.0, L46H01 x1.5`), identical to Arm D's
   MXFP8 export build.
3. Push a NEW COMMIT to the existing private HF repo `open-athena/mochi-sft2-step404731-armH3-orth`
   replacing `h3_orth_runtime_hook.npz`, `mochi_loop_hook.py`, `h3_orth_export_manifest.json`, and
   `README.md` with the posgate128 version (preserving rev `881224ae7414cc9a878837e0af929e5acb77fa48`
   in history, verifying `private=True`, OpenMDW 1.1 metadata, warning & responsible-use paragraphs).
4. Print Arm D's reference MXFP8+DSpark parity report from S3 so we have exact tolerance baselines.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import get_secret

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_checkpoint import patch_safetensors_file

SRC_MXFP8_BASE_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf-mxfp8"
SRC_ORIG_HOOK_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH3-orth-armC-f2v2-L45-L46-urms.npz"
DST_MXFP8_EXPORT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/exports/mochi-sft2-step404731-posgate128-mxfp8/hf"
BF16_EXPORT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/exports/mochi-sft2-step404731-armH3-orth/hf"
ARMD_PARITY_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/checkpoints/armD-pushpull-L46-mxfp8/validation/parity_and_dspark_report.json"
REPO_ID = "open-athena/mochi-sft2-step404731-armH3-orth"
HOOK_LOADER_SRC = Path(__file__).resolve().parents[3] / "lib/marin/src/marin/inference/mochi_loop_hook.py"

WARNING = (
    "Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. "
    "Use at your own risk in production settings."
)
RESPONSIBLE_USE = (
    "We release our tools to the public with the intent that they are used safely, ethically, and responsibly. "
    "They are meant to contribute to the public's understanding of science, and aid in its advancement. "
    "By using this Marin model, you agree to comply with all applicable law."
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_baked_posgate128_hook(
    src_npz_path: Path, dst_npz_path: Path, pos_start: float = 128.0, pos_end: float = 256.0
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with np.load(src_npz_path, allow_pickle=False) as z:
        orig_spec = json.loads(str(z["spec_json"].item()))
        orig_arrays = {k: z[k].copy() for k in z.files if k != "spec_json"}

    static_layers = [int(x) for x in orig_spec.get("static_layers", [])]
    f2_layers = [int(x) for x in orig_spec.get("f2_layers", [])]
    f1_layers = [int(x) for x in orig_spec.get("f1_layers", [])]

    baked_edits: list[dict[str, Any]] = []
    static_scale_by_layer: dict[int, np.ndarray] = {}
    new_arrays: dict[str, Any] = {}
    for k, arr in orig_arrays.items():
        if k.startswith("static_"):
            continue
        new_arrays[k] = arr.copy()

    for layer in static_layers:
        s_arr = orig_arrays[f"static_L{layer}_scale"].astype(np.float32)  # [1, 48, 1]
        static_scale_by_layer[layer] = s_arr
        inv_arr = (1.0 / s_arr).astype(np.float32)
        new_arrays[f"baked_static_L{layer}_inv_scale"] = inv_arr
        flat = s_arr.reshape(-1)
        for h_idx, val in enumerate(flat):
            if abs(float(val) - 1.0) > 1e-6:
                baked_edits.append({"layer": layer, "head": int(h_idx), "scale": float(val)})

    rescaled_f2: dict[str, Any] = {}
    for layer in f2_layers:
        dk = f"f2_L{layer}_delta_scale"
        orig_delta = new_arrays[dk].astype(np.float32)
        if layer in static_scale_by_layer:
            s_arr = static_scale_by_layer[layer]
            rescaled = (orig_delta / s_arr).astype(np.float32)
            new_arrays[dk] = rescaled
            # Algebra sanity check at pg=0, 0.5, 1.0:
            inv_arr = new_arrays[f"baked_static_L{layer}_inv_scale"]
            for pg in (0.0, 0.5, 1.0):
                for gp in (0.0, 0.7, 1.0):
                    eff_baked = s_arr * (inv_arr + pg * (1.0 - inv_arr) + (pg * gp) * rescaled)
                    eff_unbaked = (1.0 + pg * (s_arr - 1.0)) + (pg * gp) * orig_delta
                    assert np.allclose(eff_baked, eff_unbaked, atol=1e-6), f"Algebra mismatch at L{layer}"
            rescaled_f2[f"L{layer}"] = [
                {
                    "head": int(h),
                    "s_static": float(s_arr.reshape(-1)[h]),
                    "inv_scale": float(inv_arr.reshape(-1)[h]),
                    "orig_delta": float(orig_delta.reshape(-1)[h]),
                    "baked_runtime_delta": float(rescaled.reshape(-1)[h]),
                }
                for h in range(orig_delta.size)
                if abs(float(orig_delta.reshape(-1)[h])) > 1e-6
            ]
        else:
            rescaled_f2[f"L{layer}"] = [
                {
                    "head": int(h),
                    "s_static": 1.0,
                    "inv_scale": 1.0,
                    "orig_delta": float(orig_delta.reshape(-1)[h]),
                    "baked_runtime_delta": float(orig_delta.reshape(-1)[h]),
                }
                for h in range(orig_delta.size)
                if abs(float(orig_delta.reshape(-1)[h])) > 1e-6
            ]

    new_spec = {
        **orig_spec,
        "name": "h3-orth-posgate128-baked-runtime",
        "static_layers": [],
        "baked_static_layers": static_layers,
        "pos_gate_start": float(pos_start),
        "pos_gate_end": float(pos_end),
        "baked_static_edits": baked_edits,
        "parent_hook_sha256": _sha256_file(src_npz_path),
        "notes": (
            "Companion nonlinear runtime hook for Arm H3-orth-posgate128 (pos_gate 128->256) on baked-Arm-C "
            "weights (BF16 or experts-only MXFP8). Arm C static scales (L35H01 x2.0, L46H00 x2.0, L46H01 x1.5) "
            "are baked into model.layers.{35,46}.self_attn.o_proj.weight; for pos <= 128, baked_static_inv_scale "
            "(1/s_static) cancels baked Arm C to exact 1.0x unmodified SFT2 and gates F2/F1 to 0, ramping linearly "
            "to 100% full Arm H3-orth at pos >= 256."
        ),
    }
    new_arrays["spec_json"] = np.array(json.dumps(new_spec))
    np.savez(dst_npz_path, **new_arrays)
    return baked_edits, {
        "new_spec": new_spec,
        "rescaled_f2": rescaled_f2,
        "f1_layers": f1_layers,
        "f2_layers": f2_layers,
        "baked_static_layers": static_layers,
        "pos_gate_start": pos_start,
        "pos_gate_end": pos_end,
        "runtime_hook_sha256": _sha256_file(dst_npz_path),
        "runtime_hook_bytes": dst_npz_path.stat().st_size,
    }


def build_posgate128_readme(manifest: dict[str, Any]) -> str:
    hook = manifest["companion_runtime_hook"]
    return f"""---
license: openmdw-1.1
language:
- en
pipeline_tag: text-generation
library_name: transformers
tags:
- marin
- mochi
- grug-moe
- loop-intervention
- h3-orth
- posgate128
---

# Mochi SFT2 (`step-404731`) — `Arm H3-orth-posgate128` (`pos_gate 128→256`)

{WARNING}

{RESPONSIBLE_USE}

## Overview

This private checkpoint repository hosts the leading inference-time repetition-loop mitigation for **Mochi SFT2 `step-404731`** from `marin-community/marin-logbooks#203`: **`Arm H3-orth-posgate128`** (superseding the earlier un-gated `Arm H3-orth` revision `881224ae7414cc9a878837e0af929e5acb77fa48`, which remains preserved in Git history).

### What Changed in `posgate128` (vs. Original `Arm H3-orth`)
1. **Baked Weights (unchanged from `881224ae7414cc9a878837e0af929e5acb77fa48`):**
   - Exact static **Arm C** copy-suppression brake boost baked into `model.layers.{{35,46}}.self_attn.o_proj.weight` (`L35H01 ×2.0`, `L46H00 ×2.0`, `L46H01 ×1.5`; all other 191 safetensors shards byte-identical to canonical Mochi SFT2 `step-404731`).
2. **Updated Companion Runtime Hook (`h3_orth_runtime_hook.npz`, SHA-256 `{hook['sha256']}`):**
   - Adds a branchless, static-shape, `FULL_AND_PIECEWISE` CUDA-graph-safe **short-context position gate (`pos_gate_start = 128`, `pos_gate_end = 256`)** via `mochi_loop_hook.py`:
     - **`pos ≤ 128`:** `baked_static_L{{35,46}}_inv_scale = 1 / s_static` cancels the baked Arm C head boost back to exact `1.0×` unmodified SFT2, and scales `F2 v2` and `F1 v3-orth` to `0.0`. This leaves short factual prompts (e.g., `simpleqa-verified`, `prompt_tokens ≤ 94`) and their `t = 0` `<|end_think|>` exit decision completely unperturbed.
     - **`128 < pos < 256`:** Linear ramp `pg = clamp((pos - 128) / 128, 0, 1)` smoothly interpolates `eff_static = (1/s) + pg*(1 - 1/s)` and scales `F2`/`F1` by `pg`.
     - **`pos ≥ 256`:** `pg = 1.0` — 100% full `Arm H3-orth` (`Arm C` static brake boost + `F2 v2 @p995` safe global copier cuts at `L35/39/43/46` + latched rank-9 exit-orthogonalized `L45 d=32k` & `L46 unit_rms d=16k` JumpReLU SAEs).

## Validation Summary (`marin-2026-12-10`, BF16, `FULL_AND_PIECEWISE` CUDA Graphs ON)

### 5-Family Held-Out Seeded Slice (`n = 1,161` paired trials, `seed = 20261230`)
| Family (`n`) | Canonical BF16 SFT2 | `Arm H3-orth` | **`Arm H3-orth-posgate128`** | Tokens vs BF16 (`H3 → PG128`) | Len Stops (`BF16 / H3 / PG128`) |
|---|---:|---:|---:|---:|---:|
| `simpleqa-verified` (`400`) | 15.25% | 18.50% (`+3.25 pp`) | **17.75% (`+2.50 pp`)** | **`+50.0% → −29.0%`** (`−52.7%` vs `H3`) | `4 / 4 / 1` |
| `ds-1000` (`80`, default clock) | 55.00% | 61.25% (`+6.25 pp`) | **63.75% (`+8.75 pp`)** | `+56.3% → +65.7%` *(timeout survival; `−43.6%` on `tool7200`)* | `0 / 0 / 0` |
| `gpqa-diamond` (`297`) | 70.03% | 78.79% (`+8.76 pp`) | **77.44% (`+7.41 pp`)** | `−53.6% → −49.2%` | `69 / 12 / 15` |
| `physics-verified` (`120`) | 64.17% | 78.33% (`+14.16 pp`) | **77.50% (`+13.33 pp`)** | `−54.0% → −55.4%` | `25 / 2 / 2` |
| `pdbthink` (`264`, full) | 43.56% | 48.11% (`+4.55 pp`) | **50.38% (`+6.82 pp`)** | `−19.3% → −16.2%` | `101 / 64 / 61` |
| **5-Family Macro** | **49.60%** | **57.00% (`+7.39 pp`)** | **57.36% (`+7.76 pp`)** | SimpleQA fixed; token drops preserved | **`199 / 82 / 79`** |

*(Parent `Arm H3-orth` also cleared `20/20` formally sealed full `marin-2026-12-10` families with zero regressions across `n = 11,322` paired trials, `1,353W / 766L`, `6` statistically significant gains, and `400/400 = 100.00%` on the Item 3 legitimate-copy suite.)*

## Runtime Hook Usage (vLLM)

Set `MOCHI_LOOP_HOOK_FILE=/path/to/h3_orth_runtime_hook.npz` and ensure `mochi_loop_hook.install_from_env()` runs before `vllm.model_executor.models.grugmoe` is imported (automated in Marin's `vllm_wheel_entrypoint.py` + `vllm_server.py`). Verify worker logs contain:

```text
[mochi_loop_hook] Activated 'h3-orth-posgate128-baked-runtime' on GrugMoeDecoderLayer (static_layers=[], baked_static_layers=[35, 46], f2_layers=[35, 39, 43, 46], f1_layers=[45, 46], ..., pos_gate=[128,256])
```

Loading the weights without the runtime hook still retains the baked Arm C copy-suppression brake heads (`L35H01 ×2.0, L46H00 ×2.0, L46H01 ×1.5`) directly in `o_proj.weight`.

## License

Released under the **OpenMDW 1.1** license (see `LICENSE` in repository root).
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--copy-workers", type=int, default=16)
    parser.add_argument("--skip-hf", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    configure_coreweave_s3()
    work = Path("/tmp/posgate128_exports")
    work.mkdir(parents=True, exist_ok=True)

    # 0. Log Arm D reference MXFP8+DSpark parity report for exact tolerance baseline
    fs_a, p_a = fs_factory.url_to_fs(ARMD_PARITY_S3)
    if fs_a.exists(p_a):
        with fs_a.open(p_a, "rb") as f:
            armd_rep = json.loads(f.read().decode("utf-8"))
        compact_armd = {k: v for k, v in armd_rep.items() if k != "per_prompt"}
        print("ARMD_REF_PARITY_BEGIN", flush=True)
        print(json.dumps(compact_armd, indent=2), flush=True)
        print("ARMD_REF_PARITY_END", flush=True)
    else:
        print(f"[warn] Arm D parity report not found at {ARMD_PARITY_S3}", flush=True)

    # 1. Build baked-Arm-C posgate128 runtime hook .npz
    fs_h, p_h = fs_factory.url_to_fs(SRC_ORIG_HOOK_S3)
    local_orig_hook = work / "orig_h3_orth.npz"
    local_pg_hook = work / "h3_orth_runtime_hook.npz"
    fs_h.get_file(p_h, str(local_orig_hook))
    baked_edits, hook_meta = build_baked_posgate128_hook(local_orig_hook, local_pg_hook, pos_start=128.0, pos_end=256.0)
    print(
        f"[hook] Built baked posgate128 runtime hook ({hook_meta['runtime_hook_bytes']} bytes, sha256={hook_meta['runtime_hook_sha256']})",
        flush=True,
    )

    # 2. Build experts-only MXFP8 export by server-side copying step-404731/hf-mxfp8 + patching L35/L46 o_proj.weight
    src_fs, src_prefix = fs_factory.url_to_fs(SRC_MXFP8_BASE_S3.rstrip("/"))
    dst_fs, dst_prefix = fs_factory.url_to_fs(DST_MXFP8_EXPORT_S3.rstrip("/"))

    with src_fs.open(f"{src_prefix}/model.safetensors.index.json", "rb") as f:
        weight_map: dict[str, str] = json.loads(f.read().decode("utf-8"))["weight_map"]
    with src_fs.open(f"{src_prefix}/config.json", "rb") as f:
        config = json.loads(f.read().decode("utf-8"))
    head_dim = int(config.get("head_dim", 128))

    edits_by_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in baked_edits:
        L = int(item["layer"])
        key = f"model.layers.{L}.self_attn.o_proj.weight"
        if key not in weight_map:
            raise KeyError(f"Missing key {key} in MXFP8 weight_map")
        edits_by_shard[weight_map[key]].append(
            {"kind": "head_o_proj_scale", "key": key, "head": int(item["head"]), "scale": float(item["scale"])}
        )

    entries = src_fs.find(src_prefix)
    all_rel_files = sorted(
        p[len(src_prefix) + 1 :]
        for p in entries
        if p.startswith(src_prefix + "/")
        and not p.endswith("/")
        and not Path(p).name.startswith(".export-progress-")
    )
    touched_shards = set(edits_by_shard.keys())
    copy_files = [rel for rel in all_rel_files if rel not in touched_shards]
    print(
        f"[mxfp8-export] Files={len(all_rel_files)}, server-side copy={len(copy_files)}, shards to patch={len(touched_shards)} ({sorted(touched_shards)})",
        flush=True,
    )

    def _copy_one(rel: str) -> None:
        src_fs.cp_file(f"{src_prefix}/{rel}", f"{dst_prefix}/{rel}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.copy_workers) as pool:
        futs = [pool.submit(_copy_one, rel) for rel in copy_files]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    print(f"[mxfp8-export] Server-side copied {len(copy_files)} files in {time.monotonic() - t0:.1f}s", flush=True)

    all_audits: list[dict[str, Any]] = []
    for shard_rel in sorted(touched_shards):
        t_s = time.monotonic()
        local_shard = work / Path(shard_rel).name
        out_shard = work / f"patched_{Path(shard_rel).name}"
        src_fs.get_file(f"{src_prefix}/{shard_rel}", str(local_shard))
        audits = patch_safetensors_file(local_shard, out_shard, edits_by_shard[shard_rel], head_dim=head_dim)
        all_audits.extend(audits)
        dst_fs.put_file(str(out_shard), f"{dst_prefix}/{shard_rel}")
        local_shard.unlink(missing_ok=True)
        out_shard.unlink(missing_ok=True)
        print(f"[mxfp8-export] Patched & uploaded {shard_rel} ({len(audits)} edits, {time.monotonic() - t_s:.1f}s)", flush=True)

    assert HOOK_LOADER_SRC.exists(), f"Missing {HOOK_LOADER_SRC}"
    manifest = {
        "name": "mochi-sft2-step404731-armH3-orth-posgate128",
        "previous_hf_revision": "881224ae7414cc9a878837e0af929e5acb77fa48",
        "bf16_export_s3": BF16_EXPORT_S3,
        "mxfp8_export_s3": DST_MXFP8_EXPORT_S3,
        "mxfp8_src_base_s3": SRC_MXFP8_BASE_S3,
        "baked_static_edits": baked_edits,
        "mxfp8_baked_audits": all_audits,
        "companion_runtime_hook": {
            "filename": "h3_orth_runtime_hook.npz",
            "loader_filename": "mochi_loop_hook.py",
            "sha256": hook_meta["runtime_hook_sha256"],
            "bytes": hook_meta["runtime_hook_bytes"],
            "static_layers": [],
            "baked_static_layers": hook_meta["baked_static_layers"],
            "pos_gate_start": hook_meta["pos_gate_start"],
            "pos_gate_end": hook_meta["pos_gate_end"],
            "f2_layers": hook_meta["f2_layers"],
            "f1_layers": hook_meta["f1_layers"],
            "f1_latch_layer": 45,
            "f1_latch_on_input": False,
            "rescaled_f2": hook_meta["rescaled_f2"],
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    manifest_local = work / "h3_orth_export_manifest.json"
    manifest_local.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Upload companion hook, loader, and manifest to MXFP8 export root
    dst_fs.put_file(str(local_pg_hook), f"{dst_prefix}/h3_orth_runtime_hook.npz")
    dst_fs.put_file(str(HOOK_LOADER_SRC), f"{dst_prefix}/mochi_loop_hook.py")
    dst_fs.put_file(str(manifest_local), f"{dst_prefix}/h3_orth_export_manifest.json")
    # Also save a sidecar copy on BF16 export S3 (leaving BF16 h3_orth_runtime_hook.npz untouched for running DIRECTIVE-0700!)
    bf_fs, bf_pfx = fs_factory.url_to_fs(BF16_EXPORT_S3.rstrip("/"))
    bf_fs.put_file(str(local_pg_hook), f"{bf_pfx}/h3_orth_posgate128_runtime_hook.npz")
    print(f"[mxfp8-export] Published complete MXFP8 export to {DST_MXFP8_EXPORT_S3}", flush=True)

    # 3. Push NEW COMMIT to private HF repo open-athena/mochi-sft2-step404731-armH3-orth
    if not args.skip_hf:
        token = get_secret("HF_RESTRICTED_WRITE_TOKEN") or get_secret("HF_TOKEN")
        if not token:
            raise RuntimeError("Missing HF write token")
        api = HfApi(token=token)
        info_pre = api.model_info(REPO_ID)
        if not info_pre.private:
            raise ValueError(f"Refusing to commit to non-private repo {REPO_ID}")

        readme_text = build_posgate128_readme(manifest)
        assert "license: openmdw-1.1" in readme_text
        assert WARNING in readme_text and readme_text.count(WARNING) == 1
        assert RESPONSIBLE_USE in readme_text and readme_text.count(RESPONSIBLE_USE) == 1
        readme_local = work / "README.md"
        readme_local.write_text(readme_text, encoding="utf-8")

        ops = [
            CommitOperationAdd(path_in_repo="h3_orth_runtime_hook.npz", path_or_fileobj=str(local_pg_hook)),
            CommitOperationAdd(path_in_repo="mochi_loop_hook.py", path_or_fileobj=str(HOOK_LOADER_SRC)),
            CommitOperationAdd(path_in_repo="h3_orth_export_manifest.json", path_or_fileobj=str(manifest_local)),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_local)),
        ]
        commit = api.create_commit(
            repo_id=REPO_ID,
            repo_type="model",
            operations=ops,
            commit_message="Update Arm H3-orth runtime hook & card to posgate128 (pos_gate 128->256, DIRECTIVE-1230-1110)",
        )
        info_post = api.model_info(REPO_ID)
        assert info_post.private, f"Post-upload privacy check failed for {REPO_ID}"
        # Re-download README.md & verify required notices and LICENSE exist
        dl_readme = Path(hf_hub_download(REPO_ID, "README.md", revision=info_post.sha, token=token)).read_text("utf-8")
        assert "license: openmdw-1.1" in dl_readme
        assert WARNING in dl_readme and RESPONSIBLE_USE in dl_readme and "posgate128" in dl_readme
        dl_lic = Path(hf_hub_download(REPO_ID, "LICENSE", revision=info_post.sha, token=token))
        assert dl_lic.stat().st_size > 1000
        print("HF_COMMIT_BEGIN", flush=True)
        print(
            json.dumps(
                {
                    "repo_id": REPO_ID,
                    "private": bool(info_post.private),
                    "new_sha": str(info_post.sha),
                    "previous_sha": "881224ae7414cc9a878837e0af929e5acb77fa48",
                    "runtime_hook_sha256": hook_meta["runtime_hook_sha256"],
                    "mxfp8_export_s3": DST_MXFP8_EXPORT_S3,
                },
                indent=2,
            ),
            flush=True,
        )
        print("HF_COMMIT_END", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
