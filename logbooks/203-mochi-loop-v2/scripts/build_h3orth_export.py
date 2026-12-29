# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""COORD-1745 Step 1: Build exportable Arm H3-orth BF16 HF checkpoint + companion runtime hook.

1. Reads `mochi-sft2-armH3-orth-armC-f2v2-L45-L46-urms.npz` and extracts all static linear
   per-head scalings (`static_layers=[35, 46]`: Arm C L35H01 x2.0, L46H00 x2.0, L46H01 x1.5).
2. Bakes those static scalings directly into `model.layers.{35,46}.self_attn.o_proj.weight`
   columns `[h*128 : (h+1)*128]` via exact binary safetensors byte-slice patching, while
   server-side copying all 191 untouched shards + clean HF metadata (excluding `.export-progress-*`).
3. Builds the companion nonlinear runtime hook `h3_orth_runtime_hook.npz`:
   - `static_layers = []` (already baked into W_O)
   - `f2_layers = [35, 39, 43, 46]` with `f2_L{L}_delta_scale` rescaled by `1.0 / static_L{L}_scale`
     so `W_O_baked @ ((1 + p * (delta/s_static)) * a) == W_O @ ((s_static + p * delta) * a)` identically.
   - `f1_layers = [45, 46]`, `f1_latch_layer = 45`, `f1_latch_on_input = False` (verbatim rank-9
     exit-orthogonalized L45 d=32k + L46 unit_rms d=16k JumpReLU SAE tensors).
4. Publishes the companion `.npz` to both the export HF root (`h3_orth_runtime_hook.npz`) and
   `hooks/mochi-sft2-armH3-orth-baked-verify.npz` (for live vLLM parity verification), along with
   `mochi_loop_hook.py` and `h3_orth_export_manifest.json`.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_checkpoint import patch_safetensors_file

SRC_CKPT_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
SRC_HOOK_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH3-orth-armC-f2v2-L45-L46-urms.npz"
DST_EXPORT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/exports/mochi-sft2-step404731-armH3-orth/hf"
VERIFY_HOOK_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH3-orth-baked-verify.npz"
HOOK_LOADER_SRC = Path(__file__).resolve().parents[3] / "lib/marin/src/marin/inference/mochi_loop_hook.py"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_companion_runtime_hook(
    src_npz_path: Path, dst_npz_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract static edits to bake and build the rescaled nonlinear companion runtime hook .npz."""
    with np.load(src_npz_path, allow_pickle=False) as z:
        orig_spec = json.loads(str(z["spec_json"].item()))
        orig_arrays = {k: z[k].copy() for k in z.files if k != "spec_json"}

    static_layers = [int(x) for x in orig_spec.get("static_layers", [])]
    f2_layers = [int(x) for x in orig_spec.get("f2_layers", [])]
    f1_layers = [int(x) for x in orig_spec.get("f1_layers", [])]

    baked_edits: list[dict[str, Any]] = []
    static_scale_by_layer: dict[int, np.ndarray] = {}
    for layer in static_layers:
        s_arr = orig_arrays[f"static_L{layer}_scale"].astype(np.float32)  # [1, 48, 1]
        static_scale_by_layer[layer] = s_arr
        flat = s_arr.reshape(-1)
        for h_idx, val in enumerate(flat):
            if abs(float(val) - 1.0) > 1e-6:
                baked_edits.append({"layer": layer, "head": int(h_idx), "scale": float(val)})

    new_arrays: dict[str, Any] = {}
    rescaled_f2_summary: dict[str, Any] = {}
    for k, arr in orig_arrays.items():
        if k.startswith("static_"):
            continue
        new_arrays[k] = arr.copy()

    for layer in f2_layers:
        dk = f"f2_L{layer}_delta_scale"
        orig_delta = new_arrays[dk].astype(np.float32)
        if layer in static_scale_by_layer:
            s_arr = static_scale_by_layer[layer]
            rescaled = (orig_delta / s_arr).astype(np.float32)
            new_arrays[dk] = rescaled
            nz = [
                {
                    "head": int(h),
                    "s_static": float(s_arr.reshape(-1)[h]),
                    "orig_delta": float(orig_delta.reshape(-1)[h]),
                    "baked_runtime_delta": float(rescaled.reshape(-1)[h]),
                }
                for h in range(orig_delta.size)
                if abs(float(orig_delta.reshape(-1)[h])) > 1e-6
            ]
        else:
            nz = [
                {
                    "head": int(h),
                    "s_static": 1.0,
                    "orig_delta": float(orig_delta.reshape(-1)[h]),
                    "baked_runtime_delta": float(orig_delta.reshape(-1)[h]),
                }
                for h in range(orig_delta.size)
                if abs(float(orig_delta.reshape(-1)[h])) > 1e-6
            ]
        rescaled_f2_summary[f"L{layer}"] = nz

    new_spec = {
        **orig_spec,
        "name": "h3-orth-exit-baked-runtime",
        "static_layers": [],
        "baked_static_edits": baked_edits,
        "parent_hook_sha256": _sha256_file(src_npz_path),
        "notes": (
            "Companion nonlinear runtime hook for baked-Arm-C Arm H3-orth HF weights. "
            "Arm C static per-head scales (L35H01 x2.0, L46H00 x2.0, L46H01 x1.5) are baked into "
            "model.layers.{35,46}.self_attn.o_proj.weight; f2_L{35,46}_delta_scale are rescaled by "
            "1/s_static so baked+runtime matches unmodified+original H3-orth to BF16 precision."
        ),
    }
    new_arrays["spec_json"] = np.array(json.dumps(new_spec))
    np.savez(dst_npz_path, **new_arrays)
    return baked_edits, {
        "new_spec": new_spec,
        "rescaled_f2": rescaled_f2_summary,
        "f1_layers": f1_layers,
        "f2_layers": f2_layers,
        "runtime_hook_sha256": _sha256_file(dst_npz_path),
        "runtime_hook_bytes": dst_npz_path.stat().st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build exportable Arm H3-orth BF16 HF checkpoint + runtime hook.")
    parser.add_argument("--src-ckpt-s3", default=SRC_CKPT_S3)
    parser.add_argument("--src-hook-s3", default=SRC_HOOK_S3)
    parser.add_argument("--dst-export-s3", default=DST_EXPORT_S3)
    parser.add_argument("--verify-hook-s3", default=VERIFY_HOOK_S3)
    parser.add_argument("--copy-workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.monotonic()
    work = Path("/tmp/build_h3orth_export")
    work.mkdir(parents=True, exist_ok=True)

    hook_fs, hook_path = fs_factory.url_to_fs(args.src_hook_s3)
    local_orig_hook = work / "orig_h3_orth.npz"
    local_runtime_hook = work / "h3_orth_runtime_hook.npz"
    hook_fs.get_file(hook_path, str(local_orig_hook))
    orig_hook_sha = _sha256_file(local_orig_hook)

    baked_edits, hook_meta = build_companion_runtime_hook(local_orig_hook, local_runtime_hook)
    print(f"[export] Extracted {len(baked_edits)} static baked edits: {baked_edits}", flush=True)
    print(f"[export] Built companion runtime hook ({hook_meta['runtime_hook_bytes']} bytes, sha256={hook_meta['runtime_hook_sha256']})", flush=True)

    src_fs, src_prefix = fs_factory.url_to_fs(args.src_ckpt_s3.rstrip("/"))
    dst_fs, dst_prefix = fs_factory.url_to_fs(args.dst_export_s3.rstrip("/"))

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
            raise KeyError(f"Missing key {key} in weight_map")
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
        f"[export] Clean files={len(all_rel_files)} (excluded .export-progress-*), "
        f"server-side copy={len(copy_files)}, shards to patch={len(touched_shards)}",
        flush=True,
    )

    def _copy_one(rel: str) -> None:
        src_fs.cp_file(f"{src_prefix}/{rel}", f"{dst_prefix}/{rel}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.copy_workers) as pool:
        futs = [pool.submit(_copy_one, rel) for rel in copy_files]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    print(f"[export] Server-side copied {len(copy_files)} files in {time.monotonic() - t0:.1f}s", flush=True)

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
        print(f"[export] Patched & uploaded {shard_rel} ({len(audits)} edits, {time.monotonic() - t_s:.1f}s)", flush=True)

    # Publish companion runtime hook to export root AND hooks/ verify path
    dst_fs.put_file(str(local_runtime_hook), f"{dst_prefix}/h3_orth_runtime_hook.npz")
    v_fs, v_path = fs_factory.url_to_fs(args.verify_hook_s3)
    v_fs.put_file(str(local_runtime_hook), v_path)

    # Copy exact vLLM hook loader code alongside weights
    assert HOOK_LOADER_SRC.exists(), f"Missing {HOOK_LOADER_SRC}"
    dst_fs.put_file(str(HOOK_LOADER_SRC), f"{dst_prefix}/mochi_loop_hook.py")

    manifest = {
        "name": "mochi-sft2-step404731-armH3-orth",
        "src_ckpt_s3": args.src_ckpt_s3,
        "src_hook_s3": args.src_hook_s3,
        "src_hook_sha256": orig_hook_sha,
        "dst_export_s3": args.dst_export_s3,
        "verify_hook_s3": args.verify_hook_s3,
        "baked_static_edits": baked_edits,
        "baked_audits": all_audits,
        "n_copied_files": len(copy_files),
        "n_patched_shards": len(touched_shards),
        "touched_shards": sorted(touched_shards),
        "companion_runtime_hook": {
            "filename": "h3_orth_runtime_hook.npz",
            "loader_filename": "mochi_loop_hook.py",
            "loader_repo_path": "lib/marin/src/marin/inference/mochi_loop_hook.py",
            "sha256": hook_meta["runtime_hook_sha256"],
            "bytes": hook_meta["runtime_hook_bytes"],
            "static_layers": [],
            "f2_layers": hook_meta["f2_layers"],
            "f1_layers": hook_meta["f1_layers"],
            "f1_latch_layer": 45,
            "f1_latch_on_input": False,
            "rescaled_f2": hook_meta["rescaled_f2"],
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    with dst_fs.open(f"{dst_prefix}/h3_orth_export_manifest.json", "wb") as f:
        f.write(manifest_bytes)
    print("H3ORTH_EXPORT_MANIFEST_BEGIN")
    print(manifest_bytes.decode("utf-8"))
    print("H3ORTH_EXPORT_MANIFEST_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
