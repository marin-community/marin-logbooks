# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Item 5 (DIRECTIVE-1229-1000 / #208 §6.3): F2 observation-only probe pass + hysteresis sweep.

Runs UNMODIFIED Mochi SFT2 (no intervention!) on 16x GB200 (EP=16) over every token of
complete clean generations (clean_arm0), benign finished ARC-AGI-2 grids (benign_arc_grid),
and real runaway loops (real_loop_arm0).

At probe input layers L34 (-> L35), L42 (-> L43), and L45 (-> L46), evaluates the exact
calibrated single-token F2 probes (from mochi-sft2-armF2-probe-armD.npz) at EVERY response
token t = 0 .. resp_len-1, saves per-trace 1D float16 logit sequences to S3, and computes:
  1. Single-token baseline observation-only stats:
     - Share of clean responses with >= 1 trigger
     - Triggers per 10k response tokens
     - Mean fraction of tokens under intervention (mean gate_p and frac logit > 0)
     - False trigger rate on the 56 benign ARC-AGI-2 grids
     - Recall & lead time on real runaway loops
  2. Full hysteresis & sustained-evidence sweep:
     - activate_thresh (on logit), release_thresh, sustain_k (consecutive tokens),
       and max_duration (max consecutive active steps before forced cooldown/release)
     - Ranks configurations on response-level clean FPR, benign-grid FPR, triggers/10k tok,
       % tokens active, and real-loop onset/in-loop recall + lead time.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import megatron.core.parallel_state as mpu
import numpy as np
import skyrl_train.models.grug_megatron_bridge  # noqa: F401
import torch
import torch.distributed as dist
from megatron.core import tensor_parallel
from skyrl_train.io import io

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f1_collect_token_activations import _read_s3_bytes, _write_s3_bytes, load_mochi_megatron

# Probe layer L_in gates target layer L_tgt = L_in + 1
PROBE_PAIRS = ((34, 35), (42, 43), (45, 46))


class ProbeObsRecorder:
    def __init__(self, model: torch.nn.Module, probes: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.active = False
        self.prompt_len = 0
        self.eval_len = 0
        self.logits: dict[int, np.ndarray] = {}
        self.probes = probes  # L_in -> (w [6144] fp32 on device, b [1] fp32 on device)
        layers = model.decoder.layers
        for l_in in probes:
            self._hook(l_in, layers[l_in])

    def _hook(self, l_in: int, layer: torch.nn.Module) -> None:
        rec = self

        def hook(_module, _inputs, outputs):
            if not rec.active:
                return
            hidden = outputs[0] if isinstance(outputs, tuple) else outputs
            # hidden: [S, B=1, D] -> slice response tokens [prompt_len:eval_len]
            h = hidden[rec.prompt_len : rec.eval_len, 0, :].float()
            w, b = rec.probes[l_in]
            s = torch.matmul(h, w) + b  # [resp_len]
            rec.logits[l_in] = s.to(torch.float16).cpu().numpy()

        layer.register_forward_hook(hook)

    def start(self, prompt_len: int, eval_len: int) -> None:
        self.logits = {}
        self.prompt_len = prompt_len
        self.eval_len = eval_len
        self.active = True

    def stop(self) -> dict[int, np.ndarray]:
        self.active = False
        return dict(self.logits)


def _sim_hysteresis(
    s: np.ndarray,
    act_th: float,
    rel_th: float,
    sustain_k: int,
    max_dur: int,
    cooldown: int = 32,
) -> tuple[int, int, int | None]:
    """Simulate a streaming hysteresis state machine on a 1D response logit sequence s[0..T-1].

    Returns: (n_trigger_episodes, n_active_tokens, first_trigger_pos_or_None).
    """
    active = False
    consec = 0
    dur = 0
    cool = 0
    n_ep = 0
    n_act = 0
    first_pos: int | None = None
    for t, val in enumerate(s.tolist()):
        if not active:
            if cool > 0:
                cool -= 1
                consec = 0
                continue
            if val >= act_th:
                consec += 1
                if consec >= sustain_k:
                    active = True
                    dur = 1
                    n_ep += 1
                    n_act += 1
                    if first_pos is None:
                        first_pos = t
            else:
                consec = 0
        else:
            if val < rel_th or (max_dur > 0 and dur >= max_dur):
                active = False
                consec = 0
                dur = 0
                cool = cooldown if (max_dur > 0 and val >= rel_th) else 0
            else:
                dur += 1
                n_act += 1
    return n_ep, n_act, first_pos


def _analyze_panel(traces: list[dict[str, Any]], all_logits: dict[int, dict[int, np.ndarray]], sharpness: float) -> dict[str, Any]:
    """Compute observation-only single-token stats and hysteresis sweep across all 3 probe layers."""
    report: dict[str, Any] = {"sharpness": sharpness, "layers": {}}
    by_group: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(traces):
        by_group[r["group"]].append(i)

    for l_in, l_tgt in PROBE_PAIRS:
        lkey = f"L{l_in:02d}_to_L{l_tgt:02d}"
        # 1. Single-token baseline stats (act_th=0.0, rel_th=0.0, sustain_k=1, max_dur=0)
        group_base: dict[str, Any] = {}
        for grp, idxs in sorted(by_group.items()):
            tot_tok = 0
            any_trig = 0
            tot_ep = 0
            tot_act = 0
            sum_p = 0.0
            max_logits = []
            lead_times = []
            recalled_before_or_in = 0
            recalled_pre_onset = 0
            for i in idxs:
                s = all_logits[l_in][i].astype(np.float32)
                n_t = len(s)
                if n_t == 0:
                    continue
                tot_tok += n_t
                p = 1.0 / (1.0 + np.exp(-np.clip(s * sharpness, -30.0, 30.0)))
                sum_p += float(p.sum())
                max_logits.append(float(s.max()))
                n_ep, n_act, fpos = _sim_hysteresis(s, 0.0, 0.0, 1, 0, 0)
                if n_ep > 0:
                    any_trig += 1
                tot_ep += n_ep
                tot_act += n_act
                if grp == "real_loop_arm0":
                    onset = int(traces[i]["onset_resp"])
                    if fpos is not None:
                        recalled_before_or_in += 1
                        if fpos <= onset:
                            recalled_pre_onset += 1
                        lead_times.append(onset - fpos)
            n_g = max(1, len(idxs))
            entry: dict[str, Any] = {
                "n_responses": len(idxs),
                "total_response_tokens": tot_tok,
                "mean_resp_len": round(tot_tok / n_g, 1),
                "share_responses_any_trigger": round(any_trig / n_g, 4),
                "episodes_per_10k_tokens": round(10000.0 * tot_ep / max(1, tot_tok), 3),
                "active_token_frac_logit_gt0": round(tot_act / max(1, tot_tok), 5),
                "mean_soft_gate_p": round(sum_p / max(1, tot_tok), 5),
                "median_max_logit": round(float(np.median(max_logits)), 3) if max_logits else None,
            }
            if grp == "real_loop_arm0":
                entry["loop_recall_any"] = round(recalled_before_or_in / n_g, 4)
                entry["loop_recall_pre_onset"] = round(recalled_pre_onset / n_g, 4)
                entry["median_lead_tokens"] = round(float(np.median(lead_times)), 1) if lead_times else None
            group_base[grp] = entry

        # 2. Hysteresis & sustained-evidence sweep
        sweep_rows = []
        configs = [
            # (act_th, rel_th, sustain_k, max_dur)
            (0.0, 0.0, 1, 0),
            (0.0, -0.5, 4, 256),
            (0.0, -0.5, 8, 256),
            (0.5, 0.0, 4, 256),
            (0.5, 0.0, 8, 256),
            (0.5, 0.0, 16, 256),
            (1.0, 0.0, 4, 256),
            (1.0, 0.0, 8, 256),
            (1.0, 0.0, 16, 256),
            (1.0, 0.25, 16, 512),
            (1.5, 0.25, 8, 256),
            (1.5, 0.25, 16, 256),
            (1.5, 0.5, 32, 512),
            (2.0, 0.5, 8, 256),
            (2.0, 0.5, 16, 256),
            (2.0, 0.5, 32, 512),
            (2.5, 0.5, 16, 256),
            (2.5, 1.0, 32, 512),
        ]
        for act_th, rel_th, sk, md in configs:
            row_stats: dict[str, Any] = {"act_th": act_th, "rel_th": rel_th, "sustain_k": sk, "max_dur": md}
            for grp in ("clean_arm0", "benign_arc_grid", "real_loop_arm0"):
                idxs = by_group.get(grp, [])
                if not idxs:
                    continue
                tot_tok = sum(len(all_logits[l_in][i]) for i in idxs)
                any_t = 0
                tot_ep = 0
                tot_act = 0
                leads = []
                for i in idxs:
                    n_ep, n_act, fpos = _sim_hysteresis(all_logits[l_in][i].astype(np.float32), act_th, rel_th, sk, md)
                    if n_ep > 0:
                        any_t += 1
                    tot_ep += n_ep
                    tot_act += n_act
                    if grp == "real_loop_arm0" and fpos is not None:
                        leads.append(int(traces[i]["onset_resp"]) - fpos)
                n_g = max(1, len(idxs))
                row_stats[f"{grp}_resp_rate"] = round(any_t / n_g, 4)
                row_stats[f"{grp}_ep_per_10k"] = round(10000.0 * tot_ep / max(1, tot_tok), 3)
                row_stats[f"{grp}_act_tok_frac"] = round(tot_act / max(1, tot_tok), 5)
                if grp == "real_loop_arm0":
                    row_stats["loop_median_lead"] = round(float(np.median(leads)), 1) if leads else None
            sweep_rows.append(row_stats)

        report["layers"][lkey] = {
            "single_token_baseline": group_base,
            "hysteresis_sweep": sweep_rows,
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel-s3", required=True)
    parser.add_argument("--hook-npz-s3", required=True)
    parser.add_argument("--model-source-uri", required=True)
    parser.add_argument("--local-metadata-dir", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--pad-multiple", type=int, default=64)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(backend="nccl")
    mpu.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=world_size,
        expert_tensor_parallel_size=1,
    )
    tensor_parallel.model_parallel_cuda_manual_seed(42)

    t0 = time.monotonic()
    raw_gz = _read_s3_bytes(args.panel_s3)
    traces = [json.loads(line) for line in gzip.decompress(raw_gz).decode("utf-8").splitlines() if line.strip()]
    traces.sort(key=lambda r: (int(r["eval_len"]), int(r["trace_idx"])))
    n_real = len(traces)
    n_batches = math.ceil(n_real / world_size)

    # Load F2 probe weights from S3 .npz
    hook_local = Path(f"/tmp/item5_hook_r{rank}.npz")
    hook_local.write_bytes(_read_s3_bytes(args.hook_npz_s3))
    probes: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    sharpness = 2.0
    with np.load(hook_local, allow_pickle=False) as d:
        for l_in, l_tgt in PROBE_PAIRS:
            w = torch.as_tensor(d[f"f2_L{l_tgt}_w"].reshape(-1), dtype=torch.float32, device=device)
            b = torch.as_tensor(d[f"f2_L{l_tgt}_b"].reshape(-1), dtype=torch.float32, device=device)
            sharpness = float(d[f"f2_L{l_tgt}_sharpness"].reshape(-1)[0])
            probes[l_in] = (w, b)
    hook_local.unlink(missing_ok=True)

    if rank == 0:
        print(f"[item5_obs] n_traces={n_real} batches={n_batches} sharpness={sharpness}", flush=True)

    model, hf_config = load_mochi_megatron(args.model_source_uri, args.local_metadata_dir, ep_size=world_size)
    dist.barrier()
    if rank == 0:
        print(f"[item5_obs] Mochi loaded in {time.monotonic() - t0:.1f}s", flush=True)

    recorder = ProbeObsRecorder(model, probes)
    raw_pad = getattr(hf_config, "pad_token_id", None)
    if raw_pad is None:
        raw_eos = getattr(hf_config, "eos_token_id", 0)
        raw_pad = raw_eos[0] if isinstance(raw_eos, (list, tuple)) else (raw_eos or 0)
    pad_id = int(raw_pad)

    out_prefix = args.out_prefix.rstrip("/")
    local_dir = Path("/tmp/item5_shards")
    local_dir.mkdir(parents=True, exist_ok=True)

    for b in range(n_batches):
        idx = b * world_size + rank
        is_dummy = idx >= n_real
        rec = traces[-1] if is_dummy else traces[idx]
        shard_uri = f"{out_prefix}/shards/b{b:03d}_r{rank:02d}.npz"

        local_exists = 1 if (is_dummy or io.exists(shard_uri)) else 0
        exists_t = torch.tensor([local_exists], device=device, dtype=torch.int32)
        dist.all_reduce(exists_t, op=dist.ReduceOp.MIN)
        if int(exists_t.item()) == 1:
            continue

        batch_recs = traces[b * world_size : min(n_real, (b + 1) * world_size)]
        raw_max_len = max(int(r["eval_len"]) for r in batch_recs)
        padded_len = int(math.ceil(raw_max_len / args.pad_multiple) * args.pad_multiple)

        toks = list(rec["eval_token_ids"])
        if len(toks) < padded_len:
            toks = toks + [pad_id] * (padded_len - len(toks))
        input_ids = torch.tensor([toks], dtype=torch.long, device=device)
        position_ids = torch.arange(padded_len, dtype=torch.long, device=device).unsqueeze(0)

        t_b = time.monotonic()
        if not is_dummy:
            recorder.start(int(rec["prompt_len"]), int(rec["eval_len"]))
        else:
            recorder.active = False

        with torch.no_grad():
            logits = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
            del logits
        torch.cuda.synchronize(device)

        if not is_dummy:
            out_map = recorder.stop()
            lf = local_dir / f"b{b:03d}_r{rank:02d}.npz"
            np.savez_compressed(
                lf,
                trace_idx=np.asarray([int(rec["trace_idx"])], dtype=np.int32),
                **{f"L{l_in:02d}": out_map[l_in] for l_in, _ in PROBE_PAIRS},
            )
            _write_s3_bytes(shard_uri, lf.read_bytes())
            lf.unlink(missing_ok=True)
        else:
            recorder.active = False

        dist.barrier()
        if rank == 0:
            print(f"[item5_obs] batch {b + 1}/{n_batches} done (padded={padded_len}, {time.monotonic() - t_b:.1f}s)", flush=True)

    dist.barrier()
    if rank == 0:
        all_logits: dict[int, dict[int, np.ndarray]] = {l_in: {} for l_in, _ in PROBE_PAIRS}
        for b in range(n_batches):
            for r in range(world_size):
                idx = b * world_size + r
                if idx >= n_real:
                    continue
                shard_uri = f"{out_prefix}/shards/b{b:03d}_r{r:02d}.npz"
                tp = local_dir / f"m_{b}_{r}.npz"
                tp.write_bytes(_read_s3_bytes(shard_uri))
                with np.load(tp) as d:
                    for l_in, _ in PROBE_PAIRS:
                        all_logits[l_in][idx] = d[f"L{l_in:02d}"].copy()
                tp.unlink(missing_ok=True)

        report = _analyze_panel(traces, all_logits, sharpness)
        report["elapsed_sec"] = round(time.monotonic() - t0, 1)
        report["n_traces"] = n_real
        rep_bytes = json.dumps(report, indent=2).encode("utf-8")
        _write_s3_bytes(f"{out_prefix}/item5_f2_obs_report.json", rep_bytes)
        print("ITEM5_OBS_REPORT_BEGIN")
        print(rep_bytes.decode("utf-8"))
        print("ITEM5_OBS_REPORT_END")

    dist.barrier()
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
