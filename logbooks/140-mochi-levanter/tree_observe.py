# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Observe one uniformly selected slot per block of 64 local V2 verifier rows."""

import contextlib
import json
import random
import threading
import time
from collections import Counter
from pathlib import Path

import torch

from .tree_reduce import FACTORS, GROUP_SIZE, GROUPS, SEED_BASE, STRIDE, WIDTH, reduce_rows


def statistics(target, draft, tokens, accepted, prior, scales):
    """Return only scalars. Target already uses temperature. Draft uses the raw rejection cache."""
    p = torch.softmax(target.float(), dim=-1)
    logq = draft.float()
    q_grid = torch.softmax(logq[:, None, :] / scales[None, :, None], dim=-1)
    q = q_grid[:, FACTORS.index(1.0)]
    overlaps = torch.minimum(p[:, None, :], q_grid).sum(-1)
    support = (p * torch.isfinite(logq)).sum(-1)
    ids = tokens.long()
    valid = ((ids >= 0) & (ids < p.shape[-1])).all()
    # Normalize again in log space after excluding the rejected sibling, even if q[x] rounded to 1.
    sibling_logits = logq[:3].scatter(1, ids[:3, None].clamp(0, p.shape[-1] - 1), -torch.inf)
    q2 = torch.softmax(sibling_logits / scales[FACTORS.index(1.0)], -1).nan_to_num(0.0)
    residual = (p[:3] - q[:3]).clamp_min(0.0)
    mass = residual.sum(-1, keepdim=True)
    recovery = torch.minimum(residual / mass.clamp_min(torch.finfo(torch.float32).tiny), q2).sum(-1)
    # Only an actual rejection with zero residual is inconsistent. Reached support can be singleton.
    invalid = ((mass[:, 0] == 0) & (torch.arange(3, device=p.device) == accepted)).any()
    recovery = recovery.masked_fill(invalid, torch.nan)
    header = torch.stack((accepted, prior, valid)).float()
    return torch.cat((header, recovery, support, overlaps.flatten()))


class Observer:
    """Instrument sampled verification chunks. Keep all data on device until the panel has finished."""

    def __init__(self, sampler, device, directory, ep):
        if (
            sampler.num_speculative_steps != WIDTH
            or sampler.enable_adaptive_verification
            or sampler.synthetic_conditional_rates is not None
            or sampler.use_block_verification
            or sampler.watermark_key is not None
        ):
            raise ValueError("Requires standard unwatermarked DS4")
        self.sampler = sampler
        self.verify = sampler._verify
        self.ep = ep
        self.root = Path(directory)
        self.caps = json.loads((self.root / "caps.json").read_bytes())
        self.device = device
        self.scales = torch.tensor(FACTORS, dtype=torch.float32, device=device) * 0.7
        self.rng = random.Random(18417 + ep)
        self.entries = []
        self.events = []
        self.skipped = Counter()
        self.cpu_ns = 0
        self.batches = 0

    def install(self):
        self.original_chunks = self.sampler._verify_in_chunks
        self.sampler._verify_in_chunks = self.chunks
        threading.Thread(target=self.finish, daemon=True).start()

    def chunks(self, logits, input_batch, *args):
        self.batches += 1
        rows = range(self.rng.randrange(STRIDE), input_batch.num_reqs, STRIDE)
        if not rows:
            return self.original_chunks(logits, input_batch, *args)
        self.batch = input_batch
        self.rows = rows
        self.offset = 0
        self.sampler._verify = self.observed_verify
        try:
            result = self.original_chunks(logits, input_batch, *args)
            if self.offset != input_batch.num_reqs:
                raise ValueError("Incomplete verifier chunks")
            return result
        finally:
            self.sampler._verify = self.verify
            self.batch = None

    def observed_verify(self, logits, draft_logits, draft_sampled, pos, cu, idx, idx_np, *args):
        result = self.verify(logits, draft_logits, draft_sampled, pos, cu, idx, idx_np, *args)
        start = time.perf_counter_ns()
        target, _, sizes = result
        for row in self.rows:
            if self.offset <= row < self.offset + len(idx_np):
                self.observe(
                    row,
                    int(idx_np[row - self.offset]),
                    target,
                    draft_logits,
                    draft_sampled,
                    pos,
                    sizes[row - self.offset] - 1,
                )
        self.offset += len(idx_np)
        self.cpu_ns += time.perf_counter_ns() - start
        return result

    def observe(self, row, k, target, draft, tokens, pos, accepted):
        states = self.sampler.sampler.sampling_states
        ordinal = int(states.seeds.np[k]) - SEED_BASE
        if not 0 <= ordinal < GROUPS * GROUP_SIZE:
            self.skipped["outside_panel"] += 1
            return
        batch = self.batch
        cu = batch.cu_num_logits_np
        s = int(cu[row] - cu[self.offset])
        if batch.is_prefilling_np[row] or cu[row + 1] - cu[row] != WIDTH + 1:
            self.skipped["prefill_or_partial"] += 1
            return
        if not (
            states.seeds_set[k]
            and abs(states.temperature.np[k] - 0.7) < 1e-6
            and states.top_p.np[k] == 1
            and states.top_k.np[k] == states.vocab_size
            and states.min_p.np[k] == 0
            and draft is not None
        ):
            raise ValueError("Unexpected panel sampling parameters")
        meta = (
            ordinal // GROUP_SIZE,
            batch.num_reqs - int(batch.is_prefilling_np.sum()),
            batch.num_reqs,
            self.caps[ordinal],
        )
        vocab = states.vocab_size
        if target.shape[-1] != vocab or draft.shape[-1] < vocab:
            raise ValueError("Draft and target must cover the full sampling vocabulary")
        if target.is_cuda:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
        prior = pos[s] + (1 - int(batch.prefill_len_np[row]))
        values = statistics(
            target[s : s + WIDTH, :vocab],
            draft[k, :WIDTH, :vocab],
            tokens[s + 1 : s + 1 + WIDTH],
            accepted,
            prior,
            self.scales,
        )
        if target.is_cuda:
            end.record()
            self.events.append((begin, end))
        self.entries.append((meta, values))

    def finish(self):
        while not (self.root / "drain").exists():
            time.sleep(0.25)
        # The parent signals drain after all requests, before terminating the service.
        device = torch.cuda.device(self.device) if self.events else contextlib.nullcontext()
        with device, torch.inference_mode():
            if self.events:
                self.events[-1][1].synchronize()
            if self.entries:
                values = torch.stack([v for _, v in self.entries]).cpu().numpy()
                report = reduce_rows(zip((m for m, _ in self.entries), values, strict=True))
            else:
                report = reduce_rows([])
            report["skipped"].update(self.skipped)
            report.update(
                ep=self.ep,
                gpu_ms=sum(b.elapsed_time(e) for b, e in self.events),
                cpu_ms=self.cpu_ns / 1e6,
                batches=self.batches,
                samples=len(self.entries),
            )
        dst = self.root / f"ep-{self.ep}.json"
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, allow_nan=False))
        tmp.rename(dst)
