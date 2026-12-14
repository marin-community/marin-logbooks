# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline checks for DSpark tree observation. Does not submit or read the panel."""

import ast
import hashlib
import json
import math
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .diagnostic_submit import submit
from .diagnostic_worker import server_args
from .tree_observe import Observer, statistics
from .tree_reduce import FACTORS, STRIDE, rates, reduce_rows, summarize


def normalize(xs):
    return xs / xs.sum()


def softmax(raw):
    return normalize(np.exp(raw - raw.max()))


def enumerate_law(p, q):
    """Enumerate the branching acceptance, second acceptance and final correction at one parent."""
    law = np.zeros_like(p)
    recoveries = {}
    for x, mass in enumerate(q):
        if mass == 0:
            continue
        first = min(1, p[x] / mass)
        law[x] += mass * first
        if first == 1:
            continue
        # Construct the remaining target law by subtracting first-pass emission mass.
        remaining = normalize(p - np.minimum(p, q))
        without = q.copy()
        without[x] = 0
        weighted = mass * (1 - first)
        if without.sum() == 0:
            recoveries[x] = 0
            law += weighted * remaining
            continue
        sibling = normalize(without)
        recoveries[x] = 0
        corrected = remaining - np.minimum(remaining, sibling)
        for y, chance in enumerate(sibling):
            if chance == 0:
                continue
            second = min(1, remaining[y] / chance)
            recoveries[x] += chance * second
            law[y] += weighted * chance * second
            if second < 1:
                law += weighted * chance * (1 - second) * normalize(corrected)
    np.testing.assert_allclose(law, p, rtol=0, atol=2e-14)
    return recoveries


def numeric_checks():
    rng = np.random.default_rng(3489)
    error = 0
    overlap_error = 0
    scales = torch.tensor(FACTORS) * 0.7
    for trial in range(500):
        n = int(rng.integers(3, 15))
        target = rng.normal(size=(4, n))
        draft = rng.normal(size=(4, n))
        draft[:, trial % (n - 1) + 1 :] = -np.inf
        p = np.stack([softmax(a) for a in target])
        q = np.stack([softmax(b / 0.7) for b in draft])
        choices = [enumerate_law(a, b) for a, b in zip(p, q, strict=True)]
        x = [int(rng.choice(list(c))) for c in choices]
        inputs = [
            torch.tensor(target),
            torch.tensor(draft),
            torch.tensor(x),
            torch.tensor(trial % 5),
            torch.tensor(8),
            scales,
        ]
        snapshot = [t.clone() for t in inputs]
        state = torch.random.get_rng_state()
        row = statistics(*inputs).numpy()
        assert torch.equal(state, torch.random.get_rng_state())
        assert all(torch.equal(a, b) for a, b in zip(inputs, snapshot, strict=True))
        for h in range(3):
            error = max(error, abs(row[3 + h] - choices[h][x[h]]))
        for i in range(4):
            np.testing.assert_allclose(row[6 + i], p[i, np.isfinite(draft[i])].sum(), rtol=0, atol=3e-7)
            for j, f in enumerate(FACTORS):
                expected = np.minimum(p[i], softmax(draft[i] / (0.7 * f))).sum()
                overlap_error = max(overlap_error, abs(row[10 + i * 5 + j] - expected))
        report = reduce_rows([((0, 3, 5, 13), row), ((1, 5, 5, 12), row)])
        assert report["skipped"] == {"cap": 1}
        metrics = rates(report["totals"])
        for d, gain in enumerate(metrics["gain"]):
            expected = (choices[d][x[d]] if trial % 5 == d else 0) - (trial % 5 == 4)
            assert abs(gain - expected) < 2e-5
        a = trial % 5
        two = min(a, 2)
        pair = 1 if a else choices[0][x[0]]
        fork = two + (choices[a][x[a]] if a < 2 else 0)
        assert abs(metrics["root_pair_vs_two"] - (pair - two)) < 2e-5
        assert abs(metrics["two_leaves_vs_four"] - (fork - a)) < 2e-5
        assert [v["reached"] for v in metrics["positions"]] == [int(i <= trial % 5) for i in range(4)]
    assert error < 2e-5 and overlap_error < 5e-7
    print(
        "2000 exact finite-vocabulary laws at 2e-14 absolute tolerance. Max recovery / overlap errors",
        error,
        overlap_error,
    )


def pinned_chunks():
    """Execute the actual pinned vLLM chunk routine with a small deterministic CPU verifier."""
    src = Path(sys.argv[1]).read_bytes()
    assert hashlib.sha256(src).hexdigest() == "030db5bfca162cc1f305112f299de5d6d61c59d3ed0807fee46575441ca4086d"
    tree = ast.parse(src)
    funcs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in ("_verify_in_chunks", "_iter_request_chunks")
    ]
    assert len(funcs) == 2
    scope = {"np": np, "torch": torch, "PROCESSED_LOGPROBS_MODES": set()}
    exec(
        compile(
            "from __future__ import annotations\n" + ast.unparse(ast.Module(body=funcs, type_ignores=[])),
            "chunks",
            "exec",
        ),
        scope,
    )
    return scope["_verify_in_chunks"]


class CpuSampler:
    num_speculative_steps = 4
    enable_adaptive_verification = False
    synthetic_conditional_rates = watermark_key = None
    use_block_verification = False
    _verify_in_chunks = pinned_chunks()

    def __init__(self, n):
        states = SimpleNamespace(
            seeds=SimpleNamespace(np=3000 + np.arange(n)),
            seeds_set=np.ones(n, bool),
            temperature=SimpleNamespace(np=np.full(n, 0.7)),
            top_p=SimpleNamespace(np=np.ones(n)),
            top_k=SimpleNamespace(np=np.full(n, 3)),
            vocab_size=3,
            min_p=SimpleNamespace(np=np.zeros(n)),
        )
        self.sampler = SimpleNamespace(sampling_states=states, logprobs_mode="raw")

    def _verify(self, logits, draft, tokens, pos, cu, idx, *args):
        return logits, tokens[cu[:-1] + 1], (idx % 5) + 1

    def _get_logprobs_tensors(self, *args):
        return None


def replay_checks():
    n = 128
    sampler = CpuSampler(n)
    idx = np.arange(n)[::-1].copy()
    widths = np.full(n, 5)
    widths[1] = 1
    cu = np.r_[0, np.cumsum(widths)]
    batch = SimpleNamespace(
        num_reqs=n,
        idx_mapping_np=idx,
        idx_mapping=torch.from_numpy(idx),
        cu_num_logits_np=cu,
        cu_num_logits=torch.from_numpy(cu),
        expanded_idx_mapping=torch.from_numpy(np.repeat(idx, widths)),
        expanded_local_pos=torch.zeros(cu[-1]),
        is_prefilling_np=widths == 1,
        prefill_len_np=np.arange(n) + 10,
    )
    p = torch.tensor([0.2, 0.5, 0.3])
    q = torch.tensor([0.6, 0.2, 0.2])
    draft = (q.log() * 0.7).repeat(n, 4, 1)
    draft[::2, :, :] = torch.tensor([0.6, 0.25, 0.15]).log() * 0.7
    tokens = torch.zeros(cu[-1], dtype=torch.long)
    tokens[cu[:-1]] = 2
    pos = torch.from_numpy(np.repeat(batch.prefill_len_np + 1, widths))
    args = (p.log().repeat(cu[-1], 1), batch, draft, tokens, pos, 19, -1)
    expected = sampler._verify_in_chunks(*args)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "caps.json").write_text(json.dumps([7] * n))
        observer = Observer(sampler, "cpu", tmp, 1)
        observer.original_chunks = sampler._verify_in_chunks
        cursor = random.Random(18418)
        selected = []
        python_state = random.getstate()
        before = torch.random.get_rng_state()
        for _ in range(512):
            selected.extend(i for i in range(cursor.randrange(STRIDE), n, STRIDE) if widths[i] == 5)
            got = observer.chunks(*args)
            assert all(torch.equal(a, b) for a, b in zip(expected[:2], got[:2], strict=True))
            assert got[2] is None
        assert python_state == random.getstate() and torch.equal(before, torch.random.get_rng_state())
        assert len(observer.entries) + observer.skipped["prefill_or_partial"] == 512 * n / STRIDE
        assert observer.skipped["prefill_or_partial"] > 0
        for i, ((group, dec, scheduled, cap), values) in zip(selected, observer.entries, strict=True):
            assert (group, dec, scheduled, cap) == (idx[i] // 8, 127, 128, 7) and values[1] == 2
            assert values[0] == idx[i] % 5
            # Odd and even persistent slots have different residual distributions.
            assert math.isclose(float(values[3]), 0.75 if idx[i] % 2 else 1.0, abs_tol=1e-6)
        Path(tmp, "drain").touch()
        observer.finish()
        receipt = json.loads(Path(tmp, "ep-1.json").read_bytes())
        assert receipt["totals"]["rounds"] == len(selected) and receipt["ep"] == 1
        reports = []
        for ep in range(16):
            entries = observer.entries[ep::16]
            report = reduce_rows((m, t.numpy()) for m, t in entries)
            reports.append(dict(ep=ep, cpu_ms=1, gpu_ms=1, **report))
        result = summarize([json.loads(json.dumps(reports, allow_nan=False))])
        assert result["rounds"] == len(observer.entries) and result["groups_observed"] == 16
        assert list(result["by_local_decode_and_scheduled"]) == ["127/128"]
        print("512 multi-chunk CPU replays match, compressed aggregates validated for", result["rounds"], "rounds")
        try:
            summarize([reports[:-1]])
        except ValueError:
            pass
        else:
            raise AssertionError("Missing rank went undetected")


def command_check():
    args = server_args("tp1ds4", SimpleNamespace(extra_cli_args=[]), "target", "draft")
    spec = json.loads(args[args.index("--speculative-config") + 1])
    assert spec["rejection_sample_method"] == "standard" and spec["draft_sample_method"] == "probabilistic"
    assert (
        args[args.index("--worker-cls") + 1] == f"{__package__}.tree_worker.TreeWorker"
        and "--no-enable-log-requests" in args
    )
    assert "--enforce-eager" not in args and callable(submit)
    assert json.loads(args[args.index("--compilation-config") + 1])["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    print("CPU-only launch argument and import checks passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    numeric_checks()
    replay_checks()
    command_check()
