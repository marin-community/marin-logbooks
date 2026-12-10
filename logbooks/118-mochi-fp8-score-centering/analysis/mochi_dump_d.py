"""Per-token sampler-trainer log-ratio analysis of a SkyRL training_input dump.

Usage: mochi_dump_d.py <global_step_N_training_input.pkl> [--out summary.json]

d = action_log_probs (trainer) - rollout_logprobs (sampler), over loss_mask tokens.
The pickle holds TensorBatch state ({batch_dict: {key: torch.save bytes}, metadata, ...});
a stub class restores it without importing skyrl_train.
"""

import io
import json
import pickle
import sys

import numpy as np
import torch


class _Batch(dict):
    def __setstate__(self, state):
        for key, value in state["batch_dict"].items():
            self[key] = torch.load(io.BytesIO(value), weights_only=False)
        self.metadata = state.get("metadata")


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("skyrl_train", "marinskyrl", "skyrl_gym")):
            if name.endswith("Batch"):
                return _Batch
            return type(name, (_Opaque,), {})
        return super().find_class(module, name)


class _Opaque:
    """Stand-in for metadata classes; keeps their state without importing them."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def __setstate__(self, state):
        self.state = state

    def __call__(self, *args, **kwargs):  # enum or factory reconstruction
        return type(self)(*args, **kwargs)


def q(x: np.ndarray, ps=(50, 90, 95, 99, 99.9, 99.99)) -> dict:
    return {f"p{p}": float(np.percentile(x, p)) for p in ps} | {"max": float(x.max()), "mean": float(x.mean())}


def main() -> None:
    path = sys.argv[1]
    with open(path, "rb") as f:
        b = _Unpickler(f).load()
    print({k: (tuple(v.shape), str(v.dtype)) if isinstance(v, torch.Tensor) else type(v).__name__ for k, v in b.items()})
    mask = b["loss_mask"].bool()
    trainer = b["action_log_probs"].float()
    sampler = b["rollout_logprobs"].float()
    d = (trainer - sampler)[mask].numpy()
    ad = np.abs(d)
    seq_tokens = mask.sum(1).numpy()
    seq_absd = ((trainer - sampler).abs() * mask).sum(1).numpy() / np.maximum(seq_tokens, 1)
    big = ((trainer - sampler).abs() > 2) & mask
    seq_big = big.sum(1).numpy()
    sp = sampler[mask].numpy()
    tp = trainer[mask].numpy()
    s = {
        "tokens": int(mask.sum()),
        "sequences": int(mask.shape[0]),
        "kl_k1": float(-d.mean()),
        "abs_d": q(ad),
        "frac_abs_d_gt": {t: float((ad > t).mean()) for t in (0.5, 1, 2, 5, 10)},
        "d_sign_of_tail(|d|>2)": {"trainer_lower": float((d[ad > 2] < 0).mean()) if (ad > 2).any() else None},
        "tail_tokens_sampler_logp(|d|>2)": q(sp[ad > 2]) if (ad > 2).any() else None,
        "tail_tokens_trainer_logp(|d|>2)": q(tp[ad > 2]) if (ad > 2).any() else None,
        "body_abs_d(|d|<=2)": q(ad[ad <= 2]),
        "seq_mean_abs_d": q(seq_absd[seq_tokens > 0]),
        "seqs_with_any_|d|>2": int((seq_big > 0).sum()),
        "tail_share_top10pct_seqs": float(np.sort(seq_big)[::-1][: max(1, len(seq_big) // 10)].sum() / max(1, seq_big.sum())),
    }
    # Tail clustering inside sequences: are |d|>2 tokens consecutive (runs) or isolated?
    runs, run_lens = 0, []
    for row in big.numpy():
        idx = np.flatnonzero(row)
        if idx.size == 0:
            continue
        breaks = np.flatnonzero(np.diff(idx) > 1)
        lens = np.diff(np.concatenate([[0], breaks + 1, [idx.size]]))
        run_lens.extend(lens.tolist())
    s["tail_run_length"] = q(np.array(run_lens)) if run_lens else None
    print(json.dumps(s, indent=1))
    if "--out" in sys.argv:
        json.dump(s, open(sys.argv[sys.argv.index("--out") + 1], "w"), indent=1)


if __name__ == "__main__":
    main()
