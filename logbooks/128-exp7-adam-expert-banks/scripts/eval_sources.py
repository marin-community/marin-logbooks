"""Fetch per-source held-out SFT losses for both Exp7 arms and write them as JSON."""
import json
import sys

import numpy as np
import wandb

RUNS = {"adam": "marin-community/marin-long-loop/exp7-adam-banks-262k-32node-2026.12.04-fab83829a549",
        "muonh": "marin-community/marin-long-loop/exp7-262k-32node-2026.12.04-8d8d268fc3b9"}
P = "eval/sft/source/"
LEAVES = {"agenttrove": "agenttrove/loss", "identity-data": "identity-data/loss",
          "competitive_programming_v2": "nemotron_sft_v3/competitive_programming_v2/competitive_coding_python/loss",
          "finance_v1": "nemotron_sft_v3/finance_v1/train/loss", "math_proofs_v1": "nemotron_sft_v3/math_proofs_v1/lean/loss",
          "math_v3": "nemotron_sft_v3/math_v3/train/loss", "science_v2": "nemotron_sft_v3/science_v2/vendor/loss"}
EXTRA = {"micro": "eval/loss", "macro": "eval/sft/macro_loss", "nemotron_micro": P + "nemotron_sft_v3/micro_loss"}
api = wandb.Api(timeout=120)
out, A, b = {}, [], []
for arm, path in RUNS.items():
    keys = [P + v for v in LEAVES.values()] + list(EXTRA.values())
    rows = [r for r in api.run(path).scan_history(keys=["_step"] + keys)]
    out[arm] = {}
    for r in rows:
        d = {k: r[P + v] for k, v in LEAVES.items()} | {k: r[v] for k, v in EXTRA.items()}
        d["macro_no_identity"] = float(np.mean([d[k] for k in LEAVES if k != "identity-data"]))
        out[arm][int(r["_step"])] = d
        # micro = wa*agenttrove + wi*identity + (1-wa-wi)*nemotron_micro
        A.append([d["agenttrove"] - d["nemotron_micro"], d["identity-data"] - d["nemotron_micro"]])
        b.append(d["micro"] - d["nemotron_micro"])
(wa, wi), res, *_ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
fit = np.array(A) @ np.array([wa, wi]) - np.array(b)
print(f"token weights: agenttrove {wa:.4f} identity {wi:.4f} nemotron {1 - wa - wi:.4f}; max abs fit error {np.abs(fit).max():.5f}")
for arm in out:
    for s, d in out[arm].items():
        d["micro_no_identity"] = (d["micro"] - wi * d["identity-data"]) / (1 - wi)
        print(arm, s, "micro", round(d["micro"], 4), "micro_no_id", round(d["micro_no_identity"], 4), "macro", round(d["macro"], 4),
              "macro_no_id", round(d["macro_no_identity"], 4), "identity", round(d["identity-data"], 4))
json.dump({"weights": {"agenttrove": wa, "identity-data": wi}, "runs": out}, open(sys.argv[1], "w"), indent=1)
