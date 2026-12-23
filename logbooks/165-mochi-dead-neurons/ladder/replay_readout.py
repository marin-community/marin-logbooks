"""Pair replay counts and signals with their original pre-update watch steps."""

import csv
import json
from itertools import pairwise
from pathlib import Path

import numpy as np


def measurements(directory, original, watch):
    files = sorted(directory.glob("neurons-*.json"))
    if not files:
        raise ValueError(f"No replay records in {directory}")
    for i, path in enumerate(files):
        replay = json.loads(path.read_text())
        step = replay["step"]
        assert step == 10 * i == original[step]["global_step"] == watch[i]["global_step"] <= 1200
        assert replay["count"] == 524288
        if step < 1200:
            assert len(replay["grad"]) == 64
            assert len(replay["dropped"]) == len(replay["valid"]) == 32
            assert np.all(np.asarray(replay["valid"]) > 0)
        for layer in range(32):
            suffix = f"stacked_blocks.{layer}.mlp.latent_norm.weight"
            row = {
                "step": step,
                "tokens": step * 4096**2,
                "layer": layer,
                "neurons": replay["count"],
                "original_gain": watch[i].get("params/norm/" + suffix, float("nan")) / 32
                if layer in (0, 1, 2, 16)
                else None,
                **{
                    k: v[layer]
                    for k, v in replay.items()
                    if k in ("gain", "strict", "experts", "minimum") or k.startswith("below")
                },
            }
            counts = [row["below" if n == 3 else f"below{n:02}"] for n in range(1, 11)]
            assert 0 <= row["strict"] <= counts[0] and counts[-1] <= replay["count"]
            assert all(a <= b for a, b in pairwise(counts))
            if step < 1200:
                row.update(
                    drop_fraction=replay["dropped"][layer] / replay["valid"][layer],
                    all_drop_fraction=sum(replay["dropped"]) / sum(replay["valid"]),
                    original_all_drop_fraction=original[step]["moe/drop_fraction"],
                    loss=replay["loss"],
                    original_loss=original[step]["train/loss"],
                    grad_norm=replay["grad_norm"],
                    original_grad_norm=original[step]["train/grad_norm"],
                )
                for name, key in (("routed", "mlp.expert_mlp.w_down"), ("shared", "shared.0.w_down")):
                    control = f"grad/norm/stacked_blocks.16.{key}"
                    here = f"grad/norm/stacked_blocks.{layer}.{key}"
                    row[name] = replay["grad"][here] / replay["grad"][control]
                    if here in watch[i]:
                        row["original_" + name] = watch[i][here] / watch[i][control]
            assert all(np.isfinite(x) for x in row.values() if x is not None)
            yield row


if __name__ == "__main__":
    rows = list(
        measurements(
            Path("replay"),
            json.loads(Path("original-train.json").read_text()),
            json.loads(Path("new-watch.json").read_text()),
        )
    )
    with Path("replay.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Last measured step", rows[-1]["step"])
    for layer in (0, 1, 2, 16):
        history = [row for row in rows if row["layer"] == layer]
        print(
            layer,
            "first below 0.3",
            next((r["step"] for r in history if r["below"] > 0), None),
            "maximum fraction",
            max(r["below"] for r in history) / 524288,
            "minimum norm",
            min(r["minimum"] for r in history),
        )
