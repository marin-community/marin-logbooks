# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct device-hours by program. Pass the local directory made by collect.py."""

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path

from collect import FILTERS

UTC = dt.UTC
START = dt.datetime.fromisoformat(FILTERS["created_at"]["$gte"])
END = dt.datetime.fromisoformat(FILTERS["created_at"]["$lt"])
MOCHI = {
    "hero-12d8b6f0-dee637",
    "hero-wd-gate-router-p02-step58k",
    "hero-ragged_a2a-nccl2307-ep-step81k",
    "hero-mix-996f4891-step108k",
    "hero-nopdl-step108k",
    "hero-main-step121638",
    "hero-fa4sm100-nomask-step146k",
    "hero-mfu30-step231k",
    "hero-ctx16k-step257k",
    "hero-gradclip-step356k",
    "hero-ctx65k-step372k",
}
SNOWBALL = {
    "moe_67b_a2b_d2560_ep1_rep16_bs4096_seq8192_sw2k_v4_2048_muon_10T",
    "moe_67b_a2b_d2560_ep1_rep8_bs8192_seq8192_sw2k_v4_2048_muon_resume15k_v2_10T",
}
HARDWARE = {
    "NVIDIA H100 80GB HBM3": "H100",
    "NVIDIA GB200": "GB200",
    "AMD Instinct MI355X": "MI355X",
    "TPU v5 lite": "v5 lite",
    "TPU v6 lite": "v6 lite",
    "TPU v4": "v4",
    "TPU v5": "v5",
}


def purpose(project: str, name: str, display: str) -> str:
    """Ordered attribution. The exact production list takes precedence over keyword matches."""
    if project == "dial_moe" and name.startswith("moe_1e23_d5120_bs2048_"):
        return "Spring MoE"
    if project == "marin_moe":
        if name in MOCHI:
            return "Mochi main"
        if name in SNOWBALL:
            return "Snowball main"
        if name.startswith("hero-lce") or (name.startswith("moe_67b") and ("cooldown" in name or "ctxext" in name)):
            return "Context and cooldown"
    s = (display or name).lower().removeprefix("(done) ")
    if re.search(r"lmeval|_eval_cap|eval[-_]logprobs|^eval[-_]|[-_]eval$", s):
        return "Evaluation"
    if re.search(
        r"^e3956|hq-distill|^exp(2199|2262|2339|3490|3897|4307|4420)|(^|[-_])(sft|ot3|ot4|openthoughts|opd|rlvr|rl|dpo|grpo)([-_]|$)",
        s,
    ):
        return "Post-training"
    if project == "delphi-midtraining":
        return "Mid-training"
    if re.search(
        r"olmix|regmix|data_mixture|/dm/|^harrier-(bo|18t)|[-_]mix(prior|ture|25|[-_])|[-_]old-mix|[-_]semantic-pi|^mixing[-_]",
        s,
    ):
        return "Mixture"
    if re.search(r"^dq-iso-warc|^curation[-_]|^dbelay-|^data-belay", s):
        return "Data selection"
    if re.search(r"ladder|scaling[-_]|^isof|^iso-|^mega-sweep|^ref-sweep-(moe|qwen3)|^delphi-.*-iso-", s) or project in {
        "optimizer-scaling",
        "Lr_datasize",
        "BatchSize",
    }:
        return "Scaling"
    if re.search(
        r"^moe_67b|^moe_1e23_apr10|^soak|profil|^canary|^smoke|[-_]mfu|^ra2a|^cudagraph|microbench|^hero-1f1b|^mhep-hero|^moe-hero|[-_]throughput",
        s,
    ):
        return "Systems and launch tests"
    if project in {"dial_moe", "Hyperball", "amuse", "SSO", "MuonHT", "Switch-Optimizer", "belay-wn"}:
        return "Model and optimizer"
    if re.search(
        r"^gb200-d|^qb-abl|^hero-dense-opt|^mhep-d|^nest-moe|^qwen3_.*_(muon|prism)|^mvb-|^belay-|^lc1-|^aug-|^aug2-|^swarm|^grug-|^june_prep|^moe_may|^chunked_perf|^mhep-abl|^qb8033|^mochiko-|^olmoe|^muon|^hacktx|^sparsity|^klsoaph|^soap",
        s,
    ):
        return "Model and optimizer"
    return "Other or unresolved"


def records(folder: Path):
    """Check pagination, unique keys and the published project counts."""
    for path in sorted(folder.glob("*-0000.json")):
        project = path.stem[:-5]
        seen = set()
        cursor = None
        page = 0
        while True:
            result = json.loads((folder / f"{project}-{page:04d}.json").read_bytes())
            assert cursor == result["start"]
            for edge in result["runs"]["edges"]:
                node = edge["node"]
                if node["name"] in seen:
                    raise ValueError(f"Duplicate run in {project}. Check cursor stability.")
                seen.add(node["name"])
                yield project, node
            info = result["runs"]["pageInfo"]
            if not info["hasNextPage"]:
                break
            cursor = info["endCursor"]
            page += 1
        if result["runCount"] != len(seen):
            print("Check advertised vs returned rows before reporting:", project, result["runCount"], len(seen))


def measured(project: str, node: dict):
    """Return a proxy window and weight or the reason this run cannot be priced."""
    summary = json.loads(node["summaryMetrics"] or "{}")
    device = summary.get("throughput/device_kind")
    count = summary.get("num_devices")
    runtime = summary.get("_runtime")
    if not device or device.lower() == "cpu" or not count or count <= 0:
        return "hardware"
    if not runtime or not math.isfinite(runtime) or runtime <= 0:
        return "runtime"
    begin = dt.datetime.fromisoformat(node["createdAt"])
    assert START <= begin < END
    ts = summary.get("_timestamp")
    if ts and math.isfinite(ts) and 0 < ts < 1e11:
        stop = dt.datetime.fromtimestamp(ts, UTC)
    elif node.get("heartbeatAt"):
        stop = dt.datetime.fromisoformat(node["heartbeatAt"])
    else:
        return "clock"
    lifetime = (stop - begin).total_seconds()
    stop = min(stop, END)
    span = (stop - begin).total_seconds()
    if span <= 0:
        return "clock"
    category = purpose(project, node["name"], node["displayName"])
    hw = HARDWARE.get(device, device)
    hours = count * min(runtime, lifetime) * (span / lifetime) / 3600
    return category, hw, count, begin, stop, hours, count * runtime / 3600, count * span / 3600


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    totals = collections.defaultdict(collections.Counter)
    digest = hashlib.sha256()
    with (args.output / "review.csv").open("w") as review:
        writer = csv.writer(review)
        writer.writerow(
            ["project", "run", "category", "hardware", "count", "start", "end", "hours", "raw", "span", "state"]
        )
        for project, node in records(args.folder):
            item = measured(project, node)
            totals["coverage"][project, "all"] += 1
            if isinstance(item, str):
                totals["coverage"][project, item] += 1
                continue
            totals["coverage"][project, "eligible"] += 1
            cat, hw, n, start, end, hours, raw, span = item
            row = [project, node["name"], cat, hw, n, start, end, hours, raw, span, node["state"]]
            digest.update((json.dumps(row, default=str) + "\n").encode())
            writer.writerow(row)
            for key, val in (("hours", hours), ("raw", raw), ("span", span), ("runs", 1)):
                totals[key][cat, hw] += val
            totals["state"][node["state"], hw] += hours
            totals["provenance"][
                "heartbeat" if not json.loads(node["summaryMetrics"]).get("_timestamp") else "metric", hw
            ] += hours
            totals["project"][project, hw] += hours
            # Allocate the clipped runtime across the observed window at a uniform rate.
            day = start
            while day < end:
                bound = min(end, (day + dt.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0))
                amount = hours * ((bound - day) / (end - start))
                totals["months"][day.strftime("%Y-%m"), hw] += amount
                if dt.date(2026, 12, 14) <= day.date() <= dt.date(2026, 12, 20):
                    totals["dec14"][cat, hw] += amount
                day = bound
    assert math.isclose(totals["months"].total(), totals["hours"].total())
    print("Eligible row digest", digest.hexdigest())
    for label, table in totals.items():
        cols = sorted({b for a, b in table})
        with (args.output / f"{label}.csv").open("w") as out:
            writer = csv.writer(out)
            writer.writerow([label, *cols])
            rows = sorted({a for a, b in table})
            for key in rows:
                writer.writerow([key, *[round(table[key, col], 3) for col in cols]])
            writer.writerow(["Total", *[round(sum(table[key, col] for key in rows), 3) for col in cols]])


if __name__ == "__main__":
    main()
