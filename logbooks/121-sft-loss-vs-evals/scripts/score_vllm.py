"""Score the held-out SFT validation sequences against a served vLLM model.

Each packed sequence is split into its documents (segment ids); every document is sent as a
token-id prompt with prompt_logprobs=0, and the per-position NLL is weighted by the trainer's
loss_weight. Loss weight at position i applies to predicting token i+1, as in Levanter's
next_token_loss. Writes per-set and per-tag (sft, replay) micro-averaged losses.

usage: score_vllm.py <base_url ending in /v1> <model name> <npz path> <meta json> <out json> [concurrency]
"""

import io
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import fsspec
import numpy as np
import requests

base, model, npz_path, meta_path, out_path = sys.argv[1:6]
conc = int(sys.argv[6]) if len(sys.argv) > 6 else 8

with fsspec.open(npz_path, "rb") as f:
    arrays = np.load(io.BytesIO(f.read()))
with fsspec.open(meta_path, "r") as f:
    meta = json.load(f)

docs = []  # (set name, token ids, loss weights)
only = os.environ.get("SETS_PREFIX", "")
meta = {n: m for n, m in meta.items() if n.startswith(only)}
for name in meta:
    key = name.replace("/", "__")
    toks, lw, seg = arrays[key + "__tokens"], arrays[key + "__lw"], arrays[key + "__seg"]
    for r in range(toks.shape[0]):
        s = seg[r]
        for sid in np.unique(s):
            if sid < 0:
                continue
            idx = np.nonzero(s == sid)[0]
            assert np.all(np.diff(idx) == 1), "segment not contiguous"
            t, w = toks[r, idx], lw[r, idx]
            if w[:-1].sum() == 0:
                continue
            docs.append((name, t.tolist(), w.astype(np.float64)))
docs.sort(key=lambda d: -len(d[1]))
print(f"{len(docs)} documents, {sum(len(d[1]) for d in docs)} tokens", flush=True)

session = requests.Session()
# Iris proxy capability URLs also need a Cloudflare Access token (cloudflared access token -app=https://iris.oa.dev).
if os.environ.get("CF_ACCESS_TOKEN"):
    session.headers["cf-access-token"] = os.environ["CF_ACCESS_TOKEN"]


def score(doc):
    name, toks, w = doc
    body = {"model": model, "prompt": toks, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0}
    for attempt in range(6):
        try:
            r = session.post(base + "/completions", json=body, timeout=1800)
            r.raise_for_status()
            plp = r.json()["choices"][0]["prompt_logprobs"]
            break
        except Exception as e:  # noqa: BLE001 - retry transient proxy/server errors, then re-raise
            if attempt == 5:
                raise
            print("retry", len(toks), repr(e)[:200], flush=True)
            time.sleep(20 * (attempt + 1))
    assert len(plp) == len(toks), (len(plp), len(toks))
    nll = 0.0
    weight = 0.0
    for i in range(len(toks) - 1):
        if w[i] == 0:
            continue
        entry = plp[i + 1]
        lp = entry[str(toks[i + 1])]["logprob"]
        nll -= w[i] * lp
        weight += w[i]
    return name, nll, weight, float(w[-1])


totals = {n: [0.0, 0.0] for n in meta}
dropped = 0.0
t0 = time.time()
with ThreadPoolExecutor(conc) as ex:
    for k, (name, nll, weight, tail) in enumerate(ex.map(score, docs)):
        totals[name][0] += nll
        totals[name][1] += weight
        dropped += tail
        if k % 25 == 0:
            print(f"{k + 1}/{len(docs)} docs, {time.time() - t0:.0f}s", flush=True)

result = {"model": model, "sets": {}, "tags": {}, "dropped_tail_weight": dropped}
tag_tot = {}
for name, (nll, weight) in totals.items():
    result["sets"][name] = {"loss": nll / weight if weight else math.nan, "weight": weight, "trainer_weight": meta[name]["weight"]}
    for tag in meta[name]["tags"][:-1]:
        tag_tot.setdefault(tag, [0.0, 0.0])
        tag_tot[tag][0] += nll
        tag_tot[tag][1] += weight
result["tags"] = {t: v[0] / v[1] for t, v in tag_tot.items()}
with fsspec.open(out_path, "w") as f:
    json.dump(result, f, indent=1)
print(json.dumps(result["tags"]), flush=True)
