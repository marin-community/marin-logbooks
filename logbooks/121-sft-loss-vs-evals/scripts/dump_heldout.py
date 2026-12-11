"""Materialize the held-out SFT validation sequences exactly as the trainer's tagged evaluator sees them."""
import json, sys, asyncio
import numpy as np
import draccus, haliax as hax
from rigging.filesystem.s3_compat import configure_coreweave_s3
configure_coreweave_s3()
from levanter.data.text.datasets import LmDataConfig

cfg_path, seq_len, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cfg = draccus.decode(LmDataConfig, json.load(open(cfg_path)))
pos = hax.Axis("position", seq_len)
sets = cfg.tagged_eval_sets(pos)
arrays = {}
meta = {}
for ds, tags in sets:
    name = tags[-1]
    n = asyncio.run(ds.async_len())
    exs = asyncio.run(ds.get_batch(list(range(n))))
    toks = np.stack([np.asarray(e.tokens.array) for e in exs]).astype(np.int32)
    lw = np.stack([np.asarray(e.loss_weight.array) for e in exs]).astype(np.float32)
    seg = np.stack([np.asarray(e.attn_mask.segment_ids[0].array if isinstance(e.attn_mask.segment_ids, tuple) else e.attn_mask.segment_ids.array) for e in exs]).astype(np.int32)
    key = name.replace("/", "__")
    arrays[key + "__tokens"], arrays[key + "__lw"], arrays[key + "__seg"] = toks, lw, seg
    meta[name] = dict(tags=tags, n=int(n), weight=float(lw.sum()), nonpad=int((seg >= 0).sum()))
    print(name, meta[name], flush=True)
np.savez_compressed(out, **arrays)
json.dump(meta, open(out + ".meta.json", "w"), indent=1)
