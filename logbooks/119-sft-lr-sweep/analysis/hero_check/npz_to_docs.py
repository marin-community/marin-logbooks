"""Split the hero held-out 262K rows into documents for the Mix25 ladder scorer (65,536-token context).

Documents over the ladder context are truncated to their first 65,536 tokens and marked with a "|trunc" set suffix.
"""
import json, sys
import numpy as np
z = np.load(sys.argv[1]); out = open(sys.argv[2], "w"); CONTEXT = 65_536
names = sorted({k.rsplit("__", 1)[0] for k in z.keys()})
stats = {}
for name in names:
    tok, lw, seg = z[name + "__tokens"], z[name + "__lw"], z[name + "__seg"]
    setname = name.replace("__", "/")
    n_docs = n_tok = n_trunc = lost = 0
    for r in range(tok.shape[0]):
        valid = seg[r] >= 0
        bounds = np.flatnonzero(np.diff(seg[r])) + 1
        for i, (a, b) in enumerate(zip(np.r_[0, bounds], np.r_[bounds, tok.shape[1]])):
            if not valid[a] or b - a < 2: continue
            ids = tok[r, a:b].tolist(); cap = CONTEXT - (ids[0] != 128000); trunc = len(ids) > cap
            if trunc: lost += len(ids) - cap; ids = ids[:cap]; n_trunc += 1
            out.write(json.dumps({"set": setname + ("|trunc" if trunc else ""), "id": f"{setname}/{r}/{i}", "tokens": len(ids), "weight": 1.0, "input_ids": ids}) + "\n")
            n_docs += 1; n_tok += len(ids)
    stats[setname] = (n_docs, n_tok, n_trunc, lost, float(lw.sum()), int((seg >= 0).sum()), int(seg.min()))
for k, v in stats.items(): print(k, v)
