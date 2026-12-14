import wandb, json, re
api = wandb.Api(timeout=120)
runs = {"adam": "marin-community/marin-rl/a7ba0b991331", "muonh": "marin-community/marin-rl/ae2c7734c882"}
out = {}
for arm, path in runs.items():
    r = api.run(path)
    ks = [k for k in r.summary.keys()]
    top = sorted(k for k in ks if re.fullmatch(r"eval/[^/]+", k))
    per = sorted(k for k in ks if re.fullmatch(r"eval/[^/]+/pass_at_1", k))
    tr = sorted(k for k in ks if re.search(r"(reward|pass_at_1|avg_score)", k) and not k.startswith("eval/") and k.count("/") <= 1)
    if arm == "adam": print("top:", top, "\nper:", per, "\ntrain:", tr[:20])
    keys = top + per + tr[:6]
    rows = {}
    for k in keys:
        rows[k] = [(x["_step"], x[k]) for x in r.scan_history(keys=["_step", k]) if x.get(k) is not None]
    out[arm] = rows
json.dump(out, open("rl_hist.json", "w"))
for arm in out:
    for k in out[arm]:
        v = out[arm][k]
        if k.startswith("eval/") and v: print(arm, k, "n", len(v), "first", (v[0][0], round(v[0][1],3)), "last", (v[-1][0], round(v[-1][1],3)), "max", round(max(x[1] for x in v),3))
