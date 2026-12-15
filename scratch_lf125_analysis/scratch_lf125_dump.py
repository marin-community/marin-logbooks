"""Dump per-run, per-set-family losses for #125 ladder scores (Mochiko and Snowflake) as JSON lines."""
import collections, csv, json, re
import fsspec
fs = fsspec.filesystem("s3")
ROOT = "s3://marin-us-east-02a/marin/experiments"
def losses(path):
    agg = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    with fs.open(path, "r") as f:
        for row in csv.DictReader(f):
            fam = row["set"].split("/")[0]
            a = agg[fam]; a[0] += float(row["nll"]); a[1] += float(row["tokens"])
            a[2] += float(row.get("assistant_nll") or 0); a[3] += float(row.get("assistant_tokens") or 0)
            a2 = agg[row["set"]]; a2[0] += float(row["nll"]); a2[1] += float(row["tokens"])
    return {k: {"loss": v[0] / v[1], "tokens": v[1], **({"asst_loss": v[2] / v[3]} if v[3] else {})} for k, v in agg.items() if v[1]}
def emit(**kw): print("ROW " + json.dumps(kw), flush=True)
for w in (512, 768, 1024, 1536):
    emit(family="mochiko", kind="base", width=w, sets=losses(f"{ROOT}/mix25-lr-sweep/loss-eval-levanter/h_d{w}_base.csv"))
for p in fs.ls(f"{ROOT}/ladder-forecast-125/loss-eval"):
    m = re.search(r"/(m\d+f?)-d(\d+)-u(\d+)-s(\d)(-v2|-v3)?\.csv$", p)
    if m:
        emit(family="mochiko", kind="run", recipe=m.group(1), width=int(m.group(2)), updates=int(m.group(3)), seed=int(m.group(4)), gen={"-v2": "exact", "-v3": "v3"}.get(m.group(5), "old"), sets=losses("s3://" + p))
for p in fs.ls(f"{ROOT}/ladder-forecast-125/loss-eval-snowflake"):
    name = p.rsplit("/", 1)[1]
    if m := re.match(r"base-d(\d+)-cap1\.csv$", name):
        emit(family="snowflake", kind="base", width=int(m.group(1)), sets=losses("s3://" + p))
    elif m := re.match(r"s(\d+)-d(\d+)-(u|ex|sb|xu)(\d+)-s(\d)(-v3|-v4)?\.csv$", name):
        # ex = the large run's row count on this rung, in 4-sequence updates at a rate scaled for the update size;
        # sb = ex reading the large run's own rows; xu = sb with the large run's own update size and rate.
        gen = m.group(3) if m.group(3) in ("ex", "sb", "xu") else {"-v3": "v3", "-v4": "v4"}.get(m.group(6), "exact")
        emit(family="snowflake", kind="run", recipe=f"s{m.group(1)}", width=int(m.group(2)), updates=int(m.group(4)), seed=int(m.group(5)), gen=gen, sets=losses("s3://" + p))
# Mochiko rungs trained and scored at 262K: base checkpoints, and runs reading a Mochi pilot's rows (mp).
for p in fs.ls(f"{ROOT}/ladder-forecast-125/loss-eval-mochiko262"):
    name = p.rsplit("/", 1)[1]
    if m := re.match(r"base-d(\d+)\.csv$", name):
        emit(family="mochiko262", kind="base", width=int(m.group(1)), sets=losses("s3://" + p))
    elif m := re.match(r"(m\d+)-d(\d+)-mp(\d+)-s(\d)\.csv$", name):
        emit(family="mochiko262", kind="run", recipe=m.group(1), width=int(m.group(2)), updates=int(m.group(3)), seed=int(m.group(4)), gen="mp", sets=losses("s3://" + p))
print("DONE", flush=True)
