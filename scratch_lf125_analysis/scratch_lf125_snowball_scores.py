"""Print every Snowball pilot held-out score file under the long-loop prefixes as JSON lines, and keep a copy (scratch).

The pilots' files sit under a 30-day prefix, so each one is also copied to the study's own prefix.
"""
import json
import fsspec
fs = fsspec.filesystem("s3")
ROOTS = ["marin-us-east-02a/tmp/ttl=30d/long-loop-436", "marin-rno2a/tmp/ttl=30d/long-loop-436"]
KEEP = "marin-us-east-02a/marin/experiments/ladder-forecast-125/snowball-heldout-scores"
seen = set()
for root in ROOTS:
    patterns = [f"{root}/" + "*/" * depth + "heldout-eval/*/heldout-scores*.json" for depth in range(0, 4)]
    # Later screens wrote one score file per arm under a task prefix beside the long-loop prefix.
    parent = root.rsplit("/", 1)[0]
    patterns += [f"{parent}/task-*/" + "*/" * depth + "eval/heldout-scores*.json" for depth in range(0, 3)]
    patterns += [f"{parent}/task-*/" + "*/" * depth + "heldout-eval/*/heldout-scores*.json" for depth in range(0, 3)]
    paths = []
    for pattern in patterns:
        try:
            paths += fs.glob(pattern)
        except Exception as e:  # noqa: BLE001
            print("ERR", pattern, repr(e)[:200], flush=True)
    for p in sorted(set(paths)):
        if p in seen:
            continue
        seen.add(p)
        try:
            with fs.open(p, "r") as f:
                text = f.read()
            with fs.open(f"{KEEP}/{p}", "w") as f:
                f.write(text)
            print("FILE " + json.dumps({"path": p, "size": len(text), "data": json.loads(text) if len(text) < 400_000 else None}), flush=True)
        except Exception as e:  # noqa: BLE001
            print("ERR", p, repr(e)[:200], flush=True)
print("DONE", len(seen), flush=True)
