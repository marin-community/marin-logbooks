"""Print every Snowball held-out score file under the long-loop experiment prefixes as JSON lines (scratch)."""
import json
import fsspec
fs = fsspec.filesystem("s3")
ROOTS = ["marin-us-east-02a/tmp/ttl=30d/long-loop-436", "marin-us-east-02a/tmp/ttl=30d"]
seen = set()
for root in ROOTS:
    try:
        paths = fs.glob(f"{root}/**/heldout-scores*.json") if root.endswith("436") else fs.glob(f"{root}/*/*/heldout-eval/*/heldout-scores*.json") + fs.glob(f"{root}/*/heldout-eval/*/heldout-scores*.json")
    except Exception as e:  # noqa: BLE001
        print("ERR", root, repr(e)[:200], flush=True)
        continue
    for p in paths:
        if p in seen:
            continue
        seen.add(p)
        try:
            with fs.open(p, "r") as f:
                text = f.read()
            print("FILE " + json.dumps({"path": p, "size": len(text), "data": json.loads(text) if len(text) < 400_000 else None}), flush=True)
        except Exception as e:  # noqa: BLE001
            print("ERR", p, repr(e)[:200], flush=True)
print("DONE", len(seen), flush=True)
