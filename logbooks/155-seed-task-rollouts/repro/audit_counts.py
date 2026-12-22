import json
import fsspec

fs, root = fsspec.core.url_to_fs("s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2")
m = json.loads(fs.cat_file(f"{root}/manifest.json"))
print(f"Total manifest entries: {len(m)}")
total_kept = 0
need_raise = []
for r in m:
    tot = int(r.get("total", 0) or 0)
    kept = int(r.get("kept", 0) or 0)
    total_kept += kept
    slug = r.get("slug", "?")
    src = r.get("source", "?")
    target = 50000 if "ricardo" in slug.lower() or "deepseek-synthetic" in str(r.get("hf_repo", "")).lower() else min(5000, tot) if tot > 0 else 5000
    if kept < target:
        need_raise.append((slug, src, kept, tot, target))
    if kept < 5000 or target == 50000:
        print(f"  {slug:60s} kept={kept:6d} total={tot:8d} target={target:6d} src={src}")
print(f"\nCurrent sum(kept) = {total_kept}")
print(f"Sources strictly needing raise (kept < target): {len(need_raise)}")
for x in need_raise:
    print("  RAISE:", x)
