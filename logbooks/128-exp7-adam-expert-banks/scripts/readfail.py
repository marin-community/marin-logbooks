import sys, json, collections
from rigging.filesystem.s3_compat import configure_coreweave_s3; configure_coreweave_s3()
from finestore.reader import ReadView
v = ReadView(sys.argv[1])
names = [n for n in v.keys("blobs")] if hasattr(v, "keys") else []
print("blobs", len(names))
c = collections.Counter()
for k in list(names)[:60]:
    name = k[0] if isinstance(k, tuple) else k
    b = v.read_blob(name)
    if not b: continue
    try: j = json.loads(b)
    except Exception: continue
    f = j.get("failure")
    if f: c[json.dumps(f, sort_keys=True)[:500]] += 1
for k, n in c.most_common(5): print(n, k)
