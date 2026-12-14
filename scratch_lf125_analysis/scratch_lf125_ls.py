import fsspec
fs = fsspec.filesystem("s3")
def show(d, n=10):
    try:
        ls = fs.ls(d, detail=True, refresh=True)
        print("LS", d, len(ls), [(x["name"].rsplit("/", 1)[1], str(x.get("LastModified", ""))[:10]) for x in ls[:n]])
        return ls
    except Exception as e:
        print("LS", d, "ERR", type(e).__name__, str(e)[:100]); return []
for d in ["s3://marin-rno2a/marin/datakit/store", "s3://marin-rno2a/marin/datakit/levanter-store", "s3://marin-us-east-02a/marin/datakit/levanter-store",
          "s3://marin-us-east-02a/marin/datakit/store_0829cf8d", "s3://marin-us-east-02a/marin/datakit/store_515ff4aa", "s3://marin-us-east-02a/marin/datakit/store/harrier-all-sources-k40-q5-fuzzy-dedup",
          "s3://marin-us-east-02a/marin/grug-sft/sft-pipe-repro/replay"]:
    for x in show(d)[:3]:
        if x["type"] == "directory": show("s3://" + x["name"], 6)
# Any prefix anywhere that still has the Harrier cluster=/quality= layout
for b in ("marin-us-east-02a", "marin-rno2a", "marin-us-east-08a"):
    try:
        hits = fs.glob(f"s3://{b}/marin/datakit/*/cluster=0")
        print("LS glob", b, hits[:10])
    except Exception as e:
        print("LS glob", b, "ERR", str(e)[:80])
