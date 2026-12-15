"""List a few storage prefixes for the #125 ladder study (scratch)."""
import sys
import fsspec
fs = fsspec.filesystem("s3")
for path in sys.argv[1:]:
    try:
        items = fs.ls(path, detail=False)
        print("LS", path, len(items), [i.rsplit("/", 1)[1] for i in items[:12]], flush=True)
    except Exception as e:  # noqa: BLE001
        print("LS", path, "ERR", repr(e)[:160], flush=True)
print("DONE", flush=True)
