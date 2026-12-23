import fsspec

try:
    from rigging.filesystem.buckets import filesystem_for

    fs, path = filesystem_for("s3://marin-us-east-02a/marin/users/benfeuer/seedtasks/env-repair-probe/")
    fs.mkdirs(path, exist_ok=True)
    with fs.open(path + "marker.txt", "wb") as handle:
        handle.write(b"ok\n")
    print("rigging ok", path)
    print("exists", fs.exists(path + "marker.txt"))
except Exception as error:
    print("rigging failed", repr(error)[:400])

fs2, path2 = fsspec.core.url_to_fs("s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/")
try:
    print("rno2a listing", len(fs2.ls(path2)) if False else "skipped")
except Exception as error:
    print("rno2a failed", repr(error)[:200])
