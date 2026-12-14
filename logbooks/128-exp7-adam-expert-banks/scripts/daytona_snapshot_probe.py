import os, uuid
from daytona import Daytona, DaytonaConfig, CreateSnapshotParams, Image, Resources
d = Daytona(DaytonaConfig(api_key=os.environ["DAYTONA_EVAL_API_KEY"], target="us"))
name = f"probe-{uuid.uuid4().hex[:10]}"
img = Image.base("python:3.12-slim").run_commands("echo hi > /tmp/x")
for res in (None, Resources(cpu=4, memory=8, disk=10)):
    try:
        kw = {} if res is None else {"resources": res}
        s = d.snapshot.create(CreateSnapshotParams(name=name + ("r" if res else ""), image=img, **kw), timeout=600)
        print("snapshot OK", res, s.state); d.snapshot.delete(s); print("deleted")
    except Exception as e:
        print("snapshot FAIL", res, type(e).__name__, getattr(e, "status_code", None), str(e)[:400])
