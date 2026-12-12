import tempfile, traceback, pathlib
from rigging.secrets import get_secret
from daytona import Daytona, DaytonaConfig, CreateSandboxFromSnapshotParams, CreateSandboxFromImageParams, Image, Resources

d = Daytona(DaytonaConfig(api_key=get_secret("DAYTONA_EVAL_API_KEY"), api_url="https://app.daytona.io/api", target="us"))

def attempt(label, fn):
    try:
        s = fn()
        print(f"PROBE {label}: OK state={s.state}", flush=True)
        print(f"PROBE {label}: exec={s.process.exec('echo ok').result.strip()}", flush=True)
        d.delete(s)
    except Exception as e:
        print(f"PROBE {label}: FAIL {type(e).__name__} status={getattr(e, 'status_code', None)} {str(e)[:600]}", flush=True)
        traceback.print_exc()

attempt("snapshot", lambda: d.create(CreateSandboxFromSnapshotParams(snapshot="daytonaio/sandbox:0.11.0", auto_stop_interval=5), timeout=300))
attempt("image", lambda: d.create(CreateSandboxFromImageParams(image="python:3.12-slim", resources=Resources(cpu=1, memory=1, disk=3), auto_stop_interval=5), timeout=600))
ctx = pathlib.Path(tempfile.mkdtemp()) / "hello.txt"
ctx.write_text("hello")
img = Image.debian_slim("3.12").add_local_file(str(ctx), "/tmp/hello.txt")
attempt("declarative", lambda: d.create(CreateSandboxFromImageParams(image=img, resources=Resources(cpu=1, memory=1, disk=3), auto_stop_interval=5), timeout=900))
