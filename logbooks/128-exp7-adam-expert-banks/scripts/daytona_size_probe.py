import os
from daytona import Daytona, DaytonaConfig, CreateSandboxFromImageParams, Resources
d = Daytona(DaytonaConfig(api_key=os.environ["DAYTONA_EVAL_API_KEY"], target="us"))
for cpu, mem, disk in [(2, 4, 10), (4, 8, 20), (4, 16, 10)]:
    try:
        s = d.create(CreateSandboxFromImageParams(image="python:3.12-slim", resources=Resources(cpu=cpu, memory=mem, disk=disk), auto_stop_interval=5), timeout=300)
        print(cpu, mem, disk, "OK", s.state); d.delete(s)
    except Exception as e:
        print(cpu, mem, disk, type(e).__name__, getattr(e, "status_code", None), str(e)[:250])
