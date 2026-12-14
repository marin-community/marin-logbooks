import asyncio, os
from daytona import AsyncDaytona, DaytonaConfig
from shellbox.backends.daytona.machine import DaytonaMachineFactory, DaytonaImageBuild
from shellbox.image import RegistryImage
from shellbox.machine import MachineSpec, NetworkPolicy

def client():
    return AsyncDaytona(DaytonaConfig(api_key=os.environ["DAYTONA_EVAL_API_KEY"], api_url="https://app.daytona.io/api", target="us"))

async def attempt(label, build, **spec_kw):
    f = DaytonaMachineFactory(client, image_build=build)
    try:
        m = await f.create(MachineSpec(source=RegistryImage("python:3.12-slim"), **spec_kw))
        print(label, "OK", flush=True)
        await m.close()
    except BaseException as e:
        c = e.__cause__ or e
        print(label, "FAIL", type(e).__name__, "<-", type(c).__name__, getattr(c, "status_code", None), str(c)[:400], flush=True)

async def main():
    for b in DaytonaImageBuild:
        await attempt(f"{b.name} allow", b, network=NetworkPolicy.ALLOW)
        await attempt(f"{b.name} allow 4/8/10", b, network=NetworkPolicy.ALLOW, cpus=4, memory_mb=8192, storage_mb=10240)
        await attempt(f"{b.name} deny", b, network=NetworkPolicy.DENY)
asyncio.run(main())
