import subprocess
from pathlib import Path

root = Path("/tmp/procmount-probe")
root.mkdir(parents=True, exist_ok=True)
result = subprocess.run(["mount", "-t", "proc", "proc", str(root)], capture_output=True, text=True)
print("mount rc", result.returncode, result.stderr[-300:])
if result.returncode == 0:
    print("entries", sorted(p.name for p in root.iterdir())[:6])
    unmount = subprocess.run(["umount", str(root)], capture_output=True, text=True)
    print("umount rc", unmount.returncode, unmount.stderr[-200:])
