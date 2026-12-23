import os
import stat
import subprocess
import tempfile
from pathlib import Path

base = "docker.io/library/rust:1.97.1-bookworm"
work = Path(tempfile.mkdtemp(prefix="devprobe-"))
layout = work / "oci"
bundle = work / "bundle"
subprocess.run(
    ["skopeo", "--insecure-policy", "copy", "--override-os", "linux", "--override-arch", "amd64", f"docker://{base}", f"oci:{layout}:base"],
    check=True,
)
subprocess.run(["umoci", "unpack", "--image", f"{layout}:base", str(bundle)], check=True)
rootfs = bundle / "rootfs"
directory = rootfs / "dev"
target = directory / "null"
print("before", target.exists(), target.is_symlink(), oct(target.lstat().st_mode) if target.exists() or target.is_symlink() else "-")
directory.mkdir(parents=True, exist_ok=True)
try:
    if target.exists() or target.is_symlink():
        target.unlink()
    os.mknod(target, stat.S_IFCHR | 0o666, os.makedev(1, 3))
    print("mknod ok")
    with target.open("wb"):
        pass
    print("root write ok")
except OSError as error:
    print("mknod/write failed", repr(error))
    if target.exists() or target.is_symlink():
        target.unlink()
    target.write_bytes(b"")
    os.chmod(target, 0o666)
    print("regular fallback")
print("after", target.exists(), oct(target.lstat().st_mode))
result = subprocess.run(
    ["chroot", str(rootfs), "/bin/sh", "-c", "id; ls -l /dev/null; echo hi > /dev/null; echo rc=$?; su nobody -s /bin/sh -c 'echo x > /dev/null; echo nrc=$?' 2>&1 | tail -1"],
    capture_output=True,
    text=True,
)
print("rc", result.returncode)
print(result.stdout[-800:])
print(result.stderr[-400:])
