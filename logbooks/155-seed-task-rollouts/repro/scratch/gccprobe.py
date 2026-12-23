import subprocess
import tempfile
from pathlib import Path

import env_repair as repair

work = Path(tempfile.mkdtemp(prefix="gccprobe-"))
layout = work / "oci"
bundle = work / "bundle"
subprocess.run(
    ["skopeo", "--insecure-policy", "copy", "--override-os", "linux", "--override-arch", "amd64",
     "docker://ubuntu:22.04", f"oci:{layout}:base"], check=True)
subprocess.run(["umoci", "unpack", "--image", f"{layout}:base", str(bundle)], check=True)
rootfs = bundle / "rootfs"
repair.prepare_rootfs_devices(rootfs)
import shutil
shutil.copy2("/etc/resolv.conf", rootfs / "etc" / "resolv.conf")
environment = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root", "DEBIAN_FRONTEND": "noninteractive"}


def run(command: str) -> None:
    argv = ["chroot", str(rootfs), "/usr/bin/env", *[f"{k}={v}" for k, v in environment.items()], "/bin/sh", "-c", command]
    result = subprocess.run(argv, capture_output=True, text=True)
    print("CMD", command[:100])
    print("RC", result.returncode)
    print("OUT", result.stdout[-600:])
    print("ERR", result.stderr[-800:])


run("apt-get update -qq && apt-get install -y -qq --no-install-recommends ca-certificates wget tar file >/dev/null && echo apt_ok")
run("wget -O /tmp/gcc.tar.gz 'https://github.com/xpack-dev-tools/gcc-xpack/releases/download/v13.3.0-2/xpack-gcc-13.3.0-2-linux-x64.tar.gz' && ls -l /tmp/gcc.tar.gz && file /tmp/gcc.tar.gz")
run("rm -rf /opt/gcc-13; mkdir -p /opt/gcc-13; tar -xzf /tmp/gcc.tar.gz --strip-components=1 -C /opt/gcc-13; echo tar_rc=$?; ls /opt/gcc-13 | head; ls -l /opt/gcc-13/bin/gcc; /opt/gcc-13/bin/gcc --version | head -1")
