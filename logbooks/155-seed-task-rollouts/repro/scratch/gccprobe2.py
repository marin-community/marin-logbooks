import shutil
import subprocess
import tempfile
from pathlib import Path

import env_repair as repair

work = Path(tempfile.mkdtemp(prefix="gccprobe2-"))
layout = work / "oci"
bundle = work / "bundle"
subprocess.run(
    ["skopeo", "--insecure-policy", "copy", "--override-os", "linux", "--override-arch", "amd64",
     "docker://ubuntu:22.04", f"oci:{layout}:base"], check=True)
subprocess.run(["umoci", "unpack", "--image", f"{layout}:base", str(bundle)], check=True)
rootfs = bundle / "rootfs"
repair.prepare_rootfs_devices(rootfs)
shutil.copy2("/etc/resolv.conf", rootfs / "etc" / "resolv.conf")
environment = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root", "DEBIAN_FRONTEND": "noninteractive"}


def run(command: str) -> None:
    argv = ["chroot", str(rootfs), "/usr/bin/env", *[f"{k}={v}" for k, v in environment.items()], "/bin/sh", "-c", command]
    result = subprocess.run(argv, capture_output=True, text=True)
    print("CMD", command[:80], "RC", result.returncode)
    print("OUT", result.stdout[-700:])
    print("ERR", result.stderr[-400:])


run("apt-get update -qq && apt-get install -y -qq --no-install-recommends ca-certificates wget tar file >/dev/null 2>&1; echo done")
run("wget -q -O /tmp/gcc.tar.gz 'https://github.com/xpack-dev-tools/gcc-xpack/releases/download/v13.3.0-2/xpack-gcc-13.3.0-2-linux-x64.tar.gz'; rm -rf /opt/gcc-13; mkdir -p /opt/gcc-13; tar -xzf /tmp/gcc.tar.gz --strip-components=1 -C /opt/gcc-13; ls /opt/gcc-13/lib | grep -i iconv | head; echo ---; ls -l /opt/gcc-13/bin/gcc; ldd /opt/gcc-13/bin/gcc | head -8")
run("LD_LIBRARY_PATH=/opt/gcc-13/lib /opt/gcc-13/bin/gcc --version | head -1; echo rc=$?")
