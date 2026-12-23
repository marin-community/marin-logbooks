import subprocess
import tempfile
from pathlib import Path

work = Path(tempfile.mkdtemp(prefix="dnsprobe-"))
layout = work / "oci"
bundle = work / "bundle"
subprocess.run(
    ["skopeo", "--insecure-policy", "copy", "--override-os", "linux", "--override-arch", "amd64",
     "docker://ubuntu:22.04", f"oci:{layout}:base"], check=True)
subprocess.run(["umoci", "unpack", "--image", f"{layout}:base", str(bundle)], check=True)
rootfs = bundle / "rootfs"
host = Path("/etc/resolv.conf").read_text() if Path("/etc/resolv.conf").exists() else ""
print("host resolv lines", len(host.splitlines()))
resolv = rootfs / "etc" / "resolv.conf"
resolv.parent.mkdir(parents=True, exist_ok=True)
extra = "\n".join(line for line in host.splitlines() if line.strip())
resolv.write_text(extra + "\nnameserver 1.1.1.1\nnameserver 8.8.8.8\n")
environment = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root", "DEBIAN_FRONTEND": "noninteractive"}
for command in (
    "cat /etc/resolv.conf | grep -c nameserver",
    "getent hosts archive.ubuntu.com || echo getent_failed",
    "apt-get update -qq 2>&1 | tail -3; echo apt_rc=$?",
):
    argv = ["chroot", str(rootfs), "/usr/bin/env", *[f"{k}={v}" for k, v in environment.items()], "/bin/sh", "-c", command]
    result = subprocess.run(argv, capture_output=True, text=True)
    print("CMD", command[:70], "RC", result.returncode)
    print("OUT", result.stdout[-500:])
    print("ERR", result.stderr[-500:])
