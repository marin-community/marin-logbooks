import subprocess
import tempfile
from pathlib import Path

import env_repair as repair

work = Path(tempfile.mkdtemp(prefix="rustprobe-"))
layout = work / "oci"
bundle = work / "bundle"
subprocess.run(
    [
        "skopeo",
        "--insecure-policy",
        "copy",
        "--override-os",
        "linux",
        "--override-arch",
        "amd64",
        "docker://rust:1.97.1-bookworm",
        f"oci:{layout}:base",
    ],
    check=True,
)
subprocess.run(["umoci", "unpack", "--image", f"{layout}:base", str(bundle)], check=True)
rootfs = bundle / "rootfs"
repair.prepare_rootfs_devices(rootfs)
environment = {
    "PATH": "/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/workspace",
    "RUSTUP_HOME": "/usr/local/rustup",
    "CARGO_HOME": "/usr/local/cargo",
    "RUSTUP_TOOLCHAIN": "1.97.1",
}
commands = [
    "rustup component add llvm-tools-preview --toolchain 1.97.1; echo rc=$?",
    'RUST_SYSROOT="$(rustc --print sysroot)"; echo sysroot=$RUST_SYSROOT; RUST_HOST="$(rustc -vV | sed -n \'s/^host: //p\')"; echo host=$RUST_HOST; ls "$RUST_SYSROOT/lib/rustlib/$RUST_HOST/bin/" 2>&1 | head; test -x "$RUST_SYSROOT/lib/rustlib/$RUST_HOST/bin/llvm-profdata"; echo test_rc=$?',
    "rustc --version; cargo --version; rustup show active-toolchain",
]
for command in commands:
    argv = ["chroot", str(rootfs), "/usr/bin/env", *[f"{k}={v}" for k, v in environment.items()]]
    argv.extend(["/bin/sh", "-c", command])
    result = subprocess.run(argv, capture_output=True, text=True)
    print("CMD", command[:120])
    print("RC", result.returncode)
    print("OUT", result.stdout[-1500:])
    print("ERR", result.stderr[-1500:])
