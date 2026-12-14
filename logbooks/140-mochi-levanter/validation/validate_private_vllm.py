# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only integrity checks with a synthetic local wheel. No network or model access."""

import hashlib
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from .private_vllm import PINS, VERSION, install, requirement

ENTRY = Path(__file__).with_name("private_vllm.py")


def build(directory):
    dist = f"vllm-{VERSION}.dist-info"
    wheel = directory / f"vllm-{VERSION}-py3-none-any.whl"
    files = {
        f"{dist}/METADATA": f"Metadata-Version: 2.1\nName: vllm\nVersion: {VERSION}\n",
        f"{dist}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{dist}/entry_points.txt": "[console_scripts]\nvllm = vllm:main\n",
        "vllm/__init__.py": "def main(): print('private entry point')\n",
        **{f"vllm/{name}": "# expected\n" for name in PINS},
    }
    files[f"{dist}/RECORD"] = "".join(f"{key},,\n" for key in [*files, f"{dist}/RECORD"])
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    return f"vllm @ {wheel.as_uri()} --hash=sha256:{digest}\n"


def exercise(root):
    original, target, corrupt = (root / key for key in ("old", "private", "corrupt"))
    for directory in (original, target, corrupt):
        directory.mkdir()
    spec = build(root)
    try:
        install(corrupt, spec.split("--hash")[0] + "--hash=sha256:" + "0" * 64 + "\n")
    except subprocess.CalledProcessError:
        pass
    else:
        raise AssertionError("Wheel digest mismatch accepted")
    install(original, spec)
    old_model = original / "vllm/model_executor/models/grugmoe.py"
    old_model.write_text("# differs\n")
    install(target, spec)

    def audit(paths, phase="after"):
        code = (
            "import sys,runpy,hashlib,pathlib;"
            "pin=runpy.run_path(sys.argv[1]);"
            "pin['PINS'].update(dict.fromkeys(pin['PINS'], hashlib.sha256(b'# expected\\n').hexdigest()));"
            "pin['inspect_install'](sys.argv[2],pathlib.Path(sys.argv[3]))"
        )
        return subprocess.run(
            [sys.executable, "-P", "-B", "-c", code, str(ENTRY), phase, str(target)],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths))},
            text=True,
            capture_output=True,
            check=False,
        )

    stale = audit([original], "before")
    assert stale.returncode == 0 and hashlib.sha256(old_model.read_bytes()).hexdigest() in stale.stdout
    fresh = audit([target, original])
    assert fresh.returncode == 0 and "VLLM_PIN" in fresh.stdout, fresh.stderr
    old_model.write_text("# expected\n")
    shadow = audit([original, target])
    old_model.write_text("# differs\n")
    assert shadow.returncode != 0 and "VLLM_PIN" not in shadow.stdout
    pilot = subprocess.check_output(
        [sys.executable, "-P", "-B", str(target / "bin/vllm"), "serve"],
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(target), str(original)))},
        text=True,
    )
    assert pilot.strip() == "private entry point"
    for name in PINS:
        path = target / "vllm" / name
        path.write_text("# differs\n")
        altered = audit([target, original])
        assert altered.returncode != 0 and "VLLM_PIN" not in altered.stdout
        path.write_text("# expected\n")
    assert old_model.read_text() == "# differs\n"


if __name__ == "__main__":
    requirement(Path("vendor/skyrl/uv.lock"))
    with tempfile.TemporaryDirectory() as temporary:
        exercise(Path(temporary))
    print("Private entry point passed, old package unchanged, shadowed imports and bad wheel/model/API hashes rejected")
