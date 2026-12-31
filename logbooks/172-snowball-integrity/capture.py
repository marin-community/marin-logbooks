# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recover complete first-completion records privately, with a local file receipt."""

import argparse
import hashlib
import json
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

ITEMS = 256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lock", type=Path)
    args = parser.parse_args()
    name, destination, model, job = args.lock.read_text().split()
    assert job.endswith("/" + name) and destination.endswith("/integrity/" + name)
    fs, prefix = filesystem_for(destination)
    paths = fs.find(prefix)
    expected = {"started.json", "algebra.json", "gsm.json"}
    expected.update(f"{i}.{suffix}" for i in range(ITEMS) for suffix in ("claim", "json"))
    names = {path.removeprefix(prefix + "/") for path in paths}
    assert names <= expected
    print(name, "objects", len(names), "of", len(expected), flush=True)
    if names != expected:
        raise SystemExit(1)
    folder = args.lock.parent / name
    folder.mkdir(mode=0o700, exist_ok=True)
    receipt = {}
    for key, data in fs.cat(paths, batch_size=12).items():
        target = folder / Path(key).name
        if target.exists():
            assert data == target.read_bytes()
        else:
            with target.open("xb") as stream:
                stream.write(data)
        receipt[target.name] = hashlib.sha256(data).hexdigest()
    assert set(receipt) == expected
    assert json.loads((folder / "started.json").read_bytes()) == {"job": job, "model": model}
    digest = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    verified = folder.parent / f"practice-{name}.verified"
    if verified.exists():
        assert verified.read_text().strip() == digest
    else:
        with verified.open("x") as stream:
            print(digest, file=stream)


if __name__ == "__main__":
    main()
