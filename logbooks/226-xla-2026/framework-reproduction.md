# JAX and PyTorch on XLA, 2025 through December 30, 2026

[Logbook #226](https://github.com/marin-community/marin-logbooks/issues/226) compares public development activity, package availability and benchmark evidence. Run these blocks from the same scratch directory. Python 3.12 and Git 2.43 suffice. No model weights, GitHub credentials or accelerators are needed.

## Inputs

The tips below freeze the history visible at the original review cutoff. The JAX repository includes work for multiple devices. The old PyTorch/XLA project and the new TorchTPU backend are separate projects. Repository counts include dependencies, CI, reverted changes and tests. They exclude the rest of PyTorch. The 2026 TorchTPU history includes work before its open-source announcement. The common window starts at the first UTC midnight after the October 20 announcement.

```bash
git clone --bare --filter=blob:none --single-branch --no-tags --shallow-since=2024-12-23 https://github.com/openxla/xla.git xla.git
git clone --bare --filter=blob:none --single-branch --no-tags --shallow-since=2024-12-23 https://github.com/jax-ml/jax.git jax.git
git clone --bare --filter=blob:none --single-branch --no-tags --shallow-since=2024-12-23 https://github.com/pytorch/xla.git ptx.git
git clone --bare --filter=blob:none --single-branch --no-tags --shallow-since=2024-12-23 https://github.com/google-pytorch/torch_tpu.git native.git
for pkg in jax torch-xla torch-tpu; do
    curl -fsSL "https://pypi.org/pypi/$pkg/json" -o "$pkg.pypi.json"
done
```

## Calculation

Count non-merge commits by UTC committer time and numeric package versions by first upload. Omit nightly and prerelease suffixes and the yanked 919-byte TorchTPU 0.0.0 placeholder. Patch versions count. PyPI metadata can change after the snapshot.

For the two active projects, match standardized XLA update subjects and deduplicate by the referenced XLA SHA. Compare the first time each repository records a given SHA during the common window. This measures visible dependency updates. Handwritten changes may be missed. A common source dependency cannot establish which compiler a binary uses, how it is configured, or when a capability reaches a workload.

```bash
uv run --no-project python - <<'PY'
import json
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

def utc(epoch):
    return datetime.fromtimestamp(int(epoch), UTC)

def log(repo, tip):
    rows = subprocess.check_output([
        "git", "-C", repo + ".git", "log", "--no-merges", "--full-history",
        "--since-as-filter=2025-01-01T00:00:00Z", "--format=%H%x09%ct%x09%s", tip,
    ], text=True)
    for line in rows.splitlines():
        sha, epoch, subject = line.split("\t", 2)
        if "2025-01-01" <= utc(epoch).isoformat()[:10] and utc(epoch) <= end:
            yield sha, utc(epoch), subject

end = datetime.fromisoformat("2026-12-30T14:15:04Z")
after = datetime.fromisoformat("2026-10-21T00:00:00Z")
xla = {sha: t for sha, t, _ in log("xla", "7f1d7af53c603921137cf562329e298508413463")}
projects = [
    ("jax", "77f05ac92fc2836a6f875b730b9e38cfe9097ca4", "jax"),
    ("ptx", "1e110020e22b2c342a083c64fbc376f333fd1fbf", "torch-xla"),
    ("native", "a178ed5d35d2e6fada086dcd065a26f75e39052e", "torch-tpu"),
]
marker = re.compile(r"^Update XLA dependency to use revision https?://github\.com/openxla/xla/commit/([0-9a-f]{40})")
updates = {}
for repo, tip, package in projects:
    commits = list(log(repo, tip))
    assert len({sha for sha, _, _ in commits}) == len(commits)
    recent = [(t, subject) for _, t, subject in commits if t >= after]
    print(repo, "UTC years", Counter(t.year for _, t, _ in commits), "since Oct 21", len(recent))
    first = {}
    rolls = 0
    for t, subject in recent:
        match = marker.match(subject)
        if match:
            rolls += 1
            key = match[1]
            first[key] = min(t, first.get(key, t))
    updates[repo] = first
    if first:
        hours = [(t - xla[sha]).total_seconds() / 3600 for sha, t in first.items()]
        print("rolls, distinct, median hours from XLA commit", rolls, len(first), median(hours))

    versions = []
    for v, files in json.loads(Path(package + ".pypi.json").read_text())["releases"].items():
        if re.fullmatch(r"[0-9]+(\.[0-9]+){1,3}", v) and files:
            upload = min(datetime.fromisoformat(f["upload_time_iso_8601"]) for f in files)
            if 2025 <= upload.year and upload <= end and v != "0.0.0":
                versions.append((upload.date().isoformat(), v))
    print(package, Counter(d[:4] for d, _ in versions), sorted(versions))

common = updates["native"].keys() & updates["jax"].keys()
diff = [(updates["native"][sha] - updates["jax"][sha]).total_seconds() / 3600 for sha in common]
print("same XLA SHA, within 24 h, median absolute hours apart",
      len(diff), sum(abs(h) <= 24 for h in diff), median(map(abs, diff)))
print("TorchTitan/MaxText, 8-slice/1-slice per core", 1828 / 1937, 2104 / 2236)
PY
```

The last two ratios come from the [TorchTPU paper, version 5, pp. 16–17](https://arxiv.org/pdf/2610.24161v5#page=16). The first compares the authors’ Qwen3-235B throughput numbers on 64 TPU v7 chips. The second uses Table VI’s tokens per second per TensorCore for the 8,192- and 1,024-chip TorchTitan runs. Only the first has a JAX denominator.
