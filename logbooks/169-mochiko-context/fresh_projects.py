# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build private paired Python panels from a pinned collection of GitHub snapshots.

Draw one file per owner and project in seeded order. Given the other source
files in the same snapshot and the chosen file's prefix, score its next 240
Marin tokens. The two lengths share continuation bytes and all shorter views.
The source metadata is ODC-By. Keep the panels and attribution manifest private.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import stat
import zipfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoSibling
from packaging.utils import canonicalize_name
from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

from . import package_code, project_code
from .corpus import CONTINUATION, SEED, TOKENIZER_REVISION, Example
from .holdout import BASELINE_PANELS, Seen
from .long_agents import _SENSITIVE, write_panel
from .mrcr_replication import QWEN, QWEN_REVISION

DATASET = "AmanPriyanshu/random-python-github-repositories"
REVISION = "53690024aaa0f56f81700bf504d9d5e16ec81a4d"
CSV_SHA256 = "d14b30223d42ff5dcae985127759a7e69d2737a7ec5a56790aec9f8e4ddde8f3"
LICENSES = {"mit": "MIT", "apache-2.0": "Apache-2.0", "bsd-2-clause": "BSD-2-Clause", "bsd-3-clause": "BSD-3-Clause"}
MIN_PY_FILES = 250
MAX_ZIP_BYTES = 16 << 20
MAX_SOURCE_BYTES = 32 << 20
MAX_TOTAL_BYTES = 3 << 30
REQUIRED_PANELS = BASELINE_PANELS | {
    "d60cfd9c347e199404b357e88d8849894cbc3c7e08caf7a7758de45aa4334aad",  # eval262
    "c9e353ecf6557bd25e39620e082fbbd6eb08a1cecacbdb6fe41036ade3a8fc6d",  # Marin holdout16
    "a0a5bc20e79281e3c035e0031176cd7118ad54a3acb6ccf17e8fafedae05541b",  # package65 includes package16 targets
    "e8f4b56a7cd94fbb42e7a6c117afdcce4b59efbde898eca828dbc1a923314c01",  # project65 includes project262
}
# Include upstream repository names that differ from the distribution name.
PRIOR_NAMES = set(package_code.ROOTS) | {
    "marin",
    "levanter",
    "abseil-py",
    "arrow",
    "grpc",
    "google-cloud-python",
    "google-auth-library-python",
    "python-api-core",
    "python-storage",
    "orbax",
    "dateutil",
    "jinja",
}


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


@dataclass(frozen=True)
class Archive:
    repository: str
    license: str
    filename: str
    size: int
    sha256: str

    @property
    def uid(self) -> str:
        return "github/" + _digest(self.repository)


@dataclass(frozen=True)
class Sample:
    example: Example
    archive: Archive
    path: str
    file_sha256: str
    prefix_tokens: int


def _download(filename: str, size: int, sha256: str, cache: Path) -> bytes:
    path = hf_hub_download(DATASET, filename, repo_type="dataset", revision=REVISION, token=False, cache_dir=cache)
    with open(path, "rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Size or SHA-256 mismatch for {filename}")
    return data


def candidates(metadata: bytes, siblings: Iterable[RepoSibling], seen: Seen, stats: Counter[str]) -> list[Archive]:
    """Select from metadata alone, independently of all task trajectories and labels."""
    files = {f.rfilename: f for f in siblings}
    archives = {}
    prior = {uid.casefold() for uid in seen.uids}
    for row in csv.DictReader(io.StringIO(metadata.decode())):
        stats["rows"] += 1
        owner, name, key = row["owner"].casefold(), row["repo_name"].casefold(), row["alpha_hash"]
        if not all(re.fullmatch(r"[a-z0-9_.-]+", part) for part in (owner, name)) or not re.fullmatch("[a-zA-Z]+", key):
            raise ValueError("Invalid repository metadata")
        filename = f"repos-zipped/{key}.zip"
        lfs = files[filename].lfs
        if lfs is None:
            raise ValueError(f"Missing archive digest for {filename}")
        license_id = LICENSES.get(row["license"])
        if not license_id or int(row["py_file_count"]) < MIN_PY_FILES or lfs.size > MAX_ZIP_BYTES:
            stats["metadata_filter"] += 1
            continue
        archive = Archive(f"{owner}/{name}", license_id, filename, lfs.size, lfs.sha256)
        # LCA uses owner__repo. SWE issue IDs often append a hyphen and issue number.
        keys = (archive.repository, f"{owner}__{name}")
        issue_prefixes = tuple(k + "-" for k in keys)
        if archive.uid in prior or any("lca/" + _digest(k) in prior for k in keys):
            stats["previous_repository"] += 1
        elif canonicalize_name(name) in PRIOR_NAMES or f"pypi/{canonicalize_name(name)}" in prior:
            stats["previous_package"] += 1
        elif any(uid.startswith(issue_prefixes) or uid in keys for uid in prior):
            stats["previous_issue"] += 1
        elif archives.setdefault(archive.uid, archive) != archive:
            raise ValueError("Conflicting snapshots for a single repository")
    ordered = sorted(archives.values(), key=lambda a: _digest(f"{SEED}/{a.uid}"))
    stats["candidates"] = len(ordered)
    return ordered


def sources(data: bytes) -> dict[str, str]:
    """Read bounded regular Python members as inert UTF-8, skipping ambiguous paths."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.infolist()
        names = Counter(project_code._path(item.filename) for item in members)
        result = {}
        remaining = MAX_SOURCE_BYTES
        for item in members:
            name = project_code._path(item.filename)
            if name is None or names[name] != 1 or package_code.EXCLUDED.search(name):
                continue
            if item.orig_filename not in (name, "./" + name):
                continue
            if stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG) or item.flag_bits & 1:
                continue
            if item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                continue
            if not 0 < item.file_size <= package_code.MAX_FILE_BYTES:
                continue
            remaining -= item.file_size
            if remaining < 0:
                return {}
            raw = archive.read(item)
            if b"\x00" in raw or package_code.GENERATED.search(raw[:4096]):
                continue
            try:
                text = raw.decode()
            except UnicodeDecodeError:
                continue
            if not _SENSITIVE.search(name) and not _SENSITIVE.search(text):
                result[name] = text
    return result


def _sample(archive: Archive, files: dict[str, str], marin, qwen, seen: Seen, stats: Counter[str]) -> Sample | None:
    names = sorted(files)
    random.Random(f"{SEED}/{archive.uid}").shuffle(names)
    snapshot = {"filename": names, "content": [files[name] for name in names]}
    for name in names:
        cut = project_code._continuation(marin, files[name], archive.uid, name)
        if cut is None:
            continue
        prefix, target, end = cut
        if target in seen.targets:
            stats["previous_target"] += 1
            return None
        history = project_code._history(snapshot, name, prefix, stats)
        if target in history:
            stats["copied_target"] += 1
            continue
        # One draw per repository once a novel, round-tripping continuation is found.
        prompts = project_code._prompts(history, target, marin, qwen, upgrade=True)
        if prompts is None:
            stats["no_shared_long_window"] += 1
            return None
        example = Example("code", archive.uid, prompts, target)
        return Sample(example, archive, name, _digest(files[name]), end)
    stats["no_continuation"] += 1
    return None


def select(
    archives: Iterable[Archive], marin, qwen, seen: Seen, stats: Counter[str], cache: Path, count: int
) -> list[Sample]:
    """Require the requested number of independent paired rows before writing either panel."""
    samples = []
    owners, names = set(), set()
    for archive in archives:
        owner, name = archive.repository.split("/")
        if owner in owners or canonicalize_name(name) in names:
            stats["related_repository"] += 1
            continue
        if stats["archives"] % 16 == 0:
            print(json.dumps({"paired": len(samples), "stats": dict(stats)}, sort_keys=True), flush=True)
        stats["archives"] += 1
        stats["archive_bytes"] += archive.size
        if stats["archive_bytes"] > MAX_TOTAL_BYTES:
            raise ValueError("Archive budget exceeded")
        data = _download(archive.filename, archive.size, archive.sha256, cache)
        sample = _sample(archive, sources(data), marin, qwen, seen, stats)
        if sample is None:
            continue
        samples.append(sample)
        seen.uids.add(archive.uid)
        seen.targets.add(sample.example.target)
        owners.add(owner)
        names.add(canonicalize_name(name))
        if len(samples) == count:
            return samples
    raise ValueError(f"Found only {len(samples)} of {count} paired projects. {dict(stats)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True, help="All prior natural panels")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Resumable HF cache for pinned archives")
    parser.add_argument("--out-65k", type=Path, required=True)
    parser.add_argument("--out-262k", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Private source citations")
    parser.add_argument("--count", type=int, default=96)
    args = parser.parse_args()
    paths = {p.resolve() for p in (args.out_65k, args.out_262k, args.manifest)}
    if args.count < 1 or len(paths) != 3 or any(p.exists() for p in paths):
        parser.error("Choose a positive count and three unused paths")
    seen = Seen()
    excluded = {seen.exclude(path) for path in args.exclude}
    if missing := REQUIRED_PANELS - excluded:
        parser.error(f"Missing previous code panels: {sorted(missing)}")
    info = HfApi(token=False).dataset_info(DATASET, revision=REVISION, files_metadata=True)
    if info.sha != REVISION or not info.siblings:
        raise ValueError("Expected the pinned repository file listing")
    metadata = _download("repos_meta_data.csv", 83_357, CSV_SHA256, args.cache_dir)
    stats = Counter()
    archives = candidates(metadata, info.siblings, seen, stats)
    marin = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION, trust_remote_code=False)
    qwen = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REVISION, trust_remote_code=False)
    qwen.backend_tokenizer.normalizer = None
    samples = select(archives, marin, qwen, seen, stats, args.cache_dir, args.count)
    long = [s.example for s in samples]
    short = [project_code.trim_65k(row) for row in long]
    summary = {
        "stats": dict(stats),
        "paired": len(samples),
        "panel_65k_sha256": write_panel(args.out_65k, short),
        "panel_262k_sha256": write_panel(args.out_262k, long),
    }
    manifest = {
        **summary,
        "dataset": DATASET,
        "revision": REVISION,
        "metadata_sha256": CSV_SHA256,
        "seed": SEED,
        "continuation_tokens": CONTINUATION,
        "tokenizers": {marin_tokenizer: TOKENIZER_REVISION, QWEN: QWEN_REVISION},
        "excluded": sorted(excluded),
        "samples": [
            dict(
                uid=s.example.uid,
                archive=asdict(s.archive),
                path=s.path,
                file_sha256=s.file_sha256,
                prefix_tokens=s.prefix_tokens,
                target_sha256=_digest(s.example.target),
            )
            for s in samples
        ],
    }
    with args.manifest.open("x") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    main()
