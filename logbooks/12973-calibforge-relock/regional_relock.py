import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation import CANONICAL_ARTIFACT_ROOT
from experiments.post_training.task_sets import calibforge_drops


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mirror_files(root, manifest, work):
    mirrors = {}
    for item in manifest:
        local = work / f"{item['family']}.parquet"
        with local.open("wb") as destination:
            for part in item["parts"]:
                downloaded = work / part["name"]
                (root / part["name"]).download_to(str(downloaded))
                if downloaded.stat().st_size != part["size"] or sha256_file(downloaded) != part["sha256"]:
                    raise ValueError(f"Regional part failed verification: {part['name']}")
                with downloaded.open("rb") as source:
                    shutil.copyfileobj(source, destination)
                downloaded.unlink()
        if sha256_file(local) != item["sha256"] or pq.ParquetFile(local).metadata.num_rows != item["rows"]:
            raise ValueError(f"Regional release mirror failed verification: {item['family']}")
        mirrors[item["uri"]] = local
    return mirrors


def release_definitions(definitions, pin):
    for name in ("big-mochi", "big-mochi-pilot"):
        path = definitions / f"{name}.json"
        doc = json.loads(path.read_text())
        previous = next(item for item in doc["released"] if item["family"] == "calibforge")
        previous.update(uri=pin["uri"], rows=pin["rows"], sha256=pin["sha256"], version=pin["version"], format="task_spec")
        path.write_text(json.dumps(doc, indent=2) + "\n")
        yield doc


def main(args):
    root = StoragePath(args.root)
    output = root / args.run
    if (output / "completed.json").exists():
        raise FileExistsError("Choose a fresh relock output")
    release = root / args.release_prefix
    pin, = json.loads(args.release_manifest.read_text())
    expected_uri = f"hf://datasets/{args.repo}@{args.revision}/tasks.parquet"
    if pin["uri"] != expected_uri:
        raise ValueError("The staged qualified release does not match the Hub pin")
    with TemporaryDirectory(prefix="calibforge-relock-") as directory:
        work = Path(directory)
        inputs = root / "lock-inputs"
        mirrors = mirror_files(inputs, json.loads((inputs / "lock-inputs.json").read_text()), work)
        mirrors.update(mirror_files(release, [pin], work))
        definitions = work / "task_sets"
        shutil.copytree(Path("experiments/post_training/task_sets"), definitions)
        for item in args.baseline_directory.iterdir():
            shutil.copyfile(item, definitions / item.name)
        for document in release_definitions(definitions, pin):
            for item in document["released"]:
                if item["uri"] not in mirrors or sha256_file(mirrors[item["uri"]]) != item["sha256"]:
                    raise ValueError(f"No SHA-verified regional copy for {item['family']}")

        original_read = StoragePath.read_bytes

        def regional_read(path):
            local = mirrors.get(str(path))
            return local.read_bytes() if local is not None else original_read(path)

        def resolved_hub_file(repo, filename, *, repo_type, revision):
            key = f"hf://{repo_type}s/{repo}@{revision}/{filename}"
            return str(mirrors[key])

        with ExitStack() as patches:
            patches.enter_context(patch.object(StoragePath, "read_bytes", regional_read))
            patches.enter_context(patch.object(calibforge_drops, "hf_hub_download", resolved_hub_file))
            calibforge_drops.relock(args.repo, args.revision, args.previous_full, str(output), definitions)

        final = json.loads((output / "receipt.json").read_text())
        pilot = final["locks"]["big-mochi-pilot"]["version"]
        calibforge_drops.verify(args.previous_pilot, CANONICAL_ARTIFACT_ROOT, pilot, name="big-mochi-pilot")
        final["non_calibforge_pilot_identical_to_main"] = True
        artifacts = {}
        for name in ("big-mochi", "big-mochi-pilot"):
            artifacts[f"{name}.json"] = json.loads((definitions / f"{name}.json").read_text())
            artifacts[f"{name}.lock.json"] = json.loads((output / f"{name}.lock.json").read_text())
            (output / f"{name}.json").write_text(json.dumps(artifacts[f"{name}.json"], indent=2) + "\n")
        (output / "completed.json").write_text(json.dumps(final, indent=2) + "\n")
        print(json.dumps({"verified_receipt": final, "artifacts": artifacts}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--release-prefix", required=True)
    parser.add_argument("--release-manifest", type=Path, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--baseline-directory", type=Path, required=True)
    parser.add_argument("--previous-full", required=True)
    parser.add_argument("--previous-pilot", required=True)
    main(parser.parse_args())
