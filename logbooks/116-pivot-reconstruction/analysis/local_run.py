import json, sys
from unittest import mock
import experiments.post_training.pivot_reconstruction.reconstruct_pivots as rp
name, files = sys.argv[1], sys.argv[2:]
src = rp.SOURCES[name]
mapping = dict(zip(src.files if len(files) == len(src.files) else files, files))
src = rp.Source(**{**vars(src), "files": tuple(mapping)}) if len(files) != len(src.files) else src
with mock.patch.object(rp, "hf_hub_download", lambda repo, file, **kw: mapping[file]):
    summary = rp.reconstruct(src, f"/tmp/pivot_test/out/{name}", "/tmp/unused")
for c, s in summary["components"].items():
    s = dict(s); ex = s.pop("unmatched_examples")
    print(name, c, json.dumps(s)); print("   unmatched examples:", ex[:3])
