# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import stat
import zipfile
from collections import Counter

import pytest
from huggingface_hub.hf_api import BlobLfsInfo, RepoSibling

from . import fresh_projects
from .corpus import encode
from .fresh_projects import Archive, candidates, select, sources
from .holdout import Seen
from .project_code import trim_65k
from .testing_corpus import code_tokenizer


def test_pinned_metadata_join_filters_prior_corpora_before_sampling_in_stable_order():
    header = "owner,repo_name,stars,license,py_file_count,alpha_hash\n"
    rows = [
        "A,New,99,mit,290,Ab",
        "B,Other,2,bsd-2-clause,280,Bc",
        "C,Prior,55,apache-2.0,300,Cd",
        "D,Prior,43,mit,300,De",
        "E,Wheel,44,bsd-3-clause,360,Ef",
        "F,Orbax,4,mit,300,Fg",
        "G,Issue,33,mit,300,Gh",
        "H,Huge,20,mit,310,Hi",
        "I,OtherLicense,80,gpl-3.0,400,Ij",
        "J,Small,4,mit,190,Jk",
    ]
    siblings = []
    for index, row in enumerate(rows):
        key = row.split(",")[-1]
        size = 20_000_000 if key == "Hi" else 1000 + index
        lfs = BlobLfsInfo(size=size, sha256=hashlib.sha256(key.encode()).hexdigest(), pointer_size=128)
        siblings.append(RepoSibling(rfilename=f"repos-zipped/{key}.zip", lfs=lfs))
    rows.append(rows[0])
    prior = {"lca/" + hashlib.sha256(name).hexdigest() for name in [b"c__prior", b"d/prior"]}
    seen = Seen(uids=prior | {"pypi/wheel", "G__issue-42"})
    selected = candidates((header + "\n".join(rows)).encode(), siblings, seen, Counter())
    assert {(s.repository, s.license, s.size) for s in selected} == {
        ("a/new", "MIT", 1000),
        ("b/other", "BSD-2-Clause", 1001),
    }
    again = candidates((header + "\n".join(reversed(rows))).encode(), reversed(siblings), seen, Counter())
    assert selected == again
    seen.uids.add(selected[0].uid)
    assert candidates((header + "\n".join(rows)).encode(), siblings, seen, Counter()) == selected[1:]


def _zip(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for name, text in files:
            output.writestr(name, text)
    return stream.getvalue()


def test_archives_read_only_unambiguous_regular_python_as_inert_text():
    link = zipfile.ZipInfo("link.py")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    data = _zip(
        [
            ("code.py", "raise SystemExit(1)"),
            ("lib/hidden.py", "a"),
            ("lib/./hidden.py", "b"),
            ("../outside.py", "x"),
            ("/absolute.py", "y"),
            ("tests/test.py", "test"),
            ("data.txt", "text"),
            ("auto.py", "# automatically generated\n"),
            ("contact.py", "# a@example.test"),
            ("too_big.py", "z" * 250_001),
            ("binary.py", b"\xff"),
            (link, "code.py"),
        ]
    )
    assert sources(data) == {"code.py": "raise SystemExit(1)"}


def test_aggregate_expansion_cap_drops_entire_repository():
    data = _zip([("src/visible.py", "visible = True"), *((f"src/module{i}.py", b"\x00" * 250_000) for i in range(135))])
    assert sources(data) == {}


def _archive(tmp_path, repository, text, *, long=True):
    name = repository.replace("/", "-") + ".zip"
    filler = "ab" * (93_000 if long else 14_000)
    data = _zip([("answer.py", "p" * 256 + text * 240), *((f"src/{i}.py", filler) for i in range(3))])
    (tmp_path / name).write_bytes(data)
    return Archive(repository, "MIT", name, len(data), hashlib.sha256(data).hexdigest())


def _local_download(repo_id, filename, *, repo_type, revision, token, cache_dir):
    return str(cache_dir / filename)


def test_paired_selection_skips_short_projects_prior_targets_and_related_repositories(tmp_path, monkeypatch):
    monkeypatch.setattr(fresh_projects, "hf_hub_download", _local_download)
    marin, qwen = code_tokenizer([("a", "b")]), code_tokenizer([])
    projects = [
        _archive(tmp_path, "a/short", "z", long=False),
        _archive(tmp_path, "b/previous", "x"),
        _archive(tmp_path, "c/first", "c"),
        _archive(tmp_path, "c/sibling", "d"),
        _archive(tmp_path, "d/first", "e"),
        _archive(tmp_path, "e/duplicate", "c"),
        _archive(tmp_path, "f/second", "f"),
    ]
    seen = Seen(targets={"x" * 240})
    samples = select(projects, marin, qwen, seen, Counter(), tmp_path, count=2)
    assert [s.archive.repository for s in samples] == ["c/first", "f/second"]
    for sample, expected in zip(samples, ("c", "f"), strict=True):
        long = sample.example
        short = trim_65k(long)
        assert short.target == long.target == expected * 240
        assert short.prompts == {**{k: long.prompts[k] for k in ("4k", "16k", "32k")}, "full": long.prompts["64k"]}
        assert long.prompts["full"].endswith("# File: answer.py\n" + "p" * 256)
        assert long.target not in long.prompts["full"]
        for tok in (marin, qwen):
            assert len(encode(tok, long.prompts["full"])) + len(encode(tok, long.target)) <= 262_144
    with pytest.raises(ValueError, match="Found only"):
        select(projects[:2], marin, qwen, seen, Counter(), tmp_path, count=1)


def test_corrupted_same_length_cached_zip_fails_before_sampling(tmp_path, monkeypatch):
    monkeypatch.setattr(fresh_projects, "hf_hub_download", _local_download)
    item = _archive(tmp_path, "a/code", "x")
    (tmp_path / item.filename).write_bytes(b"z" * item.size)
    tok = code_tokenizer([])
    with pytest.raises(ValueError, match="SHA-256"):
        select([item], tok, tok, Seen(), Counter(), tmp_path, count=1)
