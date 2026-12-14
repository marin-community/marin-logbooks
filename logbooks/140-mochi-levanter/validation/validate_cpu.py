# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local deterministic positive controls and injected failures. No network or V2 imports."""

import asyncio
import base64
import io
import json
import math
import os
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from . import decode_worker
from .decode_worker import command, reconcile, request, status_only
from .val_checks import (
    GATES,
    LIMIT,
    Gap,
    Trajectory,
    analyze,
    annotate,
    calibration,
    parse_generation,
    plan,
    prompts,
    replay_gaps,
    routes,
)


def encoded(routes):
    f = io.BytesIO()
    np.save(f, routes, allow_pickle=False)
    return base64.b64encode(f.getvalue()).decode()


def response(prompt, ids, routes):
    return {
        "usage": {"completion_tokens": len(ids)},
        "choices": [
            {"prompt_token_ids": prompt, "token_ids": ids, "finish_reason": "stop", "routed_experts": encoded(routes)}
        ],
    }


@pytest.mark.parametrize("temperature", [0.7, 1.0])
def test_teacher_positions_scores_and_routes(temperature):
    prefix = [77, 17, 11]
    ids = [0, 1, 7, 5, 3, 2]
    route = np.broadcast_to(np.arange(9)[:, None, None] * 8 + np.arange(8), (9, 48, 8)).astype("uint16")
    raw = np.random.default_rng(4).normal(size=(6, 8))
    base = np.log(np.exp(raw) / np.exp(raw).sum(1, keepdims=True))
    proc = np.log(np.exp(raw / temperature) / np.exp(raw / temperature).sum(1, keepdims=True))
    emitted = response(prefix, ids, route[:-1])
    emitted["choices"][0]["logprobs"] = {
        "tokens": [f"token_id:{t}" for t in ids],
        "token_logprobs": [row[t] for row, t in zip(proc, ids, strict=True)],
        "top_logprobs": [{f"token_id:{k}": v for k, v in enumerate(row)} for row in proc],
    }
    replay = response(prefix + ids, [7], route[len(prefix) - 1 :])
    replay["choices"][0]["prompt_logprobs"] = [None] * len(prefix) + [
        {str(k): {"logprob": v} for k, v in enumerate(row)} for row in base
    ]
    seq = parse_generation(emitted, prefix)
    teacher = request(plan()[0], prefix, "teacher", seq)
    assert teacher["routed_experts_prompt_start"] == len(prefix) - 1
    assert teacher["prompt"] == prefix + ids and teacher["max_tokens"] == 1
    with pytest.raises(ValueError, match="token rows"):
        wrong = response(prefix + ids, [7], route)
        wrong["choices"][0]["prompt_logprobs"] = replay["choices"][0]["prompt_logprobs"]
        replay_gaps(wrong, prefix, seq, temperature)
    gaps = replay_gaps(replay, prefix, seq, temperature)
    assert max(g.odds for g in gaps) < 1e-12 and all(g.overlap == 1 and g.following == 0 for g in gaps)
    if temperature == 1:
        assert all(g.direct == 0 for g in gaps)
    shifted = replace(seq, routes=route[len(prefix) :])
    assert all(g.overlap == 0 and g.following == 1 for g in replay_gaps(replay, prefix, shifted, temperature))
    bad = replace(seq, scores=list(reversed(seq.scores)))
    assert max(g.odds for g in replay_gaps(replay, prefix, bad, temperature)) > GATES["mean_odds"]
    emitted["choices"][0]["logprobs"]["tokens"][1] = "token_id:7"
    with pytest.raises(ValueError, match="misaligned"):
        parse_generation(emitted, prefix)


def test_terminal_crop_partial_width_and_counters():
    bursts = [[0, 1, 1], [4, 1, 1], [2, 3, 3], [4, 3, 3], [4, 5, 2]]
    tags = annotate(bursts, 10)
    assert [r[0] for r in tags] == [
        "prefill",
        "replacement",
        "accepted",
        "accepted",
        "bonus",
        "accepted",
        "accepted",
        "replacement",
        "accepted",
        "accepted",
    ]
    assert "after_rejection" in tags[2] and "after_bonus" in tags[5]
    assert all("terminal_block" in tags[i] for i in (-1, -2))
    counters = Counter(
        {
            "vllm:spec_decode_num_drafts_total": 4,
            "vllm:spec_decode_num_draft_tokens_total": 14,
            "vllm:spec_decode_num_accepted_tokens_total": 8,
            "accepted_pos_0": 3,
            "accepted_pos_1": 3,
            "accepted_pos_2": 1,
            "accepted_pos_3": 1,
        }
    )
    assert reconcile([{"0000": bursts}], counters, [None]) == {0: bursts}
    counters["accepted_pos_1"] += 1
    with pytest.raises(ValueError, match="counters mismatch"):
        reconcile([{"0000": bursts}], counters, [None])
    with pytest.raises(ValueError, match="Invalid verifier widths"):
        annotate([[0, 1, 1], [4, 5, 2], [4, 3, 3]], 6)


def test_fixed_seed_schedule_and_distribution():
    draws = plan()
    rng = np.random.default_rng(940)

    def sequences(chance):
        return [
            Trajectory(list(rng.binomial(1, chance, LIMIT)), [{0: math.log(0.75), 1: math.log(0.25)}] * LIMIT, None)
            for d in draws
        ]

    balanced = sequences(0.25)
    assert not calibration(balanced, draws)["alert"]
    assert calibration(sequences(0.4), draws)["alert"]
    with pytest.raises(ValueError, match="Repeated"):
        calibration(balanced, [*draws[:-1], draws[0]])
    same = [balanced[0]] * len(draws)
    assert calibration(same, draws)["duplicate_paths"] > 0
    events = {d.ordinal: [[0, 1, 1]] + [[4, j, j] for j in [1, 2, 3, 4, 5] * 8 + [2, 5]] for d in draws}
    good = [[Gap(0.001, 0.001 if d.temperature == 1 else None, 0.98, 0.12, 0.13)] * LIMIT for d in draws]
    seqs = {"tp1": balanced, "tp1ds4": balanced}
    report = analyze(seqs, {"tp1": good, "tp1ds4": good}, events)
    assert report["findings"] == []
    json.dumps(report, allow_nan=False)
    bad = [[Gap(1.0, 0.8, 0.13, 0.12, 0.98)] * LIMIT for d in draws]
    broken = analyze(seqs, {"tp1": good, "tp1ds4": bad}, events)
    assert "all excess DS4 log-odds error" in broken["findings"]
    assert "tp1ds4/all route alignment" in broken["findings"]


def test_panel_and_runtime_arguments():
    panel = prompts([{"prompt": [0] + [i] * 3600} for i in range(16)])
    assert [len(row) for row in panel[:2]] == [2049, 512]
    assert panel[7][0] == 0 and panel[7][-1] == 7
    d = plan()[0]
    assert request(d, panel[0], "tag")["seed"] == d.seed
    for arm in ("tp1ds4", "tp1"):
        args = command(arm, SimpleNamespace(extra_cli_args=[]), "model", "draft")
        assert "--enable-return-routed-experts" in args and "--no-enable-prefix-caching" in args
        assert args[args.index("--logprobs-mode") + 1] == "processed_logprobs"
        if arm == "tp1ds4":
            config = json.loads(args[args.index("--speculative-config") + 1])
            assert config["num_speculative_tokens"] == 4
            assert config["rejection_sample_method"] == "standard"
        else:
            assert "--speculative-config" not in args


def test_opaque_server_logs_and_invalid_routes(capsys):
    status_only([b"prompt=<hide>\n", b"RuntimeError: <hide>\n", b"VLLM_PIN verified\n", b"UnknownSecretError: <hide>\n"])
    captured = capsys.readouterr()
    assert captured.out.splitlines() == ["VLLM_ERROR RuntimeError"]
    invalid = response([33, 99], [12], np.ones((2, 48, 8), np.uint16))["choices"][0]
    with pytest.raises(ValueError, match="Repeated expert"):
        routes(invalid, 1, 1)


def test_server_output_boundary(tmp_path, capsys):
    shell = Path(__file__).with_name("serve_decode.sh")
    loader = Path("vendor/skyrl/cloud/iris/load_runtime_environment.sh")
    (tmp_path / loader.parent).mkdir(parents=True)
    (tmp_path / loader).write_text(loader.read_text())
    runtime = tmp_path / ".decode-env"
    binaries = runtime / "bin"
    binaries.mkdir(parents=True)
    (runtime / "runtime").write_bytes(b"complete\0")
    check = binaries / "python"
    check.write_text("#!/bin/bash\necho PIN_FAILED >&2\nexit 42\n")
    check.chmod(0o755)
    wheel = tmp_path / "private"
    wheel.mkdir()
    env = {**os.environ, "MOCHI_PRIVATE_VLLM": str(wheel)}
    launch = ["bash", str(shell), "tp1ds4", "test-model"]
    failed = subprocess.run(launch, cwd=tmp_path, env=env, capture_output=True)
    assert failed.returncode == 42 and not failed.stdout
    assert b"PIN_FAILED" in failed.stderr and b"DECODE_PREFLIGHT_FAILED" in failed.stderr
    # Represent the Python process boundary without running a real server.
    check.write_text(
        """#!/bin/bash
set -eu
case "$4" in
  before) mkdir "$5/bin"; echo INSTALL ;;
  after) [[ "${PYTHONPATH%%:*}" == "$5" ]]; echo PIN_OK ;;
  serve)
    [[ "$3" == "$MOCHI_PRIVATE_VLLM/bin/vllm" ]]
    echo PRIVATE_OUTPUT
    echo 'ValueError: PRIVATE_ERROR' >&2 ;;
  *) exit 9 ;;
esac
"""
    )
    for arm, bootstrap in (("tp1ds4", b"INSTALL\nPIN_OK\n"), ("tp1", b"PIN_OK\n")):
        launch[2] = arm
        result = subprocess.run(launch, cwd=tmp_path, env=env, capture_output=True, check=True)
        assert result.stderr == bootstrap
        assert b"PRIVATE_OUTPUT" in result.stdout and b"PRIVATE_ERROR" in result.stdout
        status_only(result.stdout.splitlines())
        assert capsys.readouterr().out == "VLLM_ERROR ValueError\n"


def test_teacher_transport_and_order(monkeypatch, capsys):
    contexts = [[1] * (2049 if i == 0 else i + 1) for i in range(16)]
    draws = plan()
    sequences = [
        Trajectory(
            [0] * (1 + d.ordinal % 3),
            [{i: -math.log(8) for i in range(8)}] * (1 + d.ordinal % 3),
            np.broadcast_to(np.arange(8), (1 + d.ordinal % 3, 48, 8)),
        )
        for d in draws
    ]
    received = []
    dropped = False

    async def serve(req):
        nonlocal dropped
        body = await req.json()
        index = body["seed"] - draws[0].seed
        received.append(index)
        assert body["routed_experts_prompt_start"] == len(contexts[draws[index].group]) - 1
        if dropped:
            req.transport.close()
            return web.Response()
        n = len(sequences[index].tokens)
        routes = np.broadcast_to(np.arange(8), (n + 1, 48, 8))
        payload = response(body["prompt"], [3], routes)
        table = {str(i): {"logprob": -math.log(8)} for i in range(8)}
        payload["choices"][0]["prompt_logprobs"] = [None] * (len(body["prompt"]) - n) + [table] * n
        return web.json_response(payload)

    async def health(_req):
        return web.Response()

    async def run():
        nonlocal dropped
        app = web.Application()
        app.router.add_post("/v1/completions", serve)
        app.router.add_get("/health", health)
        async with (
            TestServer(app, host="127.0.0.1") as server,
            aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=4, force_close=True)) as client,
        ):
            monkeypatch.setattr(decode_worker, "ENDPOINT", str(server.make_url("/")).rstrip("/"))
            gaps = await decode_worker.collect(client, contexts, "tp1ds4", sequences)
            assert [len(row) for row in gaps] == [len(s.tokens) for s in sequences]
            assert sorted(received) == list(range(128))
            assert received[0] // 8 == 1 and received[1] // 8 == 0
            dropped = True
            with pytest.raises(RuntimeError, match="Teacher request failed"):
                await decode_worker.collect(client, contexts, "tp1ds4", sequences)
            assert len(received) == 129

    asyncio.run(run())
    assert "TEACHER_HEALTH 200" in capsys.readouterr().out
