# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect the bounded transfer diagnostic on one direct, metered practice worker."""

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from iris.rpc.proto_display import priority_band_value
from levanter.tokenizers import MarinTokenizer, load_tokenizer
from marin.evaluation.runner import EvaluationBatch
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from . import release_practice, transfer_state, transfer_turn
from .release_meter import Usage

# Staged independently in the release checkout, without local grading or training modules.
TOKENIZER = {
    "tokenizer.json": "6a61ca2105a54e9984169b409581f31cc50330d1b47104af13c221b05e462e45",
    "tokenizer_config.json": "7c11be094d34bd4bb5cf704584fb71b1164220bcfcc5963321bc6ec03d7ec853",
    "chat_template.jinja": "b3f20bc21498407f2815dd1a6c26150192926ccf04f6324ca40a1209bff7d1de",
}
REQUESTS_SHA = "627aae7a3983a74679aefd485ad0c5e4a6649ee94b22342aad33a8847c44f012"
PROMPTS_SHA = "02e46611398d68d122140420a2bad1796d3a48f9e6fbca5e94766f69e3a9d4bd"
STATES_SHA = "9cd783fa5468ea90855ab73ea59aaf85b0f3db6db3b29be0791a02ec1138fb6d"
INITIAL_SHA = "a3ea6a77d48373a9baf89b9857a2f8f8c6ead342a0bbada7f9b7c0d349c434ec"
GROUPS = {"numerical": 32, "knowledge": 32, "workspace": 16, "service": 16}


def verify(raw: bytes, digest: str) -> bytes:
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Transfer input changed")
    return raw


@dataclass(frozen=True)
class Panel:
    tokenizer: MarinTokenizer
    options: list[dict]
    prompts: list[list[int]]
    episodes: list[transfer_state.Episode]

    def collect_case(self, address: str, model: str, root: StoragePath, index: int) -> tuple[Usage, ...]:
        """Keep the single-turn and stateful slot numbers in separate write-once directories."""
        if index < len(self.options):
            options = self.options[index]
            data = release_practice.request_once(address, model, root / "single", index, options)
            if data["choices"][0]["finish_reason"] == "tool_calls":
                raise ValueError("Unexpected single-turn tool call")
            return (transfer_turn.measured(data, self.prompts[index], options["max_tokens"]),)

        case = index - len(self.options)
        submit = partial(release_practice.request_once, address, model, root / "state")
        result = transfer_turn.play(case, self.episodes[case], self.tokenizer, submit)
        release_practice.write_once(root / "episodes" / f"{case}.json", asdict(result))
        return result.usage


def prepare(source: StoragePath) -> Panel:
    """Verify all inputs and rendered single-turn prompts before starting the inference worker."""
    packet = json.loads(verify((source / "requests.json").read_bytes(), REQUESTS_SHA))
    with TemporaryDirectory() as directory:
        for name, digest in TOKENIZER.items():
            (Path(directory) / name).write_bytes(verify((source / name).read_bytes(), digest))
        tokenizer = load_tokenizer(directory)
    options = packet["options"]
    prompts = [transfer_turn.prompt_ids(tokenizer, request) for request in options]
    verify(json.dumps(prompts).encode(), PROMPTS_SHA)

    episodes = transfer_state.panel()
    states = [asdict(case.state) for case in episodes]
    verify(json.dumps(states, sort_keys=True, default=sorted).encode(), STATES_SHA)
    initial = [case.initial() for case in episodes]
    verify(json.dumps(initial, sort_keys=True).encode(), INITIAL_SHA)
    if len(options) + len(episodes) != sum(GROUPS.values()):
        raise ValueError("Incomplete diagnostic")
    return Panel(tokenizer, options, prompts, episodes)


def run(batch: EvaluationBatch, source: str, destination: str) -> None:
    """Collect one model only, using a fresh destination and interactive priority."""
    if batch.priority_band != priority_band_value("interactive"):
        raise ValueError("Transfer requires interactive priority")
    configure_coreweave_s3()
    panel = prepare(StoragePath(source))
    release_practice.collect_cases(batch, destination, GROUPS, panel.collect_case)
