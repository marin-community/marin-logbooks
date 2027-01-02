# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect the bounded transfer diagnostic on one direct, metered practice worker."""

import hashlib
import json
from collections.abc import Callable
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


@dataclass(frozen=True)
class Study:
    groups: dict[str, int]
    workflows: Callable[[], list[transfer_state.Episode]]
    requests: str
    prompts: str
    states: str
    initial: str
    labels: str


STUDIES = {
    "transfer": Study(
        groups={"numerical": 32, "knowledge": 32, "workspace": 16, "service": 16},
        workflows=transfer_state.panel,
        requests="627aae7a3983a74679aefd485ad0c5e4a6649ee94b22342aad33a8847c44f012",
        prompts="02e46611398d68d122140420a2bad1796d3a48f9e6fbca5e94766f69e3a9d4bd",
        states="9cd783fa5468ea90855ab73ea59aaf85b0f3db6db3b29be0791a02ec1138fb6d",
        initial="a3ea6a77d48373a9baf89b9857a2f8f8c6ead342a0bbada7f9b7c0d349c434ec",
        labels="ec7fee4227679e15ddca7215db56a6552cc0acabc217833b48d689f56bfa89dc",
    ),
    "pilot": Study(
        groups={"numerical": 32, "audit": 16, "parcel": 16},
        workflows=transfer_state.development_workflows,
        requests="86564caec0511e0f10081796df42b480b5c93faca4fb4e5e1037f2274c04239b",
        prompts="7db22f890cedaf2fef6a72feb6ec6fd15803cb5c086eff66c9cdac8dd21590be",
        states="fd9c35a8f31997be131909a5b2186f6ea72002c04b91c3e5e95e029ceea4a461",
        initial="b46a455198b636d345de7c4dc06340e2fb41b5806d0f3db7b0cececcb8ee2636",
        labels="dca9d9abb2a3530c7079713ccbb0ae0561ac1def71f896d3479259059741ced9",
    ),
}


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
    study: Study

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


def prepare(source: StoragePath, study_name: str = "transfer") -> Panel:
    """Verify all inputs and rendered single-turn prompts before starting the inference worker."""
    study = STUDIES[study_name]
    packet = json.loads(verify((source / "requests.json").read_bytes(), study.requests))
    with TemporaryDirectory() as directory:
        for name, digest in TOKENIZER.items():
            (Path(directory) / name).write_bytes(verify((source / name).read_bytes(), digest))
        tokenizer = load_tokenizer(directory)
    options = packet["options"]
    prompts = [transfer_turn.prompt_ids(tokenizer, request) for request in options]
    verify(json.dumps(prompts).encode(), study.prompts)

    episodes = study.workflows()
    states = [asdict(case.state) for case in episodes]
    verify(json.dumps(states, sort_keys=True, default=sorted).encode(), study.states)
    initial = [case.initial() for case in episodes]
    verify(json.dumps(initial, sort_keys=True).encode(), study.initial)
    if len(options) + len(episodes) != sum(study.groups.values()):
        raise ValueError("Incomplete diagnostic")
    return Panel(tokenizer, options, prompts, episodes, study)


def run(batch: EvaluationBatch, source: str, destination: str, study_name: str = "transfer") -> None:
    """Collect one model only, using a fresh destination and interactive priority."""
    if batch.priority_band != priority_band_value("interactive"):
        raise ValueError("Transfer requires interactive priority")
    configure_coreweave_s3()
    panel = prepare(StoragePath(source), study_name)
    release_practice.collect_cases(batch, destination, panel.study.groups, panel.collect_case)
