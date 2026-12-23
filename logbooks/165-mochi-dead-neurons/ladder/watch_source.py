"""Fetch the original d2048 run's per-layer measurements and early replay reference."""

import json
from pathlib import Path

import wandb
from wandb.apis.public.runs import gql

RUN = "mvb-d2048-1-mochi"
QUERY = """
query Hist($run: String!, $spec: [JSONString!]!) {
    project(name: "marin_moe", entityName:"marin-community") {
        run(name: $run) {sampledHistory(specs: $spec)}
    }
}
"""


def original_series(api, keys, end, stride):
    spec = json.dumps(dict(keys=["_step", "global_step", *keys], minStep=0, maxStep=end, samples=5000))
    response = api.client.execute(gql(QUERY), variable_values=dict(run=RUN, spec=[spec]))
    rows = response["project"]["run"]["sampledHistory"][0]
    assert [r["global_step"] for r in rows] == list(range(0, end + 1, stride))
    return rows


if __name__ == "__main__":
    api = wandb.Api(timeout=45)
    cols = ["train/loss", "train/grad_norm", "moe/drop_fraction"]
    original = original_series(api, cols, 1200, 1)
    Path("original-train.json").write_text(json.dumps(original))
    watch = [
        f"{kind}/norm/stacked_blocks.{layer}.{key}"
        for layer in (0, 1, 2, 16)
        for kind, key in (
            ("params", "mlp.latent_norm.weight"),
            ("grad", "mlp.expert_mlp.w_down"),
            ("grad", "shared.0.w_down"),
        )
    ]
    Path("new-watch.json").write_text(json.dumps(original_series(api, watch, 33000, 10)))
