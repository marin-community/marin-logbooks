# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One Rust packaging experiment. Keep the unmodified preflight and its pins separate."""

import os
from pathlib import Path

PREVIOUS = Path(os.environ["PREVIOUS"])
CARGO_PREFIX = "export PATH=/root/.cargo/bin:/usr/local/cargo/bin:$PATH && "
# First observed Cargo lookup failure per declared version in seeded order, skipping repeated repos.
CASES = {
    "rust_1.84": "rust-analyzer__rust-analyzer-4376",
    "rust_1.78": "solana-labs__solana-program-library-5741",
    "rust_1.77": "bytecodealliance__wasmtime-1223",
    "rust_1.79": "axodotdev__cargo-dist-353",
    "rust_1.81": "oxidecomputer__typify-334",
}
RUN_LABEL = "p12757-rust-path-20261218"
