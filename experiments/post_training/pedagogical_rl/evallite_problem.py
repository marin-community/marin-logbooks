# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""EvalLite for the Stage 2 ``problem`` arm; see ``evallite``."""

from experiments.post_training.pedagogical_rl.evallite import main

if __name__ == "__main__":
    raise SystemExit(main("problem"))
