# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Load only the model-level TP2 changes from this job's private workspace."""

import importlib.util
import sys
from pathlib import Path


class Target:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname == "vllm.model_executor.models.grugmoe":
            return importlib.util.spec_from_file_location(fullname, Path(__file__).with_name("grugmoe.py"))
        return None


sys.meta_path.insert(0, Target)
