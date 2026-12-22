# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Register the linear Inkling reasoning parser in every vLLM process.

vLLM imports ``reasoning_parser_plugin`` only in the API-server process, so the
text-generation workers reject the custom parser name at startup. The launcher
puts this directory on ``PYTHONPATH`` before ``vllm serve`` starts, and Python
imports ``sitecustomize`` at interpreter start in every process, including the
workers, which is enough to register the parser everywhere.
"""

try:
    # The parser module lives in this directory, which the launcher puts on
    # PYTHONPATH, so the registry's lazy module lookup can import it by name in
    # every process.
    import inkling_linear_reasoning_plugin  # noqa: F401
except Exception:
    # A failed registration must not stop unrelated Python processes that share
    # this PYTHONPATH entry.
    pass
