# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Probe every per-replica serving endpoint on a fixed interval.

Replica service ports rotate whenever a replica task restarts, and a wedged
engine keeps its port open but never answers. Both failure modes look like a
hang to rollout clients, so this probe records a ``GET /v1/models`` status and
latency per replica each round, which distinguishes "not submitted yet" from
"wedged" and gives the sweep an in-region liveness record.
"""

import argparse
import time

import requests

TIMEOUT_SECONDS = 8


def probe(url: str) -> str:
    started = time.monotonic()
    try:
        response = requests.get(f"{url.rstrip('/')}/models", timeout=TIMEOUT_SECONDS)
    except requests.RequestException as error:
        return f"down({type(error).__name__}, {time.monotonic() - started:.1f}s)"
    latency = time.monotonic() - started
    if response.status_code != 200:
        return f"http{response.status_code}({latency:.1f}s)"
    ids = [model.get("id") for model in response.json().get("data", [])]
    return f"ok({latency:.2f}s, {','.join(str(i) for i in ids)})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", action="append", required=True, dest="base_urls")
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--once", action="store_true", help="Probe every endpoint once and exit")
    args = parser.parse_args()
    while True:
        stamp = time.strftime("%H:%M:%S", time.gmtime())
        for index, url in enumerate(args.base_urls):
            print(f"{stamp} r{index} {url} {probe(url)}", flush=True)
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
