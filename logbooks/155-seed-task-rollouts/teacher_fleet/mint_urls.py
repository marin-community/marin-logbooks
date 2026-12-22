# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mint capability URLs for teacher endpoints and publish them to a private object.

A capability URL carries its token in the path, so it is a credential: this script never prints one. It
writes ``{endpoint: {base_url, expires_at, cluster}}`` to the requested object-store path and prints only
the redacted URL and the expiry. Consumers read that object at run time.

Run it as a small job on the cluster that owns the endpoints, because minting is answered by that
controller (the URL it returns is a federated one through the hub's public origin)::

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 1 --memory 4g --disk 5g \\
        --enable-extra-resources --secret-behavior isolate -- \\
        python -c "$(cat mint_urls.py)" --cluster cw-rno2a --out <s3 path> /serve/teacher-deepseek
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

from iris.client.client import iris_ctx
from rigging.filesystem.factory import url_to_fs
from rigging.timing import Duration

MAX_TTL_HOURS = 24 * 7


def redacted(url: str) -> str:
    """Replace the capability token in *url* with a placeholder."""
    parsed = urlsplit(url)
    segments = parsed.path.split("/")
    if "t" in segments:
        index = segments.index("t") + 1
        if segments[index].startswith("cluster="):
            index += 1
        if index < len(segments):
            segments[index] = "<redacted>"
    return urlunsplit((parsed.scheme, parsed.netloc, "/".join(segments), "", ""))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", required=True, help="cluster name that owns the endpoints")
    parser.add_argument("--out", required=True, help="object-store path to publish the URL map to")
    parser.add_argument("--ttl-hours", type=float, default=MAX_TTL_HOURS)
    parser.add_argument("endpoints", nargs="+")
    args = parser.parse_args()
    if not 0 < args.ttl_hours <= MAX_TTL_HOURS:
        parser.error(f"--ttl-hours must be in (0, {MAX_TTL_HOURS}]")

    client = iris_ctx().client
    fs, out_path = url_to_fs(args.out)
    published: dict[str, dict[str, object]] = {}
    if fs.exists(args.out):
        with fs.open(args.out) as handle:
            published = json.load(handle)

    for endpoint in args.endpoints:
        response = client.mint_endpoint_token(endpoint, ttl=Duration.from_hours(args.ttl_hours))
        base_url = (response.capability_url or "").rstrip("/")
        if not base_url:
            raise RuntimeError(f"controller returned no capability URL for {endpoint}")
        published[endpoint] = {
            "base_url": f"{base_url}/v1",
            "expires_at": datetime.fromtimestamp(response.expires_at.epoch_ms / 1000, timezone.utc).isoformat(),
            "cluster": args.cluster,
        }
        print(f"{endpoint:28s} {redacted(base_url)}/v1  expires {published[endpoint]['expires_at']}")

    with fs.open(out_path, "w") as handle:
        json.dump(published, handle, indent=2, sort_keys=True)
    print(f"published {len(published)} endpoint URLs to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
