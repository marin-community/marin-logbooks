# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Send each prompt to OpenAI-compatible teacher endpoints and save one JSON response per prompt.

Usage: reroll.py PROMPTS.jsonl OUT_DIR deepseek=URL kimi=URL muse=URL

Give the teachers in that order: pair_id % 3 picks the teacher a pair is read against. Those requests run
first, so reading can start early. A finished response is never requested again.
"""

import concurrent.futures as cf
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

CONCURRENCY_PER_TEACHER = 4
MAX_TOKENS = 65536
ATTEMPTS = 4


def fetch(url, body=None, timeout=7200):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def reroll(teacher, url, row, out):
    path = out / teacher / f"{row['pair_id']:03d}.json"
    if path.exists():
        return "cached"
    error = None
    for attempt in range(ATTEMPTS):
        try:
            model = fetch(f"{url}/v1/models", timeout=30)["data"][0]["id"]
            # User prompt only: no system message, no sampling settings, no chat-template arguments.
            body = {"model": model, "messages": [{"role": "user", "content": row["prompt"]}], "max_tokens": MAX_TOKENS}
            start = time.time()
            response = fetch(f"{url}/v1/chat/completions", body)
        except (urllib.error.URLError, OSError, ValueError) as e:
            error = f"{type(e).__name__} {e}"
            time.sleep(30 * (attempt + 1))
            continue
        record = {
            "pair_id": row["pair_id"],
            "teacher": teacher,
            "model": model,
            "max_tokens": MAX_TOKENS,
            "seconds": round(time.time() - start, 1),
            "attempt": attempt,
            "response": response,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False))
        return f"{response['choices'][0]['finish_reason']} {response['usage']['completion_tokens']} tokens"
    return f"FAILED {error}"


def run_teacher(index, count, teacher, url, rows, out):
    rows = sorted(rows, key=lambda r: (r["pair_id"] % count != index, r["pair_id"]))
    failed = 0
    with cf.ThreadPoolExecutor(CONCURRENCY_PER_TEACHER) as pool:
        futures = {pool.submit(reroll, teacher, url, row, out): row["pair_id"] for row in rows}
        for future in cf.as_completed(futures):
            result = future.result()
            failed += result.startswith("FAILED")
            print(teacher, "pair", futures[future], result, flush=True)
    return failed


def main():
    rows = [json.loads(line) for line in Path(sys.argv[1]).open()]
    out = Path(sys.argv[2])
    teachers = [arg.split("=", 1) for arg in sys.argv[3:]]
    with cf.ThreadPoolExecutor(len(teachers)) as pool:
        futures = [
            pool.submit(run_teacher, i, len(teachers), name, url.rstrip("/"), rows, out)
            for i, (name, url) in enumerate(teachers)
        ]
        failed = sum(f.result() for f in futures)
    print("failed rows:", failed)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
