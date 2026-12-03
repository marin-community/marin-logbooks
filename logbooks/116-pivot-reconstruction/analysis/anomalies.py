import json, glob, collections
import zstandard as zstd
root = "/home/exedev/pivot_reconstruction/2026-12-03"
def rows(comp):
    for f in sorted(glob.glob(f"{root}/{comp}/candidates-*.jsonl.zst")):
        with open(f, "rb") as fh:
            for line in zstd.ZstdDecompressor().stream_reader(fh).read().decode().split("\n"):
                if line: yield json.loads(line)
c = collections.Counter(); shown = 0
for r in rows("terminal_pivot_v1/terminal_pivot_v1"):
    if not r["expected_answer"].strip():
        pr = r["pivot_reconstruction"]; c[(pr["in_release"], pr["turn_index"] == pr["num_turns_in_history"] - 1)] += 1
print("terminal empty answers by (in_release, is_last_turn):", dict(c))
c = collections.Counter(); ex = None
for r in rows("ultra_blends/ultra_sft_step3200_toolcall_schema"):
    a = r["expected_action"]
    if a["type"] == "function_call":
        names = {t.get("name") for t in r["responses_create_params"].get("tools") or []}
        if names and a["name"] not in names:
            c[r["pivot_reconstruction"]["in_release"]] += 1
            if ex is None: ex = r
print("toolcall_schema off-schema calls by in_release:", dict(c))
if ex:
    inp = ex["responses_create_params"]["input"]
    print("  example prior items mentioning tool:", sum(ex["expected_action"]["name"] in json.dumps(i) for i in inp), "of", len(inp))
