import json, glob, collections, sys
import zstandard as zstd
ASSIST = {"reasoning", "function_call"}
def is_assist(i):
    t = i.get("type", "message"); return t in ASSIST or (t == "message" and i.get("role") == "assistant")
root = sys.argv[1]
for comp_dir in sorted(glob.glob(f"{root}/*/*/")):
    stats = json.load(open(comp_dir + "stats.json"))
    n = 0; breaks = 0; sel = 0; prev = None; seen_keys = set(); problems = collections.Counter(); ids = set(); by_traj = collections.defaultdict(list); ex = {}
    for f in sorted(glob.glob(comp_dir + "candidates-*.jsonl.zst")):
        import io
        with open(f, "rb") as fh:
          for line in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8", newline="\n"):
            line = line.rstrip("\n")
            if not line: continue
            r = json.loads(line); n += 1
            pr = r["pivot_reconstruction"]
            if pr["candidate_id"] in ids: problems["dup_candidate_id"] += 1
            ids.add(pr["candidate_id"])
            for k in ("pass_rate", "pass_rate_total", "pass_rate_passed", "qwen_235b_info"):
                if k in r: problems["student_field_left:" + k] += 1
            inp = r["responses_create_params"]["input"]
            if len(inp) != pr["prefix_items"]: problems["prefix_len_mismatch"] += 1
            if not inp: problems["empty_prefix"] += 1
            last = inp[-1]
            if "expected_answer" in r:
                if last.get("role") != "user": problems["terminal_prefix_not_user"] += 1
                if not r["expected_answer"].strip(): problems["empty_answer"] += 1
            else:
                if is_assist(last): problems["prefix_ends_with_assistant"] += 1; ex.setdefault("pea", r)
                a = r["expected_action"]
                if a["type"] == "function_call":
                    try: json.loads(a["arguments"])
                    except Exception: problems["bad_json_arguments"] += 1
                    names = {t.get("name") for t in r["responses_create_params"].get("tools") or []}
                    if names and a["name"] not in names: problems["action_tool_not_in_tools"] += 1; ex.setdefault("tool", (a["name"], sorted(names)[:8]))
                elif a["type"] == "message" and not a["content"].strip(): problems["empty_message"] += 1
            k = (pr["trajectory_key"], pr["history_index"])
            if prev is not None and prev[0] == k:
                if inp[:len(prev[1])] != prev[1] or len(inp) <= len(prev[1]): breaks += 1
            elif k in seen_keys: problems["trajectory_not_contiguous"] += 1
            seen_keys.add(k); prev = (k, inp)
            sel += pr["in_release"]
    print(f"{comp_dir[len(root)+1:-1]}: rows={n} (stats {stats['candidates']}) in_release={sel} trajectories={len(seen_keys)} prefix_breaks={breaks} problems={dict(problems)}")
    if "tool" in ex: print("   tool example:", ex["tool"])
