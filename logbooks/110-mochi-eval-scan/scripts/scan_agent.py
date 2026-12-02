"""Scan Harbor agentic steps for loops, empty turns, stray think tokens, and errors."""
import glob, json, re, sys, collections, statistics
from pathlib import Path
import pyarrow.parquet as pq

T = Path(sys.argv[1]); F = T / "flat"
SPECIAL = re.compile(r"<\|[^|>\s]{1,40}\|>|</?think>")
GIVEUP = re.compile(r"(I (?:cannot|can't|am unable to)|unable to (?:complete|proceed)|I give up|cannot be (?:completed|solved))", re.I)
def norm(f):
    n = Path(f).name.split(".")[0]
    n = re.sub(r"^\d{8}-\d{6}-mochi-sft-step400407-", "", n); return re.sub(r"-[0-9a-f]{32}", "", n)

stats, flagged = [], []
for f in sorted(glob.glob(str(F / "*.steps.parquet"))):
    run = norm(f)
    steps = pq.read_table(f, columns=["doc_id", "trial_id", "step_id", "source", "message", "reasoning_content", "tool_calls_json", "observation_json", "completion_tokens", "prompt_tokens"]).to_pylist()
    sf = f.replace(".steps.", ".samples.")
    samples = {r["trial_id"]: r for r in pq.read_table(sf).to_pylist()} if Path(sf).exists() else {}
    by = collections.defaultdict(list)
    for s in steps: by[s["trial_id"]].append(s)
    c = collections.Counter(); nagent = []; ctoks = []; flags_by_trial = {}
    for tid, ss in by.items():
        ss.sort(key=lambda s: s["step_id"] or 0)
        ag = [s for s in ss if s["source"] == "agent"]
        nagent.append(len(ag)); tags = []
        calls = []
        for s in ag:
            msg = s["message"] or ""; rc = s["reasoning_content"] or ""
            tc = json.loads(s["tool_calls_json"]) if s["tool_calls_json"] else []
            if s["completion_tokens"]: ctoks.append(s["completion_tokens"])
            if not msg.strip() and not tc and not rc.strip(): c["empty_turn"] += 1; tags.append("empty_turn")
            if not tc: c["no_tool_turn"] += 1
            toks = SPECIAL.findall(msg)
            if toks:
                c["stray_tok_turn"] += 1; tags.append("stray:" + ",".join(sorted(set(toks))))
                if "<|end_think|>" in msg and "<|start_think|>" not in msg: c["close_no_open"] += 1
                if msg.count("<|start_think|>") > 1 or msg.count("<|end_think|>") > 1: c["multi_span"] += 1; tags.append("multi_span")
            if GIVEUP.search(msg): c["giveup_turn"] += 1; tags.append("giveup:" + GIVEUP.search(msg).group(0))
            for t in tc: calls.append(json.dumps([t.get("function_name"), t.get("arguments")], sort_keys=True))
            obs = s["observation_json"] or ""
            if re.search(r"(?i)(failed to parse|invalid (json|tool)|unknown tool|tool .* not found|malformed)", obs): c["tool_err"] += 1; tags.append("tool_err")
        # repeated identical consecutive calls
        run_len = best = 1
        for a, b in zip(calls, calls[1:]):
            run_len = run_len + 1 if a == b else 1; best = max(best, run_len)
        if best >= 3: c["trial_repeat3"] += 1; tags.append(f"repeat_call x{best}")
        dup_frac = 1 - len(set(calls)) / len(calls) if calls else 0
        if len(calls) >= 10 and dup_frac > 0.5: c["trial_dup50"] += 1; tags.append(f"dup_calls {dup_frac:.2f}")
        if not ag: c["trial_no_agent"] += 1; tags.append("no_agent_steps")
        smp = samples.get(tid)
        if smp:
            g = smp.get("grading") or {}
            det = json.loads(g.get("detail") or "{}")
            if det.get("error"): c["trial_error"] += 1; tags.append("error:" + str(det["error"])[:120])
        if tags: flags_by_trial[tid] = tags
        if tags:
            last = ag[-1] if ag else None
            flagged.append({"run": run, "trial": tid, "n_agent": len(ag), "reward": (samples.get(tid) or {}).get("metrics"), "tags": sorted(set(tags))[:12],
                            "last_msg": (last["message"] or "")[-400:] if last else None})
    rewards = [(r.get("metrics") or {}) for r in samples.values()]
    rw = [dict(m).get("reward") for m in rewards if m]
    st = {"run": run, "trials": len(by), "samples": len(samples), "mean_reward": round(statistics.mean([x for x in rw if x is not None]), 3) if rw else None,
          "agent_steps_med": statistics.median(nagent) if nagent else 0, "agent_steps_max": max(nagent) if nagent else 0,
          "ctok_p50": int(statistics.median(ctoks)) if ctoks else None, "ctok_max": max(ctoks) if ctoks else None, **c}
    stats.append(st); print(json.dumps(st), flush=True)
(T / "agent_stats.json").write_text(json.dumps(stats, indent=1))
(T / "agent_flagged.jsonl").write_text("\n".join(json.dumps(x) for x in flagged))
