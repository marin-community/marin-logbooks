"""Scan non-agentic generation outputs for pathologies; write per-run stats and flagged examples."""
import glob, json, re, sys, zlib, statistics
from pathlib import Path
import pyarrow.parquet as pq

T = Path(sys.argv[1]); FLAT = T / "flat"
SPECIAL = re.compile(r"<\|[^|>\s]{1,40}\|>|</?think>")
CJK = re.compile(r"[぀-ヿ一-鿿가-힯]")
CYR = re.compile(r"[Ѐ-ӿ]")
IDENT = re.compile(r"\b(I am|I'm) (Claude|ChatGPT|GPT-4|Qwen|Llama|Gemini|DeepSeek|an AI (?:model )?(?:developed|created|trained) by \w+)", re.I)
GIVEUP = re.compile(r"(I (?:cannot|can't|am unable to) (?:solve|determine|compute|find)|I'?ll (?:just )?(?:guess|go with)|given the time constraints|I give up|Let'?s just guess)", re.I)
META = re.compile(r"(the user (?:asks|wants|is asking)|we need to (?:output|produce|answer)|as an AI)", re.I)

def tail_loop(o):
    """Detect a short unit repeated >=6 times at the end of the output."""
    tail = o[-3000:]
    if len(tail) < 300: return None
    r = len(zlib.compress(tail.encode())) / len(tail.encode())
    m = re.search(r"(.{8,300}?)\1{5,}$", tail, re.S)
    return (r, m.group(1)[:120] if m else None)

def norm_name(f):
    n = Path(f).name.split(".")[0]
    n = re.sub(r"^\d{8}-\d{6}-mochi-sft-step400407-", "", n)
    n = re.sub(r"-[0-9a-f]{32}", "", n)
    return n

rows_out, flagged = [], []
for f in sorted(glob.glob(str(FLAT / "*.samples.parquet"))):
    t = pq.read_table(f)
    kinds = set(t.column("kind").to_pylist())
    if kinds == {"agentic"}: continue
    run = norm_name(f)
    recs = t.select(["task", "doc_id", "kind", "output", "extracted", "correct", "target_text", "filter", "prompt_messages"]).to_pylist()
    gen = [r for r in recs if r["kind"] == "generation"]
    st = {"run": run, "n": len(recs), "n_gen": len(gen),
          "acc": round(sum(bool(r["correct"]) for r in recs) / max(1, len(recs)), 3)}
    if gen:
        lens = [len(r["output"] or "") for r in gen]
        st["len_med"] = int(statistics.median(lens)); st["len_p95"] = int(sorted(lens)[int(.95 * (len(lens) - 1))]); st["len_max"] = max(lens)
        cnt = lambda pred: sum(1 for r in gen if pred(r))
        st["empty"] = cnt(lambda r: not (r["output"] or "").strip())
        st["ge100k"] = cnt(lambda r: len(r["output"] or "") >= 100_000)
        st["no_extract"] = cnt(lambda r: (r["output"] or "").strip() and r["extracted"] in (None, "", "null", "[invalid]"))
        st["special_tok"] = cnt(lambda r: SPECIAL.search(r["output"] or ""))
        st["cjk"] = cnt(lambda r: len(CJK.findall(r["output"] or "")) > 5 and not CJK.search(str(r["prompt_messages"])))
        st["cyr"] = cnt(lambda r: len(CYR.findall(r["output"] or "")) > 20 and not CYR.search(str(r["prompt_messages"])))
        st["identity"] = cnt(lambda r: IDENT.search(r["output"] or ""))
        st["giveup"] = cnt(lambda r: GIVEUP.search(r["output"] or ""))
        loops = 0
        for r in gen:
            o = r["output"] or ""
            tl = tail_loop(o)
            tags = []
            if tl and (tl[1] or tl[0] < 0.08): loops += 1; tags.append(f"loop(z={tl[0]:.3f},unit={tl[1]!r})")
            if SPECIAL.search(o): tags.append("special:" + ",".join(sorted(set(SPECIAL.findall(o))))[:80])
            if len(CJK.findall(o)) > 5 and not CJK.search(str(r["prompt_messages"])): tags.append("cjk")
            if IDENT.search(o): tags.append("identity:" + IDENT.search(o).group(0))
            if GIVEUP.search(o): tags.append("giveup:" + GIVEUP.search(o).group(0))
            if not o.strip(): tags.append("empty")
            if len(o) >= 100_000: tags.append(f"len={len(o)}")
            if tags:
                flagged.append({"run": run, "task": r["task"], "doc_id": r["doc_id"], "correct": r["correct"], "tags": tags,
                                "len": len(o), "head": o[:300], "tail": o[-500:]})
        st["tail_loop"] = loops
    rows_out.append(st); print(json.dumps(st), flush=True)

(T / "gen_stats.json").write_text(json.dumps(rows_out, indent=1))
(T / "gen_flagged.jsonl").write_text("\n".join(json.dumps(x) for x in flagged))
