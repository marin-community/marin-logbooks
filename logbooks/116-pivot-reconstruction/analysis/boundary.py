import json, sys, collections
def norm(i):
    return {k: v for k, v in i.items() if k not in ("id", "call_id")}
def kind(i):
    t = i.get("type", "message")
    return t if t != "message" else "msg:" + i.get("role", "assistant")
for name in sys.argv[1:]:
    rows = []
    for l in open(name).read().split("\n")[:-1]:
        try: rows.append(json.loads(l))
        except Exception: pass
    key = (lambda r: (r.get("dataset") or r["agent_ref"]["name"], r["trajectory_id"]))
    groups = collections.defaultdict(list)
    for r in rows:
        comp = r.get("dataset") or r["agent_ref"]["name"]
        if any(t in comp for t in ("pivot", "toolcall", "argument")): groups[key(r)].append(r)
    end_kind = collections.Counter(); next_kind = collections.Counter(); act = collections.Counter(); notprefix = 0; total = 0; prev_of_end=collections.Counter()
    for k, rs in groups.items():
        L = max(rs, key=lambda r: len(r["responses_create_params"]["input"]))
        li = [norm(i) for i in L["responses_create_params"]["input"]]
        for r in rs:
            act[r["expected_action"]["type"]] += 1
            inp = r["responses_create_params"]["input"]
            n = len(inp); total += 1
            if [norm(i) for i in inp] != li[:n]: notprefix += 1; continue
            end_kind[kind(inp[-1])] += 1
            if n < len(li): next_kind[kind(li[n])] += 1
    print("==", name, "groups", len(groups), "rows", total, "notprefix", notprefix)
    print("  input ends with:", end_kind.most_common())
    print("  next item in longest:", next_kind.most_common())
    print("  action types:", act.most_common())

    runs = collections.Counter()
    for k, rs in groups.items():
        L = max(rs, key=lambda r: len(r["responses_create_params"]["input"]))
        items = L["responses_create_params"]["input"] + [dict(L["expected_action"])]
        cur = []
        for i in items:
            kd = kind(i)
            if kd in ("reasoning", "function_call", "msg:assistant", "function_call_batch", "message"):
                cur.append(kd)
            else:
                if cur: runs[tuple(cur)] += 1
                cur = []
        if cur: runs[tuple(cur)] += 1
    print("  turn shapes:", runs.most_common(12))
