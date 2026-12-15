"""Download every Snowball pilot training config from W&B and summarize its data draw settings."""
import hashlib, json, os, wandb
OUT = "/home/exedev/Documents/lf125/sbcfg"
api = wandb.Api(timeout=90)
runs = api.runs("marin-community/marin-long-loop", filters={"display_name": {"$regex": "^c150|^c500"}}, per_page=300)
rows = []
for r in runs:
    if "compile-prejob" in r.name:
        continue
    cfg = dict(r.config)
    path = f"{OUT}/cfg/{r.id}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(cfg, open(path, "w"), default=str)
    d = cfg.get("data") or {}
    t = cfg.get("trainer") or {}
    tt = t.get("trainer") or {}
    comps = d.get("components") or {}
    tw = d.get("train_weights")
    stage0 = tw[0][1] if isinstance(tw, list) and tw else (tw or {})
    tot = sum(stage0.values()) or 1.0
    o = cfg.get("optimizer") or {}
    rows.append(dict(
        name=r.name, state=r.state, created=r.created_at, steps=r.summary.get("_step"),
        seed=tt.get("seed"), data_seed=t.get("data_seed"), batch=tt.get("train_batch_size"), accum=t.get("gradient_accumulation_steps"),
        stop=cfg.get("stop_after_steps"), num_train_steps=tt.get("num_train_steps"), block=d.get("mixture_block_size"), start_step=d.get("mixture_start_step"),
        shuffle=d.get("shuffle"), perm=d.get("permutation_type"), split_shuffle=d.get("shuffle_before_trainval_split"), nval=len(d.get("num_validation_sequences") or {}),
        ncomp=len(comps), comp_order=hashlib.sha1("\n".join(comps).encode()).hexdigest()[:10],
        comp_full=hashlib.sha1(json.dumps(comps, sort_keys=False, default=str).replace("marin-rno2a", "BKT").replace("marin-us-east-02a", "BKT").encode()).hexdigest()[:10],
        nstages=len(tw) if isinstance(tw, list) else 1, nweights=len(stage0), weights_order=hashlib.sha1("\n".join(stage0).encode()).hexdigest()[:10],
        weights_hash=hashlib.sha1(json.dumps(sorted(stage0.items())).encode()).hexdigest()[:10],
        pretrain=sum(v for k, v in stage0.items() if k.startswith("pretrain/")) / tot, identity=stage0.get("sft/source/identity-data", 0) / tot,
        tokenizer=d.get("tokenizer"), init=tt.get("initialize_from"), commit=cfg.get("git_commit"), dirty=cfg.get("git_dirty"),
        lr=o.get("learning_rate"), adam_lr=o.get("adam_lr"), sched=o.get("lr_schedule"), decay=o.get("decay"), warmup=o.get("warmup"), clip=o.get("global_grad_norm"),
        opt_keys=sorted(k for k in o if k not in ("learning_rate", "adam_lr")), param_dtype=(tt.get("mp") or {}).get("param_dtype"),
        special_mult=t.get("special_token_lr_multiplier"), ckpt=(tt.get("checkpointer") or {}).get("base_path"),
    ))
json.dump(rows, open(f"{OUT}/summary.json", "w"), indent=1)
print(len(rows))
