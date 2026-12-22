import json
import os
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq

p = Path("/run/rigging/secrets/HF_TOKEN")
token = p.read_text().strip() if p.is_file() else os.environ.get("HF_TOKEN")
api = HfApi(token=token)

# Check exact upstream counts for sources currently < 5000
checks = [
    ("zhanli_li_dataworld_train_2k_part1", "Zhanli-Li/DataWorld-Train-2k-part1"),
    ("tasktrove_laion_toolscale_v4", "laion/toolscale-v4"),
    ("nvidia_nemotron_rl_sysbench_v1", "nvidia/Nemotron-RL-SysBench-v1"),
    ("alibaba_nlp_open_deepresearch", "Alibaba-NLP/Open-DeepResearch"),
    ("ai_and_termgrade_environments", "ai-and/termgrade-environments"),
    ("harness_hub_automation_adapter_envs", "harness-hub/automation-adapter-envs"),
    ("programgym_programgym_1648", "ProgramGym/programgym-1648"),
    ("fineenvs_geoguesser_tasks", "FineEnvs/geoguesser-tasks"),
    ("baidu_frontier_research_officerl_500", "baidu-frontier-research/OfficeRL-500"),
]

for slug, repo in checks:
    try:
        files = api.list_repo_files(repo, repo_type="dataset")
        pqs = [f for f in files if f.endswith(".parquet")]
        jsonls = [f for f in files if f.endswith(".jsonl")]
        if pqs:
            tot = 0
            for pf in pqs:
                lp = hf_hub_download(repo, pf, repo_type="dataset", token=token)
                tot += pq.ParquetFile(lp).metadata.num_rows
            print(f"{slug:45s} repo={repo:45s} parquet_rows={tot}")
        elif jsonls:
            tot = 0
            for jf in jsonls:
                lp = hf_hub_download(repo, jf, repo_type="dataset", token=token)
                with open(lp, encoding="utf-8", errors="replace") as f:
                    tot += sum(1 for ln in f if ln.strip())
            print(f"{slug:45s} repo={repo:45s} jsonl_rows={tot}")
        else:
            top = list(api.list_repo_tree(repo, repo_type="dataset", recursive=False))
            print(f"{slug:45s} repo={repo:45s} top_entries={len(top)} files={len(files)}")
    except Exception as exc:
        print(f"{slug:45s} repo={repo:45s} ERR={exc}")
