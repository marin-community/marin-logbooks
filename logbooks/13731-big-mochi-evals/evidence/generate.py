"""Rebuild the December 21 figures and the table from aggregate files."""
import csv
import json
from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import correlation, mean

PROOF_SHA = "a79ca6e07dbc"
GLM_MODE = "latest-valid"  # Set to "held" to suppress mixed runs. Full pinned results take priority.
BASE, AFF, OLD, NEM, PIN = "f6e7bcf5432c", "c8017f0c3ed3", "71f8cf60b8ff", "a7867cb1bec0", "77ab3052196e"
OUT = Path(__file__).resolve().parent
GLM = "glm-5.3-flash"
SFT = "mochi-sft-step400407"
DP = [SFT] + [f"{SFT}-big-mochi-rl-step{i}" for i in (105, 150, 200)] + ["marin-snowball-67b-a2b-v0.1"]
SUPER = "nvidia-nemotron-3-super-120b-a12b-bf16"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


SIZES = {
    **dict.fromkeys(DP[:4], "535B · 23B active"),
    DP[4]: "67B · 2B active",
    GLM: "320B · 18B active",
    "qwen3.8-27b": "27B",
    "k2-horizon-375b-a23b": "375B · 23B active",
    "mistral-large-4-1t-a52b": "1T · 52B active",
    "beam-1.0-501b-a23b-nvfp4": "501B · 23B active",
    "inkling-2-small": "594B · 17B active",
    "gemma-4-31b-it": "31B",
    "trinity-large-thinking": "398B · 13B active",
    "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16": "120B · 12B active",
    SUPER: "120B · 12B active",
    "muse-glimmer-30b": "30B",
    "command-a-plus-05-2026-bf16": "218B · 25B active",
    "granite-4.2-30b": "30B",
}


BENCHMARKS = {
    "tb2": ("Terminal-Bench 2.1", "https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2-1/6"),
    "swebench-pro-hard": (
        "SWE-bench Pro Hard",
        "https://github.com/scaleapi/SWE-bench_Pro-os/blob/66f92766bba642462d4bbe5479e83f91f9211862/v2/hard51_ids.txt",
    ),
    "swebench-science": ("SWE-bench Science", "https://huggingface.co/datasets/OpenMOSS-Team/SWE-bench-Science"),
    "gpqa-diamond": ("GPQA Diamond", "https://arxiv.org/abs/2311.12022"),
    "supergpqa-2500": ("SuperGPQA", "https://huggingface.co/datasets/m-a-p/SuperGPQA"),
    "arc-agi-2": ("ARC-AGI-2", "https://github.com/arcprize/ARC-AGI-2"),
    "genomeqa": ("GenomeQA", "https://huggingface.co/datasets/HuggingFaceBio/genomeqa"),
    "pdbthink": (
        "PDBThink",
        "https://github.com/Open-Athena/pdbthink/tree/1bf06a464b2eab2f1e16c4dd16714314f225e196/docs/benchmark-report/questions",
    ),
    "frontierscience-olympiad": (
        "FrontierScience Olympiad",
        "https://huggingface.co/datasets/openai/frontierscience/tree/25ed67db7da8f4591484e764008ff585544f5a30/olympiad",
    ),
    "frontierscience-research": (
        "FrontierScience Research",
        "https://huggingface.co/datasets/openai/frontierscience/tree/25ed67db7da8f4591484e764008ff585544f5a30/research",
    ),
    "imo-proofbench": (
        "IMO ProofBench",
        "https://github.com/google-deepmind/superhuman/blob/9b620a92886b3a7655b30ddcfe36e725e9596509/imobench/proofbench_v2.csv",
    ),
    "facts-grounding-v2": ("FACTS Grounding v2", "https://www.kaggle.com/benchmarks/google/facts-grounding"),
    "simpleqa-verified": ("SimpleQA Verified", "https://huggingface.co/datasets/google/simpleqa-verified"),
    "mrcr": ("MRCR", "https://huggingface.co/datasets/openai/mrcr/tree/f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"),
    "multichallenge": ("MultiChallenge", "https://huggingface.co/datasets/ScaleAI/MultiChallenge"),
    "longbench-v2": ("LongBench v2", "https://huggingface.co/datasets/zai-org/LongBench-v2"),
    "ifbench": ("IFBench", "https://huggingface.co/datasets/allenai/IFBench_test"),
    "physics-verified": ("Physics Verified", "https://huggingface.co/datasets/yale-nlp/physics-verified"),
    "ds-1000": (
        "DS-1000",
        "https://github.com/penfever/harbor-datasets/tree/cedf53d7193626b466c856b5021c4056106bfd84/datasets/ds1000",
    ),
    "livecodebench": (
        "LiveCodeBench v6",
        "https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
    ),
    "swebench-multilingual": (
        "SWE-bench Multilingual",
        "https://github.com/harbor-framework/harbor-datasets/tree/19fb29e2b4d1e24615f620541b1a91461c00f5c5/datasets/swebench_multilingual",
    ),
    "imo-answerbench": (
        "IMO AnswerBench",
        "https://github.com/google-deepmind/superhuman/blob/9b620a92886b3a7655b30ddcfe36e725e9596509/imobench/answerbench_v2.csv",
    ),
    "ot-tblite": (
        "OT-TBLite",
        "https://github.com/open-thoughts/OpenThoughts-TBLite/tree/f075e463472c7790b85793b392dff1fff20cc0e3",
    ),
}
NAMES = {key: name for key, (name, _) in BENCHMARKS.items()}
CSS = """
.marin26{--bg:#BDB1A5;--bg-paper:#dccfc3;--bucket-paper:#f1e8df;--text:#1f1e1b;--accent:#9e6d43;--warm:rgba(158,109,67,.06);--rule:rgba(158,109,67,.12);--ink:rgba(31,30,27,.75);--serif:Georgia,'Times New Roman',serif;color:var(--text);font:1rem/1.48 'Lato',-apple-system,BlinkMacSystemFont,sans-serif;max-width:100%;min-width:0}
.marin26 .table-scroll{position:relative;overflow-x:auto;margin:0;border:1px solid rgba(158,109,67,.2);border-radius:8px;background:var(--bucket-paper)}
.marin26 .table-scroll table{table-layout:auto;width:100%;margin:0;border:0;border-spacing:0;border-collapse:separate;background:transparent;line-height:1.26}
.marin26 .table-scroll :is(th,td){box-sizing:border-box;border:0;border-bottom:1px solid var(--rule);padding:13px 12px;text-align:center;vertical-align:middle;background:transparent}
.marin26 .table-scroll th{font:600 .75rem/1.42 'Lato',sans-serif;text-transform:uppercase;letter-spacing:.06em;color:var(--ink)}
.marin26 .table-scroll thead th{border-bottom:1px solid rgba(31,30,27,.25)}
.marin26 .table-scroll th[scope=col]{min-width:146px;vertical-align:bottom}
.marin26 .table-scroll td{font:.93rem/1.4 'SF Mono','Menlo','Consolas',monospace;font-variant-numeric:tabular-nums;color:#333;white-space:nowrap}
.marin26 .table-scroll .fixed{position:sticky;left:0;z-index:2;text-align:left;background:var(--bucket-paper);padding-left:18px;min-width:min(272px,48vw);max-width:min(272px,48vw);box-shadow:1px 0 var(--rule)}
.marin26 .table-scroll th[scope=row]{text-transform:none;font-size:.94rem;font-weight:600;letter-spacing:0;color:#191919}
.marin26 .table-scroll small{display:block;font:400 .76rem/1.4 'Lato',sans-serif;letter-spacing:0;text-transform:none;color:#61594f;margin-top:3px}
.marin26 .table-scroll .band,.marin26 .table-scroll tr.values>:nth-child(n+2):nth-child(-n+5){background:var(--warm)}
.marin26 .table-scroll .band,.marin26 .table-scroll tr.values>:nth-child(5){border-right:1.5px solid rgba(141,130,118,.45)}
.marin26 .table-scroll .section th{background:var(--warm);text-align:left;padding:0}
.marin26 .section span,.marin26 .category span,.marin26 .group{position:sticky;left:18px;display:inline-block;max-width:78vw}
.marin26 .table-scroll .section span{padding:18px 0;font:normal 1.26rem/1.3 var(--serif);letter-spacing:0;text-transform:none;color:var(--text)}
.marin26 .table-scroll .category th{text-align:left;padding:14px 0 8px;color:#865933;letter-spacing:.11em}
.marin26 .table-scroll .baseline{text-align:left;padding-left:24px}
.marin26 .table-scroll tr.values:hover{background:rgba(255,255,255,.06)}
.marin26 .table-scroll .avg>*{border-top:1px solid rgba(31,30,27,.25);padding-block:18px}
.marin26 .table-scroll .avg,.marin26 .table-scroll .avg .fixed{background:var(--bg-paper)}
.marin26 sup{position:absolute;color:#865933;font-size:.66rem;margin-left:2px}
.marin26 .guide{display:flex;justify-content:space-between;gap:1em;margin:0 0 12px;font-size:.88rem}
.marin26 .notes{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));gap:14px 34px;margin:24px 0}
.marin26 .notes p,.marin26 .pointer{font:400 .88rem/1.56 'Lato',sans-serif;margin:0;color:#342f29;overflow-wrap:anywhere}
.marin26 .pointer{border-top:1px solid rgba(31,30,27,.25);padding-top:13px}
.marin26 .gain{--delta:#116452;--wash:rgba(25,112,88,.09)}
.marin26 .loss{--delta:#923f2f;--wash:rgba(160,64,42,.08)}
.marin26 .same{--delta:#62584e;--wash:rgba(31,30,27,.04)}

.marin26 td[data-delta]::after{content:attr(data-delta);display:inline-block;text-align:center;min-width:4.2em;margin-left:10px;padding:3px 1px;border-radius:3px;font-size:.77rem;color:var(--delta);background:var(--wash)}
.marin26 td[data-delta]{white-space:nowrap}
@media print{.marin26 .hint{display:none}.marin26 .table-scroll{overflow:visible}.marin26{print-color-adjust:exact}}
.marin26 .table-scroll th[scope=col] a{display:block;max-width:155px;margin:auto;color:var(--text);text-transform:none;font-size:.86rem;letter-spacing:0;line-height:1.28;text-decoration:underline;text-decoration-color:#bca38e;text-underline-offset:3px;overflow-wrap:anywhere}
.marin26 .table-scroll th[scope=col] a:hover{color:#865933}
.marin26 .table-scroll th[scope=row] small{font-size:.81rem;line-height:1.5;margin-top:5px}
.marin26 .table-scroll small b{color:#503924;font-weight:700}
.marin26 .table-scroll small.legend{font-size:.84rem;margin-top:6px}
.marin26 .table-scroll .legend b{color:var(--delta)}
.marin26 .overview{max-width:1190px;margin-inline:auto;background:var(--bucket-paper);border-radius:8px;padding:clamp(16px,2.4vw,42px);margin-bottom:36px;border:1px solid rgba(158,109,67,.2)}
.marin26 .overview h2,.marin26 .evidence h2{font:normal 1.65rem/1.2 var(--serif);letter-spacing:-.02em;margin:0 0 10px}
.marin26 .overview p,.marin26 .evidence p{font:400 .92rem/1.48 'Lato',sans-serif;margin:0 0 14px}
.marin26 .plot{display:flex;align-items:stretch;gap:1.1%;height:375px;margin:0 2px 146px 64px;border-bottom:1px solid #85796b;background:linear-gradient(to top,rgba(90,70,50,.12) 1px,transparent 1px) 0 0/100% 25%}
.marin26 .result{flex:1;min-width:0;position:relative;--paint:#958b7e}
.marin26 .result.mochi{--paint:#136b5b;color:#0b594d;font-weight:700}
.marin26 .result.snow{--paint:#ad7342;color:#804719}
.marin26 .stick{background:var(--paint);height:calc(var(--score)*1.25);position:absolute;bottom:0;left:3%;width:94%;border-radius:3px 3px 0 0}
.marin26 .stick b{position:absolute;bottom:calc(100% + 5px);left:50%;transform:translateX(-50%);font-size:.9rem;font-variant-numeric:tabular-nums}
.marin26 .result .model{position:absolute;top:calc(100% + 10px);right:50%;transform-origin:right top;transform:rotate(-43deg);white-space:nowrap;font-size:.84rem;line-height:1.1}
.marin26 .overall .chartnote{margin:0;font-size:.8rem;color:#655749}
@media screen and (max-width:1100px){
.marin26 .plot{display:block;background:none;margin:20px 0;height:auto;border:0}
.marin26 .result{display:grid;grid-template-columns:35% 1fr;align-items:center;min-height:34px;gap:10px}
.marin26 .result .model,.marin26 .stick,.marin26 .stick b{position:static;transform:none}
.marin26 .result .model{white-space:normal;font-size:.8rem}
.marin26 .result .stick{position:relative;width:var(--score);height:15px;border-radius:0 2px 2px 0}
.marin26 .stick b{position:absolute;left:calc(100% + 7px);top:50%;bottom:auto;transform:translateY(-50%);font-size:.8rem}}
@media print{.marin26 .overall{print-color-adjust:exact}}
.marin26 .race{display:grid;grid-template-columns:1fr minmax(85px,32%) 1fr;gap:0 10px;align-items:stretch;--row:30px}
.marin26 .race .cap{font-weight:700;font-size:.94rem;border-bottom:1px solid #bcae9f;padding-bottom:8px;margin:10px 0}

.marin26 .entry{display:grid;align-items:center;grid-template-columns:1.6em 1fr 4em;gap:10px;height:var(--row);font-size:.91rem;line-height:1.15;font-variant-numeric:tabular-nums}
.marin26 .entry.right{grid-template-columns:4em 1fr 1.6em}
.marin26 .entry .num,.marin26 .entry .pct{text-align:right;font:normal .83rem Menlo,monospace}
.marin26 .entry.right .num{text-align:left}
.marin26 .entry.right .pct{grid-area:1/1;text-align:left}
.marin26 .entry.right .num{grid-area:1/3}
.marin26 .entry.mochi,.marin26 .entry.mochi span{color:#0c6155;font-weight:700}
.marin26 .entry.snow{color:#8a4c19}
.marin26 .race svg{display:block;width:100%;height:100%;min-height:0;overflow:visible}
.marin26 .race path{fill:none;stroke:#aa9e90;stroke-width:1.6;vector-effect:non-scaling-stroke;stroke-linecap:round}
.marin26 .race path.snow{stroke:#ac6d31}
.marin26 .race path.mochi{stroke:#177565;stroke-width:3.5}
.marin26 .reading{border-top:1px solid #bcae9f;padding-top:16px;margin-top:14px;display:grid;grid-template-columns:1fr 1fr;gap:28px}
.marin26 .reading p{margin:0}
.marin26 .evidence{margin-top:32px}
.marin26 .audit-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:18px 30px}
.marin26 .audit-grid p{font-size:.86rem;margin:0;padding-top:9px;border-top:1px solid rgba(31,30,27,.21)}
.marin26 .audit-grid strong{display:block;font-size:.96rem;margin-bottom:4px}
.marin26 .audit-grid b{color:#4b3827}
.marin26 .table-scroll .snowhead{background:rgba(158,109,67,.1)}
@media(max-width:1000px){.marin26 .audit-grid{grid-template-columns:repeat(2,1fr)}.marin26 .race{--row:37px;grid-template-columns:1fr 20% 1fr}}
@media(max-width:760px){.marin26 .audit-grid,.marin26 .reading{grid-template-columns:1fr;gap:12px}.marin26 .race{--row:42px;grid-template-columns:minmax(0,1fr) 16% minmax(0,1fr);column-gap:5px}.marin26 .race .entry,.marin26 .race .entry.right{grid-template-columns:1.4em 1fr;font-size:.75rem;gap:5px;overflow-wrap:anywhere}.marin26 .entry .pct{display:none}.marin26 .entry.right .num{grid-area:1/1}.marin26 .entry .num{font-size:.72rem}.marin26 .race .cap{font-size:.77rem}}
@media print{.marin26 .overview{max-width:1580px}.marin26 .overview p{font-size:1.08rem}}
.marin26 .comparison{display:grid;grid-template-columns:1.8fr 1fr;gap:28px;align-items:center}
.marin26 .comparison svg{display:block;width:100%;font:15px 'Lato',sans-serif;fill:#332d27}
.marin26 .comparison .grid{stroke:#d6c7b9;stroke-width:1}
.marin26 .comparison text.axis{fill:#62564c;font-size:14px}
.marin26 .comparison a,.marin26 .table-scroll .aa a{color:#704822;text-decoration:underline;text-underline-offset:3px}
.marin26 .comparison strong{color:#11574b;font-size:inherit;white-space:nowrap}
.marin26 .table-scroll .aa td{background-color:#eee4d8}
@media(max-width:950px){.marin26 .comparison{grid-template-columns:1fr;gap:12px}.marin26 .scatter{overflow-x:auto}.marin26 .comparison svg{min-width:510px}}

.marin26 .behavior .panels{display:grid;grid-template-columns:1fr 1.8fr;gap:5%;margin:24px 0;font: .9rem 'Lato',sans-serif}
.marin26 .behavior h3{font:normal 1.2rem var(--serif);margin:0 0 12px;letter-spacing:0;text-transform:none}
.marin26 .behavior .counts,.marin26 .behavior .gains{display:grid;grid-template-columns:auto 1fr;align-items:center;gap:16px 12px}
.marin26 .behavior .gains{grid-template-columns:auto 1fr 1fr}
.marin26 .behavior .counts>span:nth-child(-n+2),.marin26 .behavior .gains>span:nth-child(-n+3){color:#675c51;font-size:.83rem}
.marin26 .behavior .measure{display:flex;align-items:center;padding-right:3.4em;gap:6px}
.marin26 .behavior i{height:14px;flex:none;border-radius:2px}
.marin26 .behavior b{font-variant-numeric:tabular-nums}
.marin26 .behavior .method{font-size:.83rem;color:#61594f;margin-bottom:0}
@media(max-width:880px){.marin26 .behavior .panels{grid-template-columns:1fr;gap:24px}.marin26 .behavior .gains{grid-template-columns:30% 1fr 1fr;gap:12px 6px;font-size:.8rem}}
.marin26 .mini svg{display:block;width:100%;min-width:740px;font:15px 'Lato',sans-serif;fill:#584f47}
.marin26 .mini .trace{stroke:#116452;stroke-width:3;fill:none;stroke-linejoin:round}
.marin26 .mini .value{paint-order:stroke;stroke:var(--bucket-paper);stroke-width:5px;fill:#11584c;font:700 16px 'Lato',sans-serif}
.marin26 .mini circle{fill:#116452;stroke:var(--bucket-paper);stroke-width:2}
.marin26 .mini .mini-source{font-size:.82rem;color:#61594f;margin:8px 0 0}
.marin26 .mini a{color:#704822}
.marin26 .mini .trend{overflow-x:auto}
.marin26 .table-scroll a.benchmark-source{color:inherit;font:inherit;text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:3px;text-decoration-color:#bca38e}
.marin26 .table-scroll a.benchmark-source:is(:hover,:focus-visible){color:#794c28;text-decoration-color:currentColor}
.marin26 code{font-size:.89em;background:none;padding:0}
@media screen{
.marin26 .table-scroll{container-type:inline-size;isolation:isolate}
.marin26 .table-scroll table{--label:272px;--step:146px;--base:156px;--locked:calc(var(--label) + 4 * var(--step));width:calc(var(--locked) + 14 * var(--base));table-layout:fixed}
.marin26 colgroup:first-child{width:var(--label)}
.marin26 colgroup:nth-child(2){width:var(--step)}
.marin26 .table-scroll th[scope=col],.marin26 .table-scroll .fixed{min-width:0;max-width:none}
.marin26 .table-scroll thead tr:first-child .band,
.marin26 .table-scroll thead tr:last-child th:nth-child(-n+4),
.marin26 .table-scroll tbody tr:is(.values,.aa) td:nth-of-type(-n+4):nth-child(n+2){
position:sticky;left:calc(var(--label) + var(--slot,0) * var(--step));z-index:1;background-color:var(--paper,#ece1d6)}
.marin26 .table-scroll tr.avg{--paper:#d8c9bb}
.marin26 .table-scroll tr.aa{--paper:#eee4d8}
.marin26 thead tr:last-child th:nth-child(2),.marin26 td:nth-of-type(2){--slot:1}
.marin26 thead tr:last-child th:nth-child(3),.marin26 td:nth-of-type(3){--slot:2}
.marin26 thead tr:last-child th:nth-child(4),.marin26 td:nth-of-type(4){--slot:3}
.marin26 .group{left:calc(var(--locked) + 12px)}
.marin26 .table-scroll .baseline{padding-left:12px}
.marin26 .table-scroll .aa td:nth-of-type(4){border-right:1.5px solid rgba(141,130,118,.45)}
@container (max-width:1100px){
.marin26 .table-scroll table{--label:clamp(150px,24cqw,230px);--step:clamp(68px,13cqw,130px)}
.marin26 .table-scroll :is(td,th){padding-inline:5px}
.marin26 .table-scroll .fixed{padding-left:10px}
}
@container (max-width:930px){
.marin26 .table-scroll table{--step:12cqw}
.marin26 td[data-delta]::after{display:block;width:fit-content;min-width:0;margin:4px auto 0;padding:2px 4px}
.marin26 .table-scroll thead tr:last-child th:nth-child(-n+4) small{display:none}
.marin26 .table-scroll th[scope=col]{overflow-wrap:anywhere}
}
@container (max-width:640px){
.marin26 .table-scroll table{--label:27cqw;--step:12cqw;--base:25cqw}
.marin26 .table-scroll :is(td,th){padding:10px 1px;font-size:clamp(.63rem,3.1cqw,.86rem);letter-spacing:0}
.marin26 .table-scroll th.fixed,.marin26 .table-scroll th[scope=row]{font-size:clamp(.66rem,3.25cqw,.84rem);padding-left:5px;overflow-wrap:anywhere;text-transform:none}
.marin26 .table-scroll th[scope=col] a,.marin26 .table-scroll small,.marin26 .table-scroll th[scope=row] small,.marin26 .table-scroll small.legend{font-size:clamp(.6rem,3cqw,.76rem);line-height:1.25}
.marin26 .table-scroll td[data-delta]::after{font-size:.9em;padding:2px 0}
.marin26 .table-scroll sup{font-size:.55rem;margin-left:0}
.marin26 .table-scroll .group{width:22cqw;left:calc(var(--locked) + 3px)}
.marin26 .table-scroll .baseline{padding-left:3px}
}
}
@media(max-width:700px){.marin26 .guide{font-size:.8rem;gap:.4em;flex-wrap:wrap}}
"""


def index_comparison(models, scores, sources):
    """Compare the 23-benchmark mean with the frozen AA Progress Index v1 snapshot."""
    records = {r["model"]: r for r in rows(OUT / "progress_index.csv")}
    assert records.keys() == set(models) and {r["version"] for r in records.values()} == {"1"}
    values = {m: float(r["score"]) for m, r in records.items() if r["score"] and m in scores}
    matched = [m for m in values if sources[m][0] == records[m]["aa_repository"]]
    assert len(matched) == 12 and len(values) == 13

    def coefficient(keys, method="linear"):
        return correlation([values[m] for m in keys], [scores[m] for m in keys], method=method)

    grid = []
    for v in range(30, 76, 10):
        y = 420 - 8 * (v - 25)
        grid.append(
            f'<path class="grid" d="M60 {y}H710"/><text class="axis" x="48" y="{y + 5}" text-anchor="end">{v}</text>'
        )
    for v in range(220, 321, 20):
        x = 60 + 6.5 * (v - 220)
        grid.append(
            f'<path class="grid" d="M{x} 35V380"/><text class="axis" x="{x}" y="405" text-anchor="middle">{v}</text>'
        )
    points = []
    cells = []
    for m in models:
        r = records[m]
        if m not in values:
            cells.append("<td>—</td>")
            continue
        name = r["aa_name"]
        x = 60 + 6.5 * (values[m] - 220)
        y = 420 - 8 * (100 * scores[m] - 25)
        label = name.split(" (")[0].removesuffix(" 120B A12B").removesuffix(" 375B A23B")
        dx, dy = {
            "Inkling 2 Small": (-11, 4),
            "Mistral Large 4": (-4, -13),
            "Qwen3.8 27B": (-34, -15),
            "Beam 1.0": (-11, 9),
            "GLM-5.3-Flash": (-3, 23),
            "Muse Glimmer": (-10, -8),
            "Nemotron 3.5 Super VL": (9, -9),
            "Gemma 4 31B": (-11, 5),
            "K2 Horizon": (11, 5),
            "Nemotron 3 Super": (11, 5),
            "Granite 4.2 30B": (15, -6),
            "Trinity Large Thinking": (14, 6),
            "Command A+": (11, 7),
        }[label]
        anchor = "end" if dx < 0 else "start"
        color = "#106354" if m in matched else "#985a25"
        suffix = "" if m in matched else "*"
        points.append(
            f'<g><title>{name} · Progress Index {values[m]:.2f} · Marin {100 * scores[m]:.2f}%</title><circle cx="{x}" cy="{y}" r="5.5" fill="{color}"/><text x="{x + dx}" y="{y + dy}" text-anchor="{anchor}">{label}{suffix}</text></g>'
        )
        cells.append(f'<td><a href="{r["url"]}" title="{name}">{values[m]:.2f}{suffix}</a></td>')
    section = f"""<section class="overview comparison">
<div class="scatter"><svg viewBox="0 0 750 453" role="img" aria-label="Artificial Analysis Progress Index v1 versus Marin average score">
<text x="60" y="20">Marin average across 23 benchmarks (%)</text>
{"".join(grid)}{"".join(points)}
<text x="385" y="438" text-anchor="middle">Artificial Analysis Progress Index v1</text></svg></div>
<div><h2>Marin Policy Suite vs. AAII Progress Index v1</h2>
<p>Across 13 external models, Marin’s 23-benchmark average correlates strongly with the <a href="https://artificialanalysis.ai/evaluations/artificial-analysis-progress-index">Artificial Analysis Progress Index</a> (<strong>Pearson r = {coefficient(values):.2f}</strong> and <strong>Spearman ρ = {coefficient(values, "ranked"):.2f}</strong>).</p>
<p>We used each model’s highest published index score as of Dec 21, 2026. Reasoning settings may differ. We found no published scores for Mochi or Snowball.</p>
<p>* Marin used Beam 1.0 NVFP4. Artificial Analysis lists the original weights. Excluding Beam gives r = {coefficient(matched):.2f} and ρ = {coefficient(matched, "ranked"):.2f}.</p></div></section>"""
    row = (
        '<tr class="aa"><th scope="row" class="fixed">AA Progress Index v1<small>Index points</small></th>'
        + "".join(cells)
        + "</tr>"
    )
    return section, row


def behavior_chart():
    mini = {(int(r["step"]), r["benchmark"]): r for r in rows(OUT / "eval_mini.csv")}
    data = rows(OUT / "mini_behavior.csv")
    totals = {}
    for step in (10, 30):
        subset = [r for r in data if int(r["step"]) == step]
        assert len(subset) == len({r["benchmark"] for r in subset}) == 23
        for r in subset:
            sft = mini[0, r["benchmark"]]
            rl = mini[step, r["benchmark"]]
            assert (sft["run_label"], rl["run_label"]) == (r["sft_run_label"], r["rl_run_label"])
            assert abs(float(r["points"]) - (float(rl["score"]) - float(sft["score"])) * 100 / 23) < 1e-8
        sums = {
            k: sum(float(r[k]) for r in subset)
            for k in (
                "points",
                "items",
                "sft_loop",
                "rl_loop",
                "loop_gain",
                "loop_loss",
                "cap_gain",
                "cap_loss",
                "other_chat",
                "agents",
            )
        }
        for key in ("loop", "cap"):
            sums[key] = sums[key + "_gain"] - sums[key + "_loss"]
        assert abs(sum(sums[k] for k in ("loop", "cap", "other_chat", "agents")) - sums["points"]) < 1e-8
        totals[step] = sums
    early, last = totals.values()
    assert early["items"] == last["items"] and early["sft_loop"] == last["sft_loop"]

    def bar(value, scale, label, color):
        assert 0 <= value <= scale
        return f'<span class="measure"><i style="width:{100 * value / scale:.3f}%;background:{color}"></i><b>{label}</b></span>'

    green = "#116452"
    counts = "".join(
        f"<span>{name}</span>" + bar(n, last["sft_loop"], f"{n:.0f}", green)
        for name, n in (("SFT", last["sft_loop"]), ("RL 10", early["rl_loop"]), ("RL 30", last["rl_loop"]))
    )
    contributions = []
    for key, name in (
        ("loop", "Repetitive cutoffs"),
        ("cap", "Other empty cutoffs"),
        ("other_chat", "Other chat changes"),
        ("agents", "Agent tasks"),
    ):
        contributions.append(f"<span>{name}</span>")
        for t in (early, last):
            contributions.append(bar(t[key], 3.5, f"{t[key]:+.2f}", green if key == "loop" else "#a78565"))
    return f"""<section class="overview behavior">
<h2>Fewer repetitive cutoffs as RL progressed</h2>
<p>Fewer repetitive cutoffs accounted for {early["loop"]:.2f} points at step 10. By step 30, the net contribution reached <strong>{last["loop"]:.2f} of the {last["points"]:.2f} points gained over SFT ({last["loop"] / last["points"]:.0%})</strong>.</p>
<div class="panels"><div><h3>Repetitive cutoffs</h3>
<div class="counts"><span>Stage</span><span>Items out of {last["items"]:.0f}</span>{counts}</div></div>
<div><h3>Net gain over SFT on Eval Mini</h3>
<div class="gains"><span>Source of change</span><span>RL 10</span><span>RL 30</span>{"".join(contributions)}
<b>Total points</b><b>{early["points"]:+.2f}</b><b>{last["points"]:+.2f}</b></div></div></div>
<p>At step 30, Mochi gained {last["loop_gain"]:.2f} points by finishing answers where SFT had repeated itself and run out of tokens. New repetitive cutoffs cost {last["loop_loss"]:.2f} points.</p>
<p class="method">We matched items across 17 chat benchmarks. We counted a repetitive cutoff when every attempt ran out of tokens without a final answer and at least half the passages sampled near the end repeated earlier text. The first two rows count switches to or from a completed answer. The six agent benchmarks contribute their score changes separately. These comparisons describe where scores changed and cannot establish what caused the gains.</p></section>"""


def mini_chart():
    """Plot only complete Mini evaluations with the same checkpoint-independent settings."""
    data = rows(OUT / "eval_mini.csv")
    steps = (0, 10, 30, 45, 55, 105, 130, 200)
    sha = "6829ab71a3c5a73da955f55659c6d5f4afcca189"
    benchmarks = (set(NAMES) - {"livecodebench"}) | {"livecodebench-sample"}
    assert len(data) == len(steps) * len(benchmarks)
    assert {r["git_sha"] for r in data} == {sha}
    assert {r["version"] for r in data} == {"marin-2026-11-30-mini"}
    assert len({r["runtime"] for r in data}) == 1
    assert all(int(r["n_scored"]) == int(r["n_attempted"]) > 0 and int(r["infra_errors"]) == 0 for r in data)
    for benchmark in benchmarks:
        assert (
            len(
                {
                    (r["evaluation_label"], r["metric"], r["n_attempted"])
                    for r in data
                    if r["benchmark"] == benchmark
                }
            )
            == 1
        )
    averages = {}
    for step in steps:
        group = [r for r in data if int(r["step"]) == step]
        assert {r["benchmark"] for r in group} == benchmarks
        assert len({r["checkpoint_label"] for r in group}) == 1
        averages[step] = 100 * mean(float(r["score"]) for r in group)

    def y(score):
        return 326 - 20 * (score - 32)

    ticks = []
    for level in range(32, 47, 2):
        ticks.append(
            f'<path d="M70 {y(level)}H1050" stroke="#d9cbbd"/><text x="54" y="{y(level) + 5}" text-anchor="end">{level}%</text>'
        )
    points = []
    labels = []
    for step, value in averages.items():
        x = 82 + step * 4.75
        height = y(value)
        points.append(f"{x},{height:.2f}")
        name = str(step) if step else "SFT"
        labels.append(
            f'<g text-anchor="middle"><path d="M{x} {height:.2f} V326" stroke="#ae9e8a" stroke-dasharray="3 5"/><circle cx="{x}" cy="{height:.2f}" r="6"/><text class="value" x="{x - 10 if step in (0, 10) else x}" y="{height - 14:.2f}">{value:.1f}</text><text x="{x}" y="350">{name}</text></g>'
        )
    gain = averages[200] - averages[0]
    return f"""<section class="overview mini">
<h2>Eval Mini over the Mochi training run</h2>
<p>Mochi gained <strong>{gain:.1f} points</strong> from SFT to RL step 200. The first 30 steps accounted for {averages[30] - averages[0]:.1f} points of that gain.</p>
<div class="trend"><svg viewBox="0 0 1100 394" role="img" aria-label="Eval Mini mean score by RL step">
<text x="70" y="20">Average score across 23 Mini benchmarks</text>
{"".join(ticks)}<polyline class="trace" points="{" ".join(points)}"/>{"".join(labels)}
<text x="550" y="382" text-anchor="middle">RL training step</text></svg></div>
<p class="mini-source">All eight checkpoints used the same <a href="https://github.com/marin-community/marin/tree/{sha}/experiments/evaluation/configs/mini_2026_11_30">Eval Mini suite</a> at <code>{sha[:12]}</code>. Mini uses fixed subsets and different budgets. Both Mini charts use these settings.</p></section>"""


def render_snapshot(selected, pinned, notes, sources):
    agentic = {"tb2", "swebench-pro-hard", "swebench-science", "ds-1000", "swebench-multilingual", "ot-tblite"}

    def category(key):
        return "Agentic" if key in agentic else "Chat &amp; Reasoning"

    sections = [sorted(keys, key=category) for keys in (list(NAMES)[:14], list(NAMES)[14:])]

    def avg(m, keys):
        scores = [selected[m, k]["score"] for k in keys]
        return None if None in scores else mean(scores)

    eligible = [m for m in SIZES if avg(m, sections[1]) is not None]
    shared = sections[0]
    scores = {m: avg(m, shared) for m in eligible}
    risk = {m: avg(m, sections[1]) for m in eligible}
    gaps = {m: risk[m] - scores[m] for m in eligible}
    ranking = sorted(eligible, key=lambda m: -scores[m])
    external = [m for m in ranking if m not in DP]
    names = dict(zip(DP[:4], ("Mochi SFT", "Mochi RL 105", "Mochi RL 150", "Mochi RL 200"), strict=True))
    for m, (repo, _) in sources.items():
        names[m] = repo.split("/")[1]
    chart_names = {
        m: names[m]
        .removeprefix("NVIDIA-")
        .removesuffix("-BF16")
        .removesuffix("-120B-A12B")
        .removesuffix("-NVFP4")
        .replace("-", " ")
        for m in ranking
    }
    chart_names[DP[4]] = "Marin Snowball 67B"
    chart_names["command-a-plus-05-2026-bf16"] = "Command A+ (May 2026)"
    chart_names["gemma-4-31b-it"] = "Gemma 4 31B IT"
    chart_names["granite-4.2-30b"] = "Granite 4.2 30B"
    chart_names[GLM] = "GLM-5.3-Flash"
    combined = shared + sections[1]
    inclusive = {m: avg(m, combined) for m in eligible}
    reranked = sorted(ranking, key=lambda m: -inclusive[m])

    models = DP + [m for m in reranked if m not in DP] + [m for m in SIZES if m not in eligible]

    def family_class(m):
        return "mochi" if m in DP[:4] else "snow" if m == DP[4] else ""

    def column(order, results, side):
        entries = []
        for rank, m in enumerate(order, 1):
            family = family_class(m)
            entries.append(
                f'<div class="entry {side} {family}" title="{results[m] * 100:.2f}%"><span class="num">{rank}</span><span>{chart_names[m]}</span><span class="pct">{results[m] * 100:.2f}</span></div>'
            )
        return "<div>" + "".join(entries) + "</div>"

    lines = []
    for m in sorted(ranking, key=lambda m: m in DP[:4]):
        start = ranking.index(m) + 0.5
        end = reranked.index(m) + 0.5
        family = family_class(m)
        lines.append(f'<path class="{family}" d="M0 {start} C38 {start} 62 {end} 100 {end}"/>')

    proof_source = selected[GLM, "imo-proofbench"].get("git_sha", "")[:12]
    older_proof = proof_source == PROOF_SHA
    proof_note = (
        " ‡ GLM-5.3-Flash uses a Dec 15 ProofBench run with an earlier judge parser." if older_proof else ""
    )
    if older_proof:
        chart_names[GLM] += " ‡"
    peer_gap = mean(gaps[m] for m in external)
    low, high = min(gaps[m] for m in DP[:4]), max(gaps[m] for m in DP[:4])
    bars = []
    for m in reranked:
        value = inclusive[m] * 100
        bars.append(
            f'<div class="result {family_class(m)}" style="--score:{value:.5f}%"><span class="model">{chart_names[m]}</span><div class="stick"><b>{value:.2f}</b></div></div>'
        )
    overall = f"""<section class="overview overall">
<h2>Overall ranking</h2>
<p>Average score (%) across {len(combined)} equally weighted benchmarks.</p>
<div class="plot">{"".join(bars)}</div>
<p class="chartnote">Marin 2026-12-10 · Nine benchmarks may overlap with Marin’s training data.{proof_note}</p>
</section>"""
    overview = f"""<section class="overview sensitivity">
<h2>Rankings with and without flagged benchmarks</h2>
<p>Each line follows one model as we add the nine benchmarks with potential training overlap.</p>
<div class="race">
<div class="cap">Without flagged benchmarks ({len(shared)})</div><div></div><div class="cap" style="text-align:right">All benchmarks ({len(combined)})</div>
{column(ranking, scores, "left")}
<svg aria-hidden="true" viewBox="0 0 100 {len(ranking)}" preserveAspectRatio="none">{"".join(lines)}</svg>
{column(reranked, inclusive, "right")}
</div>
<div class="reading">
<p><strong>Mochi RL 150 and RL 200 are nearly tied</strong> across all {len(combined)} benchmarks ({inclusive[DP[2]] * 100:.2f}% and {inclusive[DP[3]] * 100:.2f}%). Excluding the nine flagged benchmarks moves RL 150 from {reranked.index(DP[2]) + 1}th to {ranking.index(DP[2]) + 1}th. RL 200 stays in {ranking.index(DP[3]) + 1}th place.</p>
<p>Mochi’s four checkpoints score <strong>{low * 100:.1f}–{high * 100:.1f} points higher</strong> on the flagged benchmarks. The average gap across {len(external)} external models is {peer_gap * 100:.1f} points. The two sets also differ in difficulty and task mix.</p>
</div></section>"""
    evidence = "".join(f"<p><strong>{NAMES[b]}</strong>{notes[b]}</p>" for b in sections[1])

    def row(label, values, sub="", marks=(), kind="", source=None):
        strings = ["—" if v is None else f"{100 * v:.1f}" for v in values]
        best = max(float(s) for s in strings if s != "—")
        cells = []
        for i, (m, s) in enumerate(zip(models, strings, strict=True)):
            attrs = ""
            if 1 <= i <= 3:
                change = round((values[i] - values[0]) * 100, 1)
                direction = "gain" if change > 0 else "loss" if change < 0 else "same"
                delta = f"{change:+.1f}".replace("-", "−") if change else "0.0"
                attrs = f' class="{direction}" data-delta="{delta}" title="{delta} percentage points vs Mochi SFT"'
            if s != "—" and float(s) == best:
                s = f"<strong>{s}</strong>"
            if older_proof and m == GLM and label == NAMES["imo-proofbench"]:
                s += "<sup>‡</sup>"
            if m in marks:
                s += "<sup>†</sup>"
            cells.append(f"<td{attrs}>{s}</td>")
        if source:
            label = f'<a class="benchmark-source" href="{source}">{label}</a>'
        detail = f"<small>{sub}</small>" if sub else ""
        return f'<tr class="values {kind}"><th scope="row" class="fixed">{label}{detail}</th>{"".join(cells)}</tr>'

    comparison, index_row = index_comparison(models, inclusive, sources)
    parts = [
        '<div class="marin26">',
        overall,
        overview,
        mini_chart(),
        behavior_chart(),
        comparison,
        """
<div class="guide"><span>Marin scores (%) · <strong>Bold</strong> marks the highest score in each row.</span><span class="hint">Scroll for baselines →</span></div>
<div class="table-scroll" tabindex="0" role="region" aria-label="Marin benchmark scores in percent">
<table aria-label="Marin Mochi progression and open baselines, scores in percent">
<colgroup span="1"></colgroup><colgroup span="4"></colgroup><colgroup span="1"></colgroup><colgroup span="13"></colgroup>
<thead><tr><th rowspan="2" scope="col" class="fixed">Benchmark</th>
<th class="band" colspan="4" scope="colgroup"><span class="progression">Marin Mochi (535B-A23B) Progression</span><small class="legend">Points vs. SFT &nbsp; <b class="gain">+ gain</b> &nbsp; <b class="loss">− loss</b></small></th>
<th class="snowhead" scope="colgroup">Marin baseline</th><th class="baseline" colspan="13" scope="colgroup"><span class="group">Open baselines · Overall ranking</span></th></tr><tr>""",
    ]
    for i, m in enumerate(models):
        size = SIZES[m]
        name = names[m]
        if m in sources:
            repo, revision = sources[m]
            name = f'<a href="https://huggingface.co/{repo}/tree/{revision}" title="{repo} on Hugging Face">{name}</a>'
        style = ' class="band"' if i == 3 else ""
        parts.append(f'<th scope="col"{style}>{name}<small>{size}</small></th>')
    parts.append("</tr></thead><tbody>")
    parts.append(
        row(
            "Overall average",
            [inclusive.get(m) for m in models],
            f"All {len(combined)} benchmarks",
            kind="avg summary",
        )
    )
    parts.append(index_row)
    parts.append("</tbody>")
    for i, keys in enumerate(sections, 1):
        title = "Other 14 benchmarks · coverage varies" if i == 1 else "Nine benchmarks with exposure concerns"
        parts.append(
            f'<tbody><tr class="section"><th colspan="19" scope="rowgroup"><span>{i:02} &nbsp; Benchmarks with {title}</span></th></tr>'
        )
        for label, group in groupby(keys, key=category):
            parts.append(f'<tr class="category"><th colspan="19"><span>{label}</span></th></tr>')
            for key in group:
                parts.append(
                    row(
                        NAMES[key],
                        [selected[m, key]["score"] for m in models],
                        "",
                        [m for m in DP if selected[m, key]["fallback"]],
                        source=BENCHMARKS[key][1],
                    )
                )
        parts.append(row(f"Section {i} Macro Average", [avg(m, keys) for m in models], kind="avg"))
        parts.append("</tbody>")
    glm_note = (
        f"GLM-5.3-Flash used {PIN}."
        if pinned
        else "GLM-5.3-Flash is held."
        if GLM_MODE == "held"
        else f"GLM-5.3-Flash combines Dec 17 ({OLD}) and Dec 20 ({BASE}) runs. ‡ GLM ProofBench uses {proof_source}."
    )
    parts.append(f"""</table></div>
<section class="evidence"><h2>Training overlap in Section 2</h2>
<p>Counts cover the items we could match across datasets. A match alone cannot tell us whether the model trained on that example.</p>
<div class="audit-grid">{evidence}</div></section>
<div class="notes">
<p><strong>Policy and routing.</strong> <code>marin-2026-12-10</code> used <code>{BASE}</code>. Mochi (DP16) and Snowball (DP4) used session affinity at <code>{AFF}</code> where valid. † marks a fallback to the base run. Nemotron 3 Super used <code>{NEM}</code>. {glm_note}</p>
<p><strong>Scoring.</strong> Token limits and scoring rules vary by benchmark. We retain verifier scores at agent deadlines. We calculate averages, ranks and changes before rounding.</p>
</div>
<p class="pointer"><strong>December 21 working snapshot · GLM provisional</strong></p></div>""")
    fragment = "<style>\n" + CSS + "</style>\n" + "\n".join(parts)
    page = (
        """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Marin Mochi · Evaluation results</title>
<style>body{background:#BDB1A5;color:#1f1e1b;margin:0}main{max-width:3200px;margin:auto;padding:clamp(18px,4vw,74px)}
header{border-top:1px solid #645344;padding-top:16px;margin-bottom:32px}
header div{font:600 .76rem Lato,sans-serif;letter-spacing:.12em;text-transform:uppercase}
h1{font:normal clamp(2.3rem,4vw,4.4rem)/1.08 Georgia,'Times New Roman',serif;letter-spacing:-.035em;margin:26px 0 14px}
header p{font:1.1rem/1.5 Lato,sans-serif;margin:0}</style></head>
<body><main><header><div>Marin &nbsp; / &nbsp; Evaluation policy &nbsp; 2026-12-10</div>
<h1>Marin Mochi evaluation results</h1>
</header>
"""
        + fragment
        + "</main></body></html>"
    )
    (OUT / "eval_table.html").write_text(page)
    (OUT / "eval_table_embed.html").write_text(fragment)
    return combined, models


def replay():
    """Render the December 21 snapshot without S3 or local Marin worktrees."""
    context = json.loads((OUT / "context.json").read_text())
    selected = {}
    for r in rows(OUT / "provenance.csv"):
        assert r["verdict"] == "valid" and r["fallback"] in {"True", "False"}
        key = r["model"], r["evaluation"]
        assert key not in selected
        selected[key] = dict(r, score=float(r["score"]), fallback=r["fallback"] == "True")
    assert len(selected) == len(SIZES) * len(NAMES)
    pinned = all(selected[GLM, b]["git_sha"].startswith(PIN) for b in NAMES)
    render_snapshot(selected, pinned, context["notes"], context["sources"])


if __name__ == "__main__":
    replay()
