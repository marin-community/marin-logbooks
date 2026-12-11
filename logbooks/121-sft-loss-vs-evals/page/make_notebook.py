"""Build and execute ../analysis.ipynb.

usage: uv run --with nbformat --with nbclient --with ipykernel --with pandas python make_notebook.py <logbook directory>
"""

import sys

import nbformat
from nbclient import NotebookClient

LOGBOOK = sys.argv[1]
md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

cells = [
    md(
        "# Held-out SFT loss vs downstream eval accuracy (Snowball and Mochi)\n\n"
        "Each point is one SFT checkpoint. The x-axis is its loss on a fixed held-out set of SFT conversations "
        "(11 carve-outs from the Snowball SFT mix, about 22.6M tokens, scored by the trainer); the y-axis is its score "
        "on Micro210 or the 2026-11-30 mini-eval. Snowball and Mochi losses come from different scorers, so they are "
        "compared within a model only.\n\n"
        "The run-by-run record is in [`notebook.md`](notebook.md); the data and figure code are in [`page/`](page/). "
        "Regenerate with `page/make_notebook.py` after `python3 build.py` in `page/`, or re-run it in any Jupyter."
    ),
    code(
        "%matplotlib inline\n"
        "import sys\n"
        "import warnings\n\n"
        "import matplotlib.pyplot as plt\n"
        "import pandas as pd\n"
        "from scipy.stats import pearsonr, spearmanr\n\n"
        "sys.path.insert(0, 'page')\n"
        "import figures\n\n"
        "warnings.filterwarnings('ignore')\n"
        "plt.rcParams['figure.dpi'] = 110\n"
        "pd.set_option('display.max_rows', 200)\n"
        "points = pd.read_csv('page/points.csv')\n"
        "pereval = pd.read_csv('page/pereval_points.csv')"
    ),
    md("## Aggregate scores"),
    code("figures.aggregate();"),
    code(
        "def corr(df):\n"
        "    return pd.Series({'n': len(df), 'Pearson r': pearsonr(df.x, df.y)[0], 'Spearman ρ': spearmanr(df.x, df.y)[0]})\n\n"
        "micro, mini = points[points.panel == 'micro'], points[points.panel == 'mini']\n"
        "pd.DataFrame({\n"
        "    'Snowball Micro210, all': corr(micro),\n"
        "    'Snowball Micro210, loss < 0.60': corr(micro[micro.x < 0.60]),\n"
        "    'Snowball mini-eval': corr(mini),\n"
        "}).T.round(2).astype({'n': int})"
    ),
    md(
        "Across the 32 Snowball one-hour and eight-hour ablations, lower held-out loss goes with higher Micro210. "
        "Most of that comes from the separation between the high-loss Muon-H runs and everything else: below 0.60 loss "
        "the correlation drops to about −0.45."
    ),
    md("## Mochi checkpoints\n\nLosses from the dropless GB200 scorer. The V5 checkpoint's loss is dominated by one carve-out (identity data), which suggests a format mismatch."),
    code(
        "mochi = points[points.panel.str.startswith('mochi')].assign(label=lambda d: d.label.str.replace(', step 1000', ''))\n"
        "table = mochi.pivot_table(index='label', columns='panel', values='y', aggfunc='first')"
        ".rename(columns={'mochi_micro': 'Micro210 (%)', 'mochi_mini': 'mini-eval chat (%)'})\n"
        "table.insert(0, 'held-out loss', mochi.groupby('label').x.first())\n"
        "table.sort_values('held-out loss').rename_axis(None, axis=1)"
    ),
    md("## Per-benchmark: Snowball Micro210 sources\n\nEach point is the mean of a checkpoint's two Micro210 runs. Panels are sorted by Spearman ρ over all 32 checkpoints."),
    code("figures.FIGURES['snowball_micro210_by_source.png']();"),
    code(
        "def rho_table(df):\n"
        "    out = {}\n"
        "    for ev, g in df.groupby('eval'):\n"
        "        lo = g[g.x < 0.60]\n"
        "        out[ev] = {'items': g['items'].max(), 'ρ, all': spearmanr(g.x, g.y)[0], 'n, all': len(g),\n"
        "                   'ρ, loss < 0.60': spearmanr(lo.x, lo.y)[0] if len(lo) >= 4 else float('nan'), 'n, loss < 0.60': len(lo)}\n"
        "    return pd.DataFrame(out).T.sort_values('ρ, all').round(2).astype({'items': int, 'n, all': int, 'n, loss < 0.60': int})\n\n"
        "rho_table(pereval[(pereval.model == 'snowball') & (pereval.suite == 'micro210')])"
    ),
    md("Below 0.60 loss, only TriviaQA, MMLU-Pro, AIME24 and OlympiadBench keep a clear negative slope; coding, instruction following, MATH-500 and TruthfulQA go flat."),
    md("## Per-benchmark: Snowball mini-eval chat\n\nTen one-hour checkpoints, so |ρ| below about 0.63 is within chance. genomeqa runs the other way because the lowest-loss checkpoint hit the reply-length cap on most items."),
    code("figures.FIGURES['snowball_mini_chat.png']();"),
    code("rho_table(pereval[(pereval.model == 'snowball') & (pereval.suite == 'mini-chat')])"),
    md("## Other per-benchmark views\n\nSnowball agent benchmarks have 6–40 items and mostly zero scores. The four Mochi from-base checkpoints span only 0.03 in loss, so their panels show spread, not trends."),
    code("figures.FIGURES['snowball_mini_agent.png']();"),
    code("figures.FIGURES['mochi_mini_chat.png']();"),
    code("figures.FIGURES['mochi_micro210_by_source.png']();"),
    md(
        "## Caveats\n\n"
        "- Most checkpoints have one or two eval runs; small benchmarks move in steps of 5–10 points.\n"
        "- The three Snowball long-loop SFT stages (in `page/points.csv`, panel `prod`) were scored on their own mixes' validation rows and are not comparable with each other or with the ablations.\n"
        "- Three Mochi checkpoints may have trained on data that overlaps the held-out carve-outs.\n"
        "- Fully trained Snowball checkpoints with full-eval-policy results are not here yet: they need a held-out loss, which a vLLM-based scorer is being calibrated to provide (see `notebook.md`)."
    ),
    md("## Data"),
    code("points[['panel', 'series', 'label', 'updates', 'x', 'y', 'r1', 'r2', 'src']].rename(columns={'x': 'held-out loss', 'y': 'score (%)'})"),
]

nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": LOGBOOK}}).execute()
for c in nb.cells:
    if c.cell_type == "code":
        c.metadata = {}
nbformat.write(nb, f"{LOGBOOK}/analysis.ipynb")
print("ok")
