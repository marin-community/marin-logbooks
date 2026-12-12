import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from corr_models import MODELS  # noqa: E402

c = pd.read_csv(HERE / "model_cells.csv")
rng = np.random.default_rng(0)
rows = []
for method, h in [("none", 0.0)] + [(m, x) for m in ("truncation", "masking") for x in (0.25, 0.5, 0.75, 1.0)]:
    f = c[(c.method == method) & (c.H == h)].set_index("model").f1
    for label, drop in [("no Command", {"api_command"}), ("no Command, no Beam", {"api_command", "api_beam"})]:
        names = [m for m, (_, _, used) in MODELS.items() if used and m in f.index and m not in drop]
        x = np.array([MODELS[m][1] for m in names])
        y = f[names].to_numpy()
        d = [np.corrcoef(x[i], y[i])[0, 1] for i in rng.integers(0, len(x), (4000, len(x)))]
        rows.append({"method": method, "H": h, "set": label, "models": len(names), "pearson": np.corrcoef(x, y)[0, 1],
                     "pearson_lo": np.nanquantile(d, 0.025), "pearson_hi": np.nanquantile(d, 0.975),
                     "spearman": spearmanr(x, y)[0]})
out = pd.DataFrame(rows)
out.to_csv(HERE / "model_corr_sensitivity.csv", index=False)
print(out.round(2).to_string(index=False))
