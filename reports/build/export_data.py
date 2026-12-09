"""Collect every number the report and slides quote into reports/build/report_data.json."""
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT, FIG, SPLIT = ROOT / "outputs", ROOT / "reports" / "figures", ROOT / "data" / "splits"

t = pd.read_csv(OUT / "results_table.csv")
summary = json.loads((SPLIT / "summary.json").read_text())
split_table = pd.read_csv(SPLIT / "split_table.csv", index_col=0)
seed = pd.read_csv(OUT / "seed_table.csv", header=[0, 1], index_col=0) if (OUT / "seed_table.csv").exists() else None

runs = {r["name"]: {k: (None if pd.isna(v) else v) for k, v in r.items()} for r in t.to_dict("records")}
reports = {n: json.loads((OUT / n / "classification_report.json").read_text())
           for n in runs if (OUT / n / "classification_report.json").exists()}
histories = {n: json.loads((OUT / n / "history.json").read_text()) for n in runs}
figs = {p.name: list(Image.open(p).size) for p in FIG.glob("*.png")}

data = dict(
    runs=runs, reports=reports, figs=figs, summary=summary,
    split_table={c: {k: int(v) for k, v in row.items()} for c, row in split_table.iterrows()},
    seed={idx: {f"{a}_{b}": float(row[(a, b)]) for a, b in seed.columns} for idx, row in seed.iterrows()}
    if seed is not None else {},
    best_epochs={n: int(max(h, key=lambda r: r["val_macro_f1"])["epoch"]) for n, h in histories.items()},
)
Path(__file__).with_name("report_data.json").write_text(json.dumps(data, indent=1))
print("ok", len(runs), "runs", file=sys.stderr)
