#!/usr/bin/env python3
"""Aggregate results.jsonl into mean ± std tables (Markdown + LaTeX + CSV)."""
import argparse, json
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
rows = [json.loads(l) for l in (a.out / "results.jsonl").read_text().splitlines()]
flat = pd.DataFrame([{k: r[k] for k in ("protocol", "model", "seed", "accuracy", "macro_f1", "weighted_f1",
                                        "fit_seconds", "predict_us_per_flow")} for r in rows])
g = flat.groupby(["protocol", "model"]).agg(["mean", "std", "count"])
g.to_csv(a.out / "summary.csv")
pc = []
for r in rows:
    for c, v in r["per_class"].items():
        pc.append({"protocol": r["protocol"], "model": r["model"], "seed": r["seed"], "class": c, "f1": v["f1"], "support": v["support"]})
pc = pd.DataFrame(pc)
pcs = pc.groupby(["protocol", "class", "model"])["f1"].agg(["mean", "std"]).reset_index()
pcs.to_csv(a.out / "per_class_summary.csv", index=False)
sup = pc.groupby(["protocol", "class"])["support"].mean().round().astype(int)
sup.to_csv(a.out / "test_support.csv")

def fmt(m, s):
    return f"{m:.4f}" if pd.isna(s) else f"{m:.4f} ± {s:.4f}"
lines = ["| Protocol | Model | Accuracy | Macro F1 | Weighted F1 | Fit (s) | Predict (µs/flow) | Runs |", "|---|---|---|---|---|---|---|---|"]
for (p, m), row in g.iterrows():
    lines.append(f"| {p} | {m} | {fmt(row[('accuracy','mean')], row[('accuracy','std')])} | {fmt(row[('macro_f1','mean')], row[('macro_f1','std')])} | "
                 f"{fmt(row[('weighted_f1','mean')], row[('weighted_f1','std')])} | {row[('fit_seconds','mean')]:.0f} | {row[('predict_us_per_flow','mean')]:.2f} | {int(row[('accuracy','count')])} |")
(a.out / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
