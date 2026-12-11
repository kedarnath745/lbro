#!/usr/bin/env python3
"""Reproducible CICIDS2017 evaluation for the LBRO paper.

Protocols
  paper : all 2,830,743 flows, one stratified 80/20 split (random_state=42).
          Reproduces the numbers reported for the shipped bundle.
  dedup : exact duplicate rows (features + label) removed and feature vectors
          that occur with more than one label dropped, then stratified 80/20
          splits for each seed in --seeds. Duplicates are removed *before*
          splitting so no flow appears in both train and test.

Models: hgb (shipped config), rf, xgb, dt, mlp, lr.

Usage
  python experiments/run_experiments.py --data DIR_WITH_8_CSVS --out results/
         [--protocols paper dedup] [--models hgb rf xgb dt mlp lr]
         [--seeds 0 1 2 3 4] [--mlp-max-train 500000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

EXPECTED_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]
# SHA-256 of the files used for the shipped bundle (from its manifest).
BUNDLE_HASHES = {
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "6ff1580f5f81c0ae28a26f7631721018577f5f7c5e0feac28b795fcfe7b411ee",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "ca1824c51bfbb7b3c72290a11be04366ba8815878c6a1cc5c44cb1cee269e99b",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "53a41c24d570ea83b7ac55b2e94df94e7a8216aeb80a2af0246b6bc8bb543000",
    "Monday-WorkingHours.pcap_ISCX.csv": "852c4beb34eda186f32561fa79df7a0747e92e1a6535b01270820dd9ffe17f34",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "6bcda3857c2504676034e3ea57762d38393cc734cb377a726bd5cb153961b1b5",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "d67066211fb1689c78406f1506f4c44704ecb92088353d5c96d96d6474eb819d",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851",
    "Wednesday-workingHours.pcap_ISCX.csv": "893c27dc968bf7a8adef1689f90be55ca4a4dc3088fb63d6ff247ac56856df2a",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_label(raw) -> str:
    s = " ".join(str(raw).split())
    for bad in ("�", "–", "—", "\x96"):
        s = s.replace(bad, "-")
    return s.replace("Web Attack -", "Web Attack -").replace("Web Attack  -", "Web Attack -")


def load(data_dir: Path) -> tuple[pd.DataFrame, list[str], dict]:
    frames, hashes = [], {}
    for name in EXPECTED_FILES:
        p = data_dir / name
        if not p.exists():
            raise FileNotFoundError(p)
        hashes[name] = {"sha256": sha256(p), "matches_bundle": None}
        hashes[name]["matches_bundle"] = hashes[name]["sha256"] == BUNDLE_HASHES[name]
        df = pd.read_csv(p, low_memory=False, encoding="latin-1")
        df.columns = [c.strip() for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()]  # drops the repeated 'Fwd Header Length'
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["Label"] = df["Label"].map(clean_label)
    feats = [c for c in df.columns if c != "Label"]
    X = df[feats].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    X = X.replace([np.inf, -np.inf], np.nan)
    out = X.astype(np.float32)
    out["Label"] = df["Label"].values
    return out, feats, hashes


def dedup(df: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, dict]:
    n0 = len(df)
    d = df.drop_duplicates()
    n1 = len(d)
    key = pd.util.hash_pandas_object(d[feats], index=False)
    nlab = d.groupby(key.values)["Label"].transform("nunique")
    d = d[nlab.values == 1]
    return d.reset_index(drop=True), {
        "rows_in": n0, "exact_duplicates_removed": n0 - n1,
        "conflicting_label_rows_removed": n1 - len(d), "rows_out": len(d),
    }


def build(name: str, seed: int, n_classes: int):
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=seed), "native_nan"
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", n_jobs=-1, random_state=seed), "impute"
    if name == "dt":
        return DecisionTreeClassifier(class_weight="balanced", random_state=seed), "impute"
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=10, learning_rate=0.1, tree_method="hist",
                             n_jobs=-1, random_state=seed, objective="multi:softprob", num_class=n_classes), "native_nan_weighted"
    if name == "mlp":
        return make_pipeline(QuantileTransformer(output_distribution="normal", subsample=200_000, random_state=seed),
                             MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=50, random_state=seed)), "impute_sub"
    if name == "lr":
        return make_pipeline(QuantileTransformer(output_distribution="normal", subsample=200_000, random_state=seed),
                             StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced")), "impute_sub"
    raise ValueError(name)


def evaluate(y_true, y_pred, classes):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)), zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=range(len(classes)), zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(classes))).tolist(),
    }


def run_one(model_name, seed, Xtr, ytr, Xte, yte, classes, med, mlp_max_train):
    model, mode = build(model_name, seed, len(classes))
    fit_kw = {}
    if mode != "native_nan" and mode != "native_nan_weighted":
        Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
    if mode == "native_nan_weighted":
        fit_kw["sample_weight"] = compute_sample_weight("balanced", ytr)
    if mode == "impute_sub" and len(ytr) > mlp_max_train:
        idx, _ = train_test_split(np.arange(len(ytr)), train_size=mlp_max_train, stratify=ytr, random_state=seed)
        Xtr, ytr = Xtr[idx], ytr[idx]
    t0 = time.perf_counter(); model.fit(Xtr, ytr, **fit_kw) if not hasattr(model, "steps") else model.fit(Xtr, ytr)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter(); proba = model.predict_proba(Xte); t_pred = time.perf_counter() - t0
    pred = np.argmax(proba, axis=1); conf = proba.max(axis=1)
    res = evaluate(yte, pred, classes)
    # Review-threshold analysis (LBRO flags predictions with confidence < 0.75 for analyst review).
    res["triage"] = {}
    for thr in (0.5, 0.75, 0.9, 0.95):
        low = conf < thr
        res["triage"][str(thr)] = {
            "flagged_share": float(low.mean()),
            "accuracy_flagged": float((pred[low] == yte[low]).mean()) if low.any() else None,
            "accuracy_unflagged": float((pred[~low] == yte[~low]).mean()) if (~low).any() else None,
            "errors_caught_share": float((low & (pred != yte)).sum() / max(1, (pred != yte).sum())),
        }
    res.update({"model": model_name, "seed": seed, "fit_seconds": t_fit, "predict_seconds": t_pred,
                "predict_us_per_flow": 1e6 * t_pred / len(yte), "n_train": int(len(ytr)), "n_test": int(len(yte))})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--protocols", nargs="+", default=["paper", "dedup"])
    ap.add_argument("--models", nargs="+", default=["hgb", "rf", "xgb", "dt", "mlp", "lr"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--mlp-max-train", type=int, default=500_000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    df, feats, hashes = load(a.data)
    classes = sorted(df["Label"].unique())
    meta = {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
            "pandas": pd.__version__, "n_features": len(feats), "classes": classes, "files": hashes,
            "class_counts_all": df["Label"].value_counts().to_dict()}
    try:
        import xgboost; meta["xgboost"] = xgboost.__version__
    except ImportError:
        pass

    results_path = a.out / "results.jsonl"
    done = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            r = json.loads(line); done.add((r["protocol"], r["model"], r["seed"]))

    for proto in a.protocols:
        if proto == "paper":
            d, seeds, info = df, [42], {"rows_out": len(df)}
        else:
            d, info = dedup(df, feats); seeds = a.seeds
            meta["class_counts_dedup"] = d["Label"].value_counts().to_dict()
        meta[f"protocol_{proto}"] = info
        (a.out / "run_metadata.json").write_text(json.dumps(meta, indent=1, default=str))
        X = d[feats].to_numpy(np.float32); y = d["Label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
        for seed in seeds:
            tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
            med = np.nanmedian(X[tr], axis=0)
            for m in a.models:
                if (proto, m, seed) in done:
                    continue
                print(f"[{time.strftime('%H:%M:%S')}] {proto} {m} seed={seed}", flush=True)
                r = run_one(m, seed, X[tr], y[tr], X[te], y[te], classes, med, a.mlp_max_train)
                r["protocol"] = proto
                print(f"   macroF1={r['macro_f1']:.4f} acc={r['accuracy']:.4f} fit={r['fit_seconds']:.0f}s", flush=True)
                with open(results_path, "a") as f:
                    f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
