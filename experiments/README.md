# LBRO paper experiments

Reproducible CICIDS2017 evaluation for the paper (baselines, deduplicated split, multiple seeds).

1. Download `MachineLearningCSV.zip` (CIC-IDS2017, "MachineLearningCVE") and unzip the 8 daily CSVs into `data/`.
2. `pip install scikit-learn==1.7.2 xgboost pandas numpy`
3. `python experiments/run_experiments.py --data data/MachineLearningCVE --out experiments/results`
4. `python experiments/summarize.py --out experiments/results`

`run_metadata.json` records library versions, file SHA-256 digests (and whether they match the shipped
bundle's manifest), class counts and the duplicate-removal statistics. Runs are resumable: finished
(protocol, model, seed) triples in `results.jsonl` are skipped.

Protocols: `paper` (all flows, stratified 80/20, seed 42 - reproduces the shipped bundle's figures) and
`dedup` (exact duplicates and label-conflicting feature vectors removed before splitting; seeds 0-4).

Note: `ml_evaluation/` at the repo root is an older run on 450 synthetic samples and is not the paper's evaluation.
