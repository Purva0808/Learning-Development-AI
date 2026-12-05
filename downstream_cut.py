"""Downstream task: predict 90+ days past due in the 12 months after a cut date.

Builds labels from the raw product_snapshot table, joins them to pragmatiq
embeddings, and scores logistic regression / LightGBM / MLP with 5-fold
cross-validation and bootstrapped confidence intervals.

Usage
-----
  python downstream_cut.py --schema            # print product_snapshot columns and exit
  python downstream_cut.py                     # run with the settings below

Why cross-validation and not a train/test split: with ~42 positives a single
split leaves ~13 in test, far too few to measure anything. Every customer is
scored by a model that never saw them, then the scores are pooled.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import polars as pl

# ----------------------------------------------------------------- settings

# Folder (or file) holding the raw product_snapshot parquet table.
PRODUCT_SNAPSHOT = r"data/10k_data/product_snapshot"

# The embeddings parquet written by `pragmatiq embed` (user_id, embedding).
EMBEDDINGS = r"results/embeddings_cut.parquet"

# The cut date. History before it is model input; the 12 months after it are
# the prediction window and must never reach the model.
CUT = "2027-10-01"
WINDOW_MONTHS = 12

# Column names in product_snapshot. Run with --schema to check these.
COL_CUSTOMER = "customer_id"
COL_DATE = "snapshot_date"
COL_DELINQ = "days_delinquent"

DELINQ_THRESHOLD = 90
N_FOLDS = 5
N_BOOTSTRAP = 1000
SEED = 0

OUT_LABELS = "labels_cut.parquet"
OUT_SCORES = "oof_scores_cut.parquet"

# -------------------------------------------------------------------- utils


def _files(path: str) -> list[str]:
    if os.path.isdir(path):
        found = sorted(glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True))
    else:
        found = sorted(glob.glob(path))
    if not found:
        sys.exit(f"no parquet files found at {path!r} - fix the path at the top of this script")
    return found


def print_schema() -> None:
    import pyarrow.parquet as pq

    f = _files(PRODUCT_SNAPSHOT)[0]
    print(f"product_snapshot: {f}")
    for name, typ in zip(pq.read_schema(f).names, pq.read_schema(f).types):
        print(f"  {name:<34} {typ}")
    if os.path.exists(EMBEDDINGS):
        print(f"\nembeddings: {EMBEDDINGS}")
        for name, typ in zip(pq.read_schema(EMBEDDINGS).names, pq.read_schema(EMBEDDINGS).types):
            print(f"  {name:<34} {typ}")


# ------------------------------------------------------------------- labels


def build_labels() -> pl.DataFrame:
    """One row per customer: label 1 if newly 90+ DPD inside the window."""
    cut = pl.lit(CUT).str.to_datetime(strict=False)
    end = (pl.lit(CUT).str.to_datetime(strict=False)
             .dt.offset_by(f"{WINDOW_MONTHS}mo"))

    snap = (pl.scan_parquet(_files(PRODUCT_SNAPSHOT))
              .select([pl.col(COL_CUSTOMER).cast(pl.String).alias("user_id"),
                       pl.col(COL_DATE).cast(pl.Datetime("us")).alias("ts"),
                       pl.col(COL_DELINQ).cast(pl.Float64).alias("dpd")])
              .filter(pl.col("user_id").is_not_null()))

    bad = pl.col("dpd") >= DELINQ_THRESHOLD

    # delinquent at or before the cut -> excluded (already in default)
    before = (snap.filter(bad & (pl.col("ts") <= cut))
                  .select("user_id").unique().collect())

    # first reaches 90+ DPD inside the window -> positive
    inside = (snap.filter(bad & (pl.col("ts") > cut) & (pl.col("ts") <= end))
                  .select("user_id").unique().collect())

    everyone = snap.select("user_id").unique().collect()

    before_s, inside_s = set(before["user_id"]), set(inside["user_id"])
    rows = [(u, int(u in inside_s)) for u in everyone["user_id"] if u not in before_s]
    labels = pl.DataFrame(rows, schema=["user_id", "label"], orient="row")

    print(f"  reach 90+ DPD in the window          {len(inside_s):>7,}")
    print(f"  already 90+ DPD at or before the cut {len(before_s):>7,}")
    print(f"  in both groups                       {len(inside_s & before_s):>7,}")
    print(f"  new defaulters (kept as positives)   {labels['label'].sum():>7,}")
    return labels


def load_embeddings() -> pl.DataFrame:
    emb = pl.read_parquet(EMBEDDINGS)
    if "embedding" not in emb.columns:
        sys.exit(f"{EMBEDDINGS} has no 'embedding' column; found {emb.columns}")
    return emb.select([pl.col("user_id").cast(pl.String), "embedding"])


# --------------------------------------------------------------- evaluation


def evaluate(X: np.ndarray, y: np.ndarray, users: list[str]) -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    try:
        from lightgbm import LGBMClassifier
        gbdt = LGBMClassifier(n_estimators=200, num_leaves=7, learning_rate=0.05,
                              class_weight="balanced", verbose=-1, random_state=SEED)
        gbdt_name = "GBDT (LightGBM)"
    except ImportError:
        gbdt = HistGradientBoostingClassifier(max_leaf_nodes=7, learning_rate=0.05,
                                              max_iter=200, random_state=SEED)
        gbdt_name = "GBDT (HistGB)"

    models = {
        "Logistic regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000)),
        gbdt_name: gbdt,
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True,
                          max_iter=500, random_state=SEED)),
    }

    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    chance = y.mean()
    print(f"\nTask population: {len(y):,} customers, {int(y.sum())} defaulters "
          f"({chance:.2%}). Chance PR-AUC = {chance:.4f}.\n")

    def top5_recall(yy, ss):
        k = max(1, int(round(0.05 * len(ss))))
        idx = np.argsort(ss)[::-1][:k]
        return yy[idx].sum() / max(1, yy.sum())

    def ci(fn, yy, ss):
        vals = [fn(yy[i], ss[i]) for i in
                (rng.integers(0, len(yy), len(yy)) for _ in range(N_BOOTSTRAP))]
        return np.percentile(vals, 2.5), np.percentile(vals, 97.5)

    all_scores = {}
    print(f"{'Model':<22}{'ROC-AUC':<24}{'PR-AUC':<24}{'Recall@top5%'}")
    for name, model in models.items():
        oof = np.zeros(len(y))
        for tr, te in folds.split(X, y):
            import copy
            m = copy.deepcopy(model)
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        all_scores[name] = oof
        roc, pr, rec = roc_auc_score(y, oof), average_precision_score(y, oof), top5_recall(y, oof)
        r_lo, r_hi = ci(roc_auc_score, y, oof)
        p_lo, p_hi = ci(average_precision_score, y, oof)
        t_lo, t_hi = ci(top5_recall, y, oof)
        print(f"{name:<22}"
              f"{roc:.3f} [{r_lo:.3f}-{r_hi:.3f}]   "
              f"{pr:.4f} [{p_lo:.4f}-{p_hi:.4f}]   "
              f"{rec:.3f} [{t_lo:.3f}-{t_hi:.3f}]")

    out = pl.DataFrame({"user_id": users, "label": y.astype(int),
                        **{k: v for k, v in all_scores.items()}})
    out.write_parquet(OUT_SCORES)
    print(f"\nwrote {OUT_SCORES}")


# -------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", action="store_true", help="print columns and exit")
    args = ap.parse_args()
    if args.schema:
        print_schema()
        return

    print(f"Cut date {CUT}, window {WINDOW_MONTHS} months, threshold {DELINQ_THRESHOLD} DPD\n")
    labels = build_labels()
    labels.write_parquet(OUT_LABELS)
    print(f"\nwrote {OUT_LABELS}")

    emb = load_embeddings()
    joined = labels.join(emb, on="user_id", how="inner")
    print(f"\n  customers with labels   {labels.height:,}")
    print(f"  customers with vectors  {emb.height:,}")
    print(f"  joined (used)           {joined.height:,}")
    if joined.height == 0:
        sys.exit("no overlap between label user_ids and embedding user_ids - check id formats")

    X = np.vstack(joined["embedding"].to_list()).astype(np.float64)
    y = joined["label"].to_numpy().astype(int)
    if y.sum() < 10:
        print(f"\nWARNING: only {int(y.sum())} positives; results will be very noisy.")
    evaluate(X, y, joined["user_id"].to_list())


if __name__ == "__main__":
    main()