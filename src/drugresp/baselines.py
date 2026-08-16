"""Baseline ladder B0–B3. Every statistic is fit on the training fold only."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import OneHotEncoder

from drugresp.config import load_config
from drugresp.evaluate import (
    load_drug_annotations,
    pearson,
    per_drug_metric_table,
    resolve_inclusion,
    rmse,
    summarize_spearman,
)
from drugresp.io_load import load_development_pairs

LOGGER = logging.getLogger(__name__)


def _encoder() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)


def fit_fold_baselines(
    train: pd.DataFrame,
    test: pd.DataFrame,
    ridge_alphas: list[float],
    ridge_cv: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return test-row predictions and the training-only sufficient statistics."""
    global_mean = float(train["auc"].mean())
    drug_means = train.groupby("drug_id")["auc"].mean().to_dict()
    cell_means = train.groupby(train["cell_id"].astype(str))["auc"].mean().to_dict()

    pred = test[["cell_id", "drug_id", "fold", "auc", "collapsed_lineage"]].copy()
    pred["pred_b0"] = global_mean
    pred["pred_b1"] = pred["drug_id"].map(drug_means).astype(float)
    # Unseen test cells have no training cell mean — deviation falls back to 0.
    cell_dev = (
        pred["cell_id"].astype(str).map(cell_means).astype(float) - global_mean
    )
    pred["pred_b2"] = pred["pred_b1"] + cell_dev.fillna(0.0)
    pred["pred_b1"] = pred["pred_b1"].fillna(global_mean)
    pred["pred_b2"] = pred["pred_b2"].fillna(pred["pred_b1"])

    enc_drug = _encoder()
    enc_lin = _encoder()
    X_train = hstack(
        [
            enc_drug.fit_transform(train[["drug_id"]].astype(str)),
            enc_lin.fit_transform(train[["collapsed_lineage"]].astype(str)),
        ]
    )
    X_test = hstack(
        [
            enc_drug.transform(test[["drug_id"]].astype(str)),
            enc_lin.transform(test[["collapsed_lineage"]].astype(str)),
        ]
    )
    ridge = RidgeCV(alphas=np.asarray(ridge_alphas, dtype=float), cv=int(ridge_cv))
    ridge.fit(X_train, train["auc"].to_numpy(dtype=np.float64))
    pred["pred_b3"] = ridge.predict(X_test)

    stats = {
        "global_mean": global_mean,
        "drug_means": {str(int(k)): float(v) for k, v in drug_means.items()},
        "cell_means": {str(k): float(v) for k, v in cell_means.items()},
        "ridge_alpha": float(ridge.alpha_),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
    }
    return pred, stats


def _block_metrics(frame: pd.DataFrame, pred_col: str) -> dict[str, Any]:
    per_drug = per_drug_metric_table(frame, pred_col)
    return {
        "rmse": rmse(frame["auc"], frame[pred_col]),
        "pearson": pearson(frame["auc"], frame[pred_col]),
        "within_drug_spearman": summarize_spearman(per_drug["spearman"]),
    }


def run_baselines(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    pairs = load_development_pairs(cfg)
    included, inclusion = resolve_inclusion(pairs, cfg)
    # resolve_inclusion may have rewritten config; reload for the frozen IQR.
    cfg = load_config(reload=True)

    folds = sorted(int(f) for f in pairs["fold"].unique())
    ridge_alphas = [float(a) for a in cfg["models"]["ridge_alphas"]]
    ridge_cv = int(cfg["models"]["ridge_inner_cv"])
    oof_parts = []
    fold_stats: dict[str, Any] = {}
    for fold in folds:
        train = pairs.loc[pairs["fold"].ne(fold)].copy()
        test = pairs.loc[pairs["fold"].eq(fold)].copy()
        pred, stats = fit_fold_baselines(train, test, ridge_alphas, ridge_cv)
        oof_parts.append(pred)
        fold_stats[str(fold)] = stats
        LOGGER.info(
            "Baselines fold %d: n_train=%d n_test=%d ridge_alpha=%.4g",
            fold,
            stats["n_train"],
            stats["n_test"],
            stats["ridge_alpha"],
        )

    oof = pd.concat(oof_parts, ignore_index=True)
    dest = Path(cfg["paths"]["processed"]) / "oof_baselines.parquet"
    oof.to_parquet(dest, index=False)
    stats_path = Path(cfg["paths"]["processed"]) / "baseline_fold_stats.json"
    stats_path.write_text(json.dumps(fold_stats, indent=2), encoding="utf-8")

    included_oof = oof.loc[oof["drug_id"].isin(included)]
    summary = {
        "n_pairs_oof": int(len(oof)),
        "n_included_pairs_oof": int(len(included_oof)),
        "inclusion": inclusion,
        "all_drugs": {name: _block_metrics(oof, f"pred_{name}") for name in ("b0", "b1", "b2", "b3")},
        "included_drugs": {
            name: _block_metrics(included_oof, f"pred_{name}") for name in ("b0", "b1", "b2", "b3")
        },
    }
    b3 = summary["included_drugs"]["b3"]["within_drug_spearman"]["median"]
    b1 = summary["included_drugs"]["b1"]["within_drug_spearman"]["median"]
    b3_rmse = summary["included_drugs"]["b3"]["rmse"]
    b1_rmse = summary["included_drugs"]["b1"]["rmse"]
    beats = (np.isfinite(b3) and np.isfinite(b1) and b3 > b1) or (
        np.isfinite(b3_rmse) and np.isfinite(b1_rmse) and b3_rmse < b1_rmse
    )
    summary["gate_b3_beats_b1"] = bool(beats)
    summary["gate_detail"] = {
        "median_within_drug_spearman_b3": b3,
        "median_within_drug_spearman_b1": b1,
        "rmse_b3": b3_rmse,
        "rmse_b1": b1_rmse,
    }
    if not beats:
        raise RuntimeError(
            f"Gate failed: B3 does not beat B1 on held-out folds "
            f"(Spearman B3={b3:.4f} vs B1={b1:.4f}; RMSE B3={b3_rmse:.4f} vs B1={b1_rmse:.4f})"
        )
    LOGGER.info(
        "B3 beats B1: Spearman %.4f > %.4f; RMSE %.4f < %.4f",
        b3,
        b1,
        b3_rmse,
        b1_rmse,
    )

    anno = load_drug_annotations(cfg)
    per_drug = per_drug_metric_table(included_oof, "pred_b3").rename(
        columns={"spearman": "spearman_b3", "n": "n_cell_lines"}
    )
    for name in ("b0", "b1", "b2"):
        extra = per_drug_metric_table(included_oof, f"pred_{name}")[["drug_id", "spearman"]]
        extra = extra.rename(columns={"spearman": f"spearman_{name}"})
        per_drug = per_drug.merge(extra, on="drug_id", how="left")
    if not anno.empty:
        per_drug = per_drug.merge(anno, on="drug_id", how="left")
    per_drug.to_parquet(Path(cfg["paths"]["results"]) / "baseline_per_drug.parquet", index=False)
    (Path(cfg["paths"]["results"]) / "baselines_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    LOGGER.info("Wrote baselines OOF to %s", dest)
    return summary
