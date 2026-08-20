"""Metrics, inclusion criteria, and shared evaluation helpers."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

from drugresp.config import load_config

LOGGER = logging.getLogger(__name__)


def within_group_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pooled Spearman. Biased under fold-varying levels; kept for old-metric tables."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) < 3:
        return float("nan")
    if np.unique(y_true).size < 2 or np.unique(y_pred).size < 2:
        return float("nan")
    return float(spearmanr(y_true, y_pred).correlation)


def fold_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman on one fold's test cells.

    Zero-variance predictions (or truth, or n<3) score 0.0 — not NaN, not
    dropped. A constant predictor carries zero rank information.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) < 3:
        return 0.0
    if np.unique(y_pred).size < 2 or np.unique(y_true).size < 2:
        return 0.0
    return float(spearmanr(y_true, y_pred).correlation)


def per_drug_fold_averaged_spearman(
    frame: pd.DataFrame,
    pred_col: str,
    true_col: str = "auc",
    fold_col: str = "fold",
) -> pd.DataFrame:
    """Option A: per-(drug, fold) Spearman, then mean across folds.

    Fold scores of 0.0 are kept in the average. Dropping them would inflate
    any arm with intercept-only / per-fold-constant fits.
    """
    rows = []
    for drug_id, block in frame.groupby("drug_id"):
        fold_scores = []
        for fold, sub in block.groupby(fold_col):
            fold_scores.append(
                fold_spearman(sub[true_col].to_numpy(), sub[pred_col].to_numpy())
            )
        rows.append(
            {
                "drug_id": int(drug_id),
                "n_rows": int(len(block)),
                "n_folds": int(len(fold_scores)),
                "spearman": float(np.mean(fold_scores)) if fold_scores else 0.0,
                "fold_scores": fold_scores,
            }
        )
    return pd.DataFrame(rows).sort_values("drug_id").reset_index(drop=True)


def bootstrap_spearman_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    n = len(y_true)
    if n < 3:
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    stats = np.empty(n_boot, dtype=np.float64)
    stats[:] = np.nan
    for i in range(n_boot):
        idx = rng.randint(0, n, n)
        stats[i] = within_group_spearman(y_true[idx], y_pred[idx])
    finite = stats[np.isfinite(stats)]
    if len(finite) < max(20, n_boot // 10):
        return float("nan"), float("nan")
    lo = float(np.percentile(finite, 100 * alpha / 2))
    hi = float(np.percentile(finite, 100 * (1 - alpha / 2)))
    return lo, hi


def rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    yt = np.asarray(list(y_true), dtype=np.float64)
    yp = np.asarray(list(y_pred), dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((yt[mask] - yp[mask]) ** 2)))


def pearson(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    yt = np.asarray(list(y_true), dtype=np.float64)
    yp = np.asarray(list(y_pred), dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if mask.sum() < 3 or np.unique(yt[mask]).size < 2 or np.unique(yp[mask]).size < 2:
        return float("nan")
    return float(pearsonr(yt[mask], yp[mask]).statistic)


def per_drug_metric_table(
    frame: pd.DataFrame,
    pred_col: str,
    true_col: str = "auc",
) -> pd.DataFrame:
    rows = []
    for drug_id, block in frame.groupby("drug_id"):
        rho = within_group_spearman(block[true_col].to_numpy(), block[pred_col].to_numpy())
        rows.append(
            {
                "drug_id": int(drug_id),
                "n": int(block["cell_id"].nunique()),
                "spearman": rho,
            }
        )
    return pd.DataFrame(rows)


def summarize_spearman(values: pd.Series) -> dict[str, float]:
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        return {
            "n": 0,
            "median": float("nan"),
            "q10": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "q90": float("nan"),
            "mean": float("nan"),
        }
    return {
        "n": int(len(v)),
        "median": float(v.median()),
        "q10": float(v.quantile(0.10)),
        "q25": float(v.quantile(0.25)),
        "q75": float(v.quantile(0.75)),
        "q90": float(v.quantile(0.90)),
        "mean": float(v.mean()),
    }


def freeze_min_auc_iqr(value: float, cfg: dict[str, Any]) -> None:
    """Write the resolved IQR threshold into config.yaml and reload."""
    path = Path(cfg["_config_path"])
    text = path.read_text(encoding="utf-8")
    new = re.sub(
        r"^(\s*min_auc_iqr:\s*).*$",
        rf"\g<1>{value:.8g}  # frozen from training-fold 10th percentile",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if new == text:
        raise RuntimeError("Could not freeze min_auc_iqr in config.yaml")
    path.write_text(new, encoding="utf-8")
    load_config(reload=True)
    LOGGER.info("Froze evaluation.min_auc_iqr = %.6g in %s", value, path)


def resolve_inclusion(
    pairs: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[set[int], dict[str, Any]]:
    """§9.1 — n_cell_lines on development, training-fold IQR vs frozen threshold.

    If min_auc_iqr is null, set it to the 10th percentile of the training-fold
    per-drug IQR distribution (drugs with n_dev ≥ min_n) and freeze it.
    A drug is included if n_dev ≥ min_n and the median training-fold IQR
    meets the threshold.
    """
    min_n = int(cfg["evaluation"]["min_n_cell_lines"])
    n_dev = pairs.groupby("drug_id")["cell_id"].nunique()
    # IQR on the training side of each fold (cells whose test-fold id != this fold).
    records = []
    folds = sorted(int(f) for f in pairs["fold"].unique())
    for fold in folds:
        train = pairs.loc[pairs["fold"].ne(fold)]
        iqr = train.groupby("drug_id")["auc"].quantile(0.75) - train.groupby("drug_id")["auc"].quantile(0.25)
        for drug_id, value in iqr.items():
            records.append({"drug_id": int(drug_id), "fold": fold, "iqr": float(value)})
    iqr_df = pd.DataFrame(records)
    median_iqr = iqr_df.groupby("drug_id")["iqr"].median()

    eligible_for_threshold = median_iqr.index[n_dev.reindex(median_iqr.index).fillna(0) >= min_n]
    threshold_dist = iqr_df.loc[iqr_df["drug_id"].isin(set(eligible_for_threshold)), "iqr"]

    configured = cfg["evaluation"].get("min_auc_iqr")
    if configured is None:
        if threshold_dist.empty:
            raise RuntimeError("Cannot set min_auc_iqr: no training-fold IQRs")
        min_auc_iqr = float(np.quantile(threshold_dist.to_numpy(), 0.10))
        freeze_min_auc_iqr(min_auc_iqr, cfg)
        source = "training_fold_10th_percentile"
    else:
        min_auc_iqr = float(configured)
        source = "config"

    fail_n = set(int(d) for d in n_dev.index[n_dev < min_n])
    fail_iqr = set(
        int(d)
        for d in n_dev.index
        if int(d) not in fail_n and float(median_iqr.get(d, 0.0)) < min_auc_iqr
    )
    included = set(int(d) for d in n_dev.index) - fail_n - fail_iqr
    report = {
        "min_n_cell_lines": min_n,
        "min_auc_iqr": min_auc_iqr,
        "min_auc_iqr_source": source,
        "n_drugs_total": int(n_dev.size),
        "n_excluded_n_cells": len(fail_n),
        "n_excluded_iqr": len(fail_iqr),
        "n_included": len(included),
        "included_drug_ids": sorted(included),
        "excluded_n_cells_drug_ids": sorted(fail_n),
        "excluded_iqr_drug_ids": sorted(fail_iqr),
        "training_fold_iqr_quantiles": {
            "q10": float(threshold_dist.quantile(0.10)) if len(threshold_dist) else None,
            "q50": float(threshold_dist.quantile(0.50)) if len(threshold_dist) else None,
            "q90": float(threshold_dist.quantile(0.90)) if len(threshold_dist) else None,
        },
    }
    LOGGER.info(
        "Inclusion: %d/%d drugs (excluded n<%d: %d; IQR<%.4g: %d)",
        report["n_included"],
        report["n_drugs_total"],
        min_n,
        report["n_excluded_n_cells"],
        min_auc_iqr,
        report["n_excluded_iqr"],
    )
    dest = Path(cfg["paths"]["results"]) / "inclusion.json"
    # inclusion.json is frozen (Prompt 1). Never rewrite it.
    if dest.is_file():
        existing = json.loads(dest.read_text(encoding="utf-8"))
        existing_ids = [int(x) for x in existing["included_drug_ids"]]
        computed_ids = [int(x) for x in report["included_drug_ids"]]
        if existing_ids != computed_ids:
            raise RuntimeError(
                "Computed inclusion differs from frozen results/inclusion.json; halt. "
                f"existing n={len(existing_ids)} computed n={len(computed_ids)}"
            )
        LOGGER.info("Inclusion matches frozen %s; not rewriting", dest)
        return included, existing
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return included, report


def load_drug_annotations(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    path = Path(cfg["paths"]["interim"]) / "response_long_annotated.parquet"
    if not path.is_file():
        return pd.DataFrame(columns=["drug_id", "drug_name", "target_pathway"])
    df = pd.read_parquet(path, columns=["drug_id", "drug_name", "target_pathway"])
    return df.drop_duplicates("drug_id")
