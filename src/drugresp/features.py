"""Fold-internal residualization, gene selection, and scaling.

Collapse map is fit on the full development set (§6.1). Residualization beta,
gene-selection index, and StandardScaler are fit on the training fold only
and applied to the test fold. Frozen cells never enter these objects.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from drugresp.config import load_config
from drugresp.io_load import load_development_pairs, load_expression_matrix, load_partition
from drugresp.partition import collapse_lineages

LOGGER = logging.getLogger(__name__)

FOLD_DIRNAME = "fold_transforms"


@dataclass
class FoldTransform:
    fold: int
    beta: np.ndarray
    gene_index: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    lineage_levels: list[str]
    train_cell_ids: np.ndarray
    test_cell_ids: np.ndarray
    gene_names: np.ndarray
    selected_gene_names: np.ndarray

    def transform_cells(
        self,
        expr: pd.DataFrame,
        cell_ids: list[str] | np.ndarray,
        collapsed_lineage: pd.Series,
    ) -> np.ndarray:
        """Return scaled residual expression (n_cells, k) aligned to *cell_ids*."""
        ids = [str(c) for c in cell_ids]
        X = expr.loc[ids].to_numpy(dtype=np.float64)
        D = one_hot_lineage(collapsed_lineage.loc[ids], self.lineage_levels)
        resid = X - D @ self.beta
        selected = resid[:, self.gene_index]
        scale = np.where(self.scaler_scale == 0, 1.0, self.scaler_scale)
        return (selected - self.scaler_mean) / scale


def fold_transform_dir(cfg: dict[str, Any]) -> Path:
    path = Path(cfg["paths"]["processed"]) / FOLD_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def one_hot_lineage(lineage: pd.Series, levels: list[str]) -> np.ndarray:
    values = lineage.astype(str).to_numpy()
    D = np.zeros((len(values), len(levels)), dtype=np.float64)
    lookup = {lev: i for i, lev in enumerate(levels)}
    for r, val in enumerate(values):
        j = lookup.get(val)
        if j is not None:
            D[r, j] = 1.0
    return D


def development_collapse_map(part: pd.DataFrame, min_n: int) -> dict[str, str]:
    dev = part.loc[part["split"].eq("development")]
    collapsed = collapse_lineages(dev["lineage"], min_n)
    mapping = (
        pd.DataFrame({"lineage": dev["lineage"].astype(str), "collapsed": collapsed.astype(str)})
        .drop_duplicates("lineage")
        .set_index("lineage")["collapsed"]
        .to_dict()
    )
    return mapping


def load_development_expression(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Expression for development cells only. Cached as float32 parquet."""
    cfg = cfg or load_config()
    processed = Path(cfg["paths"]["processed"])
    cache = processed / "expression_development.parquet"
    part = load_partition(cfg)
    frozen = set(part.loc[part["split"].eq("frozen"), "cell_id"].astype(str))
    dev_ids = set(part.loc[part["split"].eq("development"), "cell_id"].astype(str))
    if cache.is_file():
        df = pd.read_parquet(cache)
        df.index = df.index.astype(str)
        if set(df.index) & frozen:
            raise RuntimeError("Cached development expression contains frozen cell lines")
        if dev_ids.issubset(set(df.index)):
            LOGGER.info("Expression (cached development): %s", df.shape)
            return df.loc[sorted(dev_ids)]
    LOGGER.info("Loading full expression matrix to subset development cells")
    raw = load_expression_matrix(cfg)
    raw.index = raw.index.astype(str)
    if set(raw.index) & frozen:
        raw = raw.loc[~raw.index.isin(frozen)]
    missing = dev_ids - set(raw.index)
    if missing:
        LOGGER.warning("Missing expression for %d development cells", len(missing))
    keep = sorted(dev_ids & set(raw.index))
    df = raw.loc[keep].astype(np.float32)
    df.to_parquet(cache)
    LOGGER.info("Wrote %s %s", cache, df.shape)
    return df


def _fit_one_fold(
    fold: int,
    expr: pd.DataFrame,
    cell_meta: pd.DataFrame,
    lineage_levels: list[str],
    top_k: int,
) -> FoldTransform:
    train_ids = cell_meta.loc[cell_meta["fold"].ne(fold), "cell_id"].astype(str).tolist()
    test_ids = cell_meta.loc[cell_meta["fold"].eq(fold), "cell_id"].astype(str).tolist()
    lin = cell_meta.set_index("cell_id")["collapsed_lineage"].astype(str)

    X_train = expr.loc[train_ids].to_numpy(dtype=np.float64)
    D_train = one_hot_lineage(lin.loc[train_ids], lineage_levels)
    beta, *_ = np.linalg.lstsq(D_train, X_train, rcond=None)
    resid_train = X_train - D_train @ beta
    variances = resid_train.var(axis=0)
    k = min(int(top_k), resid_train.shape[1])
    gene_index = np.argsort(variances)[::-1][:k].astype(np.int32)
    selected = resid_train[:, gene_index]
    scaler = StandardScaler(with_mean=True, with_std=True)
    scaler.fit(selected)
    gene_names = np.asarray(expr.columns, dtype=object)
    return FoldTransform(
        fold=fold,
        beta=np.asarray(beta, dtype=np.float64),
        gene_index=gene_index,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
        lineage_levels=list(lineage_levels),
        train_cell_ids=np.asarray(train_ids, dtype=object),
        test_cell_ids=np.asarray(test_ids, dtype=object),
        gene_names=gene_names,
        selected_gene_names=gene_names[gene_index],
    )


def save_fold_transform(tf: FoldTransform, directory: Path) -> Path:
    dest = directory / f"fold_{tf.fold}.npz"
    np.savez_compressed(
        dest,
        fold=np.int32(tf.fold),
        beta=tf.beta,
        gene_index=tf.gene_index,
        scaler_mean=tf.scaler_mean,
        scaler_scale=tf.scaler_scale,
        lineage_levels=np.asarray(tf.lineage_levels, dtype=object),
        train_cell_ids=tf.train_cell_ids,
        test_cell_ids=tf.test_cell_ids,
        gene_names=tf.gene_names,
        selected_gene_names=tf.selected_gene_names,
    )
    return dest


def load_fold_transform(directory: Path, fold: int) -> FoldTransform:
    path = directory / f"fold_{fold}.npz"
    data = np.load(path, allow_pickle=True)
    return FoldTransform(
        fold=int(data["fold"]),
        beta=data["beta"],
        gene_index=data["gene_index"],
        scaler_mean=data["scaler_mean"],
        scaler_scale=data["scaler_scale"],
        lineage_levels=[str(x) for x in data["lineage_levels"].tolist()],
        train_cell_ids=data["train_cell_ids"],
        test_cell_ids=data["test_cell_ids"],
        gene_names=data["gene_names"],
        selected_gene_names=data["selected_gene_names"],
    )


def list_fold_ids(directory: Path) -> list[int]:
    folds = []
    for path in directory.glob("fold_*.npz"):
        try:
            folds.append(int(path.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return sorted(folds)


def lineage_design_for_cells(
    cell_ids: list[str] | np.ndarray,
    collapsed: pd.Series,
    levels: list[str],
) -> np.ndarray:
    ids = [str(c) for c in cell_ids]
    return one_hot_lineage(collapsed.loc[ids], levels)


def run_features(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    processed = Path(cfg["paths"]["processed"])
    results = Path(cfg["paths"]["results"])
    part = load_partition(cfg)
    if part.loc[part["split"].eq("development") & part["cell_id"].isin(
        part.loc[part["split"].eq("frozen"), "cell_id"]
    )].shape[0]:
        raise RuntimeError("Development partition contains frozen cell ids")

    min_n = int(cfg["features"]["lineage_min_n"])
    collapse_map = development_collapse_map(part, min_n)
    (processed / "collapse_map.json").write_text(
        json.dumps(collapse_map, indent=2), encoding="utf-8"
    )

    pairs = load_development_pairs(cfg)
    cell_meta = (
        pairs[["cell_id", "fold", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .reset_index(drop=True)
    )
    # Re-apply the frozen development collapse map (source of truth for §6.1).
    raw_lineage = part.set_index(part["cell_id"].astype(str))["lineage"].astype(str)
    cell_meta["collapsed_lineage"] = (
        cell_meta["cell_id"].astype(str).map(raw_lineage).map(collapse_map).fillna("Other")
    )
    lineage_levels = sorted(cell_meta["collapsed_lineage"].astype(str).unique())

    expr = load_development_expression(cfg)
    missing = set(cell_meta["cell_id"].astype(str)) - set(expr.index.astype(str))
    if missing:
        LOGGER.warning("Dropping %d cells with no expression row", len(missing))
        cell_meta = cell_meta.loc[~cell_meta["cell_id"].astype(str).isin(missing)]

    top_k = int(cfg["features"]["top_k_genes"])
    folds = sorted(int(f) for f in cell_meta["fold"].unique())
    out_dir = fold_transform_dir(cfg)
    summaries = []
    for fold in folds:
        tf = _fit_one_fold(fold, expr, cell_meta, lineage_levels, top_k)
        dest = save_fold_transform(tf, out_dir)
        LOGGER.info(
            "Fold %d: train=%d test=%d genes=%d beta=%s",
            fold,
            len(tf.train_cell_ids),
            len(tf.test_cell_ids),
            len(tf.gene_index),
            tf.beta.shape,
        )
        summaries.append(
            {
                "fold": fold,
                "n_train_cells": int(len(tf.train_cell_ids)),
                "n_test_cells": int(len(tf.test_cell_ids)),
                "n_genes": int(len(tf.gene_index)),
                "path": str(dest),
            }
        )

    meta = {
        "lineage_levels": lineage_levels,
        "top_k_genes": top_k,
        "n_folds": len(folds),
        "n_development_cells": int(len(cell_meta)),
        "n_genes_total": int(expr.shape[1]),
        "collapse_map_path": str(processed / "collapse_map.json"),
        "folds": summaries,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (results / "features_report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    LOGGER.info("Feature pipeline wrote %d fold transforms", len(folds))
    return {
        "collapse_map": collapse_map,
        "lineage_levels": lineage_levels,
        **meta,
    }
