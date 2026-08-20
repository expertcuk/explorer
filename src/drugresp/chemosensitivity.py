"""General chemosensitivity test on cached OOF. No training.

Within-drug Spearman is computed across cell lines. A generally
chemosensitive line would look sensitive for every drug and inflate
every within-drug Spearman at once. That is real signal but not
drug-specific. This module tests whether the +0.091 lift is
drug-specific or a cell-line main effect.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import load_drug_annotations, summarize_spearman
from drugresp.io_load import load_development_pairs
from drugresp.negative_controls import verify_prompt1_checksums

LOGGER = logging.getLogger(__name__)

V4_OOF = Path("results/runs/v4_two_stage_full/oof_predictions.parquet")
V4_METRICS = Path("results/runs/v4_two_stage_full/per_drug_metrics.parquet")
V3_OOF = Path("results/runs/v3_lineage_baseline/lineage_only_oof.parquet")
MIN_SHARED = 100
N_PERM = 1000
ARMS = {
    "two_stage_ridge": "pred_2s_ridge",
    "lineage_only": "pred_lineage",
    "observed_auc": "auc",
}


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    number = float(value)
    return number if np.isfinite(number) else None


def _pearson_on_ranks(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson of two already-ranked finite vectors. 0.0 if undefined."""
    if x.size < 3:
        return 0.0
    xd = x - x.mean()
    yd = y - y.mean()
    den = float(np.sqrt(np.dot(xd, xd) * np.dot(yd, yd)))
    if den <= 0.0:
        return 0.0
    return float(np.dot(xd, yd) / den)


def _spearman_numpy(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman as Pearson on midranks. Zero-variance → 0.0. No spearmanr."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 3:
        return 0.0
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return 0.0
    return _pearson_on_ranks(rankdata(x, method="average"), rankdata(y, method="average"))


def _fold_averaged_spearman(frame: pd.DataFrame, pred_col: str, true_col: str) -> pd.Series:
    """Per-drug mean of per-fold Spearman. Zero-variance fold → 0.0."""
    rows = []
    for drug_id, block in frame.groupby("drug_id"):
        fold_scores = []
        for _, sub in block.groupby("fold"):
            fold_scores.append(
                _spearman_numpy(sub[true_col].to_numpy(), sub[pred_col].to_numpy())
            )
        rows.append(
            {
                "drug_id": int(drug_id),
                "spearman": float(np.mean(fold_scores)) if fold_scores else 0.0,
            }
        )
    out = pd.DataFrame(rows).set_index("drug_id")["spearman"]
    return out.sort_index()


def _masked_pearson(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    w = mask.astype(np.float64, copy=False)
    cnt = w.sum(axis=1)
    sx = (x * w).sum(axis=1)
    sy = (y * w).sum(axis=1)
    mean_x = np.divide(sx, cnt, out=np.zeros_like(sx), where=cnt > 0)
    mean_y = np.divide(sy, cnt, out=np.zeros_like(sy), where=cnt > 0)
    xd = (x - mean_x[:, None]) * w
    yd = (y - mean_y[:, None]) * w
    num = (xd * yd).sum(axis=1)
    den = np.sqrt((xd * xd).sum(axis=1) * (yd * yd).sum(axis=1))
    out = np.zeros(x.shape[0], dtype=np.float64)
    ok = (cnt >= 3.0) & (den > 0.0)
    out[ok] = num[ok] / den[ok]
    return out


def _fold_avg_from_ranks(
    rank_true: np.ndarray,
    rank_pred: np.ndarray,
    fold: np.ndarray,
    idx: np.ndarray,
    folds: list[int],
) -> np.ndarray:
    yt = rank_true[idx]
    yp = rank_pred[idx]
    fold_s = fold[idx]
    acc = np.zeros(idx.shape[0], dtype=np.float64)
    for f in folds:
        acc += _masked_pearson(yt, yp, fold_s == f)
    return acc / float(len(folds))


def _lift_block(delta: np.ndarray) -> dict[str, Any]:
    delta = np.asarray(delta, dtype=np.float64)
    return {
        "n_drugs": int(np.isfinite(delta).sum()),
        "min": float(np.nanmin(delta)),
        "q10": float(np.nanquantile(delta, 0.10)),
        "q25": float(np.nanquantile(delta, 0.25)),
        "median": float(np.nanmedian(delta)),
        "q75": float(np.nanquantile(delta, 0.75)),
        "q90": float(np.nanquantile(delta, 0.90)),
        "max": float(np.nanmax(delta)),
        "n_positive": int(np.nansum(delta > 0)),
        "n_negative": int(np.nansum(delta < 0)),
        "n_tie": int(np.nansum(delta == 0)),
    }


def _corr_dist(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "n_pairs": 0,
            "median": None,
            "q10": None,
            "q25": None,
            "q75": None,
            "q90": None,
            "share_above_0.8": None,
        }
    return {
        "n_pairs": int(values.size),
        "median": float(np.median(values)),
        "q10": float(np.quantile(values, 0.10)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "q90": float(np.quantile(values, 0.90)),
        "share_above_0.8": float(np.mean(values > 0.8)),
    }


def wide_matrix(oof: pd.DataFrame, value_col: str) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Cell × drug matrix. Duplicate (cell, drug) rows are not expected."""
    pivot = oof.pivot_table(
        index="cell_id",
        columns="drug_id",
        values=value_col,
        aggfunc="mean",
    )
    cells = [str(c) for c in pivot.index]
    drugs = pivot.columns.to_numpy(dtype=np.int64)
    return pivot.to_numpy(dtype=np.float64), cells, drugs


def pairwise_drug_spearman(
    matrix: np.ndarray,
    min_shared: int = MIN_SHARED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Off-diagonal Spearman on shared cells. Ranks recomputed per pair.

    Returns (rho, n_shared, valid) each (n_drugs, n_drugs). Diagonal is NaN.
    No spearmanr.
    """
    n_cells, n_drugs = matrix.shape
    rho = np.full((n_drugs, n_drugs), np.nan, dtype=np.float64)
    n_shared = np.zeros((n_drugs, n_drugs), dtype=np.int32)
    finite = np.isfinite(matrix)
    for i in range(n_drugs):
        xi = matrix[:, i]
        fi = finite[:, i]
        rho[i, i] = np.nan
        for j in range(i + 1, n_drugs):
            mask = fi & finite[:, j]
            n = int(mask.sum())
            n_shared[i, j] = n
            n_shared[j, i] = n
            if n < min_shared:
                continue
            value = _spearman_numpy(xi[mask], matrix[mask, j])
            rho[i, j] = value
            rho[j, i] = value
    return rho, n_shared, np.isfinite(rho)


def pca_variance_and_scores(matrix: np.ndarray) -> dict[str, Any]:
    """Mean-centre per drug, fill remaining NaN with 0, SVD."""
    col_mean = np.nanmean(matrix, axis=0)
    centered = matrix - col_mean
    filled = np.where(np.isfinite(centered), centered, 0.0)
    n_cells, n_drugs = filled.shape
    # Re-centre after fill so columns stay mean 0.
    filled = filled - filled.mean(axis=0, keepdims=True)
    u, s, _vt = np.linalg.svd(filled, full_matrices=False)
    ss = s * s
    total = float(ss.sum())
    share = (ss / total) if total > 0 else np.zeros_like(ss)
    scores = u * s
    return {
        "n_cells": int(n_cells),
        "n_drugs": int(n_drugs),
        "n_missing_filled_with_zero": int(np.isnan(centered).sum()),
        "pc1_variance_share": float(share[0]) if share.size else None,
        "pc2_variance_share": float(share[1]) if share.size > 1 else None,
        "pc1_scores": scores[:, 0] if scores.size else np.zeros(n_cells),
        "note": (
            "Columns mean-centred over observed cells, then missing entries "
            "filled with 0 (the column mean). Variance shares are S_k^2 / sum_j S_j^2."
        ),
    }


def _align_pc1(scores: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, int]:
    """Flip PC1 so Spearman with *reference* is non-negative. Sign is arbitrary."""
    rho = _spearman_numpy(scores, reference)
    if rho < 0:
        return -scores, -1
    return scores, 1


def pathway_clustering(
    rho: np.ndarray,
    drug_ids: np.ndarray,
    pathway: dict[int, str],
    n_perm: int,
    seed: int,
) -> dict[str, Any]:
    """Average-linkage clustering on 1 − Spearman. Permute pathway labels."""
    n = len(drug_ids)
    labels = np.array([str(pathway.get(int(d), "Unclassified")) for d in drug_ids], dtype=object)
    dist = 1.0 - np.where(np.isfinite(rho), rho, 0.0)
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0.0, 2.0)
    condensed = squareform(dist, checks=False)
    z = linkage(condensed, method="average")
    coph = cophenet(z)

    i_idx, j_idx = np.triu_indices(n, k=1)
    pair_rho = rho[i_idx, j_idx]
    pair_coph = coph
    valid_rho = np.isfinite(pair_rho)

    def _stat(lab: np.ndarray) -> tuple[float, float, int, int]:
        same = lab[i_idx] == lab[j_idx]
        n_same = int(same.sum())
        n_same_rho = int((same & valid_rho).sum())
        mean_rho = (
            float(pair_rho[same & valid_rho].mean()) if n_same_rho else float("nan")
        )
        mean_coph = float(pair_coph[same].mean()) if n_same else float("nan")
        return mean_rho, mean_coph, n_same_rho, n_same

    t_rho, t_coph, n_same_rho, n_same = _stat(labels)
    rng = np.random.RandomState(int(seed))
    order = rng.random((n_perm, n)).argsort(axis=1)
    perm_labels = labels[order]
    same = perm_labels[:, i_idx] == perm_labels[:, j_idx]
    valid = valid_rho[None, :]
    same_rho = same & valid
    denom_rho = same_rho.sum(axis=1)
    null_rho = np.divide(
        (same_rho * np.where(np.isfinite(pair_rho), pair_rho, 0.0)).sum(axis=1),
        denom_rho,
        out=np.full(n_perm, np.nan),
        where=denom_rho > 0,
    )
    denom_coph = same.sum(axis=1)
    null_coph = np.divide(
        (same * pair_coph).sum(axis=1),
        denom_coph,
        out=np.full(n_perm, np.nan),
        where=denom_coph > 0,
    )

    def _emp_p(t_obs: float, null: np.ndarray, *, greater: bool) -> float:
        finite = null[np.isfinite(null)]
        if not np.isfinite(t_obs) or finite.size == 0:
            return float("nan")
        if greater:
            count = int(np.sum(finite >= t_obs))
        else:
            count = int(np.sum(finite <= t_obs))
        return float((1 + count) / (1 + finite.size))

    n_path = int(pd.Series(labels).nunique())
    sizes = pd.Series(labels).value_counts().to_dict()
    return {
        "method": "average linkage on distance = 1 - Spearman; missing pairs (n_shared < 100) treated as Spearman 0",
        "n_drugs": int(n),
        "n_pathways": n_path,
        "n_same_pathway_pairs": n_same,
        "n_same_pathway_pairs_with_rho": n_same_rho,
        "pathway_sizes": {str(k): int(v) for k, v in sizes.items()},
        "mean_within_pathway_spearman": {
            "observed": _finite(t_rho),
            "null_median": _finite(np.nanmedian(null_rho)),
            "null_q025": _finite(np.nanquantile(null_rho, 0.025)),
            "null_q975": _finite(np.nanquantile(null_rho, 0.975)),
            "empirical_pvalue": _emp_p(t_rho, null_rho, greater=True),
            "alternative": "greater (same-pathway pairs more correlated than shuffled labels)",
            "n_permutations": int(n_perm),
            "null_replicates": [float(x) if np.isfinite(x) else None for x in null_rho],
        },
        "mean_within_pathway_cophenetic_distance": {
            "observed": _finite(t_coph),
            "null_median": _finite(np.nanmedian(null_coph)),
            "null_q025": _finite(np.nanquantile(null_coph, 0.025)),
            "null_q975": _finite(np.nanquantile(null_coph, 0.975)),
            "empirical_pvalue": _emp_p(t_coph, null_coph, greater=False),
            "alternative": "less (same-pathway pairs join earlier in the dendrogram than shuffled labels)",
            "n_permutations": int(n_perm),
            "null_replicates": [float(x) if np.isfinite(x) else None for x in null_coph],
        },
    }


def paired_lift_bootstrap(
    frame: pd.DataFrame,
    pred_a: str,
    pred_b: str,
    true_col: str,
    *,
    n_boot: int,
    seed: int,
    folds: list[int],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Shared cell resample. Spearman = Pearson on ranks precomputed per (drug, fold)."""
    per_rows = []
    draws = []
    for drug_id, block in frame.groupby("drug_id"):
        block = block.reset_index(drop=True)
        n = len(block)
        fold = block["fold"].to_numpy()
        y = block[true_col].to_numpy(dtype=np.float64)
        a = block[pred_a].to_numpy(dtype=np.float64)
        b = block[pred_b].to_numpy(dtype=np.float64)
        rank_y = np.empty(n, dtype=np.float64)
        rank_a = np.empty(n, dtype=np.float64)
        rank_b = np.empty(n, dtype=np.float64)
        for f in folds:
            m = fold == f
            rank_y[m] = rankdata(y[m], method="average")
            rank_a[m] = rankdata(a[m], method="average")
            rank_b[m] = rankdata(b[m], method="average")
        rng = np.random.RandomState(int(seed) + int(drug_id))
        idx = rng.randint(0, n, size=(n_boot, n))
        lifts = _fold_avg_from_ranks(rank_y, rank_a, fold, idx, folds) - _fold_avg_from_ranks(
            rank_y, rank_b, fold, idx, folds
        )
        draws.append(lifts)
        per_rows.append(
            {
                "drug_id": int(drug_id),
                "ci_lo": float(np.percentile(lifts, 2.5)),
                "ci_hi": float(np.percentile(lifts, 97.5)),
            }
        )
    stacked = np.vstack(draws)
    return pd.DataFrame(per_rows), np.median(stacked, axis=0)


def _arm_score_block(spearman: pd.Series) -> dict[str, Any]:
    return {
        **summarize_spearman(spearman),
        "share_spearman_ge_0.2": float((spearman >= 0.2).mean()),
        "share_spearman_ge_0.3": float((spearman >= 0.3).mean()),
    }


def compute_chemosensitivity(cfg: dict[str, Any]) -> dict[str, Any]:
    root = Path(cfg["_root"])
    seed = int(cfg["seed"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    oof = pd.read_parquet(_require(root / V4_OOF)).copy()
    oof["cell_id"] = oof["cell_id"].astype(str)
    oof["drug_id"] = oof["drug_id"].astype(int)
    oof["fold"] = oof["fold"].astype(int)

    v3 = pd.read_parquet(_require(root / V3_OOF)).copy()
    v3["cell_id"] = v3["cell_id"].astype(str)
    v3["drug_id"] = v3["drug_id"].astype(int)
    v3_col = "pred_lineage" if "pred_lineage" in v3.columns else "pred"
    merged = oof.merge(
        v3[["cell_id", "drug_id", "fold", v3_col]].rename(columns={v3_col: "v3_lineage"}),
        on=["cell_id", "drug_id", "fold"],
        how="inner",
    )
    v3_delta = np.abs(
        merged["pred_lineage"].to_numpy(dtype=np.float64)
        - merged["v3_lineage"].to_numpy(dtype=np.float64)
    )
    v3_max_abs = float(np.nanmax(v3_delta)) if len(v3_delta) else float("nan")

    annot = load_drug_annotations(cfg)
    pathway = {
        int(r.drug_id): (str(r.target_pathway) if pd.notna(r.target_pathway) else "Unclassified")
        for r in annot.itertuples(index=False)
    }
    metrics = pd.read_parquet(_require(root / V4_METRICS))
    for rec in metrics.itertuples(index=False):
        pathway.setdefault(int(rec.drug_id), str(rec.target_pathway) if pd.notna(rec.target_pathway) else "Unclassified")

    included = sorted(int(d) for d in oof["drug_id"].unique())
    folds = sorted(int(f) for f in oof["fold"].unique())

    # --- 1. Cross-drug prediction correlation ---
    cross_drug = {}
    matrices: dict[str, tuple[np.ndarray, list[str], np.ndarray]] = {}
    rhos: dict[str, np.ndarray] = {}
    for arm, col in ARMS.items():
        mat, cells, drugs = wide_matrix(oof, col)
        matrices[arm] = (mat, cells, drugs)
        rho, n_shared, valid = pairwise_drug_spearman(mat, MIN_SHARED)
        rhos[arm] = rho
        off = rho[np.triu_indices(len(drugs), k=1)]
        off = off[np.isfinite(off)]
        n_possible = int(len(drugs) * (len(drugs) - 1) / 2)
        cross_drug[arm] = {
            "n_drugs": int(len(drugs)),
            "n_cells": int(len(cells)),
            "n_possible_pairs": n_possible,
            "n_pairs_n_shared_lt_100": int(n_possible - off.size),
            "min_shared_required": MIN_SHARED,
            "off_diagonal": _corr_dist(off),
            "n_shared_min": int(n_shared[np.triu_indices(len(drugs), k=1)].min()),
            "n_shared_median": float(np.median(n_shared[np.triu_indices(len(drugs), k=1)])),
        }

    # --- 2. PCA ---
    pca_block = {}
    pc1_scores: dict[str, tuple[list[str], np.ndarray]] = {}
    for arm, (mat, cells, _drugs) in matrices.items():
        pca = pca_variance_and_scores(mat)
        scores = pca.pop("pc1_scores")
        pc1_scores[arm] = (cells, scores)
        pca_block[arm] = pca

    # --- 3. PC1 vs general sensitivity ---
    dev = load_development_pairs(cfg)
    dev["cell_id"] = dev["cell_id"].astype(str)
    dev["drug_id"] = dev["drug_id"].astype(int)
    dev = dev.loc[dev["drug_id"].isin(included)]
    gen = dev.groupby("cell_id")["auc"].mean()
    gen_oof = oof.groupby("cell_id")["auc"].mean()
    gen_delta = (gen.reindex(gen_oof.index) - gen_oof).abs()
    pc1_vs_gen = {}
    for arm in ("two_stage_ridge", "lineage_only", "observed_auc"):
        cells, scores = pc1_scores[arm]
        ref = gen.reindex(cells).to_numpy(dtype=np.float64)
        aligned, sign = _align_pc1(scores, ref)
        mask = np.isfinite(ref)
        pc1_vs_gen[arm] = {
            "n_cells": int(mask.sum()),
            "spearman": _spearman_numpy(aligned[mask], ref[mask]),
            "spearman_before_sign_alignment": _spearman_numpy(scores[mask], ref[mask]),
            "pc1_sign_flip": int(sign),
            "note": (
                "PC1 sign is arbitrary; scores were flipped so the reported "
                "Spearman with mean observed AUC is non-negative."
            ),
        }

    # --- 4. Remove cell-line main effect and re-score ---
    centred = oof.copy()
    centred["auc_c"] = centred["auc"] - centred.groupby("cell_id")["auc"].transform("mean")
    centred["pred_2s_ridge_c"] = centred["pred_2s_ridge"] - centred.groupby("cell_id")[
        "pred_2s_ridge"
    ].transform("mean")
    centred["pred_lineage_c"] = centred["pred_lineage"] - centred.groupby("cell_id")[
        "pred_lineage"
    ].transform("mean")

    orig_ridge = _fold_averaged_spearman(oof, "pred_2s_ridge", "auc")
    orig_lin = _fold_averaged_spearman(oof, "pred_lineage", "auc")
    orig_obs = _fold_averaged_spearman(oof, "auc", "auc")
    cen_ridge = _fold_averaged_spearman(centred, "pred_2s_ridge_c", "auc_c")
    cen_lin = _fold_averaged_spearman(centred, "pred_lineage_c", "auc_c")
    cen_obs = _fold_averaged_spearman(centred, "auc_c", "auc_c")

    orig_lift = (orig_ridge - orig_lin).to_numpy(dtype=np.float64)
    cen_lift = (cen_ridge - cen_lin).to_numpy(dtype=np.float64)

    orig_boot, orig_reps = paired_lift_bootstrap(
        oof, "pred_2s_ridge", "pred_lineage", "auc", n_boot=n_boot, seed=seed, folds=folds
    )
    cen_boot, cen_reps = paired_lift_bootstrap(
        centred,
        "pred_2s_ridge_c",
        "pred_lineage_c",
        "auc_c",
        n_boot=n_boot,
        seed=seed,
        folds=folds,
    )

    def _lift_report(delta: np.ndarray, reps: np.ndarray, boot: pd.DataFrame) -> dict[str, Any]:
        block = _lift_block(delta)
        block["bootstrap"] = {
            "n_replicates": int(len(reps)),
            "median_of_replicates": float(np.median(reps)),
            "ci_lo": float(np.percentile(reps, 2.5)),
            "ci_hi": float(np.percentile(reps, 97.5)),
            "share_ci_entirely_positive": float((boot["ci_lo"] > 0).mean()),
            "share_ci_entirely_negative": float((boot["ci_hi"] < 0).mean()),
            "share_ci_crosses_zero": float(((boot["ci_lo"] <= 0) & (boot["ci_hi"] >= 0)).mean()),
        }
        return block

    rescore = {
        "method": (
            "For each cell line, subtract its mean predicted value across OOF drugs "
            "from each prediction, and its mean observed AUC across OOF drugs from "
            "each observed AUC. Then recompute fold-averaged within-drug Spearman."
        ),
        "original": {
            "two_stage_ridge": _arm_score_block(orig_ridge),
            "lineage_only": _arm_score_block(orig_lin),
            "observed_auc": {
                **_arm_score_block(orig_obs),
                "note": (
                    "Self-Spearman of observed AUC against itself. Equals 1.0 "
                    "by construction whenever a fold has rank variation."
                ),
            },
            "lift_two_stage_ridge_minus_lineage": _lift_report(orig_lift, orig_reps, orig_boot),
        },
        "centred": {
            "two_stage_ridge": _arm_score_block(cen_ridge),
            "lineage_only": _arm_score_block(cen_lin),
            "observed_auc": {
                **_arm_score_block(cen_obs),
                "note": (
                    "Self-Spearman of cell-mean-centred observed AUC against itself. "
                    "Equals 1.0 by construction whenever a fold still has rank variation."
                ),
            },
            "lift_two_stage_ridge_minus_lineage": _lift_report(cen_lift, cen_reps, cen_boot),
        },
        "interpretation": (
            "If the centred lift stays close to +0.091, the signal is drug-specific "
            "and survives removal of general chemosensitivity. If it collapses toward "
            "zero, the lift was largely a cell-line main effect."
        ),
    }

    # --- 5. Mechanism clustering ---
    clustering = {
        "two_stage_ridge": pathway_clustering(
            rhos["two_stage_ridge"], matrices["two_stage_ridge"][2], pathway, N_PERM, seed
        ),
        "observed_auc": pathway_clustering(
            rhos["observed_auc"], matrices["observed_auc"][2], pathway, N_PERM, seed + 1
        ),
        "lineage_only": pathway_clustering(
            rhos["lineage_only"], matrices["lineage_only"][2], pathway, N_PERM, seed + 2
        ),
    }

    return {
        "n_drugs": int(len(included)),
        "n_cells": int(oof["cell_id"].nunique()),
        "n_rows": int(len(oof)),
        "n_folds": int(len(folds)),
        "min_shared_cells": MIN_SHARED,
        "n_bootstrap": n_boot,
        "n_permutations": N_PERM,
        "seed": seed,
        "v3_lineage_agreement": {
            "source": V3_OOF.as_posix(),
            "n_shared_rows": int(len(merged)),
            "max_abs": v3_max_abs,
            "identical": bool(v3_max_abs == 0.0),
        },
        "general_sensitivity_score": {
            "definition": (
                "Each cell line's mean observed AUC across development rows for "
                "included drugs. Higher mean AUC means generally more resistant "
                "(GDSC convention: lower AUC is more sensitive)."
            ),
            "n_cells": int(gen.notna().sum()),
            "median": float(gen.median()),
            "max_abs_vs_oof_mean": float(gen_delta.max()) if len(gen_delta) else None,
        },
        "cross_drug_prediction_correlation": cross_drug,
        "pca": pca_block,
        "pc1_vs_general_sensitivity": pc1_vs_gen,
        "rescore_after_removing_cell_main_effect": rescore,
        "mechanism_clustering": clustering,
    }


def run_chemosensitivity(
    cfg: dict[str, Any] | None = None,
    *,
    run_id: str,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    if run_dir is None:
        run_dir = create_run_dir(cfg, run_id)
    run_dir = Path(run_dir)
    root = Path(cfg["_root"])
    prompt1 = verify_prompt1_checksums(root)
    body = compute_chemosensitivity(cfg)
    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "trained": False,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "sources": {
            "v4_oof": V4_OOF.as_posix(),
            "v3_oof": V3_OOF.as_posix(),
        },
        **body,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    dest = assert_inside_run_dir(run_dir / "chemosensitivity_report.json", run_dir)
    dest.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report
