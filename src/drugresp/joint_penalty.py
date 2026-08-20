"""v10: joint two-penalty ridge, unpenalized-lineage joint, and Shared-Std.

Writes only under results/runs/<run_id>/. Reuses data/processed/fold_transforms/.
Does not touch the frozen block, CTRP artifacts, or the Drug Explorer.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from drugresp.compare_estimators import _fit_one_ridge_fold, _ridge_alphas
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import per_drug_fold_averaged_spearman, summarize_spearman
from drugresp.features import (
    fold_transform_dir,
    lineage_design_for_cells,
    list_fold_ids,
    load_development_expression,
    load_fold_transform,
)
from drugresp.io_load import load_development_pairs
from drugresp.lineage_unpenalized import _lift_block, _share_ge
from drugresp.models_perdrug import (
    _physical_core_count,
    _pin_blas_threads,
    hash_directory,
)
from drugresp.negative_controls import verify_prompt1_checksums
from drugresp.two_stage_full import shared_rank_bootstrap

LOGGER = logging.getLogger(__name__)

V4_OOF = Path("results/runs/v4_two_stage_full/oof_predictions.parquet")
V4_METRICS = Path("results/runs/v4_two_stage_full/per_drug_metrics.parquet")
V2_RIDGE = Path("results/runs/v2_full/ridge_oof.parquet")
V2_ENET = Path("results/runs/v2_full/enet_oof.parquet")
INCLUSION = Path("results/inclusion.json")
GDSC2_TF = Path("data/processed/fold_transforms")

LAMBDA_GRID = np.logspace(-2, 9, 30)
PART_A = {
    "shared_penalty_elastic_net_and_expression_ridge": {
        "lineage_standardised": False,
        "lineage_form": "raw 0/1 one-hots, concatenated after scaled expression",
        "expression_centred": True,
        "expression_scaled_sd1": True,
        "intercept": True,
    },
    "two_stage": {
        "stage1_lineage_standardised": False,
        "stage1_lineage_form": "raw 0/1 one-hots",
        "stage1_intercept": True,
        "stage2_expression_centred": True,
        "stage2_expression_scaled_sd1": True,
        "stage2_includes_lineage": False,
        "stage2_intercept": True,
    },
    "b3": {
        "lineage_standardised": False,
        "design": "raw 0/1 drug and lineage one-hots, no StandardScaler",
        "intercept": True,
        "expression": False,
    },
    "shared_std_arm_required": True,
}


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if isinstance(key, (np.integer,)):
                key = int(key)
            elif not isinstance(key, (str, int, float, bool, type(None))):
                key = str(key)
            out[key] = _jsonable(value)
        return out
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def _summarize_arm(name: str, spearman: pd.Series, thresholds: list[float]) -> dict[str, Any]:
    return {
        "name": name,
        **summarize_spearman(spearman),
        "share_spearman_ge": _share_ge(spearman, thresholds),
    }


def _hashes_equal(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    ka = sorted((r["path"], r["sha256"], int(r["size_bytes"])) for r in a)
    kb = sorted((r["path"], r["sha256"], int(r["size_bytes"])) for r in b)
    return ka == kb


def two_penalty_normal_eq(D: np.ndarray, X: np.ndarray, y: np.ndarray, lam_d: float, lam_x: float):
    """Uncentred two-penalty ridge with an unpenalised intercept (via centering)."""
    y = np.asarray(y, dtype=np.float64).ravel()
    D = np.asarray(D, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    ymu = float(y.mean())
    Dmu = D.mean(axis=0)
    Xmu = X.mean(axis=0)
    Dc, Xc, yc = D - Dmu, X - Xmu, y - ymu
    d, k = Dc.shape[1], Xc.shape[1]
    g = np.block(
        [
            [Dc.T @ Dc + lam_d * np.eye(d), Dc.T @ Xc],
            [Xc.T @ Dc, Xc.T @ Xc + lam_x * np.eye(k)],
        ]
    )
    rhs = np.concatenate([Dc.T @ yc, Xc.T @ yc])
    coef = np.linalg.solve(g, rhs) if np.linalg.matrix_rank(g) == g.shape[0] else np.linalg.lstsq(g, rhs, rcond=None)[0]
    gamma, beta = coef[:d], coef[d:]
    intercept = ymu - float(Dmu @ gamma) - float(Xmu @ beta)
    return gamma, beta, intercept


def two_penalty_predict(D: np.ndarray, X: np.ndarray, gamma, beta, intercept) -> np.ndarray:
    return intercept + D @ gamma + X @ beta


def _cinv_from_svd(S: np.ndarray, Vt: np.ndarray, lam_x: float):
    """(X'X + λ I)^{-1} applied via SVD of centred X = U S Vt."""
    lx = float(lam_x)
    S2 = S * S
    V = Vt.T
    scale = S2 / (lx * (S2 + lx))
    inv_lx = 1.0 / lx

    def apply_vec(v: np.ndarray) -> np.ndarray:
        return v * inv_lx - V @ (scale * (V.T @ v))

    def apply_mat(m: np.ndarray) -> np.ndarray:
        return m * inv_lx - V @ (scale[:, None] * (V.T @ m))

    return apply_vec, apply_mat


def two_penalty_from_svd(
    Dc: np.ndarray,
    Xc: np.ndarray,
    yc: np.ndarray,
    lam_d: float,
    lam_x: float,
    S: np.ndarray,
    Vt: np.ndarray,
    DtD: np.ndarray,
    DtX: np.ndarray,
    Dty: np.ndarray,
    Xty: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    apply_vec, apply_mat = _cinv_from_svd(S, Vt, lam_x)
    d = Dc.shape[1]
    cinv_xty = apply_vec(Xty)
    cinv_xtd = apply_mat(DtX.T)
    schur = DtD + lam_d * np.eye(d) - DtX @ cinv_xtd
    rhs = Dty - DtX @ cinv_xty
    try:
        gamma = np.linalg.solve(schur, rhs)
    except np.linalg.LinAlgError:
        gamma = np.linalg.lstsq(schur, rhs, rcond=None)[0]
    beta = cinv_xty - cinv_xtd @ gamma
    return gamma, beta


def _inner_mse_grid(
    D: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    lam_d_grid: np.ndarray,
    lam_x_grid: np.ndarray,
    n_splits: int,
) -> np.ndarray:
    n = int(y.shape[0])
    n_splits = int(min(n_splits, max(2, n // 3)))
    kf = KFold(n_splits=n_splits, shuffle=False)
    mse = np.zeros((lam_d_grid.size, lam_x_grid.size), dtype=np.float64)
    for tr, te in kf.split(y):
        Dtr, Xtr, ytr = D[tr], X[tr], y[tr]
        Dte, Xte, yte = D[te], X[te], y[te]
        ymu = float(ytr.mean())
        Dmu = Dtr.mean(axis=0)
        Xmu = Xtr.mean(axis=0)
        Dc, Xc, yc = Dtr - Dmu, Xtr - Xmu, ytr - ymu
        if Xc.shape[0] < 2 or np.unique(yc).size < 2:
            mse += np.mean((yte - ymu) ** 2)
            continue
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        DtD = Dc.T @ Dc
        DtX = Dc.T @ Xc
        Dty = Dc.T @ yc
        Xty = Xc.T @ yc
        Dtec = Dte - Dmu
        Xtec = Xte - Xmu
        for j, lx in enumerate(lam_x_grid):
            apply_vec, apply_mat = _cinv_from_svd(S, Vt, float(lx))
            cinv_xty = apply_vec(Xty)
            cinv_xtd = apply_mat(DtX.T)
            bcinvb = DtX @ cinv_xtd
            bcinvxty = DtX @ cinv_xty
            for i, ld in enumerate(lam_d_grid):
                schur = DtD + float(ld) * np.eye(Dc.shape[1]) - bcinvb
                rhs = Dty - bcinvxty
                try:
                    gamma = np.linalg.solve(schur, rhs)
                except np.linalg.LinAlgError:
                    gamma = np.linalg.lstsq(schur, rhs, rcond=None)[0]
                beta = cinv_xty - cinv_xtd @ gamma
                pred = ymu + Dtec @ gamma + Xtec @ beta
                mse[i, j] += float(np.mean((yte - pred) ** 2))
    return mse / n_splits


def _fit_joint_2p_one(
    drug_id: int,
    fold: int,
    D_train: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    D_test: np.ndarray,
    X_test: np.ndarray,
    test_cell_ids: list[str],
    test_auc: np.ndarray,
    lam_d_grid: np.ndarray,
    lam_x_grid: np.ndarray,
    inner_cv: int,
) -> dict[str, Any]:
    _pin_blas_threads()
    n_train = int(len(y_train))
    if n_train < max(inner_cv + 1, 10) or np.unique(y_train).size < 2:
        return {"skipped": True, "drug_id": int(drug_id), "fold": int(fold)}
    mse = _inner_mse_grid(D_train, X_train, y_train, lam_d_grid, lam_x_grid, inner_cv)
    ij = np.unravel_index(int(np.argmin(mse)), mse.shape)
    lam_d = float(lam_d_grid[int(ij[0])])
    lam_x = float(lam_x_grid[int(ij[1])])
    gamma, beta, intercept = two_penalty_normal_eq(D_train, X_train, y_train, lam_d, lam_x)
    yhat = two_penalty_predict(D_test, X_test, gamma, beta, intercept)
    pred = pd.DataFrame(
        {
            "cell_id": test_cell_ids,
            "drug_id": int(drug_id),
            "fold": int(fold),
            "auc": test_auc,
            "pred_joint_2p": yhat,
        }
    )
    meta = {
        "drug_id": int(drug_id),
        "fold": int(fold),
        "lam_d": lam_d,
        "lam_x": lam_x,
        "lam_x_over_lam_d": lam_x / lam_d,
        "lam_d_at_min": bool(np.isclose(lam_d, lam_d_grid[0])),
        "lam_d_at_max": bool(np.isclose(lam_d, lam_d_grid[-1])),
        "lam_x_at_min": bool(np.isclose(lam_x, lam_x_grid[0])),
        "lam_x_at_max": bool(np.isclose(lam_x, lam_x_grid[-1])),
        "cv_mse": float(mse[int(ij[0]), int(ij[1])]),
        "intercept": float(intercept),
        "n_train_cells": n_train,
        "n_test_cells": int(len(test_auc)),
        "n_lineage": int(D_train.shape[1]),
        "n_genes": int(X_train.shape[1]),
    }
    return {"skipped": False, "meta": meta, "pred": pred}


def _unpen_lineage_fit(
    D: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    lam_x: float,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Joint fit with λ_D = 0: residualise y and X on [1 | D], ridge X residuals."""
    n = D.shape[0]
    daug = np.hstack([np.ones((n, 1), dtype=np.float64), D])
    coef_y, *_ = np.linalg.lstsq(daug, y, rcond=None)
    coef_x, *_ = np.linalg.lstsq(daug, X, rcond=None)
    y_res = y - daug @ coef_y
    x_res = X - daug @ coef_x
    if x_res.shape[0] < 2:
        beta = np.zeros(X.shape[1], dtype=np.float64)
    else:
        U, S, Vt = np.linalg.svd(x_res, full_matrices=False)
        # β = V (S / (S^2 + λ)) U' y
        filt = S / (S * S + lam_x)
        beta = Vt.T @ (filt * (U.T @ y_res))
    # γ_aug such that daug @ γ_aug + X @ β matches; intercept is γ_aug[0]
    resid_y = y - X @ beta
    gamma_aug, *_ = np.linalg.lstsq(daug, resid_y, rcond=None)
    intercept = float(gamma_aug[0])
    gamma = np.asarray(gamma_aug[1:], dtype=np.float64)
    return gamma, beta, intercept, coef_y, coef_x


def _inner_mse_unpen(
    D: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    lam_x_grid: np.ndarray,
    n_splits: int,
) -> np.ndarray:
    n = int(y.shape[0])
    n_splits = int(min(n_splits, max(2, n // 3)))
    kf = KFold(n_splits=n_splits, shuffle=False)
    mse = np.zeros(lam_x_grid.size, dtype=np.float64)
    for tr, te in kf.split(y):
        ntr = int(len(tr))
        daug = np.hstack([np.ones((ntr, 1), dtype=np.float64), D[tr]])
        coef_y, *_ = np.linalg.lstsq(daug, y[tr], rcond=None)
        coef_x, *_ = np.linalg.lstsq(daug, X[tr], rcond=None)
        y_res = y[tr] - daug @ coef_y
        x_res = X[tr] - daug @ coef_x
        nte = int(len(te))
        daug_te = np.hstack([np.ones((nte, 1), dtype=np.float64), D[te]])
        x_res_te = X[te] - daug_te @ coef_x
        y_lin_te = daug_te @ coef_y
        if x_res.shape[0] < 2 or np.unique(y_res).size < 2:
            mse += np.mean((y[te] - y_lin_te) ** 2)
            continue
        U, S, Vt = np.linalg.svd(x_res, full_matrices=False)
        uty = U.T @ y_res
        for j, lx in enumerate(lam_x_grid):
            filt = S / (S * S + float(lx))
            beta = Vt.T @ (filt * uty)
            pred = y_lin_te + x_res_te @ beta
            mse[j] += float(np.mean((y[te] - pred) ** 2))
    return mse / n_splits


def _fit_joint_unpen_one(
    drug_id: int,
    fold: int,
    D_train: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    D_test: np.ndarray,
    X_test: np.ndarray,
    test_cell_ids: list[str],
    test_auc: np.ndarray,
    lam_x_grid: np.ndarray,
    inner_cv: int,
) -> dict[str, Any]:
    _pin_blas_threads()
    n_train = int(len(y_train))
    if n_train < max(inner_cv + 1, 10) or np.unique(y_train).size < 2:
        return {"skipped": True, "drug_id": int(drug_id), "fold": int(fold)}
    mse = _inner_mse_unpen(D_train, X_train, y_train, lam_x_grid, inner_cv)
    j = int(np.argmin(mse))
    lam_x = float(lam_x_grid[j])
    gamma, beta, intercept, *_ = _unpen_lineage_fit(D_train, X_train, y_train, lam_x)
    yhat = two_penalty_predict(D_test, X_test, gamma, beta, intercept)
    pred = pd.DataFrame(
        {
            "cell_id": test_cell_ids,
            "drug_id": int(drug_id),
            "fold": int(fold),
            "auc": test_auc,
            "pred_joint_unpen": yhat,
        }
    )
    meta = {
        "drug_id": int(drug_id),
        "fold": int(fold),
        "lam_d": 0.0,
        "lam_x": lam_x,
        "lam_x_at_min": bool(np.isclose(lam_x, lam_x_grid[0])),
        "lam_x_at_max": bool(np.isclose(lam_x, lam_x_grid[-1])),
        "cv_mse": float(mse[j]),
        "intercept": float(intercept),
        "n_train_cells": n_train,
        "n_test_cells": int(len(test_auc)),
    }
    return {"skipped": False, "meta": meta, "pred": pred}


def _tasks_for_fold(
    pairs: pd.DataFrame,
    fold: int,
    wanted: set[int],
    train_ids: list[str],
    test_ids: list[str],
    D_train: np.ndarray,
    X_train: np.ndarray,
    D_test: np.ndarray,
    X_test: np.ndarray,
) -> tuple[list[tuple], int]:
    train_pos = {c: i for i, c in enumerate(train_ids)}
    test_pos = {c: i for i, c in enumerate(test_ids)}
    train_pairs = pairs.loc[pairs["fold"].ne(fold)]
    test_pairs = pairs.loc[pairs["fold"].eq(fold)]
    tasks = []
    n_skip = 0
    for drug_id in sorted(wanted):
        tr = train_pairs.loc[train_pairs["drug_id"].eq(drug_id)]
        te = test_pairs.loc[test_pairs["drug_id"].eq(drug_id)]
        tr = tr.loc[tr["cell_id"].astype(str).isin(train_pos)]
        te = te.loc[te["cell_id"].astype(str).isin(test_pos)]
        if tr.empty or te.empty:
            n_skip += 1
            continue
        tr_idx = [train_pos[str(c)] for c in tr["cell_id"].astype(str)]
        te_idx = [test_pos[str(c)] for c in te["cell_id"].astype(str)]
        tasks.append(
            (
                int(drug_id),
                D_train[tr_idx],
                X_train[tr_idx],
                tr["auc"].to_numpy(dtype=np.float64),
                D_test[te_idx],
                X_test[te_idx],
                te["cell_id"].astype(str).tolist(),
                te["auc"].to_numpy(dtype=np.float64),
            )
        )
    return tasks, n_skip


def _run_parallel_arm(
    *,
    name: str,
    worker,
    pairs: pd.DataFrame,
    wanted: set[int],
    tdir: Path,
    expr: pd.DataFrame,
    cell_lineage: pd.Series,
    n_jobs: int,
    extra_kwargs: dict[str, Any],
    pred_col: str,
    run_dir: Path,
) -> dict[str, Any]:
    folds = list_fold_ids(tdir)
    oof_rows: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []
    n_fit = 0
    n_skip = 0
    t0 = time.perf_counter()
    for fold in folds:
        tf = load_fold_transform(tdir, fold)
        train_ids = [str(c) for c in tf.train_cell_ids]
        test_ids = [str(c) for c in tf.test_cell_ids]
        D_train = lineage_design_for_cells(train_ids, cell_lineage, tf.lineage_levels)
        D_test = lineage_design_for_cells(test_ids, cell_lineage, tf.lineage_levels)
        X_train = tf.transform_cells(expr, train_ids, cell_lineage)
        X_test = tf.transform_cells(expr, test_ids, cell_lineage)
        tasks, skipped = _tasks_for_fold(
            pairs, fold, wanted, train_ids, test_ids, D_train, X_train, D_test, X_test
        )
        n_skip += skipped
        raw = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(worker)(
                drug_id,
                fold,
                Dtr,
                Xtr,
                ytr,
                Dte,
                Xte,
                cells,
                yte,
                **extra_kwargs,
            )
            for drug_id, Dtr, Xtr, ytr, Dte, Xte, cells, yte in tqdm(
                tasks, desc=f"{name} fold {fold}", leave=False
            )
        )
        for rec in raw:
            if rec.get("skipped"):
                n_skip += 1
                continue
            n_fit += 1
            oof_rows.append(rec["pred"])
            meta_rows.append(rec["meta"])
    wall = time.perf_counter() - t0
    oof = pd.concat(oof_rows, ignore_index=True) if oof_rows else pd.DataFrame()
    meta = pd.DataFrame(meta_rows)
    oof_path = assert_inside_run_dir(run_dir / f"{name}_oof.parquet", run_dir)
    meta_path = assert_inside_run_dir(run_dir / f"{name}_fit_meta.parquet", run_dir)
    oof.to_parquet(oof_path, index=False)
    meta.to_parquet(meta_path, index=False)
    LOGGER.info("%s: %d fits, %.1f s -> %s", name, n_fit, wall, oof_path)
    return {
        "name": name,
        "pred_col": pred_col,
        "n_fits": n_fit,
        "n_skip": n_skip,
        "wall_seconds": float(wall),
        "oof": oof,
        "meta": meta,
        "oof_path": str(oof_path),
        "meta_path": str(meta_path),
    }


def _run_shared_std(
    cfg: dict[str, Any],
    pairs: pd.DataFrame,
    wanted: set[int],
    tdir: Path,
    expr: pd.DataFrame,
    cell_lineage: pd.Series,
    run_dir: Path,
) -> dict[str, Any]:
    """Original shared-penalty ridge with lineage columns StandardScaled on the training fold."""
    _pin_blas_threads()
    folds = list_fold_ids(tdir)
    alphas = _ridge_alphas(cfg)
    inner_cv = int(cfg["models"]["enet_inner_cv"])
    n_jobs = _physical_core_count()
    feature_names_by_fold: dict[int, list[str]] = {}
    oof_rows: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []
    n_fit = 0
    n_skip = 0
    t0 = time.perf_counter()
    for fold in folds:
        tf = load_fold_transform(tdir, fold)
        train_ids = [str(c) for c in tf.train_cell_ids]
        test_ids = [str(c) for c in tf.test_cell_ids]
        D_train = lineage_design_for_cells(train_ids, cell_lineage, tf.lineage_levels)
        D_test = lineage_design_for_cells(test_ids, cell_lineage, tf.lineage_levels)
        scaler = StandardScaler(with_mean=True, with_std=True)
        D_train_s = scaler.fit_transform(D_train)
        D_test_s = scaler.transform(D_test)
        X_train_expr = tf.transform_cells(expr, train_ids, cell_lineage)
        X_test_expr = tf.transform_cells(expr, test_ids, cell_lineage)
        X_train = np.hstack([X_train_expr, D_train_s])
        X_test = np.hstack([X_test_expr, D_test_s])
        names = [str(g) for g in tf.selected_gene_names] + [
            f"lineage::{lev}" for lev in tf.lineage_levels
        ]
        feature_names_by_fold[int(fold)] = names
        train_pos = {c: i for i, c in enumerate(train_ids)}
        test_pos = {c: i for i, c in enumerate(test_ids)}
        train_pairs = pairs.loc[pairs["fold"].ne(fold)]
        test_pairs = pairs.loc[pairs["fold"].eq(fold)]
        tasks = []
        for drug_id in sorted(wanted):
            tr = train_pairs.loc[train_pairs["drug_id"].eq(drug_id)]
            te = test_pairs.loc[test_pairs["drug_id"].eq(drug_id)]
            tr = tr.loc[tr["cell_id"].astype(str).isin(train_pos)]
            te = te.loc[te["cell_id"].astype(str).isin(test_pos)]
            if tr.empty or te.empty:
                n_skip += 1
                continue
            tr_idx = [train_pos[str(c)] for c in tr["cell_id"].astype(str)]
            te_idx = [test_pos[str(c)] for c in te["cell_id"].astype(str)]
            tasks.append(
                (
                    int(drug_id),
                    X_train[tr_idx],
                    tr["auc"].to_numpy(dtype=np.float64),
                    X_test[te_idx],
                    te["cell_id"].astype(str).tolist(),
                    te["auc"].to_numpy(dtype=np.float64),
                )
            )
        raw = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_fit_one_ridge_fold)(
                drug_id,
                fold,
                Xtr,
                ytr,
                Xte,
                cells,
                yte,
                names,
                alphas,
                inner_cv,
                persist_top_k=None,
            )
            for drug_id, Xtr, ytr, Xte, cells, yte in tqdm(
                tasks, desc=f"shared_std fold {fold}", leave=False
            )
        )
        for rec in raw:
            if rec.get("skipped"):
                n_skip += 1
                continue
            n_fit += 1
            pred = rec["pred"].rename(columns={"pred_ridge": "pred_shared_std"})
            oof_rows.append(pred)
            meta_rows.append(rec["meta"])
    wall = time.perf_counter() - t0
    oof = pd.concat(oof_rows, ignore_index=True) if oof_rows else pd.DataFrame()
    meta = pd.DataFrame(meta_rows)
    oof_path = assert_inside_run_dir(run_dir / "shared_std_oof.parquet", run_dir)
    meta_path = assert_inside_run_dir(run_dir / "shared_std_fit_meta.parquet", run_dir)
    oof.to_parquet(oof_path, index=False)
    meta.to_parquet(meta_path, index=False)
    LOGGER.info("shared_std: %d fits, %.1f s", n_fit, wall)
    return {
        "name": "shared_std",
        "pred_col": "pred_shared_std",
        "n_fits": n_fit,
        "n_skip": n_skip,
        "wall_seconds": float(wall),
        "oof": oof,
        "meta": meta,
        "oof_path": str(oof_path),
        "meta_path": str(meta_path),
        "lineage_scaler": "StandardScaler(with_mean=True, with_std=True) on fold training cells",
        "ridge_alphas": [float(a) for a in alphas],
    }


def _lambda_report(meta: pd.DataFrame, grid: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {"n_fits": int(len(meta))}
    for col, label in (("lam_d", "lam_D"), ("lam_x", "lam_X")):
        if col not in meta.columns:
            continue
        arr = pd.to_numeric(meta[col], errors="coerce").to_numpy(dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        out[label] = {
            "min": float(np.min(finite)) if finite.size else None,
            "q10": float(np.quantile(finite, 0.10)) if finite.size else None,
            "median": float(np.median(finite)) if finite.size else None,
            "q90": float(np.quantile(finite, 0.90)) if finite.size else None,
            "max": float(np.max(finite)) if finite.size else None,
            "n_at_grid_min": int(np.isclose(finite, grid[0]).sum()) if finite.size else 0,
            "n_at_grid_max": int(np.isclose(finite, grid[-1]).sum()) if finite.size else 0,
        }
    if "lam_x_over_lam_d" in meta.columns:
        ratio = pd.to_numeric(meta["lam_x_over_lam_d"], errors="coerce").to_numpy(dtype=np.float64)
        finite = ratio[np.isfinite(ratio)]
        out["lam_X_over_lam_D"] = {
            "min": float(np.min(finite)) if finite.size else None,
            "q10": float(np.quantile(finite, 0.10)) if finite.size else None,
            "median": float(np.median(finite)) if finite.size else None,
            "q90": float(np.quantile(finite, 0.90)) if finite.size else None,
            "max": float(np.max(finite)) if finite.size else None,
        }
    if "lam_d_at_min" in meta.columns:
        out["boundary_counts"] = {
            "lam_D_at_min": int(meta["lam_d_at_min"].sum()),
            "lam_D_at_max": int(meta["lam_d_at_max"].sum()),
            "lam_X_at_min": int(meta["lam_x_at_min"].sum()),
            "lam_X_at_max": int(meta["lam_x_at_max"].sum()),
            "either_at_boundary": int(
                (
                    meta["lam_d_at_min"]
                    | meta["lam_d_at_max"]
                    | meta["lam_x_at_min"]
                    | meta["lam_x_at_max"]
                ).sum()
            ),
        }
    return out


def _merge_boot_cis(per_drug: pd.DataFrame, boot: pd.DataFrame) -> pd.DataFrame:
    """Attach per-drug CI columns only.

    shared_rank_bootstrap names its unused point-lift column the same as the
    true-metric lift already on per_drug (e.g. joint_2p_minus_lineage). Merging
    the full boot frame made pandas emit _x/_y suffixes and then KeyError.
    """
    ci_cols = [c for c in boot.columns if c.endswith("_ci_lo") or c.endswith("_ci_hi")]
    return per_drug.merge(boot[["drug_id"] + ci_cols], on="drug_id", how="left")


def _lift_report(delta: pd.Series, reps: pd.DataFrame, col: str, boot: pd.DataFrame | None) -> dict[str, Any]:
    block = _lift_block(delta.to_numpy(dtype=np.float64))
    block["bootstrap"] = {
        "n_replicates": int(len(reps)),
        "median_of_replicates": float(np.median(reps[col])),
        "ci_lo": float(np.percentile(reps[col], 2.5)),
        "ci_hi": float(np.percentile(reps[col], 97.5)),
    }
    if boot is not None and f"{col}_ci_lo" in boot.columns:
        block["bootstrap"]["share_ci_entirely_positive"] = float((boot[f"{col}_ci_lo"] > 0).mean())
        block["bootstrap"]["share_ci_entirely_negative"] = float((boot[f"{col}_ci_hi"] < 0).mean())
    return block


def run_joint_penalty(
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
    tdir = fold_transform_dir(cfg)
    seed = int(cfg["seed"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    inner_cv = int(cfg["models"]["enet_inner_cv"])
    thresholds = [0.2, 0.3]
    n_jobs = _physical_core_count()
    t0 = datetime.now(timezone.utc)

    prompt1 = verify_prompt1_checksums(root)
    if not prompt1["all_ok"]:
        raise RuntimeError("Prompt 1 checksums failed; halt")
    tf_before = hash_directory(root / GDSC2_TF)
    (run_dir / "fold_transforms_sha256_before.json").write_text(
        json.dumps(tf_before, indent=2), encoding="utf-8"
    )

    inclusion = json.loads(_require(root / INCLUSION).read_text(encoding="utf-8"))
    included = [int(x) for x in inclusion["included_drug_ids"]]
    if len(included) != 266:
        raise RuntimeError(f"Expected 266 included drugs, found {len(included)}")
    wanted = set(included)

    pairs = load_development_pairs(cfg)
    pairs = pairs.loc[pairs["drug_id"].astype(int).isin(wanted)].copy()
    expr = load_development_expression(cfg)
    cell_lineage = (
        pairs[["cell_id", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .set_index("cell_id")["collapsed_lineage"]
        .astype(str)
    )
    lam_grid = np.asarray(LAMBDA_GRID, dtype=np.float64)

    LOGGER.info(
        "Part A: lineage was NOT standardised in shared-penalty arms; running Shared-Std"
    )
    shared_std = _run_shared_std(cfg, pairs, wanted, tdir, expr, cell_lineage, run_dir)

    joint_2p = _run_parallel_arm(
        name="joint_2p",
        worker=_fit_joint_2p_one,
        pairs=pairs,
        wanted=wanted,
        tdir=tdir,
        expr=expr,
        cell_lineage=cell_lineage,
        n_jobs=n_jobs,
        extra_kwargs={
            "lam_d_grid": lam_grid,
            "lam_x_grid": lam_grid,
            "inner_cv": inner_cv,
        },
        pred_col="pred_joint_2p",
        run_dir=run_dir,
    )
    joint_unpen = _run_parallel_arm(
        name="joint_unpen",
        worker=_fit_joint_unpen_one,
        pairs=pairs,
        wanted=wanted,
        tdir=tdir,
        expr=expr,
        cell_lineage=cell_lineage,
        n_jobs=n_jobs,
        extra_kwargs={"lam_x_grid": lam_grid, "inner_cv": inner_cv},
        pred_col="pred_joint_unpen",
        run_dir=run_dir,
    )

    tf_after = hash_directory(root / GDSC2_TF)
    (run_dir / "fold_transforms_sha256_after.json").write_text(
        json.dumps(tf_after, indent=2), encoding="utf-8"
    )
    if not _hashes_equal(tf_before, tf_after):
        raise RuntimeError("data/processed/fold_transforms/ SHA256 changed; halt")

    v4 = pd.read_parquet(_require(root / V4_OOF))
    v2_ridge = pd.read_parquet(_require(root / V2_RIDGE)).rename(columns={"pred_ridge": "pred_expr_ridge"})
    v2_en = pd.read_parquet(_require(root / V2_ENET))
    for frame in (v4, v2_ridge, v2_en):
        frame["cell_id"] = frame["cell_id"].astype(str)
        frame["drug_id"] = frame["drug_id"].astype(int)
        frame["fold"] = frame["fold"].astype(int)

    merged = joint_2p["oof"][["cell_id", "drug_id", "fold", "auc", "pred_joint_2p"]].copy()
    merged["cell_id"] = merged["cell_id"].astype(str)
    merged["drug_id"] = merged["drug_id"].astype(int)
    merged["fold"] = merged["fold"].astype(int)
    merged = (
        merged.merge(
            joint_unpen["oof"][["cell_id", "drug_id", "fold", "pred_joint_unpen"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            shared_std["oof"][["cell_id", "drug_id", "fold", "pred_shared_std"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            v4[["cell_id", "drug_id", "fold", "pred_lineage", "pred_2s_ridge", "pred_2s_en"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            v2_ridge[["cell_id", "drug_id", "fold", "pred_expr_ridge"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            v2_en[["cell_id", "drug_id", "fold", "pred_enet"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
    )
    if merged.empty:
        raise RuntimeError("No overlapping OOF rows across arms")
    LOGGER.info("Merged OOF rows=%d drugs=%d", len(merged), merged["drug_id"].nunique())

    score_cols = {
        "lineage_only": "pred_lineage",
        "two_stage_ridge": "pred_2s_ridge",
        "two_stage_en": "pred_2s_en",
        "expression_ridge": "pred_expr_ridge",
        "elastic_net": "pred_enet",
        "joint_2p": "pred_joint_2p",
        "joint_unpen": "pred_joint_unpen",
        "shared_std": "pred_shared_std",
    }
    scores = {name: per_drug_fold_averaged_spearman(merged, col) for name, col in score_cols.items()}
    per_drug = scores["joint_2p"][["drug_id", "n_folds", "n_rows"]].copy()
    for name, sc in scores.items():
        per_drug = per_drug.merge(
            sc[["drug_id", "spearman"]].rename(columns={"spearman": f"spearman_{name}"}),
            on="drug_id",
        )
    for name in ("joint_2p", "joint_unpen", "two_stage_ridge", "expression_ridge", "shared_std", "two_stage_en", "elastic_net"):
        per_drug[f"{name}_minus_lineage"] = per_drug[f"spearman_{name}"] - per_drug["spearman_lineage_only"]
    per_drug["joint_2p_minus_two_stage_ridge"] = (
        per_drug["spearman_joint_2p"] - per_drug["spearman_two_stage_ridge"]
    )

    folds = sorted(int(f) for f in merged["fold"].unique())
    boot, replicates = shared_rank_bootstrap(
        merged,
        {
            "lineage": "pred_lineage",
            "joint_2p": "pred_joint_2p",
            "joint_unpen": "pred_joint_unpen",
            "2s_ridge": "pred_2s_ridge",
            "expr_ridge": "pred_expr_ridge",
            "shared_std": "pred_shared_std",
        },
        [
            ("joint_2p", "lineage", "joint_2p_minus_lineage"),
            ("joint_unpen", "lineage", "joint_unpen_minus_lineage"),
            ("2s_ridge", "lineage", "two_stage_ridge_minus_lineage"),
            ("expr_ridge", "lineage", "expression_ridge_minus_lineage"),
            ("shared_std", "lineage", "shared_std_minus_lineage"),
            ("joint_2p", "2s_ridge", "joint_2p_minus_two_stage_ridge"),
        ],
        n_boot=n_boot,
        seed=seed,
        folds=folds,
    )
    per_drug = _merge_boot_cis(per_drug, boot)

    lifts = {}
    for name, col in (
        ("joint_2p", "joint_2p_minus_lineage"),
        ("joint_unpen", "joint_unpen_minus_lineage"),
        ("two_stage_ridge", "two_stage_ridge_minus_lineage"),
        ("expression_ridge", "expression_ridge_minus_lineage"),
        ("shared_std", "shared_std_minus_lineage"),
        ("joint_2p_minus_two_stage_ridge", "joint_2p_minus_two_stage_ridge"),
    ):
        lifts[name] = _lift_report(per_drug[col], replicates, col, boot)

    j2p_med = float(per_drug["joint_2p_minus_lineage"].median())
    ts_med = float(per_drug["two_stage_ridge_minus_lineage"].median())
    vs_ts = float(per_drug["joint_2p_minus_two_stage_ridge"].median())
    if abs(j2p_med - 0.09) <= 0.03:
        interpretation = (
            "Joint-2P lands near +0.09. The lift is attributable to penalty structure; "
            "the manuscript's central claim holds as stated."
        )
    elif j2p_med <= 0.02 and ts_med >= 0.05:
        interpretation = (
            "Joint-2P is near zero while 2S-Ridge remains at +0.09. The lift is "
            "attributable to sequential residual fitting; the title must change."
        )
    elif vs_ts >= 0.03:
        interpretation = (
            "Joint-2P materially exceeds 2S-Ridge. The joint model would become the "
            "primary arm and downstream tables would need regenerating. It is reported "
            "here and is not adopted silently."
        )
    else:
        interpretation = (
            f"Joint-2P median lift over lineage-only is {j2p_med:.3f} "
            f"(2S-Ridge {ts_med:.3f}; Joint-2P − 2S-Ridge {vs_ts:.3f}). "
            "See the lift table; do not retitle or swap the primary arm without review."
        )

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "part_a": PART_A,
        "part_a_quotes": {
            "expression_scaler": (
                "features.py StandardScaler(with_mean=True, with_std=True) is fit on "
                "selected residual expression only; transform_cells returns "
                "(selected - scaler_mean) / scale. Lineage one-hots are used to form "
                "residuals and are not passed through the scaler."
            ),
            "shared_penalty_hstack": (
                "models_perdrug.py and compare_estimators.py both do "
                "X_train = np.hstack([X_train_expr, D_train]) with D_train = "
                "lineage_design_for_cells(...) raw 0/1."
            ),
            "two_stage": (
                "two_stage_full.py stage1.fit(D_train, y_train) on raw one-hots; "
                "stage 2 fits X_train from transform_cells (scaled residual expression only)."
            ),
            "b3": (
                "baselines.py hstacks OneHotEncoder drug and lineage columns with no "
                "StandardScaler; RidgeCV uses the sklearn default fit_intercept=True."
            ),
        },
        "shared_std_run": True,
        "frozen_block_evaluated": False,
        "ctrp_touched": False,
        "seed": seed,
        "n_bootstrap": n_boot,
        "lambda_grid": [float(x) for x in lam_grid],
        "inner_cv": inner_cv,
        "n_drugs": int(per_drug["drug_id"].nunique()),
        "n_development_rows": int(len(merged)),
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "gdsc2_fold_transforms_unchanged": True,
        "arms": {name: _summarize_arm(name, sc["spearman"], thresholds) for name, sc in scores.items()},
        "lift_over_lineage_only": {
            k: lifts[k]
            for k in ("joint_2p", "joint_unpen", "two_stage_ridge", "expression_ridge", "shared_std")
        },
        "lift_joint_2p_minus_two_stage_ridge": lifts["joint_2p_minus_two_stage_ridge"],
        "joint_2p_lambda": _lambda_report(joint_2p["meta"], lam_grid),
        "joint_unpen_lambda": _lambda_report(joint_unpen["meta"], lam_grid),
        "wall_clock_seconds": {
            "shared_std": shared_std["wall_seconds"],
            "joint_2p": joint_2p["wall_seconds"],
            "joint_unpen": joint_unpen["wall_seconds"],
        },
        "interpretation": interpretation,
        "prior_arms_read_not_refit": {
            "lineage_only": str(V4_OOF),
            "two_stage_ridge": str(V4_OOF),
            "two_stage_en": str(V4_OOF),
            "expression_ridge": str(V2_RIDGE),
            "elastic_net": str(V2_ENET),
        },
        "started_utc": t0.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    merged.to_parquet(assert_inside_run_dir(run_dir / "oof_predictions.parquet", run_dir), index=False)
    per_drug.to_parquet(assert_inside_run_dir(run_dir / "per_drug_metrics.parquet", run_dir), index=False)
    replicates.to_parquet(
        assert_inside_run_dir(run_dir / "median_lift_replicates.parquet", run_dir), index=False
    )
    dest = assert_inside_run_dir(run_dir / "joint_penalty_report.json", run_dir)
    dest.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report


def complete_joint_penalty_report(
    cfg: dict[str, Any] | None = None,
    *,
    run_id: str,
    run_dir: Path | None = None,
    wall_clock: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Assemble the v10 report from OOF already written. No refit."""
    cfg = cfg or load_config()
    root = Path(cfg["_root"])
    run_dir = Path(run_dir or root / "results" / "runs" / run_id)
    seed = int(cfg["seed"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    inner_cv = int(cfg["models"]["enet_inner_cv"])
    thresholds = [0.2, 0.3]
    lam_grid = np.asarray(LAMBDA_GRID, dtype=np.float64)
    prompt1 = verify_prompt1_checksums(root)
    tf_before = json.loads((run_dir / "fold_transforms_sha256_before.json").read_text(encoding="utf-8"))
    tf_after = hash_directory(root / GDSC2_TF)
    if not _hashes_equal(tf_before, tf_after):
        raise RuntimeError("data/processed/fold_transforms/ SHA256 changed; halt")

    j2p_oof = pd.read_parquet(run_dir / "joint_2p_oof.parquet")
    ju_oof = pd.read_parquet(run_dir / "joint_unpen_oof.parquet")
    ss_oof = pd.read_parquet(run_dir / "shared_std_oof.parquet")
    j2p_meta = pd.read_parquet(run_dir / "joint_2p_fit_meta.parquet")
    ju_meta = pd.read_parquet(run_dir / "joint_unpen_fit_meta.parquet")
    v4 = pd.read_parquet(_require(root / V4_OOF))
    v2_ridge = pd.read_parquet(_require(root / V2_RIDGE)).rename(columns={"pred_ridge": "pred_expr_ridge"})
    v2_en = pd.read_parquet(_require(root / V2_ENET))
    for frame in (j2p_oof, ju_oof, ss_oof, v4, v2_ridge, v2_en):
        frame["cell_id"] = frame["cell_id"].astype(str)
        frame["drug_id"] = frame["drug_id"].astype(int)
        frame["fold"] = frame["fold"].astype(int)

    merged = (
        j2p_oof[["cell_id", "drug_id", "fold", "auc", "pred_joint_2p"]]
        .merge(ju_oof[["cell_id", "drug_id", "fold", "pred_joint_unpen"]], on=["cell_id", "drug_id", "fold"])
        .merge(ss_oof[["cell_id", "drug_id", "fold", "pred_shared_std"]], on=["cell_id", "drug_id", "fold"])
        .merge(
            v4[["cell_id", "drug_id", "fold", "pred_lineage", "pred_2s_ridge", "pred_2s_en"]],
            on=["cell_id", "drug_id", "fold"],
        )
        .merge(v2_ridge[["cell_id", "drug_id", "fold", "pred_expr_ridge"]], on=["cell_id", "drug_id", "fold"])
        .merge(v2_en[["cell_id", "drug_id", "fold", "pred_enet"]], on=["cell_id", "drug_id", "fold"])
    )
    score_cols = {
        "lineage_only": "pred_lineage",
        "two_stage_ridge": "pred_2s_ridge",
        "two_stage_en": "pred_2s_en",
        "expression_ridge": "pred_expr_ridge",
        "elastic_net": "pred_enet",
        "joint_2p": "pred_joint_2p",
        "joint_unpen": "pred_joint_unpen",
        "shared_std": "pred_shared_std",
    }
    scores = {name: per_drug_fold_averaged_spearman(merged, col) for name, col in score_cols.items()}
    per_drug = scores["joint_2p"][["drug_id", "n_folds", "n_rows"]].copy()
    for name, sc in scores.items():
        per_drug = per_drug.merge(
            sc[["drug_id", "spearman"]].rename(columns={"spearman": f"spearman_{name}"}),
            on="drug_id",
        )
    for name in (
        "joint_2p",
        "joint_unpen",
        "two_stage_ridge",
        "expression_ridge",
        "shared_std",
        "two_stage_en",
        "elastic_net",
    ):
        per_drug[f"{name}_minus_lineage"] = (
            per_drug[f"spearman_{name}"] - per_drug["spearman_lineage_only"]
        )
    per_drug["joint_2p_minus_two_stage_ridge"] = (
        per_drug["spearman_joint_2p"] - per_drug["spearman_two_stage_ridge"]
    )
    folds = sorted(int(f) for f in merged["fold"].unique())
    boot, replicates = shared_rank_bootstrap(
        merged,
        {
            "lineage": "pred_lineage",
            "joint_2p": "pred_joint_2p",
            "joint_unpen": "pred_joint_unpen",
            "2s_ridge": "pred_2s_ridge",
            "expr_ridge": "pred_expr_ridge",
            "shared_std": "pred_shared_std",
        },
        [
            ("joint_2p", "lineage", "joint_2p_minus_lineage"),
            ("joint_unpen", "lineage", "joint_unpen_minus_lineage"),
            ("2s_ridge", "lineage", "two_stage_ridge_minus_lineage"),
            ("expr_ridge", "lineage", "expression_ridge_minus_lineage"),
            ("shared_std", "lineage", "shared_std_minus_lineage"),
            ("joint_2p", "2s_ridge", "joint_2p_minus_two_stage_ridge"),
        ],
        n_boot=n_boot,
        seed=seed,
        folds=folds,
    )
    per_drug = _merge_boot_cis(per_drug, boot)
    lifts = {}
    for name, col in (
        ("joint_2p", "joint_2p_minus_lineage"),
        ("joint_unpen", "joint_unpen_minus_lineage"),
        ("two_stage_ridge", "two_stage_ridge_minus_lineage"),
        ("expression_ridge", "expression_ridge_minus_lineage"),
        ("shared_std", "shared_std_minus_lineage"),
        ("joint_2p_minus_two_stage_ridge", "joint_2p_minus_two_stage_ridge"),
    ):
        lifts[name] = _lift_report(per_drug[col], replicates, col, boot)
    j2p_med = float(per_drug["joint_2p_minus_lineage"].median())
    ts_med = float(per_drug["two_stage_ridge_minus_lineage"].median())
    vs_ts = float(per_drug["joint_2p_minus_two_stage_ridge"].median())
    if abs(j2p_med - 0.09) <= 0.03:
        interpretation = (
            "Joint-2P lands near +0.09. The lift is attributable to penalty structure; "
            "the manuscript's central claim holds as stated."
        )
    elif j2p_med <= 0.02 and ts_med >= 0.05:
        interpretation = (
            "Joint-2P is near zero while 2S-Ridge remains at +0.09. The lift is "
            "attributable to sequential residual fitting; the title must change."
        )
    elif vs_ts >= 0.03:
        interpretation = (
            "Joint-2P materially exceeds 2S-Ridge. The joint model would become the "
            "primary arm and downstream tables would need regenerating. It is reported "
            "here and is not adopted silently."
        )
    else:
        interpretation = (
            f"Joint-2P median lift over lineage-only is {j2p_med:.3f} "
            f"(2S-Ridge {ts_med:.3f}; Joint-2P − 2S-Ridge {vs_ts:.3f}). "
            "See the lift table; do not retitle or swap the primary arm without review."
        )
    walls = wall_clock or {
        "shared_std": 1631.4,
        "joint_2p": 1889.4,
        "joint_unpen": 424.1,
    }
    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "report_completed_from_artifacts": True,
        "part_a": PART_A,
        "shared_std_run": True,
        "frozen_block_evaluated": False,
        "ctrp_touched": False,
        "seed": seed,
        "n_bootstrap": n_boot,
        "lambda_grid": [float(x) for x in lam_grid],
        "inner_cv": inner_cv,
        "n_drugs": int(per_drug["drug_id"].nunique()),
        "n_development_rows": int(len(merged)),
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "gdsc2_fold_transforms_unchanged": True,
        "arms": {name: _summarize_arm(name, sc["spearman"], thresholds) for name, sc in scores.items()},
        "lift_over_lineage_only": {
            k: lifts[k]
            for k in ("joint_2p", "joint_unpen", "two_stage_ridge", "expression_ridge", "shared_std")
        },
        "lift_joint_2p_minus_two_stage_ridge": lifts["joint_2p_minus_two_stage_ridge"],
        "joint_2p_lambda": _lambda_report(j2p_meta, lam_grid),
        "joint_unpen_lambda": _lambda_report(ju_meta, lam_grid),
        "wall_clock_seconds": walls,
        "interpretation": interpretation,
        "prior_arms_read_not_refit": {
            "lineage_only": str(V4_OOF),
            "two_stage_ridge": str(V4_OOF),
            "two_stage_en": str(V4_OOF),
            "expression_ridge": str(V2_RIDGE),
            "elastic_net": str(V2_ENET),
        },
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    merged.to_parquet(assert_inside_run_dir(run_dir / "oof_predictions.parquet", run_dir), index=False)
    per_drug.to_parquet(assert_inside_run_dir(run_dir / "per_drug_metrics.parquet", run_dir), index=False)
    replicates.to_parquet(
        assert_inside_run_dir(run_dir / "median_lift_replicates.parquet", run_dir), index=False
    )
    dest = assert_inside_run_dir(run_dir / "joint_penalty_report.json", run_dir)
    dest.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s from existing artifacts", dest)
    return report
