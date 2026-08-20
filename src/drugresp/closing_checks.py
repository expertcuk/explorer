"""v16: CTRP inner-CV sibling audit, Lineage-only-Std, Joint-2P grid extension.

Three parts in sequence. Writes only under results/runs/<run_id>/.
Does not touch either frozen block beyond reading cached development OOF,
the Drug Explorer, or any prior run directory. Reuses existing fold transforms.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold, check_cv
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from drugresp.compare_estimators import _fit_one_ridge_fold, _ridge_alphas
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.ctrp_penalty import (
    THRESHOLDS,
    _arm_block,
    _hashes_equal,
    _halt,
    _three_intervals,
)
from drugresp.ctrp_replication import CTRP_PROCESSED, development_pairs
from drugresp.evaluate import per_drug_fold_averaged_spearman
from drugresp.features import (
    fold_transform_dir,
    lineage_design_for_cells,
    list_fold_ids,
    load_development_expression,
    load_fold_transform,
)
from drugresp.io_load import load_development_pairs
from drugresp.joint_penalty import (
    LAMBDA_GRID,
    _fit_joint_2p_one,
    _jsonable,
    _lambda_report,
    _unpen_lineage_fit,
    two_penalty_predict,
)
from drugresp.models_perdrug import _physical_core_count, _pin_blas_threads, hash_directory
from drugresp.negative_controls import verify_prompt1_checksums
from drugresp.resampling_audit import _attach_groups
from drugresp.robustness import verify_ctrp_checksums

LOGGER = logging.getLogger(__name__)

SIBLING_GROUPS = [
    "PG_CVCL_0040",
    "PG_CVCL_1074",
    "PG_CVCL_1219",
    "PG_CVCL_1425",
    "PG_CVCL_1846",
    "PG_CVCL_2075",
]
EXTENDED_GRID = np.logspace(-4, 12, 40)
GDSC2_TF = Path("data/processed/fold_transforms")
CTRP_TF = Path("data/processed/ctrp/fold_transforms")
GDSC2_INCLUSION = Path("results/inclusion.json")
V10_OOF = Path("results/runs/v10_joint_penalty/oof_predictions.parquet")
V10_META = Path("results/runs/v10_joint_penalty/joint_2p_fit_meta.parquet")
V14_OOF = Path("results/runs/v14_ctrp_penalty/oof_predictions.parquet")
V14_META = Path("results/runs/v14_ctrp_penalty/joint_2p_fit_meta.parquet")
GDSC2_PART = Path("data/processed/partition.parquet")
CTRP_PART = Path("data/processed/ctrp/partition.parquet")


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _ridge_inner_splits(n: int, y: np.ndarray, inner_cv: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner splits as RidgeCV(cv=inner_cv integer) generates them."""
    cv = check_cv(inner_cv)
    dummy = np.zeros(int(n))
    return list(cv.split(dummy, y))


def _joint_inner_splits(n: int, y: np.ndarray, inner_cv: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner splits as Joint-2P / Joint-Unpen generate them."""
    n_splits = int(min(inner_cv, max(2, int(n) // 3)))
    kf = KFold(n_splits=n_splits, shuffle=False)
    return list(kf.split(y))


def _splits_equal(
    a: list[tuple[np.ndarray, np.ndarray]],
    b: list[tuple[np.ndarray, np.ndarray]],
) -> bool:
    if len(a) != len(b):
        return False
    for (tr_a, te_a), (tr_b, te_b) in zip(a, b):
        if not np.array_equal(tr_a, tr_b) or not np.array_equal(te_a, te_b):
            return False
    return True


def _pair_cells(part: pd.DataFrame) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    dev = part.loc[part["split"].eq("development")].copy()
    dev["cell_id"] = dev["cell_id"].astype(str)
    dev["patient_group_id"] = dev["patient_group_id"].astype(str)
    for gid in SIBLING_GROUPS:
        cells = sorted(dev.loc[dev["patient_group_id"].eq(gid), "cell_id"].unique().tolist())
        if len(cells) != 2:
            _halt(f"{gid} does not have exactly two development members: {cells}")
        out[gid] = cells
    return out


def part_a_sibling_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read-only reconstruction of CTRPv2 development inner-CV splits."""
    root = Path(cfg["_root"])
    inner_cv = int(cfg["models"]["enet_inner_cv"])
    inclusion = json.loads(_require(root / CTRP_PROCESSED / "inclusion.json").read_text(encoding="utf-8"))
    wanted = [int(x) for x in inclusion["included_drug_ids"]]
    if len(wanted) != 483:
        _halt(f"Expected 483 included CTRP drugs, found {len(wanted)}")
    pairs = development_pairs(cfg)
    pairs = pairs.loc[pairs["drug_id"].astype(int).isin(set(wanted))].copy()
    pairs["cell_id"] = pairs["cell_id"].astype(str)
    pairs["drug_id"] = pairs["drug_id"].astype(int)
    part = pd.read_parquet(root / CTRP_PART)
    pair_cells = _pair_cells(part)
    tdir = root / CTRP_TF
    folds = list_fold_ids(tdir)
    if sorted(folds) != [0, 1, 2, 3, 4]:
        _halt(f"Expected CTRP folds 0-4, found {folds}")

    per_pair = {
        gid: {
            "members": pair_cells[gid],
            "n_both_in_outer_train_inner_splits": 0,
            "n_separated": 0,
            "affected_drug_ids": set(),
        }
        for gid in SIBLING_GROUPS
    }
    n_inner_splits_total = 0
    n_fitted = 0
    n_skipped = 0
    n_ridge_joint_mismatch = 0
    inner_splits_with_separation = 0
    affected_drugs: set[int] = set()

    for fold in folds:
        tf = load_fold_transform(tdir, fold)
        train_ids = {str(c) for c in tf.train_cell_ids}
        train_pairs = pairs.loc[pairs["fold"].ne(fold)]
        for drug_id in wanted:
            tr = train_pairs.loc[train_pairs["drug_id"].eq(drug_id)]
            tr = tr.loc[tr["cell_id"].isin(train_ids)]
            y = tr["auc"].to_numpy(dtype=np.float64)
            n = int(len(y))
            if n < max(inner_cv + 1, 10) or np.unique(y).size < 2:
                n_skipped += 1
                continue
            n_fitted += 1
            cells = tr["cell_id"].astype(str).tolist()
            pos = {c: i for i, c in enumerate(cells)}
            ridge_splits = _ridge_inner_splits(n, y, inner_cv)
            joint_splits = _joint_inner_splits(n, y, inner_cv)
            if not _splits_equal(ridge_splits, joint_splits):
                n_ridge_joint_mismatch += 1
            splits = ridge_splits
            n_inner_splits_total += len(splits)
            split_separated = [False] * len(splits)
            for gid, members in pair_cells.items():
                i = pos.get(members[0])
                j = pos.get(members[1])
                if i is None or j is None:
                    continue
                rec = per_pair[gid]
                rec["n_both_in_outer_train_inner_splits"] += len(splits)
                rec["affected_drug_ids"].add(int(drug_id))
                for s, (_tr, te) in enumerate(splits):
                    te_set = set(int(x) for x in te)
                    in_te_i = i in te_set
                    in_te_j = j in te_set
                    if in_te_i != in_te_j:
                        rec["n_separated"] += 1
                        split_separated[s] = True
                        affected_drugs.add(int(drug_id))
            inner_splits_with_separation += int(sum(split_separated))

    n_separated_total = int(sum(rec["n_separated"] for rec in per_pair.values()))
    frac = (
        float(n_separated_total) / float(n_inner_splits_total)
        if n_inner_splits_total
        else 0.0
    )
    pair_out = {}
    for gid, rec in per_pair.items():
        both = int(rec["n_both_in_outer_train_inner_splits"])
        sep = int(rec["n_separated"])
        pair_out[gid] = {
            "members": rec["members"],
            "n_both_present": both,
            "n_separated": sep,
            "share_separated_given_both_present": float(sep / both) if both else 0.0,
            "n_compounds_with_both_in_some_train_fold": int(len(rec["affected_drug_ids"])),
        }
    report = {
        "read_only": True,
        "no_fitting": True,
        "inner_cv": inner_cv,
        "ridge_cv_reconstruction": (
            "sklearn.model_selection.check_cv(inner_cv) -> KFold(n_splits=3, shuffle=False); "
            "RidgeCV(cv=inner_cv) uses this splitter."
        ),
        "joint_cv_reconstruction": (
            "KFold(n_splits=min(inner_cv, max(2, n//3)), shuffle=False). "
            "For every fitted (compound, fold) with n>=10 this equals 3-fold KFold shuffle=False."
        ),
        "row_order": (
            "development_pairs filtered by fold.ne(outer) then drug_id then "
            "cell_id in fold-transform train_cell_ids; DataFrame order preserved."
        ),
        "n_splits_reduction": "min(inner_cv, max(2, n//3)); skipped if n < max(inner_cv+1, 10) or y has <2 unique values",
        "n_compounds": 483,
        "n_outer_folds": 5,
        "n_fitted_compound_folds": int(n_fitted),
        "n_skipped_compound_folds": int(n_skipped),
        "n_inner_splits_total": int(n_inner_splits_total),
        "n_ridge_joint_split_mismatches": int(n_ridge_joint_mismatch),
        "per_pair": pair_out,
        "n_separated_pair_instances": n_separated_total,
        "separated_pair_instances_as_fraction_of_all_inner_splits": frac,
        "n_inner_splits_with_at_least_one_separation": int(inner_splits_with_separation),
        "n_compounds_affected": int(len(affected_drugs)),
        "affected_drug_ids": sorted(int(d) for d in affected_drugs),
        "inert_wording_stands": bool(n_separated_total == 0),
        "wording": (
            "The 'inert' wording is demonstrated fact and stands."
            if n_separated_total == 0
            else (
                "Patient multiplicity is extremely sparse: ungrouped inner CV did "
                "separate sibling lines in a non-zero number of inner splits. "
                "Part B provides the GroupKFold sensitivity check."
            )
        ),
    }
    LOGGER.info(
        "Part A: %d separated pair-instances / %d inner splits (%.6f); "
        "%d/%d compounds affected; ridge/joint mismatches=%d",
        n_separated_total,
        n_inner_splits_total,
        frac,
        len(affected_drugs),
        483,
        n_ridge_joint_mismatch,
    )
    return report


def _fit_ridge_grouped(
    drug_id: int,
    fold: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    test_cell_ids: list[str],
    test_auc: np.ndarray,
    feature_names: list[str],
    alphas: np.ndarray,
    inner_cv: int,
    groups: np.ndarray,
) -> dict[str, Any]:
    _pin_blas_threads()
    if len(y_train) < max(inner_cv + 1, 10) or np.unique(y_train).size < 2:
        return {"skipped": True, "drug_id": int(drug_id), "fold": int(fold)}
    n_groups = int(pd.unique(groups).size)
    n_splits = int(min(inner_cv, max(2, len(y_train) // 3), max(2, n_groups)))
    if n_groups < n_splits:
        n_splits = int(n_groups)
    if n_splits < 2:
        return {"skipped": True, "drug_id": int(drug_id), "fold": int(fold)}
    cv = list(GroupKFold(n_splits=n_splits, shuffle=False).split(X_train, y_train, groups))
    model = RidgeCV(
        alphas=alphas,
        cv=cv,
        scoring="neg_mean_squared_error",
        fit_intercept=True,
    )
    model.fit(X_train, y_train)
    pred = pd.DataFrame(
        {
            "cell_id": test_cell_ids,
            "drug_id": int(drug_id),
            "fold": int(fold),
            "auc": test_auc,
            "pred_ridge": model.predict(X_test),
        }
    )
    meta = {
        "drug_id": int(drug_id),
        "fold": int(fold),
        "alpha": float(model.alpha_),
        "n_train_cells": int(len(y_train)),
        "n_test_cells": int(len(test_auc)),
        "n_splits": n_splits,
        "grouped": True,
    }
    return {"skipped": False, "pred": pred, "meta": meta}


def _fit_joint_unpen_grouped(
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
    groups: np.ndarray,
) -> dict[str, Any]:
    _pin_blas_threads()
    n_train = int(len(y_train))
    if n_train < max(inner_cv + 1, 10) or np.unique(y_train).size < 2:
        return {"skipped": True, "drug_id": int(drug_id), "fold": int(fold)}
    mse = _inner_mse_unpen_grouped(D_train, X_train, y_train, lam_x_grid, inner_cv, groups)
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
        "cv_mse": float(mse[j]),
        "intercept": float(intercept),
        "n_train_cells": n_train,
        "n_test_cells": int(len(test_auc)),
        "grouped": True,
    }
    return {"skipped": False, "pred": pred, "meta": meta}


def _inner_mse_unpen_grouped(
    D: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    lam_x_grid: np.ndarray,
    n_splits: int,
    groups: np.ndarray,
) -> np.ndarray:
    n = int(y.shape[0])
    n_groups = int(pd.unique(groups).size)
    n_splits = int(min(n_splits, max(2, n // 3), max(2, n_groups)))
    if n_groups < n_splits:
        n_splits = int(n_groups)
    gkf = GroupKFold(n_splits=n_splits, shuffle=False)
    mse = np.zeros(lam_x_grid.size, dtype=np.float64)
    n_used = 0
    for tr, te in gkf.split(y, groups=groups):
        n_used += 1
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
    return mse / max(n_used, 1)


def _screen_pairs_and_tf(cfg: dict[str, Any], screen: str):
    root = Path(cfg["_root"])
    if screen == "gdsc2":
        inclusion = json.loads(_require(root / GDSC2_INCLUSION).read_text(encoding="utf-8"))
        wanted = sorted(int(x) for x in inclusion["included_drug_ids"])
        pairs = load_development_pairs(cfg)
        pairs = pairs.loc[pairs["drug_id"].astype(int).isin(set(wanted))].copy()
        pairs["cell_id"] = pairs["cell_id"].astype(str)
        expr = load_development_expression(cfg)
        expr.index = expr.index.astype(str)
        tdir = fold_transform_dir(cfg)
        part = pd.read_parquet(root / GDSC2_PART)
        cached = pd.read_parquet(_require(root / V10_OOF))
        n_expected = 266 * 5
    elif screen == "ctrp":
        inclusion = json.loads(_require(root / CTRP_PROCESSED / "inclusion.json").read_text(encoding="utf-8"))
        wanted = [int(x) for x in inclusion["included_drug_ids"]]
        pairs = development_pairs(cfg)
        pairs = pairs.loc[pairs["drug_id"].astype(int).isin(set(wanted))].copy()
        pairs["cell_id"] = pairs["cell_id"].astype(str)
        expr = pd.read_parquet(root / CTRP_PROCESSED / "expression_development.parquet")
        expr.index = expr.index.astype(str)
        tdir = root / CTRP_TF
        part = pd.read_parquet(root / CTRP_PART)
        cached = pd.read_parquet(_require(root / V14_OOF))
        n_expected = 483 * 5
    else:
        raise ValueError(screen)
    pairs["drug_id"] = pairs["drug_id"].astype(int)
    cell_lineage = (
        pairs[["cell_id", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .set_index("cell_id")["collapsed_lineage"]
        .astype(str)
    )
    group_map = (
        part[["cell_id", "patient_group_id"]]
        .drop_duplicates("cell_id")
        .assign(cell_id=lambda d: d["cell_id"].astype(str))
        .set_index("cell_id")["patient_group_id"]
        .astype(str)
    )
    cached["cell_id"] = cached["cell_id"].astype(str)
    cached["drug_id"] = cached["drug_id"].astype(int)
    cached["fold"] = cached["fold"].astype(int)
    return wanted, pairs, expr, tdir, cell_lineage, group_map, cached, n_expected, part


def _collect_lineage_std(
    *,
    wanted: list[int],
    pairs: pd.DataFrame,
    tdir: Path,
    cell_lineage: pd.Series,
    group_map: pd.Series,
    alphas: np.ndarray,
    inner_cv: int,
    n_jobs: int,
    grouped: bool,
    pred_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, int, float]:
    folds = list_fold_ids(tdir)
    oof_rows: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []
    n_fit = 0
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
        names = [f"lineage::{lev}" for lev in tf.lineage_levels]
        train_pos = {c: i for i, c in enumerate(train_ids)}
        test_pos = {c: i for i, c in enumerate(test_ids)}
        train_pairs = pairs.loc[pairs["fold"].ne(fold)]
        test_pairs = pairs.loc[pairs["fold"].eq(fold)]
        tasks = []
        for drug_id in wanted:
            tr = train_pairs.loc[train_pairs["drug_id"].eq(int(drug_id))]
            te = test_pairs.loc[test_pairs["drug_id"].eq(int(drug_id))]
            tr = tr.loc[tr["cell_id"].astype(str).isin(train_pos)]
            te = te.loc[te["cell_id"].astype(str).isin(test_pos)]
            if tr.empty or te.empty:
                continue
            tr_idx = [train_pos[str(c)] for c in tr["cell_id"].astype(str)]
            te_idx = [test_pos[str(c)] for c in te["cell_id"].astype(str)]
            cells_tr = tr["cell_id"].astype(str).tolist()
            groups = group_map.loc[cells_tr].to_numpy()
            tasks.append(
                (
                    int(drug_id),
                    D_train_s[tr_idx],
                    tr["auc"].to_numpy(dtype=np.float64),
                    D_test_s[te_idx],
                    te["cell_id"].astype(str).tolist(),
                    te["auc"].to_numpy(dtype=np.float64),
                    groups,
                )
            )
        desc = f"lineage_std{' grouped' if grouped else ''} fold {fold}"
        if grouped:
            raw = Parallel(n_jobs=n_jobs, prefer="processes")(
                delayed(_fit_ridge_grouped)(
                    did, fold, Xtr, ytr, Xte, cells, yte, names, alphas, inner_cv, groups
                )
                for did, Xtr, ytr, Xte, cells, yte, groups in tqdm(tasks, desc=desc, leave=False)
            )
        else:
            raw = Parallel(n_jobs=n_jobs, prefer="processes")(
                delayed(_fit_one_ridge_fold)(
                    did, fold, Xtr, ytr, Xte, cells, yte, names, alphas, inner_cv, None
                )
                for did, Xtr, ytr, Xte, cells, yte, _groups in tqdm(tasks, desc=desc, leave=False)
            )
        for rec in raw:
            if rec.get("skipped"):
                continue
            n_fit += 1
            pred = rec["pred"].rename(columns={"pred_ridge": pred_col})
            oof_rows.append(pred)
            if rec.get("meta") is not None:
                meta_rows.append(rec["meta"])
    wall = time.perf_counter() - t0
    oof = pd.concat(oof_rows, ignore_index=True) if oof_rows else pd.DataFrame()
    meta = pd.DataFrame(meta_rows)
    return oof, meta, n_fit, wall


def _collect_joint_unpen_grouped(
    *,
    wanted: list[int],
    pairs: pd.DataFrame,
    tdir: Path,
    expr: pd.DataFrame,
    cell_lineage: pd.Series,
    group_map: pd.Series,
    inner_cv: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, int, float]:
    folds = list_fold_ids(tdir)
    lam_grid = np.asarray(LAMBDA_GRID, dtype=np.float64)
    oof_rows: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []
    n_fit = 0
    t0 = time.perf_counter()
    for fold in folds:
        tf = load_fold_transform(tdir, fold)
        train_ids = [str(c) for c in tf.train_cell_ids]
        test_ids = [str(c) for c in tf.test_cell_ids]
        D_train = lineage_design_for_cells(train_ids, cell_lineage, tf.lineage_levels)
        D_test = lineage_design_for_cells(test_ids, cell_lineage, tf.lineage_levels)
        X_train = tf.transform_cells(expr, train_ids, cell_lineage)
        X_test = tf.transform_cells(expr, test_ids, cell_lineage)
        train_pos = {c: i for i, c in enumerate(train_ids)}
        test_pos = {c: i for i, c in enumerate(test_ids)}
        train_pairs = pairs.loc[pairs["fold"].ne(fold)]
        test_pairs = pairs.loc[pairs["fold"].eq(fold)]
        tasks = []
        for drug_id in wanted:
            tr = train_pairs.loc[train_pairs["drug_id"].eq(int(drug_id))]
            te = test_pairs.loc[test_pairs["drug_id"].eq(int(drug_id))]
            tr = tr.loc[tr["cell_id"].astype(str).isin(train_pos)]
            te = te.loc[te["cell_id"].astype(str).isin(test_pos)]
            if tr.empty or te.empty:
                continue
            tr_idx = [train_pos[str(c)] for c in tr["cell_id"].astype(str)]
            te_idx = [test_pos[str(c)] for c in te["cell_id"].astype(str)]
            cells_tr = tr["cell_id"].astype(str).tolist()
            groups = group_map.loc[cells_tr].to_numpy()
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
                    groups,
                )
            )
        raw = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_fit_joint_unpen_grouped)(
                did, fold, Dtr, Xtr, ytr, Dte, Xte, cells, yte, lam_grid, inner_cv, groups
            )
            for did, Dtr, Xtr, ytr, Dte, Xte, cells, yte, groups in tqdm(
                tasks, desc=f"joint_unpen grouped fold {fold}", leave=False
            )
        )
        for rec in raw:
            if rec.get("skipped"):
                continue
            n_fit += 1
            oof_rows.append(rec["pred"])
            meta_rows.append(rec["meta"])
    wall = time.perf_counter() - t0
    oof = pd.concat(oof_rows, ignore_index=True) if oof_rows else pd.DataFrame()
    meta = pd.DataFrame(meta_rows)
    return oof, meta, n_fit, wall


def _screen_contrasts(
    std_oof: pd.DataFrame,
    cached: pd.DataFrame,
    part: pd.DataFrame,
    n_boot: int,
    seed: int,
    pred_std: str,
) -> dict[str, Any]:
    merged = cached.merge(
        std_oof[["cell_id", "drug_id", "fold", pred_std]],
        on=["cell_id", "drug_id", "fold"],
        how="inner",
    )
    if merged.empty:
        _halt("No overlapping OOF rows for Lineage-only-Std")
    scores_raw = per_drug_fold_averaged_spearman(merged, "pred_lineage")
    scores_std = per_drug_fold_averaged_spearman(merged, pred_std)
    scores_shared = per_drug_fold_averaged_spearman(merged, "pred_shared_std")
    scores_ju = per_drug_fold_averaged_spearman(merged, "pred_joint_unpen")
    scores_j2 = per_drug_fold_averaged_spearman(merged, "pred_joint_2p")
    per_drug = scores_raw[["drug_id"]].copy()
    per_drug["spearman_lineage_only"] = per_drug["drug_id"].map(
        scores_raw.set_index("drug_id")["spearman"]
    )
    per_drug["spearman_lineage_only_std"] = per_drug["drug_id"].map(
        scores_std.set_index("drug_id")["spearman"]
    )
    per_drug["spearman_shared_std"] = per_drug["drug_id"].map(
        scores_shared.set_index("drug_id")["spearman"]
    )
    per_drug["spearman_joint_unpen"] = per_drug["drug_id"].map(
        scores_ju.set_index("drug_id")["spearman"]
    )
    per_drug["spearman_joint_2p"] = per_drug["drug_id"].map(
        scores_j2.set_index("drug_id")["spearman"]
    )
    per_drug["lineage_std_minus_lineage"] = (
        per_drug["spearman_lineage_only_std"] - per_drug["spearman_lineage_only"]
    )
    per_drug["shared_std_minus_lineage_std"] = (
        per_drug["spearman_shared_std"] - per_drug["spearman_lineage_only_std"]
    )
    per_drug["joint_unpen_minus_lineage_std"] = (
        per_drug["spearman_joint_unpen"] - per_drug["spearman_lineage_only_std"]
    )
    per_drug["joint_2p_minus_lineage_std"] = (
        per_drug["spearman_joint_2p"] - per_drug["spearman_lineage_only_std"]
    )
    merged_g = _attach_groups(merged, part)
    folds = sorted(int(f) for f in merged_g["fold"].unique())
    lifts = {
        "lineage_only_std_minus_lineage_only": _three_intervals(
            merged_g, pred_std, "pred_lineage", folds, n_boot, seed
        ),
        "shared_std_minus_lineage_only_std": _three_intervals(
            merged_g, "pred_shared_std", pred_std, folds, n_boot, seed
        ),
        "joint_unpen_minus_lineage_only_std": _three_intervals(
            merged_g, "pred_joint_unpen", pred_std, folds, n_boot, seed
        ),
        "joint_2p_minus_lineage_only_std": _three_intervals(
            merged_g, "pred_joint_2p", pred_std, folds, n_boot, seed
        ),
    }
    shared_lift = lifts["shared_std_minus_lineage_only_std"]
    still_below = bool(shared_lift["median"] < 0 and shared_lift["excludes_zero"]["two_way"])
    return {
        "n_drugs": int(per_drug["drug_id"].nunique()),
        "n_rows": int(len(merged)),
        "arms": {
            "lineage_only": _arm_block("lineage_only", scores_raw["spearman"]),
            "lineage_only_std": _arm_block("lineage_only_std", scores_std["spearman"]),
            "shared_std": _arm_block("shared_std", scores_shared["spearman"]),
            "joint_unpen": _arm_block("joint_unpen", scores_ju["spearman"]),
            "joint_2p": _arm_block("joint_2p", scores_j2["spearman"]),
        },
        "lifts": lifts,
        "shared_penalty_still_below_identically_scaled_baseline": still_below,
        "per_drug": per_drug,
        "merged": merged,
    }


def part_b_lineage_std(
    cfg: dict[str, Any],
    run_dir: Path,
    part_a: dict[str, Any],
) -> dict[str, Any]:
    root = Path(cfg["_root"])
    seed = int(cfg["seed"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    inner_cv = int(cfg["models"]["enet_inner_cv"])
    alphas = _ridge_alphas(cfg)
    n_jobs = _physical_core_count()
    _pin_blas_threads()
    gdsc_before = hash_directory(root / GDSC2_TF)
    ctrp_before = hash_directory(root / CTRP_TF)

    screens: dict[str, Any] = {}
    for screen in ("gdsc2", "ctrp"):
        LOGGER.info("Part B: Lineage-only-Std on %s", screen)
        wanted, pairs, expr, tdir, cell_lineage, group_map, cached, n_expected, part = (
            _screen_pairs_and_tf(cfg, screen)
        )
        oof, meta, n_fit, wall = _collect_lineage_std(
            wanted=wanted,
            pairs=pairs,
            tdir=tdir,
            cell_lineage=cell_lineage,
            group_map=group_map,
            alphas=alphas,
            inner_cv=inner_cv,
            n_jobs=n_jobs,
            grouped=False,
            pred_col="pred_lineage_std",
        )
        if n_fit != n_expected:
            _halt(f"{screen} Lineage-only-Std completed {n_fit} fits, expected {n_expected}")
        oof.to_parquet(
            assert_inside_run_dir(run_dir / f"{screen}_lineage_std_oof.parquet", run_dir),
            index=False,
        )
        if not meta.empty:
            meta.to_parquet(
                assert_inside_run_dir(run_dir / f"{screen}_lineage_std_fit_meta.parquet", run_dir),
                index=False,
            )
        contrasts = _screen_contrasts(oof, cached, part, n_boot, seed, "pred_lineage_std")
        contrasts["per_drug"].to_parquet(
            assert_inside_run_dir(run_dir / f"{screen}_lineage_std_per_drug.parquet", run_dir),
            index=False,
        )
        screens[screen] = {
            "n_fits": n_fit,
            "n_fits_expected": n_expected,
            "wall_clock_seconds": float(wall),
            "scaler": "StandardScaler(with_mean=True, with_std=True) on fold training lineage design, then per-drug subset — identical to Shared-Std",
            "alpha_grid": "numpy.logspace(-2, 9, 60) via ridge_compare",
            "inner_cv": inner_cv,
            "n_drugs": contrasts["n_drugs"],
            "n_rows": contrasts["n_rows"],
            "arms": contrasts["arms"],
            "lifts": contrasts["lifts"],
            "shared_penalty_still_below_identically_scaled_baseline": contrasts[
                "shared_penalty_still_below_identically_scaled_baseline"
            ],
        }
        LOGGER.info(
            "Part B %s: lineage_std median=%.4f raw=%.4f shared-std vs std-baseline median lift=%.4f still_below=%s (%.1f s)",
            screen,
            contrasts["arms"]["lineage_only_std"]["median"],
            contrasts["arms"]["lineage_only"]["median"],
            contrasts["lifts"]["shared_std_minus_lineage_only_std"]["median"],
            contrasts["shared_penalty_still_below_identically_scaled_baseline"],
            wall,
        )

    grouped_block: dict[str, Any]
    if int(part_a["n_separated_pair_instances"]) == 0:
        grouped_block = {
            "skipped": True,
            "reason": "Part A separated-pair count was zero; GroupKFold sensitivity check not required.",
        }
        LOGGER.info("Part B grouped inner CV skipped (Part A count is zero)")
    else:
        LOGGER.info("Part A non-zero; fitting Lineage-only-Std and Joint-Unpen with GroupKFold on CTRP")
        wanted, pairs, expr, tdir, cell_lineage, group_map, cached, n_expected, part = (
            _screen_pairs_and_tf(cfg, "ctrp")
        )
        std_oof, std_meta, n_std, wall_std = _collect_lineage_std(
            wanted=wanted,
            pairs=pairs,
            tdir=tdir,
            cell_lineage=cell_lineage,
            group_map=group_map,
            alphas=alphas,
            inner_cv=inner_cv,
            n_jobs=n_jobs,
            grouped=True,
            pred_col="pred_lineage_std_grouped",
        )
        if n_std != n_expected:
            _halt(f"CTRP grouped Lineage-only-Std completed {n_std} fits, expected {n_expected}")
        ju_oof, ju_meta, n_ju, wall_ju = _collect_joint_unpen_grouped(
            wanted=wanted,
            pairs=pairs,
            tdir=tdir,
            expr=expr,
            cell_lineage=cell_lineage,
            group_map=group_map,
            inner_cv=inner_cv,
            n_jobs=n_jobs,
        )
        if n_ju != n_expected:
            _halt(f"CTRP grouped Joint-Unpen completed {n_ju} fits, expected {n_expected}")
        std_oof.to_parquet(
            assert_inside_run_dir(run_dir / "ctrp_lineage_std_grouped_oof.parquet", run_dir),
            index=False,
        )
        ju_oof.to_parquet(
            assert_inside_run_dir(run_dir / "ctrp_joint_unpen_grouped_oof.parquet", run_dir),
            index=False,
        )
        merged = cached.merge(
            std_oof[["cell_id", "drug_id", "fold", "pred_lineage_std_grouped"]],
            on=["cell_id", "drug_id", "fold"],
        ).merge(
            ju_oof[["cell_id", "drug_id", "fold", "pred_joint_unpen"]].rename(
                columns={"pred_joint_unpen": "pred_joint_unpen_grouped"}
            ),
            on=["cell_id", "drug_id", "fold"],
        )
        scores_lin_g = per_drug_fold_averaged_spearman(merged, "pred_lineage_std_grouped")
        scores_ju_g = per_drug_fold_averaged_spearman(merged, "pred_joint_unpen_grouped")
        scores_ju = per_drug_fold_averaged_spearman(merged, "pred_joint_unpen")
        scores_lin = per_drug_fold_averaged_spearman(merged, "pred_lineage")
        per_drug = scores_lin[["drug_id"]].copy()
        per_drug["spearman_lineage_only"] = per_drug["drug_id"].map(
            scores_lin.set_index("drug_id")["spearman"]
        )
        per_drug["spearman_lineage_std_grouped"] = per_drug["drug_id"].map(
            scores_lin_g.set_index("drug_id")["spearman"]
        )
        per_drug["spearman_joint_unpen"] = per_drug["drug_id"].map(
            scores_ju.set_index("drug_id")["spearman"]
        )
        per_drug["spearman_joint_unpen_grouped"] = per_drug["drug_id"].map(
            scores_ju_g.set_index("drug_id")["spearman"]
        )
        per_drug["ungrouped_lift"] = (
            per_drug["spearman_joint_unpen"] - per_drug["spearman_lineage_only"]
        )
        per_drug["grouped_lift"] = (
            per_drug["spearman_joint_unpen_grouped"] - per_drug["spearman_lineage_std_grouped"]
        )
        per_drug["grouped_minus_ungrouped_lift"] = (
            per_drug["grouped_lift"] - per_drug["ungrouped_lift"]
        )
        merged_g = _attach_groups(merged, part)
        folds = sorted(int(f) for f in merged_g["fold"].unique())
        ungrouped_lift = _three_intervals(
            merged_g, "pred_joint_unpen", "pred_lineage", folds, n_boot, seed
        )
        grouped_lift = _three_intervals(
            merged_g, "pred_joint_unpen_grouped", "pred_lineage_std_grouped", folds, n_boot, seed
        )
        delta = float(grouped_lift["median"] - ungrouped_lift["median"])
        grouped_block = {
            "skipped": False,
            "n_fits_lineage_std_grouped": n_std,
            "n_fits_joint_unpen_grouped": n_ju,
            "wall_clock_seconds": {"lineage_std_grouped": wall_std, "joint_unpen_grouped": wall_ju},
            "inner_cv": "GroupKFold on patient_group_id within each training fold; n_splits=min(3, max(2, n//3), n_groups)",
            "arms": {
                "lineage_only_std_grouped": _arm_block(
                    "lineage_only_std_grouped", scores_lin_g["spearman"]
                ),
                "joint_unpen_grouped": _arm_block("joint_unpen_grouped", scores_ju_g["spearman"]),
            },
            "ungrouped_joint_unpen_minus_lineage": ungrouped_lift,
            "grouped_joint_unpen_minus_lineage_std": grouped_lift,
            "median_lift_change_grouped_minus_ungrouped": delta,
            "material_change": bool(abs(delta) >= 0.01),
        }
        LOGGER.info(
            "Part B grouped: ungrouped lift=%.4f grouped lift=%.4f delta=%.4f material=%s",
            ungrouped_lift["median"],
            grouped_lift["median"],
            delta,
            abs(delta) >= 0.01,
        )

    gdsc_after = hash_directory(root / GDSC2_TF)
    ctrp_after = hash_directory(root / CTRP_TF)
    if not _hashes_equal(gdsc_before, gdsc_after):
        _halt("GDSC2 fold_transforms SHA256 changed during Part B")
    if not _hashes_equal(ctrp_before, ctrp_after):
        _halt("CTRP fold_transforms SHA256 changed during Part B")

    still_gdsc = screens["gdsc2"]["shared_penalty_still_below_identically_scaled_baseline"]
    still_ctrp = screens["ctrp"]["shared_penalty_still_below_identically_scaled_baseline"]
    return {
        "scaler": "fold-level StandardScaler on lineage one-hots, identical to Shared-Std",
        "gdsc2": screens["gdsc2"],
        "ctrp": screens["ctrp"],
        "shared_penalty_still_below_when_both_scaled": {
            "gdsc2": still_gdsc,
            "ctrp": still_ctrp,
            "both_screens": bool(still_gdsc and still_ctrp),
        },
        "grouped_inner_cv_sensitivity": grouped_block,
        "fold_transforms_unchanged": True,
    }


def _boundary_mask(meta: pd.DataFrame) -> pd.Series:
    return (
        meta["lam_d_at_min"].astype(bool)
        | meta["lam_d_at_max"].astype(bool)
        | meta["lam_x_at_min"].astype(bool)
        | meta["lam_x_at_max"].astype(bool)
    )


def _arm_order(medians: dict[str, float]) -> list[str]:
    return [k for k, _ in sorted(medians.items(), key=lambda kv: kv[1], reverse=True)]


def _part_c_screen(
    cfg: dict[str, Any],
    screen: str,
    run_dir: Path,
    n_jobs: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    root = Path(cfg["_root"])
    inner_cv = int(cfg["models"]["enet_inner_cv"])
    wanted, pairs, expr, tdir, cell_lineage, _group_map, cached, _n_exp, part = (
        _screen_pairs_and_tf(cfg, screen)
    )
    meta_path = root / (V10_META if screen == "gdsc2" else V14_META)
    meta = pd.read_parquet(_require(meta_path))
    bound = _boundary_mask(meta)
    n_boundary = int(bound.sum())
    n_total = int(len(meta))
    boundary_keys = set(zip(meta.loc[bound, "drug_id"].astype(int), meta.loc[bound, "fold"].astype(int)))
    LOGGER.info("%s: refitting %d/%d boundary Joint-2P fits on extended grid", screen, n_boundary, n_total)

    ext = np.asarray(EXTENDED_GRID, dtype=np.float64)
    orig_grid = np.asarray(LAMBDA_GRID, dtype=np.float64)
    oof_rows: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []
    n_fit = 0
    t0 = time.perf_counter()
    folds = list_fold_ids(tdir)
    for fold in folds:
        needed = {int(d) for d, f in boundary_keys if int(f) == int(fold)}
        if not needed:
            continue
        tf = load_fold_transform(tdir, fold)
        train_ids = [str(c) for c in tf.train_cell_ids]
        test_ids = [str(c) for c in tf.test_cell_ids]
        D_train = lineage_design_for_cells(train_ids, cell_lineage, tf.lineage_levels)
        D_test = lineage_design_for_cells(test_ids, cell_lineage, tf.lineage_levels)
        X_train = tf.transform_cells(expr, train_ids, cell_lineage)
        X_test = tf.transform_cells(expr, test_ids, cell_lineage)
        train_pos = {c: i for i, c in enumerate(train_ids)}
        test_pos = {c: i for i, c in enumerate(test_ids)}
        train_pairs = pairs.loc[pairs["fold"].ne(fold)]
        test_pairs = pairs.loc[pairs["fold"].eq(fold)]
        tasks = []
        for drug_id in needed:
            tr = train_pairs.loc[train_pairs["drug_id"].eq(int(drug_id))]
            te = test_pairs.loc[test_pairs["drug_id"].eq(int(drug_id))]
            tr = tr.loc[tr["cell_id"].astype(str).isin(train_pos)]
            te = te.loc[te["cell_id"].astype(str).isin(test_pos)]
            if tr.empty or te.empty:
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
        raw = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_fit_joint_2p_one)(
                did, fold, Dtr, Xtr, ytr, Dte, Xte, cells, yte, ext, ext, inner_cv
            )
            for did, Dtr, Xtr, ytr, Dte, Xte, cells, yte in tqdm(
                tasks, desc=f"{screen} joint_2p_ext fold {fold}", leave=False
            )
        )
        for rec in raw:
            if rec.get("skipped"):
                continue
            n_fit += 1
            oof_rows.append(rec["pred"])
            meta_rows.append(rec["meta"])
    wall = time.perf_counter() - t0
    if n_fit != n_boundary:
        _halt(f"{screen} extended-grid Joint-2P completed {n_fit} fits, expected {n_boundary}")
    new_oof = pd.concat(oof_rows, ignore_index=True)
    new_meta = pd.DataFrame(meta_rows)
    new_oof["cell_id"] = new_oof["cell_id"].astype(str)
    new_oof["drug_id"] = new_oof["drug_id"].astype(int)
    new_oof["fold"] = new_oof["fold"].astype(int)

    still_boundary = (
        new_meta["lam_d_at_min"].astype(bool)
        | new_meta["lam_d_at_max"].astype(bool)
        | new_meta["lam_x_at_min"].astype(bool)
        | new_meta["lam_x_at_max"].astype(bool)
    )
    n_still = int(still_boundary.sum())
    n_moved = int((~still_boundary).sum())

    spliced = cached.copy()
    key = ["cell_id", "drug_id", "fold"]
    incoming = new_oof[key + ["pred_joint_2p"]].rename(columns={"pred_joint_2p": "pred_joint_2p_new"})
    spliced = spliced.merge(incoming, on=key, how="left")
    use_new = spliced["pred_joint_2p_new"].notna()
    spliced.loc[use_new, "pred_joint_2p"] = spliced.loc[use_new, "pred_joint_2p_new"]
    spliced = spliced.drop(columns=["pred_joint_2p_new"])

    keep_meta = meta.loc[~bound].copy()
    spliced_meta = pd.concat([keep_meta, new_meta], ignore_index=True)

    scores_before = per_drug_fold_averaged_spearman(cached, "pred_joint_2p")
    scores_after = per_drug_fold_averaged_spearman(spliced, "pred_joint_2p")
    scores_lin = per_drug_fold_averaged_spearman(cached, "pred_lineage")

    merged_g_before = _attach_groups(cached, part)
    merged_g_after = _attach_groups(spliced, part)
    folds_int = sorted(int(f) for f in cached["fold"].unique())
    lift_before = _three_intervals(
        merged_g_before, "pred_joint_2p", "pred_lineage", folds_int, n_boot, seed
    )
    lift_after = _three_intervals(
        merged_g_after, "pred_joint_2p", "pred_lineage", folds_int, n_boot, seed
    )

    lam_before = _lambda_report(meta, orig_grid)
    lam_after = _lambda_report(spliced_meta, ext)

    medians_before: dict[str, float] = {}
    medians_after: dict[str, float] = {}
    for col, name in (
        ("pred_joint_2p", "joint_2p"),
        ("pred_2s_ridge", "two_stage_ridge"),
        ("pred_joint_unpen", "joint_unpen"),
        ("pred_2s_en", "two_stage_en"),
        ("pred_lineage", "lineage_only"),
        ("pred_shared_std", "shared_std"),
        ("pred_expr_ridge", "expression_ridge"),
    ):
        if col not in cached.columns:
            continue
        medians_before[name] = float(per_drug_fold_averaged_spearman(cached, col)["spearman"].median())
        if name == "joint_2p":
            medians_after[name] = float(scores_after["spearman"].median())
        else:
            medians_after[name] = medians_before[name]
    order_before = _arm_order(medians_before)
    order_after = _arm_order(medians_after)
    order_unchanged = order_before == order_after
    lift_move = abs(float(lift_after["median"] - lift_before["median"]))
    ratio_before = float(lam_before["lam_X_over_lam_D"]["median"])
    ratio_after = float(lam_after["lam_X_over_lam_D"]["median"])
    if ratio_before <= 0 or ratio_after <= 0:
        same_om = False
    else:
        same_om = bool(0.1 <= (ratio_after / ratio_before) <= 10.0)

    new_oof.to_parquet(
        assert_inside_run_dir(run_dir / f"{screen}_joint_2p_extended_oof.parquet", run_dir),
        index=False,
    )
    new_meta.to_parquet(
        assert_inside_run_dir(run_dir / f"{screen}_joint_2p_extended_fit_meta.parquet", run_dir),
        index=False,
    )
    spliced.to_parquet(
        assert_inside_run_dir(run_dir / f"{screen}_joint_2p_spliced_oof.parquet", run_dir),
        index=False,
    )

    median_spearman_move = abs(
        float(scores_after["spearman"].median() - scores_before["spearman"].median())
    )
    return {
        "n_fits_total": n_total,
        "n_boundary_original": n_boundary,
        "n_refit": n_fit,
        "n_moved_to_interior": n_moved,
        "n_still_at_boundary": n_still,
        "extended_grid": "numpy.logspace(-4, 12, 40) on both axes",
        "wall_clock_seconds": float(wall),
        "joint_2p_median_before": float(scores_before["spearman"].median()),
        "joint_2p_median_after": float(scores_after["spearman"].median()),
        "lift_over_lineage_before": lift_before,
        "lift_over_lineage_after": lift_after,
        "lift_median_change": float(lift_after["median"] - lift_before["median"]),
        "lambda_ratio_before": lam_before["lam_X_over_lam_D"],
        "lambda_ratio_after": lam_after["lam_X_over_lam_D"],
        "lambda_before": lam_before,
        "lambda_after": lam_after,
        "arm_order_before": order_before,
        "arm_order_after": order_after,
        "acceptance": {
            "arm_ordering_unchanged": order_unchanged,
            "lift_moves_by_less_than_0_01": bool(lift_move < 0.01),
            "penalty_ratio_same_order_of_magnitude": same_om,
            "all_hold": bool(order_unchanged and lift_move < 0.01 and same_om),
        },
        "median_spearman_change": float(scores_after["spearman"].median() - scores_before["spearman"].median()),
        "median_spearman_abs_change": median_spearman_move,
    }


def part_c_boundary(cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    n_jobs = _physical_core_count()
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    seed = int(cfg["seed"])
    _pin_blas_threads()
    root = Path(cfg["_root"])
    gdsc_before = hash_directory(root / GDSC2_TF)
    ctrp_before = hash_directory(root / CTRP_TF)
    out: dict[str, Any] = {}
    for screen in ("gdsc2", "ctrp"):
        LOGGER.info("Part C: extended-grid Joint-2P on %s", screen)
        out[screen] = _part_c_screen(cfg, screen, run_dir, n_jobs, n_boot, seed)
        acc = out[screen]["acceptance"]
        LOGGER.info(
            "Part C %s: moved=%d still_boundary=%d lift_delta=%.5f order_unchanged=%s same_om=%s",
            screen,
            out[screen]["n_moved_to_interior"],
            out[screen]["n_still_at_boundary"],
            out[screen]["lift_median_change"],
            acc["arm_ordering_unchanged"],
            acc["penalty_ratio_same_order_of_magnitude"],
        )
    gdsc_after = hash_directory(root / GDSC2_TF)
    ctrp_after = hash_directory(root / CTRP_TF)
    if not _hashes_equal(gdsc_before, gdsc_after):
        _halt("GDSC2 fold_transforms SHA256 changed during Part C")
    if not _hashes_equal(ctrp_before, ctrp_after):
        _halt("CTRP fold_transforms SHA256 changed during Part C")
    out["fold_transforms_unchanged"] = True
    return out


def run_closing_checks(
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
    t0 = datetime.now(timezone.utc)

    prompt1 = verify_prompt1_checksums(root)
    if not prompt1["all_ok"]:
        _halt("Prompt 1 checksum mismatch")
    ctrp_ck = verify_ctrp_checksums(root)
    if not ctrp_ck["all_ok"]:
        _halt("CTRP checksum mismatch")
    gdsc_tf_before = hash_directory(root / GDSC2_TF)
    ctrp_tf_before = hash_directory(root / CTRP_TF)

    LOGGER.info("Part A — CTRPv2 inner-CV sibling audit")
    part_a = part_a_sibling_audit(cfg)
    LOGGER.info("Part B — Lineage-only-Std")
    part_b = part_b_lineage_std(cfg, run_dir, part_a)
    LOGGER.info("Part C — Joint-2P extended grid")
    part_c = part_c_boundary(cfg, run_dir)

    prompt1_after = verify_prompt1_checksums(root)
    ctrp_after = verify_ctrp_checksums(root)
    if not prompt1_after["all_ok"]:
        _halt("Prompt 1 checksum mismatch after v16")
    if not ctrp_after["all_ok"]:
        _halt("CTRP checksum mismatch after v16")
    gdsc_tf_after = hash_directory(root / GDSC2_TF)
    ctrp_tf_after = hash_directory(root / CTRP_TF)
    if not _hashes_equal(gdsc_tf_before, gdsc_tf_after):
        _halt("GDSC2 fold_transforms SHA256 changed")
    if not _hashes_equal(ctrp_tf_before, ctrp_tf_after):
        _halt("CTRP fold_transforms SHA256 changed")

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "part_a_inner_cv_sibling_audit": part_a,
        "part_b_lineage_only_std": part_b,
        "part_c_penalty_grid_boundary": part_c,
        "prompt1_checksums_ok": prompt1_after["all_ok"],
        "prompt1_checksums": prompt1_after,
        "ctrp_checksums_ok": ctrp_after["all_ok"],
        "ctrp_checksums": ctrp_after,
        "gdsc2_fold_transforms_unchanged": True,
        "ctrp_fold_transforms_unchanged": True,
        "seed": int(cfg["seed"]),
        "n_bootstrap": int(cfg["evaluation"]["n_bootstrap"]),
        "fast_rank_bootstrap": True,
        "started_utc": t0.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    dest = assert_inside_run_dir(run_dir / "closing_checks.json", run_dir)
    dest.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report
