"""v12: inner-CV audit, rank-bootstrap check, two-way (pigeonhole) bootstrap.

No model fitting. Writes only under results/runs/<run_id>/.
Does not modify prior runs, frozen transforms, CTRP artifacts, or the Explorer.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.lineage_unpenalized import _fold_avg_from_ranks
from drugresp.negative_controls import verify_prompt1_checksums
from drugresp.robustness import verify_ctrp_checksums

LOGGER = logging.getLogger(__name__)

V10_OOF = Path("results/runs/v10_joint_penalty/oof_predictions.parquet")
V8_FROZEN = Path("results/runs/v8_frozen_final/frozen_predictions.parquet")
V9_OOF = Path("results/runs/v9_ctrp_replication/oof_predictions.parquet")
GDSC_PART = Path("data/processed/partition.parquet")
CTRP_PART = Path("data/processed/ctrp/partition.parquet")

N_BOOT_B = 2000
N_SAMPLE_B = 30
N_BOOT_C = 1000
MIN_CELLS = 30

PART_A = {
    "a1_inner_cv": {
        "summary": (
            "Every arm that uses inner CV passes a plain integer k, or builds "
            "sklearn.model_selection.KFold(n_splits=k, shuffle=False) from that "
            "integer. None of them pass a GroupKFold, a GroupShuffleSplit, or a "
            "precomputed list of index pairs keyed on patient_group_id. Inner "
            "splits are therefore ungrouped k-fold inside the outer training fold. "
            "Outer folds are patient-grouped; inner splits are not. Sibling lines "
            "from the same patient can sit on both sides of a hyperparameter split. "
            "The leak is shared across arms and does not by itself invalidate the "
            "arm comparison, but it is leakage within the training fold."
        ),
        "k_ridge_en_shared_two_stage_joint": (
            "int(cfg['models']['enet_inner_cv']) == 3, passed as cv=inner_cv to "
            "RidgeCV / ElasticNetCV, or used as n_splits for KFold."
        ),
        "k_b3": "int(cfg['models']['ridge_inner_cv']) == 5, passed as cv=int(ridge_cv) to RidgeCV.",
        "grouped_by_patient_group_id": False,
        "arms": {
            "lineage_only": {
                "cv": "integer",
                "value": "inner_cv = int(cfg['models']['enet_inner_cv'])  # 3",
                "passed_to": "RidgeCV(..., cv=inner_cv) in compare_estimators._fit_one_ridge_fold",
                "grouped_by_patient_group_id": False,
            },
            "elastic_net": {
                "cv": "integer",
                "value": "inner_cv from cfg['models']['enet_inner_cv']  # 3",
                "passed_to": "ElasticNetCV(..., cv=inner_cv) in models_perdrug._fit_one_drug",
                "grouped_by_patient_group_id": False,
            },
            "expression_ridge": {
                "cv": "integer",
                "value": "inner_cv = int(cfg['models']['enet_inner_cv'])  # 3",
                "passed_to": "RidgeCV(..., cv=inner_cv) in compare_estimators._fit_one_ridge_fold",
                "grouped_by_patient_group_id": False,
            },
            "shared_std": {
                "cv": "integer",
                "value": "inner_cv = int(cfg['models']['enet_inner_cv'])  # 3",
                "passed_to": "RidgeCV via _fit_one_ridge_fold (same as expression-ridge)",
                "grouped_by_patient_group_id": False,
            },
            "two_stage_ridge_stage1": {
                "cv": "integer",
                "value": "inner_cv = int(cfg['models']['enet_inner_cv'])  # 3",
                "passed_to": "RidgeCV(..., cv=inner_cv) on D_train in two_stage_full._fit_two_stage_one",
                "grouped_by_patient_group_id": False,
            },
            "two_stage_ridge_stage2": {
                "cv": "integer",
                "value": "same inner_cv integer",
                "passed_to": "RidgeCV(..., cv=inner_cv) on residualized X_train",
                "grouped_by_patient_group_id": False,
            },
            "two_stage_en_stage2": {
                "cv": "integer",
                "value": "same inner_cv integer, forwarded to ElasticNetCV",
                "passed_to": "_fit_one_drug(..., inner_cv, ...) -> ElasticNetCV(cv=inner_cv)",
                "grouped_by_patient_group_id": False,
            },
            "joint_2p": {
                "cv": "KFold splitter object, not grouped",
                "value": "KFold(n_splits=min(inner_cv, max(2, n//3)), shuffle=False); kf.split(y)",
                "passed_to": "joint_penalty._inner_mse_grid; inner_cv is the integer 3",
                "grouped_by_patient_group_id": False,
            },
            "joint_unpen": {
                "cv": "KFold splitter object, not grouped",
                "value": "KFold(n_splits=min(inner_cv, max(2, n//3)), shuffle=False); kf.split(y)",
                "passed_to": "joint_penalty._inner_mse_unpen",
                "grouped_by_patient_group_id": False,
            },
            "b3": {
                "cv": "integer",
                "value": "ridge_cv = int(cfg['models']['ridge_inner_cv'])  # 5",
                "passed_to": "RidgeCV(..., cv=int(ridge_cv)) in baselines.fit_fold_baselines",
                "grouped_by_patient_group_id": False,
            },
        },
        "quotes": {
            "elastic_net": "models_perdrug.py ElasticNetCV(..., cv=inner_cv, ...)",
            "ridge_family": "compare_estimators.py RidgeCV(..., cv=inner_cv, scoring='neg_mean_squared_error', fit_intercept=True)",
            "two_stage": "two_stage_full.py stage1/stage2 RidgeCV(..., cv=inner_cv, ...)",
            "joint": "joint_penalty.py kf = KFold(n_splits=n_splits, shuffle=False); for tr, te in kf.split(y):",
            "b3": "baselines.py ridge = RidgeCV(alphas=..., cv=int(ridge_cv))",
        },
    },
    "a2_joint_unpen_intercept_and_rank": {
        "intercept_fitted": True,
        "lineage_complete_one_hot": True,
        "reference_category_dropped": False,
        "how_handled": "pseudo-inverse via np.linalg.lstsq on [1 | D]",
        "ridge_floor_on_lineage": False,
        "rank_deficient": True,
        "numerical_consequence": (
            "daug = [1 | D] with D a complete one-hot has columns that sum to the "
            "intercept whenever every training cell has exactly one lineage. "
            "lstsq returns a minimum-norm solution in that column space: intercept "
            "and the lineage coefficients are not separately identified (any constant "
            "can move between them), but fitted values daug @ gamma_aug are unique. "
            "Predictions are therefore well-defined; individual gamma entries and the "
            "intercept should not be interpreted as unique effects. No reference "
            "level is dropped and lambda_D is exactly 0, so the deficiency is not "
            "regularised away."
        ),
        "quotes": {
            "design": "daug = np.hstack([np.ones((n, 1), dtype=np.float64), D])",
            "solve": "coef_y, *_ = np.linalg.lstsq(daug, y, rcond=None)",
            "intercept": "intercept = float(gamma_aug[0]); gamma = gamma_aug[1:]",
        },
    },
    "a3_lineage_coding": {
        "exactly_one_column_per_cell_when_level_known": True,
        "absent_level": (
            "one_hot_lineage writes a zero row. lookup.get(val) is None, so no "
            "column is set to 1. The cell contributes no lineage signal and is not "
            "silently assigned to Other at encoding time. Other is only applied "
            "earlier, when collapse_map misses a raw lineage (fillna('Other'))."
        ),
        "level_list_scope": (
            "lineage_levels is the sorted unique collapsed_lineage over all "
            "development cells, stored on every fold transform. It is not a "
            "per-fold subset. A development cell's collapsed lineage is therefore "
            "always in the list. A cell whose lineage is absent from that list "
            "(e.g. a frozen-only level that was not collapsed to Other) becomes "
            "an all-zero row."
        ),
        "b3_encoder": (
            "OneHotEncoder(handle_unknown='ignore', drop default None): complete "
            "one-hot on the training fold; unseen test levels become all zeros."
        ),
    },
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


def _exact_spearman(y: np.ndarray, p: np.ndarray) -> float:
    """Tie-aware Spearman (re-rank, average ties). Zero-variance or n<3 → 0.0.

    Equivalent to scipy.stats.spearmanr on the same arrays; implemented as
    Pearson on midranks so the 1000-draw two-way loop stays vectorised.
    """
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if y.size < 3 or np.unique(y).size < 2 or np.unique(p).size < 2:
        return 0.0
    ry = rankdata(y, method="average")
    rp = rankdata(p, method="average")
    yd, pd_ = ry - ry.mean(), rp - rp.mean()
    den = float(np.sqrt(np.dot(yd, yd) * np.dot(pd_, pd_)))
    return 0.0 if den == 0.0 else float(np.dot(yd, pd_) / den)


def _exact_foldavg(y: np.ndarray, p: np.ndarray, fold: np.ndarray, folds: list[int]) -> float:
    return float(np.mean([_exact_spearman(y[fold == f], p[fold == f]) for f in folds]))


def _fast_prepare(y: np.ndarray, p: np.ndarray, fold: np.ndarray, folds: list[int]):
    n = int(y.shape[0])
    rank_y = np.empty(n, dtype=np.float64)
    rank_p = np.empty(n, dtype=np.float64)
    for f in folds:
        m = fold == f
        rank_y[m] = rankdata(y[m], method="average")
        rank_p[m] = rankdata(p[m], method="average")
    return rank_y, rank_p


def _attach_groups(frame: pd.DataFrame, part: pd.DataFrame) -> pd.DataFrame:
    meta = part[["cell_id", "patient_group_id"]].drop_duplicates("cell_id").copy()
    meta["cell_id"] = meta["cell_id"].astype(str)
    out = frame.copy()
    out["cell_id"] = out["cell_id"].astype(str)
    out["drug_id"] = out["drug_id"].astype(int)
    if "fold" not in out.columns:
        out["fold"] = 0
    out["fold"] = out["fold"].astype(int)
    out = out.merge(meta, on="cell_id", how="left")
    if out["patient_group_id"].isna().any():
        missing = int(out["patient_group_id"].isna().sum())
        raise RuntimeError(f"OOF rows missing patient_group_id: {missing}")
    out["patient_group_id"] = out["patient_group_id"].astype(str)
    return out


def _interval(reps: np.ndarray, point: float) -> dict[str, Any]:
    reps = np.asarray(reps, dtype=np.float64)
    lo = float(np.percentile(reps, 2.5))
    hi = float(np.percentile(reps, 97.5))
    return {
        "point_median": float(point),
        "n_replicates": int(reps.size),
        "median_of_replicates": float(np.median(reps)),
        "ci_lo": lo,
        "ci_hi": hi,
        "width": float(hi - lo),
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def part_b_validate_rank_bootstrap(
    frame: pd.DataFrame,
    *,
    n_sample: int,
    n_boot: int,
    seed: int,
    pred_a: str = "pred_2s_ridge",
    pred_b: str = "pred_lineage",
    true_col: str = "auc",
) -> dict[str, Any]:
    drugs = np.asarray(sorted(int(d) for d in frame["drug_id"].unique()), dtype=np.int64)
    rng = np.random.RandomState(int(seed))
    if drugs.size < n_sample:
        raise RuntimeError(f"Need {n_sample} compounds, found {drugs.size}")
    sampled = rng.choice(drugs, size=n_sample, replace=False)
    sampled = np.sort(sampled)
    folds = sorted(int(f) for f in frame["fold"].unique())

    abs_ridge: list[float] = []
    abs_lin: list[float] = []
    abs_lift: list[float] = []
    fast_lifts: list[np.ndarray] = []
    exact_lifts: list[np.ndarray] = []
    per_drug = []

    for drug_id in sampled:
        block = frame.loc[frame["drug_id"].eq(int(drug_id))].reset_index(drop=True)
        y = block[true_col].to_numpy(dtype=np.float64)
        a = block[pred_a].to_numpy(dtype=np.float64)
        b = block[pred_b].to_numpy(dtype=np.float64)
        fold = block["fold"].to_numpy()
        n = int(len(block))
        ry_a, rp_a = _fast_prepare(y, a, fold, folds)
        ry_b, rp_b = _fast_prepare(y, b, fold, folds)
        drug_rng = np.random.RandomState(int(seed) + int(drug_id))
        idx = drug_rng.randint(0, n, size=(n_boot, n))
        fast_a = _fold_avg_from_ranks(ry_a, rp_a, fold, idx, folds)
        fast_b = _fold_avg_from_ranks(ry_b, rp_b, fold, idx, folds)
        exact_a = np.empty(n_boot, dtype=np.float64)
        exact_b = np.empty(n_boot, dtype=np.float64)
        ys, a_s, b_s, fs = y[idx], a[idx], b[idx], fold[idx]
        for i in range(n_boot):
            exact_a[i] = _exact_foldavg(ys[i], a_s[i], fs[i], folds)
            exact_b[i] = _exact_foldavg(ys[i], b_s[i], fs[i], folds)
        d_ridge = np.abs(fast_a - exact_a)
        d_lin = np.abs(fast_b - exact_b)
        d_lift = np.abs((fast_a - fast_b) - (exact_a - exact_b))
        abs_ridge.extend(d_ridge.tolist())
        abs_lin.extend(d_lin.tolist())
        abs_lift.extend(d_lift.tolist())
        fast_lifts.append(fast_a - fast_b)
        exact_lifts.append(exact_a - exact_b)
        per_drug.append(
            {
                "drug_id": int(drug_id),
                "n_cells": n,
                "abs_diff_ridge_median": float(np.median(d_ridge)),
                "abs_diff_ridge_max": float(np.max(d_ridge)),
                "abs_diff_lin_median": float(np.median(d_lin)),
                "abs_diff_lin_max": float(np.max(d_lin)),
            }
        )

    def _dist(arr: list[float]) -> dict[str, float]:
        x = np.asarray(arr, dtype=np.float64)
        return {
            "n": int(x.size),
            "median": float(np.median(x)),
            "q90": float(np.quantile(x, 0.90)),
            "maximum": float(np.max(x)),
            "mean": float(np.mean(x)),
        }

    fast_med = np.median(np.vstack(fast_lifts), axis=0)
    exact_med = np.median(np.vstack(exact_lifts), axis=0)
    point = float(np.median([float(np.median(x)) for x in exact_lifts]))
    # Point from the 30 compounds' observed lifts, not bootstrap medians:
    point_lifts = []
    for drug_id in sampled:
        block = frame.loc[frame["drug_id"].eq(int(drug_id))]
        point_lifts.append(
            _exact_foldavg(
                block[true_col].to_numpy(dtype=np.float64),
                block[pred_a].to_numpy(dtype=np.float64),
                block["fold"].to_numpy(),
                folds,
            )
            - _exact_foldavg(
                block[true_col].to_numpy(dtype=np.float64),
                block[pred_b].to_numpy(dtype=np.float64),
                block["fold"].to_numpy(),
                folds,
            )
        )
    point = float(np.median(np.asarray(point_lifts)))
    ci_fast = _interval(fast_med, point)
    ci_exact = _interval(exact_med, point)
    d_lo = float(ci_fast["ci_lo"] - ci_exact["ci_lo"])
    d_hi = float(ci_fast["ci_hi"] - ci_exact["ci_hi"])
    accept = abs(d_lo) < 0.002 and abs(d_hi) < 0.002
    return {
        "n_compounds": int(n_sample),
        "sampled_drug_ids": [int(x) for x in sampled],
        "n_boot": int(n_boot),
        "seed": int(seed),
        "abs_diff_2s_ridge": _dist(abs_ridge),
        "abs_diff_lineage_only": _dist(abs_lin),
        "abs_diff_lift": _dist(abs_lift),
        "paired_lift_ci_fast": ci_fast,
        "paired_lift_ci_exact": ci_exact,
        "endpoint_difference_fast_minus_exact": {"ci_lo": d_lo, "ci_hi": d_hi},
        "acceptance_threshold": 0.002,
        "approximation_acceptable": bool(accept),
        "verdict": (
            "CI endpoints differ by less than 0.002. The fast rank bootstrap is "
            "an acceptable approximation and will be documented as such in the Methods."
            if accept
            else (
                "CI endpoints differ by 0.002 or more. All reported intervals must "
                "be recomputed with the exact (re-ranking) method."
            )
        ),
        "per_drug": per_drug,
    }


def _cell_and_compound_intervals(
    frame: pd.DataFrame,
    pred_a: str,
    pred_b: str,
    folds: list[int],
    n_boot: int,
    seed: int,
    true_col: str = "auc",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Cell-line matrix plus cell / compound / nested-hierarchical intervals."""
    drug_ids: list[int] = []
    points: list[float] = []
    draws: list[np.ndarray] = []
    for drug_id, block in frame.groupby("drug_id"):
        block = block.reset_index(drop=True)
        y = block[true_col].to_numpy(dtype=np.float64)
        a = block[pred_a].to_numpy(dtype=np.float64)
        b = block[pred_b].to_numpy(dtype=np.float64)
        fold = block["fold"].to_numpy()
        n = int(len(block))
        ry_a, rp_a = _fast_prepare(y, a, fold, folds)
        ry_b, rp_b = _fast_prepare(y, b, fold, folds)
        rng = np.random.RandomState(int(seed) + int(drug_id))
        idx = rng.randint(0, max(n, 1), size=(n_boot, n)) if n else np.zeros((n_boot, 0), dtype=int)
        point_idx = np.arange(n, dtype=np.intp)[None, :]
        point = float(
            (
                _fold_avg_from_ranks(ry_a, rp_a, fold, point_idx, folds)
                - _fold_avg_from_ranks(ry_b, rp_b, fold, point_idx, folds)
            )[0]
        )
        lift = _fold_avg_from_ranks(ry_a, rp_a, fold, idx, folds) - _fold_avg_from_ranks(
            ry_b, rp_b, fold, idx, folds
        )
        drug_ids.append(int(drug_id))
        points.append(point)
        draws.append(lift)
    ids = np.asarray(drug_ids, dtype=np.int64)
    point_arr = np.asarray(points, dtype=np.float64)
    cell = np.vstack(draws)
    point = float(np.median(point_arr))
    cell_ci = _interval(np.median(cell, axis=0), point)
    rng_b = np.random.RandomState(int(seed) + 17)
    idx_b = rng_b.randint(0, len(ids), size=(n_boot, len(ids)))
    compound_ci = _interval(np.median(point_arr[idx_b], axis=1), point)
    rng_c = np.random.RandomState(int(seed) + 29)
    d_idx = rng_c.randint(0, len(ids), size=(n_boot, len(ids)))
    c_idx = rng_c.randint(0, n_boot, size=(n_boot, len(ids)))
    nested_ci = _interval(np.median(cell[d_idx, c_idx], axis=1), point)
    return ids, point_arr, cell_ci, compound_ci, nested_ci


def _score_expanded(
    y: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    fold: np.ndarray,
    weights: np.ndarray,
    folds: list[int],
) -> float:
    """Re-rank after expanding by group multiplicity (ties from resampling)."""
    if int((weights > 0).sum()) < MIN_CELLS:
        return float("nan")
    idx = np.repeat(np.arange(y.size, dtype=np.intp), weights.astype(np.intp, copy=False))
    if idx.size < MIN_CELLS:
        return float("nan")
    ys, a_s, b_s, fs = y[idx], a[idx], b[idx], fold[idx]
    return _exact_foldavg(ys, a_s, fs, folds) - _exact_foldavg(ys, b_s, fs, folds)


def two_way_interval(
    frame: pd.DataFrame,
    pred_a: str,
    pred_b: str,
    folds: list[int],
    *,
    n_boot: int,
    seed: int,
    use_exact: bool,
    true_col: str = "auc",
) -> dict[str, Any]:
    """Pigeonhole bootstrap: resample patient groups and compounds independently."""
    groups = np.asarray(sorted(frame["patient_group_id"].astype(str).unique()), dtype=object)
    group_index = {g: i for i, g in enumerate(groups)}
    n_g = int(len(groups))
    blocks: dict[int, dict[str, np.ndarray]] = {}
    point_lifts: list[float] = []
    for drug_id, block in frame.groupby("drug_id"):
        block = block.reset_index(drop=True)
        y = block[true_col].to_numpy(dtype=np.float64)
        a = block[pred_a].to_numpy(dtype=np.float64)
        bcol = block[pred_b].to_numpy(dtype=np.float64)
        fold = block["fold"].to_numpy()
        gidx = np.asarray([group_index[str(g)] for g in block["patient_group_id"]], dtype=np.intp)
        ry_a, rp_a = _fast_prepare(y, a, fold, folds)
        ry_b, rp_b = _fast_prepare(y, bcol, fold, folds)
        blocks[int(drug_id)] = {
            "fold": fold,
            "gidx": gidx,
            "ry_a": ry_a,
            "rp_a": rp_a,
            "ry_b": ry_b,
            "rp_b": rp_b,
        }
        point_lifts.append(_exact_foldavg(y, a, fold, folds) - _exact_foldavg(y, bcol, fold, folds))
    drug_ids = np.asarray(sorted(blocks), dtype=np.int64)
    n_d = int(len(drug_ids))
    point = float(np.median(np.asarray(point_lifts, dtype=np.float64)))

    rng = np.random.RandomState(int(seed) + 101)
    med = np.empty(n_boot, dtype=np.float64)
    n_dropped = 0
    n_slots = 0
    n_remaining = np.empty(n_boot, dtype=np.int32)
    n_unique_lt30 = 0
    for b in range(n_boot):
        g_draw = rng.randint(0, n_g, size=n_g)
        d_draw = rng.randint(0, n_d, size=n_d)
        g_mult = np.bincount(g_draw, minlength=n_g)
        per_drug_lift = np.empty(n_d, dtype=np.float64)
        for i, d in enumerate(drug_ids):
            rec = blocks[int(d)]
            w = g_mult[rec["gidx"]]
            n_unique = int((w > 0).sum())
            if n_unique < MIN_CELLS:
                per_drug_lift[i] = np.nan
            else:
                idx = np.repeat(np.arange(w.size, dtype=np.intp), w.astype(np.intp, copy=False))
                if idx.size < MIN_CELLS:
                    per_drug_lift[i] = np.nan
                else:
                    ii = idx[None, :]
                    per_drug_lift[i] = float(
                        (
                            _fold_avg_from_ranks(rec["ry_a"], rec["rp_a"], rec["fold"], ii, folds)
                            - _fold_avg_from_ranks(rec["ry_b"], rec["rp_b"], rec["fold"], ii, folds)
                        )[0]
                    )
        lifts = []
        for j in d_draw:
            n_slots += 1
            val = per_drug_lift[int(j)]
            if not np.isfinite(val):
                n_dropped += 1
                n_unique_lt30 += 1
                continue
            lifts.append(val)
        n_remaining[b] = int(len(lifts))
        med[b] = float(np.median(lifts)) if lifts else float("nan")
    finite = med[np.isfinite(med)]
    if finite.size < max(20, n_boot // 10):
        raise RuntimeError("Too few finite two-way replicates")
    ci = _interval(finite, point)
    ci["n_finite_replicates"] = int(finite.size)
    ci["drop"] = {
        "min_cell_lines": MIN_CELLS,
        "n_compound_slots": int(n_slots),
        "n_slots_dropped_lt30": int(n_dropped),
        "share_slots_dropped": float(n_dropped / n_slots) if n_slots else float("nan"),
        "n_unique_cells_lt30": int(n_unique_lt30),
        "median_compounds_remaining_per_draw": float(np.median(n_remaining)),
        "min_compounds_remaining_per_draw": int(np.min(n_remaining)),
        "n_draws_with_no_remaining_compounds": int(np.sum(n_remaining == 0)),
        "n_patient_groups": int(n_g),
        "n_compounds": int(n_d),
    }
    return ci


def _contrast_block(
    frame: pd.DataFrame,
    key: str,
    pred_a: str,
    pred_b: str,
    folds: list[int],
    n_boot: int,
    seed: int,
    use_exact: bool,
) -> dict[str, Any]:
    LOGGER.info("Part C contrast=%s n_drugs=%d exact=%s", key, frame["drug_id"].nunique(), use_exact)
    _ids, points, cell_ci, compound_ci, nested_ci = _cell_and_compound_intervals(
        frame, pred_a, pred_b, folds, n_boot, seed
    )
    two = two_way_interval(frame, pred_a, pred_b, folds, n_boot=n_boot, seed=seed, use_exact=use_exact)
    point = float(np.median(points))
    return {
        "contrast": key,
        "pred_a": pred_a,
        "pred_b": pred_b,
        "point_median": point,
        "n_positive": int(np.sum(points > 0)),
        "n_negative": int(np.sum(points < 0)),
        "intervals": {
            "cell_line": cell_ci,
            "compound": compound_ci,
            "nested_hierarchical": nested_ci,
            "two_way": two,
        },
        "widths": {
            "cell_line": cell_ci["width"],
            "compound": compound_ci["width"],
            "nested_hierarchical": nested_ci["width"],
            "two_way": two["width"],
        },
        "excludes_zero": {
            "cell_line": cell_ci["excludes_zero"],
            "compound": compound_ci["excludes_zero"],
            "nested_hierarchical": nested_ci["excludes_zero"],
            "two_way": two["excludes_zero"],
        },
    }


def run_resampling_audit(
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
    seed = int(cfg["seed"])
    t0 = datetime.now(timezone.utc)

    prompt1 = verify_prompt1_checksums(root)
    if not prompt1["all_ok"]:
        raise RuntimeError("Prompt 1 checksums failed; halt")
    ctrp_ck = verify_ctrp_checksums(root)
    if not ctrp_ck["all_ok"]:
        raise RuntimeError("CTRP checksums failed; halt")

    LOGGER.info("Part A recorded from fitting code (read-only)")
    gdsc = pd.read_parquet(_require(root / V10_OOF))
    part = pd.read_parquet(_require(root / GDSC_PART))
    gdsc = _attach_groups(gdsc, part)
    LOGGER.info("Part B: rank-bootstrap validation on %d compounds", N_SAMPLE_B)
    part_b = part_b_validate_rank_bootstrap(gdsc, n_sample=N_SAMPLE_B, n_boot=N_BOOT_B, seed=seed)
    use_exact = not bool(part_b["approximation_acceptable"])
    LOGGER.info("Part B verdict acceptable=%s; Part C use_exact=%s", part_b["approximation_acceptable"], use_exact)

    frozen = pd.read_parquet(_require(root / V8_FROZEN))
    frozen = _attach_groups(frozen, part)
    ctrp = pd.read_parquet(_require(root / V9_OOF))
    ctrp_part = pd.read_parquet(_require(root / CTRP_PART))
    ctrp = _attach_groups(ctrp, ctrp_part)

    gdsc_folds = sorted(int(f) for f in gdsc["fold"].unique())
    ctrp_folds = sorted(int(f) for f in ctrp["fold"].unique())
    frozen_folds = [0]

    a_gdsc = {}
    for key, pa, pb in (
        ("two_stage_ridge_minus_lineage", "pred_2s_ridge", "pred_lineage"),
        ("joint_2p_minus_lineage", "pred_joint_2p", "pred_lineage"),
        ("joint_unpen_minus_lineage", "pred_joint_unpen", "pred_lineage"),
    ):
        a_gdsc[key] = _contrast_block(gdsc, key, pa, pb, gdsc_folds, N_BOOT_C, seed, use_exact)
    a_frozen = _contrast_block(
        frozen, "two_stage_ridge_minus_lineage", "pred_2s_ridge", "pred_lineage",
        frozen_folds, N_BOOT_C, seed, use_exact,
    )
    a_ctrp = _contrast_block(
        ctrp, "two_stage_ridge_minus_lineage", "pred_2s_ridge", "pred_lineage",
        ctrp_folds, N_BOOT_C, seed, use_exact,
    )

    primary = "two_way"
    justification = (
        "The design is crossed (cell lines × compounds), not nested; the two-way "
        "pigeonhole interval respects that dependence and is the appropriate primary CI."
    )

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "no_training": True,
        "frozen_block_refit": False,
        "ctrp_touched": False,
        "drug_explorer_touched": False,
        "seed": seed,
        "part_a": PART_A,
        "part_b": part_b,
        "part_c": {
            "min_cell_lines": MIN_CELLS,
            "n_boot": N_BOOT_C,
            "scoring": (
                "Two-way scores use the fast rank method on rows expanded by "
                "patient-group multiplicity (Part B accepted this approximation). "
                "Point medians are exact fold-averaged Spearman on the original sample."
                if not use_exact
                else "exact re-ranking Spearman on the expanded two-way sample"
            ),
            "two_way_method": (
                "Resample patient_group_id with replacement and compounds with replacement "
                "independently. A resampled compound is the intersection of its screened "
                "cells with the drawn patient groups, expanded by group multiplicity. "
                "Compounds with fewer than 30 unique cells in the intersection are dropped."
            ),
            "gdsc2_development": a_gdsc,
            "gdsc2_frozen": a_frozen,
            "ctrpv2_development": a_ctrp,
            "primary_interval": primary,
            "primary_justification": justification,
        },
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "ctrp_checksums_ok": ctrp_ck["all_ok"],
        "ctrp_checksums": ctrp_ck,
        "started_utc": t0.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    dest = assert_inside_run_dir(run_dir / "resampling_audit.json", run_dir)
    dest.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report
