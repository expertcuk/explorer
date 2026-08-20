"""Full-panel two-stage arms: lineage RidgeCV, then residualized-expression stage 2.

Writes only under results/runs/<run_id>/. Prior arms are read, not refit.
"""

from __future__ import annotations

import json
import logging
import os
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
from scipy.stats import rankdata
from sklearn.linear_model import RidgeCV
from tqdm import tqdm

from drugresp.compare_estimators import _effective_df, _ridge_alphas, _top_k_by_abs
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import (
    load_drug_annotations,
    per_drug_fold_averaged_spearman,
    summarize_spearman,
)
from drugresp.features import (
    fold_transform_dir,
    lineage_design_for_cells,
    list_fold_ids,
    load_development_expression,
    load_fold_transform,
)
from drugresp.io_load import load_development_pairs
from drugresp.lineage_unpenalized import _fold_avg_from_ranks, _lift_block, _share_ge
from drugresp.models_perdrug import (
    _feature_type,
    _fit_one_drug,
    _percentile,
    _physical_core_count,
    _pin_blas_threads,
    hash_directory,
)

LOGGER = logging.getLogger(__name__)

V2_ENET = Path("results/runs/v2_full/enet_oof.parquet")
V2_RIDGE = Path("results/runs/v2_full/ridge_oof.parquet")
V2_OOF = Path("results/runs/v2_full/oof_predictions.parquet")
V3_LINEAGE = Path("results/runs/v3_lineage_baseline/lineage_only_oof.parquet")
V2_SAMPLE = Path("results/runs/v2_sample_diag/block0c_sample.json")
EXPECTED_L1 = [0.01, 0.05, 0.1, 0.3, 0.5, 0.9, 0.99]


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _summarize(name: str, spearman: pd.Series, thresholds: list[float]) -> dict[str, Any]:
    return {
        "name": name,
        **summarize_spearman(spearman),
        "share_spearman_ge": _share_ge(spearman, thresholds),
    }


def assert_train_only_residuals(n_resid: int, n_train: int, n_test: int) -> None:
    """Halt if stage-1 residuals are not exactly the training-cell length."""
    if int(n_train) <= 0:
        raise RuntimeError("n_train must be positive")
    if int(n_test) > 0 and int(n_resid) == int(n_train) + int(n_test):
        raise RuntimeError("stage-1 residuals include test cells; leakage")
    if int(n_resid) != int(n_train):
        raise RuntimeError(
            f"stage-1 residuals have length {n_resid}, expected n_train={n_train}"
        )


def stage1_training_residuals(
    model: RidgeCV,
    D_train: np.ndarray,
    y_train: np.ndarray,
) -> np.ndarray:
    """Training-cell residuals only. Do not pass test design or test y."""
    if D_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            "stage-1 residuals require D_train and y_train with the same row count; "
            "test residuals must never be computed for stage 2"
        )
    resid = np.asarray(y_train, dtype=np.float64) - np.asarray(
        model.predict(D_train), dtype=np.float64
    )
    if resid.shape[0] != D_train.shape[0]:
        raise RuntimeError("stage-1 residual length != n_train")
    return resid


def _coef_rows(
    drug_id: int,
    fold: int,
    gene_names: Sequence[str],
    coef: np.ndarray,
    top_k: int,
) -> list[dict[str, Any]]:
    abs_coef = np.abs(coef)
    keep = _top_k_by_abs(abs_coef, int(top_k))
    rows = []
    for j in keep:
        if coef[int(j)] == 0.0:
            continue
        name = str(gene_names[int(j)])
        rows.append(
            {
                "drug_id": int(drug_id),
                "fold": int(fold),
                "gene_id": name,
                "feature_type": _feature_type(name),
                "coefficient": float(coef[int(j)]),
            }
        )
    return rows


def _fit_one_two_stage_fold(
    drug_id: int,
    fold: int,
    D_train: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    D_test: np.ndarray,
    X_test: np.ndarray,
    test_cell_ids: list[str],
    test_auc: np.ndarray,
    gene_names: list[str],
    alphas: np.ndarray,
    inner_cv: int,
    stage2: str,
    l1_ratio: list[float],
    n_alphas: int,
    max_iter: int,
    seed: int,
    persist_top_k: int,
) -> dict[str, Any]:
    """Stage 1 on train lineage; stage 2 on train residuals only. test_auc is recorded, not fit."""
    _pin_blas_threads()
    if stage2 not in {"ridge", "enet"}:
        raise ValueError(f"Unknown stage2 {stage2!r}")
    min_n = max(inner_cv + 1, 10)
    n_train = int(len(y_train))
    n_test = int(len(test_auc))
    if n_train < min_n or np.unique(y_train).size < 2:
        return {"skipped": True, "drug_id": int(drug_id), "fold": int(fold)}

    stage1 = RidgeCV(
        alphas=alphas,
        cv=inner_cv,
        scoring="neg_mean_squared_error",
        fit_intercept=True,
    )
    stage1.fit(D_train, y_train)
    y_resid = stage1_training_residuals(stage1, D_train, y_train)
    assert_train_only_residuals(n_resid=int(y_resid.shape[0]), n_train=n_train, n_test=n_test)
    if X_train.shape[0] != n_train:
        raise RuntimeError("stage-2 design is not the training-cell matrix")
    pred_lin_test = np.asarray(stage1.predict(D_test), dtype=np.float64)

    pred_col = "pred_2s_ridge" if stage2 == "ridge" else "pred_2s_en"
    stage2_skipped = False
    if n_train < min_n or np.unique(y_resid).size < 2:
        pred_s2 = np.zeros_like(pred_lin_test)
        coef = np.zeros(X_train.shape[1], dtype=np.float64)
        alpha2 = float("nan")
        intercept2 = 0.0
        extra: dict[str, Any] = {
            "n_nonzero": 0,
            "coef_l2": 0.0,
            "effective_df": float("nan"),
            "l1_ratio_": float("nan"),
        }
        stage2_skipped = True
    elif stage2 == "ridge":
        model2 = RidgeCV(
            alphas=alphas,
            cv=inner_cv,
            scoring="neg_mean_squared_error",
            fit_intercept=True,
        )
        model2.fit(X_train, y_resid)
        pred_s2 = np.asarray(model2.predict(X_test), dtype=np.float64)
        coef = np.asarray(model2.coef_, dtype=np.float64)
        alpha2 = float(model2.alpha_)
        intercept2 = float(model2.intercept_)
        svals = np.linalg.svd(X_train, compute_uv=False)
        extra = {
            "n_nonzero": int(np.count_nonzero(coef)),
            "coef_l2": float(np.linalg.norm(coef)),
            "effective_df": _effective_df(svals, alpha2),
            "l1_ratio_": float("nan"),
        }
    else:
        model2, _n_conv, _msgs = _fit_one_drug(
            X_train, y_resid, l1_ratio, n_alphas, inner_cv, max_iter, seed
        )
        if model2 is None:
            pred_s2 = np.zeros_like(pred_lin_test)
            coef = np.zeros(X_train.shape[1], dtype=np.float64)
            alpha2 = float("nan")
            intercept2 = 0.0
            extra = {
                "n_nonzero": 0,
                "coef_l2": 0.0,
                "effective_df": float("nan"),
                "l1_ratio_": float("nan"),
            }
            stage2_skipped = True
        else:
            pred_s2 = np.asarray(model2.predict(X_test), dtype=np.float64)
            coef = np.asarray(model2.coef_, dtype=np.float64)
            alpha2 = float(model2.alpha_)
            intercept2 = float(model2.intercept_)
            extra = {
                "n_nonzero": int(np.count_nonzero(coef)),
                "coef_l2": float(np.linalg.norm(coef)),
                "effective_df": float("nan"),
                "l1_ratio_": float(model2.l1_ratio_),
            }

    pred = pd.DataFrame(
        {
            "cell_id": test_cell_ids,
            "drug_id": int(drug_id),
            "fold": int(fold),
            "auc": test_auc,
            "pred_lineage_stage1": pred_lin_test,
            pred_col: pred_lin_test + pred_s2,
        }
    )
    meta = {
        "drug_id": int(drug_id),
        "fold": int(fold),
        "alpha_": alpha2,
        "intercept_": intercept2,
        "n_train_cells": n_train,
        "n_test_cells": n_test,
        "n_gene_features": int(X_train.shape[1]),
        "alpha_stage1": float(stage1.alpha_),
        "stage2": stage2,
        "stage2_skipped": bool(stage2_skipped),
        **extra,
    }
    return {
        "skipped": False,
        "meta": meta,
        "coef_rows": _coef_rows(drug_id, fold, gene_names, coef, persist_top_k),
        "pred": pred,
    }


def _fit_two_stage_arm(
    cfg: dict[str, Any],
    drug_ids: Sequence[int],
    *,
    run_dir: Path,
    stage2: str,
    output_prefix: str,
    pairs: pd.DataFrame | None = None,
    tdir: Path | None = None,
    x_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    pairs = load_development_pairs(cfg) if pairs is None else pairs
    expr = None if x_by_fold is not None else load_development_expression(cfg)
    tdir = fold_transform_dir(cfg) if tdir is None else Path(tdir)
    folds = list_fold_ids(tdir)
    if not folds:
        raise FileNotFoundError("No fold transforms; halt rather than regenerating")
    cell_lineage = (
        pairs[["cell_id", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .set_index("cell_id")["collapsed_lineage"]
        .astype(str)
    )
    alphas = _ridge_alphas(cfg)
    inner_cv = int(cfg["models"]["enet_inner_cv"])
    l1_ratio = [float(x) for x in cfg["models"]["enet_l1_ratio"]]
    n_alphas = int(cfg["models"]["enet_n_alphas"])
    max_iter = int(cfg["models"]["enet_max_iter"])
    seed = int(cfg["seed"])
    persist_top_k = int((cfg.get("ridge_compare") or {}).get("persist_top_k") or 200)
    n_jobs = _physical_core_count()
    wanted = {int(d) for d in drug_ids}
    LOGGER.info(
        "Two-stage arm=%s n_jobs=%d cv=%d n_drugs=%d persist_top_k=%d",
        stage2,
        n_jobs,
        inner_cv,
        len(wanted),
        persist_top_k,
    )

    oof_rows: list[pd.DataFrame] = []
    coef_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    n_fit = 0
    n_skip = 0
    for fold in folds:
        tf = load_fold_transform(tdir, fold)
        train_ids = [str(c) for c in tf.train_cell_ids]
        test_ids = [str(c) for c in tf.test_cell_ids]
        gene_names = [str(g) for g in tf.selected_gene_names]
        D_train = lineage_design_for_cells(train_ids, cell_lineage, tf.lineage_levels)
        D_test = lineage_design_for_cells(test_ids, cell_lineage, tf.lineage_levels)
        if x_by_fold is not None:
            X_train, X_test = x_by_fold[int(fold)]
        else:
            X_train = tf.transform_cells(expr, train_ids, cell_lineage)
            X_test = tf.transform_cells(expr, test_ids, cell_lineage)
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
            delayed(_fit_one_two_stage_fold)(
                drug_id,
                fold,
                D_tr,
                X_tr,
                y_tr,
                D_te,
                X_te,
                te_ids,
                te_auc,
                gene_names,
                alphas,
                inner_cv,
                stage2,
                l1_ratio,
                n_alphas,
                max_iter,
                seed,
                persist_top_k,
            )
            for drug_id, D_tr, X_tr, y_tr, D_te, X_te, te_ids, te_auc in tqdm(
                tasks, desc=f"2S-{stage2} fold {fold}", leave=False
            )
        )
        for item in raw:
            if item.get("skipped"):
                n_skip += 1
                continue
            meta_rows.append(item["meta"])
            coef_rows.extend(item["coef_rows"])
            oof_rows.append(item["pred"])
            n_fit += 1

    if not oof_rows:
        raise RuntimeError(f"Two-stage {stage2} produced no out-of-fold predictions")
    oof = pd.concat(oof_rows, ignore_index=True)
    coef_df = pd.DataFrame(coef_rows) if coef_rows else pd.DataFrame(
        columns=["drug_id", "fold", "gene_id", "feature_type", "coefficient"]
    )
    meta_df = pd.DataFrame(meta_rows)
    oof_path = assert_inside_run_dir(run_dir / f"{output_prefix}_oof.parquet", run_dir)
    coef_path = assert_inside_run_dir(run_dir / f"{output_prefix}_coefficients.parquet", run_dir)
    meta_path = assert_inside_run_dir(run_dir / f"{output_prefix}_fit_meta.parquet", run_dir)
    oof.to_parquet(oof_path, index=False)
    coef_df.to_parquet(coef_path, index=False)
    meta_df.to_parquet(meta_path, index=False)
    LOGGER.info("Wrote %s (%d fits, %d coef rows)", meta_path, len(meta_df), len(coef_df))
    return {
        "n_fits": n_fit,
        "n_skip": n_skip,
        "oof": oof,
        "coef": coef_df,
        "meta": meta_df,
        "alphas": alphas,
        "oof_path": str(oof_path),
        "coef_path": str(coef_path),
        "meta_path": str(meta_path),
    }


def _alpha_block(meta: pd.DataFrame, grid: np.ndarray) -> dict[str, Any]:
    alphas_sel = pd.to_numeric(meta["alpha_"], errors="coerce").to_numpy(dtype=np.float64)
    finite = alphas_sel[np.isfinite(alphas_sel)]
    a_min, a_max = float(grid.min()), float(grid.max())
    n_at_min = int(np.isclose(finite, a_min).sum()) if finite.size else 0
    n_at_max = int(np.isclose(finite, a_max).sum()) if finite.size else 0
    if finite.size:
        vals, counts = np.unique(np.round(finite, 12), return_counts=True)
        mode_alpha = float(vals[int(np.argmax(counts))])
        mode_n = int(counts.max())
    else:
        mode_alpha = float("nan")
        mode_n = 0
    mode_at_bound = bool(
        np.isfinite(mode_alpha)
        and (np.isclose(mode_alpha, a_min) or np.isclose(mode_alpha, a_max))
    )
    return {
        "min": float(np.min(finite)) if finite.size else float("nan"),
        "q10": _percentile(finite, 10),
        "median": _percentile(finite, 50),
        "q90": _percentile(finite, 90),
        "max": float(np.max(finite)) if finite.size else float("nan"),
        "n_at_grid_min": n_at_min,
        "n_at_grid_max": n_at_max,
        "mode_alpha": mode_alpha,
        "mode_count": mode_n,
        "mode_at_boundary": mode_at_bound,
        "grid_min": a_min,
        "grid_max": a_max,
        "n_finite": int(finite.size),
        "boundary_note": (
            f"mode sits at the {'lower' if np.isclose(mode_alpha, a_min) else 'upper'} "
            f"grid bound ({mode_alpha:g}, {mode_n} of {finite.size} fits)"
            if mode_at_bound
            else f"mode is interior ({mode_alpha:g}, {mode_n} of {finite.size} fits)"
        ),
    }


def _ci_summary(lo: pd.Series, hi: pd.Series) -> dict[str, Any]:
    return {
        "n_drugs": int(len(lo)),
        "share_ci_entirely_positive": float((lo > 0).mean()),
        "share_ci_entirely_negative": float((hi < 0).mean()),
        "share_ci_crosses_zero": float(((lo <= 0) & (hi >= 0)).mean()),
        "median_ci_lo": float(lo.median()),
        "median_ci_hi": float(hi.median()),
    }


def shared_rank_bootstrap(
    frame: pd.DataFrame,
    pred_cols: dict[str, str],
    pairs: list[tuple[str, str, str]],
    *,
    n_boot: int,
    seed: int,
    folds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shared cell resample across arms. Spearman = Pearson on precomputed ranks."""
    drug_ids = sorted(int(d) for d in frame["drug_id"].unique())
    per_rows = []
    med_reps = {lift_name: np.empty(n_boot, dtype=np.float64) for _, _, lift_name in pairs}
    # collect per-drug lift draws then take median across drugs
    draws: dict[str, list[np.ndarray]] = {lift_name: [] for _, _, lift_name in pairs}

    for drug_id, block in frame.groupby("drug_id"):
        block = block.reset_index(drop=True)
        n = len(block)
        fold = block["fold"].to_numpy()
        auc = block["auc"].to_numpy(dtype=np.float64)
        ranks: dict[str, np.ndarray] = {}
        rank_auc = np.empty(n, dtype=np.float64)
        for f in folds:
            m = fold == f
            rank_auc[m] = rankdata(auc[m], method="average")
        ranks["auc"] = rank_auc
        for name, col in pred_cols.items():
            arr = block[col].to_numpy(dtype=np.float64)
            rk = np.empty(n, dtype=np.float64)
            for f in folds:
                m = fold == f
                rk[m] = rankdata(arr[m], method="average")
            ranks[name] = rk
        rng = np.random.RandomState(int(seed) + int(drug_id))
        idx = rng.randint(0, n, size=(n_boot, n))
        scores = {
            name: _fold_avg_from_ranks(ranks["auc"], ranks[name], fold, idx, folds)
            for name in pred_cols
        }
        row: dict[str, Any] = {
            "drug_id": int(drug_id),
            "n_cells": int(block["cell_id"].nunique()),
        }
        for a, b, lift_name in pairs:
            lifts = scores[a] - scores[b]
            draws[lift_name].append(lifts)
            row[lift_name] = float(np.median(lifts))  # unused; point comes from true metric
            row[f"{lift_name}_ci_lo"] = float(np.percentile(lifts, 2.5))
            row[f"{lift_name}_ci_hi"] = float(np.percentile(lifts, 97.5))
        per_rows.append(row)

    per_drug = pd.DataFrame(per_rows).sort_values("drug_id").reset_index(drop=True)
    for lift_name, blocks in draws.items():
        stacked = np.vstack(blocks)  # (n_drugs, n_boot)
        med_reps[lift_name] = np.median(stacked, axis=0)
    replicates = pd.DataFrame({"boot_id": np.arange(n_boot, dtype=np.int32), **med_reps})
    return per_drug, replicates


def _max_abs_stage1(stage1: pd.Series, archived: pd.Series) -> float:
    return float(
        np.max(
            np.abs(
                stage1.to_numpy(dtype=np.float64) - archived.to_numpy(dtype=np.float64)
            )
        )
    )


def _oof_agreement(
    new: pd.DataFrame,
    old: pd.DataFrame,
    pred_col: str,
    drug_ids: Sequence[int],
    atol: float,
) -> dict[str, Any]:
    keys = ["cell_id", "drug_id", "fold"]
    wanted = {int(d) for d in drug_ids}
    a = new.loc[new["drug_id"].astype(int).isin(wanted), keys + [pred_col]].copy()
    b = old.loc[old["drug_id"].astype(int).isin(wanted), keys + [pred_col]].copy()
    a["cell_id"] = a["cell_id"].astype(str)
    b["cell_id"] = b["cell_id"].astype(str)
    a["drug_id"] = a["drug_id"].astype(int)
    b["drug_id"] = b["drug_id"].astype(int)
    a["fold"] = a["fold"].astype(int)
    b["fold"] = b["fold"].astype(int)
    merged = a.merge(b, on=keys, how="outer", suffixes=("_new", "_old"), indicator=True)
    both = merged.loc[merged["_merge"].eq("both")]
    dev = (both[f"{pred_col}_new"] - both[f"{pred_col}_old"]).abs()
    max_abs = float(dev.max()) if len(dev) else float("nan")
    passed = (
        (merged["_merge"] == "both").all()
        and len(both) > 0
        and bool((dev <= atol).all())
    )
    return {
        "pred_col": pred_col,
        "n_rows": int(len(both)),
        "max_abs_deviation": max_abs,
        "atol": float(atol),
        "passed": bool(passed),
    }


def run_two_stage_full(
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
    results = Path(cfg["paths"]["results"])

    inclusion_path = _require(results / "inclusion.json")
    lin_path = _require(root / V3_LINEAGE)
    ridge_path = _require(root / V2_RIDGE)
    enet_path = _require(root / V2_ENET)
    b3_path = _require(root / V2_OOF)
    tdir = _require(fold_transform_dir(cfg))
    _require(root / "data" / "interim" / "response_long_annotated.parquet")

    inclusion = json.loads(inclusion_path.read_text(encoding="utf-8"))
    included = [int(x) for x in inclusion["included_drug_ids"]]
    if len(included) != 266:
        raise RuntimeError(f"Expected 266 included drugs, found {len(included)}")

    l1 = [float(x) for x in cfg["models"]["enet_l1_ratio"]]
    if l1 != EXPECTED_L1:
        raise RuntimeError(f"EN l1_ratio changed unexpectedly: {l1}")
    seed = int(cfg["seed"])
    if seed != 42:
        raise RuntimeError(f"Expected seed 42, got {seed}")

    sample_path = root / V2_SAMPLE
    if sample_path.is_file():
        sample_obj = json.loads(sample_path.read_text(encoding="utf-8"))
        repeat_drugs = [int(x) for x in sample_obj["repeat_drug_ids"]]
    else:
        repeat_drugs = included[:5]
    if any(d not in set(included) for d in repeat_drugs):
        raise RuntimeError(f"Repeat drugs not in inclusion: {repeat_drugs}")

    fold_hash_before = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_before.json").write_text(
        json.dumps(fold_hash_before, indent=2), encoding="utf-8"
    )

    t_ridge0 = datetime.now(timezone.utc)
    ridge_arm = _fit_two_stage_arm(
        cfg, included, run_dir=run_dir, stage2="ridge", output_prefix="two_stage_ridge"
    )
    t_ridge1 = datetime.now(timezone.utc)
    t_en0 = datetime.now(timezone.utc)
    en_arm = _fit_two_stage_arm(
        cfg, included, run_dir=run_dir, stage2="enet", output_prefix="two_stage_en"
    )
    t_en1 = datetime.now(timezone.utc)

    t_rep0 = datetime.now(timezone.utc)
    ridge_rep = _fit_two_stage_arm(
        cfg, repeat_drugs, run_dir=run_dir, stage2="ridge", output_prefix="repeat5_ridge"
    )
    en_rep = _fit_two_stage_arm(
        cfg, repeat_drugs, run_dir=run_dir, stage2="enet", output_prefix="repeat5_en"
    )
    t_rep1 = datetime.now(timezone.utc)

    fold_hash_after = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_after.json").write_text(
        json.dumps(fold_hash_after, indent=2), encoding="utf-8"
    )
    if fold_hash_before != fold_hash_after:
        raise RuntimeError("fold_transforms SHA256 changed during the run; halt")

    lin = pd.read_parquet(lin_path)
    ridge = pd.read_parquet(ridge_path)
    enet = pd.read_parquet(enet_path)
    v2 = pd.read_parquet(b3_path)
    wanted = set(included)
    lin = lin.loc[lin["drug_id"].astype(int).isin(wanted)]
    ridge = ridge.loc[ridge["drug_id"].astype(int).isin(wanted)]
    enet = enet.loc[enet["drug_id"].astype(int).isin(wanted)]
    v2 = v2.loc[v2["drug_id"].astype(int).isin(wanted)]

    ts_r = ridge_arm["oof"]
    ts_e = en_arm["oof"]
    merged = (
        ts_r[["cell_id", "drug_id", "fold", "auc", "pred_2s_ridge", "pred_lineage_stage1"]]
        .merge(
            ts_e[["cell_id", "drug_id", "fold", "pred_2s_en", "pred_lineage_stage1"]].rename(
                columns={"pred_lineage_stage1": "pred_lineage_stage1_en"}
            ),
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            lin[["cell_id", "drug_id", "fold", "pred_lineage"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            ridge[["cell_id", "drug_id", "fold", "pred_ridge"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            enet[["cell_id", "drug_id", "fold", "pred_enet"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            v2[["cell_id", "drug_id", "fold", "pred_b3"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
    )
    if merged.empty:
        raise RuntimeError("No overlapping OOF rows across arms")
    missing = wanted - set(merged["drug_id"].astype(int))
    if missing:
        raise RuntimeError(f"Missing drugs after merge: {sorted(missing)[:20]}")

    stage1_vs_v3_ridge = _max_abs_stage1(merged["pred_lineage_stage1"], merged["pred_lineage"])
    stage1_vs_v3_en = _max_abs_stage1(merged["pred_lineage_stage1_en"], merged["pred_lineage"])
    if stage1_vs_v3_ridge != 0.0 or stage1_vs_v3_en != 0.0:
        raise RuntimeError(
            "stage-1 test predictions do not match v3_lineage_baseline exactly: "
            f"ridge_arm max_abs={stage1_vs_v3_ridge} en_arm max_abs={stage1_vs_v3_en}"
        )

    det_ridge = _oof_agreement(
        ridge_rep["oof"], ridge_arm["oof"], "pred_2s_ridge", repeat_drugs, 1e-10
    )
    det_en = _oof_agreement(
        en_rep["oof"], en_arm["oof"], "pred_2s_en", repeat_drugs, 1e-10
    )
    if not det_ridge["passed"] or not det_en["passed"]:
        raise RuntimeError(
            f"5-drug repeat failed 1e-10: ridge={det_ridge} en={det_en}"
        )

    scores = {
        "b3": per_drug_fold_averaged_spearman(merged, "pred_b3"),
        "lineage_only": per_drug_fold_averaged_spearman(merged, "pred_lineage"),
        "elastic_net": per_drug_fold_averaged_spearman(merged, "pred_enet"),
        "ridge_expression": per_drug_fold_averaged_spearman(merged, "pred_ridge"),
        "two_stage_en": per_drug_fold_averaged_spearman(merged, "pred_2s_en"),
        "two_stage_ridge": per_drug_fold_averaged_spearman(merged, "pred_2s_ridge"),
    }
    per_drug = scores["lineage_only"][["drug_id", "n_folds", "n_rows"]].copy()
    for name, sc in scores.items():
        per_drug = per_drug.merge(
            sc[["drug_id", "spearman"]].rename(columns={"spearman": f"spearman_{name}"}),
            on="drug_id",
        )
    per_drug["two_stage_ridge_minus_lineage"] = (
        per_drug["spearman_two_stage_ridge"] - per_drug["spearman_lineage_only"]
    )
    per_drug["two_stage_en_minus_lineage"] = (
        per_drug["spearman_two_stage_en"] - per_drug["spearman_lineage_only"]
    )
    per_drug["two_stage_ridge_minus_two_stage_en"] = (
        per_drug["spearman_two_stage_ridge"] - per_drug["spearman_two_stage_en"]
    )

    anno = load_drug_annotations(cfg)
    if not anno.empty:
        per_drug = per_drug.merge(
            anno[["drug_id", "drug_name", "target_pathway"]], on="drug_id", how="left"
        )

    folds = sorted(int(f) for f in merged["fold"].unique())
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    LOGGER.info("Shared rank bootstrap n_boot=%d seed=%d n_drugs=%d", n_boot, seed, len(included))
    t_boot0 = datetime.now(timezone.utc)
    boot, replicates = shared_rank_bootstrap(
        merged,
        {
            "lineage": "pred_lineage",
            "2s_ridge": "pred_2s_ridge",
            "2s_en": "pred_2s_en",
        },
        [
            ("2s_ridge", "lineage", "two_stage_ridge_minus_lineage"),
            ("2s_en", "lineage", "two_stage_en_minus_lineage"),
            ("2s_ridge", "2s_en", "two_stage_ridge_minus_two_stage_en"),
        ],
        n_boot=n_boot,
        seed=seed,
        folds=folds,
    )
    t_boot1 = datetime.now(timezone.utc)

    per_drug = per_drug.merge(
        boot[
            [
                "drug_id",
                "two_stage_ridge_minus_lineage_ci_lo",
                "two_stage_ridge_minus_lineage_ci_hi",
                "two_stage_en_minus_lineage_ci_lo",
                "two_stage_en_minus_lineage_ci_hi",
                "two_stage_ridge_minus_two_stage_en_ci_lo",
                "two_stage_ridge_minus_two_stage_en_ci_hi",
            ]
        ],
        on="drug_id",
        how="left",
    )

    lift_specs = [
        ("lift_two_stage_ridge_minus_lineage", "two_stage_ridge_minus_lineage"),
        ("lift_two_stage_en_minus_lineage", "two_stage_en_minus_lineage"),
        ("lift_two_stage_ridge_minus_two_stage_en", "two_stage_ridge_minus_two_stage_en"),
    ]
    lift_blocks: dict[str, Any] = {}
    for key, col in lift_specs:
        block = _lift_block(per_drug[col].to_numpy())
        block["bootstrap"] = _ci_summary(per_drug[f"{col}_ci_lo"], per_drug[f"{col}_ci_hi"])
        reps = replicates[col].to_numpy(dtype=np.float64)
        block["bootstrap"]["median_lift_replicates_q025"] = float(np.percentile(reps, 2.5))
        block["bootstrap"]["median_lift_replicates_q975"] = float(np.percentile(reps, 97.5))
        block["bootstrap"]["median_of_median_replicates"] = float(np.median(reps))
        lift_blocks[key] = block

    pathway_rows = []
    if "target_pathway" in per_drug.columns:
        for pathway, blk in per_drug.groupby("target_pathway", dropna=False):
            if len(blk) < 10:
                continue
            pathway_rows.append(
                {
                    "target_pathway": str(pathway),
                    "n_drugs": int(len(blk)),
                    "median_lineage": float(blk["spearman_lineage_only"].median()),
                    "median_two_stage_ridge": float(blk["spearman_two_stage_ridge"].median()),
                    "median_two_stage_en": float(blk["spearman_two_stage_en"].median()),
                    "median_two_stage_ridge_minus_lineage": float(
                        blk["two_stage_ridge_minus_lineage"].median()
                    ),
                    "median_two_stage_en_minus_lineage": float(
                        blk["two_stage_en_minus_lineage"].median()
                    ),
                    "median_two_stage_ridge_minus_two_stage_en": float(
                        blk["two_stage_ridge_minus_two_stage_en"].median()
                    ),
                    "n_ridge_gt_lineage": int((blk["two_stage_ridge_minus_lineage"] > 0).sum()),
                    "n_en_gt_lineage": int((blk["two_stage_en_minus_lineage"] > 0).sum()),
                    "n_ridge_gt_en": int((blk["two_stage_ridge_minus_two_stage_en"] > 0).sum()),
                }
            )
    pathway_df = pd.DataFrame(pathway_rows)
    if not pathway_df.empty:
        pathway_df = pathway_df.sort_values(["n_drugs", "target_pathway"], ascending=[False, True])

    en_meta = en_arm["meta"]
    n_intercept = int((en_meta["n_nonzero"] == 0).sum())
    thresholds = [0.2, 0.3]
    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "seed": seed,
        "n_drugs": int(len(per_drug)),
        "n_fits_ridge": int(ridge_arm["n_fits"]),
        "n_fits_en": int(en_arm["n_fits"]),
        "n_skip_ridge": int(ridge_arm["n_skip"]),
        "n_skip_en": int(en_arm["n_skip"]),
        "fold_transforms_unchanged": True,
        "stage1_vs_v3_lineage_max_abs": {
            "two_stage_ridge": stage1_vs_v3_ridge,
            "two_stage_en": stage1_vs_v3_en,
        },
        "read_not_refit": {
            "lineage_only": str(lin_path),
            "ridge_expression": str(ridge_path),
            "elastic_net": str(enet_path),
            "b3": str(b3_path),
        },
        "wall_seconds": {
            "two_stage_ridge": (t_ridge1 - t_ridge0).total_seconds(),
            "two_stage_en": (t_en1 - t_en0).total_seconds(),
            "determinism_repeat5": (t_rep1 - t_rep0).total_seconds(),
            "bootstrap": (t_boot1 - t_boot0).total_seconds(),
        },
        "b3": _summarize("b3", per_drug["spearman_b3"], thresholds),
        "lineage_only": _summarize("lineage_only", per_drug["spearman_lineage_only"], thresholds),
        "elastic_net": _summarize("elastic_net", per_drug["spearman_elastic_net"], thresholds),
        "ridge_expression": _summarize(
            "ridge_expression", per_drug["spearman_ridge_expression"], thresholds
        ),
        "two_stage_en": _summarize("two_stage_en", per_drug["spearman_two_stage_en"], thresholds),
        "two_stage_ridge": _summarize(
            "two_stage_ridge", per_drug["spearman_two_stage_ridge"], thresholds
        ),
        **lift_blocks,
        "two_stage_en_stage2_intercept_only": {
            "n_fits": int(len(en_meta)),
            "n_intercept_only": n_intercept,
            "intercept_only_fraction": float(n_intercept / len(en_meta)) if len(en_meta) else float("nan"),
        },
        "two_stage_ridge_stage2_alpha": _alpha_block(ridge_arm["meta"], ridge_arm["alphas"]),
        "by_target_pathway_n_ge_10": pathway_df.to_dict(orient="records") if not pathway_df.empty else [],
        "n_bootstrap": n_boot,
        "bootstrap_seed": seed,
        "bootstrap_note": (
            "Per drug, cells resampled with replacement. All three lifts use the "
            "same cell draws (seed + drug_id). Spearman is Pearson on ranks "
            "precomputed per (drug, fold). median_lift_replicates.parquet holds "
            "the 1000 panel-level median lifts."
        ),
        "intra_run_repeat5": {
            "drug_ids": repeat_drugs,
            "two_stage_ridge": det_ridge,
            "two_stage_en": det_en,
        },
    }

    per_drug.drop(columns=["fold_scores"], errors="ignore").to_parquet(
        assert_inside_run_dir(run_dir / "per_drug_metrics.parquet", run_dir), index=False
    )
    boot.to_parquet(
        assert_inside_run_dir(run_dir / "paired_bootstrap.parquet", run_dir), index=False
    )
    replicates.to_parquet(
        assert_inside_run_dir(run_dir / "median_lift_replicates.parquet", run_dir), index=False
    )
    merged.drop(columns=["pred_lineage_stage1_en"], errors="ignore").to_parquet(
        assert_inside_run_dir(run_dir / "oof_predictions.parquet", run_dir), index=False
    )
    if not pathway_df.empty:
        pathway_df.to_parquet(
            assert_inside_run_dir(run_dir / "pathway_stratified.parquet", run_dir), index=False
        )
    report_path = assert_inside_run_dir(run_dir / "two_stage_full_report.json", run_dir)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", report_path)
    return report
