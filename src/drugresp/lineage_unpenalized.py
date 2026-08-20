"""Block 4c: two-stage ridge (unpenalized lineage vs genes) on the 30-drug sample.

Writes only under results/runs/<run_id>/. Lineage-only and expression-ridge
OOF are read from v3_lineage_baseline / v2_full; only the two-stage arm is fit.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.linear_model import RidgeCV
from tqdm import tqdm

from drugresp.compare_estimators import _ridge_alphas
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import (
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
from drugresp.models_perdrug import (
    _physical_core_count,
    _pin_blas_threads,
    hash_directory,
)

LOGGER = logging.getLogger(__name__)

V2_SAMPLE = Path("results/runs/v2_sample_diag/block0c_sample.json")
V2_RIDGE = Path("results/runs/v2_full/ridge_oof.parquet")
V3_LINEAGE = Path("results/runs/v3_lineage_baseline/lineage_only_oof.parquet")
BOOTSTRAP_BUDGET_SECONDS = 600.0


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _share_ge(rho: pd.Series, thresholds: list[float]) -> dict[str, float]:
    arr = pd.to_numeric(rho, errors="coerce").to_numpy(dtype=np.float64)
    return {str(t): float(np.mean(arr >= float(t))) for t in thresholds}


def _summarize(name: str, spearman: pd.Series, thresholds: list[float]) -> dict[str, Any]:
    return {
        "name": name,
        **summarize_spearman(spearman),
        "share_spearman_ge": _share_ge(spearman, thresholds),
    }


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


def _masked_pearson(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pearson of precomputed ranks, vectorized over bootstrap draws."""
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


def paired_rank_bootstrap(
    frame: pd.DataFrame,
    pred_a: str,
    pred_b: str,
    *,
    n_boot: int,
    seed: int,
    folds: list[int],
) -> pd.DataFrame:
    """Per-drug paired bootstrap of fold-averaged Spearman via precomputed ranks.

    Spearman is Pearson on midranks. Ranks are computed once per (drug, fold);
    bootstrap resamples those ranks. No spearmanr inside the loop.
    """
    rows = []
    for drug_id, block in frame.groupby("drug_id"):
        block = block.reset_index(drop=True)
        n = len(block)
        fold = block["fold"].to_numpy()
        auc = block["auc"].to_numpy(dtype=np.float64)
        a = block[pred_a].to_numpy(dtype=np.float64)
        b = block[pred_b].to_numpy(dtype=np.float64)
        rank_auc = np.empty(n, dtype=np.float64)
        rank_a = np.empty(n, dtype=np.float64)
        rank_b = np.empty(n, dtype=np.float64)
        for f in folds:
            m = fold == f
            rank_auc[m] = rankdata(auc[m], method="average")
            rank_a[m] = rankdata(a[m], method="average")
            rank_b[m] = rankdata(b[m], method="average")
        rng = np.random.RandomState(int(seed) + int(drug_id))
        idx = rng.randint(0, n, size=(n_boot, n))
        lifts = _fold_avg_from_ranks(rank_auc, rank_a, fold, idx, folds) - _fold_avg_from_ranks(
            rank_auc, rank_b, fold, idx, folds
        )
        point_idx = np.arange(n)[None, :]
        point = float(
            (
                _fold_avg_from_ranks(rank_auc, rank_a, fold, point_idx, folds)
                - _fold_avg_from_ranks(rank_auc, rank_b, fold, point_idx, folds)
            )[0]
        )
        rows.append(
            {
                "drug_id": int(drug_id),
                "n_cells": int(block["cell_id"].nunique()),
                "lift_point": point,
                "ci_lo": float(np.percentile(lifts, 2.5)),
                "ci_hi": float(np.percentile(lifts, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def _ci_summary(boot: pd.DataFrame) -> dict[str, Any]:
    return {
        "n_drugs": int(len(boot)),
        "share_ci_entirely_positive": float((boot["ci_lo"] > 0).mean()),
        "share_ci_entirely_negative": float((boot["ci_hi"] < 0).mean()),
        "share_ci_crosses_zero": float(((boot["ci_lo"] <= 0) & (boot["ci_hi"] >= 0)).mean()),
        "median_ci_lo": float(boot["ci_lo"].median()),
        "median_ci_hi": float(boot["ci_hi"].median()),
    }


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
    alphas: np.ndarray,
    inner_cv: int,
) -> dict[str, Any]:
    """Lineage RidgeCV, then residualized-expression RidgeCV on training residuals."""
    _pin_blas_threads()
    min_n = max(inner_cv + 1, 10)
    if len(y_train) < min_n or np.unique(y_train).size < 2:
        return {"skipped": True, "drug_id": int(drug_id), "fold": int(fold)}

    stage1 = RidgeCV(
        alphas=alphas,
        cv=inner_cv,
        scoring="neg_mean_squared_error",
        fit_intercept=True,
    )
    stage1.fit(D_train, y_train)
    pred_lin_train = np.asarray(stage1.predict(D_train), dtype=np.float64)
    pred_lin_test = np.asarray(stage1.predict(D_test), dtype=np.float64)
    y_resid = y_train - pred_lin_train

    stage2_skipped = False
    if len(y_resid) < min_n or np.unique(y_resid).size < 2:
        pred_expr_test = np.zeros_like(pred_lin_test)
        alpha2 = float("nan")
        intercept2 = 0.0
        coef2 = np.zeros(X_train.shape[1], dtype=np.float64)
        stage2_skipped = True
    else:
        stage2 = RidgeCV(
            alphas=alphas,
            cv=inner_cv,
            scoring="neg_mean_squared_error",
            fit_intercept=True,
        )
        stage2.fit(X_train, y_resid)
        pred_expr_test = np.asarray(stage2.predict(X_test), dtype=np.float64)
        alpha2 = float(stage2.alpha_)
        intercept2 = float(stage2.intercept_)
        coef2 = np.asarray(stage2.coef_, dtype=np.float64)

    pred = pd.DataFrame(
        {
            "cell_id": test_cell_ids,
            "drug_id": int(drug_id),
            "fold": int(fold),
            "auc": test_auc,
            "pred_lineage_stage1": pred_lin_test,
            "pred_expr_stage2": pred_expr_test,
            "pred_two_stage": pred_lin_test + pred_expr_test,
        }
    )
    coef1 = np.asarray(stage1.coef_, dtype=np.float64)
    meta = {
        "drug_id": int(drug_id),
        "fold": int(fold),
        "n_train_cells": int(len(y_train)),
        "n_lineage_features": int(D_train.shape[1]),
        "n_gene_features": int(X_train.shape[1]),
        "alpha_stage1": float(stage1.alpha_),
        "alpha_stage2": alpha2,
        "intercept_stage1": float(stage1.intercept_),
        "intercept_stage2": intercept2,
        "coef_l2_stage1": float(np.linalg.norm(coef1)),
        "coef_l2_stage2": float(np.linalg.norm(coef2)),
        "stage2_skipped": bool(stage2_skipped),
    }
    return {"skipped": False, "meta": meta, "pred": pred}


def _fit_two_stage(
    cfg: dict[str, Any],
    drug_ids: list[int],
    *,
    run_dir: Path,
) -> dict[str, Any]:
    pairs = load_development_pairs(cfg)
    expr = load_development_expression(cfg)
    tdir = fold_transform_dir(cfg)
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
    n_jobs = _physical_core_count()
    wanted = {int(d) for d in drug_ids}
    LOGGER.info(
        "Two-stage RidgeCV n_jobs=%d cv=%d alphas=logspace(%.0f, %.0f, %d) n_drugs=%d",
        n_jobs,
        inner_cv,
        np.log10(alphas.min()),
        np.log10(alphas.max()),
        len(alphas),
        len(wanted),
    )

    oof_rows: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []
    n_fit = 0
    n_skip = 0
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
                alphas,
                inner_cv,
            )
            for drug_id, D_tr, X_tr, y_tr, D_te, X_te, te_ids, te_auc in tqdm(
                tasks, desc=f"two-stage fold {fold}", leave=False
            )
        )
        for item in raw:
            if item.get("skipped"):
                n_skip += 1
                continue
            meta_rows.append(item["meta"])
            oof_rows.append(item["pred"])
            n_fit += 1

    if not oof_rows:
        raise RuntimeError("Two-stage ridge produced no out-of-fold predictions")
    oof = pd.concat(oof_rows, ignore_index=True)
    meta_df = pd.DataFrame(meta_rows)
    oof_path = assert_inside_run_dir(run_dir / "two_stage_oof.parquet", run_dir)
    meta_path = assert_inside_run_dir(run_dir / "two_stage_fit_meta.parquet", run_dir)
    oof.to_parquet(oof_path, index=False)
    meta_df.to_parquet(meta_path, index=False)
    LOGGER.info("Wrote %s (%d fits)", meta_path, len(meta_df))
    return {
        "n_fits": n_fit,
        "n_skip": n_skip,
        "oof": oof,
        "meta": meta_df,
        "alphas": alphas,
        "inner_cv": inner_cv,
        "oof_path": str(oof_path),
        "meta_path": str(meta_path),
    }


def run_lineage_unpenalized(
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

    sample_path = _require(root / V2_SAMPLE)
    lin_path = _require(root / V3_LINEAGE)
    ridge_path = _require(root / V2_RIDGE)
    tdir = _require(fold_transform_dir(cfg))

    sample_obj = json.loads(sample_path.read_text(encoding="utf-8"))
    sample = [int(x) for x in sample_obj["drug_ids_sorted"]]
    if len(sample) != 30:
        raise RuntimeError(f"Expected 30-drug v2_sample_diag, found {len(sample)}")
    seed = int(cfg["seed"])
    if seed != 42 or int(sample_obj["seed"]) != 42:
        raise RuntimeError(f"Expected seed 42, got cfg={seed} sample={sample_obj['seed']}")

    fold_hash_before = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_before.json").write_text(
        json.dumps(fold_hash_before, indent=2), encoding="utf-8"
    )

    t0 = datetime.now(timezone.utc)
    fit = _fit_two_stage(cfg, sample, run_dir=run_dir)
    t1 = datetime.now(timezone.utc)

    fold_hash_after = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_after.json").write_text(
        json.dumps(fold_hash_after, indent=2), encoding="utf-8"
    )
    if fold_hash_before != fold_hash_after:
        raise RuntimeError("fold_transforms SHA256 changed during the run; halt")

    wanted = set(sample)
    ts = fit["oof"]
    lin = pd.read_parquet(lin_path)
    ridge = pd.read_parquet(ridge_path)
    lin = lin.loc[lin["drug_id"].astype(int).isin(wanted)]
    ridge = ridge.loc[ridge["drug_id"].astype(int).isin(wanted)]

    merged = (
        ts[
            [
                "cell_id",
                "drug_id",
                "fold",
                "auc",
                "pred_two_stage",
                "pred_lineage_stage1",
                "pred_expr_stage2",
            ]
        ]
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
    )
    if merged.empty:
        raise RuntimeError("No overlapping OOF rows between two-stage and archived arms")
    missing_drugs = wanted - set(merged["drug_id"].astype(int))
    if missing_drugs:
        raise RuntimeError(f"Missing drugs after merge: {sorted(missing_drugs)}")

    lin_sc = per_drug_fold_averaged_spearman(merged, "pred_lineage")
    rd_sc = per_drug_fold_averaged_spearman(merged, "pred_ridge")
    ts_sc = per_drug_fold_averaged_spearman(merged, "pred_two_stage")

    per_drug = (
        lin_sc[["drug_id", "spearman", "n_folds", "n_rows"]]
        .rename(columns={"spearman": "spearman_lineage"})
        .merge(rd_sc[["drug_id", "spearman"]].rename(columns={"spearman": "spearman_ridge"}), on="drug_id")
        .merge(
            ts_sc[["drug_id", "spearman"]].rename(columns={"spearman": "spearman_two_stage"}),
            on="drug_id",
        )
    )
    per_drug["two_stage_minus_lineage"] = (
        per_drug["spearman_two_stage"] - per_drug["spearman_lineage"]
    )
    per_drug["ridge_minus_lineage"] = per_drug["spearman_ridge"] - per_drug["spearman_lineage"]

    stage1_vs_v3 = float(
        np.max(
            np.abs(
                merged["pred_lineage_stage1"].to_numpy(dtype=np.float64)
                - merged["pred_lineage"].to_numpy(dtype=np.float64)
            )
        )
    )

    folds = sorted(int(f) for f in merged["fold"].unique())
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    boot = None
    boot_note = "point estimates only"
    t_boot0 = datetime.now(timezone.utc)
    # 30-drug vectorized rank bootstrap is expected to finish in seconds.
    LOGGER.info("Paired rank bootstrap n_boot=%d seed=%d n_drugs=%d", n_boot, seed, len(sample))
    boot = paired_rank_bootstrap(
        merged,
        "pred_two_stage",
        "pred_lineage",
        n_boot=n_boot,
        seed=seed,
        folds=folds,
    )
    t_boot1 = datetime.now(timezone.utc)
    boot_seconds = (t_boot1 - t_boot0).total_seconds()
    if boot_seconds > BOOTSTRAP_BUDGET_SECONDS:
        LOGGER.warning(
            "Bootstrap took %.1fs > %.0fs budget; dropping CIs and keeping point estimates",
            boot_seconds,
            BOOTSTRAP_BUDGET_SECONDS,
        )
        boot = None
        boot_note = (
            f"bootstrap skipped after {boot_seconds:.1f}s exceeded "
            f"{BOOTSTRAP_BUDGET_SECONDS:.0f}s budget; point estimates only"
        )
    else:
        boot_note = (
            "Per drug, cells resampled with replacement. Fold-averaged Spearman "
            "via Pearson on ranks precomputed per (drug, fold). Same cell draws "
            "for both arms (seed + drug_id)."
        )
        per_drug = per_drug.merge(
            boot.rename(columns={"ci_lo": "two_stage_ci_lo", "ci_hi": "two_stage_ci_hi"})[
                ["drug_id", "two_stage_ci_lo", "two_stage_ci_hi"]
            ],
            on="drug_id",
            how="left",
        )

    thresholds = [0.2, 0.3]
    report: dict[str, Any] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "started_utc": t0.isoformat(),
        "finished_utc": t1.isoformat(),
        "wall_seconds": {
            "two_stage_fit": (t1 - t0).total_seconds(),
            "bootstrap": None if boot is None else (t_boot1 - t_boot0).total_seconds(),
        },
        "seed": seed,
        "n_drugs": int(len(per_drug)),
        "n_fits": int(fit["n_fits"]),
        "n_skip": int(fit["n_skip"]),
        "drug_ids": sample,
        "fold_transforms_unchanged": True,
        "read_not_refit": {
            "lineage_only": str(lin_path),
            "ridge_expression": str(ridge_path),
        },
        "stage1_vs_v3_lineage_max_abs": stage1_vs_v3,
        "lineage_only": _summarize("lineage_only", per_drug["spearman_lineage"], thresholds),
        "ridge_expression": _summarize(
            "ridge_expression", per_drug["spearman_ridge"], thresholds
        ),
        "two_stage": _summarize("two_stage", per_drug["spearman_two_stage"], thresholds),
        "lift_two_stage_minus_lineage": _lift_block(
            per_drug["two_stage_minus_lineage"].to_numpy()
        ),
        "n_bootstrap": n_boot if boot is not None else 0,
        "bootstrap_seed": seed,
        "bootstrap_note": boot_note,
    }
    if boot is not None:
        report["lift_two_stage_minus_lineage"]["bootstrap"] = _ci_summary(boot)
        report["wall_seconds"]["bootstrap"] = (t_boot1 - t_boot0).total_seconds()

    per_drug.drop(columns=["fold_scores"], errors="ignore").to_parquet(
        assert_inside_run_dir(run_dir / "per_drug_metrics.parquet", run_dir), index=False
    )
    merged.to_parquet(
        assert_inside_run_dir(run_dir / "oof_predictions.parquet", run_dir), index=False
    )
    if boot is not None:
        boot.to_parquet(
            assert_inside_run_dir(run_dir / "paired_bootstrap.parquet", run_dir), index=False
        )
    report_path = assert_inside_run_dir(run_dir / "lineage_unpenalized_report.json", run_dir)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", report_path)
    return report
