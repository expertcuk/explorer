"""Three-arm estimator comparison on the Block 0c 30-drug sample.

Arm A/B are read from archives. Arm C (RidgeCV) is the only fit.
Writes only under results/runs/<run_id>/.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from tqdm import tqdm

from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import summarize_spearman, within_group_spearman
from drugresp.features import (
    fold_transform_dir,
    lineage_design_for_cells,
    list_fold_ids,
    load_development_expression,
    load_fold_transform,
)
from drugresp.io_load import load_development_pairs
from drugresp.models_perdrug import (
    _determinism_check,
    _feature_names,
    _feature_type,
    _percentile,
    _physical_core_count,
    _pin_blas_threads,
    hash_directory,
)

LOGGER = logging.getLogger(__name__)

V1_SAMPLE = Path("results/runs/v1_grid_narrow/block0c_sample.json")
V1_OOF = Path("results/runs/v1_grid_narrow/block0c_oof.parquet")
V1_META = Path("results/runs/v1_grid_narrow/block0c_fit_meta.parquet")
V2_SAMPLE = Path("results/runs/v2_sample_diag/block0c_sample.json")
V2_OOF = Path("results/runs/v2_sample_diag/block0c_oof.parquet")
V2_META = Path("results/runs/v2_sample_diag/block0c_fit_meta.parquet")


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _ridge_alphas(cfg: dict[str, Any]) -> np.ndarray:
    spec = cfg.get("ridge_compare") or {}
    n = int(spec.get("n_alphas", 50))
    lo = float(spec.get("alpha_log10_min", -2))
    hi = float(spec.get("alpha_log10_max", 6))
    return np.logspace(lo, hi, n)


def _effective_df(singular_values: np.ndarray, alpha: float) -> float:
    d2 = np.square(np.asarray(singular_values, dtype=np.float64))
    return float(np.sum(d2 / (d2 + float(alpha))))


def _top_k_by_abs(abs_coef: np.ndarray, k: int | None) -> np.ndarray:
    n = int(abs_coef.size)
    if k is None or k >= n:
        return np.arange(n)
    order = np.argpartition(abs_coef, n - int(k))[-int(k) :]
    return order[np.argsort(-abs_coef[order])]


def _fit_one_ridge_fold(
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
    persist_top_k: int | None = None,
) -> dict[str, Any]:
    _pin_blas_threads()
    if len(y_train) < max(inner_cv + 1, 10) or np.unique(y_train).size < 2:
        return {"skipped": True, "drug_id": int(drug_id), "fold": int(fold)}
    model = RidgeCV(
        alphas=alphas,
        cv=inner_cv,
        scoring="neg_mean_squared_error",
        fit_intercept=True,
    )
    model.fit(X_train, y_train)
    coef = np.asarray(model.coef_, dtype=np.float64)
    if coef.shape[0] != len(feature_names):
        raise RuntimeError(
            f"ridge coef length {coef.shape[0]} != n features {len(feature_names)} "
            f"for drug {drug_id} fold {fold}"
        )
    svals = np.linalg.svd(X_train, compute_uv=False)
    alpha = float(model.alpha_)
    types = [_feature_type(n) for n in feature_names]
    is_lin = np.array([t == "lineage" for t in types])
    is_gene = ~is_lin
    abs_coef = np.abs(coef)
    nz = np.flatnonzero(coef != 0.0)
    keep = _top_k_by_abs(abs_coef, persist_top_k)
    coef_rows = [
        {
            "drug_id": int(drug_id),
            "fold": int(fold),
            "gene_id": feature_names[int(j)],
            "feature_type": types[int(j)],
            "coefficient": float(coef[int(j)]),
        }
        for j in keep
    ]
    yhat = model.predict(X_test)
    pred = pd.DataFrame(
        {
            "cell_id": test_cell_ids,
            "drug_id": int(drug_id),
            "fold": int(fold),
            "auc": test_auc,
            "pred_ridge": yhat,
        }
    )
    meta = {
        "drug_id": int(drug_id),
        "fold": int(fold),
        "n_nonzero": int(len(nz)),
        "n_persisted": int(len(keep)),
        "n_features": int(len(feature_names)),
        "alpha_": alpha,
        "alpha_min": float(np.min(alphas)),
        "alpha_max": float(np.max(alphas)),
        "intercept_": float(model.intercept_),
        "n_train_cells": int(len(y_train)),
        "effective_df": _effective_df(svals, alpha),
        "coef_l2": float(np.linalg.norm(coef)),
        "mean_abs_lineage": float(abs_coef[is_lin].mean()) if is_lin.any() else float("nan"),
        "mean_abs_gene": float(abs_coef[is_gene].mean()) if is_gene.any() else float("nan"),
        "n_lineage_features": int(is_lin.sum()),
        "n_gene_features": int(is_gene.sum()),
    }
    return {"skipped": False, "meta": meta, "coef_rows": coef_rows, "pred": pred}


def _fit_ridge_drugs(
    cfg: dict[str, Any],
    drug_ids: Sequence[int],
    *,
    run_dir: Path,
    output_prefix: str,
    feature_mode: str = "expression_plus_lineage",
    pairs: pd.DataFrame | None = None,
    tdir: Path | None = None,
) -> dict[str, Any]:
    if feature_mode not in {"expression_plus_lineage", "lineage_only"}:
        raise ValueError(f"Unknown feature_mode {feature_mode!r}")
    pairs = load_development_pairs(cfg) if pairs is None else pairs
    expr = None
    if feature_mode == "expression_plus_lineage":
        expr = load_development_expression(cfg)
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
    persist_top_k = (cfg.get("ridge_compare") or {}).get("persist_top_k")
    persist_top_k = int(persist_top_k) if persist_top_k else None
    if feature_mode == "lineage_only":
        persist_top_k = None
    n_jobs = _physical_core_count()
    wanted = {int(d) for d in drug_ids}
    LOGGER.info(
        "RidgeCV mode=%s n_jobs=%d cv=%d alphas=logspace(%.0f, %.0f, %d) persist_top_k=%s",
        feature_mode,
        n_jobs,
        inner_cv,
        np.log10(alphas.min()),
        np.log10(alphas.max()),
        len(alphas),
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
        D_train = lineage_design_for_cells(train_ids, cell_lineage, tf.lineage_levels)
        D_test = lineage_design_for_cells(test_ids, cell_lineage, tf.lineage_levels)
        if feature_mode == "lineage_only":
            feature_names = [f"lineage::{lev}" for lev in tf.lineage_levels]
            X_train = D_train
            X_test = D_test
        else:
            feature_names = _feature_names(tf)
            X_train_expr = tf.transform_cells(expr, train_ids, cell_lineage)
            X_test_expr = tf.transform_cells(expr, test_ids, cell_lineage)
            X_train = np.hstack([X_train_expr, D_train])
            X_test = np.hstack([X_test_expr, D_test])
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
                X_tr,
                y_tr,
                X_te,
                te_ids,
                te_auc,
                feature_names,
                alphas,
                inner_cv,
                persist_top_k,
            )
            for drug_id, X_tr, y_tr, X_te, te_ids, te_auc in tqdm(
                tasks, desc=f"ridge fold {fold}", leave=False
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
        raise RuntimeError("Ridge produced no out-of-fold predictions")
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
        "oof_path": str(oof_path),
        "coef_path": str(coef_path),
        "meta_path": str(meta_path),
        "oof": oof,
        "coef": coef_df,
        "meta": meta_df,
        "alphas": alphas,
        "inner_cv": inner_cv,
    }


def _drug_spearman(oof: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    rows = []
    for drug_id, block in oof.groupby("drug_id"):
        rows.append(
            {
                "drug_id": int(drug_id),
                "n_rows": int(len(block)),
                "spearman": within_group_spearman(
                    block["auc"].to_numpy(), block[pred_col].to_numpy()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("drug_id").reset_index(drop=True)


def _arm_report(
    name: str,
    spearman: pd.DataFrame,
    meta: pd.DataFrame | None,
    thresholds: Sequence[float],
) -> dict[str, Any]:
    rho = spearman["spearman"]
    dist = summarize_spearman(rho)
    finite = rho.to_numpy(dtype=np.float64)
    out: dict[str, Any] = {
        "name": name,
        "n_drugs": int(len(spearman)),
        "spearman": dist,
        "share_spearman_ge": {
            str(t): float(np.nanmean(finite >= float(t))) for t in thresholds
        },
        "n_spearman_nan": int(rho.isna().sum()),
    }
    if meta is not None and len(meta) and "n_nonzero" in meta.columns:
        nz = meta["n_nonzero"].to_numpy(dtype=np.float64)
        out["n_fits"] = int(len(meta))
        out["intercept_only_fraction"] = float((nz == 0).mean())
        out["n_intercept_only"] = int((nz == 0).sum())
    else:
        out["n_fits"] = 0
        out["intercept_only_fraction"] = float("nan")
        out["n_intercept_only"] = 0
    return out


def run_ridge_compare(
    cfg: dict[str, Any] | None = None,
    *,
    run_id: str,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    if run_dir is None:
        run_dir = create_run_dir(cfg, run_id)
    run_dir = Path(run_dir)
    results = Path(cfg["paths"]["results"])
    root = Path(cfg["_root"])

    named = [
        root / V1_SAMPLE,
        root / V1_OOF,
        root / V1_META,
        root / V2_SAMPLE,
        root / V2_OOF,
        root / V2_META,
        results / "inclusion.json",
        fold_transform_dir(cfg),
    ]
    for p in named:
        _require(p)

    v1_sample = json.loads((root / V1_SAMPLE).read_text(encoding="utf-8"))
    v2_sample = json.loads((root / V2_SAMPLE).read_text(encoding="utf-8"))
    if v1_sample["drug_ids_sorted"] != v2_sample["drug_ids_sorted"]:
        raise RuntimeError("v1 and v2 samples differ; halt")
    if v1_sample["drawn_in_rng_order"] != v2_sample["drawn_in_rng_order"]:
        raise RuntimeError("v1 and v2 draw orders differ; halt")
    sample = [int(x) for x in v1_sample["drug_ids_sorted"]]
    drawn = [int(x) for x in v1_sample["drawn_in_rng_order"]]
    repeat_drugs = [int(x) for x in drawn[:5]]
    seed = int(cfg["seed"])
    if seed != 42 or int(v1_sample["seed"]) != 42:
        raise RuntimeError(f"Expected seed 42, got cfg={seed} archive={v1_sample['seed']}")

    tdir = fold_transform_dir(cfg)
    fold_hash_before = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_before.json").write_text(
        json.dumps(fold_hash_before, indent=2), encoding="utf-8"
    )

    thresholds = [float(t) for t in cfg["evaluation"]["spearman_thresholds"] if float(t) in {0.2, 0.3}]
    if 0.2 not in thresholds:
        thresholds = [0.2, 0.3]

    oof_a = pd.read_parquet(root / V1_OOF)
    oof_b = pd.read_parquet(root / V2_OOF)
    meta_a = pd.read_parquet(root / V1_META)
    meta_b = pd.read_parquet(root / V2_META)
    oof_a = oof_a.loc[oof_a["drug_id"].astype(int).isin(sample)]
    oof_b = oof_b.loc[oof_b["drug_id"].astype(int).isin(sample)]
    meta_a = meta_a.loc[meta_a["drug_id"].astype(int).isin(sample)]
    meta_b = meta_b.loc[meta_b["drug_id"].astype(int).isin(sample)]

    t0 = datetime.now(timezone.utc)
    arm_c = _fit_ridge_drugs(cfg, sample, run_dir=run_dir, output_prefix="ridge")
    arm_c_repeat = _fit_ridge_drugs(cfg, repeat_drugs, run_dir=run_dir, output_prefix="ridge_repeat5")
    t1 = datetime.now(timezone.utc)

    fold_hash_after = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_after.json").write_text(
        json.dumps(fold_hash_after, indent=2), encoding="utf-8"
    )
    fold_unchanged = fold_hash_before == fold_hash_after
    if not fold_unchanged:
        raise RuntimeError("fold_transforms SHA256 changed during the run; halt")

    spear_a = _drug_spearman(oof_a, "pred_enet")
    spear_b = _drug_spearman(oof_b, "pred_enet")
    spear_c = _drug_spearman(arm_c["oof"], "pred_ridge")
    paired_path = assert_inside_run_dir(run_dir / "per_drug_arm_spearman.parquet", run_dir)
    per_drug = (
        spear_a.rename(columns={"spearman": "spearman_a", "n_rows": "n_rows_a"})
        .merge(spear_b.rename(columns={"spearman": "spearman_b", "n_rows": "n_rows_b"}), on="drug_id")
        .merge(spear_c.rename(columns={"spearman": "spearman_c", "n_rows": "n_rows_c"}), on="drug_id")
    )
    per_drug["spearman_c_minus_b"] = per_drug["spearman_c"] - per_drug["spearman_b"]
    per_drug.to_parquet(paired_path, index=False)

    delta = per_drug["spearman_c_minus_b"].to_numpy(dtype=np.float64)
    meta_c = arm_c["meta"]
    alphas_sel = meta_c["alpha_"].to_numpy(dtype=np.float64)
    grid = np.asarray(arm_c["alphas"], dtype=np.float64)
    a_min, a_max = float(grid.min()), float(grid.max())
    n_at_min = int(np.isclose(alphas_sel, a_min, rtol=0.0, atol=0.0).sum())
    n_at_max = int(np.isclose(alphas_sel, a_max, rtol=0.0, atol=0.0).sum())
    # also tolerate ulp
    n_at_min = int(np.isclose(alphas_sel, a_min).sum())
    n_at_max = int(np.isclose(alphas_sel, a_max).sum())
    # mode
    vals, counts = np.unique(np.round(alphas_sel, 12), return_counts=True)
    mode_alpha = float(vals[int(np.argmax(counts))])
    mode_n = int(counts.max())
    mode_at_bound = bool(
        np.isclose(mode_alpha, a_min) or np.isclose(mode_alpha, a_max)
    )

    first_pass_5 = arm_c["oof"].loc[arm_c["oof"]["drug_id"].astype(int).isin(repeat_drugs)].copy()
    first_pass_5_path = assert_inside_run_dir(run_dir / "ridge_first5_oof.parquet", run_dir)
    first_pass_5.rename(columns={"pred_ridge": "pred_enet"}).to_parquet(first_pass_5_path, index=False)
    intra = _determinism_check(
        arm_c_repeat["oof"].rename(columns={"pred_ridge": "pred_enet"}),
        first_pass_5_path,
        repeat_drugs,
        1e-10,
    )

    if not intra["passed"]:
        raise RuntimeError(
            f"Arm C 5-drug repeat failed 1e-10: max_abs={intra['max_abs_deviation']}"
        )

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "started_utc": t0.isoformat(),
        "finished_utc": t1.isoformat(),
        "wall_seconds": (t1 - t0).total_seconds(),
        "seed": seed,
        "drug_ids": sample,
        "repeat_drug_ids": repeat_drugs,
        "fold_transforms_unchanged": fold_unchanged,
        "ridge": {
            "alphas": grid.tolist(),
            "n_alphas": int(len(grid)),
            "alpha_min": a_min,
            "alpha_max": a_max,
            "inner_cv": int(arm_c["inner_cv"]),
            "scoring": "neg_mean_squared_error",
            "n_fits": int(arm_c["n_fits"]),
            "n_skip": int(arm_c["n_skip"]),
        },
        "arm_a_v1_grid_narrow": _arm_report("A_v1_grid_narrow", spear_a, meta_a, thresholds),
        "arm_b_v2_sample_diag": _arm_report("B_v2_sample_diag", spear_b, meta_b, thresholds),
        "arm_c_ridge": _arm_report("C_ridge", spear_c, meta_c, thresholds),
        "arm_c_alpha": {
            "min": float(alphas_sel.min()),
            "q10": _percentile(alphas_sel, 10),
            "median": _percentile(alphas_sel, 50),
            "q90": _percentile(alphas_sel, 90),
            "max": float(alphas_sel.max()),
            "n_at_grid_min": n_at_min,
            "n_at_grid_max": n_at_max,
            "mode_alpha": mode_alpha,
            "mode_count": mode_n,
            "mode_at_boundary": mode_at_bound,
            "boundary_note": (
                f"mode sits at the {'lower' if np.isclose(mode_alpha, a_min) else 'upper'} "
                f"grid bound ({mode_alpha:g}, {mode_n} of {len(alphas_sel)} fits)"
                if mode_at_bound
                else f"mode is interior ({mode_alpha:g}, {mode_n} of {len(alphas_sel)} fits)"
            ),
        },
        "arm_c_effective_df": {
            "min": float(meta_c["effective_df"].min()),
            "median": float(meta_c["effective_df"].median()),
            "max": float(meta_c["effective_df"].max()),
        },
        "arm_c_coef_l2": {
            "min": float(meta_c["coef_l2"].min()),
            "q10": _percentile(meta_c["coef_l2"].to_numpy(), 10),
            "median": float(meta_c["coef_l2"].median()),
            "q90": _percentile(meta_c["coef_l2"].to_numpy(), 90),
            "max": float(meta_c["coef_l2"].max()),
        },
        "arm_c_lineage_vs_gene": {
            "mean_of_per_fit_mean_abs_lineage": float(meta_c["mean_abs_lineage"].mean()),
            "mean_of_per_fit_mean_abs_gene": float(meta_c["mean_abs_gene"].mean()),
            "median_of_per_fit_mean_abs_lineage": float(meta_c["mean_abs_lineage"].median()),
            "median_of_per_fit_mean_abs_gene": float(meta_c["mean_abs_gene"].median()),
            "ratio_mean_lineage_over_gene": float(
                meta_c["mean_abs_lineage"].mean() / meta_c["mean_abs_gene"].mean()
            )
            if float(meta_c["mean_abs_gene"].mean())
            else float("nan"),
        },
        "paired_c_minus_b": {
            "n_drugs": int(np.isfinite(delta).sum()),
            "min": float(np.nanmin(delta)),
            "q10": _percentile(delta[np.isfinite(delta)], 10),
            "q25": _percentile(delta[np.isfinite(delta)], 25),
            "median": float(np.nanmedian(delta)),
            "q75": _percentile(delta[np.isfinite(delta)], 75),
            "q90": _percentile(delta[np.isfinite(delta)], 90),
            "max": float(np.nanmax(delta)),
            "n_c_gt_b": int(np.nansum(delta > 0)),
            "n_c_lt_b": int(np.nansum(delta < 0)),
            "n_tie": int(np.nansum(delta == 0)),
            "per_drug": [
                {
                    "drug_id": int(r.drug_id),
                    "spearman_b": float(r.spearman_b),
                    "spearman_c": float(r.spearman_c),
                    "c_minus_b": float(r.spearman_c_minus_b),
                }
                for r in per_drug.itertuples(index=False)
            ],
        },
        "intra_run_repeat5": intra,
        "paths": {
            "ridge_oof": arm_c["oof_path"],
            "ridge_coefficients": arm_c["coef_path"],
            "ridge_fit_meta": arm_c["meta_path"],
            "per_drug_spearman": str(paired_path),
        },
    }
    report_path = assert_inside_run_dir(run_dir / "ridge_compare_report.json", run_dir)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", report_path)
    return report
