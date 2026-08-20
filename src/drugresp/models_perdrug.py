"""Per-drug elastic-net specialists. Features and inner CV stay inside the training fold.

Coefficients are persisted per (drug, fold) and keyed by gene identifier.
They are never averaged positionally across folds: gene selection is refit
per fold, so coef_[i] is a different gene in each fold.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

# Must be set before numpy/sklearn pull in BLAS.
# loky workers re-import this module, so the pin also takes effect there —
# not only in the parent that imported pipeline.py first.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV
from tqdm import tqdm

from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import (
    bootstrap_spearman_ci,
    load_drug_annotations,
    resolve_inclusion,
    summarize_spearman,
    within_group_spearman,
)
from drugresp.features import (
    FoldTransform,
    fold_transform_dir,
    lineage_design_for_cells,
    list_fold_ids,
    load_development_expression,
    load_fold_transform,
)
from drugresp.io_load import load_development_pairs

LOGGER = logging.getLogger(__name__)


def _physical_core_count() -> int:
    n = cpu_count(only_physical_cores=True)
    return max(1, int(n or 1))


def _feature_type(name: str) -> str:
    return "lineage" if str(name).startswith("lineage::") else "gene"


def _pin_blas_threads() -> None:
    """Force single-thread BLAS in this process (parent or loky worker)."""
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass


def _feature_names(tf: FoldTransform) -> list[str]:
    return [str(g) for g in tf.selected_gene_names] + [
        f"lineage::{lev}" for lev in tf.lineage_levels
    ]


def _alpha_max(model: ElasticNetCV) -> float:
    """Largest alpha on the path for the selected l1_ratio."""
    alphas = np.asarray(model.alphas_, dtype=np.float64)
    if alphas.ndim == 2:
        grid = np.atleast_1d(model.l1_ratio).astype(np.float64)
        idx = int(np.argmin(np.abs(grid - float(model.l1_ratio_))))
        return float(np.max(alphas[idx]))
    return float(np.max(alphas))


def _fit_one_drug(
    X: np.ndarray,
    y: np.ndarray,
    l1_ratio: list[float],
    n_alphas: int,
    inner_cv: int,
    max_iter: int,
    seed: int,
) -> tuple[ElasticNetCV | None, int, list[str]]:
    if len(y) < max(inner_cv + 1, 10) or np.unique(y).size < 2:
        return None, 0, []
    # n_jobs=1: outer loop parallelizes over drugs. Do not change tol / grid / selection.
    model = ElasticNetCV(
        l1_ratio=l1_ratio,
        alphas=n_alphas,
        cv=inner_cv,
        max_iter=max_iter,
        tol=1e-3,
        random_state=seed,
        n_jobs=1,
        copy_X=False,
        selection="cyclic",
    )
    # simplefilter('always'): Python otherwise deduplicates ConvergenceWarning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    messages = [
        str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
    ]
    return model, len(messages), messages


def _fit_one_drug_fold(
    drug_id: int,
    fold: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    test_cell_ids: list[str],
    test_auc: np.ndarray,
    feature_names: list[str],
    l1_ratio: list[float],
    n_alphas: int,
    inner_cv: int,
    max_iter: int,
    seed: int,
) -> dict[str, Any]:
    """Worker: one (drug, fold) fit. Coefficients keyed by feature_names, not position."""
    _pin_blas_threads()
    model, n_conv, conv_msgs = _fit_one_drug(
        X_train, y_train, l1_ratio, n_alphas, inner_cv, max_iter, seed
    )
    if model is None:
        return {"skipped": True, "drug_id": int(drug_id), "fold": int(fold)}
    coef = np.asarray(model.coef_, dtype=np.float64)
    if coef.shape[0] != len(feature_names):
        raise RuntimeError(
            f"coef length {coef.shape[0]} != n features {len(feature_names)} "
            f"for drug {drug_id} fold {fold}"
        )
    nz = np.flatnonzero(coef != 0.0)
    coef_rows = [
        {
            "drug_id": int(drug_id),
            "fold": int(fold),
            "gene_id": feature_names[int(j)],
            "feature_type": _feature_type(feature_names[int(j)]),
            "coefficient": float(coef[int(j)]),
        }
        for j in nz
    ]
    yhat = model.predict(X_test)
    pred = pd.DataFrame(
        {
            "cell_id": test_cell_ids,
            "drug_id": int(drug_id),
            "fold": int(fold),
            "auc": test_auc,
            "pred_enet": yhat,
        }
    )
    meta = {
        "drug_id": int(drug_id),
        "fold": int(fold),
        "n_nonzero": int(len(nz)),
        "alpha_": float(model.alpha_),
        "alpha_max": _alpha_max(model),
        "l1_ratio_": float(model.l1_ratio_),
        "intercept_": float(model.intercept_),
        "n_train_cells": int(len(y_train)),
        "n_convergence_warnings": int(n_conv),
    }
    return {
        "skipped": False,
        "meta": meta,
        "coef_rows": coef_rows,
        "pred": pred,
        "convergence_messages": conv_msgs,
    }


def coefficient_stability(
    coef_df: pd.DataFrame,
    n_folds_by_drug: Mapping[int, int] | pd.Series | None = None,
) -> pd.DataFrame:
    """Per (drug, feature): selection frequency and both coefficient means.

    Never averages by position. A feature absent from a fold's selected set is
    simply not in that fold's rows (selection_frequency counts folds present).

    mean_coefficient_when_selected — mean over folds where the feature was
    non-zero. Misleading alone: selected in 1/5 at 0.4 reports 0.4, same as
    selected in 5/5 at 0.4.

    mean_coefficient_all_folds — sum(coef) / n_folds_fit, unselected folds as
    zero. The shrunk, honest effect size. The pair is the informative object.

    n_folds_by_drug must come from the fit-meta table (every completed fold,
    including intercept-only). If omitted, falls back to folds present in
    coef_df and will understate the denominator when some folds are empty.
    """
    empty_cols = [
        "drug_id",
        "gene_id",
        "feature_type",
        "selection_frequency",
        "n_folds",
        "mean_coefficient_when_selected",
        "mean_coefficient_all_folds",
    ]
    if coef_df.empty:
        return pd.DataFrame(columns=empty_cols)

    if n_folds_by_drug is None:
        LOGGER.warning(
            "coefficient_stability: n_folds_by_drug omitted; "
            "mean_coefficient_all_folds uses folds present in the coefficient table"
        )
        n_folds_map = {
            int(k): int(v)
            for k, v in coef_df.groupby("drug_id")["fold"].nunique().items()
        }
    elif isinstance(n_folds_by_drug, pd.Series):
        n_folds_map = {int(k): int(v) for k, v in n_folds_by_drug.items()}
    else:
        n_folds_map = {int(k): int(v) for k, v in dict(n_folds_by_drug).items()}

    keys = ["drug_id", "gene_id"]
    if "feature_type" in coef_df.columns:
        keys.append("feature_type")
    stab = (
        coef_df.groupby(keys, as_index=False)
        .agg(
            selection_frequency=("fold", "nunique"),
            mean_coefficient_when_selected=("coefficient", "mean"),
            coefficient_sum=("coefficient", "sum"),
        )
    )
    if "feature_type" not in stab.columns:
        stab["feature_type"] = stab["gene_id"].map(_feature_type)
    stab["n_folds"] = stab["drug_id"].map(lambda d: n_folds_map.get(int(d), np.nan))
    n_folds = pd.to_numeric(stab["n_folds"], errors="coerce")
    stab["mean_coefficient_all_folds"] = stab["coefficient_sum"] / n_folds
    stab = stab.drop(columns=["coefficient_sum"])
    return (
        stab.sort_values(
            ["drug_id", "selection_frequency", "mean_coefficient_when_selected"],
            ascending=[True, False, False],
        )
        .reset_index(drop=True)
    )


def _stability_json(stab: pd.DataFrame, drug_id: int, top_n: int = 30) -> str:
    block = stab.loc[stab["drug_id"].eq(drug_id)].head(top_n)
    payload = [
        {
            "gene_id": str(r.gene_id),
            "feature_type": str(r.feature_type),
            "selection_frequency": int(r.selection_frequency),
            "mean_coefficient_when_selected": float(r.mean_coefficient_when_selected),
            "mean_coefficient_all_folds": float(r.mean_coefficient_all_folds),
        }
        for r in block.itertuples(index=False)
    ]
    return json.dumps(payload)


def run_perdrug_enet(
    cfg: dict[str, Any] | None = None,
    *,
    drug_ids: Sequence[int] | None = None,
    persist_main: bool = False,
    output_prefix: str = "enet",
    run_dir: Path | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    if persist_main:
        raise RuntimeError(
            "persist_main writes to results/ root and data/processed/; forbidden. "
            "Pass run_dir and persist_main=False."
        )
    if run_dir is None:
        raise RuntimeError(
            "run_dir is required; every run writes only under results/runs/<run_id>/"
        )
    run_dir = Path(run_dir)
    pairs = load_development_pairs(cfg)
    included, inclusion = resolve_inclusion(pairs, cfg)
    cfg = load_config(reload=True)
    if not included:
        raise RuntimeError("No drugs passed inclusion criteria")
    if drug_ids is not None:
        wanted = {int(d) for d in drug_ids}
        missing = sorted(wanted - {int(d) for d in included})
        if missing:
            raise ValueError(f"Requested drug_ids are not in the included set: {missing[:10]}")
        included = {int(d) for d in included if int(d) in wanted}
        if not included:
            raise RuntimeError("No requested drugs passed inclusion criteria")

    expr = load_development_expression(cfg)
    tdir = fold_transform_dir(cfg)
    folds = list_fold_ids(tdir)
    if not folds:
        raise FileNotFoundError("No fold transforms; run the features step first")

    cell_lineage = (
        pairs[["cell_id", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .set_index("cell_id")["collapsed_lineage"]
        .astype(str)
    )

    l1_ratio = [float(x) for x in cfg["models"]["enet_l1_ratio"]]
    n_alphas = int(cfg["models"]["enet_n_alphas"])
    inner_cv = int(cfg["models"]["enet_inner_cv"])
    max_iter = int(cfg["models"]["enet_max_iter"])
    n_jobs = _physical_core_count()
    seed = int(cfg["seed"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    LOGGER.info(
        "Elastic net drug-loop n_jobs=%d (physical cores); BLAS threads=1; l1_ratio=%s",
        n_jobs,
        l1_ratio,
    )

    oof_rows: list[pd.DataFrame] = []
    coef_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    warning_lines: list[str] = []
    n_fit = 0
    n_skip = 0

    for fold in folds:
        tf = load_fold_transform(tdir, fold)
        feature_names = _feature_names(tf)
        train_ids = [str(c) for c in tf.train_cell_ids]
        test_ids = [str(c) for c in tf.test_cell_ids]
        X_train_expr = tf.transform_cells(expr, train_ids, cell_lineage)
        X_test_expr = tf.transform_cells(expr, test_ids, cell_lineage)
        D_train = lineage_design_for_cells(train_ids, cell_lineage, tf.lineage_levels)
        D_test = lineage_design_for_cells(test_ids, cell_lineage, tf.lineage_levels)
        X_train = np.hstack([X_train_expr, D_train])
        X_test = np.hstack([X_test_expr, D_test])
        train_pos = {c: i for i, c in enumerate(train_ids)}
        test_pos = {c: i for i, c in enumerate(test_ids)}

        train_pairs = pairs.loc[pairs["fold"].ne(fold)]
        test_pairs = pairs.loc[pairs["fold"].eq(fold)]
        drugs = sorted(included)
        tasks = []
        for drug_id in drugs:
            tr = train_pairs.loc[train_pairs["drug_id"].eq(drug_id)].copy()
            te = test_pairs.loc[test_pairs["drug_id"].eq(drug_id)].copy()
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
            delayed(_fit_one_drug_fold)(
                drug_id,
                fold,
                X_tr,
                y_tr,
                X_te,
                te_ids,
                te_auc,
                feature_names,
                l1_ratio,
                n_alphas,
                inner_cv,
                max_iter,
                seed,
            )
            for drug_id, X_tr, y_tr, X_te, te_ids, te_auc in tqdm(
                tasks, desc=f"enet fold {fold}", leave=False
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
            for msg in item.get("convergence_messages") or []:
                warning_lines.append(
                    f"drug={item['meta']['drug_id']} fold={item['meta']['fold']}: {msg}"
                )

    if not oof_rows:
        raise RuntimeError("Elastic net produced no out-of-fold predictions")

    oof = pd.concat(oof_rows, ignore_index=True)
    coef_cols = ["drug_id", "fold", "gene_id", "feature_type", "coefficient"]
    coef_df = (
        pd.DataFrame(coef_rows, columns=coef_cols)
        if coef_rows
        else pd.DataFrame(columns=coef_cols)
    )
    meta_df = pd.DataFrame(meta_rows)
    n_folds_by_drug = (
        meta_df.groupby("drug_id")["fold"].nunique() if len(meta_df) else pd.Series(dtype=int)
    )
    stab = coefficient_stability(coef_df, n_folds_by_drug)

    coef_path = assert_inside_run_dir(run_dir / f"{output_prefix}_coefficients.parquet", run_dir)
    meta_path = assert_inside_run_dir(run_dir / f"{output_prefix}_fit_meta.parquet", run_dir)
    stab_path = assert_inside_run_dir(run_dir / f"{output_prefix}_coefficient_stability.parquet", run_dir)
    oof_path = assert_inside_run_dir(run_dir / f"{output_prefix}_oof.parquet", run_dir)
    summary_path = assert_inside_run_dir(run_dir / f"{output_prefix}_summary.json", run_dir)
    warn_path = assert_inside_run_dir(run_dir / f"{output_prefix}_warnings.log", run_dir)

    oof.to_parquet(oof_path, index=False)
    coef_df.to_parquet(coef_path, index=False)
    meta_df.to_parquet(meta_path, index=False)
    stab.to_parquet(stab_path, index=False)
    warn_path.write_text(
        ("\n".join(warning_lines) + "\n") if warning_lines else "",
        encoding="utf-8",
    )
    LOGGER.info(
        "Wrote %s (%d non-zero coef rows) and %s (%d fits); warnings=%d -> %s",
        coef_path,
        len(coef_df),
        meta_path,
        len(meta_df),
        len(warning_lines),
        warn_path,
    )

    summary: dict[str, Any] = {
        "inclusion": inclusion,
        "n_drug_fold_fits": n_fit,
        "n_drug_fold_skipped": n_skip,
        "n_drugs_evaluated": int(oof["drug_id"].nunique()),
        "n_jobs_drugs": n_jobs,
        "persist_main": persist_main,
        "output_prefix": output_prefix,
        "n_convergence_warnings": len(warning_lines),
        "coefficient_store": {
            "coefficients": str(coef_path),
            "fit_meta": str(meta_path),
            "stability": str(stab_path),
            "oof": str(oof_path),
            "warnings": str(warn_path),
        },
        "l1_ratio_grid": l1_ratio,
        "run_dir": str(run_dir),
    }

    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _percentile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, q))


def _cpu_snapshot() -> str:
    try:
        raw = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "$p = @(Get-CimInstance Win32_PerfFormattedData_PerfProc_Process | "
                    "Where-Object { $_.Name -like 'python*' }); "
                    "$sum = 0.0; foreach ($x in $p) { "
                    "$sum += [double]$x.PercentProcessorTime }; "
                    "Write-Output (\"$sum,$($p.Count)\")"
                ),
            ],
            text=True,
            timeout=30,
        ).strip().splitlines()[-1]
        return raw
    except Exception as exc:
        return f"nan,error:{exc}"


def _cpu_monitor(stop: threading.Event, dest: Path, interval: float = 10.0) -> None:
    dest.write_text(
        "timestamp_utc,python_percent_processor_time,n_python_processes\n",
        encoding="utf-8",
    )
    while True:
        ts = datetime.now(timezone.utc).isoformat()
        with dest.open("a", encoding="utf-8") as fh:
            fh.write(f"{ts},{_cpu_snapshot()}\n")
        if stop.wait(interval):
            break


def _summarize_cpu(cpu_path: Path) -> dict[str, Any]:
    if not cpu_path.is_file():
        return {"n_samples": 0}
    frame = pd.read_csv(cpu_path)
    if frame.empty or "python_percent_processor_time" not in frame.columns:
        return {"n_samples": 0}
    cpu = pd.to_numeric(frame["python_percent_processor_time"], errors="coerce").dropna()
    if cpu.empty:
        return {"n_samples": 0, "note": "no numeric CPU samples"}
    return {
        "n_samples": int(len(cpu)),
        "min": float(cpu.min()),
        "median": float(cpu.median()),
        "mean": float(cpu.mean()),
        "max": float(cpu.max()),
        "interpretation": (
            "near 400% is the expected 4-core saturation; "
            "near 100% means the drug-loop is not engaging; "
            "well above 400% with poor throughput suggests BLAS oversubscription"
        ),
    }


def _lineage_selection_report(coef_df: pd.DataFrame, meta_df: pd.DataFrame) -> dict[str, Any]:
    keys = ["drug_id", "fold"]
    if coef_df.empty:
        per_fit = meta_df[keys].copy()
        per_fit["n_lineage"] = 0
        per_fit["n_gene"] = 0
    else:
        counts = (
            coef_df.assign(
                is_lineage=coef_df["feature_type"].eq("lineage"),
                is_gene=coef_df["feature_type"].eq("gene"),
            )
            .groupby(keys, as_index=False)
            .agg(n_lineage=("is_lineage", "sum"), n_gene=("is_gene", "sum"))
        )
        per_fit = meta_df[keys].merge(counts, on=keys, how="left")
        per_fit["n_lineage"] = per_fit["n_lineage"].fillna(0).astype(int)
        per_fit["n_gene"] = per_fit["n_gene"].fillna(0).astype(int)
    n_fits = int(len(per_fit))
    n_coef = int(len(coef_df))
    n_lineage_rows = int(coef_df["feature_type"].eq("lineage").sum()) if n_coef else 0
    lineage_by_name: dict[str, int] = {}
    if n_lineage_rows:
        lineage_by_name = {
            str(k): int(v)
            for k, v in coef_df.loc[coef_df["feature_type"].eq("lineage"), "gene_id"]
            .value_counts()
            .items()
        }
    return {
        "n_fits": n_fits,
        "fraction_fits_with_any_lineage": (
            float((per_fit["n_lineage"] > 0).mean()) if n_fits else float("nan")
        ),
        "mean_n_lineage_features_per_fit": (
            float(per_fit["n_lineage"].mean()) if n_fits else float("nan")
        ),
        "mean_n_gene_features_per_fit": (
            float(per_fit["n_gene"].mean()) if n_fits else float("nan")
        ),
        "share_nonzero_coefficients_that_are_lineage": (
            float(n_lineage_rows / n_coef) if n_coef else float("nan")
        ),
        "n_nonzero_lineage_rows": n_lineage_rows,
        "n_nonzero_coefficient_rows": n_coef,
        "lineage_feature_selection_counts": lineage_by_name,
    }


def _determinism_check(
    new_oof: pd.DataFrame,
    cached_path: Path,
    drug_ids: Sequence[int],
    atol: float,
) -> dict[str, Any]:
    keys = ["cell_id", "drug_id", "fold"]
    wanted = {int(d) for d in drug_ids}
    new = new_oof.loc[:, keys + ["pred_enet"]].copy()
    new["cell_id"] = new["cell_id"].astype(str)
    new["drug_id"] = new["drug_id"].astype(int)
    new["fold"] = new["fold"].astype(int)
    cached = pd.read_parquet(cached_path, columns=keys + ["pred_enet"])
    cached["cell_id"] = cached["cell_id"].astype(str)
    cached["drug_id"] = cached["drug_id"].astype(int)
    cached["fold"] = cached["fold"].astype(int)
    cached = cached.loc[cached["drug_id"].isin(wanted), keys + ["pred_enet"]]
    merged = new.merge(
        cached,
        on=keys,
        how="outer",
        suffixes=("_new", "_cached"),
        indicator=True,
    )
    n_both = int((merged["_merge"] == "both").sum())
    n_new_only = int((merged["_merge"] == "left_only").sum())
    n_cached_only = int((merged["_merge"] == "right_only").sum())
    both = merged.loc[merged["_merge"].eq("both")]
    finite = both["pred_enet_new"].notna() & both["pred_enet_cached"].notna()
    n_nan_new = int(both["pred_enet_new"].isna().sum())
    n_nan_cached = int(both["pred_enet_cached"].isna().sum())
    dev = (both.loc[finite, "pred_enet_new"] - both.loc[finite, "pred_enet_cached"]).abs()
    max_abs = float(dev.max()) if len(dev) else float("nan")
    n_exceed = int((dev > atol).sum()) if len(dev) else 0
    passed = (
        n_new_only == 0
        and n_cached_only == 0
        and n_nan_new == 0
        and n_nan_cached == 0
        and n_exceed == 0
        and n_both > 0
    )
    return {
        "cached_path": str(cached_path),
        "atol": float(atol),
        "n_rows_new": int(len(new)),
        "n_rows_cached": int(len(cached)),
        "n_rows_matched": n_both,
        "n_rows_new_only": n_new_only,
        "n_rows_cached_only": n_cached_only,
        "n_nan_new": n_nan_new,
        "n_nan_cached": n_nan_cached,
        "n_finite_pairs": int(finite.sum()),
        "max_abs_deviation": max_abs,
        "n_rows_exceeding_atol": n_exceed,
        "passed": bool(passed),
    }


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_directory(path: Path) -> list[dict[str, Any]]:
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(root)
    rows = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rows.append(
                {
                    "path": str(p.relative_to(root)).replace("\\", "/"),
                    "sha256": _sha256_file(p),
                    "size_bytes": p.stat().st_size,
                }
            )
    return rows


def _prediction_delta(
    new_oof: pd.DataFrame,
    archived_path: Path,
    drug_ids: Sequence[int],
) -> dict[str, Any]:
    keys = ["cell_id", "drug_id", "fold"]
    wanted = {int(d) for d in drug_ids}
    new = new_oof.loc[:, keys + ["pred_enet"]].copy()
    new["cell_id"] = new["cell_id"].astype(str)
    new["drug_id"] = new["drug_id"].astype(int)
    new["fold"] = new["fold"].astype(int)
    cached = pd.read_parquet(archived_path, columns=keys + ["pred_enet"])
    cached["cell_id"] = cached["cell_id"].astype(str)
    cached["drug_id"] = cached["drug_id"].astype(int)
    cached["fold"] = cached["fold"].astype(int)
    cached = cached.loc[cached["drug_id"].isin(wanted), keys + ["pred_enet"]]
    merged = new.merge(
        cached,
        on=keys,
        how="outer",
        suffixes=("_new", "_cached"),
        indicator=True,
    )
    both = merged.loc[merged["_merge"].eq("both")]
    finite = both["pred_enet_new"].notna() & both["pred_enet_cached"].notna()
    dev = (both.loc[finite, "pred_enet_new"] - both.loc[finite, "pred_enet_cached"]).abs()
    return {
        "archived_path": str(archived_path),
        "n_rows_new": int(len(new)),
        "n_rows_archived": int(len(cached)),
        "n_rows_matched": int((merged["_merge"] == "both").sum()),
        "n_rows_new_only": int((merged["_merge"] == "left_only").sum()),
        "n_rows_archived_only": int((merged["_merge"] == "right_only").sum()),
        "n_finite_pairs": int(finite.sum()),
        "max_abs_deviation": float(dev.max()) if len(dev) else float("nan"),
        "median_abs_deviation": float(dev.median()) if len(dev) else float("nan"),
        "n_rows_with_nonzero_diff": int((dev > 0).sum()) if len(dev) else 0,
    }


def _grep_convergence_warnings(run_dir: Path) -> dict[str, Any]:
    hits: list[str] = []
    files_scanned: list[str] = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".log", ".txt"}:
            continue
        files_scanned.append(path.name)
        text = path.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), start=1):
            if "ConvergenceWarning" in line:
                hits.append(f"{path.name}:{i}:{line}")
    return {
        "n_from_log_grep": len(hits),
        "files_scanned": files_scanned,
        "hits": hits[:50],
    }


def run_block0c(
    cfg: dict[str, Any] | None = None,
    *,
    run_id: str,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Sampled regularization diagnostic. Writes only under results/runs/<run_id>/."""
    cfg = cfg or load_config()
    if run_dir is None:
        run_dir = create_run_dir(cfg, run_id)
    run_dir = Path(run_dir)
    results = Path(cfg["paths"]["results"])

    block_log = assert_inside_run_dir(run_dir / "block0c.log", run_dir)
    handler = logging.FileHandler(block_log, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.captureWarnings(True)
    warnings.simplefilter("always", ConvergenceWarning)
    _pin_blas_threads()
    block_cfg = cfg.get("block0c") or {}
    n_sample = int(block_cfg.get("n_drugs", 30))
    atol = float(block_cfg.get("determinism_atol", 1e-10))
    seed = int(cfg["seed"])

    expected_grid = [0.01, 0.05, 0.1, 0.3, 0.5, 0.9, 0.99]
    grid = [float(x) for x in cfg["models"]["enet_l1_ratio"]]
    if grid != expected_grid:
        raise RuntimeError(f"l1_ratio grid is {grid}, expected {expected_grid}; config did not load")

    archive_sample_path = results / "runs" / "v1_grid_narrow" / "block0c_sample.json"
    archive_oof_path = results / "runs" / "v1_grid_narrow" / "block0c_oof.parquet"
    inclusion_path = results / "inclusion.json"
    tdir = fold_transform_dir(cfg)
    for required in (archive_sample_path, archive_oof_path, inclusion_path, tdir):
        if not Path(required).exists():
            raise FileNotFoundError(f"Named path does not exist: {required}")

    inclusion = json.loads(inclusion_path.read_text(encoding="utf-8"))
    included = [int(x) for x in inclusion["included_drug_ids"]]
    if len(included) < n_sample:
        raise RuntimeError(f"Only {len(included)} included drugs; need {n_sample}")

    rng = np.random.default_rng(seed)
    drawn = [int(x) for x in rng.choice(np.asarray(included, dtype=np.int64), size=n_sample, replace=False)]
    sample = sorted(drawn)
    archived_sample = json.loads(archive_sample_path.read_text(encoding="utf-8"))
    if drawn != [int(x) for x in archived_sample["drawn_in_rng_order"]]:
        raise RuntimeError("Seed-42 redraw does not match archived v1_grid_narrow sample; halt")
    if sample != [int(x) for x in archived_sample["drug_ids_sorted"]]:
        raise RuntimeError("Sorted sample does not match archived v1_grid_narrow sample; halt")

    # Five arbitrary drugs: first five of the original draw order.
    repeat_drugs = [int(x) for x in drawn[:5]]

    sample_path = assert_inside_run_dir(run_dir / "block0c_sample.json", run_dir)
    sample_path.write_text(
        json.dumps(
            {
                "seed": seed,
                "rng": "numpy.random.default_rng",
                "n_included": len(included),
                "n_sample": n_sample,
                "drawn_in_rng_order": drawn,
                "drug_ids_sorted": sample,
                "repeat_drug_ids": repeat_drugs,
                "sampled_from": "results/inclusion.json included_drug_ids",
                "matched_archived_sample": str(archive_sample_path),
                "metrics_consulted": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    LOGGER.info(
        "Block 0c run_id=%s: sampled %d drugs from %d included (seed=%d); ids=%s",
        run_id,
        n_sample,
        len(included),
        seed,
        sample,
    )

    fold_hash_before = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_before.json").write_text(
        json.dumps(fold_hash_before, indent=2), encoding="utf-8"
    )

    cpu_path = assert_inside_run_dir(run_dir / "block0c_cpu.csv", run_dir)
    stop = threading.Event()
    monitor = threading.Thread(
        target=_cpu_monitor, args=(stop, cpu_path, 10.0), daemon=True
    )
    t0 = datetime.now(timezone.utc)
    monitor.start()
    try:
        fit_summary = run_perdrug_enet(
            cfg,
            drug_ids=sample,
            persist_main=False,
            output_prefix="block0c",
            run_dir=run_dir,
        )
        repeat_summary = run_perdrug_enet(
            cfg,
            drug_ids=repeat_drugs,
            persist_main=False,
            output_prefix="repeat5",
            run_dir=run_dir,
        )
    finally:
        stop.set()
        monitor.join(timeout=35)
    t1 = datetime.now(timezone.utc)
    wall_s = (t1 - t0).total_seconds()

    meta_df = pd.read_parquet(run_dir / "block0c_fit_meta.parquet")
    coef_df = pd.read_parquet(run_dir / "block0c_coefficients.parquet")
    oof = pd.read_parquet(run_dir / "block0c_oof.parquet")
    repeat_oof = pd.read_parquet(run_dir / "repeat5_oof.parquet")
    warn_path = run_dir / "block0c_warnings.log"
    warn_text = warn_path.read_text(encoding="utf-8") if warn_path.is_file() else ""
    n_warn_catch_log = len([ln for ln in warn_text.splitlines() if ln.strip()])
    n_warn_meta = (
        int(meta_df["n_convergence_warnings"].sum())
        if "n_convergence_warnings" in meta_df.columns
        else n_warn_catch_log
    )
    grep = _grep_convergence_warnings(run_dir)

    n_fits = int(len(meta_df))
    nz = meta_df["n_nonzero"].to_numpy(dtype=np.float64)
    intercept_only = nz == 0
    ratio = meta_df["alpha_"] / meta_df["alpha_max"].replace(0, np.nan)

    def _l1_key(value: float) -> str:
        return format(float(value), ".12g")

    l1_counts = {_l1_key(g): 0 for g in grid}
    for raw_val, count in meta_df["l1_ratio_"].value_counts().items():
        l1_counts[_l1_key(float(raw_val))] = int(count)

    new_grid_values = {0.01, 0.05, 0.3}
    n_new_grid = 0
    for raw_val, count in meta_df["l1_ratio_"].value_counts().items():
        if any(abs(float(raw_val) - v) < 1e-12 for v in new_grid_values):
            n_new_grid += int(count)

    vs_v1 = _prediction_delta(oof, archive_oof_path, sample)
    intra = _determinism_check(repeat_oof, run_dir / "block0c_oof.parquet", repeat_drugs, atol)
    lineage = _lineage_selection_report(coef_df, meta_df)
    cpu = _summarize_cpu(cpu_path)

    fold_hash_after = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_after.json").write_text(
        json.dumps(fold_hash_after, indent=2), encoding="utf-8"
    )
    fold_unchanged = fold_hash_before == fold_hash_after

    report = {
        "block": "0c",
        "run_id": run_id,
        "run_dir": str(run_dir),
        "started_utc": t0.isoformat(),
        "finished_utc": t1.isoformat(),
        "wall_seconds": wall_s,
        "seed": seed,
        "l1_ratio_grid": grid,
        "n_drugs_sampled": n_sample,
        "n_fits": n_fits,
        "drug_ids": sample,
        "repeat_drug_ids": repeat_drugs,
        "sample_path": str(sample_path),
        "n_jobs_drugs": fit_summary.get("n_jobs_drugs"),
        "intercept_only_fraction": float(intercept_only.mean()) if n_fits else float("nan"),
        "n_intercept_only": int(intercept_only.sum()),
        "n_nonzero": {
            "min": float(nz.min()) if n_fits else float("nan"),
            "q10": _percentile(nz, 10),
            "median": _percentile(nz, 50),
            "q90": _percentile(nz, 90),
            "max": float(nz.max()) if n_fits else float("nan"),
        },
        "l1_ratio_counts": l1_counts,
        "n_fits_new_grid_l1": n_new_grid,
        "alpha_over_alpha_max": {
            "min": float(ratio.min()) if n_fits else float("nan"),
            "q10": _percentile(ratio.dropna().to_numpy(), 10),
            "median": _percentile(ratio.dropna().to_numpy(), 50),
            "q90": _percentile(ratio.dropna().to_numpy(), 90),
            "max": float(ratio.max()) if n_fits else float("nan"),
            "fraction_ge_0_95": float((ratio >= 0.95).mean()) if n_fits else float("nan"),
            "fraction_ge_0_99": float((ratio >= 0.99).mean()) if n_fits else float("nan"),
        },
        "convergence_warnings": {
            "n_from_worker_catch": n_warn_meta,
            "n_from_worker_log_lines": n_warn_catch_log,
            "n_from_log_grep": grep["n_from_log_grep"],
            "log_path": str(warn_path),
            "grep": grep,
        },
        "lineage_selection": lineage,
        "vs_v1_grid_narrow": vs_v1,
        "intra_run_repeat5": intra,
        "fold_transforms_unchanged": fold_unchanged,
        "cpu": cpu,
        "fit_summary": {
            k: fit_summary[k]
            for k in (
                "n_drug_fold_fits",
                "n_drug_fold_skipped",
                "n_drugs_evaluated",
                "coefficient_store",
            )
            if k in fit_summary
        },
        "repeat_summary": {
            k: repeat_summary[k]
            for k in ("n_drug_fold_fits", "n_drug_fold_skipped", "coefficient_store")
            if k in repeat_summary
        },
    }
    report_path = assert_inside_run_dir(run_dir / "block0c_report.json", run_dir)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote Block 0c report %s", report_path)

    if not fold_unchanged:
        raise RuntimeError("fold_transforms SHA256 changed during the run; halt")
    if n_new_grid == 0:
        raise RuntimeError(
            "No fit selected l1_ratio in {0.01, 0.05, 0.3}; config did not take effect. Halt."
        )
    if not intra["passed"]:
        raise RuntimeError(
            f"Intra-run repeat of 5 drugs failed 1e-10 check: max_abs={intra['max_abs_deviation']}"
        )
    return report
