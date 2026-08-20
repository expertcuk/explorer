"""Single final evaluation on the frozen cell-line block. No re-runs.

Train on all development cells. Evaluate on frozen cells that have never
been used for training, tuning, feature selection, or evaluation.
Writes transforms only under results/runs/<run_id>/transforms/.
"""

from __future__ import annotations

import json
import logging
import os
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
from scipy.sparse import hstack
from scipy.stats import rankdata
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tqdm import tqdm

from drugresp.compare_estimators import _ridge_alphas
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import load_drug_annotations, summarize_spearman
from drugresp.features import (
    FoldTransform,
    fold_transform_dir,
    lineage_design_for_cells,
    load_development_expression,
    one_hot_lineage,
    save_fold_transform,
)
from drugresp.io_load import (
    FROZEN_EVAL_CONFIRM,
    load_development_pairs,
    load_expression_matrix,
    load_frozen_response,
    load_partition,
)
from drugresp.models_perdrug import (
    _fit_one_drug,
    _physical_core_count,
    _pin_blas_threads,
    hash_directory,
)
from drugresp.negative_controls import verify_prompt1_checksums
from drugresp.two_stage_full import assert_train_only_residuals, stage1_training_residuals

LOGGER = logging.getLogger(__name__)

V4_REPORT = Path("results/runs/v4_two_stage_full/two_stage_full_report.json")
V7_REPORT = Path("results/runs/v7_chemosensitivity/chemosensitivity_report.json")
INCLUSION = Path("results/inclusion.json")
COLLAPSE = Path("data/processed/collapse_map.json")
MIN_FROZEN_CELLS = 20


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _spearman(y: np.ndarray, p: np.ndarray) -> float:
    """Single-sample Spearman. Zero-variance or n<3 → 0.0. No fold average."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if y.size < 3:
        return 0.0
    if np.unique(y).size < 2 or np.unique(p).size < 2:
        return 0.0
    ry = rankdata(y, method="average")
    rp = rankdata(p, method="average")
    yd = ry - ry.mean()
    pd_ = rp - rp.mean()
    den = float(np.sqrt(np.dot(yd, yd) * np.dot(pd_, pd_)))
    if den <= 0.0:
        return 0.0
    return float(np.dot(yd, pd_) / den)


def _share_ge(rho: pd.Series, thresholds: list[float]) -> dict[str, float]:
    arr = pd.to_numeric(rho, errors="coerce").to_numpy(dtype=np.float64)
    return {str(t): float(np.mean(arr >= float(t))) for t in thresholds}


def _summarize_arm(name: str, spearman: pd.Series, thresholds: list[float]) -> dict[str, Any]:
    return {
        "name": name,
        **summarize_spearman(spearman),
        "share_spearman_ge": _share_ge(spearman, thresholds),
        "metric": "single within-drug Spearman on the frozen block (not a fold average)",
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


def per_drug_spearman(frame: pd.DataFrame, pred_col: str, true_col: str = "auc") -> pd.Series:
    rows = []
    for drug_id, block in frame.groupby("drug_id"):
        rows.append(
            {
                "drug_id": int(drug_id),
                "spearman": _spearman(block[true_col].to_numpy(), block[pred_col].to_numpy()),
                "n_rows": int(len(block)),
            }
        )
    return pd.DataFrame(rows).set_index("drug_id")["spearman"].sort_index()


def _assert_constant_zero(name: str, spearman: pd.Series) -> None:
    arr = pd.to_numeric(spearman, errors="coerce").to_numpy(dtype=np.float64)
    if not np.allclose(arr, 0.0, atol=0.0, rtol=0.0) or float(np.median(arr)) != 0.0:
        raise RuntimeError(
            f"{name} must read exactly 0.000 on every evaluated drug; "
            f"median={float(np.median(arr))!r}, all_zero={bool(np.allclose(arr, 0.0))}"
        )


def apply_collapse(
    lineage: pd.Series,
    collapse_map: dict[str, str],
) -> tuple[pd.Series, int, list[str]]:
    raw = lineage.astype(str)
    missing_levels = sorted({v for v in raw.unique() if v not in collapse_map})
    mapped = raw.map(collapse_map)
    unmapped = mapped.isna()
    n_cells = int(unmapped.sum())
    mapped = mapped.fillna("Other")
    return mapped.astype(str), n_cells, missing_levels


def fit_development_transform(
    expr: pd.DataFrame,
    cell_ids: list[str],
    collapsed: pd.Series,
    lineage_levels: list[str],
    top_k: int,
) -> FoldTransform:
    ids = [str(c) for c in cell_ids]
    X = expr.loc[ids].to_numpy(dtype=np.float64)
    D = one_hot_lineage(collapsed.loc[ids], lineage_levels)
    beta, *_ = np.linalg.lstsq(D, X, rcond=None)
    resid = X - D @ beta
    k = min(int(top_k), resid.shape[1])
    gene_index = np.argsort(resid.var(axis=0))[::-1][:k].astype(np.int32)
    selected = resid[:, gene_index]
    scaler = StandardScaler(with_mean=True, with_std=True)
    scaler.fit(selected)
    gene_names = np.asarray(expr.columns, dtype=object)
    return FoldTransform(
        fold=-1,
        beta=np.asarray(beta, dtype=np.float64),
        gene_index=gene_index,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
        lineage_levels=list(lineage_levels),
        train_cell_ids=np.asarray(ids, dtype=object),
        test_cell_ids=np.asarray([], dtype=object),
        gene_names=gene_names,
        selected_gene_names=gene_names[gene_index],
    )


def _fit_one_drug_frozen(
    drug_id: int,
    D_train: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    D_test: np.ndarray,
    X_test: np.ndarray,
    test_cell_ids: list[str],
    test_auc: np.ndarray,
    alphas: np.ndarray,
    inner_cv: int,
    l1_ratio: list[float],
    n_alphas: int,
    max_iter: int,
    seed: int,
) -> dict[str, Any]:
    """Lineage-only + 2S-Ridge + 2S-EN. Frozen y is recorded, never fit."""
    _pin_blas_threads()
    min_n = max(inner_cv + 1, 10)
    n_train = int(len(y_train))
    n_test = int(len(test_auc))
    if n_train < min_n or np.unique(y_train).size < 2:
        return {"skipped": True, "drug_id": int(drug_id)}

    stage1 = RidgeCV(
        alphas=alphas,
        cv=inner_cv,
        scoring="neg_mean_squared_error",
        fit_intercept=True,
    )
    stage1.fit(D_train, y_train)
    y_resid = stage1_training_residuals(stage1, D_train, y_train)
    assert_train_only_residuals(n_resid=int(y_resid.shape[0]), n_train=n_train, n_test=n_test)
    pred_lin = np.asarray(stage1.predict(D_test), dtype=np.float64)

    def _stage2_ridge() -> tuple[np.ndarray, dict[str, Any]]:
        if np.unique(y_resid).size < 2:
            return np.zeros_like(pred_lin), {
                "alpha_ridge": float("nan"),
                "stage2_ridge_skipped": True,
            }
        model = RidgeCV(
            alphas=alphas,
            cv=inner_cv,
            scoring="neg_mean_squared_error",
            fit_intercept=True,
        )
        model.fit(X_train, y_resid)
        return np.asarray(model.predict(X_test), dtype=np.float64), {
            "alpha_ridge": float(model.alpha_),
            "stage2_ridge_skipped": False,
        }

    def _stage2_en() -> tuple[np.ndarray, dict[str, Any]]:
        model, n_conv, _msgs = _fit_one_drug(
            X_train, y_resid, l1_ratio, n_alphas, inner_cv, max_iter, seed
        )
        if model is None:
            return np.zeros_like(pred_lin), {
                "alpha_en": float("nan"),
                "l1_ratio_": float("nan"),
                "n_nonzero_en": 0,
                "stage2_en_skipped": True,
                "n_convergence_warnings": int(n_conv),
            }
        pred = np.asarray(model.predict(X_test), dtype=np.float64)
        coef = np.asarray(model.coef_, dtype=np.float64)
        return pred, {
            "alpha_en": float(model.alpha_),
            "l1_ratio_": float(model.l1_ratio_),
            "n_nonzero_en": int(np.count_nonzero(coef)),
            "stage2_en_skipped": False,
            "n_convergence_warnings": int(n_conv),
        }

    pred_r, meta_r = _stage2_ridge()
    pred_e, meta_e = _stage2_en()
    pred = pd.DataFrame(
        {
            "cell_id": test_cell_ids,
            "drug_id": int(drug_id),
            "auc": test_auc,
            "pred_lineage": pred_lin,
            "pred_2s_ridge": pred_lin + pred_r,
            "pred_2s_en": pred_lin + pred_e,
        }
    )
    meta = {
        "drug_id": int(drug_id),
        "n_train_cells": n_train,
        "n_test_cells": n_test,
        "alpha_stage1": float(stage1.alpha_),
        **meta_r,
        **meta_e,
    }
    return {"skipped": False, "pred": pred, "meta": meta}


def _rank_bootstrap(
    frame: pd.DataFrame,
    pred_cols: dict[str, str],
    lift_pairs: list[tuple[str, str, str]],
    *,
    n_boot: int,
    seed: int,
    true_col: str = "auc",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shared cell resample. Spearman = Pearson on ranks precomputed per drug."""
    per_rows = []
    draws: dict[str, list[np.ndarray]] = {name: [] for _, _, name in lift_pairs}
    for drug_id, block in frame.groupby("drug_id"):
        block = block.reset_index(drop=True)
        n = len(block)
        y = block[true_col].to_numpy(dtype=np.float64)
        rank_y = rankdata(y, method="average")
        ranks = {}
        for name, col in pred_cols.items():
            ranks[name] = rankdata(block[col].to_numpy(dtype=np.float64), method="average")
        rng = np.random.RandomState(int(seed) + int(drug_id))
        idx = rng.randint(0, n, size=(n_boot, n))
        ones = np.ones((n_boot, n), dtype=bool)
        scores = {name: _masked_pearson(rank_y[idx], ranks[name][idx], ones) for name in pred_cols}
        row: dict[str, Any] = {"drug_id": int(drug_id), "n_cells": int(n)}
        for a, b, lift_name in lift_pairs:
            lifts = scores[a] - scores[b]
            draws[lift_name].append(lifts)
            row[f"{lift_name}_ci_lo"] = float(np.percentile(lifts, 2.5))
            row[f"{lift_name}_ci_hi"] = float(np.percentile(lifts, 97.5))
        per_rows.append(row)
    per_drug = pd.DataFrame(per_rows).sort_values("drug_id").reset_index(drop=True)
    med = {"boot_id": np.arange(n_boot, dtype=np.int32)}
    for lift_name, blocks in draws.items():
        med[lift_name] = np.median(np.vstack(blocks), axis=0)
    return per_drug, pd.DataFrame(med)


def _center_cell_means(frame: pd.DataFrame, pred_cols: list[str], true_col: str = "auc") -> pd.DataFrame:
    out = frame.copy()
    out[true_col] = out[true_col] - out.groupby("cell_id")[true_col].transform("mean")
    for col in pred_cols:
        out[col] = out[col] - out.groupby("cell_id")[col].transform("mean")
    return out


def _hashes_equal(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    def key(rows: list[dict[str, Any]]) -> list[tuple[str, str, int]]:
        return sorted((r["path"], r["sha256"], int(r["size_bytes"])) for r in rows)

    return key(a) == key(b)


def run_frozen_final(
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
    seed = int(cfg["seed"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    thresholds = [float(x) for x in cfg["evaluation"]["spearman_thresholds"] if float(x) in {0.2, 0.3}]
    if not thresholds:
        thresholds = [0.2, 0.3]

    shared_tf = fold_transform_dir(cfg)
    hash_before = hash_directory(shared_tf)
    prompt1 = verify_prompt1_checksums(root)

    inclusion = json.loads(_require(root / INCLUSION).read_text(encoding="utf-8"))
    included = [int(x) for x in inclusion["included_drug_ids"]]
    collapse_map = json.loads(_require(root / COLLAPSE).read_text(encoding="utf-8"))
    part = load_partition(cfg)
    part["cell_id"] = part["cell_id"].astype(str)
    lin_raw = part.set_index("cell_id")["lineage"].astype(str)

    dev_pairs = load_development_pairs(cfg)
    dev_pairs["cell_id"] = dev_pairs["cell_id"].astype(str)
    dev_pairs["drug_id"] = dev_pairs["drug_id"].astype(int)
    dev_pairs = dev_pairs.loc[dev_pairs["drug_id"].isin(included)].copy()
    collapsed_all, _, _ = apply_collapse(lin_raw, collapse_map)
    dev_pairs["collapsed_lineage"] = dev_pairs["cell_id"].map(collapsed_all)

    frozen_resp = load_frozen_response(cfg, confirm=FROZEN_EVAL_CONFIRM)
    frozen_resp["cell_id"] = frozen_resp["cell_id"].astype(str)
    frozen_resp["drug_id"] = frozen_resp["drug_id"].astype(int)
    frozen_resp = frozen_resp.loc[frozen_resp["drug_id"].isin(included)].copy()
    frozen_ids = set(part.loc[part["split"].eq("frozen"), "cell_id"].astype(str))
    if set(frozen_resp["cell_id"]) - frozen_ids:
        raise RuntimeError("Frozen loader returned a non-frozen cell")
    if set(dev_pairs["cell_id"]) & frozen_ids:
        raise RuntimeError("Development pairs leaked frozen cells")
    frz_lin, n_unmapped, missing_levels = apply_collapse(
        frozen_resp["cell_id"].map(lin_raw), collapse_map
    )
    frozen_resp["collapsed_lineage"] = frz_lin.to_numpy()
    n_unmapped_cells = int(
        frozen_resp.loc[
            frozen_resp["cell_id"].map(lin_raw).astype(str).isin(missing_levels),
            "cell_id",
        ].nunique()
    )

    expr_dev = load_development_expression(cfg)
    expr_dev.index = expr_dev.index.astype(str)
    LOGGER.info("Loading full expression to attach frozen cells")
    expr_full = load_expression_matrix(cfg)
    expr_full.index = expr_full.index.astype(str)
    if list(expr_full.columns) != list(expr_dev.columns):
        raise RuntimeError("Frozen expression gene columns do not match development")
    frozen_cell_ids = sorted(set(frozen_resp["cell_id"]))
    missing_expr = [c for c in frozen_cell_ids if c not in expr_full.index]
    if missing_expr:
        LOGGER.warning("Dropping %d frozen cells with no expression", len(missing_expr))
        frozen_resp = frozen_resp.loc[~frozen_resp["cell_id"].isin(missing_expr)].copy()
    expr_frozen = expr_full.loc[sorted(set(frozen_resp["cell_id"]))]

    dev_cells = sorted(set(dev_pairs["cell_id"]) & set(expr_dev.index))
    dev_pairs = dev_pairs.loc[dev_pairs["cell_id"].isin(dev_cells)].copy()
    lineage_levels = sorted(
        pd.concat(
            [
                collapsed_all.loc[dev_cells],
            ]
        )
        .astype(str)
        .unique()
        .tolist()
    )

    tf_dir = assert_inside_run_dir(run_dir / "transforms", run_dir)
    tf_dir.mkdir(parents=True, exist_ok=True)
    collapsed_dev = collapsed_all.loc[dev_cells]
    tf = fit_development_transform(
        expr_dev,
        dev_cells,
        collapsed_dev,
        lineage_levels,
        int(cfg["features"]["top_k_genes"]),
    )
    save_fold_transform(tf, tf_dir)
    # save_fold_transform names fold_-1.npz because fold=-1
    src_npz = tf_dir / "fold_-1.npz"
    dest_npz = tf_dir / "development.npz"
    if src_npz.exists():
        src_npz.replace(dest_npz)
    (tf_dir / "meta.json").write_text(
        json.dumps(
            {
                "fit_on": "all development cells with expression",
                "n_development_cells": int(len(dev_cells)),
                "n_genes": int(len(tf.gene_index)),
                "lineage_levels": lineage_levels,
                "top_k_genes": int(cfg["features"]["top_k_genes"]),
                "collapse_map": COLLAPSE.as_posix(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    collapsed_series = pd.concat([collapsed_dev, frozen_resp.drop_duplicates("cell_id").set_index("cell_id")["collapsed_lineage"]])
    collapsed_series = collapsed_series[~collapsed_series.index.duplicated(keep="first")].astype(str)
    D_dev = lineage_design_for_cells(dev_cells, collapsed_series, lineage_levels)
    X_dev = tf.transform_cells(expr_dev, dev_cells, collapsed_series)
    frz_cells_ordered = sorted(set(frozen_resp["cell_id"]))
    D_frz = lineage_design_for_cells(frz_cells_ordered, collapsed_series, lineage_levels)
    X_frz = tf.transform_cells(expr_frozen, frz_cells_ordered, collapsed_series)
    dev_pos = {c: i for i, c in enumerate(dev_cells)}
    frz_pos = {c: i for i, c in enumerate(frz_cells_ordered)}

    n_per_drug = frozen_resp.groupby("drug_id")["cell_id"].nunique()
    excluded = sorted(int(d) for d in n_per_drug.index if int(n_per_drug.loc[d]) < MIN_FROZEN_CELLS)
    excluded_detail = [
        {
            "drug_id": int(d),
            "n_frozen_cell_lines": int(n_per_drug.loc[d]),
        }
        for d in excluded
    ]
    evaluated = [int(d) for d in included if int(d) not in set(excluded)]
    LOGGER.info(
        "Frozen eval: %d included drugs, %d with n<%d excluded, %d evaluated",
        len(included),
        len(excluded),
        MIN_FROZEN_CELLS,
        len(evaluated),
    )

    # B0 / B1 / B3 on all included development rows; predict all frozen included rows.
    b0_mean = float(dev_pairs["auc"].mean())
    drug_means = dev_pairs.groupby("drug_id")["auc"].mean().to_dict()
    enc_drug = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)
    enc_lin = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)
    Xb_tr = hstack(
        [
            enc_drug.fit_transform(dev_pairs[["drug_id"]].astype(str)),
            enc_lin.fit_transform(dev_pairs[["collapsed_lineage"]].astype(str)),
        ]
    )
    Xb_te = hstack(
        [
            enc_drug.transform(frozen_resp[["drug_id"]].astype(str)),
            enc_lin.transform(frozen_resp[["collapsed_lineage"]].astype(str)),
        ]
    )
    b3_alphas = np.asarray(cfg["models"]["ridge_alphas"], dtype=float)
    b3_cv = int(cfg["models"]["ridge_inner_cv"])
    b3 = RidgeCV(alphas=b3_alphas, cv=b3_cv)
    b3.fit(Xb_tr, dev_pairs["auc"].to_numpy(dtype=np.float64))
    base_pred = frozen_resp[["cell_id", "drug_id", "auc", "collapsed_lineage"]].copy()
    base_pred["pred_b0"] = b0_mean
    base_pred["pred_b1"] = base_pred["drug_id"].map(drug_means).astype(float).fillna(b0_mean)
    base_pred["pred_b3"] = b3.predict(Xb_te)

    alphas = _ridge_alphas(cfg)
    inner_cv = int(cfg["models"]["enet_inner_cv"])
    l1_ratio = [float(x) for x in cfg["models"]["enet_l1_ratio"]]
    n_alphas = int(cfg["models"]["enet_n_alphas"])
    max_iter = int(cfg["models"]["enet_max_iter"])
    n_jobs = _physical_core_count()
    tasks = []
    n_skip = 0
    for drug_id in included:
        tr = dev_pairs.loc[dev_pairs["drug_id"].eq(drug_id)]
        te = frozen_resp.loc[frozen_resp["drug_id"].eq(drug_id)]
        tr = tr.loc[tr["cell_id"].isin(dev_pos)]
        te = te.loc[te["cell_id"].isin(frz_pos)]
        if tr.empty or te.empty:
            n_skip += 1
            continue
        tr_idx = [dev_pos[str(c)] for c in tr["cell_id"]]
        te_idx = [frz_pos[str(c)] for c in te["cell_id"]]
        tasks.append(
            (
                int(drug_id),
                D_dev[tr_idx],
                X_dev[tr_idx],
                tr["auc"].to_numpy(dtype=np.float64),
                D_frz[te_idx],
                X_frz[te_idx],
                te["cell_id"].astype(str).tolist(),
                te["auc"].to_numpy(dtype=np.float64),
            )
        )
    LOGGER.info("Fitting %d drugs (skip %d) n_jobs=%d", len(tasks), n_skip, n_jobs)
    raw = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_one_drug_frozen)(
            drug_id,
            D_tr,
            X_tr,
            y_tr,
            D_te,
            X_te,
            te_ids,
            te_auc,
            alphas,
            inner_cv,
            l1_ratio,
            n_alphas,
            max_iter,
            seed,
        )
        for drug_id, D_tr, X_tr, y_tr, D_te, X_te, te_ids, te_auc in tqdm(tasks, desc="frozen 2S")
    )
    pred_parts = []
    meta_rows = []
    n_fit = 0
    for item in raw:
        if item.get("skipped"):
            n_skip += 1
            continue
        pred_parts.append(item["pred"])
        meta_rows.append(item["meta"])
        n_fit += 1
    if not pred_parts:
        raise RuntimeError("No frozen two-stage predictions")
    ts_pred = pd.concat(pred_parts, ignore_index=True)
    pred = base_pred.merge(
        ts_pred[["cell_id", "drug_id", "pred_lineage", "pred_2s_ridge", "pred_2s_en"]],
        on=["cell_id", "drug_id"],
        how="left",
    )
    if pred[["pred_lineage", "pred_2s_ridge", "pred_2s_en"]].isna().any().any():
        missing = pred.loc[pred["pred_lineage"].isna(), "drug_id"].nunique()
        raise RuntimeError(f"Missing two-stage predictions for {missing} drugs")

    eval_pred = pred.loc[pred["drug_id"].isin(evaluated)].copy()
    if eval_pred["cell_id"].nunique() == 0:
        raise RuntimeError("No evaluated frozen rows")

    pred_map = {
        "b0": "pred_b0",
        "b1": "pred_b1",
        "b3": "pred_b3",
        "lineage_only": "pred_lineage",
        "two_stage_ridge": "pred_2s_ridge",
        "two_stage_en": "pred_2s_en",
    }
    scores = {name: per_drug_spearman(eval_pred, col) for name, col in pred_map.items()}
    _assert_constant_zero("B0", scores["b0"])
    _assert_constant_zero("B1", scores["b1"])

    lift = (scores["two_stage_ridge"] - scores["lineage_only"]).rename("lift")
    anno = load_drug_annotations(cfg)
    per_drug = pd.DataFrame({"drug_id": scores["two_stage_ridge"].index})
    for name, s in scores.items():
        per_drug[f"spearman_{name}"] = per_drug["drug_id"].map(s)
    per_drug["n_frozen_cell_lines"] = per_drug["drug_id"].map(
        eval_pred.groupby("drug_id")["cell_id"].nunique()
    )
    per_drug["two_stage_ridge_minus_lineage"] = per_drug["drug_id"].map(lift)
    if not anno.empty:
        per_drug = per_drug.merge(anno, on="drug_id", how="left")

    boot, reps = _rank_bootstrap(
        eval_pred,
        {
            "two_stage_ridge": "pred_2s_ridge",
            "lineage_only": "pred_lineage",
            "two_stage_en": "pred_2s_en",
            "b3": "pred_b3",
        },
        [("two_stage_ridge", "lineage_only", "two_stage_ridge_minus_lineage")],
        n_boot=n_boot,
        seed=seed,
    )
    per_drug = per_drug.merge(boot, on="drug_id", how="left")

    centred = _center_cell_means(
        eval_pred, ["pred_lineage", "pred_2s_ridge", "pred_2s_en", "pred_b3", "pred_b0", "pred_b1"]
    )
    cen_scores = {
        name: per_drug_spearman(centred, col) for name, col in pred_map.items() if name not in {"b0", "b1"}
    }
    cen_lift = (cen_scores["two_stage_ridge"] - cen_scores["lineage_only"]).rename("lift")
    cen_boot, cen_reps = _rank_bootstrap(
        centred,
        {"two_stage_ridge": "pred_2s_ridge", "lineage_only": "pred_lineage"},
        [("two_stage_ridge", "lineage_only", "two_stage_ridge_minus_lineage")],
        n_boot=n_boot,
        seed=seed,
    )

    def _lift_report(delta: pd.Series, reps_df: pd.DataFrame, boot_df: pd.DataFrame) -> dict[str, Any]:
        block = _lift_block(delta.to_numpy(dtype=np.float64))
        col = "two_stage_ridge_minus_lineage"
        block["bootstrap"] = {
            "n_replicates": int(len(reps_df)),
            "median_of_replicates": float(np.median(reps_df[col])),
            "ci_lo": float(np.percentile(reps_df[col], 2.5)),
            "ci_hi": float(np.percentile(reps_df[col], 97.5)),
            "share_ci_entirely_positive": float((boot_df["two_stage_ridge_minus_lineage_ci_lo"] > 0).mean()),
            "share_ci_entirely_negative": float((boot_df["two_stage_ridge_minus_lineage_ci_hi"] < 0).mean()),
            "share_ci_crosses_zero": float(
                (
                    (boot_df["two_stage_ridge_minus_lineage_ci_lo"] <= 0)
                    & (boot_df["two_stage_ridge_minus_lineage_ci_hi"] >= 0)
                ).mean()
            ),
        }
        return block

    pathway_rows = []
    if "target_pathway" in per_drug.columns:
        for pathway, block in per_drug.groupby("target_pathway"):
            if len(block) < 10:
                continue
            pathway_rows.append(
                {
                    "target_pathway": str(pathway),
                    "n_drugs": int(len(block)),
                    "median_lineage_only": float(block["spearman_lineage_only"].median()),
                    "median_two_stage_ridge": float(block["spearman_two_stage_ridge"].median()),
                    "median_two_stage_en": float(block["spearman_two_stage_en"].median()),
                    "median_lift_2sridge_over_lineage": float(
                        block["two_stage_ridge_minus_lineage"].median()
                    ),
                    "n_ridge_gt_lineage": int(
                        (block["two_stage_ridge_minus_lineage"] > 0).sum()
                    ),
                }
            )
    pathway_df = pd.DataFrame(pathway_rows).sort_values("n_drugs", ascending=False)

    v4 = json.loads(_require(root / V4_REPORT).read_text(encoding="utf-8"))
    v7 = json.loads(_require(root / V7_REPORT).read_text(encoding="utf-8"))
    v7_rescore = v7["rescore_after_removing_cell_main_effect"]

    def _arm_side(name: str, v4_key: str | None, frozen: pd.Series, centred: pd.Series | None) -> dict[str, Any]:
        v4_block = v4.get(v4_key) if v4_key else None
        return {
            "development_cv_v4_median": None if not v4_block else v4_block.get("median"),
            "development_cv_v4_q10": None if not v4_block else v4_block.get("q10"),
            "development_cv_v4_q90": None if not v4_block else v4_block.get("q90"),
            "frozen_median": float(frozen.median()),
            "frozen_q10": float(frozen.quantile(0.10)),
            "frozen_q90": float(frozen.quantile(0.90)),
            "frozen_centred_median": None if centred is None else float(centred.median()),
        }

    comparison = {
        "note": (
            "Frozen numbers are a single within-drug Spearman on the holdout "
            "cells, not a fold average. Development columns are fold-averaged "
            "Spearman from v4_two_stage_full / v7_chemosensitivity."
        ),
        "n_development_drugs_v4": v4.get("n_drugs"),
        "n_frozen_drugs_evaluated": int(len(evaluated)),
        "arms": {
            "b0": {"development_cv_v4_median": 0.0, "frozen_median": float(scores["b0"].median())},
            "b1": {"development_cv_v4_median": 0.0, "frozen_median": float(scores["b1"].median())},
            "b3": _arm_side("b3", "b3", scores["b3"], cen_scores.get("b3")),
            "lineage_only": _arm_side("lineage_only", "lineage_only", scores["lineage_only"], cen_scores["lineage_only"]),
            "two_stage_ridge": _arm_side(
                "two_stage_ridge", "two_stage_ridge", scores["two_stage_ridge"], cen_scores["two_stage_ridge"]
            ),
            "two_stage_en": _arm_side("two_stage_en", "two_stage_en", scores["two_stage_en"], cen_scores["two_stage_en"]),
        },
        "lift_two_stage_ridge_minus_lineage": {
            "development_cv_v4_median": v4["lift_two_stage_ridge_minus_lineage"]["median"],
            "development_cv_v4_ci": [
                v4["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["median_lift_replicates_q025"],
                v4["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["median_lift_replicates_q975"],
            ],
            "development_cv_v4_n_positive": v4["lift_two_stage_ridge_minus_lineage"]["n_positive"],
            "development_cv_v4_n_negative": v4["lift_two_stage_ridge_minus_lineage"]["n_negative"],
            "development_centred_v7_median": v7_rescore["centred"]["lift_two_stage_ridge_minus_lineage"]["median"],
            "development_centred_v7_ci": [
                v7_rescore["centred"]["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["ci_lo"],
                v7_rescore["centred"]["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["ci_hi"],
            ],
            "frozen_median": float(lift.median()),
            "frozen_centred_median": float(cen_lift.median()),
        },
    }

    hash_after = hash_directory(shared_tf)
    if not _hashes_equal(hash_before, hash_after):
        raise RuntimeError("data/processed/fold_transforms/ SHA256 changed; halt")

    lift_uncent = _lift_report(lift, reps, boot)
    lift_cent = _lift_report(cen_lift, cen_reps, cen_boot)
    comparison["lift_two_stage_ridge_minus_lineage"]["frozen_ci"] = [
        lift_uncent["bootstrap"]["ci_lo"],
        lift_uncent["bootstrap"]["ci_hi"],
    ]
    comparison["lift_two_stage_ridge_minus_lineage"]["frozen_centred_ci"] = [
        lift_cent["bootstrap"]["ci_lo"],
        lift_cent["bootstrap"]["ci_hi"],
    ]
    comparison["lift_two_stage_ridge_minus_lineage"]["frozen_n_positive"] = lift_uncent["n_positive"]
    comparison["lift_two_stage_ridge_minus_lineage"]["frozen_n_negative"] = lift_uncent["n_negative"]
    frozen_ci = lift_uncent["bootstrap"]
    interpretation = (
        "Frozen-block numbers are noisier (fewer cells per drug; a single "
        "correlation, not a fold average). The question is whether the lift "
        "holds in direction and rough magnitude, and whether its panel-median "
        "CI excludes zero."
    )
    if lift_uncent["median"] > 0 and frozen_ci["ci_lo"] > 0:
        generalization = (
            "The lift stays positive and the panel-median CI excludes zero. "
            "The cross-validated result generalizes to the frozen block."
        )
    elif abs(lift_uncent["median"]) < 0.02 or (frozen_ci["ci_lo"] <= 0 <= frozen_ci["ci_hi"]):
        generalization = (
            "The lift is near zero or the panel-median CI spans zero. "
            "The cross-validated result did not generalize."
        )
    else:
        generalization = (
            "The lift is positive but the panel-median CI does not cleanly "
            "exclude zero, or the magnitude is hard to judge. Reported as-is; no retune."
        )

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "trained_on": "full development set (no cross-validation folds)",
        "evaluated_on": "frozen cell-line block",
        "metric": (
            "within-drug Spearman on the frozen block, one value per drug. "
            "Constant predictions score 0.0 and are retained. There are no "
            "folds, so this is a single correlation per drug, not a fold average."
        ),
        "started_utc": t0.isoformat(),
        "seed": seed,
        "n_bootstrap": n_boot,
        "min_frozen_cell_lines": MIN_FROZEN_CELLS,
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "fold_transforms_unchanged": True,
        "fold_transforms_sha256": hash_after,
        "collapse_map": COLLAPSE.as_posix(),
        "n_frozen_lineages_absent_from_development_map": n_unmapped_cells,
        "unmapped_lineage_levels": missing_levels,
        "unmapped_note": (
            "Raw lineages not present in collapse_map.json were mapped to Other. "
            "Lineages already in the map that collapse to Other are not counted here."
        ),
        "n_frozen_cell_lines": int(eval_pred["cell_id"].nunique()),
        "n_frozen_cell_lines_in_partition": int(len(frozen_ids)),
        "n_frozen_cells_missing_expression": int(len(missing_expr)),
        "n_drugs_included": int(len(included)),
        "n_drugs_excluded_n_frozen_lt_20": int(len(excluded)),
        "excluded_drugs": excluded_detail,
        "n_drugs_evaluated": int(len(evaluated)),
        "n_frozen_rows_evaluated": int(len(eval_pred)),
        "n_fit": int(n_fit),
        "n_skip": int(n_skip),
        "b0": _summarize_arm("b0", scores["b0"], thresholds),
        "b1": _summarize_arm("b1", scores["b1"], thresholds),
        "b3": _summarize_arm("b3", scores["b3"], thresholds),
        "lineage_only": _summarize_arm("lineage_only", scores["lineage_only"], thresholds),
        "two_stage_ridge": _summarize_arm("two_stage_ridge", scores["two_stage_ridge"], thresholds),
        "two_stage_en": _summarize_arm("two_stage_en", scores["two_stage_en"], thresholds),
        "b3_alpha": float(b3.alpha_),
        "b0_global_mean": b0_mean,
        "lift_two_stage_ridge_minus_lineage": lift_uncent,
        "lift_cell_mean_centred": {
            **lift_cent,
            "two_stage_ridge": _summarize_arm("two_stage_ridge_centred", cen_scores["two_stage_ridge"], thresholds),
            "lineage_only": _summarize_arm("lineage_only_centred", cen_scores["lineage_only"], thresholds),
            "method": (
                "For each frozen cell line, subtract its mean predicted value "
                "across evaluated frozen drugs and its mean observed AUC across "
                "those drugs, then recompute the single within-drug Spearman."
            ),
        },
        "pathway_stratified": pathway_rows,
        "comparison_development_vs_frozen": comparison,
        "interpretation_stated_in_advance": interpretation,
        "generalization": generalization,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }

    assert_inside_run_dir(run_dir / "frozen_predictions.parquet", run_dir)
    pred.to_parquet(run_dir / "frozen_predictions.parquet", index=False)
    per_drug.to_parquet(
        assert_inside_run_dir(run_dir / "per_drug_metrics.parquet", run_dir), index=False
    )
    pd.DataFrame(meta_rows).to_parquet(
        assert_inside_run_dir(run_dir / "fit_meta.parquet", run_dir), index=False
    )
    reps.to_parquet(
        assert_inside_run_dir(run_dir / "median_lift_replicates.parquet", run_dir), index=False
    )
    cen_reps.to_parquet(
        assert_inside_run_dir(run_dir / "centred_median_lift_replicates.parquet", run_dir),
        index=False,
    )
    if not pathway_df.empty:
        pathway_df.to_parquet(
            assert_inside_run_dir(run_dir / "pathway_stratified.parquet", run_dir), index=False
        )
    dest = assert_inside_run_dir(run_dir / "frozen_final_report.json", run_dir)
    dest.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report
