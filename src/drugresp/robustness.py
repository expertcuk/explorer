"""v11: reviewer robustness analyses on cached OOF. No training.

Writes only under results/runs/<run_id>/. Does not modify prior run
directories, frozen transforms, CTRP artifacts, or the Drug Explorer.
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
from scipy.stats import fisher_exact, rankdata

from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import summarize_spearman
from drugresp.lineage_unpenalized import _fold_avg_from_ranks, _lift_block, _masked_pearson
from drugresp.negative_controls import verify_prompt1_checksums

LOGGER = logging.getLogger(__name__)

V4_OOF = Path("results/runs/v4_two_stage_full/oof_predictions.parquet")
V10_OOF = Path("results/runs/v10_joint_penalty/oof_predictions.parquet")
V8_FROZEN = Path("results/runs/v8_frozen_final/frozen_predictions.parquet")
V9_OOF = Path("results/runs/v9_ctrp_replication/oof_predictions.parquet")
V9_METRICS = Path("results/runs/v9_ctrp_replication/per_drug_metrics.parquet")
V9_SHARED = Path("results/runs/v9_ctrp_replication/shared_compound_lifts.json")
V5_DETAIL = Path("results/runs/v5_reproducibility/reproducibility_detail.parquet")
CTRP_CHECKSUMS = Path("results/ctrp_immutable_checksums.json")

N_BOOT = 1000
N_PERM = 10_000
N_CORR_BOOT = 10_000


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


def verify_ctrp_checksums(root: Path) -> dict[str, Any]:
    imm = json.loads((root / CTRP_CHECKSUMS).read_text(encoding="utf-8"))
    files = []
    all_ok = True
    for rec in imm["files"]:
        path = root / rec["path"]
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        hexdigest = digest.hexdigest()
        ok = hexdigest == rec["sha256"] and path.stat().st_size == rec["size_bytes"]
        all_ok = all_ok and ok
        files.append({"path": rec["path"], "ok": ok, "sha256": hexdigest})
    return {"all_ok": bool(all_ok), "files": files}


def _spearman_ranks(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman as Pearson on midranks. Zero-variance or n<3 → 0.0."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return 0.0
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    xd, yd = rx - rx.mean(), ry - ry.mean()
    den = float(np.sqrt(np.dot(xd, xd) * np.dot(yd, yd)))
    return 0.0 if den == 0.0 else float(np.dot(xd, yd) / den)


def _load_oof(path: Path, *, add_dummy_fold: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(_require(path))
    df["cell_id"] = df["cell_id"].astype(str)
    df["drug_id"] = df["drug_id"].astype(int)
    if add_dummy_fold or "fold" not in df.columns:
        df["fold"] = 0
    else:
        df["fold"] = df["fold"].astype(int)
    return df


def _center_all_drug(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for col in cols:
        out[col] = out[col] - out.groupby("cell_id")[col].transform("mean")
    return out


def _center_loo_drug(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Subtract each cell's mean over all compounds except the row's own drug."""
    out = frame.copy()
    n = out.groupby("cell_id")["drug_id"].transform("size").to_numpy(dtype=np.float64)
    for col in cols:
        total = out.groupby("cell_id")[col].transform("sum").to_numpy(dtype=np.float64)
        val = out[col].to_numpy(dtype=np.float64)
        denom = n - 1.0
        loo = np.divide(total - val, denom, out=np.full_like(val, np.nan), where=denom > 0)
        centred = val - loo
        centred = np.where(n >= 2.0, centred, np.nan)
        out[col] = centred
    return out


def _point_foldavg(y: np.ndarray, pred: np.ndarray, fold: np.ndarray, folds: list[int]) -> float:
    n = int(y.shape[0])
    if n == 0:
        return 0.0
    rank_y = np.empty(n, dtype=np.float64)
    rank_p = np.empty(n, dtype=np.float64)
    for f in folds:
        m = fold == f
        rank_y[m] = rankdata(y[m], method="average")
        rank_p[m] = rankdata(pred[m], method="average")
    idx = np.arange(n, dtype=np.intp)[None, :]
    return float(_fold_avg_from_ranks(rank_y, rank_p, fold, idx, folds)[0])


def _per_drug_scores(
    frame: pd.DataFrame,
    pred_col: str,
    true_col: str,
    folds: list[int],
) -> pd.Series:
    rows = []
    for drug_id, block in frame.groupby("drug_id"):
        y = block[true_col].to_numpy(dtype=np.float64)
        p = block[pred_col].to_numpy(dtype=np.float64)
        fold = block["fold"].to_numpy()
        rows.append((int(drug_id), _point_foldavg(y, p, fold, folds)))
    return pd.Series({d: s for d, s in rows}).sort_index()


def _cell_score_matrix(
    frame: pd.DataFrame,
    pred_cols: dict[str, str],
    true_col: str,
    folds: list[int],
    n_boot: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Per-drug cell-resample scores. Spearman = Pearson on precomputed ranks."""
    drug_ids: list[int] = []
    points: dict[str, list[float]] = {name: [] for name in pred_cols}
    draws: dict[str, list[np.ndarray]] = {name: [] for name in pred_cols}
    names = list(pred_cols)
    for drug_id, block in frame.groupby("drug_id"):
        block = block.reset_index(drop=True)
        n = int(len(block))
        fold = block["fold"].to_numpy()
        y = block[true_col].to_numpy(dtype=np.float64)
        rank_y = np.empty(n, dtype=np.float64)
        ranks: dict[str, np.ndarray] = {}
        for f in folds:
            m = fold == f
            rank_y[m] = rankdata(y[m], method="average")
        for name, col in pred_cols.items():
            arr = block[col].to_numpy(dtype=np.float64)
            rk = np.empty(n, dtype=np.float64)
            for f in folds:
                m = fold == f
                rk[m] = rankdata(arr[m], method="average")
            ranks[name] = rk
        rng = np.random.RandomState(int(seed) + int(drug_id))
        idx = rng.randint(0, max(n, 1), size=(n_boot, n)) if n else np.zeros((n_boot, 0), dtype=int)
        drug_ids.append(int(drug_id))
        point_idx = np.arange(n, dtype=np.intp)[None, :]
        for name in names:
            if n == 0:
                points[name].append(0.0)
                draws[name].append(np.zeros(n_boot, dtype=np.float64))
                continue
            points[name].append(
                float(_fold_avg_from_ranks(rank_y, ranks[name], fold, point_idx, folds)[0])
            )
            draws[name].append(_fold_avg_from_ranks(rank_y, ranks[name], fold, idx, folds))
    ids = np.asarray(drug_ids, dtype=np.int64)
    point_arr = {k: np.asarray(v, dtype=np.float64) for k, v in points.items()}
    draw_arr = {k: np.vstack(v) for k, v in draws.items()}
    return ids, point_arr, draw_arr


def _interval_from_reps(reps: np.ndarray, point: float) -> dict[str, Any]:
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
    }


def three_panel_median_intervals(
    point_lifts: np.ndarray,
    cell_draws: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    n_compounds_label: int,
) -> dict[str, Any]:
    """(a) cell-line, (b) compound, (c) hierarchical bootstrap of the panel median."""
    point_lifts = np.asarray(point_lifts, dtype=np.float64)
    cell_draws = np.asarray(cell_draws, dtype=np.float64)
    n_drugs, n_cell = cell_draws.shape
    if n_drugs != point_lifts.size:
        raise RuntimeError("point lifts and cell-draw matrix disagree on n_drugs")
    point = float(np.median(point_lifts))

    cell_reps = np.median(cell_draws, axis=0)
    rng_b = np.random.RandomState(int(seed) + 17)
    idx_b = rng_b.randint(0, n_drugs, size=(n_boot, n_drugs))
    compound_reps = np.median(point_lifts[idx_b], axis=1)
    rng_c = np.random.RandomState(int(seed) + 29)
    drug_idx = rng_c.randint(0, n_drugs, size=(n_boot, n_drugs))
    cell_idx = rng_c.randint(0, n_cell, size=(n_boot, n_drugs))
    hier_reps = np.median(cell_draws[drug_idx, cell_idx], axis=1)

    out = {
        "n_compounds": int(n_drugs),
        "n_compounds_label": int(n_compounds_label),
        "point_median": point,
        "n_positive": int(np.sum(point_lifts > 0)),
        "n_negative": int(np.sum(point_lifts < 0)),
        "n_tie": int(np.sum(point_lifts == 0)),
        "cell_line": _interval_from_reps(cell_reps, point),
        "compound": _interval_from_reps(compound_reps, point),
        "hierarchical": _interval_from_reps(hier_reps, point),
        "claim": {
            "cell_line": (
                f"median effect among these {n_compounds_label} compounds "
                "(interval is conditional on this compound panel)"
            ),
            "compound": "typical effect across anticancer compounds (compounds resampled)",
            "hierarchical": (
                "typical effect across anticancer compounds "
                "(compounds resampled, then cells within each draw)"
            ),
        },
    }
    out["widths"] = {
        "cell_line": out["cell_line"]["width"],
        "compound": out["compound"]["width"],
        "hierarchical": out["hierarchical"]["width"],
    }
    return out


def _lift_with_cell_ci(delta: np.ndarray, cell_draws: np.ndarray) -> dict[str, Any]:
    block = _lift_block(delta)
    reps = np.median(np.asarray(cell_draws, dtype=np.float64), axis=0)
    per_lo = np.percentile(cell_draws, 2.5, axis=1)
    per_hi = np.percentile(cell_draws, 97.5, axis=1)
    block["bootstrap"] = {
        "method": "cell_line",
        "n_replicates": int(reps.size),
        "median_of_replicates": float(np.median(reps)),
        "ci_lo": float(np.percentile(reps, 2.5)),
        "ci_hi": float(np.percentile(reps, 97.5)),
        "share_ci_entirely_positive": float(np.mean(per_lo > 0)),
        "share_ci_entirely_negative": float(np.mean(per_hi < 0)),
    }
    return block


def analysis_1_for_panel(
    frame: pd.DataFrame,
    contrasts: list[tuple[str, str, str, str]],
    folds: list[int],
    *,
    n_boot: int,
    seed: int,
    panel_name: str,
    n_compounds_label: int,
    true_col: str = "auc",
) -> dict[str, Any]:
    """contrasts: (key, pred_a, pred_b, display)."""
    pred_cols: dict[str, str] = {}
    for _key, pred_a, pred_b, _disp in contrasts:
        pred_cols[pred_a] = pred_a
        pred_cols[pred_b] = pred_b
    LOGGER.info("Analysis 1 cell bootstrap panel=%s n_drugs=%d", panel_name, frame["drug_id"].nunique())
    ids, points, draws = _cell_score_matrix(frame, pred_cols, true_col, folds, n_boot, seed)
    result: dict[str, Any] = {
        "panel": panel_name,
        "n_rows": int(len(frame)),
        "n_cells": int(frame["cell_id"].nunique()),
        "n_drugs": int(len(ids)),
        "n_folds": int(len(folds)),
        "contrasts": {},
    }
    for key, pred_a, pred_b, display in contrasts:
        lift_point = points[pred_a] - points[pred_b]
        lift_draws = draws[pred_a] - draws[pred_b]
        block = three_panel_median_intervals(
            lift_point,
            lift_draws,
            n_boot=n_boot,
            seed=seed,
            n_compounds_label=n_compounds_label,
        )
        block["display"] = display
        block["pred_a"] = pred_a
        block["pred_b"] = pred_b
        result["contrasts"][key] = block
    return result


def analysis_2_for_panel(
    frame: pd.DataFrame,
    folds: list[int],
    *,
    n_boot: int,
    seed: int,
    panel_name: str,
    pred_ridge: str = "pred_2s_ridge",
    pred_lin: str = "pred_lineage",
    true_col: str = "auc",
) -> tuple[dict[str, Any], pd.Series]:
    cols = [true_col, pred_ridge, pred_lin]
    schemes = {
        "original": frame,
        "all_drug_centring": _center_all_drug(frame, cols),
        "leave_one_drug_out_centring": _center_loo_drug(frame, cols),
    }
    pred_cols = {
        "two_stage_ridge": pred_ridge,
        "lineage_only": pred_lin,
        "observed_auc": true_col,
    }
    notes = {
        "original": (
            "Self-Spearman of observed AUC against itself. Equals 1.0 "
            "whenever a fold has rank variation."
        ),
        "all_drug_centring": "Self-Spearman of all-drug cell-mean-centred AUC against itself.",
        "leave_one_drug_out_centring": (
            "Self-Spearman of leave-one-drug-out cell-mean-centred AUC against itself."
        ),
    }
    scored: dict[str, dict[str, Any]] = {}
    lifts: dict[str, dict[str, Any]] = {}
    medians: dict[str, dict[str, float]] = {}
    series_by_scheme: dict[str, dict[str, pd.Series]] = {}
    for scheme, table in schemes.items():
        LOGGER.info("Analysis 2 panel=%s scheme=%s", panel_name, scheme)
        ids, points, draws = _cell_score_matrix(table, pred_cols, true_col, folds, n_boot, seed)
        series = {name: pd.Series(points[name], index=ids) for name in pred_cols}
        series_by_scheme[scheme] = series
        scored[scheme] = {name: summarize_spearman(ser) for name, ser in series.items()}
        scored[scheme]["observed_auc"]["note"] = notes[scheme]
        delta = points["two_stage_ridge"] - points["lineage_only"]
        cell_draws = draws["two_stage_ridge"] - draws["lineage_only"]
        lifts[scheme] = _lift_with_cell_ci(delta, cell_draws)
        medians[scheme] = {
            "two_stage_ridge": float(np.median(points["two_stage_ridge"])),
            "lineage_only": float(np.median(points["lineage_only"])),
            "observed_auc": float(np.median(points["observed_auc"])),
            "lift_two_stage_ridge_minus_lineage": float(np.median(delta)),
        }

    orig = series_by_scheme["original"]
    allc = series_by_scheme["all_drug_centring"]
    loo = series_by_scheme["leave_one_drug_out_centring"]
    orig_lift = orig["two_stage_ridge"] - orig["lineage_only"]
    all_lift = allc["two_stage_ridge"] - allc["lineage_only"]
    loo_lift = loo["two_stage_ridge"] - loo["lineage_only"]
    loo_vs_all = {
        "median_spearman_two_stage_ridge": (
            medians["leave_one_drug_out_centring"]["two_stage_ridge"]
            - medians["all_drug_centring"]["two_stage_ridge"]
        ),
        "median_spearman_lineage_only": (
            medians["leave_one_drug_out_centring"]["lineage_only"]
            - medians["all_drug_centring"]["lineage_only"]
        ),
        "median_spearman_observed_auc": (
            medians["leave_one_drug_out_centring"]["observed_auc"]
            - medians["all_drug_centring"]["observed_auc"]
        ),
        "median_lift": (
            medians["leave_one_drug_out_centring"]["lift_two_stage_ridge_minus_lineage"]
            - medians["all_drug_centring"]["lift_two_stage_ridge_minus_lineage"]
        ),
        "median_per_drug_lift_difference_loo_minus_all": float((loo_lift - all_lift).median()),
        "median_per_drug_ridge_difference_loo_minus_all": float(
            (loo["two_stage_ridge"] - allc["two_stage_ridge"]).median()
        ),
        "median_per_drug_lift_difference_loo_minus_orig": float((loo_lift - orig_lift).median()),
        "median_per_drug_ridge_difference_loo_minus_orig": float(
            (loo["two_stage_ridge"] - orig["two_stage_ridge"]).median()
        ),
        "max_abs_per_drug_lift_difference_loo_minus_all": float((loo_lift - all_lift).abs().max()),
        "n_drugs": int(len(loo_lift)),
        "note": (
            "Leave-one-drug-out minus all-drug centring. With ~266 compounds the "
            "coupling is a ~1/n effect; the difference is reported, not assumed negligible."
        ),
    }
    report = {
        "panel": panel_name,
        "n_rows": int(len(frame)),
        "n_cells": int(frame["cell_id"].nunique()),
        "n_drugs": int(frame["drug_id"].nunique()),
        "method": {
            "original": "Uncentred fold-averaged within-drug Spearman.",
            "all_drug_centring": (
                "v7 item 4: subtract each cell's mean over all compounds, including d, "
                "then recompute within-drug Spearman."
            ),
            "leave_one_drug_out_centring": (
                "When scoring compound d, subtract each cell's mean predicted and "
                "mean observed value over all compounds except d."
            ),
        },
        "medians": medians,
        "arms": scored,
        "lift_two_stage_ridge_minus_lineage": lifts,
        "loo_minus_all_drug": loo_vs_all,
    }
    return report, loo_lift


def _rank_rows(x: np.ndarray) -> np.ndarray:
    """Average ranks along axis 1. n_boot × n is small for the 72-compound case."""
    return np.vstack([rankdata(row, method="average") for row in x])


def _pearson_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    mask = np.ones(x.shape, dtype=bool)
    return _masked_pearson(x, y, mask)


def _sign_table(g: np.ndarray, c: np.ndarray) -> dict[str, Any]:
    g_pos, g_neg = int((g > 0).sum()), int((g < 0).sum())
    c_pos, c_neg = int((c > 0).sum()), int((c < 0).sum())
    n = int(g.size)
    both_pos = int(((g > 0) & (c > 0)).sum())
    table = np.array(
        [
            [int(((g > 0) & (c > 0)).sum()), int(((g > 0) & (c < 0)).sum())],
            [int(((g < 0) & (c > 0)).sum()), int(((g < 0) & (c < 0)).sum())],
        ],
        dtype=np.int64,
    )
    expected_both_pos = (g_pos * c_pos / n) if n else float("nan")
    oddsratio, p_fisher = fisher_exact(table, alternative="two-sided")
    explained = abs(both_pos - expected_both_pos) < 1.0 and p_fisher > 0.05
    return {
        "n": n,
        "gdsc_positive": g_pos,
        "gdsc_negative": g_neg,
        "ctrp_positive": c_pos,
        "ctrp_negative": c_neg,
        "on_axis": int(((g == 0) | (c == 0)).sum()),
        "quadrants": {
            "gdsc_pos_ctrp_pos": int(table[0, 0]),
            "gdsc_pos_ctrp_neg": int(table[0, 1]),
            "gdsc_neg_ctrp_pos": int(table[1, 0]),
            "gdsc_neg_ctrp_neg": int(table[1, 1]),
        },
        "expected_both_positive_under_independence": float(expected_both_pos),
        "observed_both_positive": both_pos,
        "independence_prediction_formula": "n_gdsc_pos * n_ctrp_pos / n",
        "fisher_exact": {
            "table": table.tolist(),
            "odds_ratio": float(oddsratio),
            "p_two_sided": float(p_fisher),
        },
        "sign_concordance_explained_by_marginals": bool(explained),
        "note": (
            "The quadrant table carries no information beyond the two sign "
            "marginals. Independence predicts n_gdsc_pos × n_ctrp_pos / n "
            "both-positive. A non-significant Fisher exact test on the 2×2 "
            "means the observed concordance is fully explained by the marginals."
            if explained
            else "Fisher exact rejects independence; sign concordance is not fully explained by the marginals."
        ),
    }


def analysis_3_shared(
    gdsc: pd.DataFrame,
    ctrp: pd.DataFrame,
    shared: pd.DataFrame,
    gdsc_loo_lift: pd.Series,
    ctrp_loo_lift: pd.Series,
    gdsc_all_lift: pd.Series,
    ctrp_all_lift: pd.Series,
    v5_detail: pd.DataFrame,
    *,
    n_perm: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    g = shared["lift_gdsc2"].to_numpy(dtype=np.float64)
    c = shared["lift_ctrp"].to_numpy(dtype=np.float64)
    n = int(g.size)
    obs = _spearman_ranks(g, c)
    rng = np.random.RandomState(int(seed))
    rank_g = rankdata(g, method="average")
    rank_c = rankdata(c, method="average")
    perm_idx = np.vstack([rng.permutation(n) for _ in range(n_perm)])
    null = _pearson_rows(
        np.broadcast_to(rank_g, (n_perm, n)),
        rank_c[perm_idx],
    )
    p_two = float((1.0 + np.sum(np.abs(null) >= abs(obs))) / (1.0 + n_perm))

    boot_idx = rng.randint(0, n, size=(n_boot, n))
    g_boot = _rank_rows(g[boot_idx])
    c_boot = _rank_rows(c[boot_idx])
    boot_rho = _pearson_rows(g_boot, c_boot)
    boot_lo, boot_hi = float(np.percentile(boot_rho, 2.5)), float(np.percentile(boot_rho, 97.5))

    def _aligned_rho(gs: pd.Series, cs: pd.Series) -> dict[str, Any]:
        rows = []
        for r in shared.itertuples(index=False):
            gv = gs.get(int(r.gdsc_drug_id))
            cv = cs.get(int(r.ctrp_int_id))
            if gv is None or cv is None or not np.isfinite(gv) or not np.isfinite(cv):
                continue
            rows.append((float(gv), float(cv)))
        arr = np.asarray(rows, dtype=np.float64)
        rho = _spearman_ranks(arr[:, 0], arr[:, 1]) if len(arr) >= 3 else float("nan")
        return {"n": int(len(arr)), "spearman": float(rho)}

    loo_rho = _aligned_rho(gdsc_loo_lift, ctrp_loo_lift)
    all_rho = _aligned_rho(gdsc_all_lift, ctrp_all_lift)

    # Cross-study per-drug Spearman of observed AUC on shared cells, same 72 compounds.
    cross_rows = []
    for r in shared.itertuples(index=False):
        g_block = gdsc.loc[gdsc["drug_id"].eq(int(r.gdsc_drug_id)), ["cell_id", "auc"]]
        c_block = ctrp.loc[ctrp["drug_id"].eq(int(r.ctrp_int_id)), ["cell_id", "auc"]]
        merged = g_block.merge(c_block, on="cell_id", suffixes=("_g", "_c"))
        rho = _spearman_ranks(merged["auc_g"].to_numpy(), merged["auc_c"].to_numpy())
        cross_rows.append(
            {
                "gdsc_drug_id": int(r.gdsc_drug_id),
                "ctrp_int_id": int(r.ctrp_int_id),
                "n_shared_cells": int(len(merged)),
                "spearman": float(rho),
            }
        )
    cross = pd.DataFrame(cross_rows)
    v5 = v5_detail.copy()
    v5["drug_id"] = v5["drug_id"].astype(int)
    v5_on_72 = v5.merge(
        shared[["gdsc_drug_id"]].rename(columns={"gdsc_drug_id": "drug_id"}),
        on="drug_id",
        how="inner",
    )

    return {
        "n_shared": n,
        "lift_spearman_gdsc2_vs_ctrp": float(obs),
        "v9_reported_spearman": 0.38115604153170196,
        "sign_table": _sign_table(g, c),
        "permutation": {
            "n_permutations": int(n_perm),
            "observed": float(obs),
            "null_mean": float(np.mean(null)),
            "null_sd": float(np.std(null, ddof=1)),
            "p_two_sided": p_two,
            "method": (
                "Shuffle the CTRPv2 lift vector against the fixed GDSC2 lift vector. "
                "Spearman is Pearson on precomputed midranks. Two-sided p = "
                "(1 + #{|null| >= |obs|}) / (1 + n_perm)."
            ),
        },
        "compound_bootstrap": {
            "n_draws": int(n_boot),
            "median_of_replicates": float(np.median(boot_rho)),
            "ci_lo": boot_lo,
            "ci_hi": boot_hi,
            "method": "Resample the 72 shared compounds with replacement; re-rank; Spearman.",
        },
        "cell_mean_centred_lifts": {
            "leave_one_drug_out": loo_rho,
            "all_drug": all_rho,
            "note": (
                "Spearman of the Analysis-2 centred 2S-Ridge−lineage lifts on the "
                "same 72 shared compounds."
            ),
        },
        "cross_study_per_drug_spearman_on_these_72": {
            "n": int(len(cross)),
            "median": float(cross["spearman"].median()),
            "q10": float(cross["spearman"].quantile(0.10)),
            "q25": float(cross["spearman"].quantile(0.25)),
            "q75": float(cross["spearman"].quantile(0.75)),
            "q90": float(cross["spearman"].quantile(0.90)),
            "mean": float(cross["spearman"].mean()),
            "min_shared_cells": int(cross["n_shared_cells"].min()),
            "median_shared_cells": float(cross["n_shared_cells"].median()),
            "note": (
                "Median across the 72 v9 shared compounds of the per-drug Spearman "
                "between GDSC2 and CTRPv2 observed AUC on cells present in both. "
                "Not the 67-compound v5_reproducibility reference set."
            ),
            "v5_rho_on_these_72_if_present": {
                "n_matched": int(len(v5_on_72)),
                "median": float(v5_on_72["rho"].median()) if len(v5_on_72) else None,
            },
        },
    }


def run_robustness(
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
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    t0 = datetime.now(timezone.utc)

    prompt1 = verify_prompt1_checksums(root)
    if not prompt1["all_ok"]:
        raise RuntimeError("Prompt 1 checksums failed; halt")
    ctrp_ck = verify_ctrp_checksums(root)
    if not ctrp_ck["all_ok"]:
        raise RuntimeError("CTRP checksums failed; halt")

    gdsc = _load_oof(root / V10_OOF)
    for col in ("pred_2s_ridge", "pred_lineage", "pred_joint_2p", "pred_joint_unpen"):
        if col not in gdsc.columns:
            raise RuntimeError(f"v10 OOF missing {col}")
    v4 = _load_oof(root / V4_OOF)
    merged_check = gdsc.merge(
        v4[["cell_id", "drug_id", "fold", "pred_2s_ridge"]].rename(
            columns={"pred_2s_ridge": "v4_ridge"}
        ),
        on=["cell_id", "drug_id", "fold"],
        how="inner",
    )
    max_abs_v4 = float(
        np.max(np.abs(merged_check["pred_2s_ridge"] - merged_check["v4_ridge"]))
    )
    if max_abs_v4 > 0:
        raise RuntimeError(f"v10 2S-Ridge OOF disagrees with v4: max_abs={max_abs_v4}")

    frozen = _load_oof(root / V8_FROZEN, add_dummy_fold=True)
    ctrp = _load_oof(root / V9_OOF)
    v9_metrics = pd.read_parquet(_require(root / V9_METRICS))
    v9_metrics["drug_id"] = v9_metrics["drug_id"].astype(int)
    shared_raw = json.loads(_require(root / V9_SHARED).read_text(encoding="utf-8"))
    shared = pd.DataFrame(shared_raw["points"])
    shared = shared.merge(
        v9_metrics[["drug_id", "ctrp_drugid"]].rename(columns={"drug_id": "ctrp_int_id"}),
        on="ctrp_drugid",
        how="inner",
    )
    if len(shared) != 72:
        raise RuntimeError(f"Expected 72 shared compounds after CTRP id map, found {len(shared)}")
    v5_detail = pd.read_parquet(_require(root / V5_DETAIL))

    gdsc_folds = sorted(int(f) for f in gdsc["fold"].unique())
    ctrp_folds = sorted(int(f) for f in ctrp["fold"].unique())
    frozen_folds = [0]

    a1_gdsc = analysis_1_for_panel(
        gdsc,
        [
            ("two_stage_ridge_minus_lineage", "pred_2s_ridge", "pred_lineage", "2S-Ridge − lineage-only"),
            ("joint_2p_minus_lineage", "pred_joint_2p", "pred_lineage", "Joint-2P − lineage-only"),
            ("joint_unpen_minus_lineage", "pred_joint_unpen", "pred_lineage", "Joint-Unpen − lineage-only"),
        ],
        gdsc_folds,
        n_boot=n_boot,
        seed=seed,
        panel_name="gdsc2_development",
        n_compounds_label=266,
    )
    a1_frozen = analysis_1_for_panel(
        frozen,
        [
            ("two_stage_ridge_minus_lineage", "pred_2s_ridge", "pred_lineage", "2S-Ridge − lineage-only"),
        ],
        frozen_folds,
        n_boot=n_boot,
        seed=seed,
        panel_name="gdsc2_frozen",
        n_compounds_label=int(frozen["drug_id"].nunique()),
    )
    a1_ctrp = analysis_1_for_panel(
        ctrp,
        [
            ("two_stage_ridge_minus_lineage", "pred_2s_ridge", "pred_lineage", "2S-Ridge − lineage-only"),
        ],
        ctrp_folds,
        n_boot=n_boot,
        seed=seed,
        panel_name="ctrpv2_development",
        n_compounds_label=int(ctrp["drug_id"].nunique()),
    )

    a2_gdsc, gdsc_loo_lift = analysis_2_for_panel(
        gdsc, gdsc_folds, n_boot=n_boot, seed=seed, panel_name="gdsc2_development"
    )
    a2_frozen, _frozen_loo = analysis_2_for_panel(
        frozen, frozen_folds, n_boot=n_boot, seed=seed, panel_name="gdsc2_frozen"
    )
    a2_ctrp, ctrp_loo_lift = analysis_2_for_panel(
        ctrp, ctrp_folds, n_boot=n_boot, seed=seed, panel_name="ctrpv2_development"
    )

    gdsc_all = _center_all_drug(gdsc, ["auc", "pred_2s_ridge", "pred_lineage"])
    ctrp_all = _center_all_drug(ctrp, ["auc", "pred_2s_ridge", "pred_lineage"])
    gdsc_all_lift = _per_drug_scores(gdsc_all, "pred_2s_ridge", "auc", gdsc_folds) - _per_drug_scores(
        gdsc_all, "pred_lineage", "auc", gdsc_folds
    )
    ctrp_all_lift = _per_drug_scores(ctrp_all, "pred_2s_ridge", "auc", ctrp_folds) - _per_drug_scores(
        ctrp_all, "pred_lineage", "auc", ctrp_folds
    )

    a3 = analysis_3_shared(
        gdsc,
        ctrp,
        shared,
        gdsc_loo_lift,
        ctrp_loo_lift,
        gdsc_all_lift,
        ctrp_all_lift,
        v5_detail,
        n_perm=N_PERM,
        n_boot=N_CORR_BOOT,
        seed=seed,
    )

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "no_training": True,
        "frozen_block_refit": False,
        "prior_runs_modified": False,
        "drug_explorer_touched": False,
        "seed": seed,
        "n_bootstrap": n_boot,
        "n_permutations": N_PERM,
        "n_correlation_bootstrap": N_CORR_BOOT,
        "spearman_method": (
            "Pearson on midranks precomputed per (drug, fold). "
            "scipy.stats.spearmanr is not used inside any loop."
        ),
        "sources": {
            "gdsc2_development": str(V10_OOF),
            "gdsc2_development_v4_checked": str(V4_OOF),
            "gdsc2_frozen": str(V8_FROZEN),
            "ctrpv2_development": str(V9_OOF),
            "shared_compounds": str(V9_SHARED),
        },
        "v4_vs_v10_2s_ridge_max_abs": max_abs_v4,
        "analysis_1_compound_and_hierarchical_bootstrap": {
            "gdsc2_development": a1_gdsc,
            "gdsc2_frozen": a1_frozen,
            "ctrpv2_development": a1_ctrp,
            "joint_arms_unavailable_on_frozen_and_ctrp": True,
        },
        "analysis_2_leave_one_drug_out_centring": {
            "gdsc2_development": a2_gdsc,
            "gdsc2_frozen": a2_frozen,
            "ctrpv2_development": a2_ctrp,
        },
        "analysis_3_shared_compound_lift_correlation": a3,
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "ctrp_checksums_ok": ctrp_ck["all_ok"],
        "ctrp_checksums": ctrp_ck,
        "started_utc": t0.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    dest = assert_inside_run_dir(run_dir / "robustness_report.json", run_dir)
    dest.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report
