"""CTRP penalty-structure replication (v14) and single-use frozen eval (v15).

Writes only under results/runs/<run_id>/. Reuses data/processed/ctrp/fold_transforms/.
Does not touch GDSC2 artifacts, the GDSC2 frozen block, or the Drug Explorer.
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
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from drugresp.compare_estimators import _fit_one_ridge_fold, _ridge_alphas
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.ctrp_replication import CTRP_PROCESSED, development_pairs
from drugresp.evaluate import per_drug_fold_averaged_spearman, summarize_spearman
from drugresp.features import (
    lineage_design_for_cells,
    list_fold_ids,
    load_fold_transform,
    save_fold_transform,
)
from drugresp.frozen_final import fit_development_transform, per_drug_spearman
from drugresp.io_load import load_expression_matrix
from drugresp.joint_penalty import (
    LAMBDA_GRID,
    _fit_joint_2p_one,
    _fit_joint_unpen_one,
    _jsonable,
    _lambda_report,
)
from drugresp.lineage_unpenalized import _lift_block, _share_ge
from drugresp.models_perdrug import _physical_core_count, _pin_blas_threads, hash_directory
from drugresp.negative_controls import verify_prompt1_checksums
from drugresp.resampling_audit import (
    MIN_CELLS,
    N_BOOT_C,
    _attach_groups,
    _cell_and_compound_intervals,
    two_way_interval,
)
from drugresp.robustness import verify_ctrp_checksums

LOGGER = logging.getLogger(__name__)

CTRP_TF = Path("data/processed/ctrp/fold_transforms")
V9_OOF = Path("results/runs/v9_ctrp_replication/oof_predictions.parquet")
V4_REPORT = Path("results/runs/v4_two_stage_full/two_stage_full_report.json")
V8_REPORT = Path("results/runs/v8_frozen_final/frozen_final_report.json")
V10_REPORT = Path("results/runs/v10_joint_penalty/joint_penalty_report.json")
V9_REPORT = Path("results/runs/v9_ctrp_replication/ctrp_replication_report.json")
EXPECTED_N_FITS = 483 * 5
MIN_FROZEN_CELLS = 20
THRESHOLDS = [0.2, 0.3]


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _hashes_equal(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    ka = sorted((r["path"], r["sha256"], int(r["size_bytes"])) for r in a)
    kb = sorted((r["path"], r["sha256"], int(r["size_bytes"])) for r in b)
    return ka == kb


def _halt(msg: str) -> None:
    raise RuntimeError(f"HALT: {msg}")


def _arm_block(name: str, spearman: pd.Series) -> dict[str, Any]:
    return {
        "name": name,
        **summarize_spearman(spearman),
        "share_spearman_ge": _share_ge(spearman, THRESHOLDS),
    }


def _assert_zero(name: str, spearman: pd.Series) -> None:
    arr = pd.to_numeric(spearman, errors="coerce").to_numpy(dtype=np.float64)
    if not np.allclose(arr, 0.0, atol=0.0, rtol=0.0) or float(np.median(arr)) != 0.0:
        _halt(
            f"{name} must read exactly 0.000; median={float(np.median(arr))!r} "
            f"all_zero={bool(np.allclose(arr, 0.0))}"
        )


def _three_intervals(
    frame: pd.DataFrame,
    pred_a: str,
    pred_b: str,
    folds: list[int],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    _ids, points, cell_ci, compound_ci, _nested = _cell_and_compound_intervals(
        frame, pred_a, pred_b, folds, n_boot, seed
    )
    two = two_way_interval(
        frame, pred_a, pred_b, folds, n_boot=n_boot, seed=seed, use_exact=False
    )
    lift = _lift_block(points)
    return {
        **lift,
        "intervals": {
            "cell_line": cell_ci,
            "compound": compound_ci,
            "two_way": two,
        },
        "primary": "two_way",
        "widths": {
            "cell_line": cell_ci["width"],
            "compound": compound_ci["width"],
            "two_way": two["width"],
        },
        "excludes_zero": {
            "cell_line": cell_ci["excludes_zero"],
            "compound": compound_ci["excludes_zero"],
            "two_way": two["excludes_zero"],
        },
    }


def _tasks(
    pairs: pd.DataFrame,
    fold: int,
    wanted: list[int],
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
    for drug_id in wanted:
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


def _run_arm_tasks(
    name: str,
    worker,
    tasks: list,
    extra_kwargs: dict[str, Any],
    n_jobs: int,
    fold: int,
) -> tuple[list[pd.DataFrame], list[dict[str, Any]], int, int]:
    oof_rows: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []
    n_fit = 0
    n_skip = 0
    raw = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(worker)(*args, **extra_kwargs)
        for args in tqdm(tasks, desc=f"{name} fold {fold}", leave=False)
    )
    for rec in raw:
        if rec.get("skipped"):
            n_skip += 1
            continue
        n_fit += 1
        oof_rows.append(rec["pred"])
        if rec.get("meta") is not None:
            meta_rows.append(rec["meta"])
    return oof_rows, meta_rows, n_fit, n_skip


def _expr_ridge_worker(
    drug_id, fold, Dtr, Xtr, ytr, Dte, Xte, cells, yte, names, alphas, inner_cv
):
    X_train = np.hstack([Xtr, Dtr])
    X_test = np.hstack([Xte, Dte])
    rec = _fit_one_ridge_fold(
        drug_id, fold, X_train, ytr, X_test, cells, yte, names, alphas, inner_cv, persist_top_k=None
    )
    if rec.get("skipped"):
        return rec
    rec["pred"] = rec["pred"].rename(columns={"pred_ridge": "pred_expr_ridge"})
    return rec


def _shared_std_worker(
    drug_id, fold, Dtr, Xtr, ytr, Dte, Xte, cells, yte, names, alphas, inner_cv
):
    rec = _fit_one_ridge_fold(
        drug_id, fold, Xtr, ytr, Xte, cells, yte, names, alphas, inner_cv, persist_top_k=None
    )
    if rec.get("skipped"):
        return rec
    rec["pred"] = rec["pred"].rename(columns={"pred_ridge": "pred_shared_std"})
    return rec


def run_ctrp_penalty(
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
    inner_cv = int(cfg["models"]["enet_inner_cv"])
    n_jobs = _physical_core_count()
    _pin_blas_threads()

    prompt1 = verify_prompt1_checksums(root)
    if not prompt1["all_ok"]:
        _halt("Prompt 1 checksum mismatch")
    ctrp_ck = verify_ctrp_checksums(root)
    if not ctrp_ck["all_ok"]:
        _halt("CTRP checksum mismatch")

    tdir = root / CTRP_TF
    tf_before = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_before.json").write_text(
        json.dumps(tf_before, indent=2), encoding="utf-8"
    )

    inclusion = json.loads(_require(root / CTRP_PROCESSED / "inclusion.json").read_text(encoding="utf-8"))
    wanted = [int(x) for x in inclusion["included_drug_ids"]]
    if len(wanted) != 483:
        _halt(f"Expected 483 included CTRP drugs, found {len(wanted)}")

    pairs = development_pairs(cfg)
    pairs = pairs.loc[pairs["drug_id"].astype(int).isin(set(wanted))].copy()
    pairs["cell_id"] = pairs["cell_id"].astype(str)
    expr = pd.read_parquet(root / CTRP_PROCESSED / "expression_development.parquet")
    expr.index = expr.index.astype(str)
    cell_lineage = (
        pairs[["cell_id", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .set_index("cell_id")["collapsed_lineage"]
        .astype(str)
    )
    alphas = _ridge_alphas(cfg)
    lam_grid = np.asarray(LAMBDA_GRID, dtype=np.float64)
    folds = list_fold_ids(tdir)
    if sorted(folds) != [0, 1, 2, 3, 4]:
        _halt(f"Expected folds 0-4, found {folds}")

    buckets: dict[str, dict[str, Any]] = {
        "expr_ridge": {"oof": [], "meta": [], "n_fit": 0, "n_skip": 0, "wall": 0.0},
        "shared_std": {"oof": [], "meta": [], "n_fit": 0, "n_skip": 0, "wall": 0.0},
        "joint_2p": {"oof": [], "meta": [], "n_fit": 0, "n_skip": 0, "wall": 0.0},
        "joint_unpen": {"oof": [], "meta": [], "n_fit": 0, "n_skip": 0, "wall": 0.0},
    }

    LOGGER.info(
        "v14 single-pass over %d folds; sharing residualised X and lineage D; "
        "Joint-2P SVD-Woodbury grid; n_jobs=%d n_drugs=%d",
        len(folds),
        n_jobs,
        len(wanted),
    )
    for fold in folds:
        tf = load_fold_transform(tdir, fold)
        train_ids = [str(c) for c in tf.train_cell_ids]
        test_ids = [str(c) for c in tf.test_cell_ids]
        D_train = lineage_design_for_cells(train_ids, cell_lineage, tf.lineage_levels)
        D_test = lineage_design_for_cells(test_ids, cell_lineage, tf.lineage_levels)
        X_train = tf.transform_cells(expr, train_ids, cell_lineage)
        X_test = tf.transform_cells(expr, test_ids, cell_lineage)
        scaler = StandardScaler(with_mean=True, with_std=True)
        D_train_s = scaler.fit_transform(D_train)
        D_test_s = scaler.transform(D_test)
        names_shared = [str(g) for g in tf.selected_gene_names] + [
            f"lineage::{lev}" for lev in tf.lineage_levels
        ]
        tasks_raw, skip_empty = _tasks(
            pairs, fold, wanted, train_ids, test_ids, D_train, X_train, D_test, X_test
        )
        tasks_std, _ = _tasks(
            pairs, fold, wanted, train_ids, test_ids, D_train_s, X_train, D_test_s, X_test
        )
        # expression-ridge uses raw D stacked with X; tasks_raw already has (D, X)
        joint_tasks = [
            (did, fold, Dtr, Xtr, ytr, Dte, Xte, cells, yte)
            for did, Dtr, Xtr, ytr, Dte, Xte, cells, yte in tasks_raw
        ]
        expr_tasks = joint_tasks
        std_tasks = [
            (
                did,
                fold,
                np.hstack([Xtr, Dtr]),
                ytr,
                np.hstack([Xte, Dte]),
                cells,
                yte,
            )
            for did, Dtr, Xtr, ytr, Dte, Xte, cells, yte in tasks_std
        ]

        t_arm = time.perf_counter()
        oof, meta, n_fit, n_skip = _run_arm_tasks(
            "expr_ridge",
            _expr_ridge_worker,
            expr_tasks,
            {"names": names_shared, "alphas": alphas, "inner_cv": inner_cv},
            n_jobs,
            fold,
        )
        buckets["expr_ridge"]["oof"].extend(oof)
        buckets["expr_ridge"]["meta"].extend(meta)
        buckets["expr_ridge"]["n_fit"] += n_fit
        buckets["expr_ridge"]["n_skip"] += n_skip + skip_empty
        buckets["expr_ridge"]["wall"] += time.perf_counter() - t_arm

        t_arm = time.perf_counter()
        raw_std = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_fit_one_ridge_fold)(
                did, fold, Xtr, ytr, Xte, cells, yte, names_shared, alphas, inner_cv, None
            )
            for did, _fold, Xtr, ytr, Xte, cells, yte in tqdm(
                std_tasks, desc=f"shared_std fold {fold}", leave=False
            )
        )
        n_fit = n_skip = 0
        for rec in raw_std:
            if rec.get("skipped"):
                n_skip += 1
                continue
            n_fit += 1
            buckets["shared_std"]["oof"].append(
                rec["pred"].rename(columns={"pred_ridge": "pred_shared_std"})
            )
            buckets["shared_std"]["meta"].append(rec["meta"])
        buckets["shared_std"]["n_fit"] += n_fit
        buckets["shared_std"]["n_skip"] += n_skip + skip_empty
        buckets["shared_std"]["wall"] += time.perf_counter() - t_arm

        t_arm = time.perf_counter()
        oof, meta, n_fit, n_skip = _run_arm_tasks(
            "joint_2p",
            _fit_joint_2p_one,
            joint_tasks,
            {"lam_d_grid": lam_grid, "lam_x_grid": lam_grid, "inner_cv": inner_cv},
            n_jobs,
            fold,
        )
        buckets["joint_2p"]["oof"].extend(oof)
        buckets["joint_2p"]["meta"].extend(meta)
        buckets["joint_2p"]["n_fit"] += n_fit
        buckets["joint_2p"]["n_skip"] += n_skip + skip_empty
        buckets["joint_2p"]["wall"] += time.perf_counter() - t_arm

        t_arm = time.perf_counter()
        oof, meta, n_fit, n_skip = _run_arm_tasks(
            "joint_unpen",
            _fit_joint_unpen_one,
            joint_tasks,
            {"lam_x_grid": lam_grid, "inner_cv": inner_cv},
            n_jobs,
            fold,
        )
        buckets["joint_unpen"]["oof"].extend(oof)
        buckets["joint_unpen"]["meta"].extend(meta)
        buckets["joint_unpen"]["n_fit"] += n_fit
        buckets["joint_unpen"]["n_skip"] += n_skip + skip_empty
        buckets["joint_unpen"]["wall"] += time.perf_counter() - t_arm

        LOGGER.info(
            "fold %d expr_ridge=%d shared_std=%d joint_2p=%d joint_unpen=%d",
            fold,
            buckets["expr_ridge"]["n_fit"],
            buckets["shared_std"]["n_fit"],
            buckets["joint_2p"]["n_fit"],
            buckets["joint_unpen"]["n_fit"],
        )

    tf_after = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_after.json").write_text(
        json.dumps(tf_after, indent=2), encoding="utf-8"
    )
    if not _hashes_equal(tf_before, tf_after):
        _halt("data/processed/ctrp/fold_transforms/ SHA256 changed")

    for name, bucket in buckets.items():
        if int(bucket["n_fit"]) != EXPECTED_N_FITS:
            _halt(
                f"{name} completed {bucket['n_fit']} fits, expected {EXPECTED_N_FITS}"
            )
        oof = pd.concat(bucket["oof"], ignore_index=True)
        meta = pd.DataFrame(bucket["meta"])
        oof.to_parquet(assert_inside_run_dir(run_dir / f"{name}_oof.parquet", run_dir), index=False)
        meta.to_parquet(
            assert_inside_run_dir(run_dir / f"{name}_fit_meta.parquet", run_dir), index=False
        )
        bucket["oof_df"] = oof
        bucket["meta_df"] = meta
        LOGGER.info("%s: %d fits, %.1f s", name, bucket["n_fit"], bucket["wall"])

    v9 = pd.read_parquet(_require(root / V9_OOF))
    for frame in (v9, buckets["expr_ridge"]["oof_df"], buckets["shared_std"]["oof_df"],
                  buckets["joint_2p"]["oof_df"], buckets["joint_unpen"]["oof_df"]):
        frame["cell_id"] = frame["cell_id"].astype(str)
        frame["drug_id"] = frame["drug_id"].astype(int)
        frame["fold"] = frame["fold"].astype(int)

    merged = (
        buckets["joint_2p"]["oof_df"][["cell_id", "drug_id", "fold", "auc", "pred_joint_2p"]]
        .merge(
            buckets["joint_unpen"]["oof_df"][["cell_id", "drug_id", "fold", "pred_joint_unpen"]],
            on=["cell_id", "drug_id", "fold"],
        )
        .merge(
            buckets["expr_ridge"]["oof_df"][["cell_id", "drug_id", "fold", "pred_expr_ridge"]],
            on=["cell_id", "drug_id", "fold"],
        )
        .merge(
            buckets["shared_std"]["oof_df"][["cell_id", "drug_id", "fold", "pred_shared_std"]],
            on=["cell_id", "drug_id", "fold"],
        )
        .merge(
            v9[
                [
                    "cell_id",
                    "drug_id",
                    "fold",
                    "pred_lineage",
                    "pred_2s_ridge",
                    "pred_2s_en",
                    "pred_b0",
                    "pred_b1",
                    "pred_b3",
                ]
            ],
            on=["cell_id", "drug_id", "fold"],
        )
    )
    if merged.empty:
        _halt("No overlapping OOF rows")

    score_cols = {
        "b0": "pred_b0",
        "b1": "pred_b1",
        "b3": "pred_b3",
        "lineage_only": "pred_lineage",
        "two_stage_ridge": "pred_2s_ridge",
        "two_stage_en": "pred_2s_en",
        "expression_ridge": "pred_expr_ridge",
        "shared_std": "pred_shared_std",
        "joint_2p": "pred_joint_2p",
        "joint_unpen": "pred_joint_unpen",
    }
    scores = {name: per_drug_fold_averaged_spearman(merged, col) for name, col in score_cols.items()}
    _assert_zero("B0", scores["b0"]["spearman"])
    _assert_zero("B1", scores["b1"]["spearman"])

    per_drug = scores["joint_2p"][["drug_id", "n_folds", "n_rows"]].copy()
    for name, sc in scores.items():
        per_drug = per_drug.merge(
            sc[["drug_id", "spearman"]].rename(columns={"spearman": f"spearman_{name}"}),
            on="drug_id",
        )
    for name in score_cols:
        if name == "lineage_only":
            continue
        per_drug[f"{name}_minus_lineage"] = (
            per_drug[f"spearman_{name}"] - per_drug["spearman_lineage_only"]
        )
    per_drug["joint_2p_minus_two_stage_ridge"] = (
        per_drug["spearman_joint_2p"] - per_drug["spearman_two_stage_ridge"]
    )

    part = pd.read_parquet(root / CTRP_PROCESSED / "partition.parquet")
    merged_g = _attach_groups(merged, part)
    folds_int = sorted(int(f) for f in merged_g["fold"].unique())
    lifts = {}
    for name, pred in (
        ("expression_ridge", "pred_expr_ridge"),
        ("shared_std", "pred_shared_std"),
        ("joint_2p", "pred_joint_2p"),
        ("joint_unpen", "pred_joint_unpen"),
        ("two_stage_ridge", "pred_2s_ridge"),
        ("two_stage_en", "pred_2s_en"),
        ("b3", "pred_b3"),
    ):
        LOGGER.info("v14 lift intervals %s", name)
        lifts[name] = _three_intervals(
            merged_g, pred, "pred_lineage", folds_int, n_boot, seed
        )
    j2p_vs_2s = _three_intervals(
        merged_g, "pred_joint_2p", "pred_2s_ridge", folds_int, n_boot, seed
    )

    gdsc2_order = _gdsc2_arm_medians(root)
    ctrp_order = {name: float(sc["spearman"].median()) for name, sc in scores.items()}

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "trained_on": "CTRP development folds; 483 included compounds",
        "elastic_net_fitted": False,
        "elastic_net_note": (
            "Shared elastic net was not fit. It does not bear on the "
            "penalty-structure contrast and costs roughly as much as the four new arms combined."
        ),
        "efficiency": {
            "single_pass_over_folds": True,
            "shared_residualised_expression_and_lineage_design": True,
            "joint_2p_svd_woodbury_schur": True,
            "grid_refit_at_each_point": False,
        },
        "seed": seed,
        "n_bootstrap": n_boot,
        "n_drugs": int(per_drug["drug_id"].nunique()),
        "n_rows": int(len(merged)),
        "n_fits_expected": EXPECTED_N_FITS,
        "n_fits": {k: int(v["n_fit"]) for k, v in buckets.items()},
        "wall_clock_seconds": {k: float(v["wall"]) for k, v in buckets.items()},
        "ctrp_fold_transforms_unchanged": True,
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "ctrp_checksums_ok": ctrp_ck["all_ok"],
        "ctrp_checksums": ctrp_ck,
        "arms": {name: _arm_block(name, sc["spearman"]) for name, sc in scores.items()},
        "lift_over_lineage_only": lifts,
        "lift_joint_2p_minus_two_stage_ridge": j2p_vs_2s,
        "joint_2p_lambda": _lambda_report(buckets["joint_2p"]["meta_df"], lam_grid),
        "arm_ordering_side_by_side": {
            "gdsc2_development": gdsc2_order,
            "ctrp_development": ctrp_order,
            "gdsc2_order": sorted(gdsc2_order, key=gdsc2_order.get, reverse=True),
            "ctrp_order": sorted(ctrp_order, key=ctrp_order.get, reverse=True),
        },
        "prior_arms_read_not_refit": {
            "lineage_only": str(V9_OOF),
            "two_stage_ridge": str(V9_OOF),
            "two_stage_en": str(V9_OOF),
            "b3": str(V9_OOF),
        },
        "started_utc": t0.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    merged.to_parquet(assert_inside_run_dir(run_dir / "oof_predictions.parquet", run_dir), index=False)
    per_drug.to_parquet(assert_inside_run_dir(run_dir / "per_drug_metrics.parquet", run_dir), index=False)
    dest = assert_inside_run_dir(run_dir / "ctrp_penalty_report.json", run_dir)
    dest.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report


def _gdsc2_arm_medians(root: Path) -> dict[str, float]:
    v4 = json.loads(_require(root / V4_REPORT).read_text(encoding="utf-8"))
    v10 = json.loads(_require(root / V10_REPORT).read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for key, path in (
        ("lineage_only", ["arms", "lineage_only", "median"]),
        ("two_stage_ridge", ["arms", "two_stage_ridge", "median"]),
        ("two_stage_en", ["arms", "two_stage_en", "median"]),
    ):
        cur: Any = v4
        try:
            for p in path:
                cur = cur[p]
            out[key] = float(cur)
        except (KeyError, TypeError):
            pass
    # v4 may nest differently
    if "lineage_only" not in out and "lineage_only" in v4:
        out["lineage_only"] = float(v4["lineage_only"]["median"])
        out["two_stage_ridge"] = float(v4["two_stage_ridge"]["median"])
        out["two_stage_en"] = float(v4["two_stage_en"]["median"])
    for name in ("expression_ridge", "joint_2p", "joint_unpen", "shared_std", "elastic_net"):
        if name in v10.get("arms", {}):
            out[name] = float(v10["arms"][name]["median"])
    return out


def run_ctrp_frozen(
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
    inner_cv = int(cfg["models"]["enet_inner_cv"])
    n_jobs = _physical_core_count()
    _pin_blas_threads()

    prompt1 = verify_prompt1_checksums(root)
    if not prompt1["all_ok"]:
        _halt("Prompt 1 checksum mismatch")
    ctrp_ck = verify_ctrp_checksums(root)
    if not ctrp_ck["all_ok"]:
        _halt("CTRP checksum mismatch")
    tdir = root / CTRP_TF
    tf_before = hash_directory(tdir)

    inclusion = json.loads(_require(root / CTRP_PROCESSED / "inclusion.json").read_text(encoding="utf-8"))
    included = [int(x) for x in inclusion["included_drug_ids"]]
    part = pd.read_parquet(root / CTRP_PROCESSED / "partition.parquet")
    resp = pd.read_parquet(root / CTRP_PROCESSED / "response_long.parquet")
    part["cell_id"] = part["cell_id"].astype(str)
    resp["cell_id"] = resp["cell_id"].astype(str)
    resp["drug_id"] = resp["drug_id"].astype(int)
    frozen_ids = set(part.loc[part["split"].eq("frozen"), "cell_id"])
    dev_ids = set(part.loc[part["split"].eq("development"), "cell_id"])
    frozen_resp = resp.loc[resp["cell_id"].isin(frozen_ids) & resp["drug_id"].isin(included)].copy()
    frozen_resp = frozen_resp.merge(
        part.loc[part["split"].eq("frozen"), ["cell_id", "collapsed_lineage", "patient_group_id"]],
        on="cell_id",
        how="left",
    )
    n_per = frozen_resp.groupby("drug_id")["cell_id"].nunique()
    excluded = sorted(int(d) for d in included if int(n_per.get(d, 0)) < MIN_FROZEN_CELLS)
    evaluated = [int(d) for d in included if int(n_per.get(d, 0)) >= MIN_FROZEN_CELLS]
    if MIN_FROZEN_CELLS != 20:
        _halt("Frozen inclusion rule is not the pre-registered n>=20")
    LOGGER.info(
        "CTRP frozen inclusion n>=%d: %d evaluated, %d excluded of %d included",
        MIN_FROZEN_CELLS,
        len(evaluated),
        len(excluded),
        len(included),
    )

    dev_pairs = development_pairs(cfg)
    dev_pairs = dev_pairs.loc[dev_pairs["drug_id"].isin(included)].copy()
    if set(dev_pairs["cell_id"].astype(str)) & frozen_ids:
        _halt("Development pairs leaked frozen cells")

    expr_dev = pd.read_parquet(root / CTRP_PROCESSED / "expression_development.parquet")
    expr_dev.index = expr_dev.index.astype(str)
    LOGGER.info("Loading full expression for frozen cells")
    expr_full = load_expression_matrix(cfg)
    expr_full.index = expr_full.index.astype(str)
    if list(expr_full.columns) != list(expr_dev.columns):
        _halt("Frozen expression gene columns do not match development")
    frz_cells = sorted(set(frozen_resp["cell_id"]))
    missing_expr = [c for c in frz_cells if c not in expr_full.index]
    if missing_expr:
        LOGGER.warning("Dropping %d frozen cells without expression", len(missing_expr))
        frozen_resp = frozen_resp.loc[~frozen_resp["cell_id"].isin(missing_expr)].copy()
    expr_frozen = expr_full.loc[sorted(set(frozen_resp["cell_id"]))]

    dev_cells = sorted(set(dev_pairs["cell_id"].astype(str)) & set(expr_dev.index))
    dev_pairs = dev_pairs.loc[dev_pairs["cell_id"].astype(str).isin(dev_cells)].copy()
    cell_lin_dev = (
        dev_pairs[["cell_id", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .set_index("cell_id")["collapsed_lineage"]
        .astype(str)
    )
    lineage_levels = sorted(cell_lin_dev.unique())
    tf_dir = assert_inside_run_dir(run_dir / "transforms", run_dir)
    tf_dir.mkdir(parents=True, exist_ok=True)
    tf = fit_development_transform(
        expr_dev, dev_cells, cell_lin_dev, lineage_levels, int(cfg["features"]["top_k_genes"])
    )
    save_fold_transform(tf, tf_dir)
    src_npz = tf_dir / "fold_-1.npz"
    dest_npz = tf_dir / "development.npz"
    if src_npz.exists():
        src_npz.replace(dest_npz)
    (tf_dir / "meta.json").write_text(
        json.dumps(
            {
                "fit_on": "all CTRP development cells with expression",
                "n_development_cells": int(len(dev_cells)),
                "n_genes": int(len(tf.gene_index)),
                "lineage_levels": lineage_levels,
                "top_k_genes": int(cfg["features"]["top_k_genes"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tf_after = hash_directory(tdir)
    if not _hashes_equal(tf_before, tf_after):
        _halt("data/processed/ctrp/fold_transforms/ SHA256 changed during frozen run")

    cell_lin_frz = (
        frozen_resp[["cell_id", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .set_index("cell_id")["collapsed_lineage"]
        .astype(str)
    )
    collapsed = pd.concat([cell_lin_dev, cell_lin_frz])
    collapsed = collapsed[~collapsed.index.duplicated(keep="first")].astype(str)
    D_dev = lineage_design_for_cells(dev_cells, collapsed, lineage_levels)
    X_dev = tf.transform_cells(expr_dev, dev_cells, collapsed)
    frz_ordered = sorted(set(frozen_resp["cell_id"]))
    D_frz = lineage_design_for_cells(frz_ordered, collapsed, lineage_levels)
    X_frz = tf.transform_cells(expr_frozen, frz_ordered, collapsed)
    scaler = StandardScaler(with_mean=True, with_std=True)
    # Shared-Std not in frozen arms. Expression-ridge uses raw D.
    dev_pos = {c: i for i, c in enumerate(dev_cells)}
    frz_pos = {c: i for i, c in enumerate(frz_ordered)}
    names = [str(g) for g in tf.selected_gene_names] + [f"lineage::{lev}" for lev in lineage_levels]
    alphas = _ridge_alphas(cfg)
    lam_grid = np.asarray(LAMBDA_GRID, dtype=np.float64)

    global_mean = float(dev_pairs["auc"].mean())
    drug_means = dev_pairs.groupby("drug_id")["auc"].mean().to_dict()

    tasks = []
    for drug_id in evaluated:
        tr = dev_pairs.loc[dev_pairs["drug_id"].eq(drug_id)]
        te = frozen_resp.loc[frozen_resp["drug_id"].eq(drug_id)]
        tr = tr.loc[tr["cell_id"].astype(str).isin(dev_pos)]
        te = te.loc[te["cell_id"].astype(str).isin(frz_pos)]
        if tr.empty or te.empty:
            continue
        tr_idx = [dev_pos[str(c)] for c in tr["cell_id"].astype(str)]
        te_idx = [frz_pos[str(c)] for c in te["cell_id"].astype(str)]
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

    def _lineage_worker(did, Dtr, Xtr, ytr, Dte, Xte, cells, yte):
        rec = _fit_one_ridge_fold(
            did, 0, Dtr, ytr, Dte, cells, yte,
            [f"lineage::{lev}" for lev in lineage_levels],
            alphas, inner_cv, None,
        )
        if rec.get("skipped"):
            return rec
        rec["pred"] = rec["pred"].rename(columns={"pred_ridge": "pred_lineage"})
        rec["pred"] = rec["pred"].drop(columns=["fold"], errors="ignore")
        return rec

    def _expr_worker(did, Dtr, Xtr, ytr, Dte, Xte, cells, yte):
        rec = _fit_one_ridge_fold(
            did, 0, np.hstack([Xtr, Dtr]), ytr, np.hstack([Xte, Dte]), cells, yte,
            names, alphas, inner_cv, None,
        )
        if rec.get("skipped"):
            return rec
        rec["pred"] = rec["pred"].rename(columns={"pred_ridge": "pred_expr_ridge"})
        rec["pred"] = rec["pred"].drop(columns=["fold"], errors="ignore")
        return rec

    walls: dict[str, float] = {}
    preds: dict[str, pd.DataFrame] = {}
    metas: dict[str, pd.DataFrame] = {}

    def _collect(name, worker, extra=None):
        t_arm = time.perf_counter()
        extra = extra or {}
        raw = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(worker)(did, Dtr, Xtr, ytr, Dte, Xte, cells, yte, **extra)
            if extra
            else delayed(worker)(did, Dtr, Xtr, ytr, Dte, Xte, cells, yte)
            for did, Dtr, Xtr, ytr, Dte, Xte, cells, yte in tqdm(tasks, desc=name, leave=False)
        )
        oof_rows, meta_rows, n_fit = [], [], 0
        for rec in raw:
            if rec.get("skipped"):
                continue
            n_fit += 1
            oof_rows.append(rec["pred"])
            if rec.get("meta") is not None:
                meta_rows.append(rec["meta"])
        walls[name] = time.perf_counter() - t_arm
        if n_fit != len(evaluated):
            _halt(f"{name} completed {n_fit} frozen fits, expected {len(evaluated)}")
        oof = pd.concat(oof_rows, ignore_index=True)
        preds[name] = oof
        metas[name] = pd.DataFrame(meta_rows)
        LOGGER.info("frozen %s: %d fits, %.1f s", name, n_fit, walls[name])

    _collect("lineage_only", _lineage_worker)
    _collect("expression_ridge", _expr_worker)

    t_arm = time.perf_counter()
    raw = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_joint_unpen_one)(
            did, 0, Dtr, Xtr, ytr, Dte, Xte, cells, yte, lam_grid, inner_cv
        )
        for did, Dtr, Xtr, ytr, Dte, Xte, cells, yte in tqdm(tasks, desc="joint_unpen", leave=False)
    )
    oof_rows, meta_rows, n_fit = [], [], 0
    for rec in raw:
        if rec.get("skipped"):
            continue
        n_fit += 1
        pred = rec["pred"].drop(columns=["fold"], errors="ignore")
        oof_rows.append(pred)
        meta_rows.append(rec["meta"])
    walls["joint_unpen"] = time.perf_counter() - t_arm
    if n_fit != len(evaluated):
        _halt(f"joint_unpen completed {n_fit} frozen fits, expected {len(evaluated)}")
    preds["joint_unpen"] = pd.concat(oof_rows, ignore_index=True)
    metas["joint_unpen"] = pd.DataFrame(meta_rows)
    LOGGER.info("frozen joint_unpen: %d fits, %.1f s", n_fit, walls["joint_unpen"])

    t_arm = time.perf_counter()
    raw = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_joint_2p_one)(
            did, 0, Dtr, Xtr, ytr, Dte, Xte, cells, yte, lam_grid, lam_grid, inner_cv
        )
        for did, Dtr, Xtr, ytr, Dte, Xte, cells, yte in tqdm(tasks, desc="joint_2p", leave=False)
    )
    oof_rows, meta_rows, n_fit = [], [], 0
    for rec in raw:
        if rec.get("skipped"):
            continue
        n_fit += 1
        pred = rec["pred"].drop(columns=["fold"], errors="ignore")
        oof_rows.append(pred)
        meta_rows.append(rec["meta"])
    walls["joint_2p"] = time.perf_counter() - t_arm
    if n_fit != len(evaluated):
        _halt(f"joint_2p completed {n_fit} frozen fits, expected {len(evaluated)}")
    preds["joint_2p"] = pd.concat(oof_rows, ignore_index=True)
    metas["joint_2p"] = pd.DataFrame(meta_rows)
    LOGGER.info("frozen joint_2p: %d fits, %.1f s", n_fit, walls["joint_2p"])

    base = frozen_resp.loc[frozen_resp["drug_id"].isin(evaluated), ["cell_id", "drug_id", "auc"]].copy()
    base["pred_b0"] = global_mean
    base["pred_b1"] = base["drug_id"].map(drug_means).astype(float).fillna(global_mean)
    merged = base.merge(
        preds["lineage_only"][["cell_id", "drug_id", "pred_lineage"]],
        on=["cell_id", "drug_id"],
    ).merge(
        preds["expression_ridge"][["cell_id", "drug_id", "pred_expr_ridge"]],
        on=["cell_id", "drug_id"],
    ).merge(
        preds["joint_unpen"][["cell_id", "drug_id", "pred_joint_unpen"]],
        on=["cell_id", "drug_id"],
    ).merge(
        preds["joint_2p"][["cell_id", "drug_id", "pred_joint_2p"]],
        on=["cell_id", "drug_id"],
    )
    merged["fold"] = 0
    score_cols = {
        "b0": "pred_b0",
        "b1": "pred_b1",
        "lineage_only": "pred_lineage",
        "expression_ridge": "pred_expr_ridge",
        "joint_unpen": "pred_joint_unpen",
        "joint_2p": "pred_joint_2p",
    }
    scores = {name: per_drug_spearman(merged, col) for name, col in score_cols.items()}
    _assert_zero("B0", scores["b0"])
    _assert_zero("B1", scores["b1"])

    per_drug = pd.DataFrame({"drug_id": scores["lineage_only"].index.astype(int)})
    for name, s in scores.items():
        per_drug[f"spearman_{name}"] = per_drug["drug_id"].map(s)
    per_drug["n_frozen_cell_lines"] = per_drug["drug_id"].map(
        merged.groupby("drug_id")["cell_id"].nunique()
    )
    per_drug["joint_unpen_minus_lineage"] = (
        per_drug["spearman_joint_unpen"] - per_drug["spearman_lineage_only"]
    )
    per_drug["expression_ridge_minus_lineage"] = (
        per_drug["spearman_expression_ridge"] - per_drug["spearman_lineage_only"]
    )
    per_drug["joint_2p_minus_lineage"] = (
        per_drug["spearman_joint_2p"] - per_drug["spearman_lineage_only"]
    )

    merged_g = _attach_groups(merged, part)
    lifts = {}
    for key, pa, pb in (
        ("joint_unpen_minus_lineage", "pred_joint_unpen", "pred_lineage"),
        ("expression_ridge_minus_lineage", "pred_expr_ridge", "pred_lineage"),
        ("joint_2p_minus_lineage", "pred_joint_2p", "pred_lineage"),
    ):
        lifts[key] = _three_intervals(merged_g, pa, pb, [0], n_boot, seed)

    ju = lifts["joint_unpen_minus_lineage"]
    er = lifts["expression_ridge_minus_lineage"]
    pred_shared_held = bool(er["median"] < 0 and er["excludes_zero"]["two_way"])
    pred_unpen_held = bool(ju["median"] > 0 and ju["excludes_zero"]["two_way"])

    side = _frozen_side_by_side(root, scores, per_drug)

    excluded_detail = [
        {"drug_id": int(d), "n_frozen_cell_lines": int(n_per.get(d, 0))} for d in excluded
    ]
    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "single_use": True,
        "trained_on": "full CTRP development set, no outer folds",
        "evaluated_on": "CTRP frozen cell-line block",
        "metric": (
            "Single within-drug Spearman per compound (no fold average). "
            "Zero-variance predictions score 0.0 and are retained."
        ),
        "min_frozen_cell_lines": MIN_FROZEN_CELLS,
        "n_included_compounds": int(len(included)),
        "n_drugs_evaluated": int(len(evaluated)),
        "n_drugs_excluded_n_frozen_lt_20": int(len(excluded)),
        "excluded_drugs": excluded_detail,
        "n_frozen_cell_lines": int(merged["cell_id"].nunique()),
        "n_frozen_rows": int(len(merged)),
        "preregistration": "PREREGISTRATION_ctrp_frozen.md",
        "preregistration_commit": "1b4aa1b0c75e72c2a8781cabab82ab6ed134c890",
        "seed": seed,
        "n_bootstrap": n_boot,
        "inner_cv": inner_cv,
        "ridge_alphas": "numpy.logspace(-2, 9, 60)",
        "joint_2p_grid": "30 x 30 over logspace(-2, 9, 30)",
        "k_genes": int(cfg["features"]["top_k_genes"]),
        "ctrp_fold_transforms_unchanged": True,
        "transforms_written_to": str(tf_dir),
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "ctrp_checksums_ok": ctrp_ck["all_ok"],
        "ctrp_checksums": ctrp_ck,
        "arms": {name: _arm_block(name, s) for name, s in scores.items()},
        "pre_registered_lifts": {
            "joint_unpen_minus_lineage": ju,
            "expression_ridge_minus_lineage": er,
        },
        "secondary_lift_joint_2p_minus_lineage": lifts["joint_2p_minus_lineage"],
        "directional_predictions": {
            "shared_penalty_negative_two_way_excludes_zero": {
                "held": pred_shared_held,
                "median": er["median"],
                "two_way": er["intervals"]["two_way"],
                "statement": (
                    "HELD"
                    if pred_shared_held
                    else "FAILED PREDICTION: shared-penalty lift was not negative with two-way interval excluding zero"
                ),
            },
            "separate_penalty_positive_two_way_excludes_zero": {
                "held": pred_unpen_held,
                "median": ju["median"],
                "two_way": ju["intervals"]["two_way"],
                "statement": (
                    "HELD"
                    if pred_unpen_held
                    else "FAILED PREDICTION: separate-penalty lift was not positive with two-way interval excluding zero"
                ),
            },
        },
        "side_by_side": side,
        "wall_clock_seconds": walls,
        "started_utc": t0.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    merged.to_parquet(
        assert_inside_run_dir(run_dir / "frozen_predictions.parquet", run_dir), index=False
    )
    per_drug.to_parquet(
        assert_inside_run_dir(run_dir / "per_drug_metrics.parquet", run_dir), index=False
    )
    for name, meta in metas.items():
        if not meta.empty:
            meta.to_parquet(
                assert_inside_run_dir(run_dir / f"{name}_fit_meta.parquet", run_dir), index=False
            )
    dest = assert_inside_run_dir(run_dir / "ctrp_frozen_report.json", run_dir)
    dest.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report


def _frozen_side_by_side(root: Path, frozen_scores: dict[str, pd.Series], per_drug: pd.DataFrame) -> dict[str, Any]:
    v4 = json.loads(_require(root / V4_REPORT).read_text(encoding="utf-8"))
    v8 = json.loads(_require(root / V8_REPORT).read_text(encoding="utf-8"))
    v9 = json.loads(_require(root / V9_REPORT).read_text(encoding="utf-8"))
    v10 = json.loads(_require(root / V10_REPORT).read_text(encoding="utf-8"))

    def _med(report, *keys, default=None):
        cur: Any = report
        try:
            for k in keys:
                cur = cur[k]
            return float(cur)
        except (KeyError, TypeError):
            return default

    gdsc_dev = {
        "lineage_only": _med(v4, "lineage_only", "median") or _med(v4, "arms", "lineage_only", "median"),
        "two_stage_ridge": _med(v4, "two_stage_ridge", "median") or _med(v4, "arms", "two_stage_ridge", "median"),
        "expression_ridge": _med(v10, "arms", "expression_ridge", "median"),
        "joint_2p": _med(v10, "arms", "joint_2p", "median"),
        "joint_unpen": _med(v10, "arms", "joint_unpen", "median"),
    }
    gdsc_frz = {
        "n_drugs": int(v8.get("n_drugs_evaluated", 254)),
        "lineage_only": _med(v8, "lineage_only", "median"),
        "two_stage_ridge": _med(v8, "two_stage_ridge", "median"),
        "lift_2s_ridge_minus_lineage": _med(v8, "lift_two_stage_ridge_minus_lineage", "median"),
    }
    ctrp_dev = {}
    if "arms" in v9:
        for k in ("lineage_only", "two_stage_ridge", "two_stage_en", "b3"):
            if k in v9["arms"]:
                ctrp_dev[k] = float(v9["arms"][k]["median"])
    else:
        for k in ("lineage_only", "two_stage_ridge", "two_stage_en", "b3"):
            if k in v9:
                ctrp_dev[k] = float(v9[k]["median"])
    ctrp_frz = {name: float(s.median()) for name, s in frozen_scores.items()}
    ctrp_frz["n_drugs"] = int(len(per_drug))
    return {
        "gdsc2_development": gdsc_dev,
        "gdsc2_frozen_n_ge_20": gdsc_frz,
        "ctrp_development": ctrp_dev,
        "ctrp_frozen": ctrp_frz,
        "note": "GDSC2 frozen uses the pre-registered n>=20 rule (254 compounds).",
    }


def run_ctrp_penalty_then_frozen(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    LOGGER.info("Starting v14_ctrp_penalty")
    v14 = run_ctrp_penalty(cfg, run_id="v14_ctrp_penalty")
    prompt1 = verify_prompt1_checksums(Path(cfg["_root"]))
    ctrp_ck = verify_ctrp_checksums(Path(cfg["_root"]))
    if not prompt1["all_ok"]:
        _halt("Prompt 1 checksum mismatch after v14")
    if not ctrp_ck["all_ok"]:
        _halt("CTRP checksum mismatch after v14")
    LOGGER.info("v14 complete; checksums ok; starting v15_ctrp_frozen")
    v15 = run_ctrp_frozen(cfg, run_id="v15_ctrp_frozen")
    return {"v14": v14, "v15": v15}
