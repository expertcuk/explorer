"""Negative controls: within-drug AUC shuffle and per-fold random expression.

Writes only under results/runs/<run_id>/. Never writes to
data/processed/fold_transforms/ or other shared processed tables.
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

from drugresp.compare_estimators import _fit_ridge_drugs
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import per_drug_fold_averaged_spearman, summarize_spearman
from drugresp.features import (
    _fit_one_fold,
    list_fold_ids,
    load_fold_transform,
    save_fold_transform,
)
from drugresp.io_load import load_development_pairs, load_partition
from drugresp.lineage_unpenalized import _lift_block, _share_ge
from drugresp.models_perdrug import hash_directory
from drugresp.two_stage_full import _alpha_block, _fit_two_stage_arm, _summarize

LOGGER = logging.getLogger(__name__)

SHUFFLE_RUN = "v4_shuffle"
RANDOM_RUN = "v4_random_features"
SHUFFLE_HALT_ARM_ABS = 0.05
SHUFFLE_HALT_LIFT = 0.03


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _shared_fold_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["processed"]) / "fold_transforms"


def verify_prompt1_checksums(root: Path) -> dict[str, Any]:
    imm = json.loads((root / "results" / "immutable_checksums.json").read_text(encoding="utf-8"))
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
    keys = {
        "seed": 42,
        "partition.frozen_fraction": 0.15,
        "partition.n_folds": 5,
        "evaluation.min_auc_iqr": 0.015321,
    }
    payload = json.dumps(imm["config_keys"], sort_keys=True, separators=(",", ":")).encode()
    keys_ok = keys == imm["config_keys"] and hashlib.sha256(payload).hexdigest() == imm[
        "config_keys_sha256"
    ]
    return {"all_ok": bool(all_ok and keys_ok), "files": files, "config_keys_ok": keys_ok}


def shuffle_auc_within_drug(response: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Permute auc within each drug. Not a global permutation."""
    if "auc" not in response.columns or "drug_id" not in response.columns:
        raise RuntimeError("response table must have drug_id and auc")
    out = response.copy()
    rng = np.random.RandomState(int(seed))
    for drug_id in sorted(int(d) for d in out["drug_id"].unique()):
        mask = out["drug_id"].astype(int).eq(drug_id)
        vals = out.loc[mask, "auc"].to_numpy(dtype=np.float64)
        out.loc[mask, "auc"] = rng.permutation(vals)
    return out


def _development_pairs_from_response(resp: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    part = load_partition(cfg)
    frozen = set(part.loc[part["split"].eq("frozen"), "cell_id"].astype(str))
    resp = resp.loc[~resp["cell_id"].astype(str).isin(frozen)].copy()
    resp["cell_id"] = resp["cell_id"].astype(str)
    dev = part.loc[
        part["split"].eq("development"),
        ["cell_id", "fold", "collapsed_lineage"],
    ].copy()
    dev["cell_id"] = dev["cell_id"].astype(str)
    out = resp.merge(dev, on="cell_id", how="inner")
    if out["fold"].isna().any():
        raise RuntimeError("Development pairs missing fold assignment")
    out["fold"] = out["fold"].astype(int)
    return out


def _read_expression_readonly(cfg: dict[str, Any]) -> pd.DataFrame:
    path = Path(cfg["paths"]["processed"]) / "expression_development.parquet"
    df = pd.read_parquet(_require(path))
    df.index = df.index.astype(str)
    return df


def regenerate_fold_transforms(cfg: dict[str, Any], run_dir: Path) -> Path:
    """Refit residualization, gene selection, and scaling into the run directory."""
    dest = assert_inside_run_dir(run_dir / "fold_transforms", run_dir)
    shared = _shared_fold_dir(cfg).resolve()
    if dest.resolve() == shared:
        raise RuntimeError("Refusing to write control transforms to the shared fold_transforms path")
    dest.mkdir(parents=True, exist_ok=True)

    processed = Path(cfg["paths"]["processed"])
    collapse_map = json.loads((processed / "collapse_map.json").read_text(encoding="utf-8"))
    part = load_partition(cfg)
    pairs = load_development_pairs(cfg)
    cell_meta = (
        pairs[["cell_id", "fold", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .reset_index(drop=True)
    )
    raw_lineage = part.set_index(part["cell_id"].astype(str))["lineage"].astype(str)
    cell_meta["collapsed_lineage"] = (
        cell_meta["cell_id"].astype(str).map(raw_lineage).map(collapse_map).fillna("Other")
    )
    lineage_levels = sorted(cell_meta["collapsed_lineage"].astype(str).unique())
    expr = _read_expression_readonly(cfg)
    missing = set(cell_meta["cell_id"].astype(str)) - set(expr.index.astype(str))
    if missing:
        LOGGER.warning("Dropping %d cells with no expression row", len(missing))
        cell_meta = cell_meta.loc[~cell_meta["cell_id"].astype(str).isin(missing)]
    top_k = int(cfg["features"]["top_k_genes"])
    folds = sorted(int(f) for f in cell_meta["fold"].unique())
    summaries = []
    for fold in folds:
        tf = _fit_one_fold(fold, expr, cell_meta, lineage_levels, top_k)
        path = save_fold_transform(tf, dest)
        if not path.resolve().is_relative_to(run_dir.resolve()):
            raise RuntimeError(f"Transform write escaped run dir: {path}")
        summaries.append(
            {
                "fold": fold,
                "n_train_cells": int(len(tf.train_cell_ids)),
                "n_test_cells": int(len(tf.test_cell_ids)),
                "n_genes": int(len(tf.gene_index)),
                "path": str(path),
            }
        )
    meta = {
        "lineage_levels": lineage_levels,
        "top_k_genes": top_k,
        "n_folds": len(folds),
        "n_development_cells": int(len(cell_meta)),
        "n_genes_total": int(expr.shape[1]),
        "folds": summaries,
        "written_under": str(dest),
    }
    (dest / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %d fold transforms under %s", len(folds), dest)
    return dest


def _random_x_for_folds(
    cfg: dict[str, Any],
    tdir: Path,
    run_dir: Path,
    seed: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """One random residualized-expression matrix per fold, comparable scale."""
    expr = _read_expression_readonly(cfg)
    pairs = load_development_pairs(cfg)
    cell_lineage = (
        pairs[["cell_id", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .set_index("cell_id")["collapsed_lineage"]
        .astype(str)
    )
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for fold in list_fold_ids(tdir):
        tf = load_fold_transform(tdir, fold)
        train_ids = [str(c) for c in tf.train_cell_ids]
        test_ids = [str(c) for c in tf.test_cell_ids]
        X_train_real = tf.transform_cells(expr, train_ids, cell_lineage)
        X_test_real = tf.transform_cells(expr, test_ids, cell_lineage)
        rng = np.random.RandomState(int(seed) + 10007 * (int(fold) + 1))
        mu = X_train_real.mean(axis=0)
        sd = X_train_real.std(axis=0)
        sd = np.where(sd == 0.0, 1.0, sd)
        X_train = rng.normal(size=X_train_real.shape) * sd + mu
        X_test = rng.normal(size=X_test_real.shape) * sd + mu
        audit = assert_inside_run_dir(tdir / f"random_X_fold_{int(fold)}.npz", run_dir)
        np.savez_compressed(
            audit,
            fold=np.int32(fold),
            seed=np.int64(int(seed) + 10007 * (int(fold) + 1)),
            X_train=X_train.astype(np.float32),
            X_test=X_test.astype(np.float32),
            train_mean=mu,
            train_std=sd,
        )
        out[int(fold)] = (X_train, X_test)
        LOGGER.info(
            "Random features fold %d: train=%s test=%s",
            fold,
            X_train.shape,
            X_test.shape,
        )
    return out


def _shuffle_leakage_note(report: dict[str, Any]) -> str | None:
    reasons = []
    for arm in ("lineage_only", "two_stage_ridge", "two_stage_en"):
        med = float(report[arm]["median"])
        if abs(med) > SHUFFLE_HALT_ARM_ABS:
            reasons.append(f"{arm} median={med:.4f} is not near 0")
    for key in (
        "lift_two_stage_ridge_minus_lineage",
        "lift_two_stage_en_minus_lineage",
    ):
        med = float(report[key]["median"])
        if med > SHUFFLE_HALT_LIFT:
            reasons.append(f"{key} median={med:.4f} is materially positive")
    return "; ".join(reasons) if reasons else None


def run_negative_control(
    cfg: dict[str, Any] | None = None,
    *,
    run_id: str,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    if run_id not in {SHUFFLE_RUN, RANDOM_RUN}:
        raise ValueError(f"run_id must be {SHUFFLE_RUN!r} or {RANDOM_RUN!r}, got {run_id!r}")
    mode = "shuffle" if run_id == SHUFFLE_RUN else "random_features"
    cfg = cfg or load_config()
    if run_dir is None:
        run_dir = create_run_dir(cfg, run_id)
    run_dir = Path(run_dir)
    root = Path(cfg["_root"])
    seed = int(cfg["seed"])
    if seed != 42:
        raise RuntimeError(f"Expected seed 42, got {seed}")

    shared = _shared_fold_dir(cfg)
    shared_hash_before = hash_directory(shared)
    prompt1_before = verify_prompt1_checksums(root)
    if not prompt1_before["all_ok"]:
        raise RuntimeError("Prompt-1 checksums already mismatched before the control run")

    inclusion = json.loads((Path(cfg["paths"]["results"]) / "inclusion.json").read_text(encoding="utf-8"))
    included = [int(x) for x in inclusion["included_drug_ids"]]
    if len(included) != 266:
        raise RuntimeError(f"Expected 266 included drugs, found {len(included)}")

    response_path = Path(cfg["paths"]["processed"]) / "response_long.parquet"
    response = pd.read_parquet(_require(response_path))

    t0 = datetime.now(timezone.utc)
    if mode == "shuffle":
        shuffled = shuffle_auc_within_drug(response, seed)
        shuffled_path = assert_inside_run_dir(run_dir / "shuffled_response_long.parquet", run_dir)
        shuffled.to_parquet(shuffled_path, index=False)
        pairs = _development_pairs_from_response(shuffled, cfg)
        x_by_fold = None
        LOGGER.info("Shuffled auc within each drug; seed=%d n_rows=%d", seed, len(shuffled))
    else:
        pairs = _development_pairs_from_response(response, cfg)
        x_by_fold = None
        LOGGER.info("Random-features control uses unshuffled auc")

    tdir = regenerate_fold_transforms(cfg, run_dir)
    if mode == "random_features":
        x_by_fold = _random_x_for_folds(cfg, tdir, run_dir, seed)

    t_lin0 = datetime.now(timezone.utc)
    lin_arm = _fit_ridge_drugs(
        cfg,
        included,
        run_dir=run_dir,
        output_prefix="lineage_only",
        feature_mode="lineage_only",
        pairs=pairs,
        tdir=tdir,
    )
    t_lin1 = datetime.now(timezone.utc)
    ridge_arm = _fit_two_stage_arm(
        cfg,
        included,
        run_dir=run_dir,
        stage2="ridge",
        output_prefix="two_stage_ridge",
        pairs=pairs,
        tdir=tdir,
        x_by_fold=x_by_fold,
    )
    t_ridge1 = datetime.now(timezone.utc)
    en_arm = _fit_two_stage_arm(
        cfg,
        included,
        run_dir=run_dir,
        stage2="enet",
        output_prefix="two_stage_en",
        pairs=pairs,
        tdir=tdir,
        x_by_fold=x_by_fold,
    )
    t_en1 = datetime.now(timezone.utc)

    shared_hash_after = hash_directory(shared)
    if shared_hash_before != shared_hash_after:
        raise RuntimeError("Shared data/processed/fold_transforms SHA256 changed; halt")
    prompt1_after = verify_prompt1_checksums(root)
    if not prompt1_after["all_ok"]:
        raise RuntimeError("Prompt-1 checksums changed during the control run")

    lin = lin_arm["oof"].rename(columns={"pred_ridge": "pred_lineage"})
    ts_r = ridge_arm["oof"]
    ts_e = en_arm["oof"]
    merged = (
        lin[["cell_id", "drug_id", "fold", "auc", "pred_lineage"]]
        .merge(
            ts_r[["cell_id", "drug_id", "fold", "pred_2s_ridge"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            ts_e[["cell_id", "drug_id", "fold", "pred_2s_en"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
    )
    if merged.empty:
        raise RuntimeError("No overlapping OOF rows across control arms")
    missing = set(included) - set(merged["drug_id"].astype(int))
    if missing:
        raise RuntimeError(f"Missing drugs after merge: {sorted(missing)[:20]}")

    lin_sc = per_drug_fold_averaged_spearman(merged, "pred_lineage")
    rd_sc = per_drug_fold_averaged_spearman(merged, "pred_2s_ridge")
    en_sc = per_drug_fold_averaged_spearman(merged, "pred_2s_en")
    per_drug = (
        lin_sc[["drug_id", "spearman", "n_folds", "n_rows"]]
        .rename(columns={"spearman": "spearman_lineage"})
        .merge(rd_sc[["drug_id", "spearman"]].rename(columns={"spearman": "spearman_two_stage_ridge"}), on="drug_id")
        .merge(en_sc[["drug_id", "spearman"]].rename(columns={"spearman": "spearman_two_stage_en"}), on="drug_id")
    )
    per_drug["two_stage_ridge_minus_lineage"] = (
        per_drug["spearman_two_stage_ridge"] - per_drug["spearman_lineage"]
    )
    per_drug["two_stage_en_minus_lineage"] = (
        per_drug["spearman_two_stage_en"] - per_drug["spearman_lineage"]
    )

    thresholds = [0.2, 0.3]
    en_meta = en_arm["meta"]
    n_intercept = int((en_meta["n_nonzero"] == 0).sum())
    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "mode": mode,
        "seed": seed,
        "rng": "numpy.random.RandomState",
        "n_drugs": int(len(per_drug)),
        "n_fits_lineage": int(lin_arm["n_fits"]),
        "n_fits_ridge": int(ridge_arm["n_fits"]),
        "n_fits_en": int(en_arm["n_fits"]),
        "n_skip_lineage": int(lin_arm["n_skip"]),
        "n_skip_ridge": int(ridge_arm["n_skip"]),
        "n_skip_en": int(en_arm["n_skip"]),
        "shared_fold_transforms_unchanged": True,
        "prompt1_checksums_ok": True,
        "fold_transforms_dir": str(tdir),
        "wall_seconds": {
            "transforms": (t_lin0 - t0).total_seconds(),
            "lineage_only": (t_lin1 - t_lin0).total_seconds(),
            "two_stage_ridge": (t_ridge1 - t_lin1).total_seconds(),
            "two_stage_en": (t_en1 - t_ridge1).total_seconds(),
            "total": (t_en1 - t0).total_seconds(),
        },
        "lineage_only": _summarize("lineage_only", per_drug["spearman_lineage"], thresholds),
        "two_stage_ridge": _summarize(
            "two_stage_ridge", per_drug["spearman_two_stage_ridge"], thresholds
        ),
        "two_stage_en": _summarize("two_stage_en", per_drug["spearman_two_stage_en"], thresholds),
        "lift_two_stage_ridge_minus_lineage": _lift_block(
            per_drug["two_stage_ridge_minus_lineage"].to_numpy()
        ),
        "lift_two_stage_en_minus_lineage": _lift_block(
            per_drug["two_stage_en_minus_lineage"].to_numpy()
        ),
        "two_stage_en_stage2_intercept_only": {
            "n_fits": int(len(en_meta)),
            "n_intercept_only": n_intercept,
            "intercept_only_fraction": float(n_intercept / len(en_meta)) if len(en_meta) else float("nan"),
        },
        "two_stage_ridge_stage2_alpha": _alpha_block(ridge_arm["meta"], ridge_arm["alphas"]),
        "note": (
            "Within-drug AUC permutation, then residualization/gene selection/scaling "
            "and all three arms refit under the existing fold structure."
            if mode == "shuffle"
            else (
                "Residualized expression replaced by a random matrix of identical "
                "shape and train-fold scale, generated once per fold. Lineage one-hot unchanged."
            )
        ),
    }
    if mode == "shuffle":
        leak = _shuffle_leakage_note(report)
        if leak:
            report["shuffle_halt_reason"] = leak

    per_drug.drop(columns=["fold_scores"], errors="ignore").to_parquet(
        assert_inside_run_dir(run_dir / "per_drug_metrics.parquet", run_dir), index=False
    )
    merged.to_parquet(
        assert_inside_run_dir(run_dir / "oof_predictions.parquet", run_dir), index=False
    )
    dest = assert_inside_run_dir(run_dir / "negative_controls.json", run_dir)
    dest.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report
