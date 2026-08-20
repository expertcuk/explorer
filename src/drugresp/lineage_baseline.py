"""Block 4b: per-drug lineage-only ridge baseline. Writes only under results/runs/<run_id>/."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drugresp.compare_estimators import _fit_ridge_drugs
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import (
    fold_spearman,
    load_drug_annotations,
    per_drug_fold_averaged_spearman,
    summarize_spearman,
)
from drugresp.features import fold_transform_dir
from drugresp.models_perdrug import hash_directory

LOGGER = logging.getLogger(__name__)

V2_ENET = Path("results/runs/v2_full/enet_oof.parquet")
V2_RIDGE = Path("results/runs/v2_full/ridge_oof.parquet")
V2_OOF = Path("results/runs/v2_full/oof_predictions.parquet")


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _share_ge(rho: pd.Series, thresholds: list[float]) -> dict[str, float]:
    arr = pd.to_numeric(rho, errors="coerce").to_numpy(dtype=np.float64)
    return {str(t): float(np.mean(arr >= float(t))) for t in thresholds}


def _summarize(name: str, spearman: pd.Series, thresholds: list[float]) -> dict[str, Any]:
    return {"name": name, **summarize_spearman(spearman), "share_spearman_ge": _share_ge(spearman, thresholds)}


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


def _fold_avg_one_drug(block: pd.DataFrame, pred_col: str, folds: list[int]) -> float:
    scores = [
        fold_spearman(
            block.loc[block["fold"].eq(f), "auc"].to_numpy(),
            block.loc[block["fold"].eq(f), pred_col].to_numpy(),
        )
        for f in folds
    ]
    return float(np.mean(scores))


def paired_cell_bootstrap(
    frame: pd.DataFrame,
    pred_a: str,
    pred_b: str,
    *,
    n_boot: int,
    seed: int,
    folds: list[int],
) -> pd.DataFrame:
    """Per-drug paired bootstrap of Spearman_A − Spearman_B.

    Cell lines are resampled with replacement. Both arms are scored on that
    same resample; intervals are not the difference of separately bootstrapped
    correlations.
    """
    rows = []
    for drug_id, block in frame.groupby("drug_id"):
        block = block.reset_index(drop=True)
        cells = block["cell_id"].astype(str).to_numpy()
        # one row per cell for a given drug
        rng = np.random.RandomState(int(seed) + int(drug_id))
        n = len(block)
        lifts = np.empty(n_boot, dtype=np.float64)
        auc = block["auc"].to_numpy(dtype=np.float64)
        fold = block["fold"].to_numpy()
        a = block[pred_a].to_numpy(dtype=np.float64)
        b = block[pred_b].to_numpy(dtype=np.float64)
        for i in range(n_boot):
            idx = rng.randint(0, n, n)
            sub = pd.DataFrame(
                {"auc": auc[idx], "fold": fold[idx], pred_a: a[idx], pred_b: b[idx]}
            )
            sa = _fold_avg_one_drug(sub, pred_a, folds)
            sb = _fold_avg_one_drug(sub, pred_b, folds)
            lifts[i] = sa - sb
        rows.append(
            {
                "drug_id": int(drug_id),
                "n_cells": int(pd.unique(cells).size),
                "lift_point": _fold_avg_one_drug(block, pred_a, folds)
                - _fold_avg_one_drug(block, pred_b, folds),
                "ci_lo": float(np.percentile(lifts, 2.5)),
                "ci_hi": float(np.percentile(lifts, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def _ci_summary(boot: pd.DataFrame) -> dict[str, Any]:
    excl_pos = (boot["ci_lo"] > 0).mean()
    excl_neg = (boot["ci_hi"] < 0).mean()
    cross = ((boot["ci_lo"] <= 0) & (boot["ci_hi"] >= 0)).mean()
    return {
        "n_drugs": int(len(boot)),
        "share_ci_entirely_positive": float(excl_pos),
        "share_ci_entirely_negative": float(excl_neg),
        "share_ci_crosses_zero": float(cross),
        "median_ci_lo": float(boot["ci_lo"].median()),
        "median_ci_hi": float(boot["ci_hi"].median()),
    }


def run_lineage_baseline(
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

    enet_path = _require(root / V2_ENET)
    ridge_path = _require(root / V2_RIDGE)
    v2_oof_path = _require(root / V2_OOF)
    inclusion_path = _require(results / "inclusion.json")
    tdir = _require(fold_transform_dir(cfg))
    _require(root / "data" / "interim" / "response_long_annotated.parquet")

    inclusion = json.loads(inclusion_path.read_text(encoding="utf-8"))
    included = [int(x) for x in inclusion["included_drug_ids"]]
    if len(included) != 266:
        raise RuntimeError(f"Expected 266 included drugs, found {len(included)}")

    fold_hash_before = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_before.json").write_text(
        json.dumps(fold_hash_before, indent=2), encoding="utf-8"
    )

    t0 = datetime.now(timezone.utc)
    fit = _fit_ridge_drugs(
        cfg,
        included,
        run_dir=run_dir,
        output_prefix="lineage_only",
        feature_mode="lineage_only",
    )
    t1 = datetime.now(timezone.utc)

    fold_hash_after = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_after.json").write_text(
        json.dumps(fold_hash_after, indent=2), encoding="utf-8"
    )
    if fold_hash_before != fold_hash_after:
        raise RuntimeError("fold_transforms SHA256 changed during the run; halt")

    lin_oof = fit["oof"].rename(columns={"pred_ridge": "pred_lineage"})
    enet_oof = pd.read_parquet(enet_path)
    expr_oof = pd.read_parquet(ridge_path)
    v2 = pd.read_parquet(v2_oof_path)

    merged = (
        lin_oof[["cell_id", "drug_id", "fold", "auc", "pred_lineage"]]
        .merge(
            enet_oof[["cell_id", "drug_id", "fold", "pred_enet"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            expr_oof[["cell_id", "drug_id", "fold", "pred_ridge"]],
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
        raise RuntimeError("No overlapping OOF rows between lineage-only and v2_full arms")

    lin_sc = per_drug_fold_averaged_spearman(merged, "pred_lineage")
    en_sc = per_drug_fold_averaged_spearman(merged, "pred_enet")
    rd_sc = per_drug_fold_averaged_spearman(merged, "pred_ridge")
    b3_sc = per_drug_fold_averaged_spearman(merged, "pred_b3")

    per_drug = (
        lin_sc[["drug_id", "spearman", "n_folds", "n_rows"]]
        .rename(columns={"spearman": "spearman_lineage", "n_folds": "n_folds", "n_rows": "n_rows"})
        .merge(en_sc[["drug_id", "spearman"]].rename(columns={"spearman": "spearman_enet"}), on="drug_id")
        .merge(rd_sc[["drug_id", "spearman"]].rename(columns={"spearman": "spearman_ridge"}), on="drug_id")
        .merge(b3_sc[["drug_id", "spearman"]].rename(columns={"spearman": "spearman_b3"}), on="drug_id")
    )
    per_drug["ridge_minus_lineage"] = per_drug["spearman_ridge"] - per_drug["spearman_lineage"]
    per_drug["enet_minus_lineage"] = per_drug["spearman_enet"] - per_drug["spearman_lineage"]
    per_drug["lineage_minus_b3"] = per_drug["spearman_lineage"] - per_drug["spearman_b3"]

    anno = load_drug_annotations(cfg)
    if not anno.empty:
        per_drug = per_drug.merge(
            anno[["drug_id", "drug_name", "target_pathway"]], on="drug_id", how="left"
        )

    folds = sorted(int(f) for f in merged["fold"].unique())
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    seed = int(cfg["seed"])
    LOGGER.info("Paired cell bootstrap n_boot=%d seed=%d (shared cell draws)", n_boot, seed)
    t_boot0 = datetime.now(timezone.utc)
    # Same seed + drug_id => identical cell draws for both lifts.
    boot_ridge = paired_cell_bootstrap(
        merged, "pred_ridge", "pred_lineage", n_boot=n_boot, seed=seed, folds=folds
    )
    boot_enet = paired_cell_bootstrap(
        merged, "pred_enet", "pred_lineage", n_boot=n_boot, seed=seed, folds=folds
    )
    t_boot1 = datetime.now(timezone.utc)

    boot = boot_ridge.rename(
        columns={"lift_point": "ridge_minus_lineage", "ci_lo": "ridge_ci_lo", "ci_hi": "ridge_ci_hi"}
    ).merge(
        boot_enet.rename(
            columns={"lift_point": "enet_minus_lineage", "ci_lo": "enet_ci_lo", "ci_hi": "enet_ci_hi"}
        )[["drug_id", "enet_minus_lineage", "enet_ci_lo", "enet_ci_hi"]],
        on="drug_id",
    )
    per_drug = per_drug.merge(
        boot[["drug_id", "ridge_ci_lo", "ridge_ci_hi", "enet_ci_lo", "enet_ci_hi"]],
        on="drug_id",
        how="left",
    )

    pathway_rows = []
    if "target_pathway" in per_drug.columns:
        for pathway, block in per_drug.groupby("target_pathway", dropna=False):
            if len(block) < 10:
                continue
            pathway_rows.append(
                {
                    "target_pathway": str(pathway),
                    "n_drugs": int(len(block)),
                    "median_lineage": float(block["spearman_lineage"].median()),
                    "median_enet": float(block["spearman_enet"].median()),
                    "median_ridge": float(block["spearman_ridge"].median()),
                    "median_ridge_minus_lineage": float(block["ridge_minus_lineage"].median()),
                    "median_enet_minus_lineage": float(block["enet_minus_lineage"].median()),
                }
            )
    pathway_df = pd.DataFrame(pathway_rows)
    if not pathway_df.empty:
        pathway_df = pathway_df.sort_values(["n_drugs", "target_pathway"], ascending=[False, True])

    thresholds = [0.2, 0.3]
    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "started_utc": t0.isoformat(),
        "finished_utc": t1.isoformat(),
        "wall_seconds": {
            "lineage_only_fit": (t1 - t0).total_seconds(),
            "bootstrap": (t_boot1 - t_boot0).total_seconds(),
        },
        "n_drugs": int(len(per_drug)),
        "n_fits": int(fit["n_fits"]),
        "fold_transforms_unchanged": True,
        "read_not_refit": {
            "elastic_net": str(enet_path),
            "ridge_expression": str(ridge_path),
            "b3": str(v2_oof_path),
        },
        "lineage_only": _summarize("lineage_only", per_drug["spearman_lineage"], thresholds),
        "elastic_net": _summarize("elastic_net", per_drug["spearman_enet"], thresholds),
        "ridge_expression": _summarize("ridge_expression", per_drug["spearman_ridge"], thresholds),
        "b3": _summarize("b3", per_drug["spearman_b3"], thresholds),
        "lift_ridge_minus_lineage": {
            **_lift_block(per_drug["ridge_minus_lineage"].to_numpy()),
            "bootstrap": _ci_summary(
                boot_ridge.rename(columns={"ci_lo": "ci_lo", "ci_hi": "ci_hi"})
            ),
        },
        "lift_enet_minus_lineage": {
            **_lift_block(per_drug["enet_minus_lineage"].to_numpy()),
            "bootstrap": _ci_summary(boot_enet),
        },
        "lineage_versus_b3": {
            **_lift_block(per_drug["lineage_minus_b3"].to_numpy()),
            "note": (
                "Positive means the per-drug lineage-only ridge beats global B3 "
                "(drug+lineage additive) under the corrected metric."
            ),
        },
        "by_target_pathway_n_ge_10": pathway_df.to_dict(orient="records") if not pathway_df.empty else [],
        "n_bootstrap": n_boot,
        "bootstrap_seed": seed,
        "bootstrap_note": (
            "Per drug, cell lines resampled with replacement. Both arms scored on "
            "that shared resample, then differenced. EN and ridge lifts use the "
            "same cell draws (seed + drug_id)."
        ),
    }

    assert_inside_run_dir(run_dir / "lineage_only_oof.parquet", run_dir)
    lin_oof.to_parquet(run_dir / "lineage_only_oof.parquet", index=False)
    per_drug.drop(columns=["fold_scores"], errors="ignore").to_parquet(
        assert_inside_run_dir(run_dir / "per_drug_metrics.parquet", run_dir), index=False
    )
    boot.to_parquet(
        assert_inside_run_dir(run_dir / "paired_bootstrap.parquet", run_dir), index=False
    )
    if not pathway_df.empty:
        pathway_df.to_parquet(
            assert_inside_run_dir(run_dir / "pathway_stratified.parquet", run_dir), index=False
        )
    merged.to_parquet(
        assert_inside_run_dir(run_dir / "oof_predictions.parquet", run_dir), index=False
    )
    report_path = assert_inside_run_dir(run_dir / "lineage_baseline_report.json", run_dir)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", report_path)
    return report
