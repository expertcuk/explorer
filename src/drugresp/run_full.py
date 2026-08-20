"""Full 266-drug pass of elastic net and ridge. Writes only under results/runs/<run_id>/."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drugresp.compare_estimators import _fit_ridge_drugs, _ridge_alphas
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import (
    load_drug_annotations,
    per_drug_fold_averaged_spearman,
    summarize_spearman,
)
from drugresp.features import fold_transform_dir
from drugresp.models_perdrug import _percentile, hash_directory, run_perdrug_enet

LOGGER = logging.getLogger(__name__)


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _share_ge(rho: pd.Series, thresholds: list[float]) -> dict[str, float]:
    arr = pd.to_numeric(rho, errors="coerce").to_numpy(dtype=np.float64)
    return {str(t): float(np.mean(arr >= float(t))) for t in thresholds}


def _summarize_arm(name: str, spearman: pd.Series, thresholds: list[float]) -> dict[str, Any]:
    dist = summarize_spearman(spearman)
    return {"name": name, **dist, "share_spearman_ge": _share_ge(spearman, thresholds)}


def _assert_constant_zero(name: str, spearman: pd.Series) -> None:
    vals = spearman.to_numpy(dtype=np.float64)
    if not np.allclose(vals, 0.0, atol=0.0, rtol=0.0) or float(np.median(vals)) != 0.0:
        raise RuntimeError(
            f"{name} must read exactly 0.000 under the corrected metric; "
            f"median={float(np.median(vals))!r}, n_nonzero={int(np.count_nonzero(vals))}. Halt."
        )


def run_full(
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
    oof_all_path = _require(results / "oof_predictions.parquet")
    tdir = _require(fold_transform_dir(cfg))
    _require(root / "data" / "interim" / "response_long_annotated.parquet")

    inclusion = json.loads(inclusion_path.read_text(encoding="utf-8"))
    included = [int(x) for x in inclusion["included_drug_ids"]]
    if len(included) != 266:
        raise RuntimeError(f"Expected 266 included drugs, found {len(included)}")

    expected_l1 = [0.01, 0.05, 0.1, 0.3, 0.5, 0.9, 0.99]
    l1 = [float(x) for x in cfg["models"]["enet_l1_ratio"]]
    if l1 != expected_l1:
        raise RuntimeError(f"EN l1_ratio changed unexpectedly: {l1}")

    fold_hash_before = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_before.json").write_text(
        json.dumps(fold_hash_before, indent=2), encoding="utf-8"
    )

    oof_all = pd.read_parquet(oof_all_path)
    oof_inc = oof_all.loc[oof_all["drug_id"].astype(int).isin(set(included))].copy()
    b0 = per_drug_fold_averaged_spearman(oof_inc, "pred_b0")
    b1 = per_drug_fold_averaged_spearman(oof_inc, "pred_b1")
    _assert_constant_zero("B0", b0["spearman"])
    _assert_constant_zero("B1", b1["spearman"])
    LOGGER.info("B0 and B1 both exactly 0.000 on %d included drugs", len(b0))

    thresholds = [0.2, 0.3]
    started = datetime.now(timezone.utc)

    t_en0 = datetime.now(timezone.utc)
    enet = run_perdrug_enet(
        cfg,
        drug_ids=included,
        persist_main=False,
        output_prefix="enet",
        run_dir=run_dir,
    )
    t_en1 = datetime.now(timezone.utc)
    enet_wall = (t_en1 - t_en0).total_seconds()
    LOGGER.info("Elastic net wall %.1f s (%d fits)", enet_wall, enet["n_drug_fold_fits"])

    t_r0 = datetime.now(timezone.utc)
    ridge = _fit_ridge_drugs(cfg, included, run_dir=run_dir, output_prefix="ridge")
    t_r1 = datetime.now(timezone.utc)
    ridge_wall = (t_r1 - t_r0).total_seconds()
    LOGGER.info("Ridge wall %.1f s (%d fits)", ridge_wall, ridge["n_fits"])

    finished = datetime.now(timezone.utc)

    fold_hash_after = hash_directory(tdir)
    (run_dir / "fold_transforms_sha256_after.json").write_text(
        json.dumps(fold_hash_after, indent=2), encoding="utf-8"
    )
    if fold_hash_before != fold_hash_after:
        raise RuntimeError("fold_transforms SHA256 changed during the run; halt")

    enet_oof = pd.read_parquet(run_dir / "enet_oof.parquet")
    ridge_oof = pd.read_parquet(run_dir / "ridge_oof.parquet")
    enet_meta = pd.read_parquet(run_dir / "enet_fit_meta.parquet")
    ridge_meta = pd.read_parquet(run_dir / "ridge_fit_meta.parquet")

    b3 = per_drug_fold_averaged_spearman(oof_inc, "pred_b3")
    en_sc = per_drug_fold_averaged_spearman(enet_oof, "pred_enet")
    rd_sc = per_drug_fold_averaged_spearman(ridge_oof, "pred_ridge")

    anno = load_drug_annotations(cfg)
    per_drug = (
        b0[["drug_id", "spearman", "n_folds", "n_rows"]]
        .rename(columns={"spearman": "spearman_b0", "n_folds": "n_folds_b0", "n_rows": "n_rows_b0"})
        .merge(b1[["drug_id", "spearman"]].rename(columns={"spearman": "spearman_b1"}), on="drug_id")
        .merge(b3[["drug_id", "spearman"]].rename(columns={"spearman": "spearman_b3"}), on="drug_id")
        .merge(en_sc[["drug_id", "spearman", "n_folds"]].rename(
            columns={"spearman": "spearman_enet", "n_folds": "n_folds_enet"}
        ), on="drug_id", how="left")
        .merge(rd_sc[["drug_id", "spearman", "n_folds"]].rename(
            columns={"spearman": "spearman_ridge", "n_folds": "n_folds_ridge"}
        ), on="drug_id", how="left")
    )
    per_drug["ridge_minus_enet"] = per_drug["spearman_ridge"] - per_drug["spearman_enet"]
    if not anno.empty:
        per_drug = per_drug.merge(
            anno[["drug_id", "drug_name", "target_pathway"]], on="drug_id", how="left"
        )

    merged_oof = oof_inc[
        ["cell_id", "drug_id", "fold", "auc", "collapsed_lineage", "pred_b0", "pred_b1", "pred_b3"]
    ].merge(
        enet_oof[["cell_id", "drug_id", "fold", "pred_enet"]],
        on=["cell_id", "drug_id", "fold"],
        how="left",
    ).merge(
        ridge_oof[["cell_id", "drug_id", "fold", "pred_ridge"]],
        on=["cell_id", "drug_id", "fold"],
        how="left",
    )

    both = per_drug.dropna(subset=["spearman_enet", "spearman_ridge"])
    delta = both["ridge_minus_enet"].to_numpy(dtype=np.float64)

    pathway_rows = []
    if "target_pathway" in per_drug.columns:
        for pathway, block in per_drug.groupby("target_pathway", dropna=False):
            pathway_rows.append(
                {
                    "target_pathway": str(pathway),
                    "n_drugs": int(len(block)),
                    "median_enet": float(block["spearman_enet"].median()),
                    "median_ridge": float(block["spearman_ridge"].median()),
                    "median_ridge_minus_enet": float(block["ridge_minus_enet"].median()),
                }
            )
    pathway_df = pd.DataFrame(pathway_rows)
    if not pathway_df.empty:
        pathway_df = pathway_df.sort_values(["n_drugs", "target_pathway"], ascending=[False, True])

    alphas = ridge_meta["alpha_"].to_numpy(dtype=np.float64)
    grid = np.asarray(_ridge_alphas(cfg), dtype=np.float64)
    a_min, a_max = float(grid.min()), float(grid.max())
    n_at_min = int(np.isclose(alphas, a_min).sum())
    n_at_max = int(np.isclose(alphas, a_max).sum())
    vals, counts = np.unique(np.round(alphas, 12), return_counts=True)
    mode_alpha = float(vals[int(np.argmax(counts))])
    mode_n = int(counts.max())
    mode_at_bound = bool(np.isclose(mode_alpha, a_min) or np.isclose(mode_alpha, a_max))

    nz = enet_meta["n_nonzero"].to_numpy(dtype=np.float64)
    intercept_only = float((nz == 0).mean())

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "n_drugs": int(len(included)),
        "seed": int(cfg["seed"]),
        "enet_l1_ratio": l1,
        "fold_transforms_unchanged": True,
        "wall_seconds": {
            "elastic_net": enet_wall,
            "ridge": ridge_wall,
            "total": (finished - started).total_seconds(),
        },
        "b0": _summarize_arm("B0", b0["spearman"], thresholds),
        "b1": _summarize_arm("B1", b1["spearman"], thresholds),
        "b3": _summarize_arm("B3", b3["spearman"], thresholds),
        "elastic_net": {
            **_summarize_arm("elastic_net", en_sc["spearman"], thresholds),
            "n_fits": int(len(enet_meta)),
            "n_skip": int(enet.get("n_drug_fold_skipped", 0)),
            "intercept_only_fraction": intercept_only,
            "n_intercept_only": int((nz == 0).sum()),
        },
        "ridge": {
            **_summarize_arm("ridge", rd_sc["spearman"], thresholds),
            "n_fits": int(len(ridge_meta)),
            "n_skip": int(ridge["n_skip"]),
            "intercept_only_fraction": float((ridge_meta["n_nonzero"] == 0).mean()),
            "n_intercept_only": int((ridge_meta["n_nonzero"] == 0).sum()),
            "alpha": {
                "min": float(alphas.min()),
                "q10": _percentile(alphas, 10),
                "median": _percentile(alphas, 50),
                "q90": _percentile(alphas, 90),
                "max": float(alphas.max()),
                "grid_min": a_min,
                "grid_max": a_max,
                "n_at_grid_min": n_at_min,
                "n_at_grid_max": n_at_max,
                "mode_alpha": mode_alpha,
                "mode_count": mode_n,
                "mode_at_boundary": mode_at_bound,
                "boundary_note": (
                    f"mode sits at the {'lower' if np.isclose(mode_alpha, a_min) else 'upper'} "
                    f"grid bound ({mode_alpha:g}, {mode_n} of {len(alphas)} fits)"
                    if mode_at_bound
                    else f"mode is interior ({mode_alpha:g}, {mode_n} of {len(alphas)} fits)"
                ),
            },
        },
        "paired_ridge_minus_enet": {
            "n_drugs": int(len(both)),
            "min": float(np.min(delta)),
            "q10": float(np.quantile(delta, 0.10)),
            "q25": float(np.quantile(delta, 0.25)),
            "median": float(np.median(delta)),
            "q75": float(np.quantile(delta, 0.75)),
            "q90": float(np.quantile(delta, 0.90)),
            "max": float(np.max(delta)),
            "n_ridge_gt_enet": int(np.sum(delta > 0)),
            "n_ridge_lt_enet": int(np.sum(delta < 0)),
            "n_tie": int(np.sum(delta == 0)),
        },
        "by_target_pathway": pathway_df.to_dict(orient="records") if not pathway_df.empty else [],
    }

    per_drug_path = assert_inside_run_dir(run_dir / "per_drug_metrics.parquet", run_dir)
    merged_path = assert_inside_run_dir(run_dir / "oof_predictions.parquet", run_dir)
    report_path = assert_inside_run_dir(run_dir / "full_report.json", run_dir)
    if not pathway_df.empty:
        pathway_df.to_parquet(
            assert_inside_run_dir(run_dir / "pathway_stratified.parquet", run_dir),
            index=False,
        )
    per_drug.drop(columns=["fold_scores"], errors="ignore").to_parquet(per_drug_path, index=False)
    merged_oof.to_parquet(merged_path, index=False)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", report_path)
    return report
