"""Recompute Spearman from cached OOF under the per-fold definition. No training."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import (
    load_drug_annotations,
    per_drug_fold_averaged_spearman,
    summarize_spearman,
    within_group_spearman,
)

LOGGER = logging.getLogger(__name__)

V1_OOF = Path("results/runs/v1_grid_narrow/block0c_oof.parquet")
V2_OOF = Path("results/runs/v2_sample_diag/block0c_oof.parquet")
V2_SAMPLE = Path("results/runs/v1_grid_narrow/block0c_sample.json")
RIDGE_OOF = Path("results/runs/v2_ridge_compare/ridge_oof.parquet")
RIDGE_COEF = Path("results/runs/v2_ridge_compare/ridge_coefficients.parquet")
RIDGE_REPORT = Path("results/runs/v2_ridge_compare/ridge_compare_report.json")
OOF_ALL = Path("results/oof_predictions.parquet")
INCLUSION = Path("results/inclusion.json")
BASELINES = Path("results/baselines_summary.json")


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _share_ge(rho: pd.Series, thresholds: list[float]) -> dict[str, float]:
    arr = pd.to_numeric(rho, errors="coerce").to_numpy(dtype=np.float64)
    return {str(t): float(np.mean(arr >= float(t))) for t in thresholds}


def _arm_block(name: str, new_df: pd.DataFrame, old: dict[str, Any] | None, thresholds: list[float]) -> dict[str, Any]:
    new_sum = summarize_spearman(new_df["spearman"])
    out: dict[str, Any] = {
        "name": name,
        "new": {
            **new_sum,
            "share_spearman_ge": _share_ge(new_df["spearman"], thresholds),
        },
    }
    if old:
        out["old"] = old
    return out


def _coef_mag_by_type(coef: pd.DataFrame) -> dict[str, Any]:
    rows = []
    for (drug_id, fold), block in coef.groupby(["drug_id", "fold"]):
        rec: dict[str, Any] = {"drug_id": int(drug_id), "fold": int(fold)}
        for ftype, sub in block.groupby("feature_type"):
            abs_c = sub["coefficient"].abs().to_numpy(dtype=np.float64)
            rec[f"{ftype}_n"] = int(len(abs_c))
            rec[f"{ftype}_max"] = float(abs_c.max()) if len(abs_c) else float("nan")
            rec[f"{ftype}_q90"] = float(np.quantile(abs_c, 0.90)) if len(abs_c) else float("nan")
        rows.append(rec)
    per_fit = pd.DataFrame(rows)

    def _agg(col: str) -> dict[str, float]:
        v = pd.to_numeric(per_fit[col], errors="coerce").dropna()
        return {
            "n_fits": int(len(v)),
            "min": float(v.min()),
            "median": float(v.median()),
            "q90": float(v.quantile(0.90)),
            "max": float(v.max()),
        }

    out = {"n_fits": int(len(per_fit))}
    for ftype in ("gene", "lineage"):
        for stat in ("max", "q90"):
            col = f"{ftype}_{stat}"
            if col in per_fit.columns:
                out[f"per_fit_{stat}_abs_{ftype}"] = _agg(col)
    return out


def run_metric_fix(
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

    paths = {
        "v1_oof": root / V1_OOF,
        "v2_oof": root / V2_OOF,
        "v2_sample": root / V2_SAMPLE,
        "ridge_oof": root / RIDGE_OOF,
        "ridge_coef": root / RIDGE_COEF,
        "ridge_report": root / RIDGE_REPORT,
        "oof_all": root / OOF_ALL,
        "inclusion": root / INCLUSION,
        "baselines": root / BASELINES,
    }
    for p in paths.values():
        _require(p)

    inclusion = json.loads(paths["inclusion"].read_text(encoding="utf-8"))
    included = {int(x) for x in inclusion["included_drug_ids"]}
    sample_body = json.loads(paths["v2_sample"].read_text(encoding="utf-8"))
    sample = [int(x) for x in sample_body["drug_ids_sorted"]]
    old_base = json.loads(paths["baselines"].read_text(encoding="utf-8"))["included_drugs"]
    old_ridge = json.loads(paths["ridge_report"].read_text(encoding="utf-8"))

    oof_all = pd.read_parquet(paths["oof_all"])
    oof_inc = oof_all.loc[oof_all["drug_id"].astype(int).isin(included)].copy()

    thresholds = [0.2, 0.3]
    t0 = datetime.now(timezone.utc)

    def _old_and_new(frame: pd.DataFrame, pred_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        old_rows = []
        for drug_id, block in frame.groupby("drug_id"):
            old_rows.append(
                {
                    "drug_id": int(drug_id),
                    "spearman_old": within_group_spearman(
                        block["auc"].to_numpy(), block[pred_col].to_numpy()
                    ),
                }
            )
        old_df = pd.DataFrame(old_rows)
        new_df = per_drug_fold_averaged_spearman(frame, pred_col)
        return old_df, new_df

    b0_old, b0_new = _old_and_new(oof_inc, "pred_b0")
    b1_old, b1_new = _old_and_new(oof_inc, "pred_b1")
    b3_old, b3_new = _old_and_new(oof_inc, "pred_b3")

    b0_median = float(b0_new["spearman"].median())
    b0_all_zero = bool(np.allclose(b0_new["spearman"].to_numpy(dtype=np.float64), 0.0, atol=0.0, rtol=0.0))
    if not b0_all_zero or b0_median != 0.0:
        raise RuntimeError(
            f"B0 acceptance failed: median={b0_median!r}, all_exactly_zero={b0_all_zero}. "
            "The metric fix has not worked; halt."
        )

    oof_a = pd.read_parquet(paths["v1_oof"])
    oof_b = pd.read_parquet(paths["v2_oof"])
    oof_c = pd.read_parquet(paths["ridge_oof"])
    _, a_new = _old_and_new(oof_a, "pred_enet")
    _, b_new = _old_and_new(oof_b, "pred_enet")
    _, c_new = _old_and_new(oof_c, "pred_ridge")

    per_drug = (
        a_new[["drug_id", "spearman", "n_folds"]]
        .rename(columns={"spearman": "spearman_a_new", "n_folds": "n_folds_a"})
        .merge(
            b_new[["drug_id", "spearman"]].rename(columns={"spearman": "spearman_b_new"}),
            on="drug_id",
        )
        .merge(
            c_new[["drug_id", "spearman"]].rename(columns={"spearman": "spearman_c_new"}),
            on="drug_id",
        )
    )
    per_drug["c_minus_b"] = per_drug["spearman_c_new"] - per_drug["spearman_b_new"]
    delta = per_drug["c_minus_b"].to_numpy(dtype=np.float64)

    anno = load_drug_annotations(cfg)
    worst_ids = [1706, 1845, 1810]
    worst = []
    for did in worst_ids:
        row = per_drug.loc[per_drug["drug_id"].eq(did)]
        if row.empty:
            raise FileNotFoundError(f"Drug {did} missing from the 30-drug sample tables")
        rec = {
            "drug_id": did,
            "spearman_b_new": float(row["spearman_b_new"].iloc[0]),
            "spearman_c_new": float(row["spearman_c_new"].iloc[0]),
            "c_minus_b": float(row["c_minus_b"].iloc[0]),
        }
        if not anno.empty:
            hit = anno.loc[anno["drug_id"].eq(did)]
            if not hit.empty:
                rec["drug_name"] = str(hit["drug_name"].iloc[0])
                rec["target_pathway"] = str(hit["target_pathway"].iloc[0])
        worst.append(rec)

    coef = pd.read_parquet(paths["ridge_coef"])
    coef_mags = _coef_mag_by_type(coef)

    def _old_arm(report_key: str) -> dict[str, Any]:
        block = old_ridge[report_key]
        return {
            "median": block["spearman"]["median"],
            "q10": block["spearman"]["q10"],
            "q25": block["spearman"]["q25"],
            "q75": block["spearman"]["q75"],
            "q90": block["spearman"]["q90"],
            "share_spearman_ge": block["share_spearman_ge"],
        }

    def _old_base(key: str) -> float:
        return float(old_base[key]["within_drug_spearman"]["median"])

    t1 = datetime.now(timezone.utc)
    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "trained": False,
        "started_utc": t0.isoformat(),
        "finished_utc": t1.isoformat(),
        "metric": {
            "definition": (
                "per (drug, fold) Spearman on that fold's test cells; "
                "zero-variance prediction -> 0.0; average across folds"
            ),
            "b0_acceptance": {
                "required": 0.0,
                "median": b0_median,
                "all_drugs_exactly_zero": b0_all_zero,
                "passed": True,
            },
        },
        "baselines_included_266": {
            "b0": {
                "old_median": _old_base("b0"),
                "new_median": float(b0_new["spearman"].median()),
                "n_drugs": int(len(b0_new)),
            },
            "b1": {
                "old_median": _old_base("b1"),
                "new_median": float(b1_new["spearman"].median()),
                "n_drugs": int(len(b1_new)),
            },
            "b3": {
                "old_median": _old_base("b3"),
                "new_median": float(b3_new["spearman"].median()),
                "n_drugs": int(len(b3_new)),
            },
        },
        "arms_30_drugs": {
            "A_v1_grid_narrow": _arm_block(
                "A_v1_grid_narrow", a_new, _old_arm("arm_a_v1_grid_narrow"), thresholds
            ),
            "B_v2_sample_diag": _arm_block(
                "B_v2_sample_diag", b_new, _old_arm("arm_b_v2_sample_diag"), thresholds
            ),
            "C_ridge": _arm_block("C_ridge", c_new, _old_arm("arm_c_ridge"), thresholds),
        },
        "paired_c_minus_b": {
            "old_median": old_ridge["paired_c_minus_b"]["median"],
            "new": {
                "n_drugs": int(np.isfinite(delta).sum()),
                "min": float(np.min(delta)),
                "q10": float(np.quantile(delta, 0.10)),
                "q25": float(np.quantile(delta, 0.25)),
                "median": float(np.median(delta)),
                "q75": float(np.quantile(delta, 0.75)),
                "q90": float(np.quantile(delta, 0.90)),
                "max": float(np.max(delta)),
                "n_c_gt_b": int(np.sum(delta > 0)),
                "n_c_lt_b": int(np.sum(delta < 0)),
                "n_tie": int(np.sum(delta == 0)),
            },
            "per_drug": [
                {
                    "drug_id": int(r.drug_id),
                    "spearman_b_new": float(r.spearman_b_new),
                    "spearman_c_new": float(r.spearman_c_new),
                    "c_minus_b": float(r.c_minus_b),
                }
                for r in per_drug.itertuples(index=False)
            ],
        },
        "worst_ridge_losses": worst,
        "ridge_coefficient_magnitudes": coef_mags,
        "drug_ids": sample,
    }

    per_drug_path = assert_inside_run_dir(run_dir / "per_drug_corrected_spearman.parquet", run_dir)
    per_drug.to_parquet(per_drug_path, index=False)
    b0_new.drop(columns=["fold_scores"], errors="ignore").to_parquet(
        assert_inside_run_dir(run_dir / "b0_corrected.parquet", run_dir), index=False
    )
    report_path = assert_inside_run_dir(run_dir / "metric_fix_report.json", run_dir)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", report_path)
    return report
