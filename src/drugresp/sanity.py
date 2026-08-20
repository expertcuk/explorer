"""Biological sanity checks on cached OOF predictions. No training.

Stratify predictions directly. Do not use feature importance.
GDSC AUC is area under the viability curve: lower AUC means more sensitive.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.io_load import load_depmap_model
from drugresp.negative_controls import verify_prompt1_checksums

LOGGER = logging.getLogger(__name__)

V4_OOF = Path("results/runs/v4_two_stage_full/oof_predictions.parquet")
# GDSC2 has no compound named vemurafenib; PLX-4720 is the analog used in §4.1.
VEMU_DRUG_ID = 1036
VEMU_DRUG_NAME = "PLX-4720"
VEMU_NOTE = (
    "GDSC2 does not screen vemurafenib by name. This check uses PLX-4720 "
    "(drug_id 1036), the GDSC2 BRAF V600E inhibitor analog already used "
    "for the §4.1 sign-convention assertion."
)
LAPATINIB_DRUG_ID = 1558
LAPATINIB_DRUG_NAME = "Lapatinib"
ERBB2_COL_TOKEN = "ERBB2"
ARMS = {
    "two_stage_ridge": "pred_2s_ridge",
    "lineage_only": "pred_lineage",
}


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def melanoma_cell_ids(cfg: dict[str, Any]) -> set[str]:
    """Melanoma from Oncotree disease/subtype, not the Skin lineage bucket."""
    model = load_depmap_model(cfg)
    disease = model["OncotreePrimaryDisease"].astype(str)
    subtype = model["OncotreeSubtype"].astype(str)
    hit = disease.str.contains("melanoma", case=False, na=False) | subtype.str.contains(
        "melanoma", case=False, na=False
    )
    return set(model.loc[hit, "ModelID"].astype(str))


def erbb2_series(cfg: dict[str, Any]) -> pd.Series:
    path = Path(cfg["paths"]["processed"]) / "expression_development.parquet"
    expr = pd.read_parquet(_require(path))
    expr.index = expr.index.astype(str)
    cols = [c for c in expr.columns if str(c).upper().startswith(ERBB2_COL_TOKEN)]
    if not cols:
        raise RuntimeError("No ERBB2 column in development expression")
    col = cols[0]
    s = pd.to_numeric(expr[col], errors="coerce")
    s.name = str(col)
    return s


def rank_biserial_lower(u: float, n_focal: int, n_rest: int) -> float:
    """Positive when the focal group tends to have lower values.

    U is scipy's Mann-Whitney statistic for the focal sample
    (wins of focal over rest). U near 0 => focal mostly smaller => r near +1.
    """
    denom = float(n_focal) * float(n_rest)
    if denom <= 0:
        return float("nan")
    return float(1.0 - (2.0 * float(u)) / denom)


def stratify_lower(
    values: np.ndarray,
    focal: np.ndarray,
) -> dict[str, Any]:
    """Asserted direction: focal group has lower values than the rest."""
    values = np.asarray(values, dtype=np.float64)
    focal = np.asarray(focal, dtype=bool)
    a = values[focal]
    b = values[~focal]
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n_a, n_b = int(len(a)), int(len(b))
    if n_a < 2 or n_b < 2:
        raise RuntimeError(f"Underpowered stratification: n_focal={n_a}, n_rest={n_b}")
    u_res = stats.mannwhitneyu(a, b, alternative="less")
    r_rb = rank_biserial_lower(float(u_res.statistic), n_a, n_b)
    med_a = float(np.median(a))
    med_b = float(np.median(b))
    return {
        "n_focal": n_a,
        "n_rest": n_b,
        "median_focal": med_a,
        "median_rest": med_b,
        "delta_median_focal_minus_rest": med_a - med_b,
        "mannwhitney_u": float(u_res.statistic),
        "mannwhitney_pvalue_less": float(u_res.pvalue),
        "rank_biserial": r_rb,
        "rank_biserial_note": (
            "Positive rank-biserial means the focal group has lower predicted AUC "
            "(the pre-specified direction). r = 1 - 2U/(n1 n2)."
        ),
        "direction_holds": bool(med_a < med_b),
    }


def load_v4_oof(cfg: dict[str, Any]) -> pd.DataFrame:
    path = Path(cfg["_root"]) / V4_OOF
    return pd.read_parquet(_require(path))


def vemurafenib_check(oof: pd.DataFrame, pred_col: str, melanoma: set[str]) -> dict[str, Any]:
    block = oof.loc[oof["drug_id"].astype(int).eq(VEMU_DRUG_ID)].copy()
    if block.empty:
        raise RuntimeError(f"No OOF rows for vemurafenib analog {VEMU_DRUG_NAME} ({VEMU_DRUG_ID})")
    block["cell_id"] = block["cell_id"].astype(str)
    focal = block["cell_id"].isin(melanoma).to_numpy()
    out = stratify_lower(block[pred_col].to_numpy(), focal)
    out.update(
        {
            "test": "vemurafenib_melanoma",
            "drug_id": VEMU_DRUG_ID,
            "drug_name": VEMU_DRUG_NAME,
            "focal_group": "melanoma (Oncotree primary disease or subtype)",
            "rest_group": "non-melanoma",
            "asserted_direction": "melanoma lines have lower predicted AUC",
            "note": VEMU_NOTE,
        }
    )
    return out


def lapatinib_check(oof: pd.DataFrame, pred_col: str, erbb2: pd.Series) -> dict[str, Any]:
    block = oof.loc[oof["drug_id"].astype(int).eq(LAPATINIB_DRUG_ID)].copy()
    if block.empty:
        raise RuntimeError(f"No OOF rows for {LAPATINIB_DRUG_NAME} ({LAPATINIB_DRUG_ID})")
    block["cell_id"] = block["cell_id"].astype(str)
    expr = erbb2.reindex(block["cell_id"])
    ok = expr.notna().to_numpy()
    block = block.loc[ok].copy()
    expr = expr.loc[ok]
    if len(expr) < 10:
        raise RuntimeError("Too few cells with ERBB2 expression for a quintile split")
    cutoff = float(np.nanquantile(expr.to_numpy(dtype=np.float64), 0.80))
    focal = (expr.to_numpy(dtype=np.float64) >= cutoff)
    out = stratify_lower(block[pred_col].to_numpy(), focal)
    out.update(
        {
            "test": "lapatinib_erbb2_top_quintile",
            "drug_id": LAPATINIB_DRUG_ID,
            "drug_name": LAPATINIB_DRUG_NAME,
            "focal_group": "top ERBB2 expression quintile",
            "rest_group": "lower four ERBB2 quintiles",
            "erbb2_column": str(erbb2.name),
            "erbb2_q80": cutoff,
            "asserted_direction": "top ERBB2 quintile has lower predicted AUC",
        }
    )
    return out


def compute_sanity_checks(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    oof = load_v4_oof(cfg)
    melanoma = melanoma_cell_ids(cfg)
    erbb2 = erbb2_series(cfg)
    results: dict[str, Any] = {}
    for arm, col in ARMS.items():
        if col not in oof.columns:
            raise RuntimeError(f"OOF missing {col} for arm {arm}")
        results[arm] = {
            "vemurafenib": vemurafenib_check(oof, col, melanoma),
            "lapatinib": lapatinib_check(oof, col, erbb2),
        }
    vemu_2s = results["two_stage_ridge"]["vemurafenib"]
    vemu_lin = results["lineage_only"]["vemurafenib"]
    results["vemurafenib_arm_comparison"] = {
        "note": (
            "If lineage-only passes vemurafenib as strongly as 2S-Ridge, "
            "that is expected: melanoma lineage carries that signal."
        ),
        "two_stage_ridge_rank_biserial": vemu_2s["rank_biserial"],
        "lineage_only_rank_biserial": vemu_lin["rank_biserial"],
        "two_stage_ridge_pvalue": vemu_2s["mannwhitney_pvalue_less"],
        "lineage_only_pvalue": vemu_lin["mannwhitney_pvalue_less"],
        "lineage_only_effect_at_least_as_large": bool(
            vemu_lin["rank_biserial"] >= vemu_2s["rank_biserial"]
        ),
    }
    results["deferred"] = {
        "braf_mutant_vs_wt": "Phase 2 — needs mutation data, not available in v1",
        "egfr_mutant_vs_wt": "Phase 2 — needs mutation data, not available in v1",
        "tp53_nutlin3": "Phase 2 — needs mutation data, not available in v1",
        "note": "Do not substitute expression proxies for mutation status.",
    }
    return results


def run_sanity(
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
    checks = compute_sanity_checks(cfg)
    prompt1 = verify_prompt1_checksums(root)
    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "trained": False,
        "oof_source": str(Path(cfg["_root"]) / V4_OOF),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "prompt1_checksums_ok": prompt1["all_ok"],
        "checks": checks,
    }
    dest = assert_inside_run_dir(run_dir / "sanity_checks.json", run_dir)
    dest.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report
