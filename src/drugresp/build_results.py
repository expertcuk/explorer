"""Assemble a self-contained results bundle for the web app. No training.

The app reads results/bundle/ only. It must not model, and it must not
require any training on the target machine.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drugresp.bundle_v17 import (
    AUC_NOTE,
    PLX_NOTE,
    RANKING_NOTE,
    REFERENCE_NOTE,
    attach_cross_screen,
    build_v17_summary,
    git_commit,
    provenance,
    v17_sources,
)
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.io_load import load_depmap_model, load_partition, sha256_file
from drugresp.models_perdrug import coefficient_stability
from drugresp.negative_controls import verify_prompt1_checksums
from drugresp.robustness import verify_ctrp_checksums

LOGGER = logging.getLogger(__name__)

THESIS = (
    "Residual gene expression adds predictive information beyond tissue "
    "lineage for some compounds, and little or none for others."
)
DEFAULT_SORT_FIELD = "lift_ci_lower"
DEFAULT_SORT_ORDER = "descending"
BUNDLE_MAX_BYTES = 50 * 1024 * 1024
N_FOLDS = 5
TOP_FEATURES = 25

V4_DIR = Path("results/runs/v4_two_stage_full")
V4_SHUFFLE = Path("results/runs/v4_shuffle")
V4_RANDOM = Path("results/runs/v4_random_features")
V5_REPRO = Path("results/runs/v5_reproducibility")
V5_SANITY = Path("results/runs/v5_sanity")
V6_DIAG = Path("results/runs/v6_lift_diagnostics/lift_diagnostics.json")
V3_DIR = Path("results/runs/v3_lineage_baseline")
V2_DIR = Path("results/runs/v2_full")
INCLUSION = Path("results/inclusion.json")

ARM_KEYS = (
    "b3",
    "lineage_only",
    "elastic_net",
    "ridge_expression",
    "two_stage_en",
    "two_stage_ridge",
)
LIFT_KEYS = (
    "lift_two_stage_ridge_minus_lineage",
    "lift_two_stage_en_minus_lineage",
    "lift_two_stage_ridge_minus_two_stage_en",
)
LIFT_REPLICATE_COLS = {
    "lift_two_stage_ridge_minus_lineage": "two_stage_ridge_minus_lineage",
    "lift_two_stage_en_minus_lineage": "two_stage_en_minus_lineage",
    "lift_two_stage_ridge_minus_two_stage_en": "two_stage_ridge_minus_two_stage_en",
}


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _finite(value: Any, ndigits: int | None = None) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    number = float(value)
    if not np.isfinite(number):
        return None
    if ndigits is None:
        return number
    return round(number, ndigits)


def _dump(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(_require(path).read_text(encoding="utf-8"))


def _source_record(root: Path, rel: Path, role: str, run_id: str) -> dict[str, Any]:
    path = _require(root / rel)
    return {
        "run_id": run_id,
        "role": role,
        "path": rel.as_posix(),
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
        "run_manifest": None,
        "run_manifest_note": (
            "Prior diagnostic runs did not write run_manifest.json "
            "(write_manifest refuses a dirty working tree)."
        ),
    }


def _arm_summary(block: dict[str, Any]) -> dict[str, Any]:
    share = block.get("share_spearman_ge") or {}
    return {
        "n": int(block["n"]),
        "median": _finite(block["median"]),
        "mean": _finite(block.get("mean")),
        "q10": _finite(block.get("q10")),
        "q25": _finite(block.get("q25")),
        "q75": _finite(block.get("q75")),
        "q90": _finite(block.get("q90")),
        "share_spearman_ge_0.2": _finite(share.get("0.2")),
        "share_spearman_ge_0.3": _finite(share.get("0.3")),
    }


def _spearman_distributions(root: Path) -> dict[str, list[float | None]]:
    metrics = pd.read_parquet(_require(root / V4_DIR / "per_drug_metrics.parquet"))
    mapping = {
        "b3": "spearman_b3",
        "lineage_only": "spearman_lineage_only",
        "elastic_net": "spearman_elastic_net",
        "ridge_expression": "spearman_ridge_expression",
        "two_stage_en": "spearman_two_stage_en",
        "two_stage_ridge": "spearman_two_stage_ridge",
    }
    out: dict[str, list[float | None]] = {}
    for name, col in mapping.items():
        out[name] = [_finite(v) for v in metrics[col].tolist()]
    return out


def _lift_diagnostics_block(root: Path) -> dict[str, Any]:
    report = _load_json(root / V6_DIAG)
    return {
        "source_run_id": "v6_lift_diagnostics",
        "source": V6_DIAG.as_posix(),
        "bland_altman": report["coupling"]["bland_altman"],
        "lift_vs_lineage_only_coupled": report["coupling"]["lift_vs_lineage_only"],
        "lineage_quartile_stratification": report["lineage_quartile_stratification"],
        "candidate_orderings": {
            "lift_ci_lower": report["top20_by_lift_ci_lo"],
            "lift": report["top20_by_lift"],
            "two_stage_ridge": report["top20_by_two_stage_ridge"],
        },
    }


def _control_summary(report: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "run_id": report["run_id"],
        "mode": report.get("mode"),
        "n_drugs": int(report["n_drugs"]),
        "prompt1_checksums_ok": bool(report.get("prompt1_checksums_ok")),
        "shared_fold_transforms_unchanged": bool(
            report.get("shared_fold_transforms_unchanged")
        ),
        "note": report.get("note"),
        "arms": {
            name: _arm_summary(report[name])
            for name in ("lineage_only", "two_stage_ridge", "two_stage_en")
            if name in report
        },
        "lifts": {},
    }
    for key in (
        "lift_two_stage_ridge_minus_lineage",
        "lift_two_stage_en_minus_lineage",
    ):
        block = report.get(key) or {}
        out["lifts"][key] = {
            "median": _finite(block.get("median")),
            "n_positive": int(block["n_positive"]) if "n_positive" in block else None,
            "n_negative": int(block["n_negative"]) if "n_negative" in block else None,
            "n_tie": int(block["n_tie"]) if "n_tie" in block else None,
        }
    return out


def _panel_lift(v4: dict[str, Any], replicates: pd.DataFrame, key: str) -> dict[str, Any]:
    block = v4[key]
    col = LIFT_REPLICATE_COLS[key]
    series = pd.to_numeric(replicates[col], errors="coerce")
    return {
        "n_drugs": int(block["n_drugs"]),
        "median": _finite(block["median"]),
        "n_positive": int(block["n_positive"]),
        "n_negative": int(block["n_negative"]),
        "n_tie": int(block["n_tie"]),
        "min": _finite(block.get("min")),
        "max": _finite(block.get("max")),
        "q10": _finite(block.get("q10")),
        "q25": _finite(block.get("q25")),
        "q75": _finite(block.get("q75")),
        "q90": _finite(block.get("q90")),
        "panel_bootstrap": {
            "n_replicates": int(series.notna().sum()),
            "ci_lo": _finite(series.quantile(0.025)),
            "ci_hi": _finite(series.quantile(0.975)),
            "median_of_replicates": _finite(series.median()),
            "source": "results/runs/v4_two_stage_full/median_lift_replicates.parquet",
        },
    }


def _sanity_for_drug(checks: dict[str, Any], drug_id: int) -> dict[str, Any] | None:
    mapping = {1036: "vemurafenib", 1558: "lapatinib"}
    key = mapping.get(int(drug_id))
    if key is None:
        return None
    ridge = ((checks.get("two_stage_ridge") or {}).get(key)) or {}
    lineage = ((checks.get("lineage_only") or {}).get(key)) or {}
    if not ridge:
        return None

    def _arm(block: dict[str, Any]) -> dict[str, Any]:
        return {
            "n_focal": int(block["n_focal"]) if "n_focal" in block else None,
            "n_rest": int(block["n_rest"]) if "n_rest" in block else None,
            "median_focal": _finite(block.get("median_focal")),
            "median_rest": _finite(block.get("median_rest")),
            "rank_biserial": _finite(block.get("rank_biserial")),
            "mannwhitney_pvalue_less": _finite(block.get("mannwhitney_pvalue_less")),
            "direction_holds": bool(block["direction_holds"])
            if "direction_holds" in block
            else None,
        }

    out: dict[str, Any] = {
        "test": ridge.get("test"),
        "focal_group": ridge.get("focal_group"),
        "rest_group": ridge.get("rest_group"),
        "asserted_direction": ridge.get("asserted_direction"),
        "arms": {
            "two_stage_ridge": _arm(ridge),
            "lineage_only": _arm(lineage) if lineage else None,
        },
    }
    if ridge.get("note"):
        out["note"] = ridge["note"]
    if key == "lapatinib":
        out["erbb2_column"] = ridge.get("erbb2_column")
    return out


def _top_features(coef: pd.DataFrame, meta: pd.DataFrame) -> dict[int, list[dict[str, Any]]]:
    n_folds_by_drug = meta.groupby("drug_id")["fold"].nunique()
    stab = coefficient_stability(coef, n_folds_by_drug=n_folds_by_drug)
    if stab.empty:
        return {}
    stab["abs_all"] = pd.to_numeric(stab["mean_coefficient_all_folds"], errors="coerce").abs()
    stab = stab.sort_values(
        ["drug_id", "selection_frequency", "abs_all"],
        ascending=[True, False, False],
    )
    out: dict[int, list[dict[str, Any]]] = {}
    for drug_id, block in stab.groupby("drug_id", sort=False):
        rows = []
        for rec in block.head(TOP_FEATURES).itertuples(index=False):
            n_folds = int(rec.n_folds) if pd.notna(rec.n_folds) else N_FOLDS
            n_selected = int(rec.selection_frequency)
            rows.append(
                {
                    "gene_id": str(rec.gene_id),
                    "feature_type": str(rec.feature_type),
                    "selection_frequency": n_selected / float(n_folds) if n_folds else None,
                    "n_folds_selected": n_selected,
                    "n_folds": n_folds,
                    "mean_coefficient_all_folds": _finite(rec.mean_coefficient_all_folds),
                    "mean_coefficient_when_selected": _finite(
                        rec.mean_coefficient_when_selected
                    ),
                }
            )
        out[int(drug_id)] = rows
    return out


def assemble_bundle(cfg: dict[str, Any], bundle_dir: Path) -> dict[str, Any]:
    """Write results/bundle/ from cached v2/v3/v4/v5 artifacts. No training."""
    root = Path(cfg["_root"])
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=False)

    v4_report = _load_json(root / V4_DIR / "two_stage_full_report.json")
    inclusion = _load_json(root / INCLUSION)
    repro_report = _load_json(root / V5_REPRO / "reproducibility_report.json")
    sanity_report = _load_json(root / V5_SANITY / "sanity_checks.json")
    shuffle_report = _load_json(root / V4_SHUFFLE / "negative_controls.json")
    random_report = _load_json(root / V4_RANDOM / "negative_controls.json")

    metrics = pd.read_parquet(_require(root / V4_DIR / "per_drug_metrics.parquet"))
    oof = pd.read_parquet(_require(root / V4_DIR / "oof_predictions.parquet"))
    coef = pd.read_parquet(_require(root / V4_DIR / "two_stage_ridge_coefficients.parquet"))
    fit_meta = pd.read_parquet(_require(root / V4_DIR / "two_stage_ridge_fit_meta.parquet"))
    replicates = pd.read_parquet(_require(root / V4_DIR / "median_lift_replicates.parquet"))
    pathway = pd.read_parquet(_require(root / V4_DIR / "pathway_stratified.parquet"))
    repro = pd.read_parquet(_require(root / V5_REPRO / "reproducibility.parquet"))
    partition = load_partition(cfg)
    model = load_depmap_model(cfg)

    included = {int(x) for x in inclusion["included_drug_ids"]}
    metrics = metrics.loc[metrics["drug_id"].astype(int).isin(included)].copy()
    if len(metrics) != len(included):
        raise RuntimeError(
            f"per_drug_metrics has {len(metrics)} included drugs, expected {len(included)}"
        )

    n_cells = (
        oof.groupby(oof["drug_id"].astype(int))["cell_id"]
        .nunique()
        .rename("n_cell_lines")
    )
    metrics = metrics.merge(n_cells, left_on="drug_id", right_index=True, how="left")
    if metrics["n_cell_lines"].isna().any():
        missing = metrics.loc[metrics["n_cell_lines"].isna(), "drug_id"].tolist()
        raise RuntimeError(f"OOF missing cells for drugs: {missing[:10]}")

    repro_idx = repro.set_index(repro["drug_id"].astype(int))
    sanity_checks = sanity_report.get("checks") or {}
    features_by_drug = _top_features(coef, fit_meta)

    name_map = {
        str(k): (None if pd.isna(v) else str(v))
        for k, v in zip(model["ModelID"].astype(str), model["CellLineName"])
    }
    lineage_map = {
        str(k): (None if pd.isna(v) else str(v))
        for k, v in zip(partition["cell_id"].astype(str), partition["collapsed_lineage"])
    }

    drugs: list[dict[str, Any]] = []
    for rec in metrics.itertuples(index=False):
        drug_id = int(rec.drug_id)
        repro_row = repro_idx.loc[drug_id] if drug_id in repro_idx.index else None
        if isinstance(repro_row, pd.DataFrame):
            repro_row = repro_row.iloc[0]
        reference_available = bool(repro_row["reference_available"]) if repro_row is not None else False
        drugs.append(
            {
                "drug_id": drug_id,
                "drug_name": None if pd.isna(rec.drug_name) else str(rec.drug_name),
                "target_pathway": (
                    None if pd.isna(rec.target_pathway) else str(rec.target_pathway)
                ),
                "n_cell_lines": int(rec.n_cell_lines),
                "spearman_lineage_only": _finite(rec.spearman_lineage_only),
                "spearman_two_stage_ridge": _finite(rec.spearman_two_stage_ridge),
                "spearman_two_stage_en": _finite(rec.spearman_two_stage_en),
                "spearman_b3": _finite(rec.spearman_b3),
                "lift_2sridge_over_lineage": _finite(rec.two_stage_ridge_minus_lineage),
                "lift_2sridge_over_lineage_ci_lo": _finite(
                    rec.two_stage_ridge_minus_lineage_ci_lo
                ),
                "lift_2sridge_over_lineage_ci_hi": _finite(
                    rec.two_stage_ridge_minus_lineage_ci_hi
                ),
                "lift_ci_lower": _finite(rec.two_stage_ridge_minus_lineage_ci_lo),
                "raw_rho": _finite(repro_row["rho"]) if repro_row is not None else None,
                "reproducibility_adjusted_reference": (
                    _finite(repro_row["reference"]) if repro_row is not None else None
                ),
                "reproducibility_adjusted_reference_ci_lo": (
                    _finite(repro_row["reference_ci_lo"]) if repro_row is not None else None
                ),
                "reproducibility_adjusted_reference_ci_hi": (
                    _finite(repro_row["reference_ci_hi"]) if repro_row is not None else None
                ),
                "reproducibility_adjusted_score": (
                    _finite(repro_row["adjusted_score"]) if repro_row is not None else None
                ),
                "reference_available": reference_available,
                "sanity": _sanity_for_drug(sanity_checks, drug_id),
            }
        )

    drugs = attach_cross_screen(root, drugs)
    n_both = int(sum(1 for d in drugs if d.get("in_both_screens")))
    if n_both != 72:
        raise RuntimeError(f"Expected 72 compounds in both included sets, got {n_both}")
    drugs.sort(
        key=lambda r: (
            r["lift_ci_lower"] is None,
            -(r["lift_ci_lower"] or 0.0),
            r["drug_id"],
        )
    )
    _dump(bundle_dir / "drugs.json", drugs)

    oof = oof.copy()
    oof["drug_id"] = oof["drug_id"].astype(int)
    oof["cell_id"] = oof["cell_id"].astype(str)
    oof["cell_line_name"] = oof["cell_id"].map(name_map)
    oof["collapsed_lineage"] = oof["cell_id"].map(lineage_map)
    missing_names = int(oof["cell_line_name"].isna().sum())
    if missing_names:
        LOGGER.warning("Scatter: %d OOF rows missing CellLineName; using cell_id", missing_names)
        oof["cell_line_name"] = oof["cell_line_name"].fillna(oof["cell_id"])

    n_scatter = 0
    n_feature_files = 0
    for drug_id, block in oof.groupby("drug_id", sort=False):
        points = [
            {
                "cell_id": str(row.cell_id),
                "cell_line_name": str(row.cell_line_name),
                "collapsed_lineage": (
                    None if pd.isna(row.collapsed_lineage) else str(row.collapsed_lineage)
                ),
                "fold": int(row.fold),
                "observed_auc": _finite(row.auc, 6),
                "pred_2s_ridge": _finite(row.pred_2s_ridge, 6),
                "pred_lineage_only": _finite(row.pred_lineage, 6),
            }
            for row in block.itertuples(index=False)
        ]
        _dump(
            bundle_dir / f"drug_{int(drug_id)}_scatter.json",
            {"drug_id": int(drug_id), "n_points": len(points), "points": points},
        )
        n_scatter += 1
        feats = features_by_drug.get(int(drug_id), [])
        _dump(
            bundle_dir / f"drug_{int(drug_id)}_features.json",
            {
                "drug_id": int(drug_id),
                "arm": "two_stage_ridge",
                "stage": 2,
                "n_folds": N_FOLDS,
                "features": feats,
            },
        )
        n_feature_files += 1

    if n_scatter != len(drugs) or n_feature_files != len(drugs):
        raise RuntimeError(
            f"Expected {len(drugs)} scatter and feature files, "
            f"got {n_scatter} / {n_feature_files}"
        )

    pathway_table = []
    for rec in pathway.itertuples(index=False):
        pathway_table.append(
            {
                "target_pathway": str(rec.target_pathway),
                "n_drugs": int(rec.n_drugs),
                "median_lineage_only": _finite(rec.median_lineage),
                "median_two_stage_ridge": _finite(rec.median_two_stage_ridge),
                "median_two_stage_en": _finite(rec.median_two_stage_en),
                "median_lift_2sridge_over_lineage": _finite(
                    rec.median_two_stage_ridge_minus_lineage
                ),
                "median_lift_2sen_over_lineage": _finite(
                    rec.median_two_stage_en_minus_lineage
                ),
                "median_lift_2sridge_over_2sen": _finite(
                    rec.median_two_stage_ridge_minus_two_stage_en
                ),
                "n_ridge_gt_lineage": int(rec.n_ridge_gt_lineage),
                "n_en_gt_lineage": int(rec.n_en_gt_lineage),
                "n_ridge_gt_en": int(rec.n_ridge_gt_en),
            }
        )

    sources = [
        _source_record(root, V4_DIR / "two_stage_full_report.json", "panel_medians_lifts_pathway", "v4_two_stage_full"),
        _source_record(root, V4_DIR / "per_drug_metrics.parquet", "per_drug_spearman_and_lift_ci", "v4_two_stage_full"),
        _source_record(root, V4_DIR / "oof_predictions.parquet", "oof_scatter", "v4_two_stage_full"),
        _source_record(root, V4_DIR / "two_stage_ridge_coefficients.parquet", "stage2_features", "v4_two_stage_full"),
        _source_record(root, V4_DIR / "median_lift_replicates.parquet", "panel_lift_bootstrap", "v4_two_stage_full"),
        _source_record(root, V4_DIR / "pathway_stratified.parquet", "pathway_table", "v4_two_stage_full"),
        _source_record(root, V3_DIR / "lineage_only_oof.parquet", "lineage_only_read_not_refit", "v3_lineage_baseline"),
        _source_record(root, V2_DIR / "ridge_oof.parquet", "expression_ridge_read_not_refit", "v2_full"),
        _source_record(root, V2_DIR / "enet_oof.parquet", "elastic_net_read_not_refit", "v2_full"),
        _source_record(root, V2_DIR / "oof_predictions.parquet", "b3_read_not_refit", "v2_full"),
        _source_record(root, V4_SHUFFLE / "negative_controls.json", "negative_control_shuffle", "v4_shuffle"),
        _source_record(root, V4_RANDOM / "negative_controls.json", "negative_control_random_features", "v4_random_features"),
        _source_record(root, V5_REPRO / "reproducibility.parquet", "reproducibility_reference", "v5_reproducibility"),
        _source_record(root, V5_REPRO / "reproducibility_report.json", "reproducibility_report", "v5_reproducibility"),
        _source_record(root, V5_SANITY / "sanity_checks.json", "sanity_checks", "v5_sanity"),
        _source_record(root, V6_DIAG, "lift_ranking_diagnostics", "v6_lift_diagnostics"),
        _source_record(root, INCLUSION, "inclusion_exclusion", "prompt1"),
    ]
    sources.extend(v17_sources(root))

    built = datetime.now(timezone.utc).isoformat()
    commit = git_commit(root)
    v17 = build_v17_summary(root, cfg, n_drugs_panel=len(drugs))
    two_way_main = v17["panel_lifts_two_way"]["gdsc2_two_stage_ridge_minus_lineage"]

    summary = {
        "run_id": "v17_bundle_refresh",
        "trained": False,
        "thesis": THESIS,
        "auc_note": AUC_NOTE,
        "plx_note": PLX_NOTE,
        "reference_note": REFERENCE_NOTE,
        "ranking_note": RANKING_NOTE,
        "default_sort": {"field": DEFAULT_SORT_FIELD, "order": DEFAULT_SORT_ORDER},
        "default_sort_note": RANKING_NOTE,
        "n_drugs": len(drugs),
        "min_auc_iqr": _finite(inclusion["min_auc_iqr"]),
        "inclusion": {
            "n_drugs_total": int(inclusion["n_drugs_total"]),
            "n_included": int(inclusion["n_included"]),
            "n_excluded_n_cells": int(inclusion["n_excluded_n_cells"]),
            "n_excluded_iqr": int(inclusion["n_excluded_iqr"]),
            "excluded_n_cells_drug_ids": [
                int(x) for x in inclusion.get("excluded_n_cells_drug_ids") or []
            ],
            "excluded_iqr_drug_ids": [
                int(x) for x in inclusion.get("excluded_iqr_drug_ids") or []
            ],
            "min_n_cell_lines": int(inclusion["min_n_cell_lines"]),
            "min_auc_iqr": _finite(inclusion["min_auc_iqr"]),
            "min_auc_iqr_source": inclusion.get("min_auc_iqr_source"),
        },
        "panel_medians": {name: _arm_summary(v4_report[name]) for name in ARM_KEYS},
        "lifts": {key: _panel_lift(v4_report, replicates, key) for key in LIFT_KEYS},
        "pathway_stratified": pathway_table,
        "pathway_stratified_rule": "target_pathway groups with n_drugs >= 10",
        "negative_controls": {
            "v4_shuffle": _control_summary(shuffle_report),
            "v4_random_features": _control_summary(random_report),
        },
        "reproducibility": {
            "n_compounds_in_both": int(repro_report["inchikey"]["n_compounds_in_both"]),
            "n_reference_available": int(repro_report["exclusions"]["n_reference_available"]),
            "exclusions": repro_report["exclusions"],
            "raw_rho": repro_report["raw_rho"],
            "reproducibility_adjusted_reference": repro_report["reference"],
            "reproducibility_adjusted_score": repro_report["adjusted_score"],
            "naming_note": REFERENCE_NOTE,
            "source_run_id": "v5_reproducibility",
        },
        "sanity_drugs": [1036, 1558],
        "n_reference_available_in_panel": int(
            sum(1 for d in drugs if d.get("reference_available"))
        ),
        "spearman_distributions": _spearman_distributions(root),
        "lift_diagnostics": _lift_diagnostics_block(root),
        "arm_comparison": v17["arm_comparison"],
        "panel_lifts_two_way": v17["panel_lifts_two_way"],
        "scale_matched_decomposition": v17["scale_matched_decomposition"],
        "penalty_asymmetry": v17["penalty_asymmetry"],
        "holdout": v17["holdout"],
        "validation_extended": v17["validation_extended"],
        "shared_compounds": v17["shared_compounds"],
        "interval_note": v17["interval_note"],
        "primary_lift_two_way": two_way_main,
        "n_in_both_screens": n_both,
        "provenance": provenance(root, built, commit),
        "sources": sources,
        "read_not_refit": v4_report.get("read_not_refit"),
        "bundle_build_utc": built,
        "git_commit": commit,
    }
    summary["lifts"]["lift_two_stage_ridge_minus_lineage"]["panel_bootstrap"] = {
        "n_replicates": two_way_main["two_way"]["n_replicates"],
        "ci_lo": two_way_main["two_way"]["ci_lo"],
        "ci_hi": two_way_main["two_way"]["ci_hi"],
        "median_of_replicates": two_way_main["median"],
        "primary": "two_way",
        "source": "results/runs/v12_resampling_audit/resampling_audit.json",
    }
    _dump(bundle_dir / "summary.json", summary)

    files = sorted(p for p in bundle_dir.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in files)
    if total_bytes >= BUNDLE_MAX_BYTES:
        raise RuntimeError(
            f"Bundle is {total_bytes} bytes (>= {BUNDLE_MAX_BYTES}); must stay under 50 MB"
        )
    return {
        "bundle_dir": str(bundle_dir),
        "n_files": len(files),
        "size_bytes": int(total_bytes),
        "n_drugs": len(drugs),
        "n_scatter": n_scatter,
        "n_feature_files": n_feature_files,
        "missing_cell_line_names": missing_names,
        "default_sort": {"field": DEFAULT_SORT_FIELD, "order": DEFAULT_SORT_ORDER},
        "thesis": THESIS,
    }


def refresh_bundle_fields(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add app fields to an existing bundle without rewriting scatter/feature files."""
    cfg = cfg or load_config()
    root = Path(cfg["_root"])
    bundle_dir = Path(cfg["paths"]["results"]) / "bundle"
    drugs_path = _require(bundle_dir / "drugs.json")
    summary_path = _require(bundle_dir / "summary.json")
    drugs = _load_json(drugs_path)
    for rec in drugs:
        rec["lift_ci_lower"] = rec.get("lift_2sridge_over_lineage_ci_lo")
    drugs.sort(
        key=lambda r: (
            r.get("lift_ci_lower") is None,
            -(r.get("lift_ci_lower") or 0.0),
            int(r["drug_id"]),
        )
    )
    _dump(drugs_path, drugs)

    summary = _load_json(summary_path)
    summary["default_sort"] = {"field": DEFAULT_SORT_FIELD, "order": DEFAULT_SORT_ORDER}
    summary["default_sort_note"] = RANKING_NOTE
    summary["n_reference_available_in_panel"] = int(
        sum(1 for d in drugs if d.get("reference_available"))
    )
    summary["spearman_distributions"] = _spearman_distributions(root)
    summary["lift_diagnostics"] = _lift_diagnostics_block(root)
    have_v6 = any(
        (s.get("run_id") == "v6_lift_diagnostics") for s in (summary.get("sources") or [])
    )
    if not have_v6:
        sources = list(summary.get("sources") or [])
        sources.append(_source_record(root, V6_DIAG, "lift_ranking_diagnostics", "v6_lift_diagnostics"))
        summary["sources"] = sources
    _dump(summary_path, summary)
    files = sorted(p for p in bundle_dir.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in files)
    if total_bytes >= BUNDLE_MAX_BYTES:
        raise RuntimeError(
            f"Bundle is {total_bytes} bytes (>= {BUNDLE_MAX_BYTES}); must stay under 50 MB"
        )
    return {
        "bundle_dir": str(bundle_dir),
        "n_files": len(files),
        "size_bytes": int(total_bytes),
        "n_drugs": len(drugs),
        "default_sort": summary["default_sort"],
    }


def run_bundle(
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
    bundle_dir = Path(cfg["paths"]["results"]) / "bundle"
    prompt1 = verify_prompt1_checksums(root)
    ctrp_ck = verify_ctrp_checksums(root)
    if not prompt1["all_ok"]:
        raise RuntimeError("Prompt 1 checksum mismatch")
    if not ctrp_ck["all_ok"]:
        raise RuntimeError("CTRP checksum mismatch")
    stats = assemble_bundle(cfg, bundle_dir)
    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "trained": False,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "ctrp_checksums_ok": ctrp_ck["all_ok"],
        "ctrp_checksums": ctrp_ck,
        "thesis": THESIS,
        **stats,
    }
    dest = assert_inside_run_dir(run_dir / "bundle_report.json", run_dir)
    dest.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info(
        "Bundle %s files, %.2f MB, prompt1_ok=%s",
        report["n_files"],
        report["size_bytes"] / (1024 * 1024),
        prompt1["all_ok"],
    )
    return report
