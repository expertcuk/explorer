"""Cleaning: GDSC2-only long table + empirical AUC sign-convention check."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from drugresp.config import load_config
from drugresp.harmonize import (
    assign_patient_groups,
    parse_cellosaurus,
    problematic_depmap_ids,
)
from drugresp.io_load import (
    cellosaurus_path,
    load_depmap_model,
    load_expression_cell_ids,
    load_gdsc2_dose_response,
    load_hotspot_matrix,
    load_mutations,
)

LOGGER = logging.getLogger(__name__)


def _col(df: pd.DataFrame, *names: str) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def _lineage_column(model: pd.DataFrame) -> str:
    col = _col(model, "OncotreeLineage", "lineage", "OncotreePrimaryDisease")
    if col is None:
        raise ValueError(f"No lineage column in Model.csv: {list(model.columns)}")
    return col


def braf_mutant_ids(cfg: dict[str, Any]) -> set[str]:
    """Cell lines carrying a BRAF hotspot (or V600) mutation."""
    gene = str(cfg["clean"]["sign_check"]["mutation_gene"]).upper()
    mutants: set[str] = set()

    hotspot_path = Path(cfg["paths"]["raw"]) / cfg["download"]["sources"]["depmap_mutations_hotspot"]["filename"]
    if hotspot_path.is_file():
        hot = load_hotspot_matrix(cfg)
        gene_cols = [c for c in hot.columns if str(c).upper().startswith(gene + " ") or str(c).upper() == gene]
        if gene_cols:
            block = hot[gene_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
            hit = block.gt(0).any(axis=1)
            mutants |= set(hot.index[hit].astype(str))
            LOGGER.info("Hotspot matrix: %d %s-mutant lines", hit.sum(), gene)

    mut_path = Path(cfg["paths"]["raw"]) / cfg["download"]["sources"]["depmap_mutations"]["filename"]
    if mut_path.is_file() and not mutants:
        mut = load_mutations(cfg)
        hugo = _col(mut, "HugoSymbol", "hugo_symbol", "Gene", "gene")
        model_id = _col(mut, "ModelID", "DepMap_ID", "depmap_id", "Tumor_Sample_Barcode")
        protein = _col(mut, "ProteinChange", "Protein_Change", "HGVSp_Short")
        hotspot_col = _col(mut, "isHotspot", "Hotspot", "HessHotspot")
        if hugo is None or model_id is None:
            raise ValueError("Mutation table missing gene/model columns")
        sub = mut.loc[mut[hugo].astype(str).str.upper().eq(gene)].copy()
        flag = pd.Series(False, index=sub.index)
        if hotspot_col is not None:
            flag = flag | sub[hotspot_col].astype(str).str.lower().isin({"true", "1", "yes", "t"})
        if protein is not None:
            flag = flag | sub[protein].astype(str).str.contains("V600", case=False, na=False)
        if not flag.any():
            flag = pd.Series(True, index=sub.index)
        mutants |= set(sub.loc[flag, model_id].astype(str))
        LOGGER.info("Mutation table: %d %s-mutant lines", len(mutants), gene)

    return mutants


def verify_auc_sign_convention(
    response: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """§4.1 — BRAF-mutant lines must have significantly LOWER mean AUC on vemurafenib."""
    names = [n.lower() for n in cfg["clean"]["sign_check"]["drug_names"]]
    alpha = float(cfg["clean"]["sign_check"]["alpha"])
    gene = cfg["clean"]["sign_check"]["mutation_gene"]

    name_col = "drug_name" if "drug_name" in response.columns else "DRUG_NAME"
    drug_mask = response[name_col].astype(str).str.strip().str.lower().isin(names)
    if not drug_mask.any():
        # substring fallback
        drug_mask = response[name_col].astype(str).str.lower().apply(
            lambda s: any(n in s for n in names)
        )
    vemu = response.loc[drug_mask].copy()
    if vemu.empty:
        raise RuntimeError(
            f"Sign check failed: no rows matching vemurafenib names {names}. "
            f"Available drug names (sample): {sorted(response[name_col].astype(str).unique())[:20]}"
        )

    mutants = braf_mutant_ids(cfg)
    vemu["is_braf_mutant"] = vemu["cell_id"].astype(str).isin(mutants)
    # One AUC per cell line (median if a cell was screened under several drug IDs).
    per_cell = (
        vemu.groupby(["cell_id", "is_braf_mutant"], as_index=False)["auc"].median()
    )
    mut_auc = per_cell.loc[per_cell["is_braf_mutant"], "auc"].astype(float)
    wt_auc = per_cell.loc[~per_cell["is_braf_mutant"], "auc"].astype(float)
    if len(mut_auc) < 5 or len(wt_auc) < 5:
        raise RuntimeError(
            f"Sign check underpowered: n_mutant={len(mut_auc)}, n_wt={len(wt_auc)}"
        )

    mut_mean = float(mut_auc.mean())
    wt_mean = float(wt_auc.mean())
    # One-sided: mutant mean < WT mean
    t_res = stats.ttest_ind(mut_auc, wt_auc, equal_var=False, alternative="less")
    u_res = stats.mannwhitneyu(mut_auc, wt_auc, alternative="less")
    passed = bool(mut_mean < wt_mean and t_res.pvalue < alpha)

    report = {
        "drug_names_matched": sorted(vemu[name_col].astype(str).unique().tolist()),
        "n_vemurafenib_rows": int(len(vemu)),
        "n_cell_lines": int(per_cell["cell_id"].nunique()),
        "n_braf_mutant": int(len(mut_auc)),
        "n_braf_wt": int(len(wt_auc)),
        "mean_auc_braf_mutant": mut_mean,
        "mean_auc_braf_wt": wt_mean,
        "delta_mean_auc_mut_minus_wt": mut_mean - wt_mean,
        "ttest_stat": float(t_res.statistic),
        "ttest_pvalue_less": float(t_res.pvalue),
        "mannwhitney_stat": float(u_res.statistic),
        "mannwhitney_pvalue_less": float(u_res.pvalue),
        "alpha": alpha,
        "passed": passed,
        "assertion": (
            f"Among cell lines screened against vemurafenib, {gene}-mutant lines "
            "have significantly LOWER mean AUC than BRAF wild-type lines."
        ),
    }

    lines = [
        "",
        "=" * 72,
        "§4.1 AUC sign-convention check (vemurafenib × BRAF)",
        "=" * 72,
        f"  drugs matched          : {report['drug_names_matched']}",
        "  note                   : GDSC2 has no compound named Vemurafenib;",
        "                           assertion uses GDSC2 BRAF V600E inhibitors",
        "                           (PLX-4720, the vemurafenib analog, + Dabrafenib).",
        f"  n cell lines           : {report['n_cell_lines']}",
        f"  n BRAF-mutant          : {report['n_braf_mutant']}   mean AUC = {mut_mean:.4f}",
        f"  n BRAF WT              : {report['n_braf_wt']}   mean AUC = {wt_mean:.4f}",
        f"  delta (mut − WT)       : {report['delta_mean_auc_mut_minus_wt']:+.4f}   (must be < 0)",
        f"  Welch t (alt='less')   : t={t_res.statistic:.3f}  p={t_res.pvalue:.3e}",
        f"  Mann–Whitney (less)    : U={u_res.statistic:.1f}  p={u_res.pvalue:.3e}",
        f"  result                 : {'PASS' if passed else 'FAIL'}",
        "=" * 72,
        "",
    ]
    text = "\n".join(lines)
    print(text)
    LOGGER.info(text)

    if not passed:
        raise AssertionError(
            "§4.1 sign-convention assertion FAILED. Higher AUC is supposed to mean "
            "less sensitive; BRAF-mutant lines must have significantly lower mean "
            "AUC on vemurafenib than WT. Investigate inversion before proceeding."
        )
    return report


def run_clean(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    interim = Path(cfg["paths"]["interim"])
    processed = Path(cfg["paths"]["processed"])
    interim.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    gdsc = load_gdsc2_dose_response(cfg)
    # 1. GDSC2 only — already filtered in the loader; keep an explicit guard.
    if "DATASET" in gdsc.columns:
        gdsc = gdsc.loc[gdsc["DATASET"].astype(str).str.upper().eq("GDSC2")].copy()

    target = cfg["clean"]["target_column"]
    target_col = target if target in gdsc.columns else target.upper()
    if target_col not in gdsc.columns:
        raise ValueError(f"Target column {target!r} not in GDSC table: {list(gdsc.columns)}")

    fit_col = cfg["clean"]["fit_statistic_column"]
    if fit_col not in gdsc.columns:
        # try case-insensitive
        found = _col(gdsc, fit_col)
        if found is None:
            raise ValueError(f"Fit statistic {fit_col!r} not in GDSC table")
        fit_col = found

    crosswalk = pd.read_parquet(processed / "cell_crosswalk.parquet")
    sanger_col = _col(gdsc, "SANGER_MODEL_ID", "SANGER_ID", "MODEL_ID")
    if sanger_col is None:
        raise ValueError("GDSC table has no Sanger model ID")
    gdsc = gdsc.copy()
    gdsc["_sanger"] = gdsc[sanger_col].astype(str).str.strip()
    gdsc = gdsc.merge(
        crosswalk.rename(columns={"sanger_model_id": "_sanger", "depmap_id": "cell_id"}),
        on="_sanger",
        how="left",
    )

    n_start = len(gdsc)
    n_unmapped = int(gdsc["cell_id"].isna().sum())
    gdsc = gdsc.dropna(subset=["cell_id"]).copy()

    # 3. Drop cell lines with no expression profile.
    expr_ids = load_expression_cell_ids(cfg)
    no_expr = ~gdsc["cell_id"].astype(str).isin(expr_ids)
    n_no_expr_rows = int(no_expr.sum())
    n_no_expr_cells = int(gdsc.loc[no_expr, "cell_id"].nunique())
    gdsc = gdsc.loc[~no_expr].copy()

    # 4. Drop Cellosaurus-flagged problematic lines.
    relatedness_source = "cellosaurus"
    cellosaurus_maps = None
    maps_path = interim / "cellosaurus_maps.json"
    try:
        if maps_path.is_file():
            cellosaurus_maps = json.loads(maps_path.read_text(encoding="utf-8"))
        else:
            cellosaurus_maps = parse_cellosaurus(cellosaurus_path(cfg))
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Cellosaurus unavailable in clean (%s); fallback grouping", exc)
        relatedness_source = "depmap_patient_id"

    dropped_problematic: list[dict[str, str]] = []
    if cellosaurus_maps is not None:
        bad = problematic_depmap_ids(cellosaurus_maps)
        if bad:
            hit = gdsc["cell_id"].astype(str).isin(bad)
            dropped_cells = (
                gdsc.loc[hit, "cell_id"]
                .astype(str)
                .drop_duplicates()
                .tolist()
            )
            dropped_problematic = [
                {"cell_id": c, "note": bad.get(c, "")} for c in dropped_cells
            ]
            LOGGER.info(
                "Dropping %d Cellosaurus-flagged problematic cell lines (%d rows)",
                len(dropped_cells),
                int(hit.sum()),
            )
            gdsc = gdsc.loc[~hit].copy()
            (interim / "dropped_problematic_cell_lines.csv").write_text(
                "cell_id,note\n"
                + "\n".join(
                    f"{r['cell_id']},{r['note'].replace(',', ';')}" for r in dropped_problematic
                )
                + "\n",
                encoding="utf-8",
            )
    n_dropped_problematic_cells = len(dropped_problematic)

    # 5. Filter poor curve fits.
    max_rmse = float(cfg["clean"]["max_rmse"])
    rmse = pd.to_numeric(gdsc[fit_col], errors="coerce")
    poor = rmse.gt(max_rmse) | rmse.isna()
    n_poor = int(poor.sum())
    LOGGER.info("Dropping %d rows with %s > %s or missing", n_poor, fit_col, max_rmse)
    gdsc = gdsc.loc[~poor].copy()

    # 2. Target column AUC — drop missing.
    gdsc["auc"] = pd.to_numeric(gdsc[target_col], errors="coerce")
    n_missing_auc = int(gdsc["auc"].isna().sum())
    gdsc = gdsc.dropna(subset=["auc"]).copy()

    drug_id_col = _col(gdsc, "DRUG_ID", "drug_id")
    drug_name_col = _col(gdsc, "DRUG_NAME", "drug_name")
    pathway_col = _col(gdsc, "PATHWAY_NAME", "TARGET_PATHWAY", "PUTATIVE_TARGET")
    gdsc["drug_id"] = pd.to_numeric(gdsc[drug_id_col], errors="coerce")
    gdsc = gdsc.dropna(subset=["drug_id"]).copy()
    gdsc["drug_id"] = gdsc["drug_id"].astype(int)
    gdsc["drug_name"] = gdsc[drug_name_col].astype(str) if drug_name_col else ""
    gdsc["target_pathway"] = gdsc[pathway_col].astype(str) if pathway_col else ""

    # 6. Deduplicate (cell_id, drug_id) — median AUC.
    key_counts = gdsc.groupby(["cell_id", "drug_id"]).size()
    n_dup_keys = int(key_counts.gt(1).sum())
    n_dup_extra_rows = int((key_counts - 1).clip(lower=0).sum())
    if n_dup_keys:
        LOGGER.info(
            "Deduplicating %d (cell_id, drug_id) keys (%d extra rows) by median AUC",
            n_dup_keys,
            n_dup_extra_rows,
        )
    agg = {
        "auc": "median",
        "drug_name": "first",
        "target_pathway": "first",
        "_sanger": "first",
    }
    long = (
        gdsc.groupby(["cell_id", "drug_id"], as_index=False).agg(agg)
    )

    model = load_depmap_model(cfg)
    lin_col = _lineage_column(model)
    mid = _col(model, "ModelID", "DepMap_ID")
    lineage_map = (
        model[[mid, lin_col]]
        .dropna(subset=[mid])
        .assign(**{mid: lambda d: d[mid].astype(str)})
        .drop_duplicates(mid)
        .set_index(mid)[lin_col]
        .astype(str)
    )
    long["lineage"] = long["cell_id"].astype(str).map(lineage_map).fillna("Unknown")

    groups, group_stats = assign_patient_groups(
        long["cell_id"].unique(),
        cellosaurus_maps,
        model,
        relatedness_source,
    )
    long = long.merge(groups[["cell_id", "patient_group_id"]], on="cell_id", how="left")
    if long["patient_group_id"].isna().any():
        missing = long.loc[long["patient_group_id"].isna(), "cell_id"].astype(str)
        long.loc[long["patient_group_id"].isna(), "patient_group_id"] = [
            f"PG_SINGLETON_{c}" for c in missing
        ]

    long = long[
        ["cell_id", "patient_group_id", "drug_id", "auc", "lineage", "drug_name", "target_pathway"]
    ].copy()
    # Spec output columns are the first five; extras are annotations used later.

    sign_report = verify_auc_sign_convention(long, cfg)

    long_out = long[["cell_id", "patient_group_id", "drug_id", "auc", "lineage"]].copy()
    dest = processed / "response_long.parquet"
    long_out.to_parquet(dest, index=False)
    # Keep names alongside for sign-check replay / explorer later.
    long.to_parquet(interim / "response_long_annotated.parquet", index=False)

    report = {
        "n_rows_start": n_start,
        "n_rows_unmapped": n_unmapped,
        "n_rows_no_expression": n_no_expr_rows,
        "n_cells_no_expression": n_no_expr_cells,
        "n_problematic_cells_dropped": n_dropped_problematic_cells,
        "dropped_problematic_cells": dropped_problematic,
        "n_rows_poor_fit": n_poor,
        "n_rows_missing_auc": n_missing_auc,
        "n_duplicate_keys": n_dup_keys,
        "n_duplicate_extra_rows": n_dup_extra_rows,
        "n_rows_out": int(len(long_out)),
        "n_cell_lines_out": int(long_out["cell_id"].nunique()),
        "n_drugs_out": int(long_out["drug_id"].nunique()),
        "n_patient_groups_out": int(long_out["patient_group_id"].nunique()),
        "relatedness": group_stats,
        "sign_check": sign_report,
        "output": str(dest),
    }
    (interim / "clean_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    (Path(cfg["paths"]["results"]) / "sign_check.json").write_text(
        json.dumps(sign_report, indent=2), encoding="utf-8"
    )
    LOGGER.info(
        "Wrote %s (%d rows, %d cells, %d drugs, %d patient groups)",
        dest,
        report["n_rows_out"],
        report["n_cell_lines_out"],
        report["n_drugs_out"],
        report["n_patient_groups_out"],
    )
    return report
