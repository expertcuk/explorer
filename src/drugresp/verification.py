"""v13: read-only verification of patient-group multiplicity and frozen inclusion.

Writes only under results/runs/<run_id>/. Does not modify prior runs,
frozen transforms, CTRP artifacts, or the Drug Explorer.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.frozen_final import MIN_FROZEN_CELLS, per_drug_spearman
from drugresp.joint_penalty import _jsonable
from drugresp.negative_controls import verify_prompt1_checksums
from drugresp.robustness import verify_ctrp_checksums

LOGGER = logging.getLogger(__name__)

GDSC_PART = Path("data/processed/partition.parquet")
CTRP_PART = Path("data/processed/ctrp/partition.parquet")
HARMONIZE = Path("data/interim/harmonize_report.json")
CELLOSAURUS_MAPS = Path("data/interim/cellosaurus_maps.json")
V8_PRED = Path("results/runs/v8_frozen_final/frozen_predictions.parquet")
V8_METRICS = Path("results/runs/v8_frozen_final/per_drug_metrics.parquet")
V8_REPORT = Path("results/runs/v8_frozen_final/frozen_final_report.json")
V11_REPORT = Path("results/runs/v11_robustness/robustness_report.json")
V12_REPORT = Path("results/runs/v12_resampling_audit/resampling_audit.json")


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _size_hist(sizes: pd.Series) -> dict[str, int]:
    counts = Counter(int(s) for s in sizes)
    return {str(k): int(counts[k]) for k in sorted(counts)}


def _multi_groups(part: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for gid, block in part.groupby("patient_group_id"):
        ids = sorted(block["cell_id"].astype(str).unique())
        if len(ids) <= 1:
            continue
        split_counts = (
            block.drop_duplicates("cell_id")["split"].astype(str).value_counts().to_dict()
        )
        rows.append(
            {
                "patient_group_id": str(gid),
                "n_cell_lines": int(len(ids)),
                "cell_ids": ids,
                "splits": {str(k): int(v) for k, v in split_counts.items()},
            }
        )
    rows.sort(key=lambda r: (-r["n_cell_lines"], r["patient_group_id"]))
    return rows


def _straddle_count(part: pd.DataFrame) -> dict[str, Any]:
    span = part.groupby("patient_group_id")["split"].nunique()
    n = int((span > 1).sum())
    ids = sorted(span.index[span > 1].astype(str).tolist())
    return {"n_groups_in_both_splits": n, "group_ids": ids}


def _panel_block(part: pd.DataFrame, label: str) -> dict[str, Any]:
    sizes = part.groupby("patient_group_id")["cell_id"].nunique()
    return {
        "label": label,
        "n_cell_lines": int(part["cell_id"].nunique()),
        "n_patient_groups": int(part["patient_group_id"].nunique()),
        "group_size_counts": _size_hist(sizes),
        "n_groups_size_ge_2": int((sizes >= 2).sum()),
        "multi_line_groups": _multi_groups(part),
    }


def _origin_counts(part: pd.DataFrame, maps: dict[str, Any] | None) -> dict[str, Any]:
    gids = part["patient_group_id"].astype(str)
    cells = part[["cell_id", "patient_group_id"]].drop_duplicates()
    cells["patient_group_id"] = cells["patient_group_id"].astype(str)
    cells["cell_id"] = cells["cell_id"].astype(str)
    is_singleton_prefix = gids.str.startswith("PG_SINGLETON_")
    is_cellosaurus_prefix = gids.str.startswith("PG_") & ~is_singleton_prefix
    n_groups_singleton_prefix = int(gids[is_singleton_prefix].nunique())
    n_groups_pg_prefix = int(gids[is_cellosaurus_prefix].nunique())

    oi_multi_in_panel = 0
    oi_component_size_ge_2 = 0
    oi_component_size_1 = 0
    if maps is not None:
        cvcl_to_group = maps["cvcl_to_group"]
        depmap_to_cvcl = maps["depmap_to_cvcl"]
        members: dict[str, list[str]] = {}
        for cvcl, root in cvcl_to_group.items():
            members.setdefault(root, []).append(cvcl)
        component_n = {root: len(cvcls) for root, cvcls in members.items()}
        seen_roots: set[str] = set()
        for gid in cells["patient_group_id"].unique():
            if gid.startswith("PG_SINGLETON_") or not gid.startswith("PG_"):
                continue
            root = gid[3:]
            seen_roots.add(root)
            n_comp = int(component_n.get(root, 1))
            if n_comp >= 2:
                oi_component_size_ge_2 += 1
            else:
                oi_component_size_1 += 1
            n_panel = int(cells.loc[cells["patient_group_id"].eq(gid), "cell_id"].nunique())
            if n_panel >= 2:
                oi_multi_in_panel += 1
        n_cells_with_cvcl = int(cells["cell_id"].isin(set(depmap_to_cvcl)).sum())
        n_cells_without_cvcl = int(len(cells) - n_cells_with_cvcl)
    else:
        n_cells_with_cvcl = None
        n_cells_without_cvcl = None

    return {
        "n_groups_pg_cellosaurus_prefix": n_groups_pg_prefix,
        "n_groups_pg_singleton_prefix_no_depmap_xref": n_groups_singleton_prefix,
        "n_groups_other_prefix": int(
            gids[~(gids.str.startswith("PG_"))].nunique()
        ),
        "n_pg_groups_whose_oi_component_has_ge_2_cvcl": oi_component_size_ge_2,
        "n_pg_groups_whose_oi_component_is_a_single_cvcl": oi_component_size_1,
        "n_pg_groups_with_ge_2_panel_cell_lines": oi_multi_in_panel,
        "n_panel_cells_with_cellosaurus_depmap_xref": n_cells_with_cvcl,
        "n_panel_cells_without_cellosaurus_depmap_xref": n_cells_without_cvcl,
    }


def _summarize_lift(ridge: pd.Series, lin: pd.Series) -> dict[str, Any]:
    aligned = pd.concat([ridge.rename("ridge"), lin.rename("lin")], axis=1).dropna()
    lift = aligned["ridge"] - aligned["lin"]
    return {
        "n_drugs": int(len(aligned)),
        "median_two_stage_ridge": float(aligned["ridge"].median()),
        "median_lineage_only": float(aligned["lin"].median()),
        "median_lift": float(lift.median()),
        "n_positive": int((lift > 0).sum()),
        "n_negative": int((lift < 0).sum()),
        "n_tie": int((lift == 0).sum()),
    }


def _part_a(root: Path) -> dict[str, Any]:
    gdsc = pd.read_parquet(_require(root / GDSC_PART))
    ctrp = pd.read_parquet(_require(root / CTRP_PART))
    for frame in (gdsc, ctrp):
        frame["cell_id"] = frame["cell_id"].astype(str)
        frame["patient_group_id"] = frame["patient_group_id"].astype(str)
        frame["split"] = frame["split"].astype(str)

    harm = json.loads(_require(root / HARMONIZE).read_text(encoding="utf-8"))
    maps = None
    maps_path = root / CELLOSAURUS_MAPS
    parse_succeeded = maps_path.is_file() and harm.get("relatedness_source") == "cellosaurus"
    if maps_path.is_file():
        maps = json.loads(maps_path.read_text(encoding="utf-8"))

    def _screen(part: pd.DataFrame, name: str) -> dict[str, Any]:
        full = _panel_block(part, f"{name}_full")
        dev = _panel_block(part.loc[part["split"].eq("development")], f"{name}_development")
        frozen = _panel_block(part.loc[part["split"].eq("frozen")], f"{name}_frozen")
        return {
            "full": full,
            "development": dev,
            "frozen": frozen,
            "straddle": _straddle_count(part),
            "origin": _origin_counts(part, maps),
        }

    return {
        "grouping_source": {
            "relatedness_source_recorded": harm.get("relatedness_source"),
            "cellosaurus_parse_succeeded": bool(parse_succeeded),
            "fallback_used": harm.get("relatedness_source") != "cellosaurus",
            "fallback_path": "DepMap PatientID via assign_patient_groups else-branch",
            "cellosaurus_global": harm.get("cellosaurus"),
            "assignment_rule": (
                "If Cellosaurus parse succeeds: patient_group_id = PG_{OI_component_root} "
                "when the cell has a DepMap CVCL xref, else PG_SINGLETON_{cell_id}. "
                "OI connected components come from Cellosaurus OI ('originates from "
                "same individual') records; isolated CVCLs are 1-node components. "
                "If parse fails: DepMap PatientID (PG_PT_{id}) or PG_SINGLETON_{cell_id}."
            ),
        },
        "gdsc2": _screen(gdsc, "gdsc2"),
        "ctrpv2": _screen(ctrp, "ctrpv2"),
    }


def _part_b(root: Path) -> dict[str, Any]:
    pred = pd.read_parquet(_require(root / V8_PRED))
    pred["drug_id"] = pred["drug_id"].astype(int)
    pred["cell_id"] = pred["cell_id"].astype(str)
    n_per_drug = pred.groupby("drug_id")["cell_id"].nunique()
    excluded_ids = sorted(int(d) for d in n_per_drug.index if int(n_per_drug.loc[d]) < MIN_FROZEN_CELLS)
    kept_ids = sorted(int(d) for d in n_per_drug.index if int(n_per_drug.loc[d]) >= MIN_FROZEN_CELLS)
    all_ids = sorted(int(d) for d in n_per_drug.index)

    v8_metrics = pd.read_parquet(_require(root / V8_METRICS))
    v8_metrics["drug_id"] = v8_metrics["drug_id"].astype(int)
    v8_report = json.loads(_require(root / V8_REPORT).read_text(encoding="utf-8"))
    v11 = json.loads(_require(root / V11_REPORT).read_text(encoding="utf-8"))
    v12 = json.loads(_require(root / V12_REPORT).read_text(encoding="utf-8"))

    v11_n = int(v11["analysis_1_compound_and_hierarchical_bootstrap"]["gdsc2_frozen"]["n_drugs"])
    v11_lift = float(
        v11["analysis_2_leave_one_drug_out_centring"]["gdsc2_frozen"]["medians"]["original"][
            "lift_two_stage_ridge_minus_lineage"
        ]
    )
    v11_lin = float(
        v11["analysis_2_leave_one_drug_out_centring"]["gdsc2_frozen"]["medians"]["original"][
            "lineage_only"
        ]
    )
    v11_ridge = float(
        v11["analysis_2_leave_one_drug_out_centring"]["gdsc2_frozen"]["medians"]["original"][
            "two_stage_ridge"
        ]
    )
    v12_n = int(v11_n)
    v12_point = float(v12["part_c"]["gdsc2_frozen"]["point_median"])

    in_v8_metrics = set(v8_metrics["drug_id"].astype(int))
    excluded_detail = []
    for d in excluded_ids:
        excluded_detail.append(
            {
                "drug_id": int(d),
                "n_frozen_cell_lines": int(n_per_drug.loc[d]),
                "present_in_v8_frozen_predictions": True,
                "present_in_v8_per_drug_metrics": int(d) in in_v8_metrics,
                "present_in_v11_v12_input": True,
            }
        )

    ridge_all = per_drug_spearman(pred, "pred_2s_ridge")
    lin_all = per_drug_spearman(pred, "pred_lineage")
    pred20 = pred.loc[pred["drug_id"].isin(kept_ids)]
    ridge_20 = per_drug_spearman(pred20, "pred_2s_ridge")
    lin_20 = per_drug_spearman(pred20, "pred_lineage")
    all_block = _summarize_lift(ridge_all, lin_all)
    ge20_block = _summarize_lift(ridge_20, lin_20)

    v8_lift = float(v8_report["lift_two_stage_ridge_minus_lineage"]["median"])
    v8_lin = float(v8_report["lineage_only"]["median"])
    v8_ridge = float(v8_report["two_stage_ridge"]["median"])

    residual_ge20 = {
        "median_lift_minus_v8_report": float(ge20_block["median_lift"] - v8_lift),
        "median_lineage_minus_v8_report": float(ge20_block["median_lineage_only"] - v8_lin),
        "median_ridge_minus_v8_report": float(ge20_block["median_two_stage_ridge"] - v8_ridge),
        "n_drugs_minus_v8_evaluated": int(ge20_block["n_drugs"] - int(v8_report["n_drugs_evaluated"])),
    }
    residual_all = {
        "median_lift_minus_v11": float(all_block["median_lift"] - v11_lift),
        "median_lineage_minus_v11": float(all_block["median_lineage_only"] - v11_lin),
        "median_ridge_minus_v11": float(all_block["median_two_stage_ridge"] - v11_ridge),
        "median_lift_minus_v12": float(all_block["median_lift"] - v12_point),
        "n_drugs_minus_v11": int(all_block["n_drugs"] - v11_n),
    }
    explained = (
        abs(residual_ge20["median_lift_minus_v8_report"]) < 1e-12
        and abs(residual_all["median_lift_minus_v11"]) < 1e-12
        and abs(residual_all["median_lift_minus_v12"]) < 1e-12
        and residual_ge20["n_drugs_minus_v8_evaluated"] == 0
        and residual_all["n_drugs_minus_v11"] == 0
    )

    return {
        "v8_rule": {
            "constant": "MIN_FROZEN_CELLS = 20",
            "code": (
                "n_per_drug = frozen_resp.groupby('drug_id')['cell_id'].nunique()\n"
                "excluded = sorted(int(d) for d in n_per_drug.index if int(n_per_drug.loc[d]) < MIN_FROZEN_CELLS)\n"
                "evaluated = [int(d) for d in included if int(d) not in set(excluded)]\n"
                "eval_pred = pred.loc[pred['drug_id'].isin(evaluated)]\n"
                "scores = {name: per_drug_spearman(eval_pred, col) ...}"
            ),
            "file": "src/drugresp/frozen_final.py",
            "n_reported": int(v8_report["n_drugs_evaluated"]),
            "n_excluded_reported": int(v8_report["n_drugs_excluded_n_frozen_lt_20"]),
            "reported_median_lift": v8_lift,
            "reported_median_lineage_only": v8_lin,
            "reported_median_two_stage_ridge": v8_ridge,
        },
        "v11_v12_rule": {
            "code": (
                "v11/v12 load results/runs/v8_frozen_final/frozen_predictions.parquet "
                "and score every unique drug_id in that table. No n>=20 filter is applied. "
                "n_compounds_label = frozen['drug_id'].nunique()."
            ),
            "files": [
                "src/drugresp/robustness.py analysis_1_for_panel / analysis_2_for_panel on frozen",
                "src/drugresp/resampling_audit.py _contrast_block on frozen",
            ],
            "v11_n_drugs": v11_n,
            "v11_median_lift": v11_lift,
            "v11_median_lineage_only": v11_lin,
            "v11_median_two_stage_ridge": v11_ridge,
            "v12_n_drugs_from_same_predictions": v12_n,
            "v12_point_median_lift": v12_point,
        },
        "n_drugs_in_v8_frozen_predictions": int(len(all_ids)),
        "n_drugs_in_v8_per_drug_metrics": int(v8_metrics["drug_id"].nunique()),
        "excluded_by_v8_n_lt_20": excluded_detail,
        "n_excluded_present_in_v8_metrics": int(
            sum(1 for r in excluded_detail if r["present_in_v8_per_drug_metrics"])
        ),
        "recompute_from_v8_predictions": {
            "all_266": all_block,
            "n_ge_20": ge20_block,
        },
        "residual_after_rule": {
            "n_ge_20_vs_v8_report": residual_ge20,
            "all_266_vs_v11_v12": residual_all,
            "difference_fully_explained_by_inclusion_rule": bool(explained),
        },
    }


def run_verification(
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

    prompt1 = verify_prompt1_checksums(root)
    if not prompt1["all_ok"]:
        raise RuntimeError("Prompt 1 checksums failed; halt")
    ctrp_ck = verify_ctrp_checksums(root)
    if not ctrp_ck["all_ok"]:
        raise RuntimeError("CTRP checksums failed; halt")

    LOGGER.info("Part A: patient-group multiplicity")
    part_a = _part_a(root)
    LOGGER.info("Part B: frozen inclusion reconciliation")
    part_b = _part_b(root)

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "no_training": True,
        "prior_runs_modified": False,
        "drug_explorer_touched": False,
        "part_a_patient_group_multiplicity": part_a,
        "part_b_frozen_compound_reconciliation": part_b,
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "ctrp_checksums_ok": ctrp_ck["all_ok"],
        "ctrp_checksums": ctrp_ck,
        "started_utc": t0.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    dest = assert_inside_run_dir(run_dir / "verification.json", run_dir)
    dest.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report
