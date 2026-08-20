"""v17 extras for the Drug Explorer bundle. No training. Reads cached runs only."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drugresp.io_load import sha256_file
from drugresp.resampling_audit import _attach_groups, two_way_interval

LOGGER = logging.getLogger(__name__)

V8 = Path("results/runs/v8_frozen_final")
V9 = Path("results/runs/v9_ctrp_replication")
V10 = Path("results/runs/v10_joint_penalty")
V11 = Path("results/runs/v11_robustness")
V12 = Path("results/runs/v12_resampling_audit")
V14 = Path("results/runs/v14_ctrp_penalty")
V15 = Path("results/runs/v15_ctrp_frozen")
V16 = Path("results/runs/v16_closing_checks")
V7 = Path("results/runs/v7_chemosensitivity")
GDSC2_PART = Path("data/processed/partition.parquet")
CTRP_INCLUSION = Path("data/processed/ctrp/inclusion.json")

ARM_CHART_ORDER = [
    "b3",
    "expression_ridge",
    "shared_std",
    "lineage_only",
    "two_stage_en",
    "joint_unpen",
    "two_stage_ridge",
    "joint_2p",
]
ARM_CHART_LABELS = {
    "b3": "B3",
    "expression_ridge": "expression-ridge",
    "shared_std": "Shared-Std",
    "lineage_only": "lineage-only",
    "two_stage_en": "2S-EN",
    "joint_unpen": "Joint-Unpen",
    "two_stage_ridge": "2S-Ridge",
    "joint_2p": "Joint-2P",
}

RANKING_NOTE = (
    "Default ranking uses the lift-interval lower bound: it penalises imprecise "
    "estimates (section 3.4)."
)
AUC_NOTE = "AUC is area under the viability curve: lower means more sensitive."
PLX_NOTE = (
    "The vemurafenib check uses PLX-4720, the BRAF V600E tool analog, since "
    "GDSC2 has no compound named vemurafenib."
)
REFERENCE_NOTE = (
    "The reproducibility-adjusted reference is an approximation from cross-study "
    "concordance, not a physical bound."
)
PREREG_COMMIT = "1b4aa1b0c75e72c2a8781cabab82ab6ed134c890"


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


def _norm_name(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower()


def git_commit(root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _two_way_from_block(block: dict[str, Any], source_run_id: str) -> dict[str, Any]:
    intervals = block.get("intervals") or {}
    two = intervals.get("two_way") or {}
    if not two and block.get("ci_lo") is not None:
        two = block
    excludes = block.get("excludes_zero")
    if isinstance(excludes, dict):
        excl = bool(excludes.get("two_way"))
    else:
        excl = bool(two.get("excludes_zero"))
    median = block.get("median")
    if median is None:
        median = block.get("point_median", two.get("point_median"))
    drop = two.get("drop") if isinstance(two.get("drop"), dict) else {}
    n_drugs = block.get("n_drugs")
    if n_drugs is None:
        n_drugs = drop.get("n_compounds")
    return {
        "median": _finite(median),
        "n_positive": int(block["n_positive"]) if "n_positive" in block else None,
        "n_negative": int(block["n_negative"]) if "n_negative" in block else None,
        "n_tie": int(block["n_tie"]) if "n_tie" in block else None,
        "n_drugs": int(n_drugs) if n_drugs is not None else None,
        "two_way": {
            "ci_lo": _finite(two.get("ci_lo")),
            "ci_hi": _finite(two.get("ci_hi")),
            "width": _finite(two.get("width")),
            "excludes_zero": excl,
            "n_replicates": int(two["n_replicates"]) if two.get("n_replicates") is not None else 1000,
        },
        "primary": "two_way",
        "source_run_id": source_run_id,
    }


def _v16_lift(v16: dict[str, Any], screen: str, key: str) -> dict[str, Any]:
    return _two_way_from_block(
        v16["part_b_lineage_only_std"][screen]["lifts"][key],
        "v16_closing_checks",
    )


def _arm_median(report: dict[str, Any], *names: str) -> float | None:
    arms = report.get("arms") or report
    for name in names:
        block = arms.get(name) if isinstance(arms, dict) else None
        if isinstance(block, dict) and "median" in block:
            return _finite(block["median"])
        if name in report and isinstance(report[name], dict) and "median" in report[name]:
            return _finite(report[name]["median"])
    return None


def _compute_two_way(
    oof: pd.DataFrame,
    part: pd.DataFrame,
    pred_a: str,
    pred_b: str,
    n_boot: int,
    seed: int,
    source_run_id: str,
) -> dict[str, Any]:
    LOGGER.info("Computing two-way interval %s − %s from cached OOF (no refit)", pred_a, pred_b)
    frame = oof[["cell_id", "drug_id", "fold", "auc", pred_a, pred_b]].copy()
    frame = _attach_groups(frame, part)
    folds = sorted(int(f) for f in frame["fold"].unique())
    two = two_way_interval(
        frame, pred_a, pred_b, folds, n_boot=n_boot, seed=seed, use_exact=False
    )
    return {
        "median": _finite(two.get("point_median")),
        "n_positive": None,
        "n_negative": None,
        "n_tie": None,
        "n_drugs": int(frame["drug_id"].nunique()),
        "two_way": {
            "ci_lo": _finite(two.get("ci_lo")),
            "ci_hi": _finite(two.get("ci_hi")),
            "width": _finite(two.get("width")),
            "excludes_zero": bool(two.get("excludes_zero")),
            "n_replicates": int(two.get("n_replicates") or n_boot),
        },
        "primary": "two_way",
        "source_run_id": source_run_id,
    }


def _ratio_distribution(meta: pd.DataFrame) -> dict[str, Any]:
    arr = pd.to_numeric(meta["lam_x_over_lam_d"], errors="coerce").to_numpy(dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    log10 = np.log10(arr)
    bins = np.linspace(-2, 12, 29)
    counts, edges = np.histogram(log10, bins=bins)
    return {
        "n": int(arr.size),
        "median": _finite(np.median(arr)),
        "q10": _finite(np.quantile(arr, 0.10)),
        "q90": _finite(np.quantile(arr, 0.90)),
        "min": _finite(np.min(arr)),
        "max": _finite(np.max(arr)),
        "histogram": {
            "log10_edges": [float(x) for x in edges],
            "counts": [int(x) for x in counts],
        },
    }


def attach_cross_screen(
    root: Path,
    drugs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    shared = _load_json(root / V9 / "shared_compound_lifts.json")
    v9 = pd.read_parquet(_require(root / V9 / "per_drug_metrics.parquet"))
    v14 = pd.read_parquet(_require(root / V14 / "per_drug_metrics.parquet"))
    v15 = pd.read_parquet(_require(root / V15 / "per_drug_metrics.parquet"))
    v8 = pd.read_parquet(_require(root / V8 / "per_drug_metrics.parquet"))
    oof14 = pd.read_parquet(_require(root / V14 / "oof_predictions.parquet"), columns=["drug_id", "cell_id"])
    n_ctrp = (
        oof14.assign(drug_id=lambda d: d["drug_id"].astype(int), cell_id=lambda d: d["cell_id"].astype(str))
        .groupby("drug_id")["cell_id"]
        .nunique()
    )
    v9 = v9.copy()
    v9["drug_id"] = v9["drug_id"].astype(int)
    v14 = v14.copy()
    v14["drug_id"] = v14["drug_id"].astype(int)
    v15 = v15.copy()
    v15["drug_id"] = v15["drug_id"].astype(int)
    v8 = v8.copy()
    v8["drug_id"] = v8["drug_id"].astype(int)
    v14_idx = v14.set_index("drug_id")
    v15_idx = v15.set_index("drug_id")
    v8_idx = v8.set_index("drug_id")
    v9_by_inchikey: dict[str, Any] = {}
    v9_by_ctrp_drugid: dict[str, Any] = {}
    v9_by_name: dict[str, Any] = {}
    for rec in v9.itertuples(index=False):
        key = rec.inchikey
        if not pd.isna(key):
            v9_by_inchikey[str(key).strip().upper()] = rec
        cid = _norm_name(rec.ctrp_drugid)
        if cid:
            v9_by_ctrp_drugid[cid] = rec
        nm = _norm_name(rec.drug_name)
        if nm:
            v9_by_name[nm] = rec

    def _lookup_v9(point: dict[str, Any]) -> Any:
        inchikey = point.get("inchikey")
        if inchikey:
            rec = v9_by_inchikey.get(str(inchikey).strip().upper())
            if rec is not None:
                return rec
        for raw in (point.get("ctrp_drugid"), point.get("ctrp_name")):
            name = _norm_name(raw)
            if name in v9_by_ctrp_drugid:
                return v9_by_ctrp_drugid[name]
            if name in v9_by_name:
                return v9_by_name[name]
        return None

    v14_report = _load_json(root / V14 / "ctrp_penalty_report.json")
    ctrp_two_way = _two_way_from_block(
        v14_report["lift_over_lineage_only"]["two_stage_ridge"], "v14_ctrp_penalty"
    )
    ctrp_tw = ctrp_two_way["two_way"]

    by_gdsc: dict[int, dict[str, Any]] = {}
    for point in shared.get("points") or []:
        gdsc_id = int(point["gdsc_drug_id"])
        v9row = _lookup_v9(point)
        if v9row is None:
            raise RuntimeError(f"Shared compound gdsc_drug_id={gdsc_id} has no CTRPv2 match")
        ctrp_id = int(v9row.drug_id)
        v14row = v14_idx.loc[ctrp_id] if ctrp_id in v14_idx.index else None
        v15row = v15_idx.loc[ctrp_id] if ctrp_id in v15_idx.index else None
        by_gdsc[gdsc_id] = {
            "in_both_screens": True,
            "ctrp_included": True,
            "ctrp_drug_id": ctrp_id,
            "ctrp_drug_name": None if pd.isna(v9row.drug_name) else str(v9row.drug_name),
            "ctrp_n_cell_lines": int(n_ctrp.loc[ctrp_id]) if ctrp_id in n_ctrp.index else None,
            "ctrp_spearman_lineage_only": _finite(v14row["spearman_lineage_only"]) if v14row is not None else None,
            "ctrp_spearman_two_stage_ridge": _finite(v14row["spearman_two_stage_ridge"]) if v14row is not None else None,
            "ctrp_lift_2sridge_over_lineage": _finite(v14row["two_stage_ridge_minus_lineage"]) if v14row is not None else _finite(point.get("lift_ctrp")),
            "ctrp_lift_2sridge_over_lineage_ci_lo": _finite(ctrp_tw.get("ci_lo")),
            "ctrp_lift_2sridge_over_lineage_ci_hi": _finite(ctrp_tw.get("ci_hi")),
            "ctrp_lift_interval": "two_way",
            "ctrp_frozen_included": bool(v15row is not None),
            "ctrp_frozen_n_cell_lines": int(v15row["n_frozen_cell_lines"]) if v15row is not None else None,
            "ctrp_frozen_lift_joint_unpen_minus_lineage": (
                _finite(v15row["joint_unpen_minus_lineage"]) if v15row is not None else None
            ),
            "ctrp_frozen_lift_joint_2p_minus_lineage": (
                _finite(v15row["joint_2p_minus_lineage"]) if v15row is not None else None
            ),
        }
    expected_shared = int(shared.get("n") or 72)
    if len(by_gdsc) != expected_shared:
        raise RuntimeError(
            f"Expected {expected_shared} shared compounds, mapped {len(by_gdsc)}"
        )

    for rec in drugs:
        extra = by_gdsc.get(int(rec["drug_id"]))
        if extra is None:
            rec.update(
                {
                    "in_both_screens": False,
                    "ctrp_included": False,
                    "ctrp_drug_id": None,
                    "ctrp_drug_name": None,
                    "ctrp_n_cell_lines": None,
                    "ctrp_spearman_lineage_only": None,
                    "ctrp_spearman_two_stage_ridge": None,
                    "ctrp_lift_2sridge_over_lineage": None,
                    "ctrp_lift_2sridge_over_lineage_ci_lo": None,
                    "ctrp_lift_2sridge_over_lineage_ci_hi": None,
                    "ctrp_lift_interval": None,
                    "ctrp_frozen_included": False,
                    "ctrp_frozen_n_cell_lines": None,
                    "ctrp_frozen_lift_joint_unpen_minus_lineage": None,
                    "ctrp_frozen_lift_joint_2p_minus_lineage": None,
                }
            )
        else:
            rec.update(extra)
        did = int(rec["drug_id"])
        if did in v8_idx.index:
            row = v8_idx.loc[did]
            rec["gdsc2_frozen_included"] = True
            rec["gdsc2_frozen_n_cell_lines"] = int(row["n_frozen_cell_lines"])
            rec["gdsc2_frozen_lift_2sridge_over_lineage"] = _finite(row["two_stage_ridge_minus_lineage"])
            rec["gdsc2_frozen_lift_2sridge_over_lineage_ci_lo"] = _finite(row.get("two_stage_ridge_minus_lineage_ci_lo"))
            rec["gdsc2_frozen_lift_2sridge_over_lineage_ci_hi"] = _finite(row.get("two_stage_ridge_minus_lineage_ci_hi"))
        else:
            rec["gdsc2_frozen_included"] = False
            rec["gdsc2_frozen_n_cell_lines"] = None
            rec["gdsc2_frozen_lift_2sridge_over_lineage"] = None
            rec["gdsc2_frozen_lift_2sridge_over_lineage_ci_lo"] = None
            rec["gdsc2_frozen_lift_2sridge_over_lineage_ci_hi"] = None
    return drugs


def build_v17_summary(root: Path, cfg: dict[str, Any], n_drugs_panel: int) -> dict[str, Any]:
    v4 = _load_json(root / Path("results/runs/v4_two_stage_full/two_stage_full_report.json"))
    v10 = _load_json(root / V10 / "joint_penalty_report.json")
    v12 = _load_json(root / V12 / "resampling_audit.json")
    v14 = _load_json(root / V14 / "ctrp_penalty_report.json")
    v15 = _load_json(root / V15 / "ctrp_frozen_report.json")
    v16 = _load_json(root / V16 / "closing_checks.json")
    v7 = _load_json(root / V7 / "chemosensitivity_report.json")
    v11 = _load_json(root / V11 / "robustness_report.json")
    v8 = _load_json(root / V8 / "frozen_final_report.json")
    shared = _load_json(root / V9 / "shared_compound_lifts.json")
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    seed = int(cfg["seed"])

    gdsc_part = pd.read_parquet(root / GDSC2_PART)
    v10_oof = pd.read_parquet(_require(root / V10 / "oof_predictions.parquet"))
    expr_vs_raw = _compute_two_way(
        v10_oof, gdsc_part, "pred_expr_ridge", "pred_lineage", n_boot, seed, "v10_joint_penalty"
    )
    shared_vs_raw = _compute_two_way(
        v10_oof, gdsc_part, "pred_shared_std", "pred_lineage", n_boot, seed, "v10_joint_penalty"
    )

    gdsc_medians = {
        "b3": _arm_median(v4, "b3"),
        "expression_ridge": _arm_median(v10, "expression_ridge"),
        "shared_std": _arm_median(v10, "shared_std"),
        "lineage_only": _arm_median(v10, "lineage_only"),
        "two_stage_en": _arm_median(v10, "two_stage_en"),
        "joint_unpen": _arm_median(v10, "joint_unpen"),
        "two_stage_ridge": _arm_median(v10, "two_stage_ridge"),
        "joint_2p": _arm_median(v10, "joint_2p"),
    }
    ctrp_medians = {
        "b3": _arm_median(v14, "b3"),
        "expression_ridge": _arm_median(v14, "expression_ridge"),
        "shared_std": _arm_median(v14, "shared_std"),
        "lineage_only": _arm_median(v14, "lineage_only"),
        "two_stage_en": _arm_median(v14, "two_stage_en"),
        "joint_unpen": _arm_median(v14, "joint_unpen"),
        "two_stage_ridge": _arm_median(v14, "two_stage_ridge"),
        "joint_2p": _arm_median(v14, "joint_2p"),
    }
    chart_rows = []
    for arm in ARM_CHART_ORDER:
        chart_rows.append(
            {
                "arm": arm,
                "label": ARM_CHART_LABELS[arm],
                "screen": "GDSC2 development",
                "median": gdsc_medians[arm],
            }
        )
        chart_rows.append(
            {
                "arm": arm,
                "label": ARM_CHART_LABELS[arm],
                "screen": "CTRPv2 development",
                "median": ctrp_medians[arm],
            }
        )

    gdsc_meta = pd.read_parquet(_require(root / V10 / "joint_2p_fit_meta.parquet"))
    ctrp_meta = pd.read_parquet(_require(root / V14 / "joint_2p_fit_meta.parquet"))
    gdsc_ratio = _ratio_distribution(gdsc_meta)
    ctrp_ratio = _ratio_distribution(ctrp_meta)

    centred = v7["rescore_after_removing_cell_main_effect"]["centred"]["lift_two_stage_ridge_minus_lineage"]
    loo = v11["analysis_2_leave_one_drug_out_centring"]["gdsc2_development"]["medians"]

    v12_dev = v12["part_c"]["gdsc2_development"]
    v12_frz = v12["part_c"]["gdsc2_frozen"]
    pred = v15["directional_predictions"]

    scale_matched = {
        "note": (
            "Scale-matched decomposition. Lineage-only-Std standardises lineage "
            "indicators exactly as Shared-Std. Two-way intervals are primary."
        ),
        "rows": [
            {
                "contrast": "expression-ridge − lineage-only",
                "gdsc2": expr_vs_raw,
                "ctrp": _two_way_from_block(v14["lift_over_lineage_only"]["expression_ridge"], "v14_ctrp_penalty"),
            },
            {
                "contrast": "Shared-Std − lineage-only",
                "gdsc2": shared_vs_raw,
                "ctrp": _two_way_from_block(v14["lift_over_lineage_only"]["shared_std"], "v14_ctrp_penalty"),
            },
            {
                "contrast": "Shared-Std − Lineage-only-Std",
                "gdsc2": _v16_lift(v16, "gdsc2", "shared_std_minus_lineage_only_std"),
                "ctrp": _v16_lift(v16, "ctrp", "shared_std_minus_lineage_only_std"),
            },
            {
                "contrast": "Joint-Unpen − Lineage-only-Std",
                "gdsc2": _v16_lift(v16, "gdsc2", "joint_unpen_minus_lineage_only_std"),
                "ctrp": _v16_lift(v16, "ctrp", "joint_unpen_minus_lineage_only_std"),
            },
            {
                "contrast": "Joint-2P − Lineage-only-Std",
                "gdsc2": _v16_lift(v16, "gdsc2", "joint_2p_minus_lineage_only_std"),
                "ctrp": _v16_lift(v16, "ctrp", "joint_2p_minus_lineage_only_std"),
            },
        ],
    }

    holdout = {
        "gdsc2_frozen": {
            "source_run_id": "v8_frozen_final",
            "interval_source_run_id": "v12_resampling_audit",
            "n_drugs": int(v8.get("n_drugs_evaluated") or 254),
            "rule": "n ≥ 20 frozen cell lines",
            "lineage_only_median": _finite(v8["lineage_only"]["median"]),
            "two_stage_ridge_median": _finite(v8["two_stage_ridge"]["median"]),
            "lift": _two_way_from_block(v12_frz, "v12_resampling_audit"),
            "metric": "Single within-drug Spearman per compound (no fold average). Zero-variance predictions score 0.0 and are retained.",
        },
        "ctrp_frozen": {
            "source_run_id": "v15_ctrp_frozen",
            "single_use": True,
            "n_drugs": int(v15.get("n_drugs_evaluated") or 482),
            "n_excluded": int(v15.get("n_drugs_excluded_n_frozen_lt_20") or 1),
            "rule": "n ≥ 20 frozen cell lines",
            "preregistration_commit": PREREG_COMMIT,
            "metric": v15.get("metric"),
            "positive_prediction": {
                "name": "Joint-Unpen − lineage-only",
                "held": bool(pred["separate_penalty_positive_two_way_excludes_zero"]["held"]),
                "median": _finite(pred["separate_penalty_positive_two_way_excludes_zero"]["median"]),
                "two_way": {
                    "ci_lo": _finite(pred["separate_penalty_positive_two_way_excludes_zero"]["two_way"]["ci_lo"]),
                    "ci_hi": _finite(pred["separate_penalty_positive_two_way_excludes_zero"]["two_way"]["ci_hi"]),
                    "excludes_zero": bool(
                        pred["separate_penalty_positive_two_way_excludes_zero"]["two_way"]["excludes_zero"]
                    ),
                },
                "statement": pred["separate_penalty_positive_two_way_excludes_zero"]["statement"],
            },
            "negative_prediction": {
                "name": "expression-ridge − lineage-only",
                "held": bool(pred["shared_penalty_negative_two_way_excludes_zero"]["held"]),
                "median": _finite(pred["shared_penalty_negative_two_way_excludes_zero"]["median"]),
                "two_way": {
                    "ci_lo": _finite(pred["shared_penalty_negative_two_way_excludes_zero"]["two_way"]["ci_lo"]),
                    "ci_hi": _finite(pred["shared_penalty_negative_two_way_excludes_zero"]["two_way"]["ci_hi"]),
                    "excludes_zero": bool(
                        pred["shared_penalty_negative_two_way_excludes_zero"]["two_way"]["excludes_zero"]
                    ),
                },
                "statement": pred["shared_penalty_negative_two_way_excludes_zero"]["statement"],
            },
            "conjunctive_criterion_held": False,
        },
    }

    return {
        "ranking_note": RANKING_NOTE,
        "auc_note": AUC_NOTE,
        "plx_note": PLX_NOTE,
        "reference_note": REFERENCE_NOTE,
        "arm_comparison": {
            "order": ARM_CHART_ORDER,
            "labels": ARM_CHART_LABELS,
            "lineage_only_is_baseline": True,
            "shared_penalty_arms": ["b3", "expression_ridge", "shared_std"],
            "separate_penalty_arms": ["two_stage_en", "joint_unpen", "two_stage_ridge", "joint_2p"],
            "rows": chart_rows,
            "source_run_ids": {"gdsc2": "v10_joint_penalty", "ctrp": "v14_ctrp_penalty", "b3_gdsc2": "v4_two_stage_full"},
        },
        "panel_lifts_two_way": {
            "gdsc2_two_stage_ridge_minus_lineage": _two_way_from_block(
                v12_dev["two_stage_ridge_minus_lineage"], "v12_resampling_audit"
            ),
            "gdsc2_joint_2p_minus_lineage": _two_way_from_block(
                v12_dev["joint_2p_minus_lineage"], "v12_resampling_audit"
            ),
            "gdsc2_joint_unpen_minus_lineage": _two_way_from_block(
                v12_dev["joint_unpen_minus_lineage"], "v12_resampling_audit"
            ),
            "ctrp_two_stage_ridge_minus_lineage": _two_way_from_block(
                v14["lift_over_lineage_only"]["two_stage_ridge"], "v14_ctrp_penalty"
            ),
        },
        "scale_matched_decomposition": scale_matched,
        "penalty_asymmetry": {
            "gdsc2": {**gdsc_ratio, "source_run_id": "v10_joint_penalty"},
            "ctrp": {**ctrp_ratio, "source_run_id": "v14_ctrp_penalty"},
            "medians_marked": {"gdsc2": 1083.0, "ctrp": 2593.0},
        },
        "holdout": holdout,
        "validation_extended": {
            "general_chemosensitivity": {
                "source_run_id": "v7_chemosensitivity",
                "original_lift": _finite(
                    v7["rescore_after_removing_cell_main_effect"]["original"][
                        "lift_two_stage_ridge_minus_lineage"
                    ]["median"]
                ),
                "lift_after_removing_cell_main_effect": _finite(centred["median"]),
                "note": "Lift rises to +0.137 when the cell-line main effect is removed.",
            },
            "leave_one_drug_out_centring": {
                "source_run_id": "v11_robustness",
                "original_lift": _finite(loo["original"]["lift_two_stage_ridge_minus_lineage"]),
                "all_drug_centring_lift": _finite(loo["all_drug_centring"]["lift_two_stage_ridge_minus_lineage"]),
                "leave_one_drug_out_lift": _finite(
                    loo["leave_one_drug_out_centring"]["lift_two_stage_ridge_minus_lineage"]
                ),
            },
        },
        "shared_compounds": {
            "n": int(shared.get("n") or 72),
            "source_run_id": "v9_ctrp_replication",
            "spearman": _finite(shared.get("spearman")),
        },
        "n_drugs_panel": n_drugs_panel,
        "interval_note": (
            "Lift intervals on the panel are two-way (pigeonhole) intervals, "
            "the primary interval in the manuscript. Per-compound ranking uses "
            "that compound's lift-interval lower bound (section 3.4)."
        ),
    }


def provenance(root: Path, bundle_date: str, commit: str | None) -> dict[str, Any]:
    items = [
        {"quantity": "GDSC2 development arm medians (B3)", "run_id": "v4_two_stage_full"},
        {"quantity": "GDSC2 development arm medians (expression-ridge, Shared-Std, 2S-EN, 2S-Ridge, Joint-Unpen, Joint-2P, lineage-only)", "run_id": "v10_joint_penalty"},
        {"quantity": "GDSC2 per-compound Spearman, lift, and per-compound lift interval", "run_id": "v4_two_stage_full"},
        {"quantity": "GDSC2 OOF scatter and stage-2 features", "run_id": "v4_two_stage_full"},
        {"quantity": "Reproducibility-adjusted reference", "run_id": "v5_reproducibility"},
        {"quantity": "Sanity checks (vemurafenib/PLX-4720, lapatinib)", "run_id": "v5_sanity"},
        {"quantity": "Lift diagnostics and candidate orderings", "run_id": "v6_lift_diagnostics"},
        {"quantity": "General-chemosensitivity / cell-main-effect removal", "run_id": "v7_chemosensitivity"},
        {"quantity": "GDSC2 frozen holdout (n ≥ 20)", "run_id": "v8_frozen_final"},
        {"quantity": "CTRPv2 development per-compound Spearman and lift; shared-compound set", "run_id": "v9_ctrp_replication"},
        {"quantity": "CTRPv2 development arm medians and two-way lifts", "run_id": "v14_ctrp_penalty"},
        {"quantity": "GDSC2 two-way panel lifts (2S-Ridge, Joint-2P, Joint-Unpen) and GDSC2 frozen two-way", "run_id": "v12_resampling_audit"},
        {"quantity": "Leave-one-drug-out centring", "run_id": "v11_robustness"},
        {"quantity": "CTRPv2 frozen holdout and pre-registered directional predictions", "run_id": "v15_ctrp_frozen"},
        {"quantity": "Lineage-only-Std and scale-matched two-way contrasts", "run_id": "v16_closing_checks"},
        {"quantity": "Negative controls (label shuffle, random features)", "run_id": "v4_shuffle / v4_random_features"},
        {"quantity": "Joint-2P penalty-ratio distributions", "run_id": "v10_joint_penalty (GDSC2), v14_ctrp_penalty (CTRPv2)"},
    ]
    return {
        "bundle_build_utc": bundle_date,
        "git_commit": commit,
        "items": items,
    }


def v17_sources(root: Path) -> list[dict[str, Any]]:
    return [
        _source_record(root, V8 / "frozen_final_report.json", "gdsc2_frozen_holdout", "v8_frozen_final"),
        _source_record(root, V8 / "per_drug_metrics.parquet", "gdsc2_frozen_per_compound", "v8_frozen_final"),
        _source_record(root, V9 / "per_drug_metrics.parquet", "ctrp_per_compound", "v9_ctrp_replication"),
        _source_record(root, V9 / "shared_compound_lifts.json", "shared_compound_set", "v9_ctrp_replication"),
        _source_record(root, V10 / "joint_penalty_report.json", "gdsc2_arm_medians", "v10_joint_penalty"),
        _source_record(root, V10 / "joint_2p_fit_meta.parquet", "gdsc2_penalty_ratio", "v10_joint_penalty"),
        _source_record(root, V10 / "oof_predictions.parquet", "gdsc2_two_way_scale_raw", "v10_joint_penalty"),
        _source_record(root, V11 / "robustness_report.json", "loo_centring", "v11_robustness"),
        _source_record(root, V12 / "resampling_audit.json", "two_way_panel_lifts", "v12_resampling_audit"),
        _source_record(root, V14 / "ctrp_penalty_report.json", "ctrp_arm_medians_two_way", "v14_ctrp_penalty"),
        _source_record(root, V14 / "per_drug_metrics.parquet", "ctrp_development_per_compound", "v14_ctrp_penalty"),
        _source_record(root, V14 / "joint_2p_fit_meta.parquet", "ctrp_penalty_ratio", "v14_ctrp_penalty"),
        _source_record(root, V15 / "ctrp_frozen_report.json", "ctrp_frozen_preregistered_test", "v15_ctrp_frozen"),
        _source_record(root, V15 / "per_drug_metrics.parquet", "ctrp_frozen_per_compound", "v15_ctrp_frozen"),
        _source_record(root, V16 / "closing_checks.json", "scale_matched_decomposition", "v16_closing_checks"),
        _source_record(root, V7 / "chemosensitivity_report.json", "cell_main_effect_removal", "v7_chemosensitivity"),
        _source_record(root, CTRP_INCLUSION, "ctrp_inclusion", "v9_ctrp_replication"),
    ]
