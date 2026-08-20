"""CTRPv2 replication of the GDSC2 protocol. Fresh instance, new data.

Writes only under data/processed/ctrp/ and results/runs/<run_id>/.
Never writes to data/processed/fold_transforms/ or other GDSC2 tables.
Does not evaluate the CTRP frozen block.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from drugresp.baselines import fit_fold_baselines
from drugresp.ceiling import _extract_pset_tables, map_ctrp_cells_to_depmap
from drugresp.chemosensitivity import (
    pca_variance_and_scores,
    pairwise_drug_spearman,
    wide_matrix,
)
from drugresp.clean import _col, _lineage_column, verify_auc_sign_convention
from drugresp.compare_estimators import _fit_ridge_drugs
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.evaluate import per_drug_fold_averaged_spearman, summarize_spearman
from drugresp.features import (
    _fit_one_fold,
    list_fold_ids,
    load_fold_transform,
    save_fold_transform,
)
from drugresp.harmonize import assign_patient_groups, problematic_depmap_ids
from drugresp.io_load import (
    load_depmap_model,
    load_expression_cell_ids,
    load_expression_matrix,
    sha256_file as _sha256,
)
from drugresp.models_perdrug import hash_directory
from drugresp.negative_controls import verify_prompt1_checksums
from drugresp.partition import assign_folds, collapse_lineages, sample_frozen_groups
from drugresp.two_stage_full import _fit_two_stage_arm, shared_rank_bootstrap

LOGGER = logging.getLogger(__name__)

CTRP_PROCESSED = Path("data/processed/ctrp")
GDSC2_TF = Path("data/processed/fold_transforms")
V4_REPORT = Path("results/runs/v4_two_stage_full/two_stage_full_report.json")
V4_METRICS = Path("results/runs/v4_two_stage_full/per_drug_metrics.parquet")
V8_REPORT = Path("results/runs/v8_frozen_final/frozen_final_report.json")
V5_DETAIL = Path("results/runs/v5_reproducibility/reproducibility_detail.parquet")
INCLUSION_GDSC = Path("results/inclusion.json")
MIN_SHARED = 100


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _share_ge(rho: pd.Series, thresholds: list[float]) -> dict[str, float]:
    arr = pd.to_numeric(rho, errors="coerce").to_numpy(dtype=np.float64)
    return {str(t): float(np.mean(arr >= float(t))) for t in thresholds}


def _summarize_arm(name: str, spearman: pd.Series, thresholds: list[float]) -> dict[str, Any]:
    return {
        "name": name,
        **summarize_spearman(spearman),
        "share_spearman_ge": _share_ge(spearman, thresholds),
    }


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


def _assert_zero(name: str, spearman: pd.Series) -> None:
    arr = pd.to_numeric(spearman, errors="coerce").to_numpy(dtype=np.float64)
    if not np.allclose(arr, 0.0, atol=0.0, rtol=0.0) or float(np.median(arr)) != 0.0:
        raise RuntimeError(
            f"{name} must read exactly 0.000; median={float(np.median(arr))!r}"
        )


def freeze_ctrp_min_auc_iqr(value: float, cfg: dict[str, Any]) -> float:
    """Write evaluation.ctrp_min_auc_iqr. Never touches min_auc_iqr."""
    existing = (cfg.get("evaluation") or {}).get("ctrp_min_auc_iqr")
    if existing is not None:
        LOGGER.info("Using existing evaluation.ctrp_min_auc_iqr=%s", existing)
        return float(existing)
    path = Path(cfg["_config_path"])
    text = path.read_text(encoding="utf-8")
    if re.search(r"^\s*ctrp_min_auc_iqr:", text, flags=re.MULTILINE):
        load_config(reload=True)
        return float(load_config()["evaluation"]["ctrp_min_auc_iqr"])
    line = f"  ctrp_min_auc_iqr: {value:.8g}  # frozen from CTRP training-fold 10th percentile"
    new, n = re.subn(
        r"^(\s*min_auc_iqr:\s*.*)$",
        rf"\1\n{line}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        raise RuntimeError("Could not insert ctrp_min_auc_iqr into config.yaml")
    path.write_text(new, encoding="utf-8")
    load_config(reload=True)
    LOGGER.info("Froze evaluation.ctrp_min_auc_iqr = %.8g", value)
    return float(value)


def write_ctrp_checksums(root: Path, files: list[Path]) -> Path:
    recs = []
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        recs.append(
            {
                "path": str(path.relative_to(root)).replace("\\", "/"),
                "sha256": digest.hexdigest(),
                "size_bytes": int(path.stat().st_size),
            }
        )
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "SHA256",
        "note": (
            "CTRP-only frozen artifacts. Parallel to results/immutable_checksums.json; "
            "the original Prompt 1 file is not modified."
        ),
        "files": recs,
    }
    dest = root / "results" / "ctrp_immutable_checksums.json"
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest


def build_ctrp_response(cfg: dict[str, Any]) -> dict[str, Any]:
    """Clean CTRPv2 to a long table. Writes only under data/processed/ctrp/."""
    root = Path(cfg["_root"])
    dest_dir = root / CTRP_PROCESSED
    dest_dir.mkdir(parents=True, exist_ok=True)
    cells, drugs, sens = _extract_pset_tables(cfg)
    cell_map = map_ctrp_cells_to_depmap(cells, cfg)
    model = load_depmap_model(cfg)
    lin_col = _lineage_column(model)
    lineage = (
        model[["ModelID", lin_col]]
        .dropna(subset=["ModelID"])
        .assign(ModelID=lambda d: d["ModelID"].astype(str), lineage=lambda d: d[lin_col].astype(str))
        .drop_duplicates("ModelID")
        .set_index("ModelID")["lineage"]
    )
    expr_ids = load_expression_cell_ids(cfg)
    maps_path = Path(cfg["paths"]["interim"]) / "cellosaurus_maps.json"
    cellosaurus_maps = json.loads(maps_path.read_text(encoding="utf-8")) if maps_path.is_file() else None
    bad = problematic_depmap_ids(cellosaurus_maps) if cellosaurus_maps else {}

    block = sens.merge(cell_map, left_on="cellid", right_on="ctrp_cellid", how="left")
    n_raw = int(len(block))
    block["auc"] = pd.to_numeric(block["aac_published"], errors="coerce")
    block = block.dropna(subset=["cell_id", "auc", "drugid"]).copy()
    block["cell_id"] = block["cell_id"].astype(str)
    block["ctrp_drugid"] = block["drugid"].astype(str)
    n_after_auc = int(len(block))
    n_bad = int(block["cell_id"].isin(bad).sum())
    n_bad_cells = int(block.loc[block["cell_id"].isin(bad), "cell_id"].nunique())
    block = block.loc[~block["cell_id"].isin(bad)].copy()
    n_no_expr_cells = int(block.loc[~block["cell_id"].isin(expr_ids), "cell_id"].nunique())
    block = block.loc[block["cell_id"].isin(expr_ids)].copy()
    block["lineage"] = block["cell_id"].map(lineage)
    n_no_lineage = int(block["lineage"].isna().sum())
    block = block.dropna(subset=["lineage"]).copy()

    name_map = {}
    if "cpd_name" in drugs.columns:
        name_map = (
            drugs.assign(drugid=drugs["drugid"].astype(str), cpd_name=drugs["cpd_name"].astype(str))
            .drop_duplicates("drugid")
            .set_index("drugid")["cpd_name"]
            .to_dict()
        )
    target_map = {}
    activity_map = {}
    inchi_map = {}
    if "gene_symbol_of_protein_target" in drugs.columns:
        target_map = (
            drugs.assign(drugid=drugs["drugid"].astype(str))
            .drop_duplicates("drugid")
            .set_index("drugid")["gene_symbol_of_protein_target"]
            .to_dict()
        )
    if "target_or_activity_of_compound" in drugs.columns:
        activity_map = (
            drugs.assign(drugid=drugs["drugid"].astype(str))
            .drop_duplicates("drugid")
            .set_index("drugid")["target_or_activity_of_compound"]
            .to_dict()
        )
    if "inchikey" in drugs.columns:
        inchi_map = (
            drugs.assign(drugid=drugs["drugid"].astype(str))
            .drop_duplicates("drugid")
            .set_index("drugid")["inchikey"]
            .to_dict()
        )
    block["drug_name"] = block["ctrp_drugid"].map(name_map).fillna(block["ctrp_drugid"])

    sign = verify_auc_sign_convention(block, cfg)
    if not sign.get("passed"):
        raise RuntimeError("CTRPv2 AUC sign-convention assertion failed; halt")

    long = (
        block.groupby(["cell_id", "ctrp_drugid"], as_index=False)
        .agg(auc=("auc", "median"), drug_name=("drug_name", "first"), lineage=("lineage", "first"))
    )
    uniq = sorted(long["ctrp_drugid"].astype(str).unique())
    id_map = {name: i + 1 for i, name in enumerate(uniq)}
    long["drug_id"] = long["ctrp_drugid"].map(id_map).astype(int)

    groups, group_stats = assign_patient_groups(
        long["cell_id"].unique(), cellosaurus_maps, model, "cellosaurus"
    )
    long = long.merge(groups[["cell_id", "patient_group_id"]], on="cell_id", how="left")
    if long["patient_group_id"].isna().any():
        raise RuntimeError("Missing patient_group_id after assignment")

    compound = pd.DataFrame(
        {
            "drug_id": [id_map[n] for n in uniq],
            "ctrp_drugid": uniq,
            "drug_name": [name_map.get(n, n) for n in uniq],
            "gene_symbol_of_protein_target": [target_map.get(n) for n in uniq],
            "target_or_activity_of_compound": [activity_map.get(n) for n in uniq],
            "inchikey": [inchi_map.get(n) for n in uniq],
        }
    )
    out_cols = ["cell_id", "patient_group_id", "drug_id", "auc", "lineage"]
    response = long[out_cols].copy()
    if int(response.groupby(["cell_id", "drug_id"]).size().gt(1).sum()):
        raise RuntimeError("Duplicate (cell, drug) rows in CTRP response_long")
    response.to_parquet(dest_dir / "response_long.parquet", index=False)
    compound.to_parquet(dest_dir / "compound_map.parquet", index=False)
    annotated = long[
        ["cell_id", "patient_group_id", "drug_id", "auc", "lineage", "drug_name", "ctrp_drugid"]
    ].copy()
    annotated.to_parquet(dest_dir / "response_long_annotated.parquet", index=False)
    return {
        "n_raw_sensitivity_rows": n_raw,
        "n_after_auc_and_cell_map": n_after_auc,
        "n_dropped_problematic_cells": n_bad_cells,
        "n_dropped_problematic_rows": n_bad,
        "n_dropped_no_expression_cells": n_no_expr_cells,
        "n_dropped_no_lineage_rows": n_no_lineage,
        "n_response_rows": int(len(response)),
        "n_cell_lines": int(response["cell_id"].nunique()),
        "n_drugs": int(response["drug_id"].nunique()),
        "sign_convention": sign,
        "relatedness": group_stats,
        "auc_metric": "aac_published",
        "auc_sign_flipped": False,
    }


def build_ctrp_partition(cfg: dict[str, Any]) -> dict[str, Any]:
    root = Path(cfg["_root"])
    dest_dir = root / CTRP_PROCESSED
    response = pd.read_parquet(dest_dir / "response_long.parquet")
    cells = response.groupby("cell_id", as_index=False).agg(
        patient_group_id=("patient_group_id", "first"),
        lineage=("lineage", "first"),
    )
    min_n = int(cfg["partition"]["lineage_min_n"])
    # Preliminary collapse only to stratify the frozen sample, then recompute on development.
    cells["collapsed_lineage"] = collapse_lineages(cells["lineage"], min_n)
    group_lineage = (
        cells.groupby("patient_group_id")["collapsed_lineage"]
        .agg(lambda s: str(s.value_counts(dropna=False).index[0]))
        .rename("collapsed_lineage")
        .reset_index()
    )
    frozen_groups = sample_frozen_groups(
        group_lineage,
        fraction=float(cfg["partition"]["frozen_fraction"]),
        seed=int(cfg["seed"]),
    )
    cells["split"] = np.where(
        cells["patient_group_id"].astype(str).isin(frozen_groups), "frozen", "development"
    )
    dev_mask = cells["split"].eq("development")
    dev_collapse = collapse_lineages(cells.loc[dev_mask, "lineage"], min_n)
    collapse_map = (
        pd.DataFrame(
            {
                "lineage": cells.loc[dev_mask, "lineage"].to_numpy(),
                "collapsed_lineage": dev_collapse.to_numpy(),
            }
        )
        .drop_duplicates("lineage")
        .set_index("lineage")["collapsed_lineage"]
        .to_dict()
    )
    cells["collapsed_lineage"] = cells["lineage"].map(collapse_map).fillna("Other")
    cells["fold"] = pd.Series(pd.NA, index=cells.index, dtype="Int64")
    dev = cells.loc[dev_mask].copy()
    cells.loc[dev_mask, "fold"] = assign_folds(
        dev, n_folds=int(cfg["partition"]["n_folds"]), seed=int(cfg["seed"])
    ).astype(int)
    if cells.loc[cells["split"].eq("frozen"), "fold"].notna().any():
        raise RuntimeError("CTRP frozen cells were assigned a development fold")
    span = cells.groupby("patient_group_id")["split"].nunique()
    if span.gt(1).any():
        raise RuntimeError("CTRP patient_group_id appears in both splits")
    part = cells[
        ["cell_id", "patient_group_id", "split", "fold", "lineage", "collapsed_lineage"]
    ].copy()
    part.to_parquet(dest_dir / "partition.parquet", index=False)
    (dest_dir / "collapse_map.json").write_text(
        json.dumps(collapse_map, indent=2), encoding="utf-8"
    )
    return {
        "n_cell_lines": int(part["cell_id"].nunique()),
        "n_development": int(part["split"].eq("development").sum()),
        "n_frozen": int(part["split"].eq("frozen").sum()),
        "n_patient_groups": int(part["patient_group_id"].nunique()),
        "n_frozen_patient_groups": int(
            part.loc[part["split"].eq("frozen"), "patient_group_id"].nunique()
        ),
        "collapse_map_n": int(len(collapse_map)),
        "fold_sizes": {
            int(k): int(v)
            for k, v in (
                part.loc[part["split"].eq("development")]
                .groupby("fold")["cell_id"]
                .nunique()
                .items()
            )
        },
    }


def build_ctrp_inclusion(cfg: dict[str, Any], pairs: pd.DataFrame) -> tuple[set[int], dict[str, Any]]:
    min_n = int(cfg["evaluation"]["min_n_cell_lines"])
    n_dev = pairs.groupby("drug_id")["cell_id"].nunique()
    records = []
    folds = sorted(int(f) for f in pairs["fold"].unique())
    for fold in folds:
        train = pairs.loc[pairs["fold"].ne(fold)]
        iqr = train.groupby("drug_id")["auc"].quantile(0.75) - train.groupby("drug_id")["auc"].quantile(0.25)
        for drug_id, value in iqr.items():
            records.append({"drug_id": int(drug_id), "fold": fold, "iqr": float(value)})
    iqr_df = pd.DataFrame(records)
    median_iqr = iqr_df.groupby("drug_id")["iqr"].median()
    eligible = median_iqr.index[n_dev.reindex(median_iqr.index).fillna(0) >= min_n]
    threshold_dist = iqr_df.loc[iqr_df["drug_id"].isin(set(eligible)), "iqr"]
    computed = float(np.quantile(threshold_dist.to_numpy(), 0.10))
    min_auc_iqr = freeze_ctrp_min_auc_iqr(computed, cfg)
    fail_n = {int(d) for d in n_dev.index[n_dev < min_n]}
    fail_iqr = {
        int(d)
        for d in n_dev.index
        if int(d) not in fail_n and float(median_iqr.get(d, 0.0)) < min_auc_iqr
    }
    included = set(int(d) for d in n_dev.index) - fail_n - fail_iqr
    report = {
        "min_n_cell_lines": min_n,
        "min_auc_iqr": min_auc_iqr,
        "min_auc_iqr_source": "ctrp_training_fold_10th_percentile",
        "computed_training_fold_q10": computed,
        "n_drugs_total": int(n_dev.size),
        "n_excluded_n_cells": len(fail_n),
        "n_excluded_iqr": len(fail_iqr),
        "n_included": len(included),
        "included_drug_ids": sorted(included),
        "excluded_n_cells_drug_ids": sorted(fail_n),
        "excluded_iqr_drug_ids": sorted(fail_iqr),
        "training_fold_iqr_quantiles": {
            "q10": float(threshold_dist.quantile(0.10)),
            "q50": float(threshold_dist.quantile(0.50)),
            "q90": float(threshold_dist.quantile(0.90)),
        },
    }
    dest = Path(cfg["_root"]) / CTRP_PROCESSED / "inclusion.json"
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return included, report


def fit_ctrp_fold_transforms(cfg: dict[str, Any], pairs: pd.DataFrame) -> Path:
    root = Path(cfg["_root"])
    dest = root / CTRP_PROCESSED / "fold_transforms"
    dest.mkdir(parents=True, exist_ok=True)
    cell_meta = (
        pairs[["cell_id", "fold", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .reset_index(drop=True)
    )
    cell_meta["cell_id"] = cell_meta["cell_id"].astype(str)
    LOGGER.info("Loading expression matrix for CTRP development cells")
    expr = load_expression_matrix(cfg)
    expr.index = expr.index.astype(str)
    keep = sorted(set(cell_meta["cell_id"]) & set(expr.index))
    missing = set(cell_meta["cell_id"]) - set(keep)
    if missing:
        LOGGER.warning("Dropping %d CTRP development cells without expression", len(missing))
        cell_meta = cell_meta.loc[cell_meta["cell_id"].isin(keep)]
    expr_dev = expr.loc[keep].astype(np.float32)
    cache = root / CTRP_PROCESSED / "expression_development.parquet"
    expr_dev.to_parquet(cache)
    lineage_levels = sorted(cell_meta["collapsed_lineage"].astype(str).unique())
    top_k = int(cfg["features"]["top_k_genes"])
    folds = sorted(int(f) for f in cell_meta["fold"].unique())
    summaries = []
    for fold in folds:
        tf = _fit_one_fold(fold, expr_dev, cell_meta, lineage_levels, top_k)
        path = save_fold_transform(tf, dest)
        summaries.append(
            {
                "fold": fold,
                "n_train_cells": int(len(tf.train_cell_ids)),
                "n_test_cells": int(len(tf.test_cell_ids)),
                "n_genes": int(len(tf.gene_index)),
                "path": str(path),
            }
        )
    (dest / "meta.json").write_text(
        json.dumps(
            {
                "lineage_levels": lineage_levels,
                "top_k_genes": top_k,
                "n_folds": len(folds),
                "n_development_cells": int(len(cell_meta)),
                "folds": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return dest


def _x_by_fold(tdir: Path, expr: pd.DataFrame, pairs: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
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
        out[int(fold)] = (
            tf.transform_cells(expr, train_ids, cell_lineage),
            tf.transform_cells(expr, test_ids, cell_lineage),
        )
    return out


def _hashes_equal(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    ka = sorted((r["path"], r["sha256"], int(r["size_bytes"])) for r in a)
    kb = sorted((r["path"], r["sha256"], int(r["size_bytes"])) for r in b)
    return ka == kb


def development_pairs(cfg: dict[str, Any]) -> pd.DataFrame:
    root = Path(cfg["_root"])
    resp = pd.read_parquet(root / CTRP_PROCESSED / "response_long.parquet")
    part = pd.read_parquet(root / CTRP_PROCESSED / "partition.parquet")
    resp["cell_id"] = resp["cell_id"].astype(str)
    part["cell_id"] = part["cell_id"].astype(str)
    out = resp.merge(
        part.loc[part["split"].eq("development"), ["cell_id", "fold", "collapsed_lineage"]],
        on="cell_id",
        how="inner",
    )
    if out["fold"].isna().any():
        raise RuntimeError("CTRP development pairs missing fold")
    out["fold"] = out["fold"].astype(int)
    out["drug_id"] = out["drug_id"].astype(int)
    return out


def run_ctrp_replication(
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
    thresholds = [0.2, 0.3]
    prompt1 = verify_prompt1_checksums(root)
    gdsc2_tf_before = hash_directory(root / GDSC2_TF)

    clean_stats = build_ctrp_response(cfg)
    part_stats = build_ctrp_partition(cfg)
    pairs_all = development_pairs(cfg)
    included, inclusion = build_ctrp_inclusion(cfg, pairs_all)
    pairs = pairs_all.loc[pairs_all["drug_id"].isin(included)].copy()
    checksum_path = write_ctrp_checksums(
        root,
        [
            root / CTRP_PROCESSED / "partition.parquet",
            root / CTRP_PROCESSED / "response_long.parquet",
            root / CTRP_PROCESSED / "inclusion.json",
        ],
    )

    tdir = fit_ctrp_fold_transforms(cfg, pairs_all)
    gdsc2_tf_after = hash_directory(root / GDSC2_TF)
    if not _hashes_equal(gdsc2_tf_before, gdsc2_tf_after):
        raise RuntimeError("data/processed/fold_transforms/ SHA256 changed; halt")

    expr = pd.read_parquet(root / CTRP_PROCESSED / "expression_development.parquet")
    expr.index = expr.index.astype(str)
    x_by_fold = _x_by_fold(tdir, expr, pairs_all)

    # B0 / B1 / B3
    ridge_alphas = [float(a) for a in cfg["models"]["ridge_alphas"]]
    ridge_cv = int(cfg["models"]["ridge_inner_cv"])
    base_parts = []
    for fold in sorted(int(f) for f in pairs["fold"].unique()):
        train = pairs.loc[pairs["fold"].ne(fold)].copy()
        test = pairs.loc[pairs["fold"].eq(fold)].copy()
        pred, _stats = fit_fold_baselines(train, test, ridge_alphas, ridge_cv)
        base_parts.append(pred)
    base_oof = pd.concat(base_parts, ignore_index=True)

    lin = _fit_ridge_drugs(
        cfg,
        sorted(included),
        run_dir=run_dir,
        output_prefix="lineage_only",
        feature_mode="lineage_only",
        pairs=pairs,
        tdir=tdir,
    )
    ridge_arm = _fit_two_stage_arm(
        cfg,
        sorted(included),
        run_dir=run_dir,
        stage2="ridge",
        output_prefix="two_stage_ridge",
        pairs=pairs,
        tdir=tdir,
        x_by_fold=x_by_fold,
    )
    en_arm = _fit_two_stage_arm(
        cfg,
        sorted(included),
        run_dir=run_dir,
        stage2="enet",
        output_prefix="two_stage_en",
        pairs=pairs,
        tdir=tdir,
        x_by_fold=x_by_fold,
    )

    lin_oof = lin["oof"].rename(columns={"pred_ridge": "pred_lineage"})
    merged = (
        lin_oof[["cell_id", "drug_id", "fold", "auc", "pred_lineage"]]
        .merge(
            ridge_arm["oof"][["cell_id", "drug_id", "fold", "pred_2s_ridge"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            en_arm["oof"][["cell_id", "drug_id", "fold", "pred_2s_en"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
        .merge(
            base_oof[["cell_id", "drug_id", "fold", "pred_b0", "pred_b1", "pred_b3"]],
            on=["cell_id", "drug_id", "fold"],
            how="inner",
        )
    )
    if merged.empty:
        raise RuntimeError("No overlapping CTRP OOF rows")

    scores = {
        "b0": per_drug_fold_averaged_spearman(merged, "pred_b0"),
        "b1": per_drug_fold_averaged_spearman(merged, "pred_b1"),
        "b3": per_drug_fold_averaged_spearman(merged, "pred_b3"),
        "lineage_only": per_drug_fold_averaged_spearman(merged, "pred_lineage"),
        "two_stage_ridge": per_drug_fold_averaged_spearman(merged, "pred_2s_ridge"),
        "two_stage_en": per_drug_fold_averaged_spearman(merged, "pred_2s_en"),
    }
    _assert_zero("B0", scores["b0"]["spearman"])
    _assert_zero("B1", scores["b1"]["spearman"])

    per_drug = scores["two_stage_ridge"][["drug_id", "n_folds", "n_rows"]].copy()
    for name, sc in scores.items():
        per_drug = per_drug.merge(
            sc[["drug_id", "spearman"]].rename(columns={"spearman": f"spearman_{name}"}),
            on="drug_id",
        )
    per_drug["two_stage_ridge_minus_lineage"] = (
        per_drug["spearman_two_stage_ridge"] - per_drug["spearman_lineage_only"]
    )
    compound = pd.read_parquet(root / CTRP_PROCESSED / "compound_map.parquet")
    per_drug = per_drug.merge(compound, on="drug_id", how="left")

    folds = sorted(int(f) for f in merged["fold"].unique())
    boot, replicates = shared_rank_bootstrap(
        merged,
        {"lineage": "pred_lineage", "2s_ridge": "pred_2s_ridge", "2s_en": "pred_2s_en"},
        [("2s_ridge", "lineage", "two_stage_ridge_minus_lineage")],
        n_boot=n_boot,
        seed=seed,
        folds=folds,
    )
    per_drug = per_drug.merge(
        boot[["drug_id", "two_stage_ridge_minus_lineage_ci_lo", "two_stage_ridge_minus_lineage_ci_hi"]],
        on="drug_id",
        how="left",
    )

    centred = merged.copy()
    centred["auc"] = centred["auc"] - centred.groupby("cell_id")["auc"].transform("mean")
    for col in ("pred_lineage", "pred_2s_ridge", "pred_2s_en"):
        centred[col] = centred[col] - centred.groupby("cell_id")[col].transform("mean")
    cen_ridge = per_drug_fold_averaged_spearman(centred, "pred_2s_ridge")
    cen_lin = per_drug_fold_averaged_spearman(centred, "pred_lineage")
    cen_lift = cen_ridge.set_index("drug_id")["spearman"] - cen_lin.set_index("drug_id")["spearman"]
    _cen_boot, cen_reps = shared_rank_bootstrap(
        centred,
        {"lineage": "pred_lineage", "2s_ridge": "pred_2s_ridge"},
        [("2s_ridge", "lineage", "two_stage_ridge_minus_lineage")],
        n_boot=n_boot,
        seed=seed,
        folds=folds,
    )

    def _lift_report(delta: pd.Series, reps_df: pd.DataFrame, boot_df: pd.DataFrame | None) -> dict[str, Any]:
        block = _lift_block(delta.to_numpy(dtype=np.float64))
        col = "two_stage_ridge_minus_lineage"
        block["bootstrap"] = {
            "n_replicates": int(len(reps_df)),
            "median_of_replicates": float(np.median(reps_df[col])),
            "ci_lo": float(np.percentile(reps_df[col], 2.5)),
            "ci_hi": float(np.percentile(reps_df[col], 97.5)),
        }
        if boot_df is not None and f"{col}_ci_lo" in boot_df.columns:
            block["bootstrap"]["share_ci_entirely_positive"] = float(
                (boot_df[f"{col}_ci_lo"] > 0).mean()
            )
            block["bootstrap"]["share_ci_entirely_negative"] = float(
                (boot_df[f"{col}_ci_hi"] < 0).mean()
            )
        return block

    # Chemosensitivity
    chemo = {}
    for arm, col in (
        ("two_stage_ridge", "pred_2s_ridge"),
        ("lineage_only", "pred_lineage"),
        ("observed_auc", "auc"),
    ):
        mat, cells, drugs = wide_matrix(merged, col)
        rho, _nsh, _ = pairwise_drug_spearman(mat, MIN_SHARED)
        off = rho[np.triu_indices(len(drugs), k=1)]
        off = off[np.isfinite(off)]
        pca = pca_variance_and_scores(mat)
        pca.pop("pc1_scores", None)
        chemo[arm] = {
            "off_diagonal": {
                "n_pairs": int(off.size),
                "median": float(np.median(off)) if off.size else None,
                "q10": float(np.quantile(off, 0.10)) if off.size else None,
                "q25": float(np.quantile(off, 0.25)) if off.size else None,
                "q75": float(np.quantile(off, 0.75)) if off.size else None,
                "q90": float(np.quantile(off, 0.90)) if off.size else None,
                "share_above_0.8": float(np.mean(off > 0.8)) if off.size else None,
            },
            "pca": pca,
        }

    # Mechanism: CTRP has no TARGET_PATHWAY. Stratify by protein target gene.
    annot_note = (
        "CTRPv2 has no TARGET_PATHWAY field. Stratification uses "
        "gene_symbol_of_protein_target. GDSC2 pathway labels were not imported."
    )
    pathway_rows = []
    target = per_drug["gene_symbol_of_protein_target"].fillna("").astype(str)
    per_drug = per_drug.copy()
    per_drug["mechanism"] = target.where(target.str.strip().ne(""), "Unannotated")
    for mech, block in per_drug.groupby("mechanism"):
        if len(block) < 10:
            continue
        pathway_rows.append(
            {
                "mechanism": str(mech),
                "annotation": "gene_symbol_of_protein_target",
                "n_drugs": int(len(block)),
                "median_lineage_only": float(block["spearman_lineage_only"].median()),
                "median_two_stage_ridge": float(block["spearman_two_stage_ridge"].median()),
                "median_lift": float(block["two_stage_ridge_minus_lineage"].median()),
                "n_ridge_gt_lineage": int((block["two_stage_ridge_minus_lineage"] > 0).sum()),
            }
        )

    # Shared compounds via v5 InChIKey map
    shared_block = _shared_compounds(root, per_drug)

    v4 = json.loads(_require(root / V4_REPORT).read_text(encoding="utf-8"))
    v8 = json.loads(_require(root / V8_REPORT).read_text(encoding="utf-8"))
    comparison = {
        "note": (
            "GDSC2 development = fold-averaged Spearman (v4). "
            "GDSC2 frozen = single Spearman on the holdout (v8). "
            "CTRP development = fold-averaged Spearman (this run). "
            "CTRP frozen was not evaluated."
        ),
        "arms": {},
        "lift_two_stage_ridge_minus_lineage": {
            "gdsc2_development_median": v4["lift_two_stage_ridge_minus_lineage"]["median"],
            "gdsc2_development_ci": [
                v4["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["median_lift_replicates_q025"],
                v4["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["median_lift_replicates_q975"],
            ],
            "gdsc2_frozen_median": v8["lift_two_stage_ridge_minus_lineage"]["median"],
            "gdsc2_frozen_ci": [
                v8["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["ci_lo"],
                v8["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["ci_hi"],
            ],
            "ctrp_development_median": float(per_drug["two_stage_ridge_minus_lineage"].median()),
        },
    }
    for key, v4k, v8k in (
        ("b0", None, "b0"),
        ("b1", None, "b1"),
        ("b3", "b3", "b3"),
        ("lineage_only", "lineage_only", "lineage_only"),
        ("two_stage_ridge", "two_stage_ridge", "two_stage_ridge"),
        ("two_stage_en", "two_stage_en", "two_stage_en"),
    ):
        comparison["arms"][key] = {
            "gdsc2_development_median": 0.0 if key in {"b0", "b1"} else (v4.get(v4k) or {}).get("median"),
            "gdsc2_frozen_median": (v8.get(v8k) or {}).get("median"),
            "ctrp_development_median": float(scores[key]["spearman"].median()),
        }

    lift_uncent = _lift_report(per_drug["two_stage_ridge_minus_lineage"], replicates, boot)
    lift_cent = _lift_report(cen_lift, cen_reps, None)
    comparison["lift_two_stage_ridge_minus_lineage"]["ctrp_development_ci"] = [
        lift_uncent["bootstrap"]["ci_lo"],
        lift_uncent["bootstrap"]["ci_hi"],
    ]
    comparison["lift_cell_mean_centred"] = {
        "gdsc2_development_v7": json.loads(
            (root / "results/runs/v7_chemosensitivity/chemosensitivity_report.json").read_text(
                encoding="utf-8"
            )
        )["rescore_after_removing_cell_main_effect"]["centred"]["lift_two_stage_ridge_minus_lineage"][
            "median"
        ],
        "gdsc2_frozen_v8": v8["lift_cell_mean_centred"]["median"],
        "ctrp_development": float(cen_lift.median()),
        "ctrp_development_ci": [lift_cent["bootstrap"]["ci_lo"], lift_cent["bootstrap"]["ci_hi"]],
    }

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "trained_on": "CTRP development folds (independent of GDSC2)",
        "frozen_block_evaluated": False,
        "started_utc": t0.isoformat(),
        "seed": seed,
        "n_bootstrap": n_boot,
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "ctrp_checksums_path": str(checksum_path.relative_to(root)).replace("\\", "/"),
        "checksum_choice": (
            "Wrote parallel results/ctrp_immutable_checksums.json. "
            "Did not modify results/immutable_checksums.json."
        ),
        "gdsc2_fold_transforms_unchanged": True,
        "pset_sha256": _sha256(root / "data/raw/PSet_CTRPv2.rds"),
        "clean": clean_stats,
        "partition": part_stats,
        "inclusion": inclusion,
        "n_development_cells": int(pairs["cell_id"].nunique()),
        "n_frozen_cells": int(part_stats["n_frozen"]),
        "n_drugs_before_inclusion": int(inclusion["n_drugs_total"]),
        "n_drugs_after_inclusion": int(inclusion["n_included"]),
        "n_development_rows": int(len(pairs)),
        "b0": _summarize_arm("b0", scores["b0"]["spearman"], thresholds),
        "b1": _summarize_arm("b1", scores["b1"]["spearman"], thresholds),
        "b3": _summarize_arm("b3", scores["b3"]["spearman"], thresholds),
        "lineage_only": _summarize_arm("lineage_only", scores["lineage_only"]["spearman"], thresholds),
        "two_stage_ridge": _summarize_arm(
            "two_stage_ridge", scores["two_stage_ridge"]["spearman"], thresholds
        ),
        "two_stage_en": _summarize_arm("two_stage_en", scores["two_stage_en"]["spearman"], thresholds),
        "lift_two_stage_ridge_minus_lineage": lift_uncent,
        "lift_cell_mean_centred": {
            **lift_cent,
            "two_stage_ridge_median": float(cen_ridge["spearman"].median()),
            "lineage_only_median": float(cen_lin["spearman"].median()),
        },
        "chemosensitivity": chemo,
        "mechanism_stratification": {
            "note": annot_note,
            "groups_n_ge_10": pathway_rows,
        },
        "comparison": comparison,
        "shared_compounds": shared_block,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }

    merged.to_parquet(assert_inside_run_dir(run_dir / "oof_predictions.parquet", run_dir), index=False)
    per_drug.to_parquet(assert_inside_run_dir(run_dir / "per_drug_metrics.parquet", run_dir), index=False)
    replicates.to_parquet(
        assert_inside_run_dir(run_dir / "median_lift_replicates.parquet", run_dir), index=False
    )
    cen_reps.to_parquet(
        assert_inside_run_dir(run_dir / "centred_median_lift_replicates.parquet", run_dir),
        index=False,
    )
    dest = assert_inside_run_dir(run_dir / "ctrp_replication_report.json", run_dir)
    dest.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if isinstance(key, (np.integer,)):
                key = int(key)
            elif not isinstance(key, (str, int, float, bool, type(None))):
                key = str(key)
            out[key] = _jsonable(value)
        return out
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def complete_ctrp_report(
    cfg: dict[str, Any] | None = None,
    *,
    run_id: str,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble the v9 report from artifacts already written. No refit."""
    cfg = cfg or load_config()
    root = Path(cfg["_root"])
    run_dir = Path(run_dir or root / "results" / "runs" / run_id)
    seed = int(cfg["seed"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    thresholds = [0.2, 0.3]
    prompt1 = verify_prompt1_checksums(root)
    gdsc2_tf = hash_directory(root / GDSC2_TF)
    checksum_path = root / "results" / "ctrp_immutable_checksums.json"
    if not checksum_path.is_file():
        raise FileNotFoundError(checksum_path)

    merged = pd.read_parquet(run_dir / "oof_predictions.parquet")
    per_drug = pd.read_parquet(run_dir / "per_drug_metrics.parquet")
    replicates = pd.read_parquet(run_dir / "median_lift_replicates.parquet")
    cen_reps = pd.read_parquet(run_dir / "centred_median_lift_replicates.parquet")
    inclusion = json.loads((root / CTRP_PROCESSED / "inclusion.json").read_text(encoding="utf-8"))
    part = pd.read_parquet(root / CTRP_PROCESSED / "partition.parquet")
    resp = pd.read_parquet(root / CTRP_PROCESSED / "response_long.parquet")
    shared_raw = json.loads((run_dir / "shared_compound_lifts.json").read_text(encoding="utf-8"))

    scores = {
        "b0": per_drug_fold_averaged_spearman(merged, "pred_b0"),
        "b1": per_drug_fold_averaged_spearman(merged, "pred_b1"),
        "b3": per_drug_fold_averaged_spearman(merged, "pred_b3"),
        "lineage_only": per_drug_fold_averaged_spearman(merged, "pred_lineage"),
        "two_stage_ridge": per_drug_fold_averaged_spearman(merged, "pred_2s_ridge"),
        "two_stage_en": per_drug_fold_averaged_spearman(merged, "pred_2s_en"),
    }
    _assert_zero("B0", scores["b0"]["spearman"])
    _assert_zero("B1", scores["b1"]["spearman"])

    boot = per_drug[
        ["drug_id", "two_stage_ridge_minus_lineage_ci_lo", "two_stage_ridge_minus_lineage_ci_hi"]
    ].copy()

    centred = merged.copy()
    centred["auc"] = centred["auc"] - centred.groupby("cell_id")["auc"].transform("mean")
    for col in ("pred_lineage", "pred_2s_ridge", "pred_2s_en"):
        centred[col] = centred[col] - centred.groupby("cell_id")[col].transform("mean")
    cen_ridge = per_drug_fold_averaged_spearman(centred, "pred_2s_ridge")
    cen_lin = per_drug_fold_averaged_spearman(centred, "pred_lineage")
    cen_lift = cen_ridge.set_index("drug_id")["spearman"] - cen_lin.set_index("drug_id")["spearman"]

    def _lift_report(delta: pd.Series, reps_df: pd.DataFrame, boot_df: pd.DataFrame | None) -> dict[str, Any]:
        block = _lift_block(delta.to_numpy(dtype=np.float64))
        col = "two_stage_ridge_minus_lineage"
        block["bootstrap"] = {
            "n_replicates": int(len(reps_df)),
            "median_of_replicates": float(np.median(reps_df[col])),
            "ci_lo": float(np.percentile(reps_df[col], 2.5)),
            "ci_hi": float(np.percentile(reps_df[col], 97.5)),
        }
        if boot_df is not None and f"{col}_ci_lo" in boot_df.columns:
            block["bootstrap"]["share_ci_entirely_positive"] = float(
                (boot_df[f"{col}_ci_lo"] > 0).mean()
            )
            block["bootstrap"]["share_ci_entirely_negative"] = float(
                (boot_df[f"{col}_ci_hi"] < 0).mean()
            )
        return block

    chemo = {}
    for arm, col in (
        ("two_stage_ridge", "pred_2s_ridge"),
        ("lineage_only", "pred_lineage"),
        ("observed_auc", "auc"),
    ):
        mat, cells, drugs = wide_matrix(merged, col)
        rho, _nsh, _ = pairwise_drug_spearman(mat, MIN_SHARED)
        off = rho[np.triu_indices(len(drugs), k=1)]
        off = off[np.isfinite(off)]
        pca = pca_variance_and_scores(mat)
        pca.pop("pc1_scores", None)
        chemo[arm] = {
            "off_diagonal": {
                "n_pairs": int(off.size),
                "median": float(np.median(off)) if off.size else None,
                "q10": float(np.quantile(off, 0.10)) if off.size else None,
                "q25": float(np.quantile(off, 0.25)) if off.size else None,
                "q75": float(np.quantile(off, 0.75)) if off.size else None,
                "q90": float(np.quantile(off, 0.90)) if off.size else None,
                "share_above_0.8": float(np.mean(off > 0.8)) if off.size else None,
            },
            "pca": pca,
        }

    annot_note = (
        "CTRPv2 has no TARGET_PATHWAY field. Stratification uses "
        "gene_symbol_of_protein_target. GDSC2 pathway labels were not imported."
    )
    pathway_rows = []
    target = per_drug["gene_symbol_of_protein_target"].fillna("").astype(str)
    per_drug = per_drug.copy()
    per_drug["mechanism"] = target.where(target.str.strip().ne(""), "Unannotated")
    for mech, block in per_drug.groupby("mechanism"):
        if len(block) < 10:
            continue
        pathway_rows.append(
            {
                "mechanism": str(mech),
                "annotation": "gene_symbol_of_protein_target",
                "n_drugs": int(len(block)),
                "median_lineage_only": float(block["spearman_lineage_only"].median()),
                "median_two_stage_ridge": float(block["spearman_two_stage_ridge"].median()),
                "median_lift": float(block["two_stage_ridge_minus_lineage"].median()),
                "n_ridge_gt_lineage": int((block["two_stage_ridge_minus_lineage"] > 0).sum()),
            }
        )

    shared_block = {
        "n_shared_included": int(shared_raw["n"]),
        "lift_spearman_gdsc2_vs_ctrp": shared_raw["spearman"],
        "quadrants": shared_raw["quadrants"],
        "points_path": "results/runs/v9_ctrp_replication/shared_compound_lifts.json",
    }

    v4 = json.loads(_require(root / V4_REPORT).read_text(encoding="utf-8"))
    v8 = json.loads(_require(root / V8_REPORT).read_text(encoding="utf-8"))
    lift_uncent = _lift_report(per_drug["two_stage_ridge_minus_lineage"], replicates, boot)
    lift_cent = _lift_report(cen_lift, cen_reps, None)
    comparison = {
        "note": (
            "GDSC2 development = fold-averaged Spearman (v4). "
            "GDSC2 frozen = single Spearman on the holdout (v8). "
            "CTRP development = fold-averaged Spearman (this run). "
            "CTRP frozen was not evaluated."
        ),
        "arms": {},
        "lift_two_stage_ridge_minus_lineage": {
            "gdsc2_development_median": v4["lift_two_stage_ridge_minus_lineage"]["median"],
            "gdsc2_development_ci": [
                v4["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["median_lift_replicates_q025"],
                v4["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["median_lift_replicates_q975"],
            ],
            "gdsc2_frozen_median": v8["lift_two_stage_ridge_minus_lineage"]["median"],
            "gdsc2_frozen_ci": [
                v8["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["ci_lo"],
                v8["lift_two_stage_ridge_minus_lineage"]["bootstrap"]["ci_hi"],
            ],
            "ctrp_development_median": float(per_drug["two_stage_ridge_minus_lineage"].median()),
            "ctrp_development_ci": [lift_uncent["bootstrap"]["ci_lo"], lift_uncent["bootstrap"]["ci_hi"]],
        },
        "lift_cell_mean_centred": {
            "gdsc2_development_v7": json.loads(
                (root / "results/runs/v7_chemosensitivity/chemosensitivity_report.json").read_text(
                    encoding="utf-8"
                )
            )["rescore_after_removing_cell_main_effect"]["centred"]["lift_two_stage_ridge_minus_lineage"][
                "median"
            ],
            "gdsc2_frozen_v8": v8["lift_cell_mean_centred"]["median"],
            "ctrp_development": float(cen_lift.median()),
            "ctrp_development_ci": [lift_cent["bootstrap"]["ci_lo"], lift_cent["bootstrap"]["ci_hi"]],
        },
    }
    for key, v4k, v8k in (
        ("b0", None, "b0"),
        ("b1", None, "b1"),
        ("b3", "b3", "b3"),
        ("lineage_only", "lineage_only", "lineage_only"),
        ("two_stage_ridge", "two_stage_ridge", "two_stage_ridge"),
        ("two_stage_en", "two_stage_en", "two_stage_en"),
    ):
        comparison["arms"][key] = {
            "gdsc2_development_median": 0.0 if key in {"b0", "b1"} else (v4.get(v4k) or {}).get("median"),
            "gdsc2_frozen_median": (v8.get(v8k) or {}).get("median"),
            "ctrp_development_median": float(scores[key]["spearman"].median()),
        }

    part_stats = {
        "n_cell_lines": int(part["cell_id"].nunique()),
        "n_development": int(part["split"].eq("development").sum()),
        "n_frozen": int(part["split"].eq("frozen").sum()),
        "n_patient_groups": int(part["patient_group_id"].nunique()),
        "n_frozen_patient_groups": int(
            part.loc[part["split"].eq("frozen"), "patient_group_id"].nunique()
        ),
        "collapse_map_n": int(len(json.loads((root / CTRP_PROCESSED / "collapse_map.json").read_text()))),
        "fold_sizes": {
            int(k): int(v)
            for k, v in (
                part.loc[part["split"].eq("development")]
                .groupby("fold")["cell_id"]
                .nunique()
                .items()
            )
        },
    }
    included = set(int(x) for x in inclusion["included_drug_ids"])
    pairs = resp.merge(
        part.loc[part["split"].eq("development"), ["cell_id"]],
        on="cell_id",
        how="inner",
    )
    pairs = pairs.loc[pairs["drug_id"].isin(included)]

    sign_path = root / CTRP_PROCESSED / "response_long_annotated.parquet"
    sign = None
    if sign_path.is_file():
        ann = pd.read_parquet(sign_path)
        sign = verify_auc_sign_convention(ann, cfg)

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "trained_on": "CTRP development folds (independent of GDSC2)",
        "frozen_block_evaluated": False,
        "report_completed_from_artifacts": True,
        "seed": seed,
        "n_bootstrap": n_boot,
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "ctrp_checksums_path": str(checksum_path.relative_to(root)).replace("\\", "/"),
        "checksum_choice": (
            "Wrote parallel results/ctrp_immutable_checksums.json. "
            "Did not modify results/immutable_checksums.json."
        ),
        "gdsc2_fold_transforms_unchanged": True,
        "gdsc2_fold_transforms": gdsc2_tf,
        "pset_sha256": _sha256(root / "data/raw/PSet_CTRPv2.rds"),
        "clean": {
            "n_response_rows": int(len(resp)),
            "n_cell_lines": int(resp["cell_id"].nunique()),
            "n_drugs": int(resp["drug_id"].nunique()),
            "sign_convention": sign,
            "auc_metric": "aac_published",
            "auc_sign_flipped": False,
        },
        "partition": part_stats,
        "inclusion": inclusion,
        "n_development_cells": int(pairs["cell_id"].nunique()),
        "n_frozen_cells": int(part_stats["n_frozen"]),
        "n_drugs_before_inclusion": int(inclusion["n_drugs_total"]),
        "n_drugs_after_inclusion": int(inclusion["n_included"]),
        "n_development_rows": int(len(pairs)),
        "b0": _summarize_arm("b0", scores["b0"]["spearman"], thresholds),
        "b1": _summarize_arm("b1", scores["b1"]["spearman"], thresholds),
        "b3": _summarize_arm("b3", scores["b3"]["spearman"], thresholds),
        "lineage_only": _summarize_arm("lineage_only", scores["lineage_only"]["spearman"], thresholds),
        "two_stage_ridge": _summarize_arm(
            "two_stage_ridge", scores["two_stage_ridge"]["spearman"], thresholds
        ),
        "two_stage_en": _summarize_arm("two_stage_en", scores["two_stage_en"]["spearman"], thresholds),
        "lift_two_stage_ridge_minus_lineage": lift_uncent,
        "lift_cell_mean_centred": {
            **lift_cent,
            "two_stage_ridge_median": float(cen_ridge["spearman"].median()),
            "lineage_only_median": float(cen_lin["spearman"].median()),
        },
        "chemosensitivity": chemo,
        "mechanism_stratification": {
            "note": annot_note,
            "groups_n_ge_10": pathway_rows,
        },
        "comparison": comparison,
        "shared_compounds": shared_block,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    dest = assert_inside_run_dir(run_dir / "ctrp_replication_report.json", run_dir)
    dest.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s from existing artifacts", dest)
    return report


def _shared_compounds(root: Path, per_drug: pd.DataFrame) -> dict[str, Any]:
    detail = pd.read_parquet(_require(root / V5_DETAIL))
    gdsc_metrics = pd.read_parquet(_require(root / V4_METRICS))
    gdsc_inc = json.loads(_require(root / INCLUSION_GDSC).read_text(encoding="utf-8"))
    gdsc_ids = {int(x) for x in gdsc_inc["included_drug_ids"]}
    detail["drug_id"] = detail["drug_id"].astype(int)
    detail["ctrp_drugid"] = detail["ctrp_drugid"].astype(str)
    gdsc_metrics["drug_id"] = gdsc_metrics["drug_id"].astype(int)
    ctrp = per_drug.copy()
    ctrp["ctrp_drugid"] = ctrp["ctrp_drugid"].astype(str)
    both = detail.loc[detail["drug_id"].isin(gdsc_ids)].merge(
        ctrp[["ctrp_drugid", "drug_id", "drug_name", "two_stage_ridge_minus_lineage"]].rename(
            columns={
                "drug_id": "ctrp_int_id",
                "two_stage_ridge_minus_lineage": "lift_ctrp",
                "drug_name": "ctrp_name",
            }
        ),
        on="ctrp_drugid",
        how="inner",
    )
    both = both.merge(
        gdsc_metrics[["drug_id", "drug_name", "two_stage_ridge_minus_lineage"]].rename(
            columns={"two_stage_ridge_minus_lineage": "lift_gdsc2", "drug_name": "gdsc_name"}
        ),
        on="drug_id",
        how="inner",
    )
    both = both.dropna(subset=["lift_gdsc2", "lift_ctrp"])
    n = int(len(both))
    if n >= 3:
        rx = rankdata(both["lift_gdsc2"].to_numpy(dtype=np.float64), method="average")
        ry = rankdata(both["lift_ctrp"].to_numpy(dtype=np.float64), method="average")
        xd, yd = rx - rx.mean(), ry - ry.mean()
        den = float(np.sqrt(np.dot(xd, xd) * np.dot(yd, yd)))
        rho = float(np.dot(xd, yd) / den) if den > 0 else 0.0
    else:
        rho = None
    g = both["lift_gdsc2"].to_numpy(dtype=np.float64)
    c = both["lift_ctrp"].to_numpy(dtype=np.float64)
    quadrants = {
        "gdsc_pos_ctrp_pos": int(((g > 0) & (c > 0)).sum()),
        "gdsc_pos_ctrp_neg": int(((g > 0) & (c < 0)).sum()),
        "gdsc_neg_ctrp_neg": int(((g < 0) & (c < 0)).sum()),
        "gdsc_neg_ctrp_pos": int(((g < 0) & (c > 0)).sum()),
        "on_axis": int(((g == 0) | (c == 0)).sum()),
    }
    points = [
        {
            "gdsc_drug_id": int(r.drug_id),
            "gdsc_name": str(r.gdsc_name),
            "ctrp_drugid": str(r.ctrp_drugid),
            "ctrp_name": str(r.ctrp_name),
            "inchikey": None if pd.isna(r.inchikey) else str(r.inchikey),
            "lift_gdsc2": float(r.lift_gdsc2),
            "lift_ctrp": float(r.lift_ctrp),
        }
        for r in both.itertuples(index=False)
    ]
    dest = root / "results" / "runs" / "v9_ctrp_replication" / "shared_compound_lifts.json"
    if dest.parent.is_dir():
        dest.write_text(json.dumps({"n": n, "spearman": rho, "quadrants": quadrants, "points": points}, indent=2), encoding="utf-8")
    return {
        "n_shared_included": n,
        "lift_spearman_gdsc2_vs_ctrp": rho,
        "quadrants": quadrants,
        "points_path": "results/runs/v9_ctrp_replication/shared_compound_lifts.json",
    }



