"""Frozen stripe + development fold assignment.

patient_group_id — not cell_id — is the grouping variable. The drug axis is a
config flag defaulting to off.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from drugresp.config import load_config

LOGGER = logging.getLogger(__name__)


def collapse_lineages(lineage: pd.Series, min_n: int) -> pd.Series:
    """Any lineage with fewer than *min_n* cell lines collapses to Other."""
    counts = lineage.value_counts(dropna=False)
    rare = set(counts[counts < min_n].index)
    out = lineage.where(~lineage.isin(rare), "Other")
    out = out.fillna("Other")
    LOGGER.info(
        "Lineage collapse (min_n=%d): %d raw -> %d collapsed; %d lines -> Other",
        min_n,
        lineage.nunique(dropna=False),
        out.nunique(),
        int(out.eq("Other").sum()),
    )
    return out


def _majority(series: pd.Series) -> str:
    vc = series.value_counts(dropna=False)
    return str(vc.index[0])


def sample_frozen_groups(
    groups: pd.DataFrame,
    fraction: float,
    seed: int,
) -> set[str]:
    """Stratified sample of patient_group_id values, by collapsed lineage."""
    rng = np.random.RandomState(seed)
    frozen: list[str] = []
    for stratum, block in groups.groupby("collapsed_lineage", sort=True):
        ids = block["patient_group_id"].tolist()
        n = len(ids)
        k = int(np.round(n * fraction))
        if n >= 2:
            k = min(max(k, 0), n - 1)
        else:
            k = 0
        if k == 0:
            continue
        chosen = rng.choice(ids, size=k, replace=False)
        frozen.extend(str(x) for x in chosen)
        LOGGER.info("Frozen sample %s: %d/%d groups", stratum, k, n)
    return set(frozen)


def assign_folds(
    dev: pd.DataFrame,
    n_folds: int,
    seed: int,
) -> pd.Series:
    """StratifiedGroupKFold on collapsed lineage, grouped by patient_group_id.

    Returns a Series of test-fold ids aligned to *dev*.
    """
    y = pd.Categorical(dev["collapsed_lineage"]).codes
    groups = dev["patient_group_id"].astype(str)
    X = np.zeros((len(dev), 1))
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = pd.Series(np.full(len(dev), -1, dtype=int), index=dev.index)
    for i, (_, test_idx) in enumerate(splitter.split(X, y, groups)):
        fold.iloc[test_idx] = i
    if (fold < 0).any():
        raise RuntimeError("Fold assignment left unassigned cell lines")
    return fold


def maybe_freeze_drugs(
    response: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame | None:
    """Optional drug-axis freeze. Off by default; implemented so it is not a rewrite."""
    part_cfg = cfg["partition"]
    if not part_cfg.get("freeze_drugs", False):
        LOGGER.info("Drug-axis freeze is OFF (partition.freeze_drugs=false)")
        return None

    seed = int(cfg["seed"])
    fraction = float(part_cfg["frozen_drug_fraction"])
    pin_names = [s.lower() for s in part_cfg.get("sanity_compounds_pin_to_development", [])]
    drugs = (
        response.groupby("drug_id", as_index=False)
        .agg(
            n=("cell_id", "nunique"),
            pathway=("target_pathway", "first") if "target_pathway" in response.columns else ("auc", "size"),
            name=("drug_name", "first") if "drug_name" in response.columns else ("drug_id", "first"),
        )
    )
    if "name" in drugs.columns:
        drugs["pinned"] = drugs["name"].astype(str).str.lower().isin(pin_names)
    else:
        drugs["pinned"] = False
    # Stratify frozen drug sample by pathway so the hold-out is not all cytotoxics.
    pathway = drugs["pathway"].astype(str) if "pathway" in drugs.columns else pd.Series("NA", index=drugs.index)
    drugs["stratum"] = pathway.where(pathway.value_counts().loc[pathway].to_numpy() >= 2, "Other")

    rng = np.random.RandomState(seed)
    frozen_ids: list[int] = []
    eligible = drugs.loc[~drugs["pinned"]]
    for _, block in eligible.groupby("stratum", sort=True):
        ids = block["drug_id"].tolist()
        n = len(ids)
        k = int(np.round(n * fraction))
        k = min(max(k, 0), n - 1) if n >= 2 else 0
        if k:
            frozen_ids.extend(int(x) for x in rng.choice(ids, size=k, replace=False))
    out = drugs[["drug_id"]].copy()
    out["drug_split"] = np.where(out["drug_id"].isin(frozen_ids), "frozen", "development")
    LOGGER.info(
        "Drug-axis freeze ON: %d frozen / %d development (pinned=%d)",
        int((out["drug_split"] == "frozen").sum()),
        int((out["drug_split"] == "development").sum()),
        int(drugs["pinned"].sum()),
    )
    return out


def run_partition(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    processed = Path(cfg["paths"]["processed"])
    interim = Path(cfg["paths"]["interim"])
    results = Path(cfg["paths"]["results"])
    response = pd.read_parquet(processed / "response_long.parquet")
    annotated_path = interim / "response_long_annotated.parquet"
    annotated = pd.read_parquet(annotated_path) if annotated_path.is_file() else response

    cells = (
        response.groupby("cell_id", as_index=False)
        .agg(
            patient_group_id=("patient_group_id", "first"),
            lineage=("lineage", "first"),
        )
    )
    min_n = int(cfg["partition"]["lineage_min_n"])
    cells["collapsed_lineage"] = collapse_lineages(cells["lineage"], min_n)

    # One lineage label per patient group (majority of its cell lines).
    group_lineage = (
        cells.groupby("patient_group_id")["collapsed_lineage"]
        .agg(_majority)
        .rename("collapsed_lineage")
        .reset_index()
    )
    frozen_groups = sample_frozen_groups(
        group_lineage,
        fraction=float(cfg["partition"]["frozen_fraction"]),
        seed=int(cfg["seed"]),
    )
    cells["split"] = np.where(
        cells["patient_group_id"].astype(str).isin(frozen_groups),
        "frozen",
        "development",
    )

    # Collapse map used for fold stratification is computed on the development
    # set (unsupervised w.r.t. the target), matching §6.1, then applied to frozen.
    dev_mask = cells["split"].eq("development")
    dev_collapse = collapse_lineages(cells.loc[dev_mask, "lineage"], min_n)
    collapse_map = (
        pd.DataFrame(
            {
                "lineage": cells.loc[dev_mask, "lineage"].values,
                "collapsed_lineage": dev_collapse.values,
            }
        )
        .drop_duplicates("lineage")
        .set_index("lineage")["collapsed_lineage"]
        .to_dict()
    )
    # Rare-in-development lineages become Other; unseen (frozen-only) too.
    cells["collapsed_lineage"] = cells["lineage"].map(collapse_map).fillna("Other")

    cells["fold"] = pd.Series(pd.NA, index=cells.index, dtype="Int64")
    dev = cells.loc[dev_mask].copy()
    cells.loc[dev_mask, "fold"] = assign_folds(
        dev, n_folds=int(cfg["partition"]["n_folds"]), seed=int(cfg["seed"])
    ).astype(int)

    # Safety: every cell of a frozen group is frozen; no frozen cell has a fold.
    if cells.loc[cells["split"].eq("frozen"), "fold"].notna().any():
        raise RuntimeError("Frozen cell lines were assigned a development fold")
    # Safety: no patient group spans both splits.
    span = cells.groupby("patient_group_id")["split"].nunique()
    if span.gt(1).any():
        raise RuntimeError("patient_group_id appears in both frozen and development")

    out_cols = [
        "cell_id",
        "patient_group_id",
        "split",
        "fold",
        "lineage",
        "collapsed_lineage",
    ]
    part = cells[out_cols].copy()
    dest = processed / "partition.parquet"
    part.to_parquet(dest, index=False)

    drug_part = maybe_freeze_drugs(annotated, cfg)
    if drug_part is not None:
        drug_part.to_parquet(processed / "drug_partition.parquet", index=False)

    summary = _partition_summary(part, cfg)
    (results / "partition_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    LOGGER.info("Wrote %s", dest)
    return summary


def _partition_summary(part: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    def _block(df: pd.DataFrame) -> dict[str, Any]:
        return {
            "n_cell_lines": int(df["cell_id"].nunique()),
            "n_patient_groups": int(df["patient_group_id"].nunique()),
            "lineage": df.groupby("lineage")["cell_id"]
            .nunique()
            .sort_values(ascending=False)
            .to_dict(),
            "collapsed_lineage": df.groupby("collapsed_lineage")["cell_id"]
            .nunique()
            .sort_values(ascending=False)
            .to_dict(),
        }

    dev = part.loc[part["split"].eq("development")]
    fro = part.loc[part["split"].eq("frozen")]
    fold_sizes = (
        dev.groupby("fold")
        .agg(n_cells=("cell_id", "nunique"), n_groups=("patient_group_id", "nunique"))
        .to_dict(orient="index")
        if len(dev)
        else {}
    )
    # stringify fold keys
    fold_sizes = {str(k): v for k, v in fold_sizes.items()}
    return {
        "seed": int(cfg["seed"]),
        "frozen_fraction": float(cfg["partition"]["frozen_fraction"]),
        "n_folds": int(cfg["partition"]["n_folds"]),
        "freeze_drugs": bool(cfg["partition"].get("freeze_drugs", False)),
        "overall": _block(part),
        "development": _block(dev),
        "frozen": _block(fro),
        "fold_sizes": fold_sizes,
        "n_cell_lines_total": int(part["cell_id"].nunique()),
        "n_patient_groups_total": int(part["patient_group_id"].nunique()),
    }
