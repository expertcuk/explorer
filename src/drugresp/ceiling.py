"""CTRPv2 reproducibility reference. No model training.

sqrt(rho) is a reproducibility-adjusted reference, not a ceiling. It rests on
a Pearson attenuation argument assuming equal reliability and independent
errors. Shared systematic bias inflates rho; protocol differences deflate it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from drugresp.clean import braf_mutant_ids, verify_auc_sign_convention
from drugresp.config import assert_inside_run_dir, create_run_dir, load_config, raw_path
from drugresp.evaluate import fold_spearman, summarize_spearman
from drugresp.io_load import (
    USER_AGENT,
    ensure_raw_file,
    load_depmap_model,
    load_gdsc2_dose_response,
    load_gdsc_compounds,
    sha256_file,
    write_checksum_sidecar,
)
from drugresp.lineage_unpenalized import _masked_pearson, _share_ge
from drugresp.negative_controls import verify_prompt1_checksums

LOGGER = logging.getLogger(__name__)

_INCHI_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
PUBCHEM_SMILES = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/InChIKey/TXT"
PUBCHEM_NAME = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name}/property/InChIKey/TXT"
V4_METRICS = Path("results/runs/v4_two_stage_full/per_drug_metrics.parquet")
REFERENCE_CI_WIDTH_MAX = 0.4


def _col(df: pd.DataFrame, *names: str) -> str | None:
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def _valid_inchikey(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "<na>", "na"}:
        return None
    return text if _INCHI_RE.match(text) else None


def acquire_ctrpv2(cfg: dict[str, Any]) -> dict[str, Any]:
    """Cache CTRPv2 raw files under data/raw/ with SHA256 sidecars."""
    spec = cfg["download"]["sources"]["ctrpv2_pset"]
    dest = raw_path(cfg, "ctrpv2_pset")
    path, digest = ensure_raw_file(
        dest,
        spec["urls"],
        spec.get("sha256"),
        min_bytes=int(spec.get("min_bytes") or 0),
    )
    rec = {
        "path": str(path),
        "sha256": digest,
        "bytes": int(path.stat().st_size),
        "status": "ok",
        "source": "PharmacoGx CTRPv2 PSet (Zenodo 7826870); original Broad CTD^2 release",
    }
    checksums_path = Path(cfg["paths"]["results"]) / "raw_checksums.json"
    existing: dict[str, Any] = {}
    if checksums_path.is_file():
        existing = json.loads(checksums_path.read_text(encoding="utf-8"))
    existing["ctrpv2_pset"] = {k: str(v) for k, v in rec.items()}
    checksums_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return rec


def _extract_pset_tables(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse the PSet once; cache cell / drug / sensitivity tables in interim."""
    interim = Path(cfg["paths"]["interim"])
    cells_p = interim / "ctrpv2_cells.parquet"
    drugs_p = interim / "ctrpv2_drugs.parquet"
    sens_p = interim / "ctrpv2_sensitivity.parquet"
    if cells_p.is_file() and drugs_p.is_file() and sens_p.is_file():
        return pd.read_parquet(cells_p), pd.read_parquet(drugs_p), pd.read_parquet(sens_p)

    import rdata

    rds = raw_path(cfg, "ctrpv2_pset")
    LOGGER.info("Parsing %s (slow; cached afterwards)", rds.name)
    parsed = rdata.parser.parse_file(rds)
    conv = rdata.conversion.convert(parsed)
    cells = conv.cell.copy()
    drugs = conv.drug.copy()
    info = conv.sensitivity["info"].copy()
    prof = conv.sensitivity["profiles"].copy()
    sens = info.join(prof, how="inner")
    interim.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(cells_p)
    drugs.to_parquet(drugs_p)
    sens.to_parquet(sens_p)
    LOGGER.info("Wrote CTRPv2 tables under %s", interim)
    return cells, drugs, sens


def _pubchem_cache_path(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["interim"]) / "pubchem_inchikey_cache.json"


def _load_pubchem_cache(cfg: dict[str, Any]) -> dict[str, str | None]:
    path = _pubchem_cache_path(cfg)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_pubchem_cache(cfg: dict[str, Any], cache: dict[str, str | None]) -> None:
    path = _pubchem_cache_path(cfg)
    path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")


def _pubchem_get(url: str, data: bytes | None = None) -> str | None:
    req = urllib.request.Request(
        url,
        data=data,
        headers={"User-Agent": USER_AGENT},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode("utf-8", errors="replace").strip().splitlines()
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        LOGGER.debug("PubChem miss %s: %s", url, exc)
        return None
    if not text:
        return None
    return _valid_inchikey(text[0])


def inchikey_from_smiles(smiles: str, cache: dict[str, str | None], cfg: dict[str, Any]) -> str | None:
    smi = str(smiles).strip()
    if not smi or smi.lower() in {"nan", "none"}:
        return None
    key = "smiles:" + smi
    if key in cache:
        return cache[key]
    time.sleep(0.21)
    data = urllib.parse.urlencode({"smiles": smi}).encode()
    value = _pubchem_get(PUBCHEM_SMILES, data=data)
    cache[key] = value
    _save_pubchem_cache(cfg, cache)
    return value


def inchikey_from_name(name: str, cache: dict[str, str | None], cfg: dict[str, Any]) -> str | None:
    """Retrieve a structure from PubChem; matching across datasets is still by InChIKey."""
    nm = str(name).strip()
    if not nm or nm.lower() in {"nan", "none"}:
        return None
    key = "name:" + nm.lower()
    if key in cache:
        return cache[key]
    time.sleep(0.21)
    url = PUBCHEM_NAME.format(name=urllib.parse.quote(nm))
    value = _pubchem_get(url)
    cache[key] = value
    _save_pubchem_cache(cfg, cache)
    return value


def resolve_inchikeys(
    frame: pd.DataFrame,
    *,
    id_col: str,
    name_cols: list[str],
    smiles_cols: list[str],
    inchikey_cols: list[str],
    cache: dict[str, str | None],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return one InChIKey per id. Counts how each was obtained."""
    rows = []
    n_from_col = 0
    n_from_smiles = 0
    n_from_name = 0
    n_fail = 0
    for _, rec in frame.iterrows():
        ident = rec[id_col]
        found = None
        source = None
        for col in inchikey_cols:
            if col in rec.index:
                found = _valid_inchikey(rec[col])
                if found:
                    source = "column"
                    n_from_col += 1
                    break
        if found is None:
            for col in smiles_cols:
                if col in rec.index and pd.notna(rec[col]):
                    found = inchikey_from_smiles(str(rec[col]), cache, cfg)
                    if found:
                        source = "smiles"
                        n_from_smiles += 1
                        break
        if found is None:
            for col in name_cols:
                if col not in rec.index or pd.isna(rec[col]):
                    continue
                raw_name = str(rec[col])
                candidates = [p.strip() for p in raw_name.split(",")] if col.lower() == "synonyms" else [raw_name]
                for cand in candidates:
                    found = inchikey_from_name(cand, cache, cfg)
                    if found:
                        source = "pubchem_name_to_structure"
                        n_from_name += 1
                        break
                if found:
                    break
        if found is None:
            n_fail += 1
        rows.append({id_col: ident, "inchikey": found, "inchikey_source": source})
    out = pd.DataFrame(rows)
    counts = {
        "n_input": int(len(frame)),
        "n_from_column": n_from_col,
        "n_from_smiles": n_from_smiles,
        "n_from_pubchem_name": n_from_name,
        "n_unresolved": n_fail,
    }
    return out, counts


def map_ctrp_cells_to_depmap(cells: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    model = load_depmap_model(cfg)
    model = model.copy()
    model["_strip"] = (
        model["StrippedCellLineName"].astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    )
    strip_to_ach = (
        model.dropna(subset=["ModelID"])
        .drop_duplicates("_strip")
        .set_index("_strip")["ModelID"]
        .astype(str)
        .to_dict()
    )
    cvcl_to_ach: dict[str, str] = {}
    maps_path = Path(cfg["paths"]["interim"]) / "cellosaurus_maps.json"
    if maps_path.is_file():
        maps = json.loads(maps_path.read_text(encoding="utf-8"))
        for ach, cvcl in (maps.get("depmap_to_cvcl") or {}).items():
            cvcl_to_ach[str(cvcl).upper()] = str(ach)
        for cvcl, ach in (maps.get("cvcl_to_depmap") or {}).items():
            cvcl_to_ach.setdefault(str(cvcl).upper(), str(ach))

    def _strip(val: Any) -> str:
        return re.sub(r"[^A-Z0-9]", "", str(val).upper())

    rows = []
    for idx, rec in cells.iterrows():
        ach = None
        source = None
        cvcl = rec.get("Cellosaurus.Accession.id")
        if pd.notna(cvcl):
            ach = cvcl_to_ach.get(str(cvcl).strip().upper())
            if ach:
                source = "cellosaurus"
        if ach is None:
            for col in ("ccl_name", "cellid"):
                if col in rec.index and pd.notna(rec[col]):
                    ach = strip_to_ach.get(_strip(rec[col]))
                    if ach:
                        source = "stripped_name"
                        break
        rows.append(
            {
                "ctrp_cellid": rec.get("cellid", idx),
                "ccl_name": rec.get("ccl_name"),
                "cell_id": ach,
                "cell_map_source": source,
            }
        )
    return pd.DataFrame(rows)


def ctrp_sign_check(
    sens: pd.DataFrame,
    drugs: pd.DataFrame,
    cell_map: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """BRAF-mutant lines must have lower mean CTRP AUC than WT on vemurafenib."""
    names = [n.lower() for n in cfg["clean"]["sign_check"]["drug_names"]]
    name_col = "cpd_name" if "cpd_name" in drugs.columns else "drugid"
    hit = drugs[name_col].astype(str).str.strip().str.lower().isin(names)
    if not hit.any():
        hit = drugs[name_col].astype(str).str.lower().apply(lambda s: any(n in s for n in names))
    if "drugid" in drugs.columns:
        hit = hit | drugs["drugid"].astype(str).str.lower().isin(names)
        hit = hit | drugs["drugid"].astype(str).str.lower().apply(lambda s: any(n in s for n in names))
    matched = drugs.loc[hit]
    if matched.empty:
        raise RuntimeError(f"CTRPv2 sign check: no vemurafenib-like compound among {names}")
    drug_ids = set(matched["drugid"].astype(str))
    block = sens.loc[sens["drugid"].astype(str).isin(drug_ids)].copy()
    block = block.merge(cell_map, left_on="cellid", right_on="ctrp_cellid", how="left")
    block = block.dropna(subset=["cell_id", "aac_published"])
    block["auc"] = pd.to_numeric(block["aac_published"], errors="coerce")
    block = block.dropna(subset=["auc"])
    block["drug_name"] = block["drugid"].astype(str)
    # reuse the GDSC2 assertion on the mapped DepMap IDs
    try:
        report = verify_auc_sign_convention(block, cfg)
        aligned = False
        flip = False
    except AssertionError:
        # Opposite convention: flip and re-check.
        block = block.copy()
        block["auc"] = -block["auc"]
        report = verify_auc_sign_convention(block, cfg)
        aligned = True
        flip = True
    report["ctrp_compounds_matched"] = matched[name_col].astype(str).unique().tolist()
    report["ctrp_metric"] = "aac_published"
    report["aligned_by_sign_flip"] = aligned
    report["auc_sign_flipped"] = flip
    return report, flip


def gdsc_replicate_report(cfg: dict[str, Any]) -> dict[str, Any]:
    raw = load_gdsc2_dose_response(cfg)
    cosmic = _col(raw, "COSMIC_ID")
    drug = _col(raw, "DRUG_ID")
    cell = _col(raw, "CELL_LINE_NAME", "SANGER_MODEL_ID")
    n_raw = int(len(raw))
    n_cosmic_dup = 0
    n_name_dup = 0
    if cosmic and drug:
        n_cosmic_dup = int(raw.groupby([cosmic, drug]).size().gt(1).sum())
    if cell and drug:
        n_name_dup = int(raw.groupby([cell, drug]).size().gt(1).sum())
    cleaned = pd.read_parquet(Path(cfg["paths"]["processed"]) / "response_long.parquet")
    n_clean_dup = int(cleaned.groupby(["cell_id", "drug_id"]).size().gt(1).sum())
    return {
        "raw_n_rows": n_raw,
        "raw_n_cosmic_drug_with_gt1": n_cosmic_dup,
        "raw_n_cellname_drug_with_gt1": n_name_dup,
        "cleaned_n_cell_drug_with_gt1": n_clean_dup,
        "within_study_replicate_correlation": None,
        "note": (
            "GDSC2 published fitted table has one curve per (cell, drug). "
            "No within-study technical replicates are available, so a "
            "within-study replicate correlation cannot be computed."
        ),
    }


def _point_spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(fold_spearman(x, y))


def bootstrap_reference(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    drug_id: int,
) -> tuple[float, float, float]:
    """Point Spearman and 2.5/97.5 of sqrt(rho*) from rank-Pearson bootstrap."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    point = _point_spearman(x, y)
    n = int(len(x))
    if n < 3:
        return point, float("nan"), float("nan")
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    rng = np.random.RandomState(int(seed) + int(drug_id))
    idx = rng.randint(0, n, size=(n_boot, n))
    ones = np.ones((n_boot, n), dtype=bool)
    rhos = _masked_pearson(rx[idx], ry[idx], ones)
    refs = np.full(n_boot, np.nan, dtype=np.float64)
    pos = rhos > 0.0
    refs[pos] = np.sqrt(rhos[pos])
    finite = refs[np.isfinite(refs)]
    if finite.size < max(20, n_boot // 10):
        return point, float("nan"), float("nan")
    return point, float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))


def _dist(series: pd.Series) -> dict[str, Any]:
    v = pd.to_numeric(series, errors="coerce").dropna()
    if v.empty:
        return {"n": 0, "median": float("nan"), "q10": float("nan"), "q25": float("nan"),
                "q75": float("nan"), "q90": float("nan"), "mean": float("nan")}
    return {
        "n": int(len(v)),
        "median": float(v.median()),
        "q10": float(v.quantile(0.10)),
        "q25": float(v.quantile(0.25)),
        "q75": float(v.quantile(0.75)),
        "q90": float(v.quantile(0.90)),
        "mean": float(v.mean()),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def run_reproducibility(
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
    seed = int(cfg["seed"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    n_shared_min = int(cfg["evaluation"]["n_shared_min"])
    rho_min = float(cfg["evaluation"]["rho_min"])
    ci_max = float(REFERENCE_CI_WIDTH_MAX)

    t0 = datetime.now(timezone.utc)
    acq = acquire_ctrpv2(cfg)
    cells, drugs, sens = _extract_pset_tables(cfg)
    cache = _load_pubchem_cache(cfg)

    # --- compound InChIKeys ---
    gdsc_resp = pd.read_parquet(Path(cfg["paths"]["processed"]) / "response_long.parquet")
    raw = load_gdsc2_dose_response(cfg)
    gdsc_meta = (
        raw[["DRUG_ID", "DRUG_NAME"]]
        .drop_duplicates("DRUG_ID")
        .rename(columns={"DRUG_ID": "drug_id", "DRUG_NAME": "drug_name"})
    )
    gdsc_anno = load_gdsc_compounds(cfg)
    if gdsc_anno is not None and "DRUG_ID" in gdsc_anno.columns:
        extra = gdsc_anno.copy()
        extra["drug_id"] = pd.to_numeric(extra["DRUG_ID"], errors="coerce")
        extra = extra.dropna(subset=["drug_id"])
        extra["drug_id"] = extra["drug_id"].astype(int)
        syn_col = _col(extra, "SYNONYMS", "synonyms")
        if syn_col:
            extra = extra[["drug_id", syn_col]].rename(columns={syn_col: "synonyms"})
            gdsc_meta = gdsc_meta.merge(extra, on="drug_id", how="left")

    gdsc_keys, gdsc_key_counts = resolve_inchikeys(
        gdsc_meta,
        id_col="drug_id",
        name_cols=["drug_name", "DRUG_NAME", "SYNONYMS"],
        smiles_cols=["smiles", "SMILES", "canonical_smiles"],
        inchikey_cols=["inchikey", "InChIKey"],
        cache=cache,
        cfg=cfg,
    )
    drugs = drugs.reset_index(drop=False)
    if "drugid" not in drugs.columns:
        drugs["drugid"] = drugs.index.astype(str)
    ctrp_keys, ctrp_key_counts = resolve_inchikeys(
        drugs,
        id_col="drugid",
        name_cols=["cpd_name", "drugid"],
        smiles_cols=["cpd_smiles", "smiles"],
        inchikey_cols=["inchikey"],
        cache=cache,
        cfg=cfg,
    )

    gdsc_ok = gdsc_keys.dropna(subset=["inchikey"])
    ctrp_ok = ctrp_keys.dropna(subset=["inchikey"])
    mapped = gdsc_ok.merge(ctrp_ok, on="inchikey", how="inner", suffixes=("_gdsc", "_ctrp"))
    n_excluded_inchikey = int(gdsc_key_counts["n_unresolved"] + ctrp_key_counts["n_unresolved"])

    # --- cells ---
    cell_map = map_ctrp_cells_to_depmap(cells.reset_index(drop=False), cfg)
    n_cells_mapped = int(cell_map["cell_id"].notna().sum())

    # --- sign convention ---
    sign_report, flip = ctrp_sign_check(sens, drugs, cell_map, cfg)
    ctrp = sens.merge(cell_map, left_on="cellid", right_on="ctrp_cellid", how="inner")
    ctrp = ctrp.dropna(subset=["cell_id"])
    ctrp["auc_ctrp"] = pd.to_numeric(ctrp["aac_published"], errors="coerce")
    if flip:
        ctrp["auc_ctrp"] = -ctrp["auc_ctrp"]
    ctrp = ctrp.dropna(subset=["auc_ctrp", "drugid"])
    ctrp = (
        ctrp.groupby(["cell_id", "drugid"], as_index=False)["auc_ctrp"].median()
    )

    gdsc = gdsc_resp[["cell_id", "drug_id", "auc"]].copy()
    gdsc["cell_id"] = gdsc["cell_id"].astype(str)
    gdsc["drug_id"] = gdsc["drug_id"].astype(int)

    v4_path = root / V4_METRICS
    v4 = pd.read_parquet(v4_path) if v4_path.is_file() else pd.DataFrame(columns=["drug_id", "spearman_two_stage_ridge"])
    v4_map = v4.set_index("drug_id")["spearman_two_stage_ridge"].to_dict() if not v4.empty else {}

    rows = []
    for rec in mapped.itertuples(index=False):
        drug_id = int(rec.drug_id)
        ctrp_drug = rec.drugid
        g = gdsc.loc[gdsc["drug_id"].eq(drug_id), ["cell_id", "auc"]]
        c = ctrp.loc[ctrp["drugid"].astype(str).eq(str(ctrp_drug)), ["cell_id", "auc_ctrp"]]
        both = g.merge(c, on="cell_id", how="inner")
        n_shared = int(both["cell_id"].nunique())
        row: dict[str, Any] = {
            "drug_id": drug_id,
            "ctrp_drugid": str(ctrp_drug),
            "inchikey": rec.inchikey,
            "n_shared": n_shared,
            "rho": float("nan"),
            "reference": float("nan"),
            "reference_ci_lo": float("nan"),
            "reference_ci_hi": float("nan"),
            "reference_available": False,
            "adjusted_score": float("nan"),
            "exclude_reason": None,
        }
        if n_shared < n_shared_min:
            row["exclude_reason"] = "n_shared<50"
            rows.append(row)
            continue
        rho, lo, hi = bootstrap_reference(
            both["auc"].to_numpy(),
            both["auc_ctrp"].to_numpy(),
            n_boot=n_boot,
            seed=seed,
            drug_id=drug_id,
        )
        row["rho"] = rho
        if not np.isfinite(rho) or rho <= rho_min:
            row["exclude_reason"] = "rho<=0.1"
            rows.append(row)
            continue
        ref = float(np.sqrt(rho))
        row["reference"] = ref
        row["reference_ci_lo"] = lo
        row["reference_ci_hi"] = hi
        width = (hi - lo) if np.isfinite(lo) and np.isfinite(hi) else float("nan")
        if not np.isfinite(width) or width > ci_max:
            row["exclude_reason"] = "ci_width>0.4"
            row["reference_available"] = False
            rows.append(row)
            continue
        row["reference_available"] = True
        ts = v4_map.get(drug_id)
        if ts is not None and np.isfinite(ts) and ref > 0:
            row["adjusted_score"] = float(ts) / ref
        rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        table = pd.DataFrame(
            columns=[
                "drug_id", "n_shared", "rho", "reference", "reference_ci_lo",
                "reference_ci_hi", "reference_available", "adjusted_score",
            ]
        )

    n_both = int(len(mapped))
    n_excl_n = int((table["exclude_reason"] == "n_shared<50").sum()) if not table.empty else 0
    n_excl_rho = int((table["exclude_reason"] == "rho<=0.1").sum()) if not table.empty else 0
    n_excl_ci = int((table["exclude_reason"] == "ci_width>0.4").sum()) if not table.empty else 0
    n_available = int(table["reference_available"].sum()) if not table.empty else 0

    repl = gdsc_replicate_report(cfg)
    prompt1 = verify_prompt1_checksums(root)

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "seed": seed,
        "n_bootstrap": n_boot,
        "n_shared_min": n_shared_min,
        "rho_min": rho_min,
        "reference_ci_width_max": ci_max,
        "acquisition": acq,
        "naming_note": (
            "reproducibility_adjusted_reference = sqrt(rho). This is not a ceiling. "
            "sqrt(rho) rests on a Pearson attenuation argument assuming equal reliability "
            "and independent errors across studies. Shared systematic bias inflates rho, "
            "genuine protocol differences deflate it, and they do not cancel."
        ),
        "inchikey": {
            "gdsc": gdsc_key_counts,
            "ctrp": ctrp_key_counts,
            "n_excluded_unresolved": n_excluded_inchikey,
            "n_compounds_in_both": n_both,
        },
        "cells": {
            "n_ctrp_cells": int(len(cells)),
            "n_ctrp_cells_mapped_to_depmap": n_cells_mapped,
        },
        "sign_convention": sign_report,
        "exclusions": {
            "n_in_both": n_both,
            "n_excluded_inchikey_unresolved": n_excluded_inchikey,
            "n_excluded_n_shared_lt_50": n_excl_n,
            "n_excluded_rho_le_0.1": n_excl_rho,
            "n_excluded_ci_width_gt_0.4": n_excl_ci,
            "n_reference_available": n_available,
        },
        "raw_rho": _dist(table["rho"]),
        "reference": _dist(table.loc[table["reference_available"], "reference"]) if n_available else _dist(pd.Series(dtype=float)),
        "adjusted_score": _dist(table.loc[table["reference_available"], "adjusted_score"]) if n_available else _dist(pd.Series(dtype=float)),
        "gdsc2_within_study_replicates": repl,
        "prompt1_checksums_ok": prompt1["all_ok"],
        "started_utc": t0.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }

    out = table[
        [
            "drug_id",
            "n_shared",
            "rho",
            "reference",
            "reference_ci_lo",
            "reference_ci_hi",
            "reference_available",
            "adjusted_score",
        ]
    ].copy()
    out_path = assert_inside_run_dir(run_dir / "reproducibility.parquet", run_dir)
    out.to_parquet(out_path, index=False)
    table.to_parquet(assert_inside_run_dir(run_dir / "reproducibility_detail.parquet", run_dir), index=False)
    report_path = assert_inside_run_dir(run_dir / "reproducibility_report.json", run_dir)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s (%d rows, %d references available)", out_path, len(out), n_available)
    return report
