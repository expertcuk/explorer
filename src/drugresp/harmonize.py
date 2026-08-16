"""Identifier harmonization: cell-line crosswalk, CTRP compounds, Cellosaurus."""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from drugresp.config import load_config
from drugresp.io_load import (
    cellosaurus_path,
    load_cmp_model_list,
    load_ctrp_compounds,
    load_depmap_model,
    load_gdsc2_dose_response,
    load_gdsc_compounds,
)

LOGGER = logging.getLogger(__name__)

_DR_DEPMAP = re.compile(r"^DR\s+DepMap;\s*(ACH-\d+)", re.IGNORECASE)
_DR_SANGER = re.compile(r"^DR\s+Cell_Model_Passport;\s*(SIDM\d+)", re.IGNORECASE)
_AC_RE = re.compile(r"^AC\s+(CVCL_\w+)")
_OI_RE = re.compile(r"^OI\s+(CVCL_\w+)")
_INCHI_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, x: str) -> None:
        self.parent.setdefault(x, x)

    def find(self, x: str) -> str:
        self.add(x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def components(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for node in self.parent:
            groups[self.find(node)].append(node)
        return dict(groups)


def _col(df: pd.DataFrame, *names: str) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def build_cell_crosswalk(
    model: pd.DataFrame,
    cmp: pd.DataFrame | None = None,
    cellosaurus_maps: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sanger model ID <-> DepMap ACH- ID. Asserted injective both ways."""
    mid = _col(model, "ModelID", "DepMap_ID", "depmap_id")
    sid = _col(model, "SangerModelID", "Sanger_Model_ID", "sanger_id")
    if mid is None or sid is None:
        raise ValueError(
            f"DepMap Model.csv missing ModelID/SangerModelID columns: {list(model.columns)}"
        )
    pairs = model[[mid, sid]].copy()
    pairs.columns = ["depmap_id", "sanger_model_id"]
    pairs["depmap_id"] = pairs["depmap_id"].astype(str).str.strip()
    pairs["sanger_model_id"] = pairs["sanger_model_id"].astype(str).str.strip()
    pairs = pairs.loc[
        pairs["depmap_id"].str.startswith("ACH-")
        & pairs["sanger_model_id"].str.startswith("SIDM")
    ].copy()
    pairs["source"] = "depmap_model"

    extra_frames = [pairs]
    if cmp is not None:
        c_mid = _col(cmp, "BROAD_ID", "DepMap_ID", "model_id", "BROAD")
        c_sid = _col(cmp, "model_id", "MODEL_ID", "sanger_id", "SIDM")
        # CMP uses model_id = SIDM...
        sid_cmp = _col(cmp, "model_id", "MODEL_ID")
        broad_cmp = _col(cmp, "BROAD_ID", "broad_id", "DepMap_ID")
        if sid_cmp and broad_cmp:
            extra = cmp[[broad_cmp, sid_cmp]].copy()
            extra.columns = ["depmap_id", "sanger_model_id"]
            extra["depmap_id"] = extra["depmap_id"].astype(str).str.strip()
            extra["sanger_model_id"] = extra["sanger_model_id"].astype(str).str.strip()
            extra = extra.loc[
                extra["depmap_id"].str.startswith("ACH-")
                & extra["sanger_model_id"].str.startswith("SIDM")
            ].copy()
            extra["source"] = "cmp_model_list"
            extra_frames.append(extra)

    if cellosaurus_maps is not None:
        cvcl_depmap: dict[str, str] = cellosaurus_maps.get("cvcl_to_depmap", {})
        cvcl_sanger: dict[str, str] = cellosaurus_maps.get("cvcl_to_sanger", {})
        rows = []
        for cvcl, depmap_id in cvcl_depmap.items():
            sanger = cvcl_sanger.get(cvcl)
            if sanger:
                rows.append(
                    {
                        "depmap_id": depmap_id,
                        "sanger_model_id": sanger,
                        "source": "cellosaurus",
                    }
                )
        if rows:
            extra_frames.append(pd.DataFrame(rows))

    all_pairs = pd.concat(extra_frames, ignore_index=True)
    # Prefer DepMap Model.csv, then CMP, then Cellosaurus.
    source_rank = {"depmap_model": 0, "cmp_model_list": 1, "cellosaurus": 2}
    all_pairs["_rank"] = all_pairs["source"].map(source_rank).fillna(9)
    all_pairs = all_pairs.sort_values(["_rank"]).drop(columns="_rank")

    sanger_dups = all_pairs[all_pairs.duplicated("sanger_model_id", keep=False)]
    depmap_dups = all_pairs[all_pairs.duplicated("depmap_id", keep=False)]
    n_sanger_conflict = int(sanger_dups["sanger_model_id"].nunique()) if len(sanger_dups) else 0
    n_depmap_conflict = int(depmap_dups["depmap_id"].nunique()) if len(depmap_dups) else 0

    # Resolve conflicts by preferred source; then drop remaining collisions.
    all_pairs = all_pairs.drop_duplicates("sanger_model_id", keep="first")
    all_pairs = all_pairs.drop_duplicates("depmap_id", keep="first")

    if not all_pairs["sanger_model_id"].is_unique or not all_pairs["depmap_id"].is_unique:
        raise AssertionError("Cell-line crosswalk is not injective after conflict resolution")

    report = {
        "n_pairs": int(len(all_pairs)),
        "n_sanger_id_conflicts_seen": n_sanger_conflict,
        "n_depmap_id_conflicts_seen": n_depmap_conflict,
        "sources": all_pairs["source"].value_counts().to_dict(),
    }
    LOGGER.info(
        "Crosswalk: %d injective pairs (sanger conflicts seen=%d, depmap conflicts seen=%d)",
        report["n_pairs"],
        n_sanger_conflict,
        n_depmap_conflict,
    )
    return all_pairs.reset_index(drop=True), report


def match_gdsc_to_depmap(
    gdsc: pd.DataFrame,
    crosswalk: pd.DataFrame,
    min_match_rate: float,
    interim_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    sanger_col = None
    for cand in ("SANGER_MODEL_ID", "SANGER_ID", "MODEL_ID"):
        if cand in gdsc.columns:
            sanger_col = cand
            break
    if sanger_col is None:
        raise ValueError(f"GDSC table has no Sanger model ID column: {list(gdsc.columns)}")

    gdsc = gdsc.copy()
    gdsc["_sanger"] = gdsc[sanger_col].astype(str).str.strip()
    gdsc_ids = sorted({i for i in gdsc["_sanger"] if i.startswith("SIDM")})
    walk_sanger = set(crosswalk["sanger_model_id"])
    walk_depmap = set(crosswalk["depmap_id"])

    matched = [i for i in gdsc_ids if i in walk_sanger]
    unmatched_gdsc = [i for i in gdsc_ids if i not in walk_sanger]
    # DepMap IDs in the walk that never appear on the GDSC side
    gdsc_depmap = set(
        crosswalk.loc[crosswalk["sanger_model_id"].isin(gdsc_ids), "depmap_id"]
    )
    unmatched_depmap = sorted(walk_depmap - gdsc_depmap)

    match_rate = (len(matched) / len(gdsc_ids)) if gdsc_ids else 0.0
    LOGGER.info(
        "GDSC2 ↔ DepMap match rate: %d/%d = %.1f%% (unmatched GDSC=%d, unmatched DepMap in walk=%d)",
        len(matched),
        len(gdsc_ids),
        100 * match_rate,
        len(unmatched_gdsc),
        len(unmatched_depmap),
    )
    interim_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sanger_model_id": unmatched_gdsc, "side": "gdsc"}).to_csv(
        interim_dir / "unmatched_gdsc_cell_ids.csv", index=False
    )
    pd.DataFrame({"depmap_id": unmatched_depmap, "side": "depmap"}).to_csv(
        interim_dir / "unmatched_depmap_cell_ids.csv", index=False
    )
    report = {
        "n_gdsc_sanger_ids": len(gdsc_ids),
        "n_matched": len(matched),
        "n_unmatched_gdsc": len(unmatched_gdsc),
        "n_unmatched_depmap": len(unmatched_depmap),
        "match_rate": match_rate,
        "unmatched_gdsc_ids": unmatched_gdsc,
        "unmatched_depmap_ids_count": len(unmatched_depmap),
    }
    if match_rate < min_match_rate:
        raise RuntimeError(
            f"Cell-line match rate {match_rate:.1%} is below the {min_match_rate:.0%} gate. "
            f"Unmatched GDSC IDs: {len(unmatched_gdsc)}. Stopping."
        )
    return gdsc, report


# ---------------------------------------------------------------------------
# Cellosaurus
# ---------------------------------------------------------------------------

def parse_cellosaurus(path: Path) -> dict[str, Any]:
    """Parse OI relatedness, DepMap/Sanger xrefs, and problematic-line flags."""
    uf = UnionFind()
    cvcl_to_depmap: dict[str, str] = {}
    cvcl_to_sanger: dict[str, str] = {}
    depmap_to_cvcl: dict[str, str] = {}
    sanger_to_cvcl: dict[str, str] = {}
    problematic: dict[str, str] = {}
    names: dict[str, str] = {}

    current_ac: str | None = None
    current_id: str | None = None
    current_cc: list[str] = []
    current_oi: list[str] = []
    current_depmap: list[str] = []
    current_sanger: list[str] = []
    n_records = 0

    def flush() -> None:
        nonlocal n_records
        if not current_ac:
            return
        n_records += 1
        uf.add(current_ac)
        if current_id:
            names[current_ac] = current_id
        for other in current_oi:
            uf.union(current_ac, other)
        for ach in current_depmap:
            cvcl_to_depmap[current_ac] = ach
            depmap_to_cvcl[ach] = current_ac
        for sid in current_sanger:
            cvcl_to_sanger[current_ac] = sid
            sanger_to_cvcl[sid] = current_ac
        for note in current_cc:
            low = note.lower()
            if "misidentif" in low or "contaminat" in low or "problematic cell line" in low:
                problematic[current_ac] = note
                break

    LOGGER.info("Parsing Cellosaurus from %s", path)
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("ID   "):
                current_id = line[5:].strip().rstrip(".")
            elif line.startswith("AC   "):
                m = _AC_RE.match(line)
                if m and current_ac is None:
                    current_ac = m.group(1)
            elif line.startswith("DR   "):
                m = _DR_DEPMAP.match(line)
                if m:
                    current_depmap.append(m.group(1))
                m = _DR_SANGER.match(line)
                if m:
                    current_sanger.append(m.group(1))
            elif line.startswith("OI   "):
                m = _OI_RE.match(line)
                if m:
                    current_oi.append(m.group(1))
            elif line.startswith("CC   "):
                text = line[5:].strip()
                if text.lower().startswith("problematic cell line"):
                    current_cc.append(text)
            elif line.startswith("//"):
                flush()
                current_ac = None
                current_id = None
                current_cc = []
                current_oi = []
                current_depmap = []
                current_sanger = []
        flush()

    components = uf.components()
    cvcl_to_group = {node: root for root, members in components.items() for node in members}
    LOGGER.info(
        "Cellosaurus: %d records, %d DepMap xrefs, %d Sanger xrefs, %d problematic, %d OI components",
        n_records,
        len(cvcl_to_depmap),
        len(cvcl_to_sanger),
        len(problematic),
        len(components),
    )
    return {
        "n_records": n_records,
        "cvcl_to_depmap": cvcl_to_depmap,
        "cvcl_to_sanger": cvcl_to_sanger,
        "depmap_to_cvcl": depmap_to_cvcl,
        "sanger_to_cvcl": sanger_to_cvcl,
        "cvcl_to_group": cvcl_to_group,
        "problematic_cvcl": problematic,
        "names": names,
        "n_oi_components": len(components),
        "n_problematic": len(problematic),
    }


def assign_patient_groups(
    cell_ids: Iterable[str],
    cellosaurus_maps: dict[str, Any] | None,
    model: pd.DataFrame,
    relatedness_source: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return one row per cell_id with patient_group_id.

    Cellosaurus OI connected components are the default grouping. Lines with
    no OI record become singletons. Fallback: DepMap PatientID.
    """
    cells = pd.Series(list(cell_ids), name="cell_id").astype(str)
    out = pd.DataFrame({"cell_id": cells.unique()})

    if relatedness_source == "cellosaurus" and cellosaurus_maps is not None:
        depmap_to_cvcl = cellosaurus_maps["depmap_to_cvcl"]
        cvcl_to_group = cellosaurus_maps["cvcl_to_group"]
        groups = []
        for cid in out["cell_id"]:
            cvcl = depmap_to_cvcl.get(cid)
            if cvcl is None:
                groups.append(f"PG_SINGLETON_{cid}")
            else:
                root = cvcl_to_group.get(cvcl, cvcl)
                groups.append(f"PG_{root}")
        out["patient_group_id"] = groups
        out["relatedness_source"] = "cellosaurus"
    else:
        mid = _col(model, "ModelID", "DepMap_ID")
        pid = _col(model, "PatientID", "patient_id")
        lookup: dict[str, str] = {}
        if mid and pid:
            tmp = model[[mid, pid]].copy()
            tmp[mid] = tmp[mid].astype(str)
            tmp[pid] = tmp[pid].astype(str).str.strip()
            for model_id, patient in zip(tmp[mid], tmp[pid]):
                if patient and patient.lower() not in {"nan", "none", ""}:
                    lookup[model_id] = f"PG_PT_{patient}"
        groups = [lookup.get(cid, f"PG_SINGLETON_{cid}") for cid in out["cell_id"]]
        out["patient_group_id"] = groups
        out["relatedness_source"] = "depmap_patient_id"

    n_groups = int(out["patient_group_id"].nunique())
    n_non_singleton = int(
        out.groupby("patient_group_id").size().gt(1).sum()
        if n_groups
        else 0
    )
    LOGGER.info(
        "Relatedness via %s: %d cell lines -> %d patient groups (%d multi-line groups)",
        out["relatedness_source"].iloc[0] if len(out) else relatedness_source,
        len(out),
        n_groups,
        n_non_singleton,
    )
    stats = {
        "relatedness_source": relatedness_source if cellosaurus_maps is not None else "depmap_patient_id",
        "n_cell_lines": int(len(out)),
        "n_patient_groups": n_groups,
        "n_multi_line_groups": n_non_singleton,
    }
    return out, stats


def _supplement_xrefs_from_model(
    maps: dict[str, Any], model: pd.DataFrame
) -> dict[str, Any]:
    """Fill missing ACH↔CVCL links from DepMap Model.csv RRID."""
    mid = _col(model, "ModelID", "DepMap_ID")
    rrid = _col(model, "RRID")
    sid = _col(model, "SangerModelID", "Sanger_Model_ID")
    if mid is None or rrid is None:
        return maps
    added = 0
    sanger_vals = (
        model[sid].fillna("").astype(str) if sid else pd.Series([""] * len(model), index=model.index)
    )
    for ach, cvcl, sanger in zip(
        model[mid].fillna("").astype(str),
        model[rrid].fillna("").astype(str),
        sanger_vals,
    ):
        if not ach.startswith("ACH-") or not cvcl.startswith("CVCL_"):
            continue
        if ach not in maps["depmap_to_cvcl"]:
            maps["depmap_to_cvcl"][ach] = cvcl
            maps["cvcl_to_depmap"].setdefault(cvcl, ach)
            added += 1
        if sanger.startswith("SIDM"):
            maps["cvcl_to_sanger"].setdefault(cvcl, sanger)
            maps["sanger_to_cvcl"].setdefault(sanger, cvcl)
    LOGGER.info("Supplemented %d ACH↔CVCL links from Model.csv RRID", added)
    return maps


def problematic_depmap_ids(cellosaurus_maps: dict[str, Any]) -> dict[str, str]:
    """Map ACH- ID -> Cellosaurus problematic note."""
    out: dict[str, str] = {}
    cvcl_to_depmap = cellosaurus_maps["cvcl_to_depmap"]
    for cvcl, note in cellosaurus_maps["problematic_cvcl"].items():
        ach = cvcl_to_depmap.get(cvcl)
        if ach:
            out[ach] = note
    return out


# ---------------------------------------------------------------------------
# Compound mapping (CTRPv2 ↔ GDSC2) via InChIKey
# ---------------------------------------------------------------------------

def _smiles_to_inchikey(smiles: str) -> str | None:
    try:
        from rdkit import Chem  # type: ignore
        from rdkit.Chem import inchi as rd_inchi  # type: ignore
    except ImportError:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    key = rd_inchi.MolToInchiKey(mol)
    return key or None


def _extract_inchikey_series(df: pd.DataFrame) -> pd.Series:
    col = _col(df, "inchikey", "InChIKey", "INCHIKEY", "inchi_key")
    if col:
        return df[col].astype(str).str.strip()
    return pd.Series([None] * len(df), index=df.index)


def map_compounds_ctrp_gdsc(
    gdsc: pd.DataFrame,
    gdsc_anno: pd.DataFrame | None,
    ctrp_compounds: pd.DataFrame | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Map CTRPv2 ↔ GDSC2 via InChIKey; SMILES only as a fallback resolver."""
    gdsc_drugs = (
        gdsc[["DRUG_ID", "DRUG_NAME"]]
        .dropna(subset=["DRUG_ID"])
        .drop_duplicates("DRUG_ID")
        .copy()
    )
    gdsc_drugs["DRUG_ID"] = gdsc_drugs["DRUG_ID"].astype(int)
    gdsc_drugs["drug_name_norm"] = gdsc_drugs["DRUG_NAME"].astype(str).str.strip().str.lower()

    gdsc_drugs["inchikey"] = pd.NA
    if gdsc_anno is not None:
        id_col = _col(gdsc_anno, "DRUG_ID", "drug_id", "DRUG ID")
        key_col = _col(gdsc_anno, "inchikey", "InChIKey", "INCHIKEY")
        smi_col = _col(gdsc_anno, "smiles", "SMILES", "canonical_smiles")
        if id_col and key_col:
            extra = gdsc_anno[[id_col, key_col]].copy()
            extra.columns = ["DRUG_ID", "inchikey"]
            extra["DRUG_ID"] = pd.to_numeric(extra["DRUG_ID"], errors="coerce")
            extra = extra.dropna(subset=["DRUG_ID"])
            extra["DRUG_ID"] = extra["DRUG_ID"].astype(int)
            extra["inchikey"] = extra["inchikey"].astype(str).str.strip()
            extra = extra.loc[extra["inchikey"].str.match(_INCHI_RE, na=False)]
            gdsc_drugs = gdsc_drugs.merge(extra, on="DRUG_ID", how="left", suffixes=("", "_anno"))
            if "inchikey_anno" in gdsc_drugs.columns:
                gdsc_drugs["inchikey"] = gdsc_drugs["inchikey"].fillna(gdsc_drugs["inchikey_anno"])
                gdsc_drugs = gdsc_drugs.drop(columns=["inchikey_anno"])
        if id_col and smi_col:
            need = gdsc_drugs["inchikey"].isna()
            smi_map = (
                gdsc_anno[[id_col, smi_col]]
                .dropna()
                .assign(**{id_col: lambda d: pd.to_numeric(d[id_col], errors="coerce")})
                .dropna(subset=[id_col])
            )
            smi_lookup = {
                int(i): str(s)
                for i, s in zip(smi_map[id_col], smi_map[smi_col])
            }
            resolved = 0
            for idx in gdsc_drugs.index[need]:
                smi = smi_lookup.get(int(gdsc_drugs.at[idx, "DRUG_ID"]))
                if not smi:
                    continue
                key = _smiles_to_inchikey(smi)
                if key:
                    gdsc_drugs.at[idx, "inchikey"] = key
                    resolved += 1
            if resolved:
                LOGGER.info("Resolved %d GDSC InChIKeys from SMILES", resolved)

    if ctrp_compounds is None:
        report = {
            "n_gdsc_drugs": int(len(gdsc_drugs)),
            "n_ctrp_compounds": 0,
            "n_mapped": 0,
            "n_excluded_no_inchikey": 0,
            "ctrp_available": False,
        }
        LOGGER.warning("CTRPv2 compound table missing; ceiling map not built")
        return pd.DataFrame(columns=["drug_id", "ctrp_master_cpd_id", "inchikey"]), report

    cpd_id = _col(ctrp_compounds, "master_cpd_id", "cpd_id")
    cpd_smi = _col(ctrp_compounds, "cpd_smiles", "smiles", "SMILES")
    cpd_key = _col(ctrp_compounds, "inchikey", "InChIKey", "cpd_inchikey")
    cpd_name = _col(ctrp_compounds, "cpd_name", "compound_name")
    ctrp = ctrp_compounds.copy()
    ctrp["_id"] = ctrp[cpd_id] if cpd_id else range(len(ctrp))
    if cpd_key:
        ctrp["_inchikey"] = ctrp[cpd_key].astype(str).str.strip()
    else:
        ctrp["_inchikey"] = pd.NA
    n_smiles_resolved = 0
    n_no_key = 0
    if cpd_smi is not None:
        for idx in ctrp.index:
            key = ctrp.at[idx, "_inchikey"]
            if isinstance(key, str) and _INCHI_RE.match(key):
                continue
            smi = ctrp.at[idx, cpd_smi]
            if pd.isna(smi):
                n_no_key += 1
                continue
            resolved = _smiles_to_inchikey(str(smi))
            if resolved:
                ctrp.at[idx, "_inchikey"] = resolved
                n_smiles_resolved += 1
            else:
                n_no_key += 1
    else:
        n_no_key = int(ctrp["_inchikey"].isna().sum())

    valid = ctrp["_inchikey"].astype(str).str.match(_INCHI_RE, na=False)
    n_excluded = int((~valid).sum())
    ctrp_valid = ctrp.loc[valid, ["_id", "_inchikey"]].drop_duplicates("_inchikey")
    if cpd_name:
        ctrp_valid = ctrp_valid.merge(
            ctrp.loc[valid, ["_id", cpd_name]], on="_id", how="left"
        )

    gdsc_valid = gdsc_drugs.dropna(subset=["inchikey"]).copy()
    gdsc_valid = gdsc_valid.loc[gdsc_valid["inchikey"].astype(str).str.match(_INCHI_RE, na=False)]
    mapped = gdsc_valid.merge(
        ctrp_valid, left_on="inchikey", right_on="_inchikey", how="inner"
    )
    mapped = mapped.rename(columns={"DRUG_ID": "drug_id", "_id": "ctrp_master_cpd_id"})
    keep = ["drug_id", "DRUG_NAME", "ctrp_master_cpd_id", "inchikey"]
    mapped = mapped[[c for c in keep if c in mapped.columns]].drop_duplicates()

    report = {
        "n_gdsc_drugs": int(len(gdsc_drugs)),
        "n_gdsc_with_inchikey": int(len(gdsc_valid)),
        "n_ctrp_compounds": int(len(ctrp)),
        "n_ctrp_with_inchikey": int(valid.sum()),
        "n_ctrp_inchikey_from_smiles": n_smiles_resolved,
        "n_excluded_no_inchikey": n_excluded,
        "n_mapped": int(len(mapped)),
        "ctrp_available": True,
    }
    LOGGER.info(
        "CTRPv2 ↔ GDSC2 InChIKey map: %d mapped; %d CTRP compounds excluded (no InChIKey/SMILES)",
        report["n_mapped"],
        n_excluded,
    )
    return mapped, report


def run_harmonize(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    interim = Path(cfg["paths"]["interim"])
    processed = Path(cfg["paths"]["processed"])
    interim.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    gdsc = load_gdsc2_dose_response(cfg)
    model = load_depmap_model(cfg)
    cmp = load_cmp_model_list(cfg)
    gdsc_anno = load_gdsc_compounds(cfg)
    ctrp_compounds = load_ctrp_compounds(cfg)

    relatedness_source = "cellosaurus"
    cellosaurus_maps: dict[str, Any] | None = None
    try:
        cellosaurus_maps = parse_cellosaurus(cellosaurus_path(cfg))
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning(
            "Cellosaurus parsing failed (%s); falling back to DepMap PatientID", exc
        )
        relatedness_source = "depmap_patient_id"
        cellosaurus_maps = None
    if cellosaurus_maps is not None:
        try:
            cellosaurus_maps = _supplement_xrefs_from_model(cellosaurus_maps, model)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Model.csv RRID supplement failed (%s); using Cellosaurus xrefs only", exc)
        compact = {
            "n_records": cellosaurus_maps["n_records"],
            "n_oi_components": cellosaurus_maps["n_oi_components"],
            "n_problematic": cellosaurus_maps["n_problematic"],
            "depmap_to_cvcl": cellosaurus_maps["depmap_to_cvcl"],
            "cvcl_to_group": cellosaurus_maps["cvcl_to_group"],
            "cvcl_to_depmap": cellosaurus_maps["cvcl_to_depmap"],
            "cvcl_to_sanger": cellosaurus_maps["cvcl_to_sanger"],
            "problematic_cvcl": cellosaurus_maps["problematic_cvcl"],
        }
        (interim / "cellosaurus_maps.json").write_text(
            json.dumps(compact), encoding="utf-8"
        )

    crosswalk, xwalk_report = build_cell_crosswalk(model, cmp, cellosaurus_maps)
    crosswalk.to_parquet(processed / "cell_crosswalk.parquet", index=False)
    gdsc, match_report = match_gdsc_to_depmap(
        gdsc, crosswalk, float(cfg["harmonize"]["min_match_rate"]), interim
    )

    compound_map, compound_report = map_compounds_ctrp_gdsc(gdsc, gdsc_anno, ctrp_compounds)
    compound_map.to_parquet(processed / "compound_map.parquet", index=False)

    report = {
        "crosswalk": xwalk_report,
        "match": match_report,
        "compounds": compound_report,
        "relatedness_source": relatedness_source,
        "cellosaurus": (
            {
                "n_records": cellosaurus_maps["n_records"],
                "n_oi_components": cellosaurus_maps["n_oi_components"],
                "n_problematic": cellosaurus_maps["n_problematic"],
                "n_depmap_xrefs": len(cellosaurus_maps["depmap_to_cvcl"]),
            }
            if cellosaurus_maps is not None
            else None
        ),
    }
    (interim / "harmonize_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    return report
