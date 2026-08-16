"""Raw download, parse, and development/frozen loaders.

Cached raw files are never re-downloaded inside a run. Frozen response rows
are physically filtered out of the development loader and the frozen loader
raises unless the caller is the final-evaluation script.
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import pandas as pd
from tqdm import tqdm

from drugresp.config import load_config, raw_path

LOGGER = logging.getLogger(__name__)

FROZEN_EVAL_CONFIRM = "final-evaluation"

USER_AGENT = "drugresp/0.1 (GDSC2+DepMap predictability study; research use)"


# ---------------------------------------------------------------------------
# Checksums + download
# ---------------------------------------------------------------------------

def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")


def write_checksum_sidecar(path: Path, digest: str | None = None) -> str:
    digest = digest or sha256_file(path)
    _sidecar_path(path).write_text(digest + "\n", encoding="utf-8")
    return digest


def read_checksum_sidecar(path: Path) -> str | None:
    side = _sidecar_path(path)
    if not side.is_file():
        return None
    return side.read_text(encoding="utf-8").strip().split()[0]


def _download_one(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    parsed = urlparse(url)
    LOGGER.info("Downloading %s -> %s", url, dest.name)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as resp:
        total = resp.headers.get("Content-Length")
        total_i = int(total) if total and total.isdigit() else None
        with open(tmp, "wb") as fh, tqdm(
            total=total_i,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest.name,
        ) as bar:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                fh.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)
    # ftp: scheme is handled by urllib; unused parsed keeps the import live
    _ = parsed.scheme


def ensure_raw_file(
    dest: Path,
    urls: Iterable[str],
    expected_sha256: str | None = None,
    min_bytes: int = 0,
) -> tuple[Path, str]:
    """Return (path, sha256). Reuses a cached file; never re-downloads it."""
    if dest.is_file() and dest.stat().st_size > 0:
        if min_bytes and dest.stat().st_size < min_bytes:
            dest.unlink()
            side = _sidecar_path(dest)
            if side.exists():
                side.unlink()
        else:
            digest = read_checksum_sidecar(dest) or write_checksum_sidecar(dest)
            if expected_sha256 and digest.lower() != expected_sha256.lower():
                raise ValueError(
                    f"Checksum mismatch for cached {dest.name}: "
                    f"got {digest}, expected {expected_sha256}"
                )
            LOGGER.info("Using cached %s (%s)", dest.name, digest[:12])
            return dest, digest

    last_err: Exception | None = None
    for url in urls:
        try:
            _download_one(url, dest)
            last_err = None
            break
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            LOGGER.warning("Download failed for %s: %s", url, exc)
            last_err = exc
            partial = dest.with_suffix(dest.suffix + ".partial")
            if partial.exists():
                partial.unlink()
    if last_err is not None or not dest.is_file():
        raise RuntimeError(f"Could not download {dest.name} from any URL") from last_err

    if min_bytes and dest.stat().st_size < min_bytes:
        size = dest.stat().st_size
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded {dest.name} is only {size} bytes "
            f"(min_bytes={min_bytes}); treating as a failed fetch"
        )
    digest = write_checksum_sidecar(dest)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise ValueError(
            f"Checksum mismatch for downloaded {dest.name}: "
            f"got {digest}, expected {expected_sha256}"
        )
    LOGGER.info("Cached %s sha256=%s", dest.name, digest)
    return dest, digest


def acquire_all(cfg: dict[str, Any] | None = None) -> dict[str, dict[str, str]]:
    """Download every configured source that is not already cached."""
    cfg = cfg or load_config()
    raw_dir = Path(cfg["paths"]["raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict[str, str]] = {}
    for key, spec in cfg["download"]["sources"].items():
        dest = raw_dir / spec["filename"]
        try:
            path, digest = ensure_raw_file(
                dest,
                spec["urls"],
                spec.get("sha256"),
                min_bytes=int(spec.get("min_bytes") or 0),
            )
            records[key] = {
                "path": str(path),
                "sha256": digest,
                "bytes": str(path.stat().st_size),
                "status": "ok",
            }
        except Exception as exc:  # noqa: BLE001 — surface per-source failures
            LOGGER.error("Failed to acquire %s: %s", key, exc)
            records[key] = {"path": str(dest), "status": f"error: {exc}"}
    checksums_path = Path(cfg["paths"]["results"]) / "raw_checksums.json"
    checksums_path.parent.mkdir(parents=True, exist_ok=True)
    checksums_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def _read_table(path: Path, **kwargs: Any) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(path, **kwargs)
    if name.endswith(".csv.gz"):
        return pd.read_csv(path, compression="gzip", **kwargs)
    if name.endswith(".tsv") or name.endswith(".txt"):
        sep = kwargs.pop("sep", "\t")
        return pd.read_csv(path, sep=sep, **kwargs)
    return pd.read_csv(path, **kwargs)


def _norm_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_gdsc2_dose_response(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    path = raw_path(cfg, "gdsc2_dose_response")
    cache = Path(cfg["paths"]["interim"]) / "gdsc2_dose_response.parquet"
    if cache.is_file() and cache.stat().st_mtime >= path.stat().st_mtime:
        df = pd.read_parquet(cache)
        LOGGER.info("GDSC2 dose-response (cached): %d rows", len(df))
        return df
    df = _norm_columns(_read_table(path))
    rename = {c: c.upper().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=rename)
    if "DATASET" in df.columns:
        keep = df["DATASET"].astype(str).str.upper().eq("GDSC2")
        # A dedicated GDSC2 file has DATASET==GDSC2 on every row; keep all if so.
        if keep.any():
            n_drop = int((~keep).sum())
            if n_drop:
                LOGGER.info("Dropped %d non-GDSC2 rows from dose-response table", n_drop)
            df = df.loc[keep].copy()
    LOGGER.info("GDSC2 dose-response: %d rows, %d columns", len(df), df.shape[1])
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def load_gdsc_compounds(cfg: dict[str, Any] | None = None) -> pd.DataFrame | None:
    cfg = cfg or load_config()
    path = raw_path(cfg, "gdsc_compounds")
    if not path.is_file():
        LOGGER.warning("GDSC compound annotation missing: %s", path)
        return None
    try:
        df = _norm_columns(_read_table(path))
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Could not parse GDSC compounds: %s", exc)
        return None
    LOGGER.info("GDSC compounds: %d rows", len(df))
    return df


def load_gdsc_cell_annotations(cfg: dict[str, Any] | None = None) -> pd.DataFrame | None:
    cfg = cfg or load_config()
    path = raw_path(cfg, "gdsc_cell_lines")
    if not path.is_file():
        LOGGER.warning("GDSC cell-line annotation missing: %s", path)
        return None
    try:
        # Cell_Lines_Details.xlsx has a COSMIC sheet; try the first sheet then named.
        xl = pd.ExcelFile(path)
        sheet = "COSMIC tissue classification" if "COSMIC tissue classification" in xl.sheet_names else xl.sheet_names[0]
        df = _norm_columns(pd.read_excel(path, sheet_name=sheet))
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Could not parse GDSC cell annotations: %s", exc)
        return None
    LOGGER.info("GDSC cell annotations: %d rows", len(df))
    return df


def load_cmp_model_list(cfg: dict[str, Any] | None = None) -> pd.DataFrame | None:
    cfg = cfg or load_config()
    path = raw_path(cfg, "cmp_model_list")
    if not path.is_file():
        return None
    try:
        df = _norm_columns(_read_table(path))
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Could not parse CMP model list: %s", exc)
        return None
    LOGGER.info("CMP model list: %d rows", len(df))
    return df


def load_depmap_model(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    path = raw_path(cfg, "depmap_model")
    df = _norm_columns(pd.read_csv(path))
    LOGGER.info("DepMap Model.csv: %d rows", len(df))
    return df


def load_expression_cell_ids(cfg: dict[str, Any] | None = None) -> set[str]:
    """IDs of lines with an expression profile. Does not load the matrix."""
    cfg = cfg or load_config()
    path = raw_path(cfg, "depmap_expression")
    ids = pd.read_csv(path, usecols=[0], dtype=str).iloc[:, 0].dropna().astype(str)
    out = {i.strip() for i in ids if i.strip() and i.strip().lower() != "nan"}
    LOGGER.info("Expression profiles: %d cell lines", len(out))
    return out


def load_expression_matrix(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Full log2(TPM+1) matrix (cells x genes). Unused in steps 1–4."""
    cfg = cfg or load_config()
    path = raw_path(cfg, "depmap_expression")
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    LOGGER.info("Expression matrix: %s", df.shape)
    return df


def load_mutations(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Somatic mutation table. Loaded and unused for modelling in v1."""
    cfg = cfg or load_config()
    path = raw_path(cfg, "depmap_mutations")
    df = pd.read_csv(path, low_memory=False)
    LOGGER.info("Mutations: %d rows", len(df))
    return df


def load_hotspot_matrix(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    path = raw_path(cfg, "depmap_mutations_hotspot")
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    LOGGER.info("Hotspot matrix: %s", df.shape)
    return df


def load_copy_number(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Copy-number matrix. Loaded and unused for modelling in v1."""
    cfg = cfg or load_config()
    path = raw_path(cfg, "depmap_copy_number")
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    LOGGER.info("Copy number matrix: %s", df.shape)
    return df


def load_copy_number_cell_ids(cfg: dict[str, Any] | None = None) -> set[str]:
    cfg = cfg or load_config()
    path = raw_path(cfg, "depmap_copy_number")
    if not path.is_file():
        return set()
    ids = pd.read_csv(path, usecols=[0], dtype=str).iloc[:, 0].dropna().astype(str)
    return {i.strip() for i in ids if i.strip() and i.strip().lower() != "nan"}


def _extract_ctrp_zip(cfg: dict[str, Any]) -> Path | None:
    archive = raw_path(cfg, "ctrpv2_archive")
    if not archive.is_file():
        return None
    dest_dir = Path(cfg["paths"]["raw"]) / "ctrpv2"
    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / ".extracted"
    if marker.is_file():
        return dest_dir
    if archive.stat().st_size < 100_000:
        LOGGER.warning(
            "CTRPv2 archive looks like a stub (%d bytes); not a real zip",
            archive.stat().st_size,
        )
        return None
    LOGGER.info("Extracting %s", archive.name)
    try:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest_dir)
    except zipfile.BadZipFile as exc:
        LOGGER.warning("CTRPv2 archive is not a valid zip: %s", exc)
        return None
    marker.write_text("ok\n", encoding="utf-8")
    return dest_dir


def _find_ctrp_file(root: Path, stem: str) -> Path | None:
    matches = list(root.rglob(stem))
    return matches[0] if matches else None


def load_ctrp_curves(cfg: dict[str, Any] | None = None) -> pd.DataFrame | None:
    cfg = cfg or load_config()
    root = _extract_ctrp_zip(cfg)
    if root is None:
        LOGGER.warning("CTRPv2 archive not available")
        return None
    path = _find_ctrp_file(root, "v20.data.curves_post_qc.txt")
    if path is None:
        LOGGER.warning("CTRPv2 curves file not found inside archive")
        return None
    df = pd.read_csv(path, sep="\t")
    LOGGER.info("CTRPv2 curves: %d rows", len(df))
    return df


def load_ctrp_compounds(cfg: dict[str, Any] | None = None) -> pd.DataFrame | None:
    cfg = cfg or load_config()
    root = _extract_ctrp_zip(cfg)
    if root is None:
        return None
    path = _find_ctrp_file(root, "v20.meta.per_compound.txt")
    if path is None:
        return None
    df = pd.read_csv(path, sep="\t")
    LOGGER.info("CTRPv2 compounds: %d rows", len(df))
    return df


def load_ctrp_cell_lines(cfg: dict[str, Any] | None = None) -> pd.DataFrame | None:
    cfg = cfg or load_config()
    root = _extract_ctrp_zip(cfg)
    if root is None:
        return None
    path = _find_ctrp_file(root, "v20.meta.per_cell_line.txt")
    if path is None:
        return None
    df = pd.read_csv(path, sep="\t")
    LOGGER.info("CTRPv2 cell lines: %d rows", len(df))
    return df


def cellosaurus_path(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_config()
    return raw_path(cfg, "cellosaurus")


# ---------------------------------------------------------------------------
# Development / frozen loaders
# ---------------------------------------------------------------------------

def _load_response_and_partition(
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    processed = Path(cfg["paths"]["processed"])
    response_path = processed / "response_long.parquet"
    partition_path = processed / "partition.parquet"
    if not response_path.is_file():
        raise FileNotFoundError(f"Missing {response_path}; run the clean step first")
    if not partition_path.is_file():
        raise FileNotFoundError(f"Missing {partition_path}; run the partition step first")
    return pd.read_parquet(response_path), pd.read_parquet(partition_path)


def load_development_pairs(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Development (cell, drug) rows with fold and collapsed lineage. No frozen cells."""
    cfg = cfg or load_config()
    resp = load_development_response(cfg)
    part = load_partition(cfg)
    dev = part.loc[
        part["split"].eq("development"),
        ["cell_id", "fold", "collapsed_lineage"],
    ].copy()
    dev["cell_id"] = dev["cell_id"].astype(str)
    resp = resp.copy()
    resp["cell_id"] = resp["cell_id"].astype(str)
    out = resp.merge(dev, on="cell_id", how="inner")
    if out["fold"].isna().any():
        raise RuntimeError("Development pairs missing fold assignment")
    out["fold"] = out["fold"].astype(int)
    return out


def load_development_response(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Loader used by every development module. Frozen rows are dropped."""
    cfg = cfg or load_config()
    response, part = _load_response_and_partition(cfg)
    frozen_cells = set(part.loc[part["split"].eq("frozen"), "cell_id"].astype(str))
    out = response.loc[~response["cell_id"].astype(str).isin(frozen_cells)].copy()
    if out["cell_id"].astype(str).isin(frozen_cells).any():
        raise RuntimeError("Development loader leaked frozen cell lines")
    return out


def load_frozen_response(
    cfg: dict[str, Any] | None = None,
    *,
    confirm: str | None = None,
) -> pd.DataFrame:
    """Final-evaluation only. Raises if *confirm* is not the evaluation token."""
    if confirm != FROZEN_EVAL_CONFIRM:
        raise PermissionError(
            "Frozen rows are loaded only by the final-evaluation script. "
            f"Pass confirm={FROZEN_EVAL_CONFIRM!r} to proceed."
        )
    cfg = cfg or load_config()
    response, part = _load_response_and_partition(cfg)
    frozen_cells = set(part.loc[part["split"].eq("frozen"), "cell_id"].astype(str))
    return response.loc[response["cell_id"].astype(str).isin(frozen_cells)].copy()


def load_partition(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    return pd.read_parquet(Path(cfg["paths"]["processed"]) / "partition.parquet")
