"""Load and resolve config.yaml. All thresholds live here, not in code."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_CONFIG_CACHE: dict[str, Any] | None = None
_ROOT_CACHE: Path | None = None


def project_root(start: Path | None = None) -> Path:
    """Walk up from *start* (or this file) until config/config.yaml is found."""
    global _ROOT_CACHE
    if start is None and _ROOT_CACHE is not None:
        return _ROOT_CACHE
    here = (start or Path(__file__)).resolve()
    candidates = [here, *here.parents]
    for cand in candidates:
        if (cand / "config" / "config.yaml").is_file():
            _ROOT_CACHE = cand
            return cand
    cwd = Path.cwd()
    if (cwd / "config" / "config.yaml").is_file():
        _ROOT_CACHE = cwd
        return cwd
    raise FileNotFoundError("Could not locate config/config.yaml")


def load_config(path: Path | None = None, *, reload: bool = False) -> dict[str, Any]:
    """Load YAML config and resolve relative paths against the project root."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and not reload and path is None:
        return _CONFIG_CACHE
    root = project_root(path)
    cfg_path = path or (root / "config" / "config.yaml")
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    paths = cfg.setdefault("paths", {})
    for key in ("raw", "interim", "processed", "results"):
        p = Path(paths[key])
        paths[key] = p if p.is_absolute() else root / p
    cfg["_root"] = root
    cfg["_config_path"] = cfg_path
    _CONFIG_CACHE = cfg
    return cfg


def raw_path(cfg: dict[str, Any], source_key: str) -> Path:
    spec = cfg["download"]["sources"][source_key]
    return Path(cfg["paths"]["raw"]) / spec["filename"]


def create_run_dir(cfg: dict[str, Any], run_id: str) -> Path:
    """Create results/runs/<run_id>/. Halt if it already exists.

    Runs never write to results/ root. The directory is created here and
    nowhere else so a collision cannot be silently reused.
    """
    if not run_id or not str(run_id).strip():
        raise ValueError("run_id is required")
    run_id = str(run_id).strip()
    if "/" in run_id or "\\" in run_id or run_id in {".", ".."}:
        raise ValueError(f"run_id must be a single path segment, got {run_id!r}")
    dest = Path(cfg["paths"]["results"]) / "runs" / run_id
    if dest.exists():
        raise FileExistsError(f"Run directory already exists: {dest}. Halt.")
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def assert_inside_run_dir(path: Path, run_dir: Path) -> Path:
    path = Path(path).resolve()
    run_dir = Path(run_dir).resolve()
    if not path.is_relative_to(run_dir):
        raise RuntimeError(f"Refusing to write outside run dir {run_dir}: {path}")
    return path
