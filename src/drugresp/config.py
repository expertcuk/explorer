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
