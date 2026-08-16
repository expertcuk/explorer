"""Run manifest: resolved config, git hash, package versions, seed."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from drugresp.config import load_config

PACKAGES = [
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
    "lightgbm",
    "pyarrow",
    "pyyaml",
    "fastapi",
    "uvicorn",
    "pytest",
    "tqdm",
    "openpyxl",
]


def git_commit(root: Path) -> str:
    """Return HEAD. Refuse a missing repo or a dirty working tree.

    A null / placeholder hash is not allowed: it would make the manifest
    look like it identified the code when it did not.
    """
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root,
            stderr=subprocess.PIPE,
            text=True,
        ).strip()
    except FileNotFoundError as exc:
        raise RuntimeError("git is not available; cannot record HEAD in the run manifest") from exc
    except (subprocess.CalledProcessError, OSError) as exc:
        err = ""
        if isinstance(exc, subprocess.CalledProcessError):
            err = (exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(
            "Cannot record git HEAD in the run manifest "
            f"(no repository or no commits). {err}"
        ) from exc
    if not head:
        raise RuntimeError("git rev-parse --verify HEAD returned empty")

    try:
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            stderr=subprocess.PIPE,
            text=True,
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        raise RuntimeError("Cannot determine whether the working tree is dirty") from exc
    dirty = porcelain.strip()
    if dirty:
        raise RuntimeError(
            "Working tree is dirty; refusing to write a run manifest. "
            "Commit or revert changes so HEAD identifies the code that produced the run.\n"
            f"{dirty}"
        )
    return head


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def config_hash(cfg: dict[str, Any]) -> str:
    payload = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def write_manifest(extras: dict[str, Any] | None = None, cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_config()
    root = Path(cfg["_root"])
    head = git_commit(root)
    resolved = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    # Paths as strings for JSON.
    resolved = json.loads(json.dumps(resolved, default=str))
    models = cfg.get("models") or {}
    body = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": head,
        "git_hash": head,
        "package_versions": package_versions(),
        "seed": cfg["seed"],
        "config_hash": config_hash(cfg),
        "config": resolved,
        "l1_ratio_grid": {
            "current": list(models.get("enet_l1_ratio") or []),
            "previous": list(models.get("enet_l1_ratio_previous") or []),
            "dropped": list(models.get("enet_l1_ratio_dropped") or []),
            "added": list(models.get("enet_l1_ratio_added") or []),
            "note": models.get("enet_l1_ratio_note"),
        },
    }
    if extras:
        body.update(extras)
    dest = Path(cfg["paths"]["results"]) / "run_manifest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(body, indent=2, default=str), encoding="utf-8")
    return dest
