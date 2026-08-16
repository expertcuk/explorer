"""CLI for the GDSC2 drug-response pipeline."""

from __future__ import annotations

import os

# Result-neutral: pin BLAS to one thread before numpy/sklearn import.
# Elastic-net parallelism is over drugs, not inside GEMM.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import logging
import sys
from typing import Sequence

from drugresp.baselines import run_baselines
from drugresp.clean import run_clean
from drugresp.config import load_config
from drugresp.features import run_features
from drugresp.harmonize import run_harmonize
from drugresp.io_load import acquire_all
from drugresp.manifest import write_manifest
from drugresp.models_perdrug import run_block0c, run_perdrug_enet
from drugresp.partition import run_partition

LOGGER = logging.getLogger("drugresp")

STEPS = (
    "acquire",
    "harmonize",
    "clean",
    "partition",
    "features",
    "baselines",
    "enet",
)
# Diagnostic commands. Never part of `run`.
EXTRA_COMMANDS = ("block0c",)


def _setup_logging(results_dir) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "pipeline.log"
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
        force=True,
    )


def run(steps: Sequence[str] | None = None) -> dict:
    cfg = load_config()
    for key in ("raw", "interim", "processed", "results"):
        cfg["paths"][key].mkdir(parents=True, exist_ok=True)
    _setup_logging(cfg["paths"]["results"])
    wanted = list(steps) if steps else list(STEPS)
    unknown = [s for s in wanted if s not in STEPS]
    if unknown:
        raise ValueError(f"Unknown steps: {unknown}. Valid: {STEPS}")

    extras: dict = {"steps_run": wanted}
    if "acquire" in wanted:
        extras["acquisition"] = acquire_all(cfg)
        required = [
            "gdsc2_dose_response",
            "depmap_model",
            "depmap_expression",
            "depmap_mutations_hotspot",
            "cellosaurus",
        ]
        failed = [
            k
            for k in required
            if extras["acquisition"].get(k, {}).get("status") != "ok"
        ]
        if failed:
            raise RuntimeError(f"Required raw sources failed: {failed}")

    if "harmonize" in wanted:
        extras["harmonize"] = run_harmonize(cfg)
    if "clean" in wanted:
        extras["clean"] = run_clean(cfg)
    if "partition" in wanted:
        extras["partition"] = run_partition(cfg)
    if "features" in wanted:
        extras["features"] = run_features(cfg)
    if "baselines" in wanted:
        extras["baselines"] = run_baselines(cfg)
    if "enet" in wanted:
        extras["enet"] = run_perdrug_enet(cfg)

    dest = write_manifest(extras, cfg)
    LOGGER.info("Wrote manifest %s", dest)
    return extras


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GDSC2 drug-response pipeline")
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=["run", *STEPS, *EXTRA_COMMANDS],
        help="run = all implemented steps; or a single step",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "block0c":
            cfg = load_config()
            for key in ("raw", "interim", "processed", "results"):
                cfg["paths"][key].mkdir(parents=True, exist_ok=True)
            _setup_logging(cfg["paths"]["results"])
            # Patch the existing manifest in place; do not rewrite the full
            # pipeline record (acquire…enet) via write_manifest.
            run_block0c(cfg)
        else:
            steps = list(STEPS) if args.command == "run" else [args.command]
            run(steps)
    except Exception:
        LOGGER.exception("Pipeline failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
