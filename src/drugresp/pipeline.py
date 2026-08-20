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
EXTRA_COMMANDS = (
    "block0c",
    "ridge_compare",
    "metric_fix",
    "full",
    "lineage_baseline",
    "lineage_unpenalized",
    "two_stage_full",
    "negative_controls",
    "reproducibility",
    "sanity",
    "bundle",
    "lift_diagnostics",
    "chemosensitivity",
    "frozen_final",
    "ctrp_replication",
    "joint_penalty",
    "robustness",
    "resampling_audit",
    "verification",
    "ctrp_penalty",
    "closing_checks",
    "serve",
)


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
    from drugresp.baselines import run_baselines
    from drugresp.clean import run_clean
    from drugresp.config import load_config
    from drugresp.features import run_features
    from drugresp.harmonize import run_harmonize
    from drugresp.io_load import acquire_all
    from drugresp.manifest import write_manifest
    from drugresp.models_perdrug import run_perdrug_enet
    from drugresp.partition import run_partition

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
    parser.add_argument(
        "--run-id",
        dest="run_id",
        default=None,
        help="required for block0c and ridge_compare; writes only to results/runs/<run_id>/",
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind host for serve")
    parser.add_argument("--port", type=int, default=8000, help="bind port for serve")
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            from drugresp.app import serve_app

            serve_app(host=args.host, port=args.port)
            return 0
        from drugresp.config import create_run_dir, load_config

        if args.command == "ctrp_penalty":
            cfg = load_config()
            _setup_logging(cfg["paths"]["results"])
            from drugresp.ctrp_penalty import run_ctrp_penalty_then_frozen

            run_ctrp_penalty_then_frozen(cfg)
            return 0

        if args.command in {
            "block0c",
            "ridge_compare",
            "metric_fix",
            "full",
            "lineage_baseline",
            "lineage_unpenalized",
            "two_stage_full",
            "negative_controls",
            "reproducibility",
            "sanity",
            "bundle",
            "lift_diagnostics",
            "chemosensitivity",
            "frozen_final",
            "ctrp_replication",
            "joint_penalty",
            "robustness",
            "resampling_audit",
            "verification",
            "closing_checks",
        }:
            if not args.run_id:
                raise ValueError(f"{args.command} requires --run-id")
            cfg = load_config()
            run_dir = create_run_dir(cfg, args.run_id)
            _setup_logging(run_dir)
            if args.command == "block0c":
                from drugresp.models_perdrug import run_block0c

                run_block0c(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "ridge_compare":
                from drugresp.compare_estimators import run_ridge_compare

                run_ridge_compare(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "metric_fix":
                from drugresp.metric_fix import run_metric_fix

                run_metric_fix(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "full":
                from drugresp.run_full import run_full

                run_full(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "lineage_baseline":
                from drugresp.lineage_baseline import run_lineage_baseline

                run_lineage_baseline(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "lineage_unpenalized":
                from drugresp.lineage_unpenalized import run_lineage_unpenalized

                run_lineage_unpenalized(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "two_stage_full":
                from drugresp.two_stage_full import run_two_stage_full

                run_two_stage_full(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "negative_controls":
                from drugresp.negative_controls import run_negative_control

                run_negative_control(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "reproducibility":
                from drugresp.ceiling import run_reproducibility

                run_reproducibility(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "sanity":
                from drugresp.sanity import run_sanity

                run_sanity(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "bundle":
                from drugresp.build_results import run_bundle

                run_bundle(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "lift_diagnostics":
                from drugresp.lift_diagnostics import run_lift_diagnostics

                run_lift_diagnostics(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "chemosensitivity":
                from drugresp.chemosensitivity import run_chemosensitivity

                run_chemosensitivity(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "frozen_final":
                from drugresp.frozen_final import run_frozen_final

                run_frozen_final(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "ctrp_replication":
                from drugresp.ctrp_replication import run_ctrp_replication

                run_ctrp_replication(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "joint_penalty":
                from drugresp.joint_penalty import run_joint_penalty

                run_joint_penalty(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "robustness":
                from drugresp.robustness import run_robustness

                run_robustness(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "resampling_audit":
                from drugresp.resampling_audit import run_resampling_audit

                run_resampling_audit(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "verification":
                from drugresp.verification import run_verification

                run_verification(cfg, run_id=args.run_id, run_dir=run_dir)
            elif args.command == "closing_checks":
                from drugresp.closing_checks import run_closing_checks

                run_closing_checks(cfg, run_id=args.run_id, run_dir=run_dir)
            else:
                raise ValueError(f"unknown extra command {args.command}")
        else:
            steps = list(STEPS) if args.command == "run" else [args.command]
            run(steps)
    except Exception:
        LOGGER.exception("Pipeline failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
