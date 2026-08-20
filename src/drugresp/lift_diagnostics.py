"""Lift ranking diagnostics. No training.

Does high lift_2sridge_over_lineage indicate residual expression signal,
or a weak lineage baseline? That decides the app's default ranking.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from drugresp.config import assert_inside_run_dir, create_run_dir, load_config
from drugresp.negative_controls import verify_prompt1_checksums

LOGGER = logging.getLogger(__name__)

V4_METRICS = Path("results/runs/v4_two_stage_full/per_drug_metrics.parquet")
V3_METRICS = Path("results/runs/v3_lineage_baseline/per_drug_metrics.parquet")
N_TOP = 20


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Named path does not exist: {path}")
    return path


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    number = float(value)
    return number if np.isfinite(number) else None


def _spearman(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = int(len(x))
    if n < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return {"n": n, "spearman": None, "pvalue": None}
    res = stats.spearmanr(x, y)
    return {"n": n, "spearman": float(res.correlation), "pvalue": float(res.pvalue)}


def _ci_excludes_zero(lo: Any, hi: Any) -> bool | None:
    lo_f = _finite(lo)
    hi_f = _finite(hi)
    if lo_f is None or hi_f is None:
        return None
    return bool(lo_f > 0.0 or hi_f < 0.0)


def _drug_row(rec: Any, lineage_percentile: float) -> dict[str, Any]:
    lo = _finite(rec.two_stage_ridge_minus_lineage_ci_lo)
    hi = _finite(rec.two_stage_ridge_minus_lineage_ci_hi)
    return {
        "drug_id": int(rec.drug_id),
        "drug_name": None if pd.isna(rec.drug_name) else str(rec.drug_name),
        "target_pathway": None if pd.isna(rec.target_pathway) else str(rec.target_pathway),
        "n_cell_lines": int(rec.n_cell_lines),
        "lineage_only": _finite(rec.spearman_lineage_only),
        "two_stage_ridge": _finite(rec.spearman_two_stage_ridge),
        "lift_2sridge_over_lineage": _finite(rec.two_stage_ridge_minus_lineage),
        "lift_ci_lo": lo,
        "lift_ci_hi": hi,
        "lift_ci_excludes_zero": _ci_excludes_zero(lo, hi),
        "lineage_only_percentile": lineage_percentile,
    }


def compute_lift_diagnostics(cfg: dict[str, Any]) -> dict[str, Any]:
    root = Path(cfg["_root"])
    v4 = pd.read_parquet(_require(root / V4_METRICS)).copy()
    v3 = pd.read_parquet(_require(root / V3_METRICS)).copy()
    v4["drug_id"] = v4["drug_id"].astype(int)
    v3["drug_id"] = v3["drug_id"].astype(int)
    if len(v4) != 266:
        raise RuntimeError(f"v4 per_drug_metrics has {len(v4)} drugs, expected 266")

    both = v4.merge(
        v3[["drug_id", "spearman_lineage"]].rename(columns={"spearman_lineage": "v3_lineage"}),
        on="drug_id",
        how="inner",
    )
    if len(both) != 266:
        raise RuntimeError(f"v4/v3 drug_id inner join has {len(both)} rows, expected 266")
    lineage_delta = (
        both["spearman_lineage_only"].to_numpy(dtype=np.float64)
        - both["v3_lineage"].to_numpy(dtype=np.float64)
    )
    max_abs_v3 = float(np.nanmax(np.abs(lineage_delta))) if len(lineage_delta) else float("nan")

    df = v4.copy()
    df["n_cell_lines"] = pd.to_numeric(df["n_rows"], errors="coerce")
    df["lift"] = pd.to_numeric(df["two_stage_ridge_minus_lineage"], errors="coerce")
    df["lineage"] = pd.to_numeric(df["spearman_lineage_only"], errors="coerce")
    df["ridge"] = pd.to_numeric(df["spearman_two_stage_ridge"], errors="coerce")
    df["ci_lo"] = pd.to_numeric(df["two_stage_ridge_minus_lineage_ci_lo"], errors="coerce")
    df["ci_hi"] = pd.to_numeric(df["two_stage_ridge_minus_lineage_ci_hi"], errors="coerce")
    df["ci_width"] = df["ci_hi"] - df["ci_lo"]
    df["bland_altman_mean"] = (df["ridge"] + df["lineage"]) / 2.0
    df["lineage_percentile"] = df["lineage"].rank(method="average", pct=True) * 100.0

    lift = df["lift"].to_numpy()
    lineage = df["lineage"].to_numpy()
    coupled = _spearman(lift, lineage)
    uncoupled = _spearman(lift, df["bland_altman_mean"].to_numpy())
    vs_n = _spearman(lift, df["n_cell_lines"].to_numpy())
    vs_width = _spearman(lift, df["ci_width"].to_numpy())

    df["lineage_quartile"] = pd.qcut(
        df["lineage"],
        4,
        labels=["Q1", "Q2", "Q3", "Q4"],
        duplicates="drop",
    )
    quartile_rows = []
    for label, block in df.groupby("lineage_quartile", observed=True):
        lifts = pd.to_numeric(block["lift"], errors="coerce")
        quartile_rows.append(
            {
                "quartile": str(label),
                "lineage_only_range": [
                    _finite(block["lineage"].min()),
                    _finite(block["lineage"].max()),
                ],
                "n_drugs": int(len(block)),
                "median_lift": _finite(lifts.median()),
                "win_rate": _finite((lifts > 0).mean()),
                "n_positive_lift": int((lifts > 0).sum()),
            }
        )

    by_lift = df.sort_values(["lift", "drug_id"], ascending=[False, True]).reset_index(drop=True)
    top_lift = by_lift.head(N_TOP)
    rest = by_lift.iloc[N_TOP:]
    if len(top_lift) != N_TOP or len(rest) != 246:
        raise RuntimeError(f"Top-20 split is {len(top_lift)} / {len(rest)}, expected 20 / 246")

    panel_median_lineage = float(df["lineage"].median())
    top_lineage = top_lift["lineage"].to_numpy(dtype=np.float64)
    rest_lineage = rest["lineage"].to_numpy(dtype=np.float64)
    mw = stats.mannwhitneyu(top_lineage, rest_lineage, alternative="less")
    n1, n2 = int(len(top_lineage)), int(len(rest_lineage))
    rank_biserial = float(1.0 - (2.0 * float(mw.statistic)) / (n1 * n2)) if n1 * n2 else float("nan")

    by_ci_lo = df.sort_values(["ci_lo", "drug_id"], ascending=[False, True]).reset_index(drop=True)
    top_ci = by_ci_lo.head(N_TOP)
    ordering_rho = _spearman(df["lift"].to_numpy(), df["ci_lo"].to_numpy())

    by_ridge = df.sort_values(["ridge", "drug_id"], ascending=[False, True]).reset_index(drop=True)
    top_ridge = by_ridge.head(N_TOP)

    def _ranked(frame: pd.DataFrame) -> list[dict[str, Any]]:
        out = []
        for i, rec in enumerate(frame.itertuples(index=False), start=1):
            row = _drug_row(rec, float(rec.lineage_percentile))
            row["rank"] = i
            out.append(row)
        return out

    return {
        "n_drugs": int(len(df)),
        "v3_lineage_agreement": {
            "source": V3_METRICS.as_posix(),
            "n_shared": int(len(both)),
            "max_abs_lineage_only": max_abs_v3,
            "identical": bool(max_abs_v3 == 0.0),
        },
        "coupling": {
            "lift_vs_lineage_only": {
                **coupled,
                "coupled": True,
                "interpretable_alone": False,
                "note": (
                    "Spearman of lift vs lineage_only is coupled and uninterpretable "
                    "on its own: lift = two_stage_ridge - lineage_only, so lineage_only "
                    "appears on both sides."
                ),
            },
            "bland_altman": {
                **uncoupled,
                "x": "(two_stage_ridge + lineage_only) / 2",
                "y": "lift_2sridge_over_lineage",
                "coupled": False,
                "note": (
                    "Uncoupled Bland-Altman form: Spearman of lift vs the mean of "
                    "the two Spearmans. This is the number that answers whether "
                    "high lift tracks a weak lineage baseline."
                ),
            },
        },
        "noise": {
            "lift_vs_n_cell_lines": {
                **vs_n,
                "note": (
                    "A material correlation would mean the lift ranking is partly "
                    "driven by sample size."
                ),
            },
            "lift_vs_lift_ci_width": {
                **vs_width,
                "note": (
                    "A material correlation would mean the lift ranking is partly "
                    "driven by estimation noise."
                ),
            },
        },
        "lineage_quartile_stratification": {
            "rule": "Quartiles of lineage_only Spearman across the 266-drug panel.",
            "q1_is": "weakest lineage baseline",
            "quartiles": quartile_rows,
        },
        "top20_by_lift": {
            "order": "lift_2sridge_over_lineage descending",
            "panel_median_lineage_only": panel_median_lineage,
            "n_top20_lineage_only_below_panel_median": int(
                (top_lift["lineage"] < panel_median_lineage).sum()
            ),
            "median_lineage_only_top20": _finite(top_lift["lineage"].median()),
            "median_lineage_only_remaining_246": _finite(rest["lineage"].median()),
            "mannwhitney_top20_vs_remaining": {
                "n_top": n1,
                "n_remaining": n2,
                "alternative": "less",
                "u": float(mw.statistic),
                "pvalue": float(mw.pvalue),
                "rank_biserial": rank_biserial,
                "rank_biserial_note": (
                    "Positive rank-biserial means top-20 lineage_only tends to be "
                    "lower than the remaining 246. r = 1 - 2U/(n1 n2)."
                ),
                "question": (
                    "Are the top-20 lineage_only scores below the panel median? "
                    "Tested as Mann-Whitney of top-20 vs remaining 246, alternative=less."
                ),
            },
            "drugs": _ranked(top_lift),
        },
        "top20_by_lift_ci_lo": {
            "order": "lift CI lower bound descending",
            "note": "Penalizes noisy lift estimates.",
            "rank_correlation_with_lift_ordering": ordering_rho,
            "drugs": _ranked(top_ci),
        },
        "top20_by_two_stage_ridge": {
            "order": "two_stage_ridge Spearman descending",
            "note": (
                "Absolute 2S-Ridge Spearman (the score itself, not a lift) "
                "as a third candidate ordering."
            ),
            "drugs": _ranked(top_ridge),
        },
    }


def run_lift_diagnostics(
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
    prompt1 = verify_prompt1_checksums(root)
    diagnostics = compute_lift_diagnostics(cfg)
    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "trained": False,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "prompt1_checksums_ok": prompt1["all_ok"],
        "prompt1_checksums": prompt1,
        "sources": {
            "v4_per_drug_metrics": V4_METRICS.as_posix(),
            "v3_per_drug_metrics": V3_METRICS.as_posix(),
        },
        **diagnostics,
    }
    dest = assert_inside_run_dir(run_dir / "lift_diagnostics.json", run_dir)
    dest.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", dest)
    return report
