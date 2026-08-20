"""Checks for v12 rank-bootstrap and two-way helpers. No model fitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from drugresp.resampling_audit import (
    MIN_CELLS,
    _exact_spearman,
    _fast_prepare,
    two_way_interval,
)
from drugresp.lineage_unpenalized import _fold_avg_from_ranks


def test_exact_spearman_matches_scipy_on_ties():
    y = np.array([1.0, 1.0, 2.0, 3.0, 3.0, 4.0])
    p = np.array([0.2, 0.2, 0.5, 0.9, 0.8, 1.1])
    assert abs(_exact_spearman(y, p) - float(spearmanr(y, p).correlation)) < 1e-12


def test_fast_equals_exact_when_resample_has_no_new_ties():
    rng = np.random.RandomState(0)
    n = 40
    y = rng.normal(size=n)
    p = y + 0.1 * rng.normal(size=n)
    fold = np.zeros(n, dtype=int)
    ry, rp = _fast_prepare(y, p, fold, [0])
    idx = np.arange(n)[None, :]
    fast = float(_fold_avg_from_ranks(ry, rp, fold, idx, [0])[0])
    exact = _exact_spearman(y, p)
    np.testing.assert_allclose(fast, exact, atol=1e-12)


def test_two_way_drops_sparse_compounds():
    rows = []
    for drug in range(4):
        n = 80 if drug < 3 else 10
        for i in range(n):
            rows.append(
                {
                    "cell_id": f"c{i}",
                    "patient_group_id": f"g{i}",
                    "drug_id": drug,
                    "fold": i % 2,
                    "auc": float(i),
                    "pred_2s_ridge": float(i) + 0.1 * drug,
                    "pred_lineage": 0.5 * float(i),
                }
            )
    frame = pd.DataFrame(rows)
    out = two_way_interval(
        frame,
        "pred_2s_ridge",
        "pred_lineage",
        [0, 1],
        n_boot=20,
        seed=0,
        use_exact=True,
    )
    assert out["drop"]["min_cell_lines"] == MIN_CELLS
    assert out["drop"]["n_slots_dropped_lt30"] > 0
    assert "ci_lo" in out
