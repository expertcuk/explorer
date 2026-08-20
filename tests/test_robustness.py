"""Unit checks for v11 robustness helpers. No model fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from drugresp.robustness import (
    _center_loo_drug,
    _sign_table,
    _spearman_ranks,
    three_panel_median_intervals,
)


def test_loo_mean_excludes_own_drug():
    frame = pd.DataFrame(
        {
            "cell_id": ["c1", "c1", "c1", "c2", "c2"],
            "drug_id": [1, 2, 3, 1, 2],
            "auc": [10.0, 20.0, 30.0, 4.0, 8.0],
            "pred": [1.0, 3.0, 5.0, 10.0, 20.0],
        }
    )
    out = _center_loo_drug(frame, ["auc", "pred"])
    # cell c1 drug 1: mean of {20,30}=25, centred auc = 10-25 = -15
    row = out.loc[(out.cell_id.eq("c1")) & (out.drug_id.eq(1))].iloc[0]
    assert row["auc"] == -15.0
    assert row["pred"] == 1.0 - 4.0
    # cell c2 drug 1: mean of {8}=8, centred = 4-8 = -4
    row2 = out.loc[(out.cell_id.eq("c2")) & (out.drug_id.eq(1))].iloc[0]
    assert row2["auc"] == -4.0


def test_independence_expected_both_positive_matches_prompt_arithmetic():
    # 68/72 GDSC+, 69/72 CTRP+, 65 both-positive as in v9
    g = np.array([1.0] * 65 + [1.0] * 3 + [-1.0] * 4)
    c = np.array([1.0] * 65 + [-1.0] * 3 + [1.0] * 4)
    table = _sign_table(g, c)
    assert table["gdsc_positive"] == 68
    assert table["ctrp_positive"] == 69
    assert table["observed_both_positive"] == 65
    expected = 68 * 69 / 72
    np.testing.assert_allclose(table["expected_both_positive_under_independence"], expected)
    assert table["sign_concordance_explained_by_marginals"] is True
    assert table["fisher_exact"]["p_two_sided"] > 0.05


def test_compound_bootstrap_wider_than_degenerate_cell():
    rng = np.random.RandomState(0)
    point = rng.normal(0.09, 0.05, size=40)
    # Cell draws almost equal to the point (tiny cell-level noise)
    cell = point[:, None] + rng.normal(0, 1e-6, size=(40, 200))
    out = three_panel_median_intervals(point, cell, n_boot=200, seed=0, n_compounds_label=40)
    assert out["compound"]["width"] > out["cell_line"]["width"]
    assert out["hierarchical"]["width"] >= out["cell_line"]["width"] * 0.5


def test_spearman_ranks_zero_variance_is_zero():
    x = np.ones(10)
    y = np.arange(10, dtype=float)
    assert _spearman_ranks(x, y) == 0.0
    assert _spearman_ranks(y, y) == 1.0


def test_robustness_module_has_no_spearmanr_loop():
    text = Path("src/drugresp/robustness.py").read_text(encoding="utf-8")
    assert "spearmanr(" not in text
    assert "from scipy.stats import spearmanr" not in text
