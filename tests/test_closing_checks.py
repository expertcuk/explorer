"""Unit checks for v16 inner-CV reconstruction and grid helpers."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, check_cv

from drugresp.closing_checks import (
    EXTENDED_GRID,
    _joint_inner_splits,
    _ridge_inner_splits,
    _splits_equal,
)
from drugresp.joint_penalty import LAMBDA_GRID


def test_ridge_inner_splits_match_kfold_shuffle_false():
    n, inner_cv = 30, 3
    y = np.arange(n, dtype=np.float64)
    got = _ridge_inner_splits(n, y, inner_cv)
    cv = check_cv(inner_cv)
    ref = list(cv.split(np.zeros(n), y))
    assert _splits_equal(got, ref)
    assert isinstance(cv, KFold)
    assert cv.shuffle is False
    assert len(got) == 3


def test_joint_and_ridge_splits_match_when_n_ge_10():
    inner_cv = 3
    for n in (10, 11, 30, 200):
        y = np.linspace(0, 1, n)
        ridge = _ridge_inner_splits(n, y, inner_cv)
        joint = _joint_inner_splits(n, y, inner_cv)
        assert _splits_equal(ridge, joint), n
        assert len(joint) == min(inner_cv, max(2, n // 3))


def test_joint_n_splits_reduction_for_small_n():
    y = np.arange(7, dtype=np.float64)
    splits = _joint_inner_splits(7, y, inner_cv=3)
    # min(3, max(2, 7//3=2)) = 2
    assert len(splits) == 2


def test_opposite_sides_only_when_indices_in_different_chunks():
    n, inner_cv = 12, 3
    y = np.arange(n, dtype=np.float64)
    splits = _ridge_inner_splits(n, y, inner_cv)
    # chunks are [0:4], [4:8], [8:12]
    same_chunk = 0
    different_chunk = 0
    for _tr, te in splits:
        te_set = set(int(x) for x in te)
        if (0 in te_set) != (1 in te_set):
            same_chunk += 1
        if (0 in te_set) != (5 in te_set):
            different_chunk += 1
    assert same_chunk == 0
    assert different_chunk == 2


def test_groupkfold_keeps_siblings_on_same_side():
    n = 12
    groups = np.array(["a", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"])
    gkf = GroupKFold(n_splits=3, shuffle=False)
    X = np.zeros(n)
    y = np.arange(n, dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        te_set = set(int(x) for x in te)
        # members 0 and 1 share group "a"
        assert (0 in te_set) == (1 in te_set)


def test_extended_grid_shape_and_range():
    assert EXTENDED_GRID.shape == (40,)
    np.testing.assert_allclose(EXTENDED_GRID[0], 1e-4, rtol=1e-12)
    np.testing.assert_allclose(EXTENDED_GRID[-1], 1e12, rtol=1e-12)
    assert LAMBDA_GRID.shape == (30,)
    assert EXTENDED_GRID[0] < LAMBDA_GRID[0]
    assert EXTENDED_GRID[-1] > LAMBDA_GRID[-1]
