"""Closed-form checks for the joint two-penalty ridge."""

from __future__ import annotations

import numpy as np

from drugresp.joint_penalty import (
    _unpen_lineage_fit,
    two_penalty_from_svd,
    two_penalty_normal_eq,
    two_penalty_predict,
)


def test_two_penalty_matches_normal_equations():
    rng = np.random.RandomState(0)
    n, d, k = 80, 5, 12
    D = rng.randn(n, d)
    X = rng.randn(n, k)
    y = D @ rng.randn(d) + X @ rng.randn(k) + 0.1 * rng.randn(n)
    lam_d, lam_x = 3.0, 11.0
    gamma, beta, intercept = two_penalty_normal_eq(D, X, y, lam_d, lam_x)
    ymu, Dmu, Xmu = float(y.mean()), D.mean(0), X.mean(0)
    Dc, Xc, yc = D - Dmu, X - Xmu, y - ymu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    g2, b2 = two_penalty_from_svd(
        Dc,
        Xc,
        yc,
        lam_d,
        lam_x,
        S,
        Vt,
        Dc.T @ Dc,
        Dc.T @ Xc,
        Dc.T @ yc,
        Xc.T @ yc,
    )
    np.testing.assert_allclose(gamma, g2, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(beta, b2, atol=1e-8, rtol=1e-8)
    pred = two_penalty_predict(D, X, gamma, beta, intercept)
    # Scaling trick: Z = [D/sqrt(ld), X/sqrt(lx)], ridge alpha=1 on centred Z.
    s_d, s_x = 1.0 / np.sqrt(lam_d), 1.0 / np.sqrt(lam_x)
    Z = np.hstack([Dc * s_d, Xc * s_x])
    theta = np.linalg.solve(Z.T @ Z + np.eye(d + k), Z.T @ yc)
    np.testing.assert_allclose(gamma, theta[:d] * s_d, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(beta, theta[d:] * s_x, atol=1e-8, rtol=1e-8)
    assert pred.shape == (n,)


def test_joint_unpen_residualizes_both_blocks():
    rng = np.random.RandomState(1)
    n, d, k = 60, 4, 10
    D = rng.randn(n, d)
    X = rng.randn(n, k)
    y = D @ rng.randn(d) + X @ rng.randn(k) + 0.2 * rng.randn(n)
    lam_x = 7.0
    gamma, beta, intercept, *_ = _unpen_lineage_fit(D, X, y, lam_x)
    daug = np.hstack([np.ones((n, 1)), D])
    coef_x, *_ = np.linalg.lstsq(daug, X, rcond=None)
    x_res = X - daug @ coef_x
    y_res = y - daug @ np.linalg.lstsq(daug, y, rcond=None)[0]
    gram = x_res.T @ x_res + lam_x * np.eye(k)
    beta_ref = np.linalg.solve(gram, x_res.T @ y_res)
    np.testing.assert_allclose(beta, beta_ref, atol=1e-8, rtol=1e-8)
    pred = two_penalty_predict(D, X, gamma, beta, intercept)
    resid = y - pred
    np.testing.assert_allclose(daug.T @ resid, np.zeros(d + 1), atol=1e-7, rtol=0)
