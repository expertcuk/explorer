"""Load-bearing leakage tests. Items 1–2 of §13 gate the build."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drugresp.config import load_config
from drugresp.io_load import FROZEN_EVAL_CONFIRM, load_development_response, load_frozen_response


def _skip_if_no_data() -> None:
    """Fresh clone: the source data are not redistributed with the code."""
    if not Path(load_config()["paths"]["raw"]).is_dir():
        pytest.skip("Raw data not present; run `python -m drugresp run` first")


def _part() -> pd.DataFrame:
    cfg = load_config()
    path = Path(cfg["paths"]["processed"]) / "partition.parquet"
    if not path.is_file():
        pytest.fail(f"Missing {path}; run the partition step first")
    return pd.read_parquet(path)


def test_no_patient_group_in_both_train_and_test():
    """§13.1 — no patient_group_id on both sides of any fold."""
    _skip_if_no_data()
    part = _part()
    dev = part.loc[part["split"].eq("development")].copy()
    assert not dev.empty, "development split is empty"
    folds = sorted(int(f) for f in dev["fold"].dropna().unique())
    assert folds, "no fold assignments found"
    leaked = []
    for fold in folds:
        test_groups = set(dev.loc[dev["fold"].eq(fold), "patient_group_id"].astype(str))
        train_groups = set(dev.loc[dev["fold"].ne(fold), "patient_group_id"].astype(str))
        overlap = test_groups & train_groups
        if overlap:
            leaked.append((fold, sorted(overlap)[:10], len(overlap)))
    assert not leaked, f"patient_group_id leaked across folds: {leaked}"


def test_no_frozen_cell_in_development_objects():
    """§13.2 — no frozen cell line in any development fold / development object."""
    _skip_if_no_data()
    part = _part()
    frozen_cells = set(part.loc[part["split"].eq("frozen"), "cell_id"].astype(str))
    dev_cells = set(part.loc[part["split"].eq("development"), "cell_id"].astype(str))
    assert frozen_cells, "frozen stripe is empty"
    assert not (frozen_cells & dev_cells), "cell_id appears in both frozen and development"

    frozen_in_folds = part.loc[part["split"].eq("frozen") & part["fold"].notna()]
    assert frozen_in_folds.empty, "frozen cell lines have development fold assignments"

    # Development loader physically filters frozen rows.
    dev_resp = load_development_response()
    leaked = set(dev_resp["cell_id"].astype(str)) & frozen_cells
    assert not leaked, f"development loader returned frozen cell lines: {sorted(leaked)[:10]}"

    # Asking for frozen rows without the evaluation token must raise.
    with pytest.raises(PermissionError):
        load_frozen_response()

    frozen_resp = load_frozen_response(confirm=FROZEN_EVAL_CONFIRM)
    assert set(frozen_resp["cell_id"].astype(str)).issubset(frozen_cells)
    assert set(frozen_resp["cell_id"].astype(str)).isdisjoint(dev_cells)

    # Scan processed/interim objects that claim to be development-side.
    cfg = load_config()
    banned_tokens = ("fold_assignment", "development_only", "cv_folds")
    for directory in (cfg["paths"]["processed"], cfg["paths"]["interim"]):
        for path in Path(directory).glob("*.parquet"):
            if not any(tok in path.name.lower() for tok in banned_tokens) and path.name != "partition.parquet":
                continue
            df = pd.read_parquet(path)
            if "cell_id" not in df.columns:
                continue
            if "split" in df.columns:
                subset = df.loc[df["split"].eq("development"), "cell_id"]
            elif "fold" in df.columns:
                subset = df.loc[df["fold"].notna(), "cell_id"]
            else:
                subset = df["cell_id"]
            hit = set(subset.astype(str)) & frozen_cells
            assert not hit, f"{path.name} contains frozen cell lines in a development object"


def _fold_dir() -> Path:
    cfg = load_config()
    path = Path(cfg["paths"]["processed"]) / "fold_transforms"
    if not path.is_dir() or not list(path.glob("fold_*.npz")):
        pytest.fail(f"Missing fold transforms in {path}; run the features step first")
    return path


def test_residualization_beta_differs_across_folds():
    """§13.3 — beta matrices differ across folds (per-fold refit, not one global fit)."""
    _skip_if_no_data()
    from drugresp.features import list_fold_ids, load_fold_transform

    directory = _fold_dir()
    folds = list_fold_ids(directory)
    assert len(folds) >= 2, "need at least two folds to compare beta"
    betas = [load_fold_transform(directory, f).beta for f in folds]
    shapes = {b.shape for b in betas}
    assert len(shapes) == 1, f"beta shapes differ across folds: {shapes}"
    differed = False
    for i in range(len(betas)):
        for j in range(i + 1, len(betas)):
            if not np.allclose(betas[i], betas[j], rtol=1e-8, atol=1e-8):
                differed = True
                break
        if differed:
            break
    assert differed, "residualization beta is identical across folds — a global fit leaked in"


def test_scaler_matches_training_fold_not_full_data():
    """§13.4 — scaler mean_/scale_ equal the training fold, not the full development set."""
    _skip_if_no_data()
    from drugresp.features import (
        list_fold_ids,
        load_development_expression,
        load_fold_transform,
        one_hot_lineage,
    )
    from drugresp.io_load import load_development_pairs

    directory = _fold_dir()
    expr = load_development_expression()
    pairs = load_development_pairs()
    lin = (
        pairs[["cell_id", "collapsed_lineage"]]
        .drop_duplicates("cell_id")
        .set_index("cell_id")["collapsed_lineage"]
        .astype(str)
    )
    all_ids = [c for c in expr.index.astype(str) if c in set(lin.index.astype(str))]

    for fold in list_fold_ids(directory):
        tf = load_fold_transform(directory, fold)
        train_ids = [str(c) for c in tf.train_cell_ids]
        X_train = expr.loc[train_ids].to_numpy(dtype=np.float64)
        D_train = one_hot_lineage(lin.loc[train_ids], tf.lineage_levels)
        resid_train = X_train - D_train @ tf.beta
        sel_train = resid_train[:, tf.gene_index]
        train_mean = sel_train.mean(axis=0)
        train_std = sel_train.std(axis=0, ddof=0)
        train_std = np.where(train_std == 0, 1.0, train_std)
        np.testing.assert_allclose(
            tf.scaler_mean,
            train_mean,
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"fold {fold} scaler.mean_ is not the training-fold mean",
        )
        np.testing.assert_allclose(
            np.where(tf.scaler_scale == 0, 1.0, tf.scaler_scale),
            train_std,
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"fold {fold} scaler.scale_ is not the training-fold std",
        )

        X_all = expr.loc[all_ids].to_numpy(dtype=np.float64)
        D_all = one_hot_lineage(lin.loc[all_ids], tf.lineage_levels)
        resid_all = X_all - D_all @ tf.beta
        sel_all = resid_all[:, tf.gene_index]
        full_mean = sel_all.mean(axis=0)
        full_std = sel_all.std(axis=0, ddof=0)
        full_std = np.where(full_std == 0, 1.0, full_std)
        mean_gap = np.max(np.abs(tf.scaler_mean - full_mean))
        train_gap = np.max(np.abs(tf.scaler_mean - train_mean))
        assert mean_gap > train_gap + 1e-12, (
            f"fold {fold} scaler.mean_ matches full-data statistics "
            f"(max |scaler-full|={mean_gap:.3e}, max |scaler-train|={train_gap:.3e})"
        )


def test_baseline_means_from_training_rows_alone():
    """§13.5 — per-drug and per-cell baseline means come from training rows only."""
    _skip_if_no_data()
    from drugresp.io_load import load_development_pairs

    cfg = load_config()
    path = Path(cfg["paths"]["processed"]) / "baseline_fold_stats.json"
    if not path.is_file():
        pytest.fail(f"Missing {path}; run the baselines step first")
    saved = json.loads(path.read_text(encoding="utf-8"))
    pairs = load_development_pairs(cfg)
    for fold_s, stats in saved.items():
        if not str(fold_s).isdigit():
            continue
        fold = int(fold_s)
        train = pairs.loc[pairs["fold"].ne(fold)]
        assert abs(stats["global_mean"] - float(train["auc"].mean())) < 1e-10

        drug_means = train.groupby("drug_id")["auc"].mean()
        for drug_s, mu in stats["drug_means"].items():
            drug_id = int(drug_s)
            assert drug_id in set(drug_means.index.astype(int)), (
                f"fold {fold} stored a drug mean for drug {drug_id} absent from training"
            )
            assert abs(mu - float(drug_means.loc[drug_id])) < 1e-10

        # B2 deleted: per-cell mean deviation is undefined under a cell-blind
        # split (the test cell has no training responses). Do not re-add
        # cell_means or pred_b2.
        assert "cell_means" not in stats, (
            f"fold {fold} still stores cell_means; B2 was removed and must stay gone"
        )


def test_gene_selection_index_differs_across_folds():
    """§13.6 — gene selection is refit per fold."""
    _skip_if_no_data()
    from drugresp.features import list_fold_ids, load_fold_transform

    directory = _fold_dir()
    folds = list_fold_ids(directory)
    assert len(folds) >= 2
    indices = [tuple(load_fold_transform(directory, f).gene_index.tolist()) for f in folds]
    assert len(set(indices)) > 1, "gene-selection index is identical across folds"


def test_two_stage_stage2_never_sees_test_residuals():
    """Stage-1 residuals are train-only; poisoning test y must not change stage 2."""
    from sklearn.linear_model import RidgeCV

    from drugresp.two_stage_full import (
        _fit_one_two_stage_fold,
        assert_train_only_residuals,
        stage1_training_residuals,
    )

    rng = np.random.RandomState(0)
    n_train, n_test, p_lin, p_gene = 40, 12, 5, 8
    D_tr = rng.randn(n_train, p_lin)
    D_te = rng.randn(n_test, p_lin)
    X_tr = rng.randn(n_train, p_gene)
    X_te = rng.randn(n_test, p_gene)
    beta = rng.randn(p_lin)
    y_tr = D_tr @ beta + 0.1 * rng.randn(n_train)
    y_te = rng.randn(n_test)
    y_te_poison = y_te + 100.0
    gene_names = [f"G{i}" for i in range(p_gene)]
    alphas = np.logspace(-2, 2, 8)
    kwargs = dict(
        drug_id=1,
        fold=0,
        D_train=D_tr,
        X_train=X_tr,
        y_train=y_tr,
        D_test=D_te,
        X_test=X_te,
        test_cell_ids=[f"c{i}" for i in range(n_test)],
        gene_names=gene_names,
        alphas=alphas,
        inner_cv=3,
        stage2="ridge",
        l1_ratio=[0.5],
        n_alphas=5,
        max_iter=2000,
        seed=42,
        persist_top_k=200,
    )
    clean = _fit_one_two_stage_fold(test_auc=y_te, **kwargs)
    poisoned = _fit_one_two_stage_fold(test_auc=y_te_poison, **kwargs)
    assert not clean["skipped"] and not poisoned["skipped"]
    np.testing.assert_allclose(
        clean["pred"]["pred_2s_ridge"].to_numpy(),
        poisoned["pred"]["pred_2s_ridge"].to_numpy(),
        atol=0.0,
        rtol=0.0,
        err_msg="stage-2 test predictions changed when test y was poisoned",
    )
    np.testing.assert_allclose(
        clean["pred"]["pred_lineage_stage1"].to_numpy(),
        poisoned["pred"]["pred_lineage_stage1"].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )
    assert clean["meta"]["n_train_cells"] == n_train
    assert clean["meta"]["n_test_cells"] == n_test

    model = RidgeCV(alphas=alphas, cv=3, scoring="neg_mean_squared_error", fit_intercept=True)
    model.fit(D_tr, y_tr)
    resid = stage1_training_residuals(model, D_tr, y_tr)
    assert resid.shape[0] == n_train
    assert_train_only_residuals(n_resid=resid.shape[0], n_train=n_train, n_test=n_test)
    with pytest.raises(ValueError, match="test residuals"):
        stage1_training_residuals(model, D_tr, np.concatenate([y_tr, y_te]))
    with pytest.raises(RuntimeError, match="include test cells"):
        assert_train_only_residuals(n_resid=n_train + n_test, n_train=n_train, n_test=n_test)
    with pytest.raises(RuntimeError, match="expected n_train"):
        assert_train_only_residuals(n_resid=n_train + 1, n_train=n_train, n_test=n_test)
