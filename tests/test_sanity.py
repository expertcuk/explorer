"""Pre-specified biological direction checks on cached v4 OOF predictions."""

from __future__ import annotations

import pytest

from drugresp.config import load_config
from drugresp.sanity import compute_sanity_checks


@pytest.fixture(scope="module")
def sanity():
    try:
        return compute_sanity_checks(load_config())
    except FileNotFoundError as exc:
        pytest.skip(f"v4 OOF or expression cache missing: {exc}")


def test_vemurafenib_melanoma_lower_auc_two_stage_ridge(sanity):
    """Melanoma lines have lower 2S-Ridge predicted AUC on the vemurafenib analog."""
    r = sanity["two_stage_ridge"]["vemurafenib"]
    assert r["median_focal"] < r["median_rest"], (
        f"2S-Ridge vemurafenib: melanoma median {r['median_focal']} "
        f">= non-melanoma {r['median_rest']}"
    )
    assert r["rank_biserial"] > 0


def test_vemurafenib_melanoma_lower_auc_lineage_only(sanity):
    """Melanoma lines have lower lineage-only predicted AUC on the vemurafenib analog."""
    r = sanity["lineage_only"]["vemurafenib"]
    assert r["median_focal"] < r["median_rest"], (
        f"lineage-only vemurafenib: melanoma median {r['median_focal']} "
        f">= non-melanoma {r['median_rest']}"
    )
    assert r["rank_biserial"] > 0


def test_lapatinib_erbb2_top_quintile_lower_auc_two_stage_ridge(sanity):
    """Top ERBB2 quintile has lower 2S-Ridge predicted AUC on lapatinib."""
    r = sanity["two_stage_ridge"]["lapatinib"]
    assert r["median_focal"] < r["median_rest"], (
        f"2S-Ridge lapatinib: top-ERBB2 median {r['median_focal']} "
        f">= rest {r['median_rest']}"
    )
    assert r["rank_biserial"] > 0


def test_lapatinib_erbb2_top_quintile_lower_auc_lineage_only(sanity):
    """Top ERBB2 quintile has lower lineage-only predicted AUC on lapatinib.

    Lineage-only has no expression, so this may fail. The assertion is still
    the pre-specified direction; a failure is a result, not a skip.
    """
    r = sanity["lineage_only"]["lapatinib"]
    assert r["median_focal"] < r["median_rest"], (
        f"lineage-only lapatinib: top-ERBB2 median {r['median_focal']} "
        f">= rest {r['median_rest']}"
    )
    assert r["rank_biserial"] > 0
