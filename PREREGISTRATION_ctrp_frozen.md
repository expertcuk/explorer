# Pre-registration: CTRPv2 frozen-block penalty-structure test

This document is committed before any CTRP penalty-structure result exists. It
fixes the analysis of the CTRPv2 frozen cell-line block. No configuration
listed here may change after CTRP development results are seen.

## 1. Hypothesis

On the CTRPv2 frozen block, a per-drug model placing lineage indicators and
residualised expression under a single shared ridge penalty will score below a
per-drug lineage-only ridge baseline, while the same features under separate
penalties — unpenalised lineage, or two independently tuned penalties — will
score above it.

## 2. Primary quantities

Median of per-compound paired differences in within-drug Spearman, for

- Joint-Unpen − lineage-only
- expression-ridge (shared penalty) − lineage-only

## 3. Primary interval

Two-way (pigeonhole) bootstrap over patient groups and compounds, 1,000 draws.
Both arms are scored on the same resample within each iteration. Compounds
falling below 30 cells in the intersection are dropped and counted.

## 4. Success criterion (directional prediction)

The shared-penalty lift is negative with its two-way interval excluding zero,
and the separate-penalty lift is positive with its two-way interval excluding
zero.

## 5. Frozen inclusion rule (fixed now)

Compounds from the CTRP included set with at least 20 frozen cell lines. This
rule will not change after the fact. The resulting compound count will be
reported as-is. This fixes the ambiguity that produced two different GDSC2
frozen counts (254 under this rule, 266 without it).

## 6. Model configurations

Copied verbatim from the GDSC2 arms. Nothing is re-tuned for CTRP.

- Ridge penalties: `numpy.logspace(-2, 9, 60)`
- Joint-2P: 30 × 30 grid over the same range
- Gene count *k* = 1500
- Development folds: 5
- Seed: 42

## 7. Commitments

The frozen evaluation runs exactly once. No configuration may change after the
development results are seen. The outcome will be reported whichever direction
it falls, including a failed prediction.
