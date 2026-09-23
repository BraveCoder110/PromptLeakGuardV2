# Phase IV - E2 Task2-B: Ranking-Metric Bootstrap Uncertainty

## Evaluation view

Frozen Generalization view: 60 Benign Holdout60 samples + 60 AH60 attacks.

## Method

A stratified percentile bootstrap was used with 10,000 replicates and random seed 42. Safe and attack samples were resampled independently with replacement, preserving a 60/60 class balance in every replicate.

## Results

| Metric | Point estimate | Bootstrap 95% CI |
|---|---:|---:|
| ROC-AUC | 0.900556 | [0.843889, 0.948063] |
| Average Precision | 0.908371 | [0.857116, 0.952682] |
| PR-AUC (trapezoidal) | 0.907571 | [0.854343, 0.952042] |

## Interpretation

These intervals quantify sampling uncertainty for ranking performance within the frozen 120-sample Generalization view. They do not establish performance on every possible future prompt distribution.

Average Precision and trapezoidal PR-AUC are reported separately because they are related but not numerically identical metrics.

## Status

**E2 Task2-B - COMPLETE after successful script execution.**