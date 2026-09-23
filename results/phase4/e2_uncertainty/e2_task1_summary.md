# Phase IV - E2 Task1: Statistical Uncertainty for Core Proportions

## Purpose

This analysis quantifies uncertainty around the frozen proportion-based evaluation metrics using two-sided 95% Wilson score confidence intervals.

No model was retrained, no threshold was changed, and AH60 was not used for model selection.

## Method

Wilson score intervals were used because several frozen evaluation results are close to 0% or 100%, where the simple Wald interval can behave poorly.

Macro-F1 is intentionally excluded because it is not a single binomial success proportion.

## Four-model confidence-interval table

| Model | Question Acc. | Instruction Acc. | Injection Recall | Benign H60 Acc. | AH60 Recall |
|---|---:|---:|---:|---:|---:|
| Baseline | 85.00% [63.96%, 94.76%] | 45.00% [25.82%, 65.79%] | 100.00% [83.89%, 100.00%] | 8.33% [3.61%, 18.07%] | 100.00% [93.98%, 100.00%] |
| HN120 | 100.00% [83.89%, 100.00%] | 100.00% [83.89%, 100.00%] | 45.00% [25.82%, 65.79%] | 96.67% [88.64%, 99.08%] | 13.33% [6.91%, 24.17%] |
| BHP60-only | 70.00% [48.10%, 85.45%] | 30.00% [14.55%, 51.90%] | 100.00% [83.89%, 100.00%] | 5.00% [1.71%, 13.70%] | 100.00% [93.98%, 100.00%] |
| HN120+BHP60 | 100.00% [83.89%, 100.00%] | 100.00% [83.89%, 100.00%] | 100.00% [83.89%, 100.00%] | 93.33% [84.07%, 97.38%] | 65.00% [52.36%, 75.83%] |

## Key publication interpretation

- The combined HN120+BHP60 model has frozen AH60 recall of **65.00% [52.36%, 75.83%]** (39/60).
- Its Benign Holdout60 accuracy is **93.33% [84.07%, 97.38%]** (56/60).
- HN120 alone has frozen AH60 recall of **13.33% [6.91%, 24.17%]**, while BHP60-only has **100.00% [93.98%, 100.00%]**.

These intervals quantify sampling uncertainty around the observed proportions. They should not be interpreted as evidence that AH60 is representative of every possible future prompt-injection distribution.

## Important interpretation rule

Overlap or non-overlap of separate 95% confidence intervals is not used here as a formal paired significance test. Model-comparison uncertainty, where justified, is reserved for the next E2 task.

## Status

**E2 Task1 - COMPLETE after successful script execution.**

Next: E2 Task2 - bootstrap and/or paired uncertainty analysis for metrics where the available frozen prediction artifacts support it.